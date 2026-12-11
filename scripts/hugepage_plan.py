#!/usr/bin/env python3
"""1 GiB hugetlb pages per kernel NUMA node for serving a pack: prints the plan, and with --apply reserves it.

    python3 -I scripts/hugepage_plan.py --pack DIR --map FILE [--plan FILE] [--ceepuq DIR] [--ceepuq-layers LIST]
                                        [--extra N] [--apply]

FILE for --map is the output of `xeno topo --map` (which kernel node holds each xeno node's memory and its socket's
DDR). setup-host.sh runs this as root; without --apply it only reads.

Only two allocations of the engine take 1 GiB pages, so the plan reserves exactly their whole GiBs (a page beyond
them sits idle in the pool and is missing from MemFree):
  * per xeno node, the pack's allocation [resident node segment | copy of the common segment] (io/pack.cpp
    allocate_segments, platform/numa.h node_alloc_tiered): its whole GiBs; the rest is 2 MiB pages.
  * the CEEPUQ tiers' whole-GiB blocks (model/dsv4_fit.h ceepuq_tier_blocks), sized by the placement plan's per-node
    summary: node memory on the node's memory node, the DDR tier on its socket's DDR node.
The resident segment follows the engine's pack skip and compaction (model/dsv4.cpp dsv4_ceepuq_pack_skip, io/pack.cpp
compact_segment): routed experts replaced by CEEPUQ records and the attention output groups the GPU computes are not
loaded, and a dropped tensor takes the span up to the next tensor with it.
"""
import argparse
import json
import os
import re
import struct
import sys

G = 1 << 30
O_CPU_GROUPS = 3  # model/dsv4_parts.h kOCpuGroups: the o groups the CPUs keep


def parse_list(s):
    r = set()
    for p in filter(None, (s or "").split(",")):
        a, _, b = p.partition("-")
        r.update(range(int(a), int(b or a) + 1))
    return r


def layer_records(path):
    """[E] bools: expert e has records in the layer file (ceepuq_place.cpp ceepuq_layer_records); None: no file."""
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        head = f.read(32)  # LayerHeader: magic[4], int32 version, layer, E, D, I, uint64 seed
        if len(head) < 32 or head[:4] != b"CPUQ":
            sys.exit(f"{path}: not a CEEPUQ layer file")
        e = struct.unpack_from("<i", head, 12)[0]
        off = struct.unpack(f"<{3 * e}Q", f.read(24 * e))
    return [off[3 * i] != 0 for i in range(e)]


class Skip:
    """The tensors of the node segments the engine does not load."""

    def __init__(self, manifest, ceepuq_dir, ceepuq_layers):
        hf = manifest.get("config", {}).get("hf_config", {})
        self.o_groups = int(hf.get("o_groups", 8))
        self.dir = ceepuq_dir
        self.want = parse_list(ceepuq_layers)
        self.records = {}
        self.expert = re.compile(r"^l(\d+)\.e(\d+)\.w[123]$")
        self.wo_a = re.compile(r"^l(\d+)\.attn\.wo_a\.g(\d+)$")

    def __call__(self, name):
        m = self.wo_a.match(name)
        if m:
            return int(m.group(2)) < self.o_groups - O_CPU_GROUPS
        m = self.expert.match(name)
        if not m or not self.dir:
            return False
        layer, e = int(m.group(1)), int(m.group(2))
        if layer not in self.records:
            self.records[layer] = layer_records(os.path.join(self.dir, f"L{layer}.ceepuq"))
        rec = self.records[layer]
        if rec is None:
            return layer in self.want  # listed without a file: the engine refuses to load
        if self.want and layer not in self.want:
            return False
        return e >= len(rec) or rec[e]


def resident_segments(manifest, skip):
    """Bytes of each node segment and DDR segment after the skipped tensors are compacted out."""
    n = manifest["nnodes"]
    seg = list(manifest["segment_bytes"][:n])
    ddr = list(manifest.get("ddr_segment_bytes") or [0] * n)
    groups = {}
    for t in manifest["tensors"]:
        if t["seg"] >= 0:
            groups.setdefault((t["seg"], t.get("tier") == "ddr"), []).append(t)
    for (s, is_ddr), ts in groups.items():
        sizes = ddr if is_ddr else seg
        ts.sort(key=lambda t: t["offset"])
        for i, t in enumerate(ts):
            if skip(t["name"]):
                end = ts[i + 1]["offset"] if i + 1 < len(ts) else sizes[s]
                sizes[s] -= end - t["offset"]
    return seg, ddr


def read_map(path):
    """xeno node -> (memory node, DDR node)."""
    nodes = {}
    for line in open(path):
        f = line.split()
        if len(f) >= 8 and f[0] == "node":
            nodes[int(f[1])] = (int(f[3]), int(f[7]))
    return nodes


def node_meminfo(d):
    mi = {}
    for line in open(f"/sys/devices/system/node/node{d}/meminfo"):
        f = line.split()
        if len(f) >= 4:
            mi[f[2].rstrip(":")] = int(f[3]) * 1024
    mi["pool"] = int(open(pool_path(d)).read()) * G
    return mi


def pool_path(d):
    return f"/sys/devices/system/node/node{d}/hugepages/hugepages-1048576kB/nr_hugepages"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pack", required=True)
    ap.add_argument("--map", required=True, help="output of `xeno topo --map`")
    ap.add_argument("--plan", default="",
                    help="CEEPUQ placement plan (default: serve.json, else <ceepuq>/placement.json)")
    ap.add_argument("--ceepuq", default="", help="CEEPUQ layer files (default: serve.json)")
    ap.add_argument("--ceepuq-layers", default=None, help="as the engine's --ceepuq-layers (default: serve.json)")
    ap.add_argument("--extra", type=int, default=0, help="pages added on every node's memory node")
    ap.add_argument("--apply", action="store_true", help="write the pools (root)")
    a = ap.parse_args()

    pack = a.pack
    manifest = json.load(open(os.path.join(pack, "manifest.json")))
    serve = {}
    if os.path.exists(os.path.join(pack, "serve.json")):
        serve = json.load(open(os.path.join(pack, "serve.json")))

    def in_pack(p):  # serve.json's relative paths name files in the pack (runtime/engine_cli.cpp)
        return p if not p or os.path.isabs(p) else os.path.normpath(os.path.join(pack, p))

    ceepuq = a.ceepuq or in_pack(serve.get("ceepuq", ""))
    plan_path = a.plan or in_pack(serve.get("ceepuq-plan", ""))
    if not plan_path and ceepuq and os.path.exists(os.path.join(ceepuq, "placement.json")):
        plan_path = os.path.join(ceepuq, "placement.json")
    layers = a.ceepuq_layers if a.ceepuq_layers is not None else str(serve.get("ceepuq-layers", ""))

    n = manifest["nnodes"]
    common = manifest["segment_bytes"][-1]
    seg, ddr_seg = resident_segments(manifest, Skip(manifest, ceepuq, layers))
    cq_node, cq_ddr = [0] * n, [0] * n
    if plan_path:
        plan = json.load(open(plan_path))
        for i, nd in enumerate(plan.get("summary", {}).get("nodes", [])[:n]):
            cq_node[i], cq_ddr[i] = int(nd.get("CEEPUQ experts", 0)), int(nd.get("ddr_ceepuq", 0))
        print(f"CEEPUQ plan {plan_path}: node memory {sum(cq_node) / 1e9:.2f} GB, DDR tier {sum(cq_ddr) / 1e9:.2f} GB")
    elif ceepuq:
        print(f"CEEPUQ records {ceepuq} without a placement plan: the tiers' pages are not reserved")

    topo = read_map(a.map)
    if len(topo) != n:
        print(f"WARNING: the pack has {n} nodes, the machine {len(topo)}")

    def where(i):  # (memory node, DDR node) of the pack's node i: the engine puts nodes past the machine's on node 0
        return topo.get(i if i in topo else 0, (i, -1))

    # Every memory and DDR node the engine uses gets the plan's pool: pages left from another pack would be missing
    # from MemFree
    want = {}
    for i in range(len(topo)):
        for node in topo[i]:
            if node >= 0:
                want[node] = 0
    for i in range(n):
        mem, ddr = where(i)
        want[mem] = want.get(mem, 0) + (seg[i] + common) // G + cq_node[i] // G + a.extra
        if ddr >= 0:
            want[ddr] = want.get(ddr, 0) + cq_ddr[i] // G

    # A DDR node's pool must leave its regular memory to what needs it: the pack's DDR tier, the CEEPUQ DDR tier's rest
    # below a whole GiB, and (on the node the OS lives on: the DDR node with the most memory in use) the OS. Asking more
    # takes every free GiB (the kernel gives what it can), after which a bound allocation there is OOM-killed instead
    # of failing. What the pools do not cover the engine places in regular pages (platform/numa_ddr.cpp ddr_alloc).
    ddr_nodes = sorted({where(i)[1] for i in range(n)} - {-1})
    mis = {d: node_meminfo(d) for d in want}
    if ddr_nodes:
        used = {d: mis[d]["MemTotal"] - mis[d]["MemFree"] - mis[d]["pool"] for d in ddr_nodes}
        os_node = max(ddr_nodes, key=lambda d: used[d]) if len(ddr_nodes) > 1 else -1
        for d in ddr_nodes:
            regular = sum(ddr_seg[i] + cq_ddr[i] % G for i in range(n) if where(i)[1] == d)
            reserve = G if d == os_node else G // 4
            cap = max(0, (mis[d]["MemFree"] + mis[d]["pool"] - regular - reserve) // G)
            if want[d] > cap:
                print(f"DDR node {d}: {want[d]} pages wanted, capped at {cap} ({regular / G:.2f} GiB of regular "
                      f"pages + {reserve / G:.2f} GiB reserve stay outside the pool"
                      f"{', the OS node' if d == os_node else ''})")
                want[d] = cap

    short = False
    free = {}  # MemFree once the pools are as planned
    for node, pages in sorted(want.items()):
        have = mis[node]["pool"] // G
        if not a.apply:
            print(f"memory node {node}: {pages} pages (now {have})")
            free[node] = mis[node]["MemFree"] + (have - pages) * G
            continue
        try:
            with open(pool_path(node), "w") as f:
                f.write(str(pages))
            got = int(open(pool_path(node)).read())
        except OSError as e:
            print(f"memory node {node}: {pages} pages: {e}")
            short = True
            continue
        short |= got < pages
        print(f"memory node {node}: {pages} pages, got {got}"
              + ("" if got >= pages else " (short: the engine maps the rest in 2 MiB pages)"))
        free[node] = node_meminfo(node)["MemFree"]

    per = {}
    for i in range(n):
        if ddr_seg[i]:
            d = where(i)[1]
            per[d] = per.get(d, 0) + ddr_seg[i]
    for d, b in sorted(per.items()):
        if d < 0:
            print(f"pack DDR tier: {b / 1e9:.2f} GB but no DDR node: it goes to node memory and may not fit")
            continue
        f = free.get(d, mis.get(d, {}).get("MemFree", 0))
        print(f"DDR node {d}: pack DDR tier {b / 1e9:.2f} GB, {f / 1e9:.2f} GB free"
              + ("" if f > b * 1.05 else " (does not fit)"))
    return 1 if short else 0


if __name__ == "__main__":
    sys.exit(main())
