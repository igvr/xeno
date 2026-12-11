#!/usr/bin/env bash
# Prepares a Xeon CPU Max host for the xeno engine: once per boot, as root, before the engine loads a pack.
#
#   sudo scripts/setup-host.sh [options] [pack dir]
#
#   --dry-run              print what would be done, change nothing (no root needed)
#   --user USER            who runs the engine: gets the power-profile knobs and the DSA queues (default: $SUDO_USER)
#   --plan FILE            CEEPUQ placement plan (default: the pack's serve.json, else <ceepuq dir>/placement.json)
#   --ceepuq DIR           CEEPUQ layer files (default: the pack's serve.json)
#   --ceepuq-layers LIST   as the engine's --ceepuq-layers (default: the pack's serve.json)
#   --extra-pages N        1 GiB pages added on every node's memory node (default 0)
#   --nic-queues N         combined RX/TX queues per network port (default 8; 0 = leave them)
#   --dsa-wq MODE          DSA work queues: auto (default), dedicated, shared, off (leave them)
#   --dsa-nwq N            dedicated work queues per device (--dsa-wq dedicated; default: as auto)
#
# Environment: XENO_BIN, the directory of the xeno binaries (default build/apps in this repository).
#
# Steps: flat-mode HBM onlined as system RAM (daxctl), swap / NUMA balancing / reclaim / THP settings, the performance
# governor and the top uncore clock, the power-profile knobs handed to USER (`xeno power grant`), CAP_SYS_RAWIO on the
# binaries, NIC queues trimmed, page cache dropped and memory compacted, the pack's 1 GiB pages reserved per node
# (scripts/hugepage_plan.py), DSA user work queues. Without a pack no pages are reserved (and pools left from another
# pack stay). Persistent changes: /etc/security/limits.d/90-xeno.conf (unlimited locked memory).
set -euo pipefail
shopt -s nullglob
. "$(dirname "$0")/lib.sh"

dry=0 user=${SUDO_USER:-} plan='' ceepuq='' layers='' layers_set=0 extra=0 nic_queues=8 dsa_mode=auto dsa_nwq='' pack=''
usage() { sed -n '2,/^set -euo/{/^set -euo/d;s/^# \{0,1\}//;p}' "$0"; exit "${1:-0}"; }
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) dry=1 ;;
    --user) user=$2; shift ;;
    --plan) plan=$2; shift ;;
    --ceepuq) ceepuq=$2; shift ;;
    --ceepuq-layers) layers=$2; layers_set=1; shift ;;
    --extra-pages) extra=$2; shift ;;
    --nic-queues) nic_queues=$2; shift ;;
    --dsa-wq) dsa_mode=$2; shift ;;
    --dsa-nwq) dsa_nwq=$2; shift ;;
    -h | --help) usage ;;
    -*) echo "unknown option $1" >&2; usage 2 ;;
    *) [ -z "$pack" ] || usage 2; pack=$1 ;;
  esac
  shift
done
case "$dsa_mode" in auto | dedicated | shared | off) ;; *) die "--dsa-wq: auto, dedicated, shared or off" ;; esac
[ -z "$pack" ] || [ -f "$pack/manifest.json" ] || die "$pack: not a pack (no manifest.json)"
if [ $dry = 0 ]; then
  [ "$(id -u)" = 0 ] || die "run as root (sudo), or with --dry-run"
  pgrep -x 'xeno|xeno-server' > /dev/null && die "a xeno process is running: stop it first (its pages and queues)"
fi
xeno=$XENO_BIN/xeno
[ -x "$xeno" ] || echo "WARNING: $xeno is not built (XENO_BIN): no topology map, no page reservation, no power grant"

# Side effects go through these two: printed instead under --dry-run
run() {
  if [ $dry = 1 ]; then echo "  would run: $*"; else "$@"; fi
}
put() {  # put VALUE FILE...
  local v=$1 f
  shift
  [ $# -gt 0 ] || return 0
  if [ $dry = 1 ]; then
    echo "  would write '$v' to $1${2:+ (and $(($# - 1)) more)}"
    return 0
  fi
  for f in "$@"; do echo "$v" > "$f" 2> /dev/null || echo "WARNING: cannot write '$v' to $f"; done
}

echo "== memory mode"
# Flat mode (1LM with DIMMs): the firmware marks the HBM special-purpose and the kernel makes dax devices of it. It
# goes online in ZONE_NORMAL (--no-movable): 1 GiB pages come only from there. Booting with efi=nosoftreserve does
# the same.
if compgen -G "/sys/bus/dax/devices/dax*" > /dev/null; then
  if command -v daxctl > /dev/null; then
    devs=$(daxctl list -D 2> /dev/null | python3 -I -c '
import json, sys
t = sys.stdin.read().strip()
d = json.loads(t) if t else []
print(" ".join(x["chardev"] for x in (d if isinstance(d, list) else [d]) if x.get("mode") == "devdax"))') || devs=
    for dev in $devs; do
      echo "$dev: HBM online as system RAM"
      run daxctl reconfigure-device --mode=system-ram --no-movable "$dev" ||
        run daxctl reconfigure-device --mode=system-ram "$dev"
    done
    [ -n "$devs" ] || echo "dax devices already online"
  else
    echo "WARNING: dax devices (flat-mode HBM) but no daxctl (package ndctl / daxctl): the HBM stays offline"
  fi
fi
memonly=0
for d in /sys/devices/system/node/node*; do
  [ -n "$(tr -d '\n' < "$d/cpulist")" ] || memonly=$((memonly + 1))
done
if [ $memonly -gt 0 ]; then
  echo "flat mode: $memonly memory-only node(s)"
elif grep -q "CPU Max" /proc/cpuinfo && dmidecode -t memory 2> /dev/null | grep -qE "^\s+Type: DDR5" &&
  ! compgen -G "/sys/bus/dax/devices/dax*" > /dev/null; then
  # DIMMs and no HBM node at all: the HBM is a memory-side cache
  echo "WARNING: DDR5 DIMMs but no HBM nodes: the BIOS looks like 2LM (cache mode). Set Memory Configuration ->"
  echo "         Memory Map -> Volatile Memory Mode = 1LM for flat mode."
else
  echo "every node has cores (HBM-only or DDR-only)"
fi

echo "== topology"
map=$(mktemp)
trap 'rm -f "$map"' EXIT
if [ -x "$xeno" ]; then
  "$xeno" topo
  "$xeno" topo --map > "$map"
fi

echo "== kernel memory settings"
run swapoff -a
put 0 /proc/sys/kernel/numa_balancing /proc/sys/vm/zone_reclaim_mode
put madvise /sys/kernel/mm/transparent_hugepage/enabled
put defer+madvise /sys/kernel/mm/transparent_hugepage/defrag
# MGLRU thrash protection: with min_ttl_ms > 0 kswapd calls the OOM killer when a node cannot keep that young a
# working set above its watermark, and the engine fills the HBM nodes with unswappable memory on purpose.
[ -e /sys/kernel/mm/lru_gen/min_ttl_ms ] && put 0 /sys/kernel/mm/lru_gen/min_ttl_ms
# Locked memory: the Engram row cache registers io_uring buffers and the allocators mlock node memory. Applies from
# the next login (a running shell: prlimit --pid $$ --memlock=unlimited).
limits=/etc/security/limits.d/90-xeno.conf
if [ ! -f $limits ]; then
  if [ $dry = 1 ]; then
    echo "  would write $limits (memlock unlimited)"
  else
    printf '* soft memlock unlimited\n* hard memlock unlimited\n' > $limits
    echo "memlock: $limits written (from the next login)"
  fi
fi
# HugeTLB vmemmap optimisation before any page is reserved: a 1 GiB page then keeps 4 KiB of its 16 MiB of struct
# pages. In flat mode the HBM's struct pages live in DDR, so this returns about 1 GiB of DDR per socket. Pages
# reserved before it keep their arrays.
put 1 /proc/sys/vm/hugetlb_optimize_vmemmap

echo "== power"
put performance /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
# HBM bandwidth scales with the uncore (mesh) clock: pinned at its top. Directories: package_XX_die_YY (MSR driver)
# or uncoreNN (TPMI). The engine's power profile lowers it while idle once the knobs are granted.
run modprobe intel_uncore_frequency 2> /dev/null || true
for d in /sys/devices/system/cpu/intel_uncore_frequency/*; do
  [ -f "$d/initial_max_freq_khz" ] || continue
  top=$(cat "$d/initial_max_freq_khz")
  put "$top" "$d/max_freq_khz"
  put "$top" "$d/min_freq_khz"
done
if [ -z "$user" ]; then
  echo "power profile: no user (--user, or run under sudo): knobs stay root's"
elif [ -x "$xeno" ]; then
  run "$xeno" power grant "$user" || true
fi

echo "== capabilities"
# The idxd driver maps a dedicated work queue's portal only for CAP_SYS_RAWIO; a rebuild drops the capability.
for b in xeno xeno-server; do
  [ -f "$XENO_BIN/$b" ] && run setcap cap_sys_rawio=ep "$XENO_BIN/$b"
done

if [ "$nic_queues" -gt 0 ]; then
  echo "== network queues"
  # Each RX descriptor pins a page for good, allocated wherever the driver ran at boot (an HBM node is as likely as
  # any): 100+ queues of 512 descriptors hold ~200 MB. A host serving one HTTP API needs few. The rings are rebuilt
  # under a policy for the port's own node.
  for i in /sys/class/net/*; do
    [ -e "$i/device/numa_node" ] || continue
    dev=${i##*/}
    cur=$(ethtool -l "$dev" 2> /dev/null | awk '/^Current/ {c = 1} c && /^Combined:/ {print $2; exit}')
    [ -n "$cur" ] && [ "$cur" -gt "$nic_queues" ] 2> /dev/null || continue
    node=$(cat "$i/device/numa_node")
    bind=()
    if [ "$node" -ge 0 ] && [ -n "$(cat "/sys/devices/system/node/node$node/cpulist" 2> /dev/null)" ]; then
      bind=(numactl --membind="$node" --cpunodebind="$node")
    fi
    if run "${bind[@]}" ethtool -L "$dev" combined "$nic_queues"; then
      echo "$dev: $cur -> $nic_queues queues"
    else
      echo "WARNING: $dev: ethtool -L combined $nic_queues failed (still $cur queues)"
    fi
  done
fi

echo "== 1 GiB pages"
put 3 /proc/sys/vm/drop_caches
put 1 /proc/sys/vm/compact_memory
# Free pages parked on the per-CPU lists are not in MemFree: each read of stat_refresh decays them once
[ $dry = 1 ] || for _ in $(seq 16); do cat /proc/sys/vm/stat_refresh > /dev/null 2>&1 || true; done
if [ -z "$pack" ]; then
  echo "no pack: no pages reserved"
elif [ ! -s "$map" ]; then
  echo "no topology map ($xeno topo --map): no pages reserved"
else
  args=(--pack "$pack" --map "$map" --extra "$extra")
  [ -n "$plan" ] && args+=(--plan "$plan")
  [ -n "$ceepuq" ] && args+=(--ceepuq "$ceepuq")
  [ $layers_set = 1 ] && args+=(--ceepuq-layers "$layers")
  [ $dry = 1 ] || args+=(--apply)
  python3 -I "$(dirname "$0")/hugepage_plan.py" "${args[@]}" || echo "WARNING: some pools are short (see above)"
fi
h=/sys/kernel/mm/hugepages/hugepages-1048576kB
[ -d $h ] && echo "1 GiB pages: $(cat $h/nr_hugepages) reserved, $(cat $h/free_hugepages) free"

echo "== DSA work queues"
# One group per device with all its engines and enough user WQs for the submitters it serves: the physical cores of
# its node over the devices on that node (one device per SNC4 quadrant), every online core over all devices when the
# node is unknown. A device has max_work_queues WQs sharing max_work_queues_size entries. Modes:
#   auto       dedicated WQs (MOVDIR64B), as few as give every WQ the same number of submitters:
#              per = ceil(cores / max_wqs), nwq = ceil(cores / per), size = max_size / nwq. Submitters of one WQ share
#              its entries through the engine's credit counter (platform/dsa.h).
#   dedicated  --dsa-nwq dedicated WQs (default: as auto)
#   shared     one shared WQ of max_size entries (ENQCMD: the device accepts or rejects each descriptor); needs the
#              kernel's user ENQCMD support (enqcmd in /proc/cpuinfo)
# User WQs need the idxd driver and intel_iommu=on,sm_on (the device walks the process page tables).
cores_of_node() {  # cores_of_node KERNEL_NODE DEVICES
  python3 -I - "$1" "$2" << 'EOF'
import glob, os, sys
node, ndev = int(sys.argv[1]), max(1, int(sys.argv[2]))
def cpus(s):
    r = []
    for p in filter(None, s.strip().split(",")):
        a, _, b = p.partition("-")
        r += range(int(a), int(b or a) + 1)
    return r
def cores(cl):  # the lowest SMT sibling stands for its core
    reps = set()
    for c in cl:
        p = f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list"
        reps.add(min(cpus(open(p).read())) if os.path.exists(p) else c)
    return len(reps)
p = f"/sys/devices/system/node/node{node}/cpulist"
cl = cpus(open(p).read()) if node >= 0 and os.path.exists(p) else []
if cl:
    on_node = sum(open(f).read().strip() == str(node) for f in glob.glob("/sys/bus/dsa/devices/dsa[0-9]*/numa_node"))
    print(max(1, -(-cores(cl) // max(1, on_node))))
else:
    print(max(1, -(-cores(cpus(open("/sys/devices/system/cpu/online").read())) // ndev)))
EOF
}
if [ "$dsa_mode" = off ]; then
  echo "left as they are (--dsa-wq off)"
elif ! compgen -G "/sys/bus/dsa/devices/dsa[0-9]*" > /dev/null; then
  echo "no DSA devices (modprobe idxd; the BIOS must enable the accelerators): the engine copies with cores"
else
  grep -q "sm_on" /proc/cmdline || echo "WARNING: intel_iommu=on,sm_on missing from the kernel command line"
  if [ "$dsa_mode" = shared ] && ! grep -qw enqcmd /proc/cpuinfo; then
    echo "WARNING: no enqcmd flag (kernel without user ENQCMD): a shared WQ would fault, using auto"
    dsa_mode=auto
  fi
  ndev=$(compgen -G "/sys/bus/dsa/devices/dsa[0-9]*" | wc -l)
  for dev in /sys/bus/dsa/devices/dsa[0-9]*; do
    d=${dev##*/}
    maxwq=$(cat "$dev/max_work_queues" 2> /dev/null || echo 8)
    maxsz=$(cat "$dev/max_work_queues_size" 2> /dev/null || echo 128)
    cores=$(cores_of_node "$(cat "$dev/numa_node")" "$ndev")
    per=$(((cores + maxwq - 1) / maxwq))
    nwq=$(((cores + per - 1) / per))
    [ "$dsa_mode" = dedicated ] && [ -n "$dsa_nwq" ] && nwq=$dsa_nwq
    [ "$nwq" -gt "$maxwq" ] && nwq=$maxwq
    [ "$nwq" -lt 1 ] && nwq=1
    if [ "$dsa_mode" = shared ]; then
      layout="1 shared WQ x $maxsz entries for $cores submitters"
    else
      layout="$nwq dedicated WQs x $((maxsz / nwq)) entries for $cores submitters"
    fi
    echo "$d (node $(cat "$dev/numa_node")): $layout"
    [ $dry = 1 ] && continue
    # A device is configured while disabled: its WQs and then itself unbound
    if [ "$(cat "$dev/state")" = enabled ]; then
      for wq in "$dev"/wq*; do
        [ "$(cat "$wq/state")" = enabled ] || continue
        echo "${wq##*/}" > /sys/bus/dsa/drivers/user/unbind 2> /dev/null ||
          echo "${wq##*/}" > /sys/bus/dsa/drivers/idxd/unbind 2> /dev/null || true
      done
      echo "$d" > /sys/bus/dsa/drivers/idxd/unbind || true
    fi
    for e in "$dev"/engine*; do echo 0 > "$e/group_id"; done
    i=0
    for wq in "$dev"/wq*; do
      if { [ "$dsa_mode" = shared ] && [ $i = 0 ]; } || { [ "$dsa_mode" != shared ] && [ $i -lt "$nwq" ]; }; then
        echo 0 > "$wq/group_id"
        if [ "$dsa_mode" = shared ]; then
          # a shared WQ needs a threshold below its size, or the user driver refuses to bind it
          echo "$maxsz" > "$wq/size"; echo shared > "$wq/mode"; echo $((maxsz - 1)) > "$wq/threshold"
        else
          echo $((maxsz / nwq)) > "$wq/size"; echo dedicated > "$wq/mode"
        fi
        echo user > "$wq/type"; echo "xeno$i" > "$wq/name"; echo 10 > "$wq/priority"
        echo 1 > "$wq/block_on_fault" 2> /dev/null || true
        # the bus matches a WQ to its driver by this attribute (bind fails with ENODEV without it)
        echo user > "$wq/driver_name" 2> /dev/null || true
      else
        echo 0 > "$wq/size" 2> /dev/null || true
      fi
      i=$((i + 1))
    done
    echo "$d" > /sys/bus/dsa/drivers/idxd/bind
    for wq in "$dev"/wq*; do
      [ "$(cat "$wq/size")" -gt 0 ] && { echo "${wq##*/}" > /sys/bus/dsa/drivers/user/bind 2> /dev/null || true; }
    done
  done
  if [ $dry = 0 ]; then
    # The engine opens the queues as USER; anyone may when no user is known
    if [ -n "$user" ]; then
      chown "$user" /dev/dsa/wq* 2> /dev/null || true
    else
      chmod 666 /dev/dsa/wq* 2> /dev/null || true
    fi
    wqs=(/dev/dsa/wq*)
    echo "enabled user WQs: ${wqs[*]##*/}"
  fi
fi
