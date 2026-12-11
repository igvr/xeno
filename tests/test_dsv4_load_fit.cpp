// The engine's memory accounting of a pack without running it (model/dsv4_fit.h). Constructs Dsv4Model on the pack
// mapped (nothing of the pack becomes resident; a dry-run pack's segments are holes) with Dsv4Options::accounting (the
// fit check only warns: this host's free memory is not the target's) and prints:
//   * the pack's resident bytes per node from the manifest (what a direct load holds; the DDR tier on --sockets DDR
//     nodes, the target's layout; the routed experts of --ceepuq-layers dropped as CEEPUQ-replaced);
//   * the model's load-time fit table (logged at the end of loading): the activation arenas, window rings and
//     compressor states it allocates for the real config at --prefill-chunk, the compressed KV at --context, the
//     Engram row caches;
//   * the measured activations per node (the placement plan's reserve) and the KV / DDR row cache bytes.
// Checked: the KV bytes equal dsv4_comp_kv_bytes at the model's max_seq and the DDR row caches dsv4_ddr_shared_bytes
// at its forward rows (the planner's formulas). With a dry-run pack of the real checkpoint (xeno-convert --dry-run)
// this is the exact non-CEEPUQ part of the target's fit table on any machine; run it on the target for the
// per-thread buffers (they scale with the threads per node). Never runs a forward: a dry-run pack's weights are zeros.
//   build/tests/test_dsv4_load_fit <pack> [--context N] [--prefill-chunk N] [--ceepuq-layers 0-39] [--no-drafter]
//                                  [--sockets 2]
// Exit code 0 when the formulas agree.
#include <fmt/format.h>

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "core/check.h"
#include "core/common.h"
#include "io/pack.h"
#include "model/dsv4.h"
#include "model/dsv4_fit.h"
#include "platform/numa.h"
#include "platform/threadpool.h"

using namespace xeno;

int main(int argc, char** argv) {
  XENO_CHECK(argc >= 2,
             "usage: test_dsv4_load_fit <pack> [--context N] [--prefill-chunk N] [--ceepuq-layers 0-39] "
             "[--no-drafter] [--sockets N]");
  const std::string dir = argv[1];
  Dsv4Options o;
  o.max_seq = 1 << 20;
  o.max_chunk = 512;
  o.accounting = true;
  int sockets = 2;
  for (int i = 2; i < argc; ++i) {
    const std::string s = argv[i];
    auto next = [&]() -> std::string {
      XENO_CHECK(i + 1 < argc, "missing value for {}", s);
      return argv[++i];
    };
    if (s == "--context")
      o.max_seq = std::stoi(next());
    else if (s == "--prefill-chunk")
      o.max_chunk = std::stoi(next());
    else if (s == "--ceepuq-layers")
      o.ceepuq_layers = next();
    else if (s == "--no-drafter")
      o.drafter = false;
    else if (s == "--sockets")
      sockets = std::stoi(next());
    else
      fatal("unknown argument {}", s);
  }
  // the CEEPUQ-replaced routed experts: dropped from the pack's accounting (their bytes are the placement plan's;
  // Dsv4Options::accounting allocates their activation buffers)
  Dsv4Options po = o;
  if (!o.ceepuq_layers.empty()) po.ceepuq_dir = "/nonexistent";
  Pack pack(dir, LoadMode::Mmap, dsv4_ceepuq_pack_skip(po));
  const int nn = pack.nnodes();
  // the pack's resident bytes per node by item, as a direct load holds them: every non-dropped node / common tensor,
  // 4 KiB tensor alignment as padding; DDR-tier tensors per node
  MemFit f;
  f.init(nn);
  for (int n = 0; n < nn; ++n) f.ddr_group[n] = n * sockets / nn;  // the target's DDR nodes (this host may have none)
  double dropped = 0, gpu = 0;
  pack.for_each([&](const PackTensorInfo& ti) {
    if (ti.seg == kSegGpu) {
      gpu += (double)ti.bytes;
      return;
    }
    if (ti.dropped) {
      dropped += (double)ti.bytes;
      return;
    }
    const double pad = (double)((ti.bytes + 4095) / 4096 * 4096 - ti.bytes);
    if (ti.ddr) {
      f.ddr_pack[ti.seg] += (double)ti.bytes + pad;
      return;
    }
    for (int n = 0; n < nn; ++n)
      if (ti.seg == kSegCommon || ti.seg == n) {
        f.hbm[n][dsv4_fit_item(ti.name)] += (double)ti.bytes;
        f.hbm[n][kFitPad] += pad;
      }
  });
  const std::string title = fmt::format("{}: resident pack bytes per node (manifest{})", dir,
                                        pack.config().get_bool("dry_run", false) ? ", dry run" : "");
  printf("%s", f.table(title.c_str()).c_str());
  double tot = 0, tot_ddr = 0;
  for (int n = 0; n < nn; ++n) tot += f.node_total(n);  // node memory only (the DDR tier is on the DDR groups)
  for (int g = 0; g < sockets; ++g) tot_ddr += f.group_total(g);
  printf(
      "  pack resident: %.3f GB node memory + %.3f GB DDR tier; %.3f GB dropped (CEEPUQ-replaced), %.3f GB GPU-only\n",
      tot / 1e9, tot_ddr / 1e9, dropped / 1e9, gpu / 1e9);
  ThreadPool pool(topology());
  printf("threads per node: %d\n", pool.node_threads(0));
  Dsv4Model model(pack, pool, o);  // logs the engine's fit table at the end of loading
  printf("model loaded: max_seq %lld, chunk %d (the engine's table above: activations / KV / Engram cache measured)\n",
         (long long)model.max_seq(), o.max_chunk);
  const MemFit& mf = model.memory_fit();
  std::string res;
  double act = 0;
  int bad = 0;
  const double kv = (double)dsv4_comp_kv_bytes(model.config(), 0, model.config().n_layers - 1, model.max_seq()) / nn;
  for (int n = 0; n < nn; ++n) {
    res += fmt::format("{}{:.3f}", n ? "," : "", mf.hbm[n][kFitAct] / 1e9 + 0.0005);  // rounded up to the MB
    act += mf.hbm[n][kFitAct];
    if (o.layer_lo == 0 && o.layer_hi < 0 && mf.hbm[n][kFitKv] != kv) {
      printf("FAIL node %d: engine KV %.0f B, planner formula %.0f B\n", n, mf.hbm[n][kFitKv], kv);
      ++bad;
    }
  }
  const bool eng = pack.config()["engram_tables"].is_object();
  const double shared =
      dsv4_ddr_shared_bytes(model.config(), pack.config(), o.engram_cache_rows, model.max_forward_rows());
  if (std::abs(shared - mf.ddr_shared) > 0.5) {
    printf("FAIL DDR row caches (Engram, embedding): engine %.0f B, planner formula %.0f B\n", mf.ddr_shared, shared);
    ++bad;
  }
  printf(
      "activations / rings: %.3f GB in all at context %lld, prefill chunk %d; per node (GB, the placement plan's "
      "reserve): %s%s\n",
      act / 1e9, (long long)model.max_seq(), o.max_chunk, res.c_str(),
      eng ? fmt::format("; Engram cache rows {}", o.engram_cache_rows).c_str() : "");
  printf("compressed KV %.3f GB per node, Engram / embedding row caches %.3f GB (DDR, interleaved)%s\n", kv / 1e9,
         mf.ddr_shared / 1e9, bad ? "" : ": the planner's formulas agree");
  return bad ? 1 : 0;
}
