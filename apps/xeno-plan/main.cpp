// xeno-plan — place DeepSeek-V4.1-Flash's CEEPUQ routed experts: node memory (HBM) vs the DDR tier, the hottest ones
// exact on the GPU.
//
//   xeno-plan --ceepuq <CEEPUQ layer dir> --pack PACK --counts <pass-1 dir | calib.json> --node-gb G --ddr-gb G --out P
//             [--gpu-gb G --gpu-bw 580 --cpu-bw 1000 --gpu-ovh-us 20 --slack 0 --step-tokens 6]
//   xeno-plan --ceepuq-bpw 2.70 --pack PACK --node-gb G --ddr-gb G   (the same fit with modelled CEEPUQ layers, before pass 1)
//
// Time model: a step verifies T tokens (--step-tokens; default = the engine's speculative verify step, 6 = one token +
// a DSpark block of 5; 1 for plain decoding); an expert is read once per step however many of the T tokens pick it,
// so its expected bytes per step are hit(p) = 1 − (1 − p)^T times its size (p = selections per token).
#include <spdlog/spdlog.h>

#include "core/check.h"
#include "core/common.h"
#include "core/json.h"
#include "kernels/cpu/formats.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <sys/stat.h>

using namespace xeno;


// ---- CEEPUQ tiers (--ceepuq). DeepSeek-V4.1's routed experts at the recipe's 2.70 bpw are 184 GB against 128 GB of
// HBM in 8 nodes (+ attention, shared experts, Engram wkv, head, KV) and 64 GB of DDR: the CEEPUQ layer files must be
// split between node memory and the DDR tier. Exact bytes: the loader's own node split and slice sizes
// (model/ceepuq_place.h ceepuq_node_strips / ceepuq_layer_sizes, the pack's node weights), the pack's resident tensors without
// the routed experts the CEEPUQ files replace (model/dsv4.h dsv4_ceepuq_pack_skip), the compressed KV at --context with
// the shared-cache layout (model/dsv4_fit.h), --reserve-gb per node for activations / runtime (the engine measures
// its own: xeno reports the table at load; tests/test_dsv4_load_fit prints the measured per-node list for a pack at a
// chunk size: pass the measured list). Experts move to DDR coldest first (selections per token on the
// calibration set: the recipe's pass-1 layer_XX.json "experts"[e]["n"] / "tokens", or a calib.json of counts) until
// every node fits (model/dsv4_fit.h fit_ceepuq_ddr_coldest): the DDR-tier selections per token are then minimal for
// the bytes moved, as for the pack DDR tier above. Fatal, with the table, when the DDR nodes cannot take them.
//   xeno-plan --ceepuq <dir with L<l>.ceepuq> --pack <pack> --counts <pass-1 dir | calib.json> --node-gb G[,G...]
//             --ddr-gb G[,G...] [--sockets 2] [--context 1048576] [--reserve-gb G[,G...] (1.0)] [--engram-cache-rows 65536]
//             [--ddr-bw 100] --out <dir>/placement.json
// --ceepuq-bpw B [--ceepuq-layers 0-39]: no layer files yet — every listed layer's experts modelled at tile rate B
// (model/ceepuq_place.h ceepuq_layer_sizes_model: the recipe budget, e.g. 2.70), --counts / --out optional (without counts
// every expert has p = 0: the bytes moved are right, which experts is not). With a dry-run pack of the real checkpoint
// (xeno-convert --dry-run) this is the target's fit table before anything is converted.
// The pack's node segment + common copy is one allocation per node (core/pack.cpp load_direct, core/numa.h
// node_alloc_tiered: whole 1 GiB pages + a 2 MiB-page tail): its page rounding counts as segment padding, and the
// capacities lose the engine's runtime margin (192 MiB per node, as the loader's check).
// --node-gb: node memory available to the model per node (one value or one per node; e.g. `xeno topo` free HBM),
// --ddr-gb: per DDR node (socket; nodes n·sockets/nodes share socket n), --ddr-groups g0,g1,..: the DDR group of every
// node instead (one per node; groups 0..G-1 = the machine's DDR nodes in sorted order, as the engine maps them; --ddr-gb
// / --ddr-reserve-gb then take G values; e.g. SNC4 with all DIMMs on socket 1: 0,1,2,3,0,1,2,3), --ddr-bw: GB/s of DDR
// the decode streams the tier at (estimate printed). The engine reads the "ddr" list (Dsv4Options::ceepuq_plan:
// --ceepuq-plan, the pack's serve.json, or <ceepuq dir>/placement.json) and checks the fit again with the machine's free
// memory at load.
// --gpu-gb G: the GPU as a bandwidth partner for CEEPUQ layers too, the main planner's speed phase on the CEEPUQ
// byte model. Candidates by selections per token, hottest first; an expert goes to the GPU while the GPU holds it
// (G / its full MXFP4 size) and its layer's GPU time (ovh + Σ hit·F4 bytes / BW_gpu) stays within (1 + slack) × the
// CPU's remaining expert time (shared F4I + Σ hit·CEEPUQ bytes / BW_cpu; hit = 1 − (1 − p)^T per step of T tokens).
// A GPU expert then leaves the CEEPUQ set — no CEEPUQ slices, no HBM / DDR bytes — and runs exact (MXFP4) on the GPU: the
// plan's "gpu" list is for `xeno-convert --experts plan:<this file>`, which writes those experts' full matrices to
// gpu.bin only; the engine's loader keeps gpu.bin experts out of CEEPUQ (model/dsv4_ceepuq.cpp) and uploads them
// (setup_gpu "pack"; without a CUDA device they run on the CPU from the mapped gpu.bin, exact). DSV4.1-Flash: 12 MB of
// CEEPUQ per expert at 2.70 bpw, a 16 GB card holds ~800 (17.7 MB each as F4); the hottest 5 % of the experts carry far
// more than 5 % of the routed reads, those bytes leave the HBM stream.
#include "core/cli.h"
#include "io/pack.h"
#include "kernels/cpu/gemm_amx.h"
#include "kernels/cpu/gemv.h"
#include "kernels/cpu/ceepuq.h"
#include "kernels/cpu/ceepuq_gemv.h"
#include "model/dsv4.h"
#include "model/dsv4_config.h"
#include "model/dsv4_fit.h"
#include "model/ceepuq_place.h"
#include "model/moe_cpu.h"

namespace {

// "a,b,c" -> numbers (a CLI11 check below has validated the list)
std::vector<double> numbers(const std::string& s) {
  std::vector<double> v;
  size_t i = 0;
  while (i < s.size()) {
    const size_t j = std::min(s.find(',', i), s.size());
    v.push_back(std::stod(s.substr(i, j - i)));
    i = j + 1;
  }
  return v;
}
const CLI::Validator NumberList(
    [](std::string& s) -> std::string {
      try {
        if (numbers(s).empty()) return "empty list";
      } catch (...) {
        return "not a list of numbers: " + s;
      }
      return "";
    },
    "N[,N..]");

std::vector<double> gb_list(const std::string& s) {
  std::vector<double> v = numbers(s);
  for (double& x : v) x *= 1e9;
  return v;
}

// selections per token of every (layer, expert) of the CEEPUQ layers: [l] → [E]
std::map<int, std::vector<double>> load_counts(const std::string& src, const std::vector<int>& layers, int E) {
  std::map<int, std::vector<double>> p;
  struct stat st;
  XENO_CHECK(stat(src.c_str(), &st) == 0, "--counts {}: not found", src.c_str());
  if (S_ISDIR(st.st_mode)) {  // the recipe's pass-1 output: layer_XX.json
    for (int l : layers) {
      const std::string f = fmt::format("{}/layer_{:02}.json", src.c_str(), l);
      XENO_CHECK(file_exists(f), "--counts {}: no {} (pass 1 has not quantized layer {})", src.c_str(), f.c_str(), l);
      const Json j = Json::parse(read_file(f));
      const double tok = j.get_num("tokens", 0);
      XENO_CHECK(tok > 0 && j["experts"].is_object(), "{}: no tokens / experts", f.c_str());
      std::vector<double>& v = p[l];
      v.assign(E, 0);
      for (int e = 0; e < E; ++e) {
        const Json& x = j["experts"][std::to_string(e)];
        XENO_CHECK(x.is_object() && x["n"].is_number(), "{}: expert {} has no routed-token count", f.c_str(), e);
        v[e] = x["n"].num() / tok;
      }
    }
  } else {  // a calibration run's calib.json: "layer<L>": {"tokens", "experts": [{"count"}]}
    const Json j = Json::parse(read_file(src));
    for (int l : layers) {
      const Json& lj = j[fmt::format("layer{}", l)];
      XENO_CHECK(lj.is_object() && lj.get_num("tokens", 0) > 0 && lj["experts"].is_array() && (int)lj["experts"].size() == E,
             "{}: no counts for layer {} ({} experts)", src.c_str(), l, E);
      std::vector<double>& v = p[l];
      v.assign(E, 0);
      for (int e = 0; e < E; ++e) v[e] = lj["experts"][(size_t)e]["count"].num() / lj["tokens"].num();
    }
  }
  return p;
}

int ceepuq_main(int argc, char** argv) {
  std::string ddr_groups;
  std::string ceepuq_dir, pack_dir, counts, outp, node_gb, ddr_gb, model_layers, reserve_gb, plan_k, runtime_gb, ddr_reserve_gb;
  int plan_chunk = 0;
  double model_bpw = 0;
  int sockets = 2;
  int64_t max_seq = 0;
  double ddr_bw = 100, gpu_gb = 0, gpu_bw = 580, cpu_bw = 1000, gpu_ovh_us = 20, slack = 0;
  int step_tokens = 6;
  size_t engram_rows = size_t(1) << 16;  // the engine's default (--engram-cache-rows)
  CLI::App app{"xeno-plan: place DeepSeek-V4.1-Flash's CEEPUQ routed experts between node memory (HBM), the DDR tier and the GPU",
               "xeno-plan"};
  auto gb = [&](const std::string& name, std::string& v, const std::string& desc) {
    return app.add_option(name, v, desc)->check(NumberList)->type_name("G[,G..]");
  };
  app.add_option("--ceepuq", ceepuq_dir, "CEEPUQ layer directory (xeno-ceepuq-import)")->check(CLI::ExistingDirectory);
  app.add_option("--ceepuq-bpw", model_bpw, "model the CEEPUQ layers at B bits per weight (before pass 1)")->check(CLI::PositiveNumber);
  app.add_option("--ceepuq-layers", model_layers, "with --ceepuq-bpw: the modelled layers (default: all)")->type_name("LIST");
  app.add_option("--plan-k", plan_k, "the allocation plan (recipe/allocate.py)")->check(CLI::ExistingFile);
  app.add_option("--pack", pack_dir, "the pack (a dry-run pack is enough)")->required()->check(CLI::ExistingDirectory);
  app.add_option("--counts", counts, "routed-token counts: pass-1 directory or calib.json")->check(CLI::ExistingPath);
  app.add_option("--out", outp, "the placement plan to write");
  gb("--node-gb", node_gb, "node memory per node: one value or one per node")->required();
  gb("--ddr-gb", ddr_gb, "DDR per DDR group: one value or one per group")->required();
  app.add_option("--ddr-groups", ddr_groups, "DDR group of every node (default: by socket)")->check(NumberList)->type_name("N,..");
  app.add_option("--sockets", sockets, "DDR groups when --ddr-groups is not given")->check(CLI::PositiveNumber)->capture_default_str();
  app.add_option("--context", max_seq, "KV positions to fit (default: the model's)")->check(CLI::NonNegativeNumber);
  gb("--reserve-gb", reserve_gb, "activations / runtime per node (default 1.0)");
  gb("--runtime-gb", runtime_gb, "what the process takes after the fit check, per node");
  gb("--ddr-reserve-gb", ddr_reserve_gb, "free DDR kept for the OS, per DDR group");
  app.add_option("--prefill-chunk", plan_chunk, "the engine's prefill chunk (default: its own)")->check(CLI::NonNegativeNumber);
  app.add_option("--engram-cache-rows", engram_rows, "the engine's --engram-cache-rows")->check(CLI::PositiveNumber)->capture_default_str();
  app.add_option("--ddr-bw", ddr_bw, "DDR read rate, GB/s")->check(CLI::PositiveNumber)->capture_default_str();
  app.add_option("--gpu-gb", gpu_gb, "GPU memory for exact experts")->check(CLI::NonNegativeNumber);
  app.add_option("--gpu-bw", gpu_bw, "GPU expert read rate, GB/s")->check(CLI::PositiveNumber)->capture_default_str();
  app.add_option("--cpu-bw", cpu_bw, "CPU expert read rate, GB/s")->check(CLI::PositiveNumber)->capture_default_str();
  app.add_option("--gpu-ovh-us", gpu_ovh_us, "GPU call overhead per step, us")->check(CLI::NonNegativeNumber)->capture_default_str();
  app.add_option("--slack", slack, "slack of the time model")->check(CLI::NonNegativeNumber)->capture_default_str();
  app.add_option("--step-tokens", step_tokens, "tokens a decode step verifies (1 = plain decoding)")->check(CLI::PositiveNumber)
      ->capture_default_str();
  CLI11_PARSE(app, argc, argv);
  // --plan-k: the allocation plan (recipe/allocate.py, "layers": one character per expert) before
  // pass 1 has written the layer files: a digit = CEEPUQ modelled at that K, 'x' / 'g' = exact experts the pack holds
  // (node segments / gpu.bin). The pack must be the one built from that plan (xeno-convert --experts plan:<it>
  // [--dry-run]): it holds the exact experts only.
  // A 't' is a CEEPUQ expert of per-region rates (rowalloc); its code bits per weight are in "bpw": {layer: [E]}.
  std::map<int, std::string> kplan;
  std::map<int, std::vector<double>> kbpw;
  if (!plan_k.empty()) {
    const Json pj = Json::parse(read_file(plan_k));
    XENO_CHECK(pj["layers"].is_object(), "{}: no \"layers\"", plan_k.c_str());
    for (auto& [l, v] : pj["layers"].obj()) {
      int li = 0;
      XENO_CHECK(CLI::detail::lexical_cast(l, li), "{}: layer \"{}\" is not a number", plan_k.c_str(), l.c_str());
      kplan[li] = v.str();
    }
    if (pj["bpw"].is_object())
      for (auto& [l, v] : pj["bpw"].obj()) {
        int li = 0;
        XENO_CHECK(CLI::detail::lexical_cast(l, li) && v.is_array(), "{}: bpw of layer \"{}\"", plan_k.c_str(), l.c_str());
        for (size_t i = 0; i < v.size(); ++i) kbpw[li].push_back(v[i].num());
      }
    XENO_CHECK(model_bpw == 0 && gpu_gb == 0, "--plan-k fixes every expert's rate and the GPU experts: no --ceepuq-bpw / --gpu-gb");
  }
  const bool model = model_bpw > 0 || !kplan.empty();
  XENO_CHECK((model ? ceepuq_dir.empty() : !ceepuq_dir.empty() && !counts.empty() && !outp.empty()) && !pack_dir.empty() &&
             !node_gb.empty() && !ddr_gb.empty(),
         "usage: xeno-plan --ceepuq DIR --pack PACK --counts <pass-1 dir | calib.json> --node-gb G[,G...] --ddr-gb G[,G...] "
         "[--sockets 2] [--context N] [--reserve-gb G[,G...]] [--engram-cache-rows 65536] [--ddr-bw 100] "
         "[--gpu-gb G --gpu-bw 580 --cpu-bw 1000 --gpu-ovh-us 20 --slack 0 --step-tokens 6] --out plan.json\n"
         "       xeno-plan --ceepuq-bpw B [--ceepuq-layers a-b] --pack PACK --node-gb G --ddr-gb G [--counts ...] [--out ...] ...");
  // the pack as the engine builds it (the replaced routed experts dropped), mapped: nothing is read but the manifest
  Dsv4Options o;
  o.ceepuq_dir = model ? std::string("(model)") : ceepuq_dir;
  Json hf0 = Json::parse(read_file(pack_dir + "/manifest.json"))["config"]["hf_config"];
  if (model) o.ceepuq_layers = model_layers.empty() ? fmt::format("0-{}", (long long)hf0["num_hidden_layers"].i64() - 1) : model_layers;
  // (--plan-k: nothing to skip — the plan's pack does not hold the CEEPUQ-coded experts, and its exact ones stay)
  Pack pack(pack_dir, LoadMode::Mmap, kplan.empty() ? dsv4_ceepuq_pack_skip(o) : PackSkip{});
  const Dsv4Config c = Dsv4Config::from_hf(pack.config()["hf_config"]);
  const int nn = pack.nnodes(), E = c.n_experts, D = c.dim, I = c.moe_inter;
  if (max_seq <= 0) max_seq = c.max_positions;
  std::vector<double> node_w;
  if (pack.config()["node_weights"].is_array())
    for (auto& v : pack.config()["node_weights"].arr()) node_w.push_back(v.num());
  std::vector<int> dgroup(nn);
  for (int n = 0; n < nn; ++n) dgroup[n] = n * sockets / nn;
  if (!ddr_groups.empty()) {
    std::vector<int> g;
    for (double x : numbers(ddr_groups)) {
      XENO_CHECK(x >= 0 && x == (int)x, "--ddr-groups {}: whole numbers", ddr_groups.c_str());
      g.push_back((int)x);
    }
    XENO_CHECK((int)g.size() == nn, "--ddr-groups: {} values (one per node)", nn);
    int ng = 0;
    for (int n = 0; n < nn; ++n) dgroup[n] = g[n], ng = std::max(ng, dgroup[n] + 1);
    sockets = ng;  // from here on "sockets" = DDR groups
  }
  XENO_CHECK(!ddr_groups.empty() || (sockets >= 1 && nn % sockets == 0), "--sockets {} does not divide the pack's {} nodes", sockets, nn);
  std::vector<double> ncap = gb_list(node_gb), dcap = gb_list(ddr_gb);
  if (ncap.size() == 1) ncap.assign(nn, ncap[0]);
  if (dcap.size() == 1) dcap.assign(sockets, dcap[0]);
  XENO_CHECK((int)ncap.size() == nn && (int)dcap.size() == sockets, "--node-gb: 1 or {} values, --ddr-gb: 1 or {} values", nn,
         sockets);
  if (reserve_gb.empty()) {
    reserve_gb = "1.0";
    fprintf(stderr, "xeno-plan --ceepuq: no --reserve-gb, 1.0 GB per node for activations — measure the pack's at the chunk "
                    "size (tests/test_dsv4_load_fit prints the list; DSV4.1-Flash: 0.157 at chunk 256)\n");
  }
  std::vector<double> reserve = gb_list(reserve_gb);  // activations / runtime per node (bytes)
  if (reserve.size() == 1) reserve.assign(nn, reserve[0]);
  XENO_CHECK((int)reserve.size() == nn, "--reserve-gb: 1 or {} values", nn);
  // --runtime-gb (per node) / --ddr-reserve-gb (per DDR group, socket order): what the process takes after the engine's
  // fit check besides the items (worker scratch, heap growth, libraries, kernel) and the free buffer kept for the OS on
  // DDR; both go into placement.json for the engine's own check (model/ceepuq_place.h CeepuqPlacement::runtime)
  std::vector<double> runtime = runtime_gb.empty() ? std::vector<double>(nn, 0.0) : gb_list(runtime_gb);
  if (runtime.size() == 1) runtime.assign(nn, runtime[0]);
  XENO_CHECK((int)runtime.size() == nn, "--runtime-gb: 1 or {} values", nn);
  std::vector<double> ddr_res = ddr_reserve_gb.empty() ? std::vector<double>(sockets, 0.0) : gb_list(ddr_reserve_gb);
  if (ddr_res.size() == 1) ddr_res.assign(sockets, ddr_res[0]);
  XENO_CHECK((int)ddr_res.size() == sockets, "--ddr-reserve-gb: 1 or {} values", sockets);
  // CEEPUQ layers: the loader's split and slice sizes
  std::vector<int> s13, s2;
  ceepuq_node_strips(I, D, nn, node_w, s13, s2);
  std::vector<CeepuqLayerSizes> layers;
  std::vector<int> lids;
  const std::vector<int> mlist = model ? dsv4_parse_layer_list(o.ceepuq_layers) : std::vector<int>();
  for (int l = 0; l < c.n_layers; ++l) {
    const std::string path = fmt::format("{}/L{}.ceepuq", ceepuq_dir.c_str(), l);
    if (model ? std::count(mlist.begin(), mlist.end(), l) == 0 : !file_exists(path)) continue;
    std::vector<uint8_t> keep(E, 1);  // experts only in the pack's GPU segment keep it (model/dsv4_ceepuq.cpp)
    const std::vector<uint8_t> has = model ? std::vector<uint8_t>() : ceepuq_layer_records(path);
    for (int e = 0; e < E; ++e) {
      const std::string w1 = fmt::format("l{}.e{}.w1", l, e);
      const bool gpu = pack.has_in(w1, kSegGpu) && !pack.has_in(w1, 0);
      keep[e] = !gpu && (has.empty() || has[e]);  // no record: an exact expert, the pack's (model/dsv4_ceepuq.cpp)
      if (!has.empty() && !has[e])
        XENO_CHECK(gpu || pack.has_in(w1, 0), "{} has no record for expert {} and the pack does not hold it", path.c_str(), e);
    }
    if (!kplan.empty()) {
      XENO_CHECK(kplan.count(l) && (int)kplan[l].size() == E, "{}: layer {} needs {} characters", plan_k.c_str(), l, E);
      std::vector<double> rate(E, 0.0);
      for (int e = 0; e < E; ++e) {
        const char ch = kplan[l][e];
        const std::string w1 = fmt::format("l{}.e{}.w1", l, e);
        const bool on_gpu = pack.has_in(w1, kSegGpu), on_node = pack.has_in(w1, 0);
        if (ch == 'g') XENO_CHECK(on_gpu && !on_node, "plan: l{}.e{} is 'g' but the pack does not hold it in gpu.bin only", l, e);
        else if (ch == 'x') XENO_CHECK(on_node, "plan: l{}.e{} is 'x' but the pack's node segments do not hold it", l, e);
        else {
          XENO_CHECK(((ch >= '2' && ch <= '4') || ch == 't') && !on_gpu && !on_node,
                 "plan: l{}.e{} is '{}' (CEEPUQ) but the pack holds it — build the pack from this plan", l, e, ch);
          if (ch == 't') {
            XENO_CHECK(kbpw.count(l) && (int)kbpw[l].size() == E && kbpw[l][e] >= ceepuq::kMinK && kbpw[l][e] <= ceepuq::kMaxK,
                   "{}: l{}.e{} is 't' without its bpw in [{}, {}]", plan_k.c_str(), l, e, ceepuq::kMinK, ceepuq::kMaxK);
            rate[e] = kbpw[l][e];
          } else {
            rate[e] = ch - '0';
          }
        }
      }
      layers.push_back(ceepuq_layer_sizes_model(l, E, D, I, s13, s2, rate));
    } else {
      layers.push_back(model ? ceepuq_layer_sizes_model(l, E, D, I, s13, s2, keep, model_bpw)
                             : ceepuq_layer_sizes(l, path, E, D, I, s13, s2, keep, node_w));
    }
    lids.push_back(l);
  }
  XENO_CHECK(!layers.empty(), "{}: no L<l>.ceepuq layer files", ceepuq_dir.c_str());
  std::map<int, std::vector<double>> p;
  if (counts.empty())
    for (int l : lids) p[l].assign(E, 0.0);
  else p = load_counts(counts, lids, E);
  // the fit: pack (4 KiB-aligned tensors, as the loader compacts them), KV, reserve, CEEPUQ (all in node memory first)
  MemFit f;
  f.init(nn);
  const double margin = double(size_t(192) << 20);  // the loader's runtime margin (model/dsv4_load_fit.cpp fit_build)
  for (int n = 0; n < nn; ++n) {
    f.ddr_group[n] = dgroup[n];
    f.hbm_cap[n] = ncap[n] - margin;
  }
  for (int g = 0; g < sockets; ++g) f.ddr_cap[g] = dcap[g], f.ddr_reserve[g] = ddr_res[g];
  const bool dry = pack.config().get_bool("dry_run", false);
  double dry_f4i = 0;  // a dry-run pack's resident F4I tensors: sized at their escape-free floor (xeno-convert --dry-run)
  pack.for_each([&](const PackTensorInfo& ti) {
    if (ti.dropped || ti.seg == kSegGpu) return;
    const double b = (double)ti.bytes, pad = (double)((ti.bytes + 4095) / 4096 * 4096 - ti.bytes);
    if (dry && ti.packed && ti.fmt == WFmt::F4I) dry_f4i += b;
    if (ti.ddr) {
      f.ddr_pack[ti.seg] += b + pad;
      return;
    }
    for (int n = 0; n < nn; ++n)
      if (ti.seg == kSegCommon || ti.seg == n) {
        f.hbm[n][dsv4_fit_item(ti.name)] += b;
        f.hbm[n][kFitPad] += pad;
      }
  });
  // the head's int8 copy the engine makes at load (head_q8_fit) beside each node's bf16 head slice
  pack.for_each([&](const PackTensorInfo& ti) {
    if (!ti.dropped && ti.name == "head" && ti.packed && ti.fmt == WFmt::BF16 && ti.seg >= 0 && ti.seg < nn && !ti.ddr)
      f.hbm[ti.seg][kFitEmbedHead] += (double)dsv4_head_q8_bytes(ti.N, ti.K);
  });
  // the node allocation [segment | common] in the loader's pages (whole 1 GiB pages + a 2 MiB-page tail): its rounding
  for (int n = 0; n < nn; ++n) {
    double held = 0;
    for (int i = 0; i < kFitItems; ++i) held += f.hbm[n][i];
    f.hbm[n][kFitPad] += (double)pack_alloc_rounding((size_t)held);
  }
  // a pack whose attention is the GPU's (its tensors in the GPU segment only) keeps the KV state on the device: the
  // engine allocates no host caches (and cannot fall back to CPU attention inside this plan)
  const bool gpu_attn = pack.has_in("l0.attn.wq_b", kSegGpu) && !pack.has_in("l0.attn.wq_b", 0);
  const double kv = gpu_attn ? 0.0 : (double)dsv4_comp_kv_bytes(c, 0, c.n_layers - 1, max_seq) / nn;
  for (int n = 0; n < nn; ++n) {
    f.hbm[n][kFitKv] = kv;
    f.hbm[n][kFitAct] = reserve[n];
    f.hbm[n][kFitRuntime] = runtime[n];
    f.hbm[n][kFitCeepuq] = (double)ceepuq::align_up(sizeof(ceepuq::DecodeConsts)) + (double)layers.size() * ceepuq_basis_bytes(D, I);
  }
  {
    // the forwards of the engine at the plan's chunk (else its default): two micro-chunks with the GPU's attention
    // (Dsv4Model::max_forward_rows)
    const int chunk = plan_chunk > 0 ? plan_chunk : default_prefill_chunk();
    const int rows = gpu_attn && chunk > kDecodeMaxT ? 2 * chunk : chunk;
    f.ddr_shared += dsv4_ddr_shared_bytes(c, pack.config(), engram_rows, rows);
  }
  // the tiers' size-class padding (the loader's, model/ceepuq_place.h ceepuq_tier_pad), with a DDR tier
  bool any_ddr = false;
  for (int n = 0; n < nn; ++n) any_ddr = any_ddr || f.ddr_group[n] >= 0;
  if (any_ddr) ceepuq_tier_pad(layers, nn, MoeTier::kSpare, MoeTier::kExactClasses);
  std::vector<CeepuqCand> cands;
  double ceepuq_total = 0;
  for (const CeepuqLayerSizes& ls : layers)
    for (int e = 0; e < E; ++e) {
      if (!ls.keep[e]) continue;
      CeepuqCand x;
      x.l = ls.l, x.e = e, x.p = p.at(ls.l)[e];
      x.bytes.resize(nn);
      for (int n = 0; n < nn; ++n) x.bytes[n] = (double)ls.node_bytes(e, n);
      cands.push_back(std::move(x));
    }
  // ---- the GPU's experts (--gpu-gb): hottest first within each layer's time budget, then out of the CEEPUQ set
  std::vector<std::pair<int, int>> gpu_sel;
  double gpu_bytes = 0, gpu_sel_tok = 0;
  if (gpu_gb > 0) {
    XENO_CHECK(!counts.empty(), "--gpu-gb needs --counts (the hottest experts are chosen by selections per token)");
    const double f4_bytes = (double)packed_bytes(WFmt::F4, I, D) * 2 + (double)packed_bytes(WFmt::F4, D, I);  // gpu.bin: F4 full
    const double shared_bytes = f4_bytes;  // the shared expert (F4I ≈ F4 bytes), read once per step on the CPU
    auto hit = [&](double pr) { return 1.0 - std::pow(std::max(0.0, 1.0 - pr), step_tokens); };
    std::map<int, double> cpu_t, gpu_t;  // µs per step per layer
    for (const CeepuqLayerSizes& ls : layers) cpu_t[ls.l] = shared_bytes / (cpu_bw * 1e3), gpu_t[ls.l] = 0;
    for (const CeepuqCand& x : cands) {
      double b = 0;
      for (double y : x.bytes) b += y;
      cpu_t[x.l] += hit(x.p) * b / (cpu_bw * 1e3);
    }
    std::vector<size_t> order(cands.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return cands[a].p > cands[b].p; });
    const int gpu_cap = (int)(gpu_gb * 1e9 / f4_bytes);
    std::vector<uint8_t> on_gpu(cands.size(), 0);
    for (size_t i : order) {
      if ((int)gpu_sel.size() >= gpu_cap) break;
      const CeepuqCand& x = cands[i];
      double b = 0;
      for (double y : x.bytes) b += y;
      const double h = hit(x.p), dg = h * f4_bytes / (gpu_bw * 1e3), dc = h * b / (cpu_bw * 1e3);
      const double g_now = gpu_t[x.l] > 0 ? gpu_t[x.l] : gpu_ovh_us;  // the layer's first GPU expert pays the overhead
      if (g_now + dg > (1 + slack) * (cpu_t[x.l] - dc)) continue;
      gpu_t[x.l] = g_now + dg;
      cpu_t[x.l] -= dc;
      on_gpu[i] = 1;
      gpu_sel.push_back({x.l, x.e});
      gpu_bytes += f4_bytes;
      gpu_sel_tok += x.p;
    }
    std::sort(gpu_sel.begin(), gpu_sel.end());
    std::vector<CeepuqCand> rest;
    for (size_t i = 0; i < cands.size(); ++i)
      if (!on_gpu[i]) rest.push_back(cands[i]);
    cands.swap(rest);
  }
  for (const CeepuqCand& x : cands)
    for (int n = 0; n < nn; ++n) {
      f.hbm[n][kFitCeepuq] += x.bytes[n];
      ceepuq_total += x.bytes[n];
    }
  // the CEEPUQ tiers' spare DDR slots (MoeTier::classify / finish: the engine moves experts between the tiers by use)
  for (int n = 0; n < nn; ++n) {
    if (f.ddr_group[n] < 0) continue;
    std::vector<std::array<size_t, 3>> sz;
    std::vector<size_t> caps;
    for (const CeepuqLayerSizes& ls : layers)
      for (int e = 0; e < E; ++e) {
        if (!ls.keep[e]) continue;
        const std::array<size_t, 3> b = {ls.sz[((size_t)e * 3) * nn + n], ls.sz[((size_t)e * 3 + 1) * nn + n],
                                         ls.sz[((size_t)e * 3 + 2) * nn + n]};
        if (b[0] && b[1] && b[2]) sz.push_back(b), caps.push_back(ls.node_bytes(e, n));
      }
    if (!sz.empty()) f.ddr_ceepuq[n] += (double)MoeTier::spare_bytes(sz, caps, MoeTier::kSpare);
  }
  const int moved = fit_ceepuq_ddr_coldest(f, cands);
  const std::string title = fmt::format("DSV4.1 memory fit, {} CEEPUQ layers{}, max_seq {}", layers.size(),
                                   !kplan.empty() ? " (modelled from the allocation plan)"
                                                  : model ? fmt::format(" (modelled at {:.2f} bpw)", model_bpw).c_str() : "",
                                   (long long)max_seq);
  f.note = fmt::format("capacities: --node-gb − the loader's {:.0f} MiB margin; activations: --reserve-gb {}{}", margin / (1 << 20),
                  reserve_gb.c_str(), dry ? "; pack: dry run (xeno-convert --dry-run)" : "");
  if (dry_f4i > 0)
    f.note += fmt::format("; {:.3f} GB of resident F4I experts (layers not CEEPUQ) counted at the escape-free floor: the converted "
                     "pack's are larger (escapes), re-plan on it", dry_f4i / 1e9);
  const std::string table = f.table(title.c_str());
  printf("%s", table.c_str());
  const std::string v = f.violations();
  {  // totals: node memory, DDR, both, against the capacities
    double hb = 0, hc = 0, db = 0, dc = 0;
    for (int n = 0; n < nn; ++n) hb += f.node_total(n), hc += f.hbm_cap[n];
    for (int g = 0; g < sockets; ++g) db += f.group_total(g), dc += f.ddr_cap[g];
    printf("totals: node memory %.3f of %.3f GB, DDR %.3f of %.3f GB, together %.3f of %.3f GB (margin %.3f GB)\n", hb / 1e9,
           hc / 1e9, db / 1e9, dc / 1e9, (hb + db) / 1e9, (hc + dc) / 1e9, (hc + dc - hb - db) / 1e9);
  }
  if (model && outp.empty()) {
    if (!v.empty()) printf("does not fit:\n%s", v.c_str());
    int moved_ = 0;
    double mb = 0;
    for (const CeepuqCand& x : cands)
      if (x.ddr) {
        ++moved_;
        for (double y : x.bytes) mb += y;
      }
    printf("CEEPUQ experts (modelled): %zu (%.2f GB), %d into the DDR tier (%.2f GB)%s\n", cands.size(), ceepuq_total / 1e9, moved_,
           mb / 1e9, counts.empty() ? " — no --counts: which experts is arbitrary" : "");
    return v.empty() ? 0 : 1;
  }
  if (!v.empty())
    fatal("the model does not fit with {} of {} CEEPUQ experts in the DDR tier:\n{}(a lower-bpw recipe, a smaller "
          "--context / --reserve-gb / --engram-cache-rows, or more memory)", moved, cands.size(), v.c_str());
  // the plan
  Json plan = Json::object();
  plan["kind"] = "ceepuq_placement";
  plan["nodes"] = (int64_t)nn;
  Json nw = Json::array();
  for (double x : node_w) nw.push_back(Json(x));
  plan["node_weights"] = nw;
  plan["ceepuq_dir"] = ceepuq_dir;
  plan["pack"] = pack_dir;
  plan["counts"] = counts;
  Json dl = Json::array();
  double ddr_bytes = 0, ddr_sel = 0, ddr_mb_tok = 0, all_sel = 0;
  for (const CeepuqCand& x : cands) {
    all_sel += x.p;
    if (!x.ddr) continue;
    dl.push_back(Json(fmt::format("l{}.e{}", x.l, x.e)));
    double b = 0;
    for (double y : x.bytes) b += y;
    ddr_bytes += b;
    ddr_sel += x.p;
    ddr_mb_tok += x.p * b / 1e6;
  }
  plan["ddr"] = dl;
  {  // the GPU's experts, and what xeno-convert --experts plan:<this> needs: the pack's expert format as the default,
     // no per-expert formats ("ddr" above is the CEEPUQ tier, which the converter ignores for a ceepuq_placement plan)
    Json gl = Json::array();
    for (const auto& [l, e] : gpu_sel) gl.push_back(Json(fmt::format("l{}.e{}", l, e)));
    plan["gpu"] = gl;
    plan["default"] = pack.config().get_str("expert_format", "f4i");
    plan["experts"] = Json::object();
  }
  Json sm = Json::object();
  sm["max_seq"] = max_seq;
  {
    Json rj = Json::array(), dj = Json::object();
    for (double x : runtime) rj.push_back(Json(x / 1e9));
    for (int g = 0; g < sockets; ++g) dj[std::to_string(g)] = ddr_res[g] / 1e9;
    sm["runtime_gb"] = rj;
    sm["ddr_reserve_gb"] = dj;
    sm["reserve_gb"] = reserve_gb;
    if (plan_chunk) sm["chunk"] = (int64_t)plan_chunk;
  }
  sm["gpu_experts"] = (int64_t)gpu_sel.size();
  sm["gpu_bytes"] = gpu_bytes;
  sm["gpu_selections_per_token"] = gpu_sel_tok;
  sm["ceepuq_experts"] = (int64_t)cands.size();
  sm["ceepuq_bytes"] = ceepuq_total;
  sm["ddr_experts"] = (int64_t)moved;
  sm["ddr_bytes"] = ddr_bytes;
  sm["ddr_selections_per_token"] = ddr_sel;
  sm["selections_per_token"] = all_sel;
  sm["ddr_mb_per_token"] = ddr_mb_tok;
  sm["ddr_us_per_token"] = ddr_mb_tok * 1e6 / (ddr_bw * 1e9) * 1e6;
  Json nodes = Json::array();
  for (int n = 0; n < nn; ++n) {
    Json nj = Json::object();
    for (int i = 0; i < kFitItems; ++i)
      if (f.hbm[n][i] > 0) nj[fit_item_name(i)] = f.hbm[n][i];
    nj["ddr_ceepuq"] = f.ddr_ceepuq[n];
    nj["node_total"] = f.node_total(n);
    nj["capacity"] = f.hbm_cap[n];
    nodes.push_back(nj);
  }
  sm["nodes"] = nodes;
  plan["summary"] = sm;
  FILE* fo = fopen(outp.c_str(), "wb");
  XENO_CHECK(fo, "cannot write {}", outp.c_str());
  const std::string s = plan.dump(1);
  fwrite(s.data(), 1, s.size(), fo);
  fclose(fo);
  printf("CEEPUQ experts: %zu (%.2f GB), %d coldest into the DDR tier (%.2f GB): %.2f of %.1f selections per token, "
         "%.1f MB per token, ~%.0f us per token at %.0f GB/s of DDR\n", cands.size(), ceepuq_total / 1e9, moved,
         ddr_bytes / 1e9, ddr_sel, all_sel, ddr_mb_tok, ddr_mb_tok * 1e6 / (ddr_bw * 1e9) * 1e6, ddr_bw);
  if (gpu_gb > 0)
    printf("GPU experts: %zu hottest (%.2f GB as F4 in gpu.bin, exact) carrying %.2f of %.1f selections per token (%.1f%%); "
           "build the pack with xeno-convert --experts plan:%s\n", gpu_sel.size(), gpu_bytes / 1e9, gpu_sel_tok,
           all_sel + gpu_sel_tok, 100 * gpu_sel_tok / std::max(all_sel + gpu_sel_tok, 1e-30), outp.c_str());
  printf("wrote %s\n", outp.c_str());
  return 0;
}

}  // namespace

int main(int argc, char** argv) { return ceepuq_main(argc, argv); }
