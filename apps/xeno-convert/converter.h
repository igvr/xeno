// xeno-convert's machinery: the options, the records a conversion task produces, and the Converter that runs tasks
// on worker threads while one writer thread appends their records to the pack in submission order (the pack's layout
// is a function of the source alone, whatever the thread count).
#pragma once
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <regex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/json.h"
#include "core/trace.h"
#include "io/pack.h"
#include "io/safetensors.h"
#include "kernels/cpu/f4i.h"

namespace xeno {

struct ConvertArgs {
  std::string arch = "dsv4";
  std::string src, out;
  int nodes = 8;
  std::string experts = "f4";
  std::string drafter_experts = "f4";
  bool no_drafter = false;
  int layer_lo = 0, layer_hi = 1 << 30;
  bool stream = false, delete_shards = false;
  int threads = 0;
  std::vector<double> node_weights;  // expert row share per node (e.g. 0.85,1,1,1,1,1,1,1: node 0 hosts the OS)
  bool embed_file = false;           // token embeddings -> <pack>/embed.bin (read per token through a row cache)
  bool dry_run = false;              // headers only, sparse segments (PackWriter::set_sparse)
  bool ddr_tensors_set = false;      // --ddr-tensors given (also "none"): no DSV4.1 default
  std::vector<std::string> ddr_tensors;  // --ddr-tensors regexes
  // --engram-rows: per Engram layer, the only rows written (sorted, unique); layers absent here are written whole
  std::map<int, std::vector<int64_t>> engram_rows;
  // --engram-reuse: a directory whose engram_l<L>.bin of the right size is hard-linked instead of written
  std::string engram_reuse;
  bool gpu_attn = false;                 // the main layers' attention projections whole in gpu.bin
  bool o_split = true;                   // with gpu_attn: wo_b on the nodes, wo_a also per o group on the nodes
  std::vector<std::string> gpu_tensors;  // --gpu-tensors regexes: row-split linears whole in gpu.bin
};

// --dry-run: the record producers size their records (OutRec::nbytes) without reading or packing the source. Set once
// from the command line before any work.
extern bool g_dry;

// One tensor (or node slice) for the pack writer.
struct OutRec {
  std::string name;
  int seg;
  bool packed;
  WFmt fmt;
  int64_t N, K;
  std::string dtype;
  std::vector<int64_t> shape;
  std::vector<uint8_t> data;
  Json meta;
  size_t nbytes = 0;  // --dry-run: the record's size (data stays empty)
  size_t size() const { return g_dry ? nbytes : data.size(); }
};

// What goes to the pack's DDR tier: routed experts by key ("l12.e34", the expert plan's "ddr" list) and node tensors
// whose name matches a regex (--ddr-tensors). Filled before the first record is submitted.
struct DdrRule {
  std::set<std::string> experts;
  std::vector<std::regex> regex;
  bool matches(const std::string& name, int seg) const;
};

class Converter {
 public:
  explicit Converter(const ConvertArgs& a);
  ~Converter();
  PackWriter& writer() { return writer_; }
  const ConvertArgs& args() const { return args_; }

  // Submits a task producing records; the writer thread writes them in submission order. Blocks while 3 tasks per
  // worker are queued or unwritten (bounded memory: a task holds its node slices).
  void submit(std::function<std::vector<OutRec>()> fn);
  // Waits until everything submitted so far has been written.
  void flush();

  DdrRule ddr;
  // statistics of the expert records (any worker thread, under stat_mu)
  std::mutex stat_mu;
  std::map<std::string, double> fmt_bytes;
  F4iStats f4i;

 private:
  using Task = std::pair<uint64_t, std::function<std::vector<OutRec>()>>;
  void emit(OutRec& r);
  void work(int index);
  void write_loop();
  ConvertArgs args_;
  PackWriter writer_;
  std::vector<std::thread> workers_;
  std::thread writer_thread_;
  TracyLockable(std::mutex, mu_);
  std::condition_variable_any cv_, cv_ready_, cv_space_;
  std::deque<Task> tasks_;
  std::map<uint64_t, std::vector<OutRec>> done_;
  uint64_t next_id_ = 0, written_ = 0;
  bool stop_ = false;
};

// Record producers. Row ranges are [r0, r1) of the source matrix; slice_meta records them in the manifest.
std::vector<std::pair<int64_t, int64_t>> split_rows(int64_t N, int nn);  // 16-row granularity, balanced by panels
Json slice_meta(int64_t r0, int64_t r1, int64_t N);
OutRec raw_f32(const std::string& name, int seg, const StTensor& t);
OutRec raw_copy(const std::string& name, int seg, const StTensor& t, const uint8_t* src, int64_t rows, int64_t row_bytes,
                Json meta = Json());
// FP8 (e4m3 + e8m0 block scales) rows -> E8S: a scale per (panel, 32-K sub-block). Exact.
OutRec e8_rows(const std::string& name, int seg, const StTensor& w, const StTensor& s, int64_t r0, int64_t r1);
OutRec bf16_rows(const std::string& name, int seg, const StTensor& w, int64_t r0, int64_t r1);
OutRec f32_cols(const std::string& name, int seg, const StTensor& w, int64_t c0, int64_t c1);
// MXFP4 expert matrix rows as F4 or F4I (both exact); counted in cv's statistics
OutRec expert_rows(Converter& cv, const std::string& name, int seg, WFmt fmt, const StTensor& w, const StTensor& s,
                   int64_t r0, int64_t r1);
// The token embedding table as a row file (bf16, row-major): config fields embed_file / embed_rows / embed_dim.
void write_embed_file(const std::string& out, const StTensor& t, Json& cfg);

}  // namespace xeno
