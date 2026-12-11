// Dsv4Model: the public interface over its implementation (model/dsv4_impl.h).
#include "kernels/cuda/cuda_trace.h"
#include "model/dsv4_impl.h"

namespace xeno {

// the routed experts the CEEPUQ layer files replace
static std::function<bool(const PackTensorInfo&)> ceepuq_skip(const Dsv4Options& o) {
  if (o.ceepuq_dir.empty()) return {};
  // The layers load_ceepuq replaces: listed (or with a file) and inside [layer_lo, layer_hi]; each file is tested
  // once. An expert without records in its layer file (an exact expert of the recipe: ceepuq_layer_records) is not
  // replaced: the pack keeps it (F4I in the node segments, or gpu.bin).
  auto want = std::make_shared<std::vector<int>>(parse_ceepuq_layers(o.ceepuq_layers));
  auto have = std::make_shared<std::map<int, std::vector<uint8_t>>>();  // [l] → records per expert (empty: no file)
  const std::string dir = o.ceepuq_dir;
  const int lo = o.layer_lo, hi = o.layer_hi;
  return [=](const PackTensorInfo& t) {
    int l, e, len = -1;
    char w;
    if (sscanf(t.name.c_str(), "l%d.e%d.w%c%n", &l, &e, &w, &len) != 3 || len != (int)t.name.size() || w < '1' ||
        w > '3')
      return false;  // not a routed expert's matrix (shared experts, attention, the DSpark d<k>. blocks)
    if (l < lo || (hi >= 0 && l > hi)) return false;
    auto it = have->find(l);
    if (it == have->end()) it = have->emplace(l, ceepuq_layer_records(fmt::format("{}/L{}.ceepuq", dir, l))).first;
    const std::vector<uint8_t>& rec = it->second;
    if (rec.empty())
      return !want->empty() && std::count(want->begin(), want->end(), l) > 0;  // listed, no file: load_ceepuq's fatal
    if (!want->empty() && std::count(want->begin(), want->end(), l) == 0) return false;
    return e >= (int)rec.size() || rec[e] != 0;
  };
}

PackSkip dsv4_ceepuq_pack_skip(const Dsv4Options& o) {
  auto groups = std::make_shared<int>(0);  // the config's o groups (read at the first tensor that needs them)
  return [groups, ceepuq = ceepuq_skip(o), drafter = o.drafter](const PackTensorInfo& t, const Json& config) {
    // --no-drafter: the DSpark blocks (d<k>.) are not loaded either
    if (!drafter && t.name.size() > 2 && t.name[0] == 'd' && isdigit((unsigned char)t.name[1])) return true;
    int l, g, len = -1;  // a main layer's wo_a of one o group (xeno-gguf --o-split): the CPUs compute the last groups
    if (sscanf(t.name.c_str(), "l%d.attn.wo_a.g%d%n", &l, &g, &len) == 2 && len == (int)t.name.size()) {
      if (!*groups) *groups = Dsv4Config::from_hf(config["hf_config"]).o_groups;
      return g < *groups - kOCpuGroups;
    }
    return ceepuq && ceepuq(t);
  };
}

std::vector<int> dsv4_parse_layer_list(const std::string& s) { return parse_ceepuq_layers(s); }

std::string Dsv4Options::Hooks::describe() const {
  const Hooks d;
  std::string s;
  auto add = [&](bool differs, const std::string& what) {
    if (differs) s += (s.empty() ? "" : ", ") + what;
  };
  add(gpu_attn != d.gpu_attn, fmt::format("gpu_attn {}", gpu_attn));
  add(row_windows != d.row_windows, fmt::format("row_windows {:d}", row_windows));
  add(row_window_min_rows != d.row_window_min_rows, fmt::format("row_window_min_rows {}", row_window_min_rows));
  add(par_select != d.par_select, fmt::format("par_select {:d}", par_select));
  add(gpu_row_invariant != d.gpu_row_invariant, fmt::format("gpu_row_invariant {:d}", gpu_row_invariant));
  add(pipe_min_rows != d.pipe_min_rows, fmt::format("pipe_min_rows {}", pipe_min_rows));
  return s;
}

Dsv4Model::Dsv4Model(const Pack& pack, ThreadPool& pool, const Dsv4Options& opt) : opt_(opt), pack_(pack), pool_(pool) {
  cfg_ = Dsv4Config::from_hf(pack.config()["hf_config"]);
  impl_ = std::make_unique<Impl>(this, pack, pool, opt);
}
Dsv4Model::~Dsv4Model() = default;
int64_t Dsv4Model::max_seq() const { return impl_->max_seq; }
int Dsv4Model::max_forward_rows() const { return impl_->pipe_ok() ? impl_->f_max : impl_->T_max; }
void Dsv4Model::set_prefill_keep(int rows) { impl_->rowwin.prefill_keep = std::max(0, rows); }
int Dsv4Model::prefill_keep() const { return impl_->rowwin.prefill_keep; }
const MemFit& Dsv4Model::memory_fit() const { return impl_->fit; }
void Dsv4Model::forward(const int32_t* tokens, int n, int pos, float* logits, int n_out) {
  trace::gpu_trace_poll();
  impl_->forward(tokens, n, pos, logits, n_out);
}
void Dsv4Model::reset() { impl_->reset(); }
void Dsv4Model::tier_reset() { impl_->tier_reset(); }
int Dsv4Model::conversations() const { return impl_->gattn.dev ? impl_->gattn.dev->slots() : 1; }
void Dsv4Model::set_conv(int k) {
  if (k == 0 && impl_->conv.all.empty()) return;
  impl_->set_conv(k);
}
bool Dsv4Model::reserve(int64_t positions) { return impl_->reserve(positions); }
Dsv4Model::ContextMemory Dsv4Model::context_memory() const {
  ContextMemory cm;
  if (impl_->gattn.dev) {
    cm.budget = impl_->gattn.dev->context_budget();
    cm.used = impl_->gattn.dev->context_bytes();
    cm.conv = impl_->gattn.dev->slot_context_bytes();
    cm.per_position = impl_->gattn.dev->context_bytes_per_position();
  }
  return cm;
}
void Dsv4Model::forward_multi(const ConvStep* steps, int n) {
  trace::gpu_trace_poll();
  impl_->forward_multi(steps, n);
}
void Dsv4Model::row_stats(uint64_t* fed, uint64_t* run, uint64_t* kv_only) const {
  *fed = impl_->rowwin.fed;
  *run = impl_->rowwin.run;
  *kv_only = impl_->rowwin.kv;
}
int Dsv4Model::decoder_first_layer() const { return impl_->rowwin.dec0; }
void Dsv4Model::prefill_done(int64_t pos) {
  impl_->xpin_update();
  impl_->gpu_commit();
  impl_->gpu_follow(pos, 128);
  impl_->follow.n = 0, impl_->follow.next = 128;
}
int Dsv4Model::step_limit() const { return impl_->step_limit(); }
Dsv4Model::FollowState Dsv4Model::follow_state() const {
  FollowState f;
  f.on = !impl_->follow.heat.empty();
  f.fresh = impl_->follow.fresh;
  f.n = impl_->follow.n;
  f.next = impl_->follow.next;
  for (const auto& h : impl_->follow.heat)
    for (uint32_t x : h) f.pairs += x;
  return f;
}
void Dsv4Model::request_done() {
  impl_->gpu_report();
  impl_->rows_report();
  impl_->tier_report();
  impl_->tier_state_save_due();
}
void Dsv4Model::prefetch_next(const int32_t* tokens, int n) {
  Impl& I = *impl_;
  if (!I.eng.rows || n <= 0) return;
  XENO_CHECK(n <= I.f_max, "prefetch_next: {} tokens > the forward's rows {}", n, I.f_max);
  I.eng.next.assign(tokens, tokens + n);
}
bool Dsv4Model::engram_stats(EngramStats& s) const {
  if (!impl_->eng.rows) return false;
  s = impl_->eng.rows->stats();
  return true;
}
void Dsv4Model::prefill_span(int begin, int end, int n_out) { impl_->span_set(begin, end, n_out); }
bool Dsv4Model::state_complete() const { return !impl_->rowwin.owed; }
bool Dsv4Model::span_continues(int begin, int end, int n_out) const { return impl_->span_continues(begin, end, n_out); }
void Dsv4Model::set_recording(bool on) { impl_->recording = on; }
void Dsv4Model::rollback(int keep) { impl_->rollback(keep); }
void Dsv4Model::snapshot_save(int pos) { impl_->snapshot_save(pos); }
size_t Dsv4Model::state_size(int pos) { return impl_->state_size(pos); }
void Dsv4Model::state_export(int pos, uint8_t* dst) { impl_->state_export(pos, dst); }
bool Dsv4Model::state_import(int pos, const uint8_t* src, size_t bytes) { return impl_->state_import(pos, src, bytes); }
size_t Dsv4Model::state_delta_size(int pos, const uint8_t* b, size_t hb) { return impl_->state_delta_size(pos, b, hb); }
void Dsv4Model::state_export_delta(int pos, const uint8_t* b, size_t hb, uint8_t* dst) {
  impl_->state_export_delta(pos, b, hb, dst);
}
bool Dsv4Model::state_import_delta(int pos, const uint8_t* b, size_t bb, const uint8_t* d, size_t n) {
  return impl_->state_import_delta(pos, b, bb, d, n);
}
bool Dsv4Model::snapshot_restore(int pos) { return impl_->snapshot_restore(pos); }
int Dsv4Model::snapshot_slots() const { return Conversations::kSnapshots; }
bool Dsv4Model::has_drafter() const { return impl_->n_draft > 0; }
bool Dsv4Model::draft_confidence() const { return impl_->n_draft > 0 && (bool)impl_->drafter.conf; }
bool Dsv4Model::o_act_quant() const { return impl_->o_act_quant; }
void Dsv4Model::drafter_ingest(int pos0, int n) { impl_->drafter_ingest(pos0, n); }
int32_t Dsv4Model::logits_argmax(const float* logits_row) const { return impl_->logits_argmax(logits_row); }
void Dsv4Model::set_greedy_only(bool on) { impl_->head.greedy = on; }
DraftResult Dsv4Model::draft(int32_t tok, int pos, float temperature, uint64_t seed,
                             const std::function<bool(float)>* early, std::vector<float>* dist_reuse,
                             const std::function<bool(float)>* more) {
  return impl_->draft(tok, pos, temperature, seed, early, dist_reuse, more);
}
const float* Dsv4Model::main_hidden(int* t0, int* rows) const {
  *t0 = impl_->drafter.mh_t0;
  *rows = impl_->drafter.mh_rows;
  return impl_->n_draft ? impl_->drafter.mainh : nullptr;
}
void Dsv4Model::set_main_hidden(const float* rows, int n) {
  impl_->ingest_flush();
  const size_t row = (size_t)cfg_.dspark_target_layers.size() * cfg_.dim;
  const int keep =
      std::min(n, impl_->drafter.mh_rows);  // as a forward: the last mh_rows rows (drafter_ingest reads no others)
  impl_->drafter.mh_t0 = n - keep;
  memcpy(impl_->drafter.mainh, rows + (size_t)(n - keep) * row, (size_t)keep * row * 4);
}

}  // namespace xeno
