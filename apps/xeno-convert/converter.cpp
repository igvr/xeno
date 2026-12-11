#include "converter.h"

#include <fmt/format.h>

#include <cstdio>
#include <cstring>

#include "core/check.h"
#include "core/common.h"
#include "kernels/cpu/formats.h"

namespace xeno {

bool g_dry = false;

bool DdrRule::matches(const std::string& name, int seg) const {
  if (seg < 0) return false;
  static const std::regex re_exp(R"(^([ld]\d+\.e\d+)\.w[123]$)");
  std::smatch m;
  if (!experts.empty() && std::regex_match(name, m, re_exp) && experts.count(m[1])) return true;
  for (auto& re : regex)
    if (std::regex_search(name, re)) return true;
  return false;
}

// ---- the work queue

Converter::Converter(const ConvertArgs& a) : args_(a), writer_(a.out, a.nodes) {
  writer_.set_sparse(a.dry_run);
  const int nt = a.threads > 0 ? a.threads : (int)std::thread::hardware_concurrency();
  for (int i = 0; i < nt; ++i) workers_.emplace_back([this, i] { work(i); });
  writer_thread_ = std::thread([this] { write_loop(); });
}

Converter::~Converter() {
  flush();
  {
    std::lock_guard<LockableBase(std::mutex)> lk(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  cv_ready_.notify_all();
  for (auto& t : workers_) t.join();
  writer_thread_.join();
}

void Converter::submit(std::function<std::vector<OutRec>()> fn) {
  std::unique_lock<LockableBase(std::mutex)> lk(mu_);
  {
    ZoneScopedN("wait: convert queue space");
    cv_space_.wait(lk, [&] { return next_id_ - written_ < workers_.size() * 3; });
  }
  const uint64_t id = next_id_++;
  tasks_.push_back({id, std::move(fn)});
  cv_.notify_one();
}

void Converter::flush() {
  ZoneScopedN("wait: convert flush");
  std::unique_lock<LockableBase(std::mutex)> lk(mu_);
  cv_space_.wait(lk, [&] { return written_ == next_id_; });
}

void Converter::emit(OutRec& r) {
  const bool to_ddr = ddr.matches(r.name, r.seg);
  const void* d = g_dry ? nullptr : r.data.data();
  if (r.packed) writer_.add_packed(r.name, r.seg, r.fmt, r.N, r.K, d, r.size(), r.meta, to_ddr);
  else writer_.add_raw(r.name, r.seg, r.dtype, r.shape, d, r.size(), r.meta, to_ddr);
}

void Converter::work(int index) {
  const std::string name = fmt::format("convert {}", index);
  trace::name_thread(name.c_str());
  for (;;) {
    Task t;
    {
      std::unique_lock<LockableBase(std::mutex)> lk(mu_);
      cv_.wait(lk, [&] { return stop_ || !tasks_.empty(); });
      if (tasks_.empty()) return;
      t = std::move(tasks_.front());
      tasks_.pop_front();
    }
    std::vector<OutRec> recs;
    {
      ZoneScopedN("convert task");
      recs = t.second();
    }
    {
      std::lock_guard<LockableBase(std::mutex)> lk(mu_);
      done_[t.first] = std::move(recs);
    }
    cv_ready_.notify_all();
  }
}

void Converter::write_loop() {
  trace::name_thread("pack writer");
  for (;;) {
    std::vector<OutRec> recs;
    {
      std::unique_lock<LockableBase(std::mutex)> lk(mu_);
      cv_ready_.wait(lk, [&] { return done_.count(written_) || (stop_ && written_ == next_id_); });
      if (!done_.count(written_)) return;
      recs = std::move(done_[written_]);
      done_.erase(written_);
    }
    {
      ZoneScopedN("write records");
      for (auto& r : recs) emit(r);
    }
    {
      std::lock_guard<LockableBase(std::mutex)> lk(mu_);
      ++written_;
    }
    cv_space_.notify_all();
  }
}

// ---- record producers

std::vector<std::pair<int64_t, int64_t>> split_rows(int64_t N, int nn) {
  const int64_t P = ceil_div<int64_t>(N, 16);
  std::vector<std::pair<int64_t, int64_t>> r;
  for (int n = 0; n < nn; ++n) {
    const int64_t p0 = P * n / nn, p1 = P * (n + 1) / nn;
    r.push_back({std::min(N, p0 * 16), std::min(N, p1 * 16)});
  }
  return r;
}

void write_embed_file(const std::string& out, const StTensor& t, Json& cfg) {
  XENO_CHECK(t.dtype == DType::BF16 && t.shape.size() == 2, "embedding must be a 2-D bf16 tensor");
  const std::string path = out + "/embed.bin";
  FILE* f = fopen(path.c_str(), "wb");
  XENO_CHECK(f, "cannot create {}", path);
  XENO_CHECK(fwrite(t.data, 1, t.bytes, f) == t.bytes, "write {}", path);
  fclose(f);
  cfg["embed_file"] = "embed.bin";
  cfg["embed_rows"] = t.shape[0];
  cfg["embed_dim"] = t.shape[1];
}

Json slice_meta(int64_t r0, int64_t r1, int64_t N) {
  Json m = Json::object();
  m["row0"] = r0;
  m["row1"] = r1;
  m["rows_total"] = N;
  return m;
}

OutRec raw_f32(const std::string& name, int seg, const StTensor& t) {
  OutRec r;
  r.name = name;
  r.seg = seg;
  r.packed = false;
  r.dtype = "f32";
  r.shape = t.shape;
  if (g_dry) {
    r.nbytes = 4;
    for (int64_t d : t.shape) r.nbytes *= (size_t)d;
    return r;
  }
  auto v = t.to_f32();
  r.data.resize(v.size() * 4);
  memcpy(r.data.data(), v.data(), r.data.size());
  return r;
}

OutRec raw_copy(const std::string& name, int seg, const StTensor& t, const uint8_t* src, int64_t rows, int64_t row_bytes,
                Json meta) {
  OutRec r;
  r.name = name;
  r.seg = seg;
  r.packed = false;
  r.dtype = dtype_name(t.dtype);
  r.shape = t.shape;
  r.shape[0] = rows;
  if (g_dry) r.nbytes = (size_t)(rows * row_bytes);
  else r.data.assign(src, src + rows * row_bytes);
  r.meta = meta;
  return r;
}

namespace {
OutRec packed_rec(const std::string& name, int seg, WFmt fmt, int64_t N, int64_t K, Json meta = Json()) {
  OutRec r;
  r.name = name;
  r.seg = seg;
  r.packed = true;
  r.fmt = fmt;
  r.N = N;
  r.K = K;
  if (g_dry) r.nbytes = packed_bytes(fmt, N, K);
  else r.data.resize(packed_bytes(fmt, N, K));
  r.meta = meta;
  return r;
}
}  // namespace

OutRec e8_rows(const std::string& name, int seg, const StTensor& w, const StTensor& s, int64_t r0, int64_t r1) {
  const int64_t K = w.shape[1];
  XENO_CHECK(w.dtype == DType::F8_E4M3, "{}: expected fp8 got {}", name, dtype_name(w.dtype));
  const int64_t sbr = ceil_div<int64_t>(w.shape[0], s.shape[0]), sbc = ceil_div<int64_t>(K, s.shape[1]);
  XENO_CHECK(s.dtype == DType::F8_E8M0 && sbc % 128 && ceil_div(w.shape[0], sbr) == s.shape[0] && ceil_div(K, sbc) == s.shape[1],
             "{}: {}x{} blocks need e8m0 scales [{}][{}] (got {} [{}][{}]; 128-column blocks are DeepSeek-V4's)", name, sbr,
             sbc, ceil_div(w.shape[0], sbr), ceil_div(K, sbc), dtype_name(s.dtype), s.shape[0], s.shape[1]);
  OutRec r = packed_rec(name, seg, WFmt::E8S, r1 - r0, K, slice_meta(r0, r1, w.shape[0]));
  if (!g_dry) pack_e8s(r.data.data(), w.data + r0 * K, s.data, r1 - r0, K, sbr, sbc, r0);
  return r;
}

OutRec bf16_rows(const std::string& name, int seg, const StTensor& w, int64_t r0, int64_t r1) {
  const int64_t K = w.shape[1];
  if (g_dry) return packed_rec(name, seg, WFmt::BF16, r1 - r0, K, slice_meta(r0, r1, w.shape[0]));
  std::vector<uint16_t> tmp((r1 - r0) * K);
  if (w.dtype == DType::BF16) {
    memcpy(tmp.data(), w.data + r0 * K * 2, tmp.size() * 2);
  } else {
    auto f = w.to_f32();
    for (int64_t i = 0; i < (int64_t)tmp.size(); ++i) tmp[i] = f32_to_bf16(f[r0 * K + i]);
  }
  OutRec r = packed_rec(name, seg, WFmt::BF16, r1 - r0, K, slice_meta(r0, r1, w.shape[0]));
  pack_bf16(r.data.data(), tmp.data(), r1 - r0, K);
  return r;
}

OutRec f32_cols(const std::string& name, int seg, const StTensor& w, int64_t c0, int64_t c1) {
  const int64_t N = w.shape[0], K = w.shape[1];
  Json m = Json::object();
  m["col0"] = c0;
  m["col1"] = c1;
  if (g_dry) return packed_rec(name, seg, WFmt::F32, N, c1 - c0, m);
  auto f = w.to_f32();
  std::vector<float> tmp(N * (c1 - c0));
  for (int64_t r = 0; r < N; ++r)
    for (int64_t c = c0; c < c1; ++c) tmp[r * (c1 - c0) + (c - c0)] = f[r * K + c];
  OutRec r = packed_rec(name, seg, WFmt::F32, N, c1 - c0, m);
  pack_f32(r.data.data(), tmp.data(), N, c1 - c0);
  return r;
}

OutRec expert_rows(Converter& cv, const std::string& name, int seg, WFmt fmt, const StTensor& w, const StTensor& s,
                   int64_t r0, int64_t r1) {
  const int64_t N = w.shape[0], K = w.shape[1] * 2;  // codes are packed 2 per byte
  XENO_CHECK(s.shape[1] * 32 == K, "{}: scale shape mismatch", name);
  const uint8_t* codes = w.data + r0 * (K / 2);
  const uint8_t* sc = s.data + r0 * (K / 32);
  if (g_dry) {  // F4I: the escape-free floor (its real size depends on the data)
    OutRec r = packed_rec(name, seg, fmt, r1 - r0, K, slice_meta(r0, r1, N));
    std::lock_guard<std::mutex> lk(cv.stat_mu);
    cv.fmt_bytes[wfmt_name(fmt)] += r.size();
    return r;
  }
  if (fmt == WFmt::F4I) {  // exact; the size depends on the escapes
    OutRec r;
    r.name = name, r.seg = seg, r.packed = true, r.fmt = fmt, r.N = r1 - r0, r.K = K, r.meta = slice_meta(r0, r1, N);
    F4iStats st;
    r.data = pack_f4i(codes, sc, r1 - r0, K, &st);
    std::lock_guard<std::mutex> lk(cv.stat_mu);
    cv.f4i.lanes += st.lanes, cv.f4i.escaped += st.escaped, cv.f4i.panels += st.panels, cv.f4i.wide += st.wide;
    cv.fmt_bytes[wfmt_name(fmt)] += r.data.size();
    return r;
  }
  XENO_CHECK(fmt == WFmt::F4, "{}: expert format {} (f4 or f4i)", name, wfmt_name(fmt));
  OutRec r = packed_rec(name, seg, fmt, r1 - r0, K, slice_meta(r0, r1, N));
  pack_f4(r.data.data(), codes, sc, r1 - r0, K);
  std::lock_guard<std::mutex> lk(cv.stat_mu);
  cv.fmt_bytes[wfmt_name(fmt)] += r.data.size();
  return r;
}

}  // namespace xeno
