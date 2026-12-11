// Profiling with Tracy (https://github.com/wolfpld/tracy). Use its macros directly:
//   ZoneScoped / ZoneScopedN("name")   a zone for the enclosing scope
//   ZoneValue(x), ZoneTextF(...)       annotate the current zone
//   FrameMarkNamed(trace::kFrameDecode) one mark per decode step / prefill forward
//   TracyPlot(name, value)             a counter over time
//   TracyAllocN(ptr, bytes, pool)      memory of the named pools below
// Built without XENO_TRACY every macro compiles to nothing; with it the client is on demand: zones cost a few
// nanoseconds until a profiler connects.
#pragma once
#include <cstddef>
#include <tracy/Tracy.hpp>
#ifdef TRACY_ENABLE
#include <optional>
#endif

namespace xeno::trace {

// Pool and frame names: Tracy keys them by pointer, so every use must name the same constant.
inline constexpr const char kMemNode[] = "node memory";
inline constexpr const char kMemDdr[] = "DDR";
inline constexpr const char kMemGpu[] = "GPU";
inline constexpr const char kMemPinned[] = "pinned host";
inline constexpr const char kFrameDecode[] = "decode step";
inline constexpr const char kFramePrefill[] = "prefill forward";

// Names the calling thread; threads of one group (e.g. a NUMA node's workers) sort together.
void name_thread(const char* name, int group = 0);

inline void alloc(const void* p, size_t bytes, const char* pool) {
  (void)p, (void)bytes, (void)pool;
  TracyAllocN(p, bytes, pool);
}
inline void free(const void* p, const char* pool) {
  (void)p, (void)pool;
  TracyFreeN(p, pool);
}

// A zone that starts only when open() is called: for waits whose common case is no wait at all. Call open() where
// the first check failed; the zone ends with the scope. Without Tracy it is empty and open() compiles to nothing.
// Declare with XENO_LAZY_ZONE(var, "wait: what").
class LazyZone {
 public:
#ifdef TRACY_ENABLE
  explicit LazyZone(const tracy::SourceLocationData* loc) : loc_(loc) {}
  void open() {
    if (!zone_) zone_.emplace(loc_);
  }

 private:
  const tracy::SourceLocationData* loc_;
  std::optional<tracy::ScopedZone> zone_;
#else
  void open() {}
#endif
};

}  // namespace xeno::trace

#ifdef TRACY_ENABLE
#define XENO_LAZY_ZONE(var, name)                                                                                    \
  static constexpr tracy::SourceLocationData TracyConcat(xeno_lazy_zone_, TracyLine){name, TracyFunction, TracyFile, \
                                                                                     (uint32_t)TracyLine, 0};        \
  ::xeno::trace::LazyZone var(&TracyConcat(xeno_lazy_zone_, TracyLine))
#else
#define XENO_LAZY_ZONE(var, name) ::xeno::trace::LazyZone var
#endif
