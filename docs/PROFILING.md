# Profiling with Tracy

The engine is instrumented with [Tracy](https://github.com/wolfpld/tracy) 0.15. A normal build compiles every
instrumentation macro away; a profiling build costs nothing measurable until a profiler connects.

```bash
cmake -S . -B build-tracy -G Ninja -DXENO_TRACY=ON
ninja -C build-tracy
build-tracy/apps/xeno-server --pack models/my-pack        # then connect tracy-profiler (GUI) to this host
```

For a short-lived command, keep it alive until the trace is sent, or record headless with `tracy-capture`:

```bash
TRACY_NO_EXIT=1 build-tracy/apps/xeno bench --pack models/my-pack --prompt-len 8192 --gen 256
tracy-capture -o bench.tracy -a 127.0.0.1                  # in another shell; open bench.tracy in the GUI
```

The profiler GUI and `tracy-capture` must be the same Tracy version (0.15); both build from the Tracy sources that
CMake fetches into `build-tracy/_deps/tracy-src` (`profiler/` and `capture/`).

## Timing decode steps: the sparse build

With every worker recording, a decode step is a few hundred thousand zones: the step runs slower than it does
untraced, and a capture of a few hundred steps of a model that fills the machine's memory can take what is left of it
(the kernel then kills the engine). To time steps, build with `-DXENO_TRACY_SPARSE=ON`:

```bash
cmake -S . -B build-tracy -G Ninja -DXENO_TRACY=ON -DXENO_TRACY_SPARSE=ON
```

Only the first worker of each node and the side threads then record scoped and wait zones (`trace::zones_on`, set per
thread by the pool). Worker 0 shows every phase of a step; the other nodes' first workers gather their nodes at the
barriers, so their `wait: barrier` zones show which node a barrier waited for. Frames, plots, messages and memory
events are recorded as before. Two more things keep a traced run at the untraced speed:

- `TRACY_NO_SYS_TRACE=1` in the engine's environment: Tracy's system sampling (context switches, call stacks) is on
  wherever `perf_event_paranoid` allows it and costs several percent.
- the host prepared as `scripts/bench.sh` prepares it (`quiet_memory`, the rest power profile, `cap_sys_rawio` on the
  traced binary). Without it the fit check can leave the o-share copies and the head's int8 copy out, and the trace is
  of a slower engine than the one that serves: the load log says so (`o-share ... not used`, `head int8 copy not
  made`).

Check the traced run's tok/s against an untraced one before reading the zones.

## What is recorded

| kind | names | where |
|---|---|---|
| frames | `decode step` (one per decode / verify step), `prefill forward` (start/end per forward) | `src/runtime/engine*.cpp` |
| CPU zones | load phases, each forward and layer (value: layer / rows), each phase of a layer on every worker, MoE up / down, tier moves, Engram I/O, drafter, sampler, HTTP requests | everywhere |
| waits | `wait: barrier`, `wait: node barrier`, `wait: join`, `wait: gpu attn`, `wait: gpu moe`, `wait: moe flow`, `wait: engram rows`, `wait: dsa move`, ... | recorded only when the wait actually blocks |
| GPU | every kernel and copy, through CUPTI (`TracyCUDA`) | opt-in with `--trace-gpu`: CUPTI slows the GPU path several times, so use it to inspect kernels, not to time the engine |
| memory | pools `node memory`, `DDR`, `GPU`, `pinned host` | allocators in `src/platform`, `src/kernels/cuda/cuda_mem.h` |
| plots | `decode tok/s`, `draft length`, `acceptance`, `tokens per step`, `active conversations`, `store bytes`, `moe tier ddr share`, `engram cache hit rate`, GPU context bytes, ... | |
| messages | every log line (spdlog), colored by level | `src/core/log.cpp` |
| locks | contended mutexes of the engine queue, server and caches | `TracyLockable` |

Worker threads are named `worker <n>` and grouped by NUMA node; auxiliary threads carry their role (`gpu moe
driver`, `engram io`, `http 3`, ...).

## Adding instrumentation

Include `core/trace.h` and use Tracy's macros directly: `ZoneScoped` / `ZoneScopedN("name")` for a scope,
`ZoneValue(x)` to annotate it, `TracyPlot("name", v)` for a counter, `trace::alloc` / `trace::free` for memory of a
named pool. Names are string literals. Keep zones at the granularity of one call per worker per phase: a zone costs a
few nanoseconds when recording, which matters inside per-panel or per-row loops. Waits that usually do not block use
`XENO_LAZY_ZONE` (the zone opens only when the first check fails).
