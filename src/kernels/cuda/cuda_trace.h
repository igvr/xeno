// Tracy's GPU timeline for the CUDA device: one process-wide CUPTI context ("RTX GPU") that reports every kernel,
// copy and memset, those launched from CUDA graphs included. Off unless asked for (--trace-gpu): once subscribed,
// CUPTI intercepts every CUDA call and synchronises around the engine's spin kernels, which slows the GPU path several
// times. When enabled it runs only while a profiler is connected. Without TRACY_ENABLE every call compiles to nothing.
#pragma once

namespace xeno::trace {

// Allows the GPU timeline (default: off).
void gpu_trace_enable(bool on);

// A GPU component exists (its constructor calls this): from now on gpu_trace_poll follows the profiler.
void gpu_trace_init();

// Starts the GPU timeline when a profiler has connected, stops it when it has gone (both synchronise the device).
// Call it where no GPU work of the caller is in flight and no stream is being captured: the model calls it at the
// start of each forward. Otherwise one relaxed load.
void gpu_trace_poll();

}  // namespace xeno::trace
