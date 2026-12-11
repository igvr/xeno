# Third-party code

| Component | Where | License | Use |
|---|---|---|---|
| [spdlog](https://github.com/gabime/spdlog) + [fmt](https://github.com/fmtlib/fmt) | system package or fetched at configure time | MIT | logging |
| [Tracy](https://github.com/wolfpld/tracy) 0.15 | fetched at configure time | BSD-3-Clause | profiling (`-DXENO_TRACY=ON`) |
| [CLI11](https://github.com/CLIUtils/CLI11) 2.7.2 | `third_party/CLI11` | BSD-3-Clause | command lines |
| [cpp-httplib](https://github.com/yhirose/cpp-httplib) 0.18.3 | `third_party/cpp-httplib` | MIT | HTTP server |
| [yyjson](https://github.com/ibireme/yyjson) 0.12.0 | `third_party/yyjson` | MIT | JSON parsing |
| [Xbyak](https://github.com/herumi/xbyak) 7.37 | `third_party/xbyak` | BSD-3-Clause | AMX kernel generation |
| [ggml](https://github.com/ggml-org/llama.cpp) quantization code | `src/kernels/cuda/ggml` | MIT | GGUF block formats on the GPU |
| [oneDNN](https://github.com/uxlfoundation/oneDNN) brgemm | `src/kernels/cpu/brgemm*` (port) | Apache-2.0 | AMX-BF16 GEMM blocking, loop order and microkernel |

Local changes to vendored code are marked `xeno patch: <what>` in the source:

- cpp-httplib (`third_party/cpp-httplib/httplib.h`): `Request::is_connection_closed`, backported from cpp-httplib 0.20
  (the server stops generating for a client that has gone). Two sites: the member's declaration and its assignment in
  `Server::process_request`.

GGUF block layouts and codebooks in `src/kernels/cpu/gguf_*` follow ggml (MIT). The license texts are next to the
vendored sources (cpp-httplib: the notice at the top of `httplib.h`); the oneDNN-derived files carry an attribution
header.
