#!/bin/bash
# Builds the three format benches of docs/CEEPUQ.md into $FMT_OUT (default <repo>/build-formats):
#   exl3_cpu_bench   exllamav3's CPU MoE kernels (exllamav3_ext/cpu, -Ofast as upstream) + exl3_bench.cpp, a torch
#                    extension in a venv with CPU torch
#   ceepuq_bench     xeno's CEEPUQ kernels (build/src/libxeno_core.a: build the engine first) + OpenMP
#   ggml_bench       llama.cpp's ggml-cpu (a GGML_NATIVE build of llama.cpp; its build/bin holds the libraries)
#   ik_bench         ik_llama.cpp's ggml (iqk kernels), built here CPU-only with GGML_NATIVE (optional: IKLLAMA)
#   gauss_rd         bits above the Gaussian rate-distortion bound of every ggml / ik quant type (with IKLLAMA)
#   readbw           the read-bandwidth roofline
# Usage: EXLLAMAV3=/path/to/exllamav3 LLAMACPP=/path/to/llama.cpp [IKLLAMA=/path/to/ik_llama.cpp] bench/formats/build.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
: "${EXLLAMAV3:?checkout of github.com/turboderp-org/exllamav3}" "${LLAMACPP:?llama.cpp checkout with a build/ tree}"
export FMT_OUT="${FMT_OUT:-$REPO/build-formats}"
mkdir -p "$FMT_OUT"
cd "$FMT_OUT"

[ -x venv/bin/python ] || { uv venv -q -p 3.12 venv && VIRTUAL_ENV="$FMT_OUT/venv" uv pip install -q torch numpy ninja \
  --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple; }
MAX_JOBS=${MAX_JOBS:-8} venv/bin/python -I "$HERE/exl3_build.py" "$EXLLAMAV3"

ISA="-march=x86-64-v4 -mavx512vnni -mavx512bf16 -mavx512vbmi -mavx512vbmi2 -mavx512bitalg -mavx512vpopcntdq -mgfni -mf16c
     -mfma -mbmi2 -mprefer-vector-width=512 -mtune=sapphirerapids"
g++ -O3 -DNDEBUG -std=gnu++20 $ISA -fopenmp -DFMT_SHARED -DSPDLOG_COMPILED_LIB -DSPDLOG_FMT_EXTERNAL -DSPDLOG_SHARED_LIB \
  -I"$REPO/src" -isystem "$REPO/third_party" "$HERE/ceepuq_bench.cpp" -o ceepuq_bench "$REPO/build/src/libxeno_core.a" \
  -lnuma -luring -lpcre2-8 -lspdlog -lfmt -lpthread -ldl
g++ -O2 -std=c++17 -I"$LLAMACPP/ggml/include" "$HERE/ggml_bench.cpp" -o ggml_bench -L"$LLAMACPP/build/bin" \
  -Wl,-rpath,"$LLAMACPP/build/bin" -lggml -lggml-base -lggml-cpu
g++ -O3 -march=native -fopenmp "$HERE/readbw.cpp" -o readbw
if [ -n "${IKLLAMA:-}" ]; then
  cmake -S "$IKLLAMA" -B ik-build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_CUDA=OFF -DLLAMA_CURL=OFF \
    -DBUILD_SHARED_LIBS=ON > ik-cmake.log
  ninja -C ik-build -j "${MAX_JOBS:-8}" ggml
  g++ -O2 -std=c++17 -I"$IKLLAMA/ggml/include" "$HERE/ik_bench.cpp" -o ik_bench -L"$FMT_OUT/ik-build/ggml/src" \
    -Wl,-rpath,"$FMT_OUT/ik-build/ggml/src" -lggml
  g++ -O2 -std=c++17 -I"$IKLLAMA/ggml/include" "$HERE/gauss_rd.cpp" -o gauss_rd -L"$FMT_OUT/ik-build/ggml/src" \
    -Wl,-rpath,"$FMT_OUT/ik-build/ggml/src" -lggml
fi
echo "built into $FMT_OUT"
