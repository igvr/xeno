# Baseline ISA: Sapphire Rapids / Xeon Max (AVX-512 with VNNI, BF16, VBMI2, GFNI). Also runs on Zen 4.
# AMX code lives in its own translation units (*_amx.cpp) built with the AMX flags on top.
set(XENO_ISA_FLAGS
    -march=x86-64-v4 -mavx512vnni -mavx512bf16 -mavx512vbmi -mavx512vbmi2 -mavx512bitalg -mavx512vpopcntdq
    -mgfni -mpclmul -mvpclmulqdq -mf16c -mfma -mbmi2 -mprefer-vector-width=512)
if(XENO_NATIVE)
  list(APPEND XENO_ISA_FLAGS -mtune=native)
else()
  list(APPEND XENO_ISA_FLAGS -mtune=sapphirerapids)
endif()
set(XENO_AMX_FLAGS -mamx-tile -mamx-int8 -mamx-bf16)
set(XENO_CXX_FLAGS -O3 -fno-plt -fno-semantic-interposition
    -Wall -Wextra -Wno-unused-parameter -Wno-sign-compare -Wno-missing-field-initializers)

# Targets compiled with the engine's ISA and warning flags.
function(xeno_target_flags target)
  target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${XENO_ISA_FLAGS} ${XENO_CXX_FLAGS}>)
endfunction()
