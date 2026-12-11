file(GLOB XENO_TEST_SRC CONFIGURE_DEPENDS test_*.cpp)
foreach(src ${XENO_TEST_SRC})
  get_filename_component(name ${src} NAME_WE)
  add_executable(${name} ${src})
  xeno_target_flags(${name})
  target_link_libraries(${name} PRIVATE xeno_core)
endforeach()

# ---- CTest registration
# Labels say what a test needs: unit (nothing beyond tests/data), model (the synthetic DeepSeek-V4.1 packs and reference
# dumps under XENO_TEST_DATA), gguf (the synthetic GGUF model), gpu (a CUDA device), ceepuq (CEEPUQ layer files), slow
# (minutes). A test whose inputs are missing is DISABLED at configure time (ctest lists it as "Not Run (Disabled)"),
# so a machine without the data runs the unit tests alone and stays green.
# Tests that pin a worker per core take the whole machine: RESOURCE_LOCK "machine" plus PROCESSORS = every CPU,
# so under `ctest -j N` they run alone (two of them, or one beside anything else, crawl at the barriers). GPU tests also
# lock "gpu". Every test runs in the source directory (tests/data, the scripts).

set(XENO_TEST_DATA "${CMAKE_SOURCE_DIR}/data" CACHE PATH
    "test data: packs/ and ref/ (synthetic DeepSeek-V4.1), gguf_syn/ and gguf_syn_ud/ (synthetic GGUF model)")
set(XENO_TEST_CEEPUQ "" CACHE PATH "a CEEPUQ pack (ceepuq/L<l>.ceepuq, ceepuq_tables_s256.bin) for the ceepuq tests")
set(XENO_TEST_TIMEOUT 1500 CACHE STRING "default per-test timeout in seconds")

set(_gpu_default OFF)
if(XENO_CUDA)
  execute_process(COMMAND nvidia-smi -L RESULT_VARIABLE _rc OUTPUT_QUIET ERROR_QUIET)
  if(_rc EQUAL 0)
    set(_gpu_default ON)
  endif()
endif()
option(XENO_TEST_GPU "run the tests that need a CUDA device (default: a device is visible at configure time)"
       ${_gpu_default})
# The GGUF DDR-tier rows need memory-only NUMA nodes (Xeon Max in flat HBM mode: the DDR nodes have no CPUs)
set(_ddr_default OFF)
if(EXISTS /sys/devices/system/node/node8/cpulist)
  file(READ /sys/devices/system/node/node8/cpulist _cpus)
  string(STRIP "${_cpus}" _cpus)
  if(_cpus STREQUAL "")
    set(_ddr_default ON)
  endif()
endif()
option(XENO_TEST_DDR_TIER "run the tests of the DDR expert tier (default: node 8 is a memory-only node)"
       ${_ddr_default})
find_package(Python3 COMPONENTS Interpreter QUIET)
# a whole-machine test's PROCESSORS: every logical CPU (ctest caps it at -j, so it takes every slot)
cmake_host_system_information(RESULT XENO_TEST_CORES QUERY NUMBER_OF_LOGICAL_CORES)

set(PACKS ${XENO_TEST_DATA}/packs)
set(S41 ${PACKS}/dsv41-syn)
set(GPA ${PACKS}/dsv41-syn-gpa)
set(O1K ${PACKS}/dsv41-syn-o1k-gpa)
set(REF41 ${XENO_TEST_DATA}/ref/dsv41_syn/ref)
set(RUN_CHECK bash ${CMAKE_CURRENT_SOURCE_DIR}/run_check.sh)
set(XENO_TEST_DISABLED "")

# xeno_test(<name> [PASS <regex>] [LABELS <label>...] [NEEDS <path>...] [DISABLE <reason>] [MACHINE] [TIMEOUT <s>]
#           [SETUP <fixture>] [REQUIRES <fixture>...] COMMAND <command> <args>...)
# PASS: the success line (CTest matches it anywhere in stdout + stderr and then ignores the exit code). Without PASS
# the exit code decides. NEEDS: input paths, a missing one disables the test; DISABLE: disabled when non-empty.
function(xeno_test name)
  cmake_parse_arguments(T "MACHINE" "PASS;TIMEOUT;SETUP;DISABLE" "LABELS;NEEDS;REQUIRES;COMMAND" ${ARGN})
  list(REMOVE_DUPLICATES T_LABELS)
  add_test(NAME ${name} COMMAND ${T_COMMAND} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
  if(NOT T_TIMEOUT)
    set(T_TIMEOUT ${XENO_TEST_TIMEOUT})
  endif()
  set_tests_properties(${name} PROPERTIES LABELS "${T_LABELS}" TIMEOUT ${T_TIMEOUT})
  if(DEFINED T_PASS)
    set_tests_properties(${name} PROPERTIES PASS_REGULAR_EXPRESSION "${T_PASS}")
  endif()
  set(locks "")
  if(T_MACHINE)
    list(APPEND locks machine)
    set_tests_properties(${name} PROPERTIES PROCESSORS ${XENO_TEST_CORES})
  endif()
  set(why "${T_DISABLE}")
  if("gpu" IN_LIST T_LABELS)
    list(APPEND locks gpu)
    if(NOT XENO_TEST_GPU AND NOT why)
      set(why "no CUDA device (XENO_TEST_GPU=OFF)")
    endif()
  endif()
  if(locks)
    set_tests_properties(${name} PROPERTIES RESOURCE_LOCK "${locks}")
  endif()
  if(T_SETUP)
    set_tests_properties(${name} PROPERTIES FIXTURES_SETUP ${T_SETUP})
  endif()
  if(T_REQUIRES)
    set_tests_properties(${name} PROPERTIES FIXTURES_REQUIRED "${T_REQUIRES}")
  endif()
  foreach(p ${T_NEEDS})
    if(NOT why AND NOT EXISTS "${p}")
      set(why "missing ${p}")
    endif()
  endforeach()
  if(why)
    set_tests_properties(${name} PROPERTIES DISABLED TRUE)
    set(XENO_TEST_DISABLED "${XENO_TEST_DISABLED};${name}: ${why}" PARENT_SCOPE)
  endif()
endfunction()

# Line-anchored success lines (CMake regexes have no multi-line mode: ^ is the start of the whole output)
set(BOL "(^|\n)")

# ---- unit: kernels, formats, runtime pieces against their definitions (no pack)
xeno_test(gemv           MACHINE LABELS unit PASS "ALL OK"         COMMAND test_gemv)
xeno_test(pool           MACHINE LABELS unit PASS "POOL OK"        COMMAND test_pool)
xeno_test(power          MACHINE LABELS unit PASS "POWER OK"       COMMAND test_power)
xeno_test(kv                     LABELS unit PASS "KV OK"          COMMAND test_kv)
xeno_test(amx            MACHINE LABELS unit PASS "ALL OK"         COMMAND test_amx)
xeno_test(topology       MACHINE LABELS unit PASS "${BOL}TOPOLOGY OK" COMMAND test_topology)
xeno_test(sampler        MACHINE LABELS unit slow PASS "SAMPLER OK" TIMEOUT 3600 COMMAND test_sampler)
xeno_test(engine_cli             LABELS unit PASS "ENGINE CLI OK"  COMMAND test_engine_cli)
xeno_test(hadamard               LABELS unit PASS "HADAMARD OK"    COMMAND test_hadamard)
xeno_test(hc_ops                 LABELS unit PASS "HC OPS OK"      COMMAND test_hc_ops)
xeno_test(route                  LABELS unit PASS "ROUTE OK"       COMMAND test_route)
xeno_test(f4i                    LABELS unit PASS "${BOL}all ok"   COMMAND test_f4i)
xeno_test(f4_amx         MACHINE LABELS unit PASS "${BOL}all ok"   COMMAND test_f4_amx)
xeno_test(ceepuq_code            LABELS unit PASS "${BOL}all ok"   COMMAND test_ceepuq_code)
xeno_test(ceepuq_slice           LABELS unit PASS "checked, PASS"  COMMAND test_ceepuq_slice)
xeno_test(ceepuq_gemv    MACHINE LABELS unit PASS "${BOL}all ok"   COMMAND test_ceepuq_gemv)
xeno_test(ceepuq_moe     MACHINE LABELS unit PASS "test_ceepuq_moe: PASS" COMMAND test_ceepuq_moe)
xeno_test(utf8                   LABELS unit PASS "UTF8 OK"        COMMAND test_utf8_stream)
xeno_test(chat41                 LABELS unit PASS "CHAT41 OK"      COMMAND test_chat41)
xeno_test(chat_stream            LABELS unit PASS "CHAT STREAM OK" COMMAND test_chat_stream)
xeno_test(kv41                   LABELS unit PASS "KV41 OK"        COMMAND test_kv41)
xeno_test(attn_group             LABELS unit PASS "ATTN GROUP OK"  COMMAND test_attn_group)
xeno_test(dsv41_select           LABELS unit PASS "DSV41 SELECT OK" COMMAND test_dsv41_select)
xeno_test(dsv4_fit               LABELS unit PASS "test_dsv4_fit: PASS" COMMAND test_dsv4_fit tests/data)
xeno_test(engram                 LABELS unit PASS "${BOL}OK"       COMMAND test_engram)
xeno_test(head_q8                LABELS unit PASS "ALL OK"         COMMAND test_head_q8)
xeno_test(block_verify           LABELS unit PASS "ALL OK"         COMMAND test_block_verify)
xeno_test(moe_tier               LABELS unit PASS "ALL OK"         COMMAND test_moe_tier)
xeno_test(gguf_quants            LABELS unit PASS "all checks passed" COMMAND test_gguf_quants)
# Odd node shapes on the machine's real nodes: 2 nodes (one per socket) x 7 workers (uneven row / panel / block splits
# inside a node, node barriers of 7). The model packs are 8-node packs, so no model row runs at 2 nodes.
set(Q7 --nodes 0,4 --threads 14)
xeno_test(pool_q7        MACHINE LABELS unit PASS "POOL OK"        COMMAND test_pool ${Q7})
xeno_test(gemv_q7        MACHINE LABELS unit PASS "ALL OK"         COMMAND test_gemv ${Q7})
xeno_test(amx_q7         MACHINE LABELS unit PASS "ALL OK"         COMMAND test_amx ${Q7})

# ---- gpu without a pack: GPU kernels against the CPU's
xeno_test(gpu_moe                LABELS gpu PASS "ALL OK"          COMMAND test_gpu_moe 4 50)
xeno_test(gpu_moe_gguf           LABELS gpu PASS "ALL OK"          COMMAND test_gpu_moe 4 50 gguf)
xeno_test(gpu_f4i                LABELS gpu PASS "GPU F4I EXACT OK" COMMAND test_gpu_f4i_exact)
xeno_test(gpu_attn_gguf          LABELS gpu PASS "all checks passed|built without CUDA" COMMAND test_gpu_attn_gguf)
xeno_test(gpu_slots              LABELS gpu PASS "GPU SLOTS OK"    COMMAND test_gpu_slots)

# ---- ceepuq: a CEEPUQ pack's layer files (XENO_TEST_CEEPUQ): streamed experts on the GPU against the CPU's chain, and
# the strips' balance across nodes
set(CQ ${XENO_TEST_CEEPUQ})
set(why "")
if(NOT CQ)
  set(why "no CEEPUQ pack (XENO_TEST_CEEPUQ unset)")
endif()
xeno_test(gpu_ceepuq LABELS gpu ceepuq PASS "GPU CEEPUQ EXACT OK" DISABLE "${why}" NEEDS ${CQ}/ceepuq/L0.ceepuq
          COMMAND test_gpu_ceepuq_exact ${CQ}/ceepuq/L0.ceepuq ${CQ}/ceepuq_tables_s256.bin)
xeno_test(ceepuq_strips LABELS ceepuq PASS "ALL OK" DISABLE "${why}" NEEDS ${CQ}/ceepuq/L0.ceepuq
          COMMAND test_ceepuq_strips ${CQ}/ceepuq)

# ---- model: mock models with the synthetic pack's tokenizer (tokenizer, chat encoding, the conversation store's disk
# tier, request scheduling, speculative decoding)
set(TOK ${S41}/tokenizer.json)
xeno_test(spec          MACHINE LABELS model PASS "SPEC OK"          NEEDS ${TOK} COMMAND test_spec ${TOK})
xeno_test(copy_draft    MACHINE LABELS model PASS "COPY DRAFT OK"    NEEDS ${TOK} COMMAND test_copy_draft ${TOK})
# a prefill beside decoding requests (the group's time sharing, a request handed between generate and the group inside
# its prefill)
xeno_test(prefill_share MACHINE LABELS model PASS "PREFILL SHARE OK" NEEDS ${TOK} COMMAND test_prefill_share ${TOK})
xeno_test(json                  LABELS model PASS "JSON OK"          NEEDS ${TOK} COMMAND test_json ${TOK})
xeno_test(tokenizer             LABELS model PASS "TOKENIZER OK"     NEEDS ${TOK}
          COMMAND test_tokenizer ${TOK} tests/data/tokenizer_cases.json)
xeno_test(chat_cuts             LABELS model PASS "CHAT CUTS OK"     NEEDS ${TOK} COMMAND test_chat_cuts ${TOK})
xeno_test(snapshot_cut          LABELS model PASS "SNAPSHOT CUT OK"  NEEDS ${TOK} COMMAND test_snapshot_cut ${TOK})
xeno_test(park_disk     MACHINE LABELS model PASS "PARK DISK OK"     NEEDS ${TOK} COMMAND test_park_disk ${TOK})

# ---- model: the engine on the synthetic DeepSeek-V4.1 pack against the checkpoint's model.py dumps, and its exactness
# rules (tests/README.md). Registered for dsv41-syn and, prefixed gpa_, for dsv41-syn-gpa (the same suite with the
# attention on the GPU).
# Experts on the GPU, half of every layer's routed ones (dsv41_step_gpu2): a step of up to 8 rows runs the GPU's
# experts in two parts (the shared one before the routing), one of 9-16 rows in one part.
set(GPU_HALF ${CMAKE_CURRENT_BINARY_DIR}/gpu_half.json)
set(_half "")
foreach(l RANGE 9)
  string(APPEND _half "\"l${l}.shared\",")
  foreach(e RANGE 15)
    string(APPEND _half "\"l${l}.e${e}\",")
  endforeach()
endforeach()
file(WRITE ${GPU_HALF} "{\"gpu\":[${_half}\"l0.shared\"]}")

function(xeno_model_suite p pack)
  set(L model ${ARGN})
  set(D41 ${pack} ${REF41})
  set(N NEEDS ${pack}/manifest.json)
  set(NR NEEDS ${pack}/manifest.json ${REF41}/meta.json)
  xeno_test(${p}dsv41_ref     MACHINE LABELS ${L} PASS "${BOL}MATCH" ${NR} COMMAND test_dsv41_ref ${D41})
  # chunking / ordering / work-split exactness: every matrix on the GEMV path, prefill chunks of 64 vs 47 and the
  # 6-token verify call bit-identical. A chunk of decode-step size attends on the split-K decode attention (another
  # partial merge), so the odd 37 split runs with that path off (--no-par-select).
  xeno_test(${p}dsv41_chunk   MACHINE LABELS ${L} PASS "${BOL}MATCH" ${NR}
            COMMAND test_dsv41_ref ${D41} --chunk2 47 --self-strict --amx-min-m 1000000)
  xeno_test(${p}dsv41_chunk37 MACHINE LABELS ${L} PASS "${BOL}MATCH" ${NR}
            COMMAND test_dsv41_ref ${D41} --self-strict --amx-min-m 1000000 --no-par-select)
  # state and step-size exactness on all 10 layers: 600 tokens = 300 compressed positions per ratio-2 source
  xeno_test(${p}dsv41_rb      MACHINE LABELS ${L} PASS "ROLLBACK OK"   ${N} COMMAND test_rollback ${pack} 0-9 600)
  xeno_test(${p}dsv41_tiers   MACHINE LABELS ${L} PASS "PACK OK"       ${N} COMMAND test_pack_tiers ${pack})
  xeno_test(${p}dsv41_draft   MACHINE LABELS ${L} PASS "DRAFT OK"      ${N} COMMAND test_draft_sample ${pack} 0-9)
  xeno_test(${p}dsv41_delta   MACHINE LABELS ${L} PASS "PARK DELTA OK" ${N} COMMAND test_park_delta ${pack} 0-9)
  xeno_test(${p}dsv41_rb_m4   MACHINE LABELS ${L} PASS "ROLLBACK OK"   ${N}
            COMMAND test_rollback ${pack} 0-9 600 --amx-min-m 4)
  xeno_test(${p}dsv41_snap    MACHINE LABELS ${L} PASS "SNAPSHOT OK"   ${N} COMMAND test_snapshot ${pack} 0-9)
  xeno_test(${p}dsv41_conv    MACHINE LABELS ${L} PASS "STORE OK"      ${N} COMMAND test_conv_store ${pack} 0-9 600)
  # GEMV everywhere: on AMX the resumed turn's chunks (17 + 27) and the fresh engine's (44) round differently
  xeno_test(${p}dsv41_eng     MACHINE LABELS ${L} PASS "STORE OK"      ${N}
            COMMAND test_engine_store ${pack} 0-9 --amx-min-m 1000000)
  xeno_test(${p}dsv41_step    MACHINE LABELS ${L} PASS "STEP SIZE OK"  ${N} COMMAND test_step_size ${pack} 0-9 300 34)
  # experts on the GPU: a verify step of 9-16 tokens is two token groups on the GPU's step kernels
  xeno_test(${p}dsv41_step_gpu  MACHINE LABELS ${L} gpu PASS "STEP SIZE OK" ${N}
            COMMAND test_step_size ${pack} 0-9 300 34 --gpu-experts shared)
  xeno_test(${p}dsv41_step_gpu2 MACHINE LABELS ${L} gpu PASS "STEP SIZE OK" ${N}
            COMMAND test_step_size ${pack} 0-9 300 34 --gpu-experts plan:${GPU_HALF})
  # decoder row windows against the every-row prefill bit for bit (logits, state blob, drafts, decode steps, replies)
  xeno_test(${p}dsv41_yoco      MACHINE LABELS ${L} PASS "YOCO OK" ${N} COMMAND test_yoco ${pack})
  # no batch below the GPU's 32-row tensor-core path
  xeno_test(${p}dsv41_yoco_gpu  MACHINE LABELS ${L} gpu PASS "YOCO OK" ${N}
            COMMAND test_yoco ${pack} --part model --gpu-experts shared)
  # state reuse the way the engine and xeno-server use it (snapshot cut, restore, cache extension, handler threads)
  xeno_test(${p}dsv41_reuse     MACHINE LABELS ${L} PASS "REUSE OK" ${N} COMMAND test_reuse ${pack})
  # unequal worker counts across the 8 nodes (2,2,2,2,1,1,1,1 workers per node)
  xeno_test(${p}dsv41_ref_u12   MACHINE LABELS ${L} PASS "${BOL}MATCH" ${NR} COMMAND test_dsv41_ref ${D41} --threads 12)
  xeno_test(${p}dsv41_rb_u12    MACHINE LABELS ${L} PASS "ROLLBACK OK" ${N}
            COMMAND test_rollback ${pack} 0-9 600 --threads 12)
  xeno_test(${p}dsv41_step_u12  MACHINE LABELS ${L} PASS "STEP SIZE OK" ${N}
            COMMAND test_step_size ${pack} 0-9 200 34 --threads 12)
  # the greedy head (the int8 head's shortlist + bf16 recompute) against the full head at every step size, and a
  # drafter ingest the same whichever call makes it
  xeno_test(${p}head_greedy     MACHINE LABELS ${L} PASS "ALL OK" ${N} COMMAND test_head_greedy ${pack})
  xeno_test(${p}draft_flush     MACHINE LABELS ${L} PASS "DRAFT FLUSH OK" ${N} COMMAND test_draft_flush ${pack} 0-9)
  set(XENO_TEST_DISABLED "${XENO_TEST_DISABLED}" PARENT_SCOPE)
endfunction()
xeno_model_suite("" ${S41})
xeno_model_suite(gpa_ ${GPA} gpu)
# the engine's memory accounting of the pack (model/dsv4_fit.h formulas against the model's allocations)
xeno_test(dsv4_load_fit MACHINE LABELS model NEEDS ${S41}/manifest.json COMMAND test_dsv4_load_fit ${S41})

# GPU attention: several conversations in one model and one decode step, the engine's group decode, the context
# memory, the pipelined prefill
set(N NEEDS ${GPA}/manifest.json)
xeno_test(conv_multi   MACHINE LABELS model gpu PASS "CONV MULTI OK"   ${N} COMMAND test_conv_multi ${GPA})
xeno_test(conv_multi4  MACHINE LABELS model gpu PASS "CONV MULTI OK"   ${N} COMMAND test_conv_multi ${GPA} 64 6 4)
xeno_test(engine_group MACHINE LABELS model gpu PASS "ENGINE GROUP OK" ${N}
          COMMAND test_engine_group ${GPA} 0-9 --amx-min-m 1000000)
xeno_test(context_mem  MACHINE LABELS model gpu PASS "CONTEXT MEM OK"  ${N}
          COMMAND test_context_mem ${GPA} 0-9 --amx-min-m 1000000)
xeno_test(gpu_pipe     MACHINE LABELS model gpu PASS "GPU PIPE OK"     ${N} COMMAND test_gpu_pipe ${GPA})

# The CPUs' share of the GPU attention's output projections (--o-share): the CPUs repeat the device's sums, so a
# one-row step's logits are the same bits with and without the share. The synthetic checkpoint with the real output
# projections' shapes (dsv41-syn-o1k-gpa, tests/README.md).
set(OSH ${CMAKE_CURRENT_BINARY_DIR}/oshare)
file(MAKE_DIRECTORY ${OSH})
set(N NEEDS ${O1K}/manifest.json)
foreach(n 1 3)
  foreach(v "" _shared)
    set(name oshare${n}${v}_same)
    set(extra "")
    if(v)
      set(extra --gpu-experts shared)
    endif()
    xeno_test(${name} MACHINE LABELS model gpu ${N} COMMAND ${RUN_CHECK} --expect "share the o path"
              --same ${OSH}/${name}.0.bin ${OSH}/${name}.1.bin
              -- $<TARGET_FILE:test_logits_dump> ${O1K} 0-9 48 1 ${OSH}/${name}.0.bin ${extra}
              -- $<TARGET_FILE:test_logits_dump> ${O1K} 0-9 48 1 ${OSH}/${name}.1.bin ${extra} --o-share ${n})
  endforeach()
  set(OL --gpu-experts shared --o-share ${n})
  xeno_test(oshare${n}_step  MACHINE LABELS model gpu PASS "STEP SIZE OK" ${N}
            COMMAND test_step_size ${O1K} 0-9 300 34 16 ${OL})
  xeno_test(oshare${n}_rb    MACHINE LABELS model gpu PASS "ROLLBACK OK" ${N}
            COMMAND test_rollback ${O1K} 0-9 600 ${OL})
  xeno_test(oshare${n}_group MACHINE LABELS model gpu PASS "ENGINE GROUP OK" ${N}
            COMMAND test_engine_group ${O1K} 0-9 ${OL} --amx-min-m 1000000)
endforeach()

# CEEPUQ routed experts on the dim-1024 synthetic checkpoint (layer 3 CEEPUQ at K 2 / 3 / 4) against dumps with the
# decoded weights substituted. _iso (layers 2-3, half bounds) is the gate that tells CEEPUQ right from the MXFP4
# weights; the full-depth row (--top1 0.6) is a smoke test of the CEEPUQ path through every layer, DSpark and logits.
set(C1K ${XENO_TEST_DATA}/ceepuq41_syn1024)
set(T41 ${PACKS}/dsv41-syn1024 ${XENO_TEST_DATA}/ref/dsv41_syn1024/ref_ceepuq3 --ceepuq ${C1K}
    --ceepuq-tables ${C1K}/tables.bin)
set(N NEEDS ${PACKS}/dsv41-syn1024/manifest.json ${XENO_TEST_DATA}/ref/dsv41_syn1024/ref_ceepuq3 ${C1K}/tables.bin)
xeno_test(dsv41_ceepuq     MACHINE LABELS model ceepuq PASS "${BOL}MATCH" ${N} COMMAND test_dsv41_ref ${T41} --top1 0.6)
xeno_test(dsv41_ceepuq_iso MACHINE LABELS model ceepuq PASS "${BOL}MATCH" ${N}
          COMMAND test_dsv41_ref ${T41} --layers 2-3 --tol-scale 0.5)

# ---- gguf: the GGUF path end to end on the synthetic GGUF model (tests/reference/synth_gguf.py): xeno-gguf builds
# packs of it in the build tree (fixtures), the types' own formats are compared with the same weights as fp32 panels
# (--expand f32: KL bounds), and the engine's exactness rules run on the GGUF-backed pack.
# Registered for gguf_syn (prefix gguf_) and gguf_syn_ud (unsloth's UD layout, prefix gguf_ud_).
function(xeno_gguf_suite p G)
  set(W ${CMAKE_CURRENT_BINARY_DIR}/${p}work)
  file(MAKE_DIRECTORY ${W})
  set(GG $<TARGET_FILE:xeno-gguf> --model ${G}/syn.gguf --engram ${G}/engram-syn.gguf --tokenizer ${S41})
  set(DUMP $<TARGET_FILE:test_logits_dump>)
  set(N NEEDS ${G}/syn.gguf ${S41}/tokenizer.json)
  set(L gguf)
  macro(pack name)
    xeno_test(${p}pack-${name} MACHINE LABELS ${L} ${N} SETUP ${p}pack-${name}
              COMMAND ${GG} --out ${W}/pack-${name} --ddr-experts none ${ARGN})
  endmacro()
  macro(dump name)
    xeno_test(${p}dump-${name} MACHINE LABELS ${L} ${N} SETUP ${p}dump-${name} REQUIRES ${p}pack-${name}
              COMMAND ${DUMP} ${W}/pack-${name} 0-9 96 32 ${W}/${name}.bin)
  endmacro()
  # kl(<row> <dump> <KL bound> [gpu]): the dump near the fp32 pack's
  macro(kl row name bound)
    set(_py "${Python3_EXECUTABLE}")
    if(NOT _py)
      set(_py python3-not-found)
    endif()
    xeno_test(${p}${row} LABELS ${L} ${ARGN} NEEDS ${G}/syn.gguf ${_py} REQUIRES ${p}dump-f32 ${p}dump-${name}
              COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/logits_kl.sh ${_py} ${W}/f32.bin ${W}/${name}.bin ${bound})
  endmacro()

  pack(native --drafter ${G}/dspark-syn.gguf)
  pack(f32 --expand f32)
  pack(f32-experts --expand f32:experts)
  pack(f32-dense --expand f32:dense)
  foreach(n native f32 f32-experts f32-dense)
    dump(${n})
  endforeach()
  # mean KL of the 17 records against the fp32 pack, and every argmax the same where the fp32 pack's first token leads
  # its second by 0.05 logits or more. The routed experts read int8 activations (as the engine's F4 experts do); every
  # other matrix int16 ones or bf16 copies of its values.
  kl(dense-formats f32-experts 1e-4)
  kl(expert-formats f32-dense 2e-3)
  kl(all-formats native 2e-3)

  # the attention on the GPU from the same Q5K / Q8B panels (other kernels, fp32 sums: the same to rounding)
  xeno_test(${p}dump-gattn MACHINE LABELS ${L} gpu ${N} SETUP ${p}dump-gattn REQUIRES ${p}pack-native
            COMMAND ${RUN_CHECK} --expect "GPU attention"
            -- ${DUMP} ${W}/pack-native 0-9 96 32 ${W}/gattn.bin --gpu-attn 1)
  kl(gpu-attention gattn 2e-3 gpu)
  # every expert on the GPU (llama.cpp's kernels on the GGUF rows): near the fp32 pack, and the exactness rules hold
  # with GPU experts in a step
  xeno_test(${p}pack-gpux MACHINE LABELS ${L} gpu ${N} SETUP ${p}pack-gpux
            COMMAND ${RUN_CHECK} --expect "GPU segment: 10 shared and 320 routed"
            -- ${GG} --out ${W}/pack-gpux --ddr-experts none --drafter ${G}/dspark-syn.gguf --gpu-experts 1)
  xeno_test(${p}dump-gpux MACHINE LABELS ${L} gpu ${N} SETUP ${p}dump-gpux REQUIRES ${p}pack-gpux
            COMMAND ${RUN_CHECK} --expect "330 experts resident" -- ${DUMP} ${W}/pack-gpux 0-9 96 32 ${W}/gpux.bin)
  kl(gpu-experts gpux 2e-3 gpu)

  # The DDR tier (memory-only nodes). Every routed expert there: the same kernels on the same bytes elsewhere. Then
  # half of them, moving between the tiers by use: every step size the same logits, and the logits of the pack that
  # keeps them all in node memory.
  set(D ${N})
  if(NOT XENO_TEST_DDR_TIER)
    list(APPEND D DISABLE "no memory-only NUMA node (XENO_TEST_DDR_TIER=OFF)")
  endif()
  xeno_test(${p}pack-ddr MACHINE LABELS ${L} ${D} SETUP ${p}pack-ddr
            COMMAND ${GG} --out ${W}/pack-ddr --ddr-experts all)
  xeno_test(${p}pack-noddr MACHINE LABELS ${L} ${D} SETUP ${p}pack-noddr
            COMMAND ${GG} --out ${W}/pack-noddr --ddr-experts none)
  xeno_test(${p}ddr-tier MACHINE LABELS ${L} ${D} REQUIRES ${p}pack-ddr ${p}pack-noddr
            COMMAND ${RUN_CHECK} --same ${W}/ddr.bin ${W}/noddr.bin
            -- ${DUMP} ${W}/pack-ddr 0-9 96 32 ${W}/ddr.bin -- ${DUMP} ${W}/pack-noddr 0-9 96 32 ${W}/noddr.bin)
  xeno_test(${p}pack-tier MACHINE LABELS ${L} ${D} SETUP ${p}pack-tier
            COMMAND ${GG} --out ${W}/pack-tier --drafter ${G}/dspark-syn.gguf --node-gb 0.040)
  xeno_test(${p}tier-step MACHINE LABELS ${L} ${D} REQUIRES ${p}pack-tier
            COMMAND ${RUN_CHECK} --expect "STEP SIZE OK" --expect promoted
            -- $<TARGET_FILE:test_step_size> ${W}/pack-tier 0-9 300 34 --pack-tiers)
  xeno_test(${p}tier-logits MACHINE LABELS ${L} ${D} REQUIRES ${p}pack-tier ${p}dump-native
            COMMAND ${RUN_CHECK} --same ${W}/tier.bin ${W}/native.bin
            -- ${DUMP} ${W}/pack-tier 0-9 96 32 ${W}/tier.bin --pack-tiers)

  # the engine's own exactness rules on the GGUF pack: a row whatever its step's size, rollback, snapshots, the
  # conversation store, the decoder row windows, state reuse, a drafter ingest whichever call makes it
  set(P ${W}/pack-native)
  set(R REQUIRES ${p}pack-native)
  xeno_test(${p}step        MACHINE LABELS ${L} PASS "STEP SIZE OK"   ${N} ${R} COMMAND test_step_size ${P} 0-9 300 34)
  xeno_test(${p}rollback    MACHINE LABELS ${L} PASS "ROLLBACK OK"    ${N} ${R} COMMAND test_rollback ${P} 0-9 600)
  xeno_test(${p}rb_m4       MACHINE LABELS ${L} PASS "ROLLBACK OK"    ${N} ${R}
            COMMAND test_rollback ${P} 0-9 600 --amx-min-m 4)
  xeno_test(${p}snapshot    MACHINE LABELS ${L} PASS "SNAPSHOT OK"    ${N} ${R} COMMAND test_snapshot ${P} 0-9)
  xeno_test(${p}store       MACHINE LABELS ${L} PASS "STORE OK"       ${N} ${R} COMMAND test_conv_store ${P} 0-9 600)
  xeno_test(${p}yoco        MACHINE LABELS ${L} PASS "YOCO OK"        ${N} ${R} COMMAND test_yoco ${P})
  xeno_test(${p}reuse       MACHINE LABELS ${L} PASS "REUSE OK"       ${N} ${R} COMMAND test_reuse ${P})
  xeno_test(${p}step_u12    MACHINE LABELS ${L} PASS "STEP SIZE OK"   ${N} ${R}
            COMMAND test_step_size ${P} 0-9 200 34 --threads 12)
  xeno_test(${p}draft_flush MACHINE LABELS ${L} PASS "DRAFT FLUSH OK" ${N} ${R} COMMAND test_draft_flush ${P} 0-9)
  # the GPU's followed routed experts with several conversations (each keeps its own counts and pending step)
  xeno_test(${p}conv_follow MACHINE LABELS ${L} gpu PASS "CONV FOLLOW OK" ${N} ${R}
            COMMAND test_conv_follow ${P} --gpu-attn 1)

  # the o path shared with the CPUs (xeno-gguf --o-split): near the fp32 pack, and every step size the same. Prefill
  # calls of few rows (the pipelined prefill's row windows): the CPUs share the o path exactly when the GPU does (a
  # mismatch hangs the forward or loses the CPUs' groups).
  xeno_test(${p}pack-osplit MACHINE LABELS ${L} gpu ${N} SETUP ${p}pack-osplit
            COMMAND ${GG} --out ${W}/pack-osplit --ddr-experts none --drafter ${G}/dspark-syn.gguf --gpu-attn --o-split)
  xeno_test(${p}dump-osplit MACHINE LABELS ${L} gpu ${N} SETUP ${p}dump-osplit REQUIRES ${p}pack-osplit
            COMMAND ${RUN_CHECK} --expect "share the o path" -- ${DUMP} ${W}/pack-osplit 0-9 96 32 ${W}/osplit.bin)
  kl(o-split osplit 2e-3 gpu)
  set(R REQUIRES ${p}pack-osplit)
  xeno_test(${p}step_osplit  MACHINE LABELS ${L} gpu PASS "STEP SIZE OK" ${N} ${R}
            COMMAND test_step_size ${W}/pack-osplit 0-9 300 34 16)
  xeno_test(${p}yoco_osplit  MACHINE LABELS ${L} gpu PASS "YOCO OK" TIMEOUT 600 ${N} ${R}
            COMMAND test_yoco ${W}/pack-osplit --pipe-min-rows 34)
  xeno_test(${p}group_osplit MACHINE LABELS ${L} gpu PASS "ENGINE GROUP OK" TIMEOUT 600 ${N} ${R}
            COMMAND test_engine_group ${W}/pack-osplit 0-9)

  # the followed GPU experts on context memory lent to them: a device filled by the test, a conversation that grows
  # into the lent chunks (experts leave), plain and drafted decode the same tokens
  xeno_test(${p}pack-follow MACHINE LABELS ${L} gpu ${N} SETUP ${p}pack-follow
            COMMAND ${GG} --out ${W}/pack-follow --ddr-experts none --drafter ${G}/dspark-syn.gguf --gpu-attn --o-split
            --gpu-experts 0.004)
  xeno_test(${p}gpu_follow MACHINE LABELS ${L} gpu TIMEOUT 900 ${N} REQUIRES ${p}pack-follow
            COMMAND ${RUN_CHECK} --expect "GPU FOLLOW OK" --expect "left the device"
            -- $<TARGET_FILE:test_gpu_follow> ${W}/pack-follow)
  set(R REQUIRES ${p}pack-gpux)
  xeno_test(${p}step_gpu MACHINE LABELS ${L} gpu PASS "STEP SIZE OK" ${N} ${R}
            COMMAND test_step_size ${W}/pack-gpux 0-9 300 34 16)
  xeno_test(${p}rb_gpu   MACHINE LABELS ${L} gpu PASS "ROLLBACK OK"  ${N} ${R}
            COMMAND test_rollback ${W}/pack-gpux 0-9 600)
  set(XENO_TEST_DISABLED "${XENO_TEST_DISABLED}" PARENT_SCOPE)
endfunction()
xeno_gguf_suite(gguf_ ${XENO_TEST_DATA}/gguf_syn)
xeno_gguf_suite(gguf_ud_ ${XENO_TEST_DATA}/gguf_syn_ud)

# configure summary: the disabled tests by reason (the names with --log-level=VERBOSE)
list(FILTER XENO_TEST_DISABLED EXCLUDE REGEX "^$")
set(_reasons "")
foreach(d ${XENO_TEST_DISABLED})
  string(REGEX REPLACE "^[^:]*: " "" r "${d}")
  list(APPEND _reasons "${r}")
endforeach()
list(REMOVE_DUPLICATES _reasons)
foreach(r ${_reasons})
  set(names "")
  foreach(d ${XENO_TEST_DISABLED})
    string(REGEX REPLACE ": .*$" "" t "${d}")
    string(REGEX REPLACE "^[^:]*: " "" dr "${d}")
    if(dr STREQUAL r)
      list(APPEND names ${t})
    endif()
  endforeach()
  list(LENGTH names k)
  list(JOIN names " " names)
  message(STATUS "xeno tests disabled (${k}): ${r}")
  message(VERBOSE "  ${names}")
endforeach()
