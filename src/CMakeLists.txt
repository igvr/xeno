file(GLOB XENO_SRC CONFIGURE_DEPENDS
     core/*.cpp platform/*.cpp io/*.cpp kernels/cpu/*.cpp model/*.cpp runtime/*.cpp tokenizer/*.cpp server/*.cpp)
list(FILTER XENO_SRC EXCLUDE REGEX ".*_amx\\.cpp$")
list(FILTER XENO_SRC EXCLUDE REGEX ".*/core/log\\.cpp$")
file(GLOB XENO_AMX_SRC CONFIGURE_DEPENDS kernels/cpu/*_amx.cpp)

# These kernels reproduce scalar reference loops bit for bit: products rounded separately, FMA only where written.
set_source_files_properties(kernels/cpu/hc_ops.cpp kernels/cpu/swiglu.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")

add_library(xeno_core STATIC ${XENO_SRC} $<TARGET_OBJECTS:xeno_yyjson>)
target_include_directories(xeno_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(xeno_core PUBLIC xeno_third_party spdlog::spdlog Tracy::TracyClient Threads::Threads
                      ${NUMA_LIB} ${URING_LIB} ${PCRE2_LIB})
xeno_target_flags(xeno_core)
if(ICUUC_LIB)
  target_link_libraries(xeno_core PUBLIC ${ICUUC_LIB})
  target_compile_definitions(xeno_core PRIVATE XENO_HAVE_ICU=1)
endif()

# The logger is configured by a static initializer; linked as objects into every executable so it is never dropped.
add_library(xeno_log OBJECT core/log.cpp)
target_include_directories(xeno_log PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(xeno_log PRIVATE spdlog::spdlog Tracy::TracyClient)
xeno_target_flags(xeno_log)
target_sources(xeno_core INTERFACE $<TARGET_OBJECTS:xeno_log>)

add_library(xeno_amx OBJECT ${XENO_AMX_SRC})
target_include_directories(xeno_amx PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(xeno_amx PRIVATE xeno_third_party spdlog::spdlog Tracy::TracyClient)
xeno_target_flags(xeno_amx)
target_compile_options(xeno_amx PRIVATE ${XENO_AMX_FLAGS})
target_sources(xeno_core PRIVATE $<TARGET_OBJECTS:xeno_amx>)

if(XENO_CUDA)
  file(GLOB XENO_CUDA_SRC CONFIGURE_DEPENDS kernels/cuda/*.cu kernels/cuda/*.cpp runtime/*.cu)
  list(FILTER XENO_CUDA_SRC EXCLUDE REGEX ".*/gpu_stub\\.cpp$")
  add_library(xeno_cuda STATIC ${XENO_CUDA_SRC})
  target_include_directories(xeno_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_options(xeno_cuda PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -lineinfo --expt-relaxed-constexpr>)
  target_link_libraries(xeno_cuda PUBLIC CUDA::cudart CUDA::cublas CUDA::cuda_driver spdlog::spdlog Tracy::TracyClient)
  if(XENO_TRACY)
    target_link_libraries(xeno_cuda PUBLIC CUDA::cupti)
  endif()
  target_link_libraries(xeno_core PUBLIC xeno_cuda)
  # xeno_cuda uses core (checks, trace): a cycle of static libraries, which CMake repeats on the link line
  target_link_libraries(xeno_cuda INTERFACE $<LINK_ONLY:xeno_core>)
  target_compile_definitions(xeno_core PUBLIC XENO_HAVE_CUDA=1)
else()
  target_sources(xeno_core PRIVATE kernels/cuda/gpu_stub.cpp)  # GpuMoe / GpuAttn that report no device
endif()
