include(FetchContent)

find_package(Threads REQUIRED)
find_library(NUMA_LIB numa REQUIRED)
find_library(URING_LIB uring REQUIRED)
find_library(PCRE2_LIB pcre2-8 REQUIRED)
find_library(ICUUC_LIB icuuc)

# Logging: spdlog (system package when present, else fetched).
find_package(spdlog 1.12 CONFIG QUIET)
if(NOT spdlog_FOUND)
  FetchContent_Declare(spdlog GIT_REPOSITORY https://github.com/gabime/spdlog.git GIT_TAG v1.17.0 GIT_SHALLOW TRUE)
  FetchContent_MakeAvailable(spdlog)
endif()

# Profiling: Tracy. Always linked; without XENO_TRACY its macros compile to nothing.
set(TRACY_ENABLE ${XENO_TRACY} CACHE BOOL "" FORCE)
set(TRACY_ON_DEMAND ON CACHE BOOL "" FORCE)
set(TRACY_NO_FRAME_IMAGE ON CACHE BOOL "" FORCE)
set(TRACY_NO_VSYNC_CAPTURE ON CACHE BOOL "" FORCE)
set(TRACY_STATIC ON CACHE BOOL "" FORCE)
FetchContent_Declare(tracy GIT_REPOSITORY https://github.com/wolfpld/tracy.git GIT_TAG v0.15.0 GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(tracy)

# Vendored single-file libraries.
add_library(xeno_yyjson OBJECT ${CMAKE_SOURCE_DIR}/third_party/yyjson/yyjson.c)
target_compile_options(xeno_yyjson PRIVATE -O2)
add_library(xeno_third_party INTERFACE)
target_include_directories(xeno_third_party SYSTEM INTERFACE
    ${CMAKE_SOURCE_DIR}/third_party ${CMAKE_SOURCE_DIR}/third_party/CLI11)

if(XENO_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
      set(CMAKE_CUDA_ARCHITECTURES 89)  # Ada (RTX 40xx); pass -DCMAKE_CUDA_ARCHITECTURES=native for others
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    find_package(CUDAToolkit REQUIRED)
  else()
    message(WARNING "No CUDA compiler: building CPU-only")
    set(XENO_CUDA OFF)
  endif()
endif()
