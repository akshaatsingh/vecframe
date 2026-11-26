cmake_minimum_required(VERSION 3.22)
project(deskcam_accel VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(DESKCAM_ENABLE_SIMD "Enable AVX2 + FMA + OpenMP CPU SIMD backend" ON)
option(DESKCAM_ENABLE_CUDA "Enable NVIDIA CUDA backend when toolkit is available" ON)
option(DESKCAM_ENABLE_VULKAN "Enable Vulkan Compute fallback backend" ON)
option(DESKCAM_BUILD_TESTS "Build GoogleTest unit tests" ON)
option(DESKCAM_BUILD_BENCHMARKS "Build Google Benchmark suite" ON)
option(DESKCAM_BUILD_PYTHON "Build pybind11 Python extension module" ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Core library sources (Phase 1+)
set(DESKCAM_CORE_SOURCES
  src/common/buffer.cpp
  src/common/filters.cpp
  src/common/pipeline.cpp
  src/cpu_naive/naive_backend.cpp
)

set(DESKCAM_EXTRA_DEFS "")
set(DESKCAM_EXTRA_LIBS "")
set(DESKCAM_EXTRA_INCLUDES "")

# Optional AVX2 + OpenMP backend
if(DESKCAM_ENABLE_SIMD AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/cpu_simd/simd_backend.cpp")
  list(APPEND DESKCAM_CORE_SOURCES src/cpu_simd/simd_backend.cpp)
  list(APPEND DESKCAM_EXTRA_DEFS DESKCAM_HAS_SIMD=1)
endif()

# Optional CUDA backend
if(DESKCAM_ENABLE_CUDA AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/gpu_cuda/cuda_backend.cu")
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89-real;89-virtual" CACHE STRING "CUDA architectures" FORCE)
  endif()
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    find_package(CUDAToolkit REQUIRED)
    list(APPEND DESKCAM_CORE_SOURCES src/gpu_cuda/cuda_backend.cu)
    list(APPEND DESKCAM_EXTRA_DEFS DESKCAM_HAS_CUDA=1)
    list(APPEND DESKCAM_EXTRA_LIBS CUDA::cudart)
  else()
    message(STATUS "CUDA compiler not found; building without GPU_CUDA backend")
  endif()
endif()

# Optional Vulkan Compute backend (uses runtime dynamic loader + embedded SPIR-V)
if(DESKCAM_ENABLE_VULKAN AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/gpu_vulkan/vulkan_backend.cpp")
  list(APPEND DESKCAM_CORE_SOURCES src/gpu_vulkan/vulkan_backend.cpp)
  list(APPEND DESKCAM_EXTRA_DEFS DESKCAM_HAS_VULKAN=1)
  if(UNIX AND NOT APPLE)
    list(APPEND DESKCAM_EXTRA_LIBS dl)
  endif()
endif()

add_library(deskcam_accel STATIC ${DESKCAM_CORE_SOURCES})
target_include_directories(deskcam_accel
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${DESKCAM_EXTRA_INCLUDES}
)
target_compile_definitions(deskcam_accel PUBLIC ${DESKCAM_EXTRA_DEFS})
target_link_libraries(deskcam_accel PUBLIC ${DESKCAM_EXTRA_LIBS})
set_target_properties(deskcam_accel PROPERTIES POSITION_INDEPENDENT_CODE ON)

# Strict warnings for our C++ files (kept portable across GCC/Clang/MSVC)
if(MSVC)
  target_compile_options(deskcam_accel PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4>)
else()
  target_compile_options(deskcam_accel PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>)
endif()

# Apply AVX2/FMA/OpenMP specifically to SIMD source if present
if(DESKCAM_ENABLE_SIMD AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/cpu_simd/simd_backend.cpp")
  find_package(OpenMP)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(deskcam_accel PUBLIC OpenMP::OpenMP_CXX)
  endif()
  if(MSVC)
    set_source_files_properties(src/cpu_simd/simd_backend.cpp PROPERTIES COMPILE_FLAGS "/arch:AVX2")
  else()
    set_source_files_properties(src/cpu_simd/simd_backend.cpp PROPERTIES COMPILE_FLAGS "-mavx2 -mfma -O3")
  endif()
endif()

# GoogleTest unit tests
if(DESKCAM_BUILD_TESTS)
  enable_testing()
  include(FetchContent)
  FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.15.2
  )
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)

  add_executable(deskcam_accel_tests
    tests/test_filters.cpp
  )
  target_link_libraries(deskcam_accel_tests PRIVATE deskcam_accel GTest::gtest_main)
  include(GoogleTest)
  gtest_discover_tests(deskcam_accel_tests)
endif()

# Google Benchmark suite
if(DESKCAM_BUILD_BENCHMARKS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/bench_filters.cpp")
  include(FetchContent)
  FetchContent_Declare(
    benchmark
    GIT_REPOSITORY https://github.com/google/benchmark.git
    GIT_TAG v1.9.1
  )
  set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
  set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(benchmark)

  add_executable(deskcam_accel_bench
    benchmarks/bench_filters.cpp
  )
  target_link_libraries(deskcam_accel_bench PRIVATE deskcam_accel benchmark::benchmark)
endif()

# pybind11 zero-copy Python module
if(DESKCAM_BUILD_PYTHON AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/bindings/python_module.cpp")
  find_package(Python3 COMPONENTS Interpreter Development.Module QUIET)
  find_package(pybind11 CONFIG QUIET)
  if(Python3_FOUND AND pybind11_FOUND)
    pybind11_add_module(_deskcam_accel src/bindings/python_module.cpp)
    target_link_libraries(_deskcam_accel PRIVATE deskcam_accel)
    if(MINGW)
      target_link_options(_deskcam_accel PRIVATE -static-libgcc -static-libstdc++)
    endif()
  else()
    message(STATUS "Python3/pybind11 not found; skipping Python extension module")
  endif()
endif()
