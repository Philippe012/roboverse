cmake_minimum_required(VERSION 3.25)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
if(NOT CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING "Target compute capabilities")
endif()

project(roboverse LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

option(ROBOVERSE_WITH_CUTLASS "Benchmark against CUTLASS (fetches pinned headers)" ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

file(GLOB kernel_sources CONFIGURE_DEPENDS kernels/*/*.cu)
add_library(roboverse_kernels STATIC ${kernel_sources})
target_include_directories(roboverse_kernels PUBLIC include kernels)
target_compile_options(roboverse_kernels PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
target_link_libraries(roboverse_kernels PUBLIC CUDA::cudart)
set_target_properties(roboverse_kernels PROPERTIES POSITION_INDEPENDENT_CODE ON)

file(GLOB bench_sources CONFIGURE_DEPENDS bench/*.cpp)
add_executable(roboverse_bench ${bench_sources})
target_compile_options(roboverse_bench PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra>")
target_link_libraries(roboverse_bench PRIVATE roboverse_kernels CUDA::cublas)
if(ROBOVERSE_WITH_CUTLASS)
  include(cmake/cutlass.cmake)
  target_sources(roboverse_bench PRIVATE bench/cutlass_gemm.cu)
  target_link_libraries(roboverse_bench PRIVATE cutlass_headers)
  target_compile_definitions(roboverse_bench PRIVATE ROBOVERSE_WITH_CUTLASS)
endif()

add_executable(check_device tools/check_device.cu)
add_executable(vector_add tools/vector_add.cu)
target_link_libraries(check_device PRIVATE roboverse_kernels)
target_link_libraries(vector_add PRIVATE roboverse_kernels)

