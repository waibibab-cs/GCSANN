cmake_minimum_required(VERSION 3.18)
project(gcsann_lab11_gpu_io LANGUAGES CXX CUDA)

# Standalone build for Lab11 M0.  It intentionally avoids DiskANN's MKL-based
# build graph because this smoke test only needs CUDA and the existing io_uring
# reader.  The normal top-level CMake target remains available in a full
# GCSANN development environment.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)
find_library(LIBURING_LIBRARY NAMES uring REQUIRED)

add_executable(gpu_laann_io_smoke
    ../apps/gpu_laann_io_smoke.cpp
    ../src/gpu_laann_io_bridge.cu
    ../src/linux_async_file_reader.cpp)
target_include_directories(gpu_laann_io_smoke PRIVATE ../include)
target_link_libraries(gpu_laann_io_smoke PRIVATE CUDA::cudart ${LIBURING_LIBRARY})
set_target_properties(gpu_laann_io_smoke PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_ARCHITECTURES 80)

add_executable(gpu_laann_pq_probe
    ../apps/gpu_laann_pq_probe.cpp
    ../src/gpu_laann_pq_probe.cu)
target_include_directories(gpu_laann_pq_probe PRIVATE ../include)
target_link_libraries(gpu_laann_pq_probe PRIVATE CUDA::cudart)
set_target_properties(gpu_laann_pq_probe PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_ARCHITECTURES 80)

add_executable(gpu_laann_nav_probe
    ../apps/gpu_laann_nav_probe.cpp
    ../src/gpu_laann_nav_probe.cu)
target_include_directories(gpu_laann_nav_probe PRIVATE ../include)
target_link_libraries(gpu_laann_nav_probe PRIVATE CUDA::cudart)
set_target_properties(gpu_laann_nav_probe PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_ARCHITECTURES 80)

add_executable(gpu_laann_seed_io_m0
    ../apps/gpu_laann_seed_io_m0.cpp
    ../src/gpu_laann_io_bridge.cu
    ../src/gpu_laann_nav_probe.cu
    ../src/linux_async_file_reader.cpp)
target_include_directories(gpu_laann_seed_io_m0 PRIVATE ../include)
target_link_libraries(gpu_laann_seed_io_m0 PRIVATE CUDA::cudart ${LIBURING_LIBRARY})
set_target_properties(gpu_laann_seed_io_m0 PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_ARCHITECTURES 80)

add_executable(gpu_laann_page_probe
    ../apps/gpu_laann_page_probe.cpp
    ../src/gpu_laann_page_probe.cu
    ../src/linux_async_file_reader.cpp)
target_include_directories(gpu_laann_page_probe PRIVATE ../include)
target_link_libraries(gpu_laann_page_probe PRIVATE CUDA::cudart ${LIBURING_LIBRARY})
set_target_properties(gpu_laann_page_probe PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_ARCHITECTURES 80)

add_executable(gpu_laann_neighbor_probe
    ../apps/gpu_laann_neighbor_probe.cpp
    ../src/gpu_laann_neighbor_probe.cu
    ../src/linux_async_file_reader.cpp)
target_include_directories(gpu_laann_neighbor_probe PRIVATE ../include)
target_link_libraries(gpu_laann_neighbor_probe PRIVATE CUDA::cudart ${LIBURING_LIBRARY})
set_target_properties(gpu_laann_neighbor_probe PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_ARCHITECTURES 80)

add_executable(gpu_laann_search_m0
    ../apps/gpu_laann_search_m0.cpp
    ../src/gpu_laann_search_m0.cu
    ../src/gpu_laann_nav_probe.cu
    ../src/linux_async_file_reader.cpp)
target_include_directories(gpu_laann_search_m0 PRIVATE ../include)
target_link_libraries(gpu_laann_search_m0 PRIVATE CUDA::cudart ${LIBURING_LIBRARY})
set_target_properties(gpu_laann_search_m0 PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_ARCHITECTURES 80)

add_executable(gpu_laann_search_m1
    ../apps/gpu_laann_search_m1.cpp
    ../src/gpu_laann_search_m0.cu
    ../src/gpu_laann_nav_probe.cu
    ../src/linux_async_file_reader.cpp)
target_include_directories(gpu_laann_search_m1 PRIVATE ../include)
target_link_libraries(gpu_laann_search_m1 PRIVATE CUDA::cudart ${LIBURING_LIBRARY})
set_target_properties(gpu_laann_search_m1 PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_ARCHITECTURES 80)
