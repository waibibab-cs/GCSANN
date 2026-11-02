# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT license.

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_COMPILE_WARNING_AS_ERROR ON)

add_executable(build_memory_index build_memory_index.cpp)
target_link_libraries(build_memory_index ${PROJECT_NAME} ${DISKANN_TOOLS_TCMALLOC_LINK_OPTIONS} Boost::program_options)

add_executable(build_stitched_index build_stitched_index.cpp)
target_link_libraries(build_stitched_index ${PROJECT_NAME} ${DISKANN_TOOLS_TCMALLOC_LINK_OPTIONS} Boost::program_options)

add_executable(build_vamana_disk_index build_vamana_disk_index.cpp)
target_link_libraries(build_vamana_disk_index ${PROJECT_NAME} ${DISKANN_TOOLS_TCMALLOC_LINK_OPTIONS} ${DISKANN_ASYNC_LIB} Boost::program_options)

add_executable(generate_page_graph generate_page_graph.cpp)
target_link_libraries(generate_page_graph ${PROJECT_NAME} ${DISKANN_TOOLS_TCMALLOC_LINK_OPTIONS} ${DISKANN_ASYNC_LIB} Boost::program_options)
add_executable(generate_laann_graph generate_laann_graph.cpp)
target_link_libraries(generate_laann_graph ${PROJECT_NAME} ${DISKANN_TOOLS_TCMALLOC_LINK_OPTIONS} ${DISKANN_ASYNC_LIB} Boost::program_options)

add_executable(search_disk_index search_disk_index.cpp)
target_link_libraries(search_disk_index ${PROJECT_NAME} ${DISKANN_ASYNC_LIB} ${DISKANN_TOOLS_TCMALLOC_LINK_OPTIONS} Boost::program_options)

# Lab11 M0: GPU writes page requests into a mapped control ring; the host only
# executes O_DIRECT/io_uring reads and stages completed pages to GPU memory.
# This is deliberately a separate executable so the CPU LAANN baseline remains
# byte-for-byte untouched while the GPU path is brought up incrementally.
if(GCSANN_BUILD_GPU_LAANN)
    add_executable(gpu_laann_io_smoke gpu_laann_io_smoke.cpp ../src/gpu_laann_io_bridge.cu)
    target_link_libraries(gpu_laann_io_smoke ${PROJECT_NAME} CUDA::cudart)
    target_include_directories(gpu_laann_io_smoke PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
    set_target_properties(gpu_laann_io_smoke PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_ARCHITECTURES 80)

    add_executable(gpu_laann_pq_probe gpu_laann_pq_probe.cpp ../src/gpu_laann_pq_probe.cu)
    target_link_libraries(gpu_laann_pq_probe CUDA::cudart)
    target_include_directories(gpu_laann_pq_probe PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
    set_target_properties(gpu_laann_pq_probe PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_ARCHITECTURES 80)

    add_executable(gpu_laann_nav_probe gpu_laann_nav_probe.cpp ../src/gpu_laann_nav_probe.cu)
    target_link_libraries(gpu_laann_nav_probe CUDA::cudart)
    target_include_directories(gpu_laann_nav_probe PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
    set_target_properties(gpu_laann_nav_probe PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_ARCHITECTURES 80)

    add_executable(gpu_laann_seed_io_m0 gpu_laann_seed_io_m0.cpp
                   ../src/gpu_laann_io_bridge.cu ../src/gpu_laann_nav_probe.cu)
    target_link_libraries(gpu_laann_seed_io_m0 ${PROJECT_NAME} CUDA::cudart)
    target_include_directories(gpu_laann_seed_io_m0 PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
    set_target_properties(gpu_laann_seed_io_m0 PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_ARCHITECTURES 80)

    add_executable(gpu_laann_page_probe gpu_laann_page_probe.cpp ../src/gpu_laann_page_probe.cu)
    target_link_libraries(gpu_laann_page_probe ${PROJECT_NAME} CUDA::cudart)
    target_include_directories(gpu_laann_page_probe PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
    set_target_properties(gpu_laann_page_probe PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_ARCHITECTURES 80)

    add_executable(gpu_laann_neighbor_probe gpu_laann_neighbor_probe.cpp ../src/gpu_laann_neighbor_probe.cu ../src/linux_async_file_reader.cpp)
    target_link_libraries(gpu_laann_neighbor_probe ${PROJECT_NAME} CUDA::cudart ${LIBURING_LIBRARY})
    target_include_directories(gpu_laann_neighbor_probe PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
    set_target_properties(gpu_laann_neighbor_probe PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_ARCHITECTURES 80)

    add_executable(gpu_laann_search_m0 gpu_laann_search_m0.cpp
                   ../src/gpu_laann_search_m0.cu ../src/gpu_laann_nav_probe.cu
                   ../src/linux_async_file_reader.cpp)
    target_link_libraries(gpu_laann_search_m0 ${PROJECT_NAME} CUDA::cudart ${LIBURING_LIBRARY})
    target_include_directories(gpu_laann_search_m0 PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
    set_target_properties(gpu_laann_search_m0 PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_ARCHITECTURES 80)
endif()

add_executable(lab3_page_coverage lab3_page_coverage.cpp)
target_link_libraries(lab3_page_coverage ${PROJECT_NAME} ${DISKANN_ASYNC_LIB} ${DISKANN_TOOLS_TCMALLOC_LINK_OPTIONS} Boost::program_options)

add_executable(lab3_1_page_hop_distribution lab3_1_page_hop_distribution.cpp)
target_link_libraries(lab3_1_page_hop_distribution ${PROJECT_NAME} ${DISKANN_ASYNC_LIB} ${DISKANN_TOOLS_TCMALLOC_LINK_OPTIONS} Boost::program_options)

add_executable(lab3_2_nngp_guidance_distance lab3_2_nngp_guidance_distance.cpp)
target_link_libraries(lab3_2_nngp_guidance_distance ${PROJECT_NAME} ${DISKANN_ASYNC_LIB} ${DISKANN_TOOLS_TCMALLOC_LINK_OPTIONS} Boost::program_options)

add_executable(lab3_3_true_nep_guidance lab3_3_true_nep_guidance.cpp)
target_link_libraries(lab3_3_true_nep_guidance ${PROJECT_NAME} ${DISKANN_ASYNC_LIB} ${DISKANN_TOOLS_TCMALLOC_LINK_OPTIONS} Boost::program_options)

add_executable(lab4_2_cold_page_stability lab4_2_cold_page_stability.cpp)
target_link_libraries(lab4_2_cold_page_stability ${PROJECT_NAME} ${DISKANN_ASYNC_LIB} ${DISKANN_TOOLS_TCMALLOC_LINK_OPTIONS} Boost::program_options)

add_executable(lab6_2_top_delete_page_navigation lab6_2_top_delete_page_navigation.cpp)
target_link_libraries(lab6_2_top_delete_page_navigation ${PROJECT_NAME} ${DISKANN_ASYNC_LIB} ${DISKANN_TOOLS_TCMALLOC_LINK_OPTIONS} Boost::program_options)

add_executable(recommend_vamana_graph_degree recommend_vamana_graph_degree.cpp)
target_link_libraries(recommend_vamana_graph_degree ${PROJECT_NAME} ${DISKANN_TOOLS_TCMALLOC_LINK_OPTIONS} ${DISKANN_ASYNC_LIB} Boost::program_options)

if (NOT MSVC)
    install(TARGETS build_memory_index
            build_stitched_index
            build_vamana_disk_index
            generate_page_graph
            generate_laann_graph
            lab3_page_coverage
            lab3_1_page_hop_distribution
            lab3_2_nngp_guidance_distance
            lab3_3_true_nep_guidance
            lab4_2_cold_page_stability
            lab6_2_top_delete_page_navigation
            recommend_vamana_graph_degree
            search_disk_index
            RUNTIME
    )
endif()
