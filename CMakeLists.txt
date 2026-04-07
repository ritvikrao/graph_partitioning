cmake_minimum_required(VERSION 3.18)

project(graph_partitioning LANGUAGES CXX CUDA)

# ----- Language standards -----
set(CMAKE_CXX_STANDARD  17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# ----- CUDA toolkit -----
find_package(CUDAToolkit REQUIRED)

# ----- Source files -----
set(SOURCES
    src/main.cu
    src/graph_gen.cpp
    src/partition_host.cu
    src/kernels/partition_kernels.cu
)

add_executable(graph_partitioning ${SOURCES})

# ----- Include paths -----
target_include_directories(graph_partitioning PRIVATE
    include          # graph.h, generate.h, partition.h
    src              # lets src/ files use "kernels/partition_kernels.cuh"
)

# ----- Link CUDA runtime -----
target_link_libraries(graph_partitioning PRIVATE CUDA::cudart)

# ----- CUDA architecture targets -----
# Covers Volta (70), Turing (75), Ampere (80/86), and Ada (89).
# Adjust to match the GPUs available in your cluster.
set_target_properties(graph_partitioning PROPERTIES
    CUDA_ARCHITECTURES        "70;75;80;86;89"
    CUDA_SEPARABLE_COMPILATION ON
)

# ----- Compiler warnings -----
target_compile_options(graph_partitioning PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
    $<$<COMPILE_LANGUAGE:CUDA>:-Wall -Xcompiler -Wextra>
)
