#include <cuda_runtime.h>

#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "generate.h"
#include "graph.h"
#include "partition.h"

static void print_usage(const char* prog)
{
    std::cerr
        << "Usage: " << prog
        << " [num_vertices] [num_partitions] [edge_prob] [seed]\n"
        << "  num_vertices   — number of graph vertices       (default: 1024)\n"
        << "  num_partitions — desired partition count        (default: 4)\n"
        << "  edge_prob      — Erdos-Renyi edge probability   (default: 0.01)\n"
        << "  seed           — RNG seed                       (default: 42)\n";
}

int main(int argc, char* argv[])
{
    // ------------------------------------------------------------------
    // Parse command-line arguments
    // ------------------------------------------------------------------
    int          num_vertices   = 1024;
    int          num_partitions = 4;
    float        edge_prob      = 0.01f;
    unsigned int seed           = 42;

    try {
        if (argc >= 2) num_vertices   = std::stoi(argv[1]);
        if (argc >= 3) num_partitions = std::stoi(argv[2]);
        if (argc >= 4) edge_prob      = std::stof(argv[3]);
        if (argc >= 5) seed           = static_cast<unsigned int>(std::stoul(argv[4]));
    } catch (const std::exception& e) {
        std::cerr << "Argument error: " << e.what() << "\n";
        print_usage(argv[0]);
        return 1;
    }

    std::cout << "=== Distributed Graph Partitioning ===\n"
              << "  Vertices   : " << num_vertices   << "\n"
              << "  Partitions : " << num_partitions << "\n"
              << "  Edge prob  : " << edge_prob      << "\n"
              << "  Seed       : " << seed           << "\n\n";

    // ------------------------------------------------------------------
    // Generate random graph in CSR format
    // ------------------------------------------------------------------
    std::cout << "Generating random graph...\n";
    auto t0 = std::chrono::high_resolution_clock::now();
    CSRGraph graph;
    try {
        graph = generate_random_graph(num_vertices, edge_prob, seed);
    } catch (const std::exception& e) {
        std::cerr << "Graph generation failed: " << e.what() << "\n";
        return 1;
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double gen_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::cout << "  Vertices : " << graph.num_vertices << "\n"
              << "  Edges    : " << graph.num_edges
              << "  (undirected: " << graph.num_edges / 2 << ")\n"
              << "  Time     : " << gen_ms << " ms\n\n";

    // ------------------------------------------------------------------
    // Enumerate available CUDA devices
    // ------------------------------------------------------------------
    int num_devices = 0;
    cudaGetDeviceCount(&num_devices);
    std::cout << "Available CUDA devices: " << num_devices << "\n";

    if (num_devices == 0) {
        std::cerr << "No CUDA devices found.  Exiting.\n";
        return 1;
    }

    for (int d = 0; d < num_devices; ++d) {
        cudaDeviceProp prop{};
        cudaGetDeviceProperties(&prop, d);
        std::cout << "  GPU " << d << ": " << prop.name
                  << "  (" << prop.totalGlobalMem / (1024 * 1024) << " MiB)\n";
    }
    std::cout << "\n";

    // ------------------------------------------------------------------
    // Partition the graph (multi-GPU when available)
    // ------------------------------------------------------------------
    std::cout << "Partitioning graph...\n";
    auto t2 = std::chrono::high_resolution_clock::now();
    PartitionResult result;
    try {
        if (num_devices > 1) {
            result = partition_graph_multi_gpu(graph, num_partitions);
        } else {
            result = partition_graph_gpu(graph, num_partitions, /*device_id=*/0);
        }
    } catch (const std::exception& e) {
        std::cerr << "Partitioning failed: " << e.what() << "\n";
        return 1;
    }
    auto t3 = std::chrono::high_resolution_clock::now();
    double part_ms =
        std::chrono::duration<double, std::milli>(t3 - t2).count();

    std::cout << "  Edge cut (directed): " << result.edge_cut << "\n"
              << "  Edge cut (undirected): " << result.edge_cut / 2 << "\n"
              << "  Time: " << part_ms << " ms\n\n";

    // ------------------------------------------------------------------
    // Print partition sizes
    // ------------------------------------------------------------------
    std::vector<int> sizes(num_partitions, 0);
    for (int p : result.partition) {
        if (p >= 0 && p < num_partitions) {
            ++sizes[p];
        }
    }

    std::cout << "Partition sizes:\n";
    for (int i = 0; i < num_partitions; ++i) {
        std::cout << "  Partition " << i << ": " << sizes[i] << " vertices\n";
    }

    return 0;
}
