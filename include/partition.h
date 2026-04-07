#pragma once

#include "graph.h"
#include <vector>

// Result of a graph partitioning operation.
struct PartitionResult {
    // partition[v] = partition id assigned to vertex v, in [0, num_partitions).
    std::vector<int> partition;
    int num_partitions;
    // Number of directed edges (u, v) where partition[u] != partition[v].
    // For an undirected graph stored with both directions, the undirected
    // edge-cut count is edge_cut / 2.
    int edge_cut;
};

// Partition the graph on a single GPU using iterative label propagation.
//
// Parameters:
//   graph          — input graph in CSR format
//   num_partitions — desired number of partitions (must be <= MAX_PARTITIONS = 64)
//   device_id      — CUDA device to use (default: 0)
//   max_iters      — maximum label-propagation iterations (default: 20)
PartitionResult partition_graph_gpu(const CSRGraph& graph,
                                    int num_partitions,
                                    int device_id = 0,
                                    int max_iters = 20);

// Partition the graph across all available GPUs.
//
// Vertices are distributed evenly across devices.  Each GPU builds the
// induced sub-graph for its vertex range and runs label propagation locally.
// Results are merged on the host and the final edge-cut is recomputed over
// the full graph.
//
// Falls back to single-GPU when only one CUDA device is present.
PartitionResult partition_graph_multi_gpu(const CSRGraph& graph,
                                          int num_partitions,
                                          int max_iters = 20);
