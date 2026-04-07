#include "partition.h"
#include "kernels/partition_kernels.cuh"

#include <cuda_runtime.h>
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

static void check_cuda(cudaError_t err, const char* msg)
{
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
    }
}

// Compute edge-cut on the host (used when merging multi-GPU results).
static int compute_edge_cut_host(const CSRGraph&         graph,
                                 const std::vector<int>& partition)
{
    int cut = 0;
    for (int v = 0; v < graph.num_vertices; ++v) {
        for (int e = graph.row_ptr[v]; e < graph.row_ptr[v + 1]; ++e) {
            if (partition[v] != partition[graph.col_idx[e]]) {
                ++cut;
            }
        }
    }
    return cut;
}

// ---------------------------------------------------------------------------
// partition_graph_gpu — single-GPU label-propagation partitioning
// ---------------------------------------------------------------------------
PartitionResult partition_graph_gpu(const CSRGraph& graph,
                                    int num_partitions,
                                    int device_id,
                                    int max_iters)
{
    if (num_partitions <= 0 || num_partitions > MAX_PARTITIONS) {
        throw std::invalid_argument(
            "num_partitions must be in [1, MAX_PARTITIONS=" +
            std::to_string(MAX_PARTITIONS) + "]");
    }

    check_cuda(cudaSetDevice(device_id), "cudaSetDevice");

    // ------------------------------------------------------------------
    // Allocate device memory
    // ------------------------------------------------------------------
    const size_t row_bytes   = (graph.num_vertices + 1) * sizeof(int);
    const size_t col_bytes   = graph.num_edges * sizeof(int);
    const size_t label_bytes = graph.num_vertices * sizeof(int);

    int* d_row_ptr    = nullptr;
    int* d_col_idx    = nullptr;
    int* d_labels     = nullptr;
    int* d_new_labels = nullptr;
    int* d_edge_cut   = nullptr;

    check_cuda(cudaMalloc(&d_row_ptr,    row_bytes),   "cudaMalloc row_ptr");
    check_cuda(cudaMalloc(&d_col_idx,    col_bytes),   "cudaMalloc col_idx");
    check_cuda(cudaMalloc(&d_labels,     label_bytes), "cudaMalloc labels");
    check_cuda(cudaMalloc(&d_new_labels, label_bytes), "cudaMalloc new_labels");
    check_cuda(cudaMalloc(&d_edge_cut,   sizeof(int)), "cudaMalloc edge_cut");

    // ------------------------------------------------------------------
    // Copy graph to device
    // ------------------------------------------------------------------
    check_cuda(cudaMemcpy(d_row_ptr, graph.row_ptr.data(), row_bytes,
                          cudaMemcpyHostToDevice), "cudaMemcpy row_ptr");
    check_cuda(cudaMemcpy(d_col_idx, graph.col_idx.data(), col_bytes,
                          cudaMemcpyHostToDevice), "cudaMemcpy col_idx");

    // ------------------------------------------------------------------
    // Launch configuration
    // ------------------------------------------------------------------
    const int block_size = 256;
    const int grid_size  = (graph.num_vertices + block_size - 1) / block_size;

    // ------------------------------------------------------------------
    // Initialise labels
    // ------------------------------------------------------------------
    init_labels_kernel<<<grid_size, block_size>>>(
        d_labels, graph.num_vertices, num_partitions);
    check_cuda(cudaGetLastError(), "init_labels_kernel launch");
    check_cuda(cudaDeviceSynchronize(), "init_labels_kernel sync");

    // ------------------------------------------------------------------
    // Iterative label propagation
    // ------------------------------------------------------------------
    for (int iter = 0; iter < max_iters; ++iter) {
        label_propagation_kernel<<<grid_size, block_size>>>(
            d_row_ptr, d_col_idx,
            d_labels, d_new_labels,
            graph.num_vertices, num_partitions);
        check_cuda(cudaGetLastError(), "label_propagation_kernel launch");
        check_cuda(cudaDeviceSynchronize(), "label_propagation_kernel sync");

        // Swap label buffers so next iteration reads the updated labels.
        std::swap(d_labels, d_new_labels);
    }

    // ------------------------------------------------------------------
    // Count edge cuts on device
    // ------------------------------------------------------------------
    check_cuda(cudaMemset(d_edge_cut, 0, sizeof(int)), "cudaMemset edge_cut");
    count_edge_cuts_kernel<<<grid_size, block_size>>>(
        d_row_ptr, d_col_idx, d_labels, d_edge_cut, graph.num_vertices);
    check_cuda(cudaGetLastError(), "count_edge_cuts_kernel launch");
    check_cuda(cudaDeviceSynchronize(), "count_edge_cuts_kernel sync");

    // ------------------------------------------------------------------
    // Copy results back to host
    // ------------------------------------------------------------------
    PartitionResult result;
    result.num_partitions = num_partitions;
    result.partition.resize(graph.num_vertices);

    check_cuda(cudaMemcpy(result.partition.data(), d_labels, label_bytes,
                          cudaMemcpyDeviceToHost), "cudaMemcpy labels back");
    check_cuda(cudaMemcpy(&result.edge_cut, d_edge_cut, sizeof(int),
                          cudaMemcpyDeviceToHost), "cudaMemcpy edge_cut back");

    // ------------------------------------------------------------------
    // Free device memory
    // ------------------------------------------------------------------
    cudaFree(d_row_ptr);
    cudaFree(d_col_idx);
    cudaFree(d_labels);
    cudaFree(d_new_labels);
    cudaFree(d_edge_cut);

    return result;
}

// ---------------------------------------------------------------------------
// partition_graph_multi_gpu — distribute work across all available GPUs
// ---------------------------------------------------------------------------

// Extract the induced subgraph for vertices in [v_start, v_end).
// Only edges whose both endpoints fall within that range are included.
// Vertex indices in the returned subgraph are local (0-based).
static CSRGraph extract_subgraph(const CSRGraph& graph, int v_start, int v_end)
{
    const int local_verts = v_end - v_start;

    CSRGraph sub;
    sub.num_vertices = local_verts;
    sub.row_ptr.resize(local_verts + 1, 0);

    // First pass: count qualifying edges per vertex.
    for (int lv = 0; lv < local_verts; ++lv) {
        const int gv = lv + v_start;
        for (int e = graph.row_ptr[gv]; e < graph.row_ptr[gv + 1]; ++e) {
            const int nb = graph.col_idx[e];
            if (nb >= v_start && nb < v_end) {
                ++sub.row_ptr[lv + 1];
            }
        }
    }

    // Prefix-sum to build row_ptr.
    for (int lv = 0; lv < local_verts; ++lv) {
        sub.row_ptr[lv + 1] += sub.row_ptr[lv];
    }
    sub.num_edges = sub.row_ptr[local_verts];
    sub.col_idx.resize(sub.num_edges);

    // Second pass: fill col_idx with local vertex indices.
    std::vector<int> fill_ptr = sub.row_ptr;  // copy to use as cursor
    for (int lv = 0; lv < local_verts; ++lv) {
        const int gv = lv + v_start;
        for (int e = graph.row_ptr[gv]; e < graph.row_ptr[gv + 1]; ++e) {
            const int nb = graph.col_idx[e];
            if (nb >= v_start && nb < v_end) {
                sub.col_idx[fill_ptr[lv]++] = nb - v_start;
            }
        }
    }

    return sub;
}

PartitionResult partition_graph_multi_gpu(const CSRGraph& graph,
                                          int num_partitions,
                                          int max_iters)
{
    int num_devices = 0;
    check_cuda(cudaGetDeviceCount(&num_devices), "cudaGetDeviceCount");

    if (num_devices == 0) {
        throw std::runtime_error("No CUDA devices found");
    }

    std::cout << "Using " << num_devices << " GPU(s) for partitioning.\n";

    // With a single device just run the optimised single-GPU path.
    if (num_devices == 1) {
        return partition_graph_gpu(graph, num_partitions, 0, max_iters);
    }

    // Distribute vertices as evenly as possible across devices.
    const int verts_per_device =
        (graph.num_vertices + num_devices - 1) / num_devices;

    std::vector<PartitionResult> device_results(num_devices);

    for (int dev = 0; dev < num_devices; ++dev) {
        const int v_start     = dev * verts_per_device;
        const int v_end       = std::min(v_start + verts_per_device,
                                         graph.num_vertices);
        const int local_verts = v_end - v_start;

        if (local_verts == 0) continue;

        CSRGraph subgraph = extract_subgraph(graph, v_start, v_end);

        std::cout << "  GPU " << dev
                  << ": vertices [" << v_start << ", " << v_end << ")"
                  << ", local edges " << subgraph.num_edges << "\n";

        device_results[dev] = partition_graph_gpu(
            subgraph, num_partitions, dev, max_iters);
    }

    // Merge per-device partition assignments into the full vertex array.
    PartitionResult merged;
    merged.num_partitions = num_partitions;
    merged.partition.resize(graph.num_vertices);

    for (int dev = 0; dev < num_devices; ++dev) {
        const int v_start = dev * verts_per_device;
        const int v_end   = std::min(v_start + verts_per_device,
                                     graph.num_vertices);
        for (int v = v_start; v < v_end; ++v) {
            merged.partition[v] = device_results[dev].partition[v - v_start];
        }
    }

    // Recompute edge-cut over the full graph on the host.
    merged.edge_cut = compute_edge_cut_host(graph, merged.partition);

    return merged;
}
