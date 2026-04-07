#include "partition_kernels.cuh"

// ---------------------------------------------------------------------------
// init_labels_kernel
// ---------------------------------------------------------------------------
__global__ void init_labels_kernel(int* labels,
                                   int  num_vertices,
                                   int  num_partitions)
{
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < num_vertices) {
        labels[v] = v % num_partitions;
    }
}

// ---------------------------------------------------------------------------
// label_propagation_kernel
//
// Per-thread scratch space: counts[MAX_PARTITIONS] lives in registers.
// With MAX_PARTITIONS = 64 this is 256 bytes/thread — acceptable for a
// starter implementation.  For very large partition counts consider using
// shared-memory histograms instead.
// ---------------------------------------------------------------------------
__global__ void label_propagation_kernel(const int* row_ptr,
                                         const int* col_idx,
                                         const int* labels,
                                         int*       new_labels,
                                         int        num_vertices,
                                         int        num_partitions)
{
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= num_vertices) return;

    int start = row_ptr[v];
    int end   = row_ptr[v + 1];

    // Isolated vertex: keep current label.
    if (start == end) {
        new_labels[v] = labels[v];
        return;
    }

    // Vote count for each candidate partition.
    int counts[MAX_PARTITIONS] = {};

    for (int e = start; e < end; ++e) {
        int lbl = labels[col_idx[e]];
        if (lbl >= 0 && lbl < MAX_PARTITIONS) {
            ++counts[lbl];
        }
    }

    // Adopt the label with the most votes; keep current label on a tie.
    int best       = labels[v];
    int best_count = 0;
    for (int p = 0; p < num_partitions; ++p) {
        if (counts[p] > best_count) {
            best_count = counts[p];
            best       = p;
        }
    }

    new_labels[v] = best;
}

// ---------------------------------------------------------------------------
// count_edge_cuts_kernel
// ---------------------------------------------------------------------------
__global__ void count_edge_cuts_kernel(const int* row_ptr,
                                       const int* col_idx,
                                       const int* labels,
                                       int*       edge_cut,
                                       int        num_vertices)
{
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= num_vertices) return;

    int part_v = labels[v];
    for (int e = row_ptr[v]; e < row_ptr[v + 1]; ++e) {
        if (labels[col_idx[e]] != part_v) {
            atomicAdd(edge_cut, 1);
        }
    }
}
