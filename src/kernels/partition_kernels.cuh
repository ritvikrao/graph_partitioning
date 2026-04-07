#pragma once

#include <cuda_runtime.h>

// Maximum number of partitions supported by the label-propagation kernel.
// Raising this limit increases per-thread register pressure.
#define MAX_PARTITIONS 64

// ---------------------------------------------------------------------------
// Kernel declarations
// ---------------------------------------------------------------------------

// Initialize partition labels so that vertex v starts in partition (v % num_partitions).
__global__ void init_labels_kernel(int* labels,
                                   int  num_vertices,
                                   int  num_partitions);

// One label-propagation step.
//
// Each vertex adopts the partition label that occurs most frequently among
// its neighbours.  Ties are broken by keeping the current label.
// new_labels must be a separate buffer from labels; they are swapped by the
// caller after each iteration.
__global__ void label_propagation_kernel(const int* row_ptr,
                                         const int* col_idx,
                                         const int* labels,
                                         int*       new_labels,
                                         int        num_vertices,
                                         int        num_partitions);

// Count directed edges that cross partition boundaries.
// edge_cut[0] is incremented atomically for every crossing edge.
__global__ void count_edge_cuts_kernel(const int* row_ptr,
                                       const int* col_idx,
                                       const int* labels,
                                       int*       edge_cut,
                                       int        num_vertices);
