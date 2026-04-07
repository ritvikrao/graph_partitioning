#pragma once

#include <vector>

// Compressed Sparse Row (CSR) graph representation.
//
// For a graph with n vertices and m edges:
//   row_ptr  — size n+1; row_ptr[v] is the start index in col_idx of vertex v's edges.
//              row_ptr[v+1] - row_ptr[v] == degree(v).
//   col_idx  — size m; the destination vertex of each edge.
//   values   — size m (optional); edge weights. May be left empty for unweighted graphs.
struct CSRGraph {
    int num_vertices;
    int num_edges;
    std::vector<int>   row_ptr;  // size: num_vertices + 1
    std::vector<int>   col_idx;  // size: num_edges
    std::vector<float> values;   // size: num_edges (may be empty)
};

// CSR graph stored entirely in GPU device memory.
// All pointer members point into device (GPU) allocations.
struct DeviceCSRGraph {
    int num_vertices;
    int num_edges;
    int*   row_ptr;  // device pointer, size: num_vertices + 1
    int*   col_idx;  // device pointer, size: num_edges
    float* values;   // device pointer, size: num_edges (may be nullptr)
};
