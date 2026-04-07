# graph_partitioning

A distributed graph partitioning library that runs across a cluster of GPUs.
CUDA kernels perform local partitioning work (label propagation) while the
host code manages data movement between devices.

---

## Repository layout

```
graph_partitioning/
├── CMakeLists.txt              # CMake build system
├── include/
│   ├── graph.h                 # CSR graph data structure (host + device)
│   ├── generate.h              # Random graph generation interface
│   └── partition.h             # Partitioning interface & result type
└── src/
    ├── main.cu                 # Entry point: generate → enumerate GPUs → partition
    ├── graph_gen.cpp           # Erdős–Rényi random graph generator (CSR output)
    ├── partition_host.cu       # Host code: data transfer, kernel launches, multi-GPU
    └── kernels/
        ├── partition_kernels.cuh   # CUDA kernel declarations
        └── partition_kernels.cu    # CUDA kernel implementations
```

---

## Graph representation

Graphs are stored in **Compressed Sparse Row (CSR)** format:

| Field       | Size          | Description                                         |
|-------------|---------------|-----------------------------------------------------|
| `row_ptr`   | `n + 1` ints  | `row_ptr[v]` = start index of vertex `v`'s edges   |
| `col_idx`   | `m` ints      | destination vertex of each edge                     |
| `values`    | `m` floats    | edge weights (optional, may be empty)               |

Undirected edges are stored in both directions (u→v and v→u).

---

## Partitioning algorithm

The library uses **label propagation**:

1. **Initialise** — vertex `v` is assigned label `v % num_partitions`.
2. **Propagate** — each vertex adopts the most common label among its neighbours.
3. **Repeat** for up to `max_iters` iterations (default: 20).
4. **Edge cut** — count directed edges crossing partition boundaries.

For multi-GPU runs the graph is split into equal vertex ranges.  Each GPU
builds the **induced sub-graph** for its range and runs label propagation
independently.  Results are merged on the host and the final edge cut is
recomputed over the full graph.

---

## Requirements

- CMake ≥ 3.18
- CUDA Toolkit ≥ 11.0 (with `nvcc`)
- A C++17-capable host compiler (GCC / Clang)
- One or more NVIDIA GPUs (Volta / sm_70 or newer recommended)

---

## Building

```bash
cmake -S . -B build
cmake --build build --parallel
```

To target a specific GPU architecture (e.g. Ampere sm_80 only):

```bash
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build --parallel
```

---

## Running

```
./build/graph_partitioning [num_vertices] [num_partitions] [edge_prob] [seed]
```

| Argument        | Default | Description                                  |
|-----------------|---------|----------------------------------------------|
| `num_vertices`  | 1024    | Number of graph vertices                     |
| `num_partitions`| 4       | Desired number of partitions (max 64)        |
| `edge_prob`     | 0.01    | Erdős–Rényi edge probability                 |
| `seed`          | 42      | RNG seed for reproducibility                 |

### Example

```bash
# 4096-vertex graph, 8 partitions, ~2 % edge density
./build/graph_partitioning 4096 8 0.02 123
```

Sample output:

```
=== Distributed Graph Partitioning ===
  Vertices   : 4096
  Partitions : 8
  Edge prob  : 0.02
  Seed       : 123

Generating random graph...
  Vertices : 4096
  Edges    : 671804  (undirected: 335902)
  Time     : 312.5 ms

Available CUDA devices: 2
  GPU 0: NVIDIA A100-SXM4-40GB  (40960 MiB)
  GPU 1: NVIDIA A100-SXM4-40GB  (40960 MiB)

Using 2 GPU(s) for partitioning.
  GPU 0: vertices [0, 2048), local edges 168012
  GPU 1: vertices [2048, 4096), local edges 168104
Partitioning graph...
  Edge cut (directed)  : 84620
  Edge cut (undirected): 42310
  Time: 5.3 ms

Partition sizes:
  Partition 0: 512 vertices
  ...
```
