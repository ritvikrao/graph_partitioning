#include "generate.h"

#include <algorithm>
#include <random>
#include <stdexcept>
#include <vector>

CSRGraph generate_random_graph(int n, float p, unsigned int seed)
{
    if (n <= 0) {
        throw std::invalid_argument("n must be positive");
    }
    if (p < 0.0f || p > 1.0f) {
        throw std::invalid_argument("p must be in [0, 1]");
    }

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);

    // Build adjacency lists for an undirected graph.
    // Each undirected edge (u, v) with u < v is stored as both u→v and v→u
    // so that standard directed-graph algorithms work without modification.
    std::vector<std::vector<int>> adj(n);

    for (int u = 0; u < n; ++u) {
        for (int v = u + 1; v < n; ++v) {
            if (dist(rng) < p) {
                adj[u].push_back(v);
                adj[v].push_back(u);
            }
        }
    }

    // Sort neighbour lists for deterministic output and cache-friendly access.
    for (auto& nbrs : adj) {
        std::sort(nbrs.begin(), nbrs.end());
    }

    // Convert adjacency lists to CSR.
    CSRGraph graph;
    graph.num_vertices = n;
    graph.row_ptr.resize(n + 1);

    int total_edges = 0;
    for (int u = 0; u < n; ++u) {
        graph.row_ptr[u] = total_edges;
        total_edges += static_cast<int>(adj[u].size());
    }
    graph.row_ptr[n] = total_edges;
    graph.num_edges   = total_edges;

    graph.col_idx.reserve(total_edges);
    for (int u = 0; u < n; ++u) {
        for (int v : adj[u]) {
            graph.col_idx.push_back(v);
        }
    }

    return graph;
}
