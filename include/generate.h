#pragma once

#include "graph.h"

// Generate a random undirected Erdős–Rényi graph in CSR format.
//
// For each unordered pair (u, v) with u != v an edge is included with
// probability p.  The resulting CSR representation stores both directions
// (u→v and v→u) so that all standard graph algorithms work without
// special-casing undirected edges.
//
// Parameters:
//   n    — number of vertices (must be > 0)
//   p    — edge probability in [0, 1]
//   seed — RNG seed for reproducibility
CSRGraph generate_random_graph(int n, float p, unsigned int seed = 42);
