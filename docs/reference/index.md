---
title: API reference
description: "The functions of the Python library graphblas_algorithms by topic: centrality, communities, components, paths, links, bipartite graphs, matrices and trees."
---

# API reference

The functions of the library, `import graphblas_algorithms as ga`, almost 300 of them. If you call algorithms
through NetworkX, you want
[NetworkX's reference](https://networkx.org/documentation/stable/reference/index.html) instead, and the notes
under [Algorithms](../algorithms.md).

Every function takes a [`ga.Graph` or `ga.DiGraph`](graphs.md) first, or a plain adjacency matrix `A`. It reads
a matrix as a directed graph, even a symmetric one, with each edge there and back. For an undirected graph pass
`ga.Graph(A)`. Some functions ask for it. Others give another answer without it: `degree_centrality`,
`core_number`, `wiener_index` and `cut_size` count everything twice.

Values for nodes are a `Vector` indexed by node number, and values for pairs of nodes are a `Matrix`; an
entry that is missing means there is no value for that node or pair. For pairs that you name, as in
`ga.jaccard_coefficient(G, u, v)`, you get a number, or an array if `u` and `v` are lists.
[Use it as a library](../library.md) explains both with examples.

- [Graphs](graphs.md)
- [Centrality and link analysis](centrality.md)
- [Clustering, communities and cores](clustering.md)
- [Components and traversal](components.md)
- [Shortest paths and distances](paths.md)
- [Link prediction, boundaries and cuts](links.md)
- [Bipartite graphs](bipartite.md)
- [Graph matrices](linalg.md)
- [Operators and structure](structure.md)

## Only in the library

NetworkX has no function like these, or one that takes or returns something else.

| Function                                                                                          | What it finds                                                    |
| ------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------- |
| [`ga.personalized_pagerank`, `ga.approximate_personalized_pagerank`](centrality.md#link-analysis) | The PageRank around each of many seeds, exact or approximate     |
| [`ga.node_similarity`](links.md#similar-nodes)                                                    | The nodes most like each node, by the neighbors they share       |
| [`ga.project`](links.md#similar-nodes)                                                            | Which nodes on one side share a neighbor, as a graph             |
| [`ga.approximate_harmonic_centrality`](centrality.md#centrality)                                  | How close each node is to the others, estimated from a sample    |
| [`ga.component_labels`](components.md#components)                                                 | The component of each node                                       |
| [`ga.label_propagation`](clustering.md#communities)                                               | Communities, quickly                                             |
| [`ga.local_cluster`](clustering.md#communities)                                                   | The group around each of some nodes, and how well it stands out  |
| [`ga.maximal_matching(G, weighted=True)`](structure.md#matchings)                                 | Pairs of nodes along the heaviest edges                          |
| [`ga.classify_nodes`](clustering.md#labels-for-nodes)                                             | A label for each node, from the labels of a few                  |
| [`ga.fast_random_projection`](links.md#vectors-for-nodes)                                         | A vector for each node, to compare, search or learn from         |
| [`ga.spectral_embedding`](links.md#vectors-for-nodes)                                             | Coordinates for each node, to draw a graph or find its parts     |
| [`ga.graphlet_counts`](structure.md#small-subgraphs)                                              | How many small subgraphs of each kind each node is in            |
| [`ga.bfs`](components.md#searches)                                                                | The level and the parent of each node in a breadth-first search  |
| [`ga.nearest_source`](paths.md#shortest-paths)                                                    | Which of several nodes each node is nearest to, and how far away |
| [`ga.lowest_common_ancestors`](components.md#lowest-common-ancestors)                             | The nearest ancestor that two nodes share, for many pairs        |
| [`ga.effective_resistance`](paths.md#effective-resistance)                                        | How far apart two nodes are when every path between them counts  |
| [`ga.approximate_diameter`](paths.md#distance-measures)                                           | A lower bound of the diameter, from two or four searches         |
| [`ga.strongest_neighbors`](structure.md#subgraphs)                                                | The graph of the strongest edges of each node                    |
| [`ga.contract`](structure.md#contraction)                                                         | The graph between groups of nodes                                |
| [`ga.rewire`](structure.md#random-graphs)                                                         | A random graph with the same degrees, to compare with            |
| [`ga.truss_number`](clustering.md#cores-and-trusses)                                              | The largest k-truss that holds each edge                         |
| [`ga.maximal_independent_set`, `ga.greedy_color`](structure.md#independent-sets-and-colorings)    | Nodes with no edge between them                                  |
