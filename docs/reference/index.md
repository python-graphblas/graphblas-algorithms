---
title: API reference
description: "The functions of the Python library graphblas_algorithms by topic: centrality, communities, components, paths, links, bipartite graphs, matrices and trees."
---

# API reference

The functions of the library, `import graphblas_algorithms as ga`. If you call algorithms through
NetworkX, you want [NetworkX's reference](https://networkx.org/documentation/stable/reference/index.html)
instead, and the notes under [Algorithms](../algorithms.md).

Every function takes a [`ga.Graph` or `ga.DiGraph`](graphs.md) first; those that list `Matrix` for
`G` also take a plain adjacency matrix, as a directed graph. Values for nodes are a
`Vector` indexed by node number, and values for pairs of nodes are a `Matrix`; an entry that is
missing means there is no value for that node or pair. For pairs that you name, as in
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
