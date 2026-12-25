---
title: "Coming from igraph: the same questions with GraphBLAS"
description: "What to write here for a call of python-igraph, what differs without an error, and when igraph is the better choice."
---

# Coming from igraph

Most of what you ask python-igraph is one call here too, with the same numbers. Three things differ, without an error:

- **Weights are read if the graph has them.** PageRank, distances, paths, betweenness and closeness use them, where
  igraph waits for `weights="weight"`. What igraph gives for `g.pagerank()` is `ga.pagerank(G, weighted=False)`.
- **Nodes go by name, not by number.** You say `G.subgraph(["ann", "bob"])`. Results are in the order of `list(G)`.
- **Components of a directed graph are weak** in `ga.component_labels(G)`. In igraph they are strong. Say `strong=True`.

## Your graph

From a table of edges. This adds up repeated ones and leaves out loops, as `g.simplify(combine_edges="sum")` does:

```pycon
>>> import graphblas_algorithms as ga
>>> import pandas as pd
>>> df = pd.DataFrame(
...     {
...         "source": ["ann", "bob", "cat", "ann", "dan"],
...         "target": ["bob", "cat", "ann", "bob", "dan"],
...         "weight": [2, 3, 1, 4, 5],
...     }
... )
>>> G = ga.DiGraph.from_edges(df["source"], df["target"], df["weight"], dup_op="plus")
>>> G = G.without_self_loops()
>>> print(G)
DiGraph with 4 nodes and 3 edges
```

From a directed graph `g` in igraph:

```py
import graphblas_algorithms as ga
import numpy as np

source, target = np.array(g.get_edgelist()).reshape(-1, 2).T
G = ga.DiGraph.from_coo(source, target, g.es["weight"], n=g.vcount(), id_to_key=g.vs["name"])
```

Leave out the weights or the names if `g` has none, and use `ga.Graph` if it is undirected.

- **Parallel edges become one**, without an error if their weights are equal or there are none. `dup_op="plus"` adds up
  the weights, or counts the edges.
- **Loops** change core numbers and Jaccard, and not as in igraph. Take them out on both sides:
  `G.without_self_loops()`, and `g.simplify(multiple=False)`.
- **`from_coo` is only for nodes that are numbered from 0.** With the ids of a database it would make a graph as large
  as the largest id. Give those to `from_edges`.

## The same question in both

`g` and `G` are directed and have weights, `u` and `U` are undirected. `S` is a list of names, and `s` and `t` are two:

| python-igraph                                                          | Here                                                          |
| ---------------------------------------------------------------------- | ------------------------------------------------------------- |
| `g.vs["name"], g.ecount()`                                             | `list(G), G.number_of_edges()`                                |
| `g.degree(mode="in")`                                                  | `G.matrix.reduce_columnwise("count").new()`                   |
| `g.strength(mode="in", weights="weight")`                              | `G.matrix.reduce_columnwise("plus").new()`                    |
| `g.pagerank(weights="weight")`                                         | `ga.pagerank(G)`                                              |
| `g.personalized_pagerank(weights="weight", reset_vertices=S)`          | `ga.pagerank(G, personalization=G.list_to_vector(S))`         |
| `g.connected_components()`                                             | `ga.component_labels(G, strong=True)`                         |
| `g.connected_components(mode="weak")`                                  | `ga.component_labels(G)`                                      |
| `g.connected_components(mode="weak").giant()`                          | `G.subgraph(max(ga.weakly_connected_components(G), key=len))` |
| `g.coreness()`                                                         | `ga.core_number(G)`                                           |
| `g.distances(S, weights="weight")`                                     | `ga.distances(G, S).to_dense(np.inf)`                         |
| `g.get_shortest_path(s, t, weights="weight")`                          | `ga.shortest_path(G, s, t)`                                   |
| `g.betweenness(weights="weight")`                                      | `ga.betweenness_centrality(G)`                                |
| `u.betweenness(weights="weight")`                                      | `ga.betweenness_centrality(U) / 2`                            |
| `g.closeness(mode="in", weights="weight")`                             | `ga.closeness_centrality(G, wf_improved=False)`               |
| `g.harmonic_centrality(mode="in", weights="weight", normalized=False)` | `ga.harmonic_centrality(G)`                                   |
| `u.transitivity_undirected()`                                          | `ga.transitivity(U)`                                          |
| `u.transitivity_local_undirected(mode="zero")`                         | `ga.clustering(U)`                                            |
| `u.spanning_tree(weights="weight")`                                    | `ga.minimum_spanning_forest(U)`                               |
| `g.as_undirected(combine_edges="min")`                                 | `G.to_undirected(dup_op="min")`                               |
| `u.similarity_jaccard(loops=False)`                                    | `ga.node_similarity(U, "jaccard")`                            |
| `u.articulation_points()`                                              | `ga.articulation_points(U)`                                   |
| `u.bridges()`                                                          | `ga.bridges(U)`                                               |
| `g.maxflow_value(s, t, capacity="weight")`                             | `ga.maximum_flow(G, s, t).value`                              |
| `u.mincut(capacity="weight")`                                          | `ga.global_minimum_cut(U)`                                    |
| `g.delete_vertices(S)`                                                 | `G.without_nodes(S)`                                          |
| `g.induced_subgraph(S)`                                                | `G.subgraph(S)`                                               |

A result with a number for each node is a Vector, in which a 0 may be left out. `ga.core_number(G).to_dense(0)` is an
array with all of them, like igraph's list, and `G.vector_to_dict(v, fill_value=0)` puts the names to it. Row `i` of the
distances is for `S[i]`.

No call in the table changes `G`. Where igraph's `delete_vertices` changes `g`, `G.without_nodes(S)` returns a new
graph.

## What else differs

- **Components** have the row number of one of their nodes as a label, such as 0, 0, 3 where igraph has 0, 0, 1.
  `ga.number_weakly_connected_components(G)` counts them.
- **PageRank** stops when the values, which add up to 1, are off by less than 0.00001 together. For more digits, say
  `tol=1e-10, max_iter=1000`. `nx.pagerank` [stops sooner](differences.md#when-a-ranking-is-good-enough) in a large
  graph.
- **Betweenness** of an undirected graph is twice igraph's, so the table has `/ 2`. If the weights have decimals, [round
  them](important.md#with-weights): paths that igraph takes for equally long may differ here in the last digit. Where
  there are [very many shortest paths](differences.md#very-many-shortest-paths), igraph has NaN.
- **Clustering** of a directed graph counts directed triangles, as in NetworkX. igraph ignores the direction, so ask
  `U`.
- **Closeness** is about the paths that lead to a node, and in igraph about both directions. Without
  `wf_improved=False`, a node that few others can reach gets less. A node that no other can reach has no value, where
  igraph has NaN.
- **Jaccard** leaves out how much a node is like itself, which is 1 in igraph.
- **Maximum flow** takes only whole capacities. Multiply decimal ones and round them, and divide the value again.
- **No way** from `s` to `t` raises `ga.exceptions.NoPath`. igraph returns an empty list.

## When igraph is the better choice

- **For a small graph.** A call takes a tenth of a millisecond to a millisecond here, however small the graph is, and
  some microseconds in igraph.
- **To find communities**, as with Leiden or Infomap. The library has only [label propagation](groups.md). Nor does it
  list cliques, compare graphs by isomorphism, or draw them.
- **For a graph with parallel edges**, with several attributes on each edge, or one that you change edge by edge.
- **For some questions about a large graph**, such as core numbers, igraph is faster.
  [Performance](performance.md#what-will-i-gain) compares some.

## What else you can do with `G`

NetworkX's functions [take the same `G`](networkx.md), if NetworkX is installed. You can also [write your own
algorithm](own-algorithm.md) with the matrix of the graph.
