---
title: What is new since 2023.10.0
description: New functions, what is faster, what can break your code when you upgrade from graphblas-algorithms 2023.10.0, and answers that were wrong.
---

# What is new

This page compares the package with the release 2023.10.0. If you used that one, see
[What can break your code](#what-can-break-your-code) before you upgrade. If you are new, the first section
is a short tour, and [the guides](index.md#next) show how to start.

## What you can do now

**Run most of NetworkX's common algorithms.** The backend had 81 functions and has more than 300. New are shortest paths
with Dijkstra's names, A*, eccentricity and diameter; closeness, betweenness and other centralities; components,
bridges, searches, cycles and topological sorting; maximum flows and connectivity; the Fiedler vector; communities,
k-cores, spanning trees, matchings and colorings; bipartite graphs, link prediction, assortativity and more.
[Algorithms](algorithms.md) lists them all, with what each does not support.

**Leave `nx.Graph` out.** [Make a graph](make-a-graph.md) from a table, arrays or a matrix, with names if you have them.
Read it as you would one of NetworkX's, with `G.edges`, `G.degree` or `G["ann"]`. To change it,
[make a new graph of it](change.md).

**Ask what NetworkX cannot answer.** The library has functions of its own: PageRank around many seeds at once,
the nodes most similar to each node, communities as a vector of labels, the graph between groups of nodes,
effective resistance, how many small subgraphs of each kind a node is in, pairs of nodes along the heaviest edges,
coordinates to draw or group the nodes by, and more. See [Only in the library](reference/index.md#only-in-the-library).

**Set roughly how much memory a call may take,** with `chunksize="256 MiB"`, in betweenness centrality and other
functions that search from every node.

**Share a graph between threads.** They can all call algorithms on it at the same time.
[A graph in a service](service.md#threads) says what else is safe.

## What is faster

Seconds for the first call on a graph that is already converted, with four threads and the same version of
python-graphblas for both. They are medians of five on a quiet machine, an Apple M5 Pro, in December 2026. The JIT was
on, which [makes little difference](performance.md#the-jit) for most functions:

| Function                                 | Graph                                           | 2023.10.0 | Now    |
| ---------------------------------------- | ----------------------------------------------- | --------- | ------ |
| `bellman_ford_path`                      | Grid of 250,000 nodes with weights              | 2.4       | 0.028  |
| `single_source_bellman_ford_path_length` | The same                                        | 0.67      | 0.040  |
| `single_source_shortest_path_length`     | Path of 100,000 nodes                           | 1.5       | 0.011  |
| `floyd_warshall_numpy`                   | 500 nodes, about 2,500 edges                    | 0.20      | 0.0036 |
| `ancestors`                              | Links between web pages, 5 million (web-Google) | 0.57      | 0.15   |
| `pagerank` with `tol=1e-10`              | The same                                        | 1.2       | 0.27   |
| `intersection` with itself               | The same                                        | 0.12      | 0.0077 |
| `inter_community_edges`, 100 groups      | 500,000 links between people (soc-Epinions1)    | 0.57      | 0.011  |
| `square_clustering`                      | 200,000 nodes, about 400,000 edges              | 1.1       | 0.040  |
| `k_truss` with `k=4`                     | 500,000 edges, very many of them at a few nodes | 1.8       | 0.21   |

Later calls on the same graph are often a little faster, as it
[remembers](performance.md#what-a-graph-remembers) what it has worked out. Triangles, and clustering of
undirected graphs, take about as long as before for all nodes. For a few nodes only the edges around them are read:
`nx.triangles(G, nodes)` for 100 nodes of a graph with 500,000 edges takes 0.7 milliseconds instead of 130.

## What can break your code

You need Python 3.11, python-graphblas 2026.11.0, suitesparse-graphblas 10.5, NumPy 2.0 and SciPy 1.13, or newer.
If you use NetworkX, it must be 3.6 or newer. An older suitesparse-graphblas will not do: 9.x gives some wrong
centralities, without an error. On conda-forge its name is `python-suitesparse-graphblas`.

With pip, name NetworkX and pandas too, or it leaves them as they are. An old NetworkX gives no warning:

```bash
pip install -U graphblas-algorithms networkx pandas
```

### If you call the library

`ga.Graph` is for undirected graphs, and now refuses a matrix that is not symmetric. The first example of the
old README had one. Some answers were right, but `ga.transitivity`, which is at most 1, gave 1.5. Such a matrix
needs a `ga.DiGraph`:

```pycon
>>> import graphblas as gb
>>> import graphblas_algorithms as ga
>>> M = gb.Matrix.from_coo([0, 0, 1, 2], [1, 2, 2, 0], 1.0)
>>> ga.Graph(M)
Traceback (most recent call last):
ValueError: The matrix of an undirected graph must be symmetric, but ...
>>> hubs, authorities = ga.hits(ga.DiGraph(M))
```

These are gone or have another name:

| In 2023.10.0                                                                                                       | Now                                                                      |
| ------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------ |
| `ga.clustering_directed`, `average_clustering_directed`, `single_clustering_directed`, `transitivity_directed`     | The names without `_directed`, which take both kinds of graph            |
| `ga.MultiGraph`, `ga.MultiDiGraph`                                                                                 | Gone. They kept one edge between two nodes. `from_networkx` has `dup_op` |
| `nbunch`, `nbunch1`, `nbunch2` and `partition`, given by name                                                      | `S` and `T`                                                              |
| `n=` in `ga.ego_graph`, `ga.is_isolate` and `ga.node_connected_component`, `idx=` in `ga.single_square_clustering` | `node=`                                                                  |
| `undirected=True` in `ga.ego_graph`                                                                                | `direction="both"`. By weight, the lighter of two edges counts           |
| `is_weighted=`, in any function                                                                                    | `weighted=`                                                              |
| `nodelist=` in the functions that make a matrix, such as `ga.laplacian_matrix`                                     | `nodes=`                                                                 |
| `node_ids=` in `ga.square_clustering`                                                                              | `nodes=`                                                                 |
| `ga.bethe_hessian_matrix(G, r)`, `ga.google_matrix(G, alpha)`                                                      | `r=` and `alpha=`, by name. The second argument is `nodes`               |
| A list of Vectors in `ga.inter_community_edges` and `ga.intra_community_edges`                                     | A Matrix with a row for each node and a column for each community        |
| `name=` in any function, `row_degrees=` in `ga.pagerank`, `with_authority=` in `ga.hits`                           | Gone. To name a result, set its `name`                                   |
| `copy=` in `ga.reverse`                                                                                            | Gone. The result is always a new graph                                   |
| `size=` in methods that make a Vector, such as `G.list_to_vector`                                                  | Gone. The size is `len(G)`                                               |
| `dtype=` and `name=` in `G.list_to_vector` and `G.set_to_vector`                                                   | Gone. For another type, `G.list_to_vector(nodes, values=1)`              |
| `values_are_keys=` in `G.vector_to_list`                                                                           | Gone. `G.vector_to_dict` has it                                          |
| `G.renumber_key_to_id`, `G.to_directed_class`, `G.to_undirected_class`, `G.graph_attr_dict_factory`                | Gone                                                                     |
| Options given by position, such as `ga.hits(G, 50)` or `ga.eigenvector_centrality(G, 50)`                          | By name: `max_iter=50`                                                   |
| `ga.single_source_bellman_ford_path_length(G, a)`                                                                  | `ga.distance_from(G, [a])`                                               |
| `ga.single_source_shortest_path_length(G, a)`                                                                      | `ga.distance_from(G, [a], weighted=False)`                               |
| `ga.single_target_shortest_path_length(G, a)`                                                                      | `ga.distance_to(G, [a], weighted=False)`                                 |
| `ga.bellman_ford_path_lengths(G)`, `ga.floyd_warshall(G, is_weighted=True)`                                        | `ga.distances(G)`                                                        |
| `ga.all_pairs_shortest_path_length(G)`, `ga.floyd_warshall(G)`                                                     | `ga.distances(G, weighted=False)`                                        |
| `nodes=` in `ga.bellman_ford_path_lengths` and `ga.all_pairs_shortest_path_length`                                 | `sources=` in `ga.distances`                                             |
| `expand_output=` in the same two                                                                                   | Gone. Row `i` is for `sources[i]`                                        |
| `ga.bellman_ford_path_length`, `ga.bellman_ford_path`                                                              | `ga.shortest_path_length`, `ga.shortest_path`. No path raises `NoPath`   |
| `is_weighted=` in `ga.floyd_warshall_predecessor_and_distance`                                                     | `weighted=`, which is `True` unless you say otherwise                    |
| `compute_predecessors=` and `permutation=` in `ga.floyd_warshall_predecessor_and_distance`                         | Gone. `ga.distances` gives only the distances                            |
| `G.vector_to_nodemap`                                                                                              | `G.vector_to_dict`                                                       |
| `mask=` in `G.vector_to_dict` and `G.vector_to_nodemap`                                                            | `nodes=` in `G.vector_to_dict`, a list of the nodes                      |
| `G.matrix_to_nodenodemap`, `G.matrix_to_vectornodemap`                                                             | `G.matrix_to_dicts`                                                      |
| `use_row_index=` and `use_column_index=` in `G.matrix_to_dicts`                                                    | Gone. For row numbers, use `A.to_dicts()`                                |
| `G.vector_to_nodeset`                                                                                              | `G.vector_to_set`, without the nodes whose value is False                |
| `ga.PointlessConcept`                                                                                              | `PointlessConcept` in `graphblas_algorithms.algorithms.exceptions`       |
| `graphblas_algorithms.utils`, and helpers in `graphblas_algorithms.nxapi`: `to_graph`, `not_implemented_for`       | Gone. Use `Graph.from_networkx`, `networkx.utils.not_implemented_for`    |

These have the same name and do something else:

- NetworkX's functions return a `dict` or a `set` of nodes. It was a `NodeMap` or a `NodeSet`, which had a
  `.vector`. To get the vector, call the library's function. Pickled ones do not load any more. Pickled graphs do,
  but an old `ga.Graph` is not checked for symmetry.
- `G.id_to_key` is a list or a range, so it has no `.items()` or `.get()`. It was a `dict`.
- `ga.Graph.from_networkx(G)` reads the edge attribute `"weight"`. It left the weights out unless you named
  them, and then `ga.pagerank` ignored them. To leave them out, give `weight=None`. It warns you if the edges
  have no `"weight"` but other numbers.
- `ga.triangles`, `ga.single_triangle`, `ga.k_truss`, `ga.is_connected`, `ga.bethe_hessian_matrix` and others
  that are about undirected graphs raise `TypeError` for a `DiGraph`. They gave a wrong answer, or a `KeyError`.
- `ga.modularity_matrix` takes a `DiGraph` too, as `ga.directed_modularity_matrix` does. It gave a wrong answer.
- `ga.laplacian_matrix`, `ga.normalized_laplacian_matrix`, `ga.modularity_matrix`,
  `ga.directed_modularity_matrix` and `ga.adjacency_matrix` use the weights of the graph. They counted edges
  unless asked. For counts, give `weighted=False`.
- `ga.single_square_clustering` and `ga.square_clustering` take the labels of nodes, as `ga.single_clustering`
  does. They took the numbers of rows.
- `ga.bfs_layers` gives lists of nodes, not Vectors.
- `ga.pagerank`, `ga.hits`, `ga.eigenvector_centrality` and `ga.katz_centrality` take more steps on a large
  graph and are more accurate, because `tol` no longer grows with the number of nodes. They stop when a step
  changes the values by less than `tol` times their sum. `ga.hits` and `ga.eigenvector_centrality` may take 1,000
  steps before they give up, not 100, and `tol` of `ga.hits` is 1e-6, not 1e-8.
- `ga.pagerank`, `ga.google_matrix`, `ga.modularity_matrix`, `ga.normalized_laplacian_matrix`, `ga.conductance` and
  others that read a weight as a share of a sum raise `ValueError` if one is negative. They gave a number.
- Lengths of paths and Laplacian matrices are FP64 if the weights are FP32. They were FP32 too.
- `ga.complement`, `ga.intersection` and `ga.difference` give graphs whose matrix holds the integer 1. It was FP64.
- `G.to_networkx()` gives edges without a `"weight"` if the graph has no weights. It was `True` or 1.
- `ga.k_truss` keeps the weights of the graph. The values were numbers of triangles.
- A set of nodes given as a Vector of bools leaves out those that are `False`. They counted as in the set.
- `G.matrix` holds the integer 1 for each edge if yours held bools. It was your own Matrix, so a change to that
  one changed the graph.

### If you call NetworkX

- **Weights are used only if the call asks for them,** as in NetworkX. A graph converted with weights used them
  in every call. Now `nx.eigenvector_centrality(G)` ignores them, and
  `nx.eigenvector_centrality(G, weight="weight")` uses them. So does `nx.pagerank(G)`, where that is the
  default, and `nx.hits(G)`, which ignored them.
- **Matrices are SciPy's and NumPy's.** `nx.adjacency_matrix`, `nx.laplacian_matrix`, `nx.google_matrix` and
  the like returned a GraphBLAS `Matrix`. For that, take `G.matrix` or the function of the library, such as
  `ga.laplacian_matrix(G)`.
- **Graphs keep their weights.** `nx.compose`, `nx.union`, `nx.ego_graph`, `nx.reverse` and others lost them.
- **Errors instead of wrong answers.** Integer weights whose sum may pass 64 bits raise `OverflowError`; the
  sum could come out negative. `nx.bellman_ford_path` raises `NetworkXNoPath` if there is no path. A
  multigraph, which one matrix cannot hold, was read as if it had one edge between two nodes. Now NetworkX
  runs the call, or it raises `NotImplementedError` if you named the backend. `nx.k_truss` refuses a graph with
  self-loops, as NetworkX does.
- **`nx.bethe_hessian_matrix(G, backend="graphblas")` refuses an `nx.Graph` with weights,** and so does `nx.reverse`
  with NetworkX 3.6. 2023.10.0 answered without the weights. Leave out `backend=`, or pass a
  [graph of the library](make-a-graph.md).

### Answers that were wrong

If you have kept results, these may differ now:

- **with self-loops:** `degree_centrality`, `square_clustering`, `volume`, `conductance`,
  `normalized_cut_size`, `mixing_expansion`, `s_metric`, `bethe_hessian_matrix`, and `clustering` and
  `average_clustering` of a directed graph;
- **with a complemented mask:** `generalized_degree` with a mask such as `~v.S`, which answered for the nodes
  in `v`;
- **for one node:** `nx.generalized_degree(G, node)`, whose keys were nodes and not numbers of triangles;
- **with nodes that no edge leads to:** `katz_centrality` and `generalized_degree`, which left them out;
- **where there is no path between two nodes:** `floyd_warshall`, which left the pair out;
- **on undirected graphs:** `inter_community_edges` and `intra_community_edges`, which were twice too large, and
  the predecessors of `floyd_warshall_predecessor_and_distance`;
- **after `to_undirected()` of a `ga.DiGraph`:** results that read weights, if the two directions of an edge had
  different ones. The matrix of the new graph was not symmetric;
- **on directed graphs:** `ga.transitivity` and `ga.single_clustering`, which were 0, `s_metric`,
  `square_clustering`, `volume` with weights, `edge_boundary` with one set, and `mixing_expansion`, which was twice
  too large;
- **with weights:** `conductance`, `normalized_cut_size`, `edge_expansion`, `mixing_expansion` and
  `tournament_matrix`, which ignored them, and `square_clustering`, which used them;
- **where the two sets overlap:** `edge_boundary`, which gave some edges twice;
- **with a Matrix of bools:** `ga.bethe_hessian_matrix`, and `ga.laplacian_matrix` and
  `ga.normalized_laplacian_matrix` with `is_weighted=True`.
