---
title: Differences from NetworkX
description: "What can look different when GraphBLAS runs a NetworkX call: the order of results, ties, rounding, weights that are NaN, and errors."
---

# Differences from NetworkX

The aim is NetworkX's answer. This package runs NetworkX's own test suite through itself on every
change, and counts, sets, lengths and errors are expected to match exactly. Here is what can still look
different, starting with what you are most likely to notice. For one function, see its notes under
[Algorithms](algorithms.md).

```pycon
>>> import networkx as nx
>>> G = nx.karate_club_graph()
```

## The last digits of a float

Sums run in another order and on several threads, so floats agree to within rounding, not to the
last bit. Compare them with a tolerance:

```pycon
>>> import math
>>> ours = nx.pagerank(G, backend="graphblas")
>>> theirs = nx.pagerank(G)
>>> all(math.isclose(ours[node], theirs[node]) for node in G)
True
```

If all the weights of a graph are `np.float32`, NetworkX adds them in 32 bits and we add them in 64, so two paths
may tie in NetworkX and not here. Give a cutoff as `np.float32(0.3)` then: 0.3 is a little less, and leaves out an
edge of that weight.

## Which functions read the weights

The library's defaults are not NetworkX's. Of its functions that take `weighted=`, most read a graph's weights unless
you say `False`: `ga.global_efficiency(G)` takes them for lengths, and `nx.global_efficiency(G)` counts edges. Others,
such as `ga.clustering`, `ga.conductance` and `ga.label_propagation`, read them only if you say `True`. Many functions
without that argument never do, among them `ga.degree_centrality`, `ga.load_centrality` and `ga.local_efficiency`.

## When a ranking is good enough

`tol` says when PageRank, eigenvector and Katz centrality stop. In NetworkX, and in its functions when they run here, it
is multiplied by the number of nodes, so on a large graph they stop sooner, with less accurate values. The library's
`ga.pagerank`, `ga.eigenvector_centrality`, `ga.katz_centrality` and `ga.hits` stop when a step changes the values by
less than `tol` times their sum, which means the same for a graph of any size. `tol=None` takes exactly `max_iter` steps.

## The order of results

Where NetworkX's order comes from the order you added the edges, ours comes from the order of the
nodes. Dictionaries hold the same items in another order, and an algorithm that may choose between
equally good answers can choose another one:

```pycon
>>> D = nx.DiGraph()
>>> D.add_nodes_from([0, 1, 2, 3])
>>> D.add_edges_from([(0, 2), (0, 1), (1, 3), (2, 3)])
>>> list(nx.bfs_edges(D, 0))
[(0, 2), (0, 1), (2, 3)]
>>> list(nx.bfs_edges(D, 0, backend="graphblas"))
[(0, 1), (0, 2), (1, 3)]
```

A `seed` picks nodes by their place in `list(G)`. If a graph from a table has them in another order,
`nx.betweenness_centrality(G, k=100, seed=7)` takes another sample. `ga.Graph.from_edges(..., nodes=names)` sets the
order.

`nx.adjacency_spectrum` and `nx.modularity_spectrum` may give the eigenvalues in another order, so take `.real.max()`
for the largest, not `[0]`.

## The type of a result

Functions that return a graph give you a `ga.Graph` or `ga.DiGraph`; see
[What you get back](networkx.md#what-you-get-back). NetworkX's spring, Kamada-Kawai, spectral and planar
layouts do not see the edges of one, so [draw `G.to_networkx()`](networkx.md#drawing).

## Very large integers

NetworkX adds integer weights as Python integers, which have no limit. Here they have 64 bits. When a
sum might not fit, the call raises `OverflowError` before it starts, and never returns a wrong number:

```pycon
>>> D = nx.DiGraph()
>>> D.add_weighted_edges_from([(0, 1, 2**61), (1, 2, 2**61)])
>>> nx.bellman_ford_path_length(D, 0, 2)
4611686018427387904
```

```pycon
>>> nx.bellman_ford_path_length(D, 0, 2, backend="graphblas")
Traceback (most recent call last):
OverflowError: integer edge weights up to 2305843009213693952 on 3 nodes could make ...
```

The check is cautious, so it can refuse a sum that would have fit, as this one does. Make the weights
floats, or use `backend="networkx"`. The limits are:

- for path lengths, the number of nodes times the largest weight, ignoring signs, must stay below
  2<sup>62</sup>;
- for sums of weights, as in `nx.volume` and `nx.cut_size`, all the weights together, ignoring signs,
  must stay below 2<sup>63</sup>.

## Very many shortest paths

NetworkX counts shortest paths in floats, which end near 10<sup>308</sup>. A grid of 520 by 520 nodes has more of them
from corner to corner, and NetworkX's betweenness and percolation centralities become NaN there. Here they are right for
any number of paths.

## Negative weights

Where NetworkX uses Dijkstra's algorithm, which cannot handle negative edges, some functions here use
Bellman-Ford, which can. They answer where NetworkX raises `ValueError: Contradictory paths found`.

With a negative cycle there is no shortest path, and the backend raises an error. In an undirected graph
each negative edge is such a cycle, back and forth. So negative weights are supported only in directed graphs
without negative cycles, for shortest paths and all that is measured along them, such as closeness,
eccentricity and the Wiener index. NetworkX's Dijkstra may be done before it meets the cycle, and then it
answers.

Where a weight is a share of a sum, as in PageRank and modularity, a negative one gives a number that means
nothing. NetworkX returns it, and so does `nx.pagerank(G, backend="graphblas")`. The library's own functions,
such as `ga.pagerank`, raise `ValueError`.

## NaN and infinite weights

What a missing weight does depends on what a function does with weights:

| Functions that                                                                                                              | With a NaN, here                                            | In NetworkX                                     |
| --------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------- | ----------------------------------------------- |
| add up lengths: shortest paths, closeness, harmonic and betweenness centrality, eccentricity, the Wiener index and the like | Leave the edge out, as if it were not there                 | Often NaN                                       |
| pick edges by weight: spanning trees, `nx.approximation.steiner_tree`                                                       | `ValueError`, unless a spanning tree gets `ignore_nan=True` | The same, but `steiner_tree` not always         |
| repeat a step until it changes little: PageRank, HITS, eigenvector and Katz centrality                                      | `PowerIterationFailedConvergence`, and for infinity too     | The same, but its PageRank passes over infinity |
| add up weights, such as `nx.cut_size` and `nx.volume`                                                                       | NaN, and infinity for infinity, or NaN in a ratio of them   | The same                                        |
| count trees: `nx.number_of_spanning_trees`                                                                                  | `ValueError`, and for infinity too                          | NaN, infinity or even 0                         |

Where NetworkX's functions raise `PowerIterationFailedConvergence`, the library's, such as `ga.pagerank`, raise
`ga.exceptions.ConvergenceFailure`, and one does not catch the other.

For the first kind, two parts that only such an edge joins are not connected:

```pycon
>>> N = nx.Graph()
>>> N.add_weighted_edges_from([(0, 1, math.nan), (0, 2, 1.0), (2, 1, 1.0)])
>>> nx.dijkstra_path_length(N, 0, 1)
nan
>>> nx.dijkstra_path_length(N, 0, 1, backend="graphblas")
2.0
```

That is also the answer of a plain call if `backend_priority` chooses this backend, as a NaN does not send these
functions back to NetworkX. `nx.number_of_spanning_trees` is the exception: a plain call then runs in NetworkX. The
library's `ga.steiner_tree` leaves the edge out, as paths do.

An edge of infinite weight makes every path through it infinitely long, as in NetworkX. Betweenness
centrality does not count such paths, and NetworkX does.

## Graphs that keep their data

A matrix holds one number for each edge. So a function that returns your graph, or part of it, is not
run by this backend when the graph has data it would lose: a second edge attribute, a weight on only
some of the edges, or weights that are not numbers. Node attributes are kept. NetworkX runs it instead, or you get
`NotImplementedError` if you asked for this backend by name.

Weights that do come back share one type. Integers mixed with floats come back as floats, so an integer
beyond 2<sup>53</sup> among them is rounded, and where two graphs are joined, as in `nx.compose`, it raises
`OverflowError`; bools mixed with numbers come back as numbers; and NumPy numbers come back as Python ones:

```pycon
>>> D = nx.DiGraph()
>>> D.add_weighted_edges_from([(0, 1, 1), (1, 2, 2.5)])
>>> nx.compose(D, D, backend="graphblas").to_networkx().edges(data="weight")
OutEdgeDataView([(0, 1, 1.0), (1, 2, 2.5)])
```

## One node in place of a list

NetworkX reads a string as a list of its letters, so `nx.node_expansion(G, "ab")` is about the nodes "a" and "b". Here
that raises `TypeError` if "ab" is a node too, and so does a tuple that is a node. For one node, give `["ab"]`. The same
goes for `nx.constraint`, `nx.effective_size`, the degree centralities of a group, the betweenness centralities of a
subset, `nx.to_numpy_array` and `nx.to_pandas_adjacency`.

## What is not supported

- Multigraphs. `from_networkx` makes a graph of one, if you say what becomes of
  [parallel edges](make-a-graph.md#parallel-edges): NetworkX takes the shortest of them for paths, and adds them up for
  PageRank and in matrices.
- A function as `weight`. Name an edge attribute.
- Weights that are not numbers, and integers beyond 64 bits.
- Some arguments of some functions, listed under [Algorithms](algorithms.md).

What happens then depends on how you called: see
[When something is not supported](networkx.md#when-something-is-not-supported).
