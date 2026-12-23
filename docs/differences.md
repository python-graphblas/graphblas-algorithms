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

If all the weights of a graph are `np.float32`, NetworkX adds them in 32 bits and we add them in 64. Two paths
may tie in NetworkX and not here, and `nx.center` may give other nodes. A cutoff is compared in 64 bits too:
`np.float32(0.3)` is a little more than 0.3, so `cutoff=0.3` leaves out an edge of that weight, and
`cutoff=np.float32(0.3)` does not. Python's own floats are added in 64 bits in both.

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

## Negative weights

Where NetworkX uses Dijkstra's algorithm, which cannot handle negative edges, some functions here use
Bellman-Ford, which can. They answer where NetworkX raises `ValueError: Contradictory paths found`.

With a negative cycle there is no shortest path, and the backend raises an error. In an undirected graph
each negative edge is such a cycle, back and forth. So negative weights are supported only in directed graphs
without negative cycles, for shortest paths and all that is measured along them, such as closeness,
eccentricity and the Wiener index. NetworkX's Dijkstra may be done before it meets the cycle, and then it
answers.

## NaN and infinite weights

Functions that add up lengths do not use an edge whose weight is NaN, as if it were not there: shortest
paths, closeness, harmonic and betweenness centrality, eccentricity, the Wiener index and the like. If it
is the only way between two parts, then to them the parts are not connected. NetworkX often answers NaN:

```pycon
>>> N = nx.Graph()
>>> N.add_weighted_edges_from([(0, 1, math.nan), (0, 2, 1.0), (2, 1, 1.0)])
>>> nx.dijkstra_path_length(N, 0, 1)
nan
>>> nx.dijkstra_path_length(N, 0, 1, backend="graphblas")
2.0
```

That is also the answer of a plain call if `backend_priority` chooses this backend. A NaN does not send the call
back to NetworkX.

Functions that pick edges by weight raise `ValueError` for a NaN: spanning trees, as in NetworkX, unless you say
`ignore_nan=True`, and `nx.approximation.steiner_tree`, where NetworkX raises only with one of its methods. The
library's `ga.steiner_tree` leaves the edge out, as paths do.

An edge of infinite weight makes every path through it infinitely long, as in NetworkX. Betweenness
centrality does not count such paths, and NetworkX does.

PageRank, HITS, and eigenvector and Katz centrality do not converge if a weight is NaN or infinite, and
raise `PowerIterationFailedConvergence`. NetworkX's PageRank passes over an infinite weight. Sums such as
`nx.cut_size` and `nx.volume` come out as NaN or infinite in both.

`nx.number_of_spanning_trees` raises `ValueError` for a weight that is NaN or infinite, where NetworkX's
answer can be NaN, infinite or even 0. A plain call on a NetworkX graph still gives NetworkX's answer.

## Graphs that are not trees

`nx.tree_all_pairs_lowest_common_ancestor(D, root)` raises `NetworkXError` if the part of `D` that `root` leads to
is not a tree. NetworkX does not check that, and its answer can be wrong. `nx.all_pairs_lowest_common_ancestor`
takes any directed graph without cycles.

## Graphs that keep their data

A matrix holds one number for each edge. So a function that returns your graph, or part of it, is not
run by this backend when the graph has data it would lose: a second edge attribute, a weight on only
some of the edges, or weights that are not numbers. Node attributes are kept. NetworkX runs it instead, or you get
`NotImplementedError` if you asked for this backend by name.

Weights that do come back share one type. Integers mixed with floats come back as floats, so an integer
beyond 2<sup>53</sup> among them is rounded; bools mixed with numbers come back as numbers; and NumPy
numbers come back as Python ones:

```pycon
>>> D = nx.DiGraph()
>>> D.add_weighted_edges_from([(0, 1, 1), (1, 2, 2.5)])
>>> nx.compose(D, D, backend="graphblas").to_networkx().edges(data="weight")
OutEdgeDataView([(0, 1, 1.0), (1, 2, 2.5)])
```

## What is not supported

- Multigraphs.
- A function as `weight`. Name an edge attribute.
- Weights that are not numbers, and integers beyond 64 bits.
- Some arguments of some functions, listed under [Algorithms](algorithms.md).

What happens then depends on how you called: see
[When something is not supported](networkx.md#when-something-is-not-supported).
