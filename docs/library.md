---
title: Graph algorithms from arrays, without NetworkX
description: Make a graph from an edge list, arrays or an adjacency matrix, run an algorithm on it, and get the results by name. With examples in NumPy and pandas.
---

# Use it as a library

You do not need NetworkX. Make a graph from arrays of edges or an adjacency matrix, call an
algorithm, and carry on with the GraphBLAS objects it returns.

## From a file to an answer

Say `edges.txt` has a line for each edge, with the names of its two ends. Who has the highest PageRank?

```pycon
>>> import io
>>> import numpy as np
>>> import graphblas_algorithms as ga
>>> file = io.StringIO("ann bob\nbob cat\ndan bob\n")  # or "edges.txt"
>>> source, target = np.loadtxt(file, dtype=str, ndmin=2).T
>>> G = ga.DiGraph.from_edges(source, target)
>>> ranks = ga.pagerank(G)
```

`ranks` has a value for each node, by number. With names, in pandas, the best two are:

```pycon
>>> import pandas as pd
>>> pd.Series(G.vector_to_dict(ranks)).nlargest(2).round(3)
cat    0.412
bob    0.338
dtype: float64
```

The same rule holds everywhere. You name a node by its label. The Vectors, Matrices and arrays in a
result number the nodes by row, in the order of `list(G)`, and a path or a ranking is a list of labels.

If the nodes in your file are already numbered from 0, use `from_coo`, which is faster:

```pycon
>>> file = io.StringIO("0 1\n1 2\n3 1\n")  # or "edges.txt"
>>> source, target = np.loadtxt(file, dtype=int, ndmin=2).T
>>> ranks = ga.pagerank(ga.DiGraph.from_coo(source, target))
```

`from_edges` also takes the columns of a pandas `DataFrame`:
`ga.DiGraph.from_edges(df["source"], df["target"], df["weight"])`. [Make a graph](make-a-graph.md) shows the
other ways, and [what to look for](make-a-graph.md#what-to-look-for) in real data, such as missing weights.

## What do you want to know?

| Question                                                                                                           | Where to look                                                                                                   |
| ------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------- |
| Who or what matters most? Who is in between?                                                                       | [Important nodes](important.md)                                                                                 |
| What belongs together? Is it all one piece? How are the groups linked?                                             | [Groups](groups.md)                                                                                             |
| <span id="routes"></span>How do I get from here to there? How far is it, and which is the nearest?                 | [Routes and distances](routes.md)                                                                               |
| <span id="weights-lengths-or-strengths"></span>My weights are not lengths: more means closer. What now?            | [Lengths or strengths](routes.md#lengths-or-strengths)                                                          |
| <span id="flows-and-cuts"></span>How much gets through? What holds it back? What must fail before two are cut off? | [Flows and cuts](flows.md)                                                                                      |
| What hurts most if it is closed, or fails?                                                                         | [Close one at a time](routes.md#what-hurts-most-if-it-is-closed)                                                |
| What is most like this one? What should I recommend?                                                               | [Two kinds of things in one table](two-kinds.md)                                                                |
| What goes together, in a table of correlations?                                                                    | [From a table of correlations to a network](correlations.md)                                                    |
| Who pays in a circle? What leads back to where it began?                                                           | [In a circle](routes.md#in-a-circle)                                                                            |
| What is the cheapest way to connect everything, or only some of it?                                                | [`ga.minimum_spanning_forest` or `ga.steiner_tree`](reference/structure.md#trees)                               |
| In what order can I do things that wait for each other? How many at once, at most?                                 | [`ga.topological_generations`, `ga.antichain_width`](reference/components.md#directed-acyclic-graphs)           |
| Who goes with whom, if each gets only one?                                                                         | [`ga.maximal_matching`](reference/structure.md#matchings)                                                       |
| Who does what, if each does only one thing? What costs the least?                                                  | [`maximum_matching`, `minimum_weight_full_matching`](reference/bipartite.md)                                    |
| I have thousands of small graphs, such as molecules. What now?                                                     | [Put them in one](groups.md#many-small-graphs-put-them-in-one)                                                  |
| Is what I see more than chance?                                                                                    | [`ga.rewire`](reference/structure.md#random-graphs), as [here](correlations.md#compare-with-a-measured-network) |
| Is my network a small world?                                                                                       | [`ga.sigma`, and `ga.rewire(G, connected=True)` for the paths](reference/structure.md#small-worlds)             |
| <span id="changing-a-graph"></span>What if a link was gone? How do I add one?                                      | [Change a graph](change.md)                                                                                     |
| <span id="keeping-a-graph"></span>How do I save a graph?                                                           | [Save and load](change.md#save-and-load)                                                                        |
| How do I answer many requests from one graph, in threads or processes?                                             | [A graph in a service](service.md)                                                                              |
| No function answers my question. How do I write one?                                                               | [Your own algorithm](own-algorithm.md)                                                                          |
| I know igraph. What do I call here?                                                                                | [Coming from igraph](from-igraph.md)                                                                            |
| <span id="only-in-the-library"></span>What does the library have that NetworkX has not?                            | [Only in the library](reference/index.md#only-in-the-library)                                                   |

The [API reference](reference/index.md) has every function, with examples of those used most.

## Graphs

`ga.DiGraph` is a directed graph and `ga.Graph` an undirected one. The third array has the weights:

```pycon
>>> source = [0, 0, 1, 2, 3]
>>> target = [1, 2, 2, 0, 2]
>>> G = ga.DiGraph.from_coo(source, target, [5.0, 1.0, 2.0, 4.0, 3.0])
>>> U = ga.Graph.from_coo([0, 0, 1, 2], [1, 2, 2, 3])
>>> ga.is_connected(U)
True
```

Algorithms that are about weights, such as `ga.pagerank`, the matrices in `ga.linalg` and
[everything along paths](routes.md#lengths-or-strengths), use them unless you say `weighted=False`. Others count
edges unless you ask, with `weighted=True`: `ga.clustering(U, weighted=True)`.

`G.matrix` is the adjacency matrix. The graph also [remembers](performance.md#what-a-graph-remembers) what it
learns about it, such as degrees, so that the next algorithm need not find it again. To add or remove edges,
[make a new graph](change.md) of it.

## Results

A value for each node is a `Vector` indexed by node number, and a value for each pair is a
`Matrix`. New to these? Start with the
[python-graphblas primer](https://python-graphblas.readthedocs.io/en/stable/getting_started/primer.html).
**A missing entry means there is nothing to say about that node**: no triangles, not reachable, not in
the set.

```pycon
>>> ga.triangles(U).to_dict()
{0: 1, 1: 1, 2: 1}
>>> ga.distance_from(G, [0], weighted=False).to_dict()
{0: 0, 1: 1, 2: 1}
```

Node 3 is in no triangle, and cannot be reached from node 0. When you need a value for every node,
fill the gaps with the value you mean:

```pycon
>>> ga.triangles(U).to_dense(fill_value=0)
array([1, 1, 1, 0])
```

Results are ordinary GraphBLAS objects, so they go straight into the next step. The nodes with a
PageRank above 0.3, and the edges between them:

```pycon
>>> import graphblas as gb
>>> top = gb.select.valuegt(ga.pagerank(G), 0.3).new()
>>> nodes, _ = top.to_coo(values=False)
>>> nodes
array([0, 2], dtype=uint64)
>>> G.matrix[nodes, nodes].new().to_coo()
(array([0, 1], dtype=uint64), array([1, 0], dtype=uint64), array([1., 4.]))
```

Wherever an algorithm takes a list or a set of nodes, it takes a vector too, with an entry for each node in
the set. A comparison is such a set, because `False` means that a node is not in it. The number of edges
that leave the 2-core:

```pycon
>>> ga.cut_size(U, ga.core_number(U) >= 2)
1
```

Or take results elsewhere:

| You want                          | Use                                                    |
| --------------------------------- | ------------------------------------------------------ |
| NumPy arrays                      | `v.to_dense(fill_value=0)`, or `v.to_coo()`            |
| a dictionary by name              | `G.vector_to_dict(v)`                                  |
| a pandas `Series` by name         | `pd.Series(G.vector_to_dict(v))`                       |
| a new column for a table of nodes | `df["name"].map(G.vector_to_dict(v))`                  |
| the edges of a graph, as arrays   | `G.to_edges()`, or `G.matrix.to_coo()` for row numbers |
| a SciPy sparse array of them      | `gb.io.to_scipy_sparse(G.matrix)`                      |
| a pandas table of them            | `nx.to_pandas_edgelist(G)`, with NetworkX              |

Other results are what you would expect: a number, `True` or `False`, or another graph.

```pycon
>>> ga.transitivity(U)
0.6
>>> core = ga.k_core(U, 2)
>>> core.matrix.shape
(3, 3)
>>> list(core)
[0, 1, 2]
```

The matrix of a smaller graph is smaller. `list(core)` gives, for each of its rows, the node of the
graph it came from.

## Names for nodes

`from_edges` makes a graph with names. With `from_coo` or a matrix, list them in node order as
`id_to_key`. An argument such as a source node is then a name, and the result still goes by number:

```pycon
>>> G = ga.DiGraph(G.matrix, id_to_key=["ann", "bob", "cat", "dan"])
>>> lengths = ga.distance_from(G, ["ann"], weighted=False)
>>> lengths.to_dict()
{0: 0, 1: 1, 2: 1}
```

An algorithm raises `KeyError` for a name that is not in the graph, and so do `G.without_nodes` and `G.without_edges`.
`G.subgraph`, `G.degree` and `G.has_edge` do not, as in NetworkX: `G.subgraph(["ann", "zed"])` has only Ann.
`G.dict_to_vector` leaves such a name out too, as the dictionary may know more people than the graph.

The graph translates results, and translates names into a vector for an algorithm that takes one:

```pycon
>>> G.vector_to_dict(lengths)
{'ann': 0, 'bob': 1, 'cat': 1}
>>> G.dict_to_vector({"ann": 1.0, "dan": 3.0}).to_dict()
{0: 1.0, 3: 3.0}
```

A set of nodes that a function returns, as `ga.descendants` does, can go straight into the next call. Its
nodes are in row order, which matters where a result has the order of your list, as in `ga.distances`. Where
two lists are read as pairs, as in `ga.jaccard_coefficient`, a set or a vector is an error.

```pycon
>>> reached = ga.descendants(G, "ann")
>>> reached.to_dict()
{1: True, 2: True}
>>> list(G.subgraph(reached))
['bob', 'cat']
```

`G.list_to_ids` gives the rows of some names, to look them up in `G.matrix` or in a result that is a
`Matrix`, and `list(G)[i]` is the name of row `i`:

```pycon
>>> ann, cat = G.list_to_ids(["ann", "cat"])
>>> G.matrix[ann, cat].new().get()
1.0
```

A result with a value for each edge or pair is a `Matrix`. [Between names and numbers](reference/graphs.md#between-names-and-numbers)
shows how to make a table with names of it.

## With NetworkX

The same graphs work in [NetworkX calls](networkx.md#without-a-networkx-graph), which take names and give
dictionaries: `nx.pagerank(G)` gives a `dict`, where `ga.pagerank(G)` gives a `Vector`.
