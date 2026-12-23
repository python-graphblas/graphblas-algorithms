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

`ranks` has a value for each node, in the order of `list(G)`. The best two:

```pycon
>>> names = list(G)
>>> ranks = ranks.to_dense()
>>> for i in np.argsort(-ranks)[:2]:
...     print(names[i], round(ranks[i], 3))
cat 0.412
bob 0.338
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
`ga.DiGraph.from_edges(df["source"], df["target"], df["weight"])`. Its labels may be names, or ids that
are not row numbers. If some nodes have no edge, list all of the nodes with `nodes=`. If you know
`nx.from_pandas_edgelist`, it can make [the same graph](networkx.md#from-a-table).

A label that is in both columns is one node. If the columns are ids of different things, such as buyers and
products, see [Two kinds of things in one table](two-kinds.md).

## Graphs

`ga.DiGraph` is a directed graph and `ga.Graph` an undirected one. With `from_coo`, give each
undirected edge once, in either direction. A third array gives the weights. If an edge appears more
than once with different weights, say what to do with them, such as `dup_op=gb.binary.plus`.

```pycon
>>> import graphblas as gb
>>> source = [0, 0, 1, 2, 3]
>>> target = [1, 2, 2, 0, 2]
>>> G = ga.DiGraph.from_coo(source, target, [5.0, 1.0, 2.0, 4.0, 3.0])
>>> U = ga.Graph.from_coo([0, 0, 1, 2], [1, 2, 2, 3])
>>> ga.is_connected(U)
True
```

A table with a row and a column for each node, such as distances or trade between countries, is a graph too. 0
and NaN mean no edge. The columns of a `DataFrame` name the nodes; for a NumPy array, give `id_to_key=names`:

```pycon
>>> import pandas as pd
>>> places = ["home", "shop", "lake"]
>>> km = pd.DataFrame([[0, 2, 9], [2, 0, 4], [9, 4, 0]], index=places, columns=places)
>>> ga.shortest_path(ga.Graph.from_dense(km), "home", "lake")
['home', 'shop', 'lake']
```

If you have an adjacency matrix, wrap it. `ga.DiGraph(A)` has an edge from `i` to `j` wherever
`A[i, j]` has a value, whatever that value is: a stored 0 is an edge, and so is NaN.
`A.select("<=", np.inf)` leaves out the NaN.

```pycon
>>> A = gb.Matrix.from_coo(source, target, [5.0, 1.0, 2.0, 4.0, 3.0], nrows=4, ncols=4)
>>> G = ga.DiGraph(A)
```

`ga.Graph(A)` refuses a matrix that is not symmetric. If yours lists each edge once,
`ga.DiGraph(A).to_undirected()` makes an undirected graph of it. If it has edges in both directions, that
keeps one of the two weights, and [`dup_op=gb.binary.plus`](#weights-lengths-or-strengths) adds them. If it
says how alike each two nodes are, see [From a table of correlations to a network](correlations.md).

The values are the weights. Algorithms that are about weights use them, such as `ga.pagerank`, the
matrices in `ga.linalg` and [everything along paths](#weights-lengths-or-strengths). Others count edges
unless you ask, with `weighted=True`: `ga.clustering(U, weighted=True)`. If your values mean something
else, say `ga.DiGraph(A, weight=None)`: then each edge counts 1. A bool matrix only says which edges
exist, so its graph has no weights either.

The graph holds your matrix, not a copy, as `G.matrix`. Without weights it holds a matrix of ones
instead. It also remembers what it learns about the matrix, such as degrees and triangular halves, so
that the next algorithm need not find it again. To add or remove edges, [make a new graph](#changing-a-graph)
of it.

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
>>> top = gb.select.valuegt(ga.pagerank(G), 0.3).new()
>>> nodes, _ = top.to_coo(values=False)
>>> nodes
array([0, 2], dtype=uint64)
>>> A[nodes, nodes].new().to_coo()
(array([0, 1], dtype=uint64), array([1, 0], dtype=uint64), array([1., 4.]))
```

An algorithm that takes a set of nodes takes a vector with a value for each node in the set. A
comparison is such a set too, because `False` means that a node is not in it. The number of edges that
leave the 2-core:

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
`id_to_key`. An argument such as a source node is then a name:

```pycon
>>> G = ga.DiGraph(A, id_to_key=["ann", "bob", "cat", "dan"])
>>> lengths = ga.distance_from(G, ["ann"], weighted=False)
>>> lengths.to_dict()
{0: 0, 1: 1, 2: 1}
```

A name that is not in the graph raises `KeyError`. The result is still a vector indexed by node number.
The graph translates it, and translates names into a vector for an algorithm that takes one:

```pycon
>>> G.vector_to_nodemap(lengths)
{'ann': 0, 'bob': 1, 'cat': 1}
>>> G.dict_to_vector({"ann": 1.0, "dan": 3.0}).to_dict()
{0: 1.0, 3: 3.0}
```

Wherever a list of nodes goes, so does a set of them in a `Vector`, as `ga.descendants`, `ga.isolates`
and others return it. It has an entry for each node in the set; in a `bool` vector, `False` is for a node
that is not. Where the order of your list is that of the result, as in `ga.shortest_path_lengths`, the
nodes of a vector are in row order. Where two lists are read as pairs, as in `ga.jaccard_coefficient`, a
vector or a set is an error, as it has no order to pair by.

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

A result with a value for each edge or pair is a `Matrix`. This makes a table with names of it. A
symmetric result has each pair twice, and `gb.select.triu` keeps one of the two:

```pycon
>>> N = ga.Graph.from_edges(["ann", "ann", "bob", "cat"], ["bob", "cat", "cat", "dan"])
>>> truss = ga.truss_number(N)
>>> rows, cols, values = gb.select.triu(truss).new().to_coo()
>>> list(zip(N.list_to_keys(rows), N.list_to_keys(cols), values.tolist()))
[('ann', 'bob', 3), ('ann', 'cat', 3), ('bob', 'cat', 3), ('cat', 'dan', 2)]
```

For pandas, that is `pd.DataFrame({"a": N.list_to_keys(rows), "b": N.list_to_keys(cols), "truss": values})`.
Leave `triu` out if the result is not symmetric, or it drops entries that you need. With `top_k`,
`ga.node_similarity` gives each node a row with the nodes most like it, and `a` can be in the row of `b` without
`b` in the row of `a`.
To look up a few values, `N.matrix_to_nodenodemap(truss)["cat"]["dan"]` does.

If you gave a list of `nodes`, `seeds` or sources, row `i` of the result is for the node `nodes[i]`, not for row
`i` of the graph. The names of the rows are then `[nodes[i] for i in rows]`, and `list_to_keys` is for the columns.

## Routes

Here are some roads, with the minutes each takes. For roads that go one way, make a `ga.DiGraph`.

```pycon
>>> start = ["home", "home", "park", "shop", "park"]
>>> end = ["shop", "park", "shop", "lake", "lake"]
>>> places = ["home", "park", "shop", "lake", "isle"]
>>> roads = ga.Graph.from_edges(start, end, [4, 1, 2, 5, 9], nodes=places)
```

**From one place to another.** The shortest path is the one with the least sum of weights, or the fewest
edges with `weighted=False`, as in all of these functions:

```pycon
>>> ga.shortest_path(roads, "home", "lake")
['home', 'park', 'shop', 'lake']
>>> ga.shortest_path_length(roads, "home", "lake")
8
```

`ga.all_shortest_paths` gives every path that is as short.

If you can estimate how far a place is from the end, as on a map, pass that as `heuristic`. The search then
goes toward the end first (A*), which saves time in a large graph. The path is still a shortest one if no
estimate is more than the real length:

```pycon
>>> at_least = {"home": 6, "park": 5, "shop": 4, "lake": 0}
>>> ga.shortest_path(roads, "home", "lake", heuristic=lambda place, end: at_least[place])
['home', 'park', 'shop', 'lake']
```

**From one place to all.** Starts go in a list, also if there is only one. The result is indexed by row
number, and `vector_to_nodemap` gives it names. A place without a value cannot be reached:

```pycon
>>> minutes = roads.vector_to_nodemap(ga.distance_from(roads, ["home"]))
>>> minutes["lake"]
8
>>> "isle" in minutes
False
```

`ga.distance_to(roads, ["home"])` is the way back, which differs in a `ga.DiGraph`.

**From several places to several others.** There is a row for each start and a column for each end, in the
order you give them, so the result is small in a graph of any size. Leave out the second list to get a column
for every place:

```pycon
>>> lengths = ga.shortest_path_lengths(roads, ["home", "lake"], ["shop", "park", "isle"])
>>> lengths.to_dense(np.inf, float)  # inf where there is no way
array([[ 3.,  1., inf],
       [ 5.,  7., inf]])
```

**From the nearest of several places,** such as depots:

```pycon
>>> distance, depot = ga.nearest_source(roads, ["home", "lake"])
>>> roads.vector_to_nodemap(distance)
{'home': 0, 'park': 1, 'shop': 3, 'lake': 0}
>>> roads.vector_to_nodemap(depot, values_are_keys=True)
{'home': 'home', 'park': 'home', 'shop': 'home', 'lake': 'lake'}
```

**No route.** `ga.shortest_path` and `ga.shortest_path_length` raise `ga.exceptions.NoPath`, and `KeyError` for
a name that is not in the graph:

```pycon
>>> try:
...     ga.shortest_path(roads, "home", "isle")
... except ga.exceptions.NoPath:
...     print("no route")
no route
```

**Close a road,** or [change the graph](#changing-a-graph) in other ways:

```pycon
>>> closed = roads.without_edges(["park"], ["shop"])
>>> ga.shortest_path(closed, "home", "lake")
['home', 'shop', 'lake']
```

## Weights: lengths or strengths

Everything along paths that takes `weighted=` reads the weights as lengths: shortest paths and distances,
`ga.diameter`, `ga.closeness_centrality`, `ga.betweenness_centrality` and others. Say `weighted=False` to
count edges. `ga.bfs` and `ga.efficiency`, among others, do not take it and count edges.

For trade, messages or correlations, a greater weight means closer. Then the answer is wrong, without an
error, unless you turn strengths into lengths. Here is what each country sells to another. The path takes the
two smallest sales, because they are the shortest:

```pycon
>>> seller = ["us", "cn", "us", "de"]
>>> buyer = ["cn", "us", "de", "cn"]
>>> trade = ga.DiGraph.from_edges(seller, buyer, [100, 400, 20, 50])
>>> ga.shortest_path(trade, "us", "cn")
['us', 'de', 'cn']
>>> lengths = trade.with_matrix(1 / trade.matrix)
>>> ga.shortest_path(lengths, "us", "cn")
['us', 'cn']
```

`with_matrix` makes a graph with the same names and another matrix. The strengths must be above 0, because 0
would become an edge of infinite length, and a negative one a negative length. `trade.matrix.select(">", 0)`
has only those. For correlations, `1 - abs(G.matrix)` is another way to make lengths, as in
[From a table of correlations to a network](correlations.md#a-tree-and-distances).

Keep both graphs, and use `lengths` only for what goes along paths. `ga.pagerank`, `ga.label_propagation`,
`ga.maximum_spanning_forest` and `ga.strongest_neighbors` want the strengths, and would read `lengths` backward.
`ga.effective_resistance` takes either: `lengths`, or the strengths with `conductance=True`, but not both.

**Both directions as one edge.** As in NetworkX, `to_undirected` keeps one of the two weights, here the greater
by chance. To add them, say so:

```pycon
>>> trade.to_undirected()["us"]["cn"]
{'weight': 400}
>>> trade.to_undirected(dup_op=gb.binary.plus)["us"]["cn"]
{'weight': 500}
```

**The strongest links.** If nearly everything is linked, keep the best few of each node, here the greatest sale of
each country:

```pycon
>>> best = ga.strongest_neighbors(trade, 1)
>>> list(best.edges(data="weight"))
[('us', 'cn', 100), ('cn', 'us', 400), ('de', 'cn', 50)]
```

## Flows and cuts

How much water gets from the spring to the town? Here are some pipes, with the liters per second each can
carry. Water runs one way in a `ga.DiGraph`, and either way in a `ga.Graph`.

```pycon
>>> start = ["spring", "spring", "mill", "mill", "farm"]
>>> end = ["mill", "farm", "farm", "town", "town"]
>>> pipes = ga.DiGraph.from_edges(start, end, [9, 4, 3, 5, 7])
>>> value, flow = ga.maximum_flow(pipes, "spring", "town")
>>> value
12
>>> pipes.matrix_to_nodenodemap(flow)["mill"]
{'farm': 3, 'town': 5}
```

What holds it back? The pipes from the nodes on the side of the spring to the others. For more water, at least
one of them must be wider, and closing them all cuts the town off.

```pycon
>>> value, side = ga.minimum_cut(pipes, "spring", "town")
>>> cut = ga.edge_boundary(pipes, pipes.list_to_vector(side))
>>> pipes.matrix_to_nodenodemap(cut)
{'mill': {'town': 1}, 'farm': {'town': 1}}
```

Those are the pipes from the mill to the town and from the farm to the town. The 1 only marks a pipe.

A capacity must be an integer, or `np.inf` for no limit. For liters like 2.5, multiply all of them first, as in
`pipes.with_matrix(gb.unary.round(1000 * pipes.matrix))`, and divide the answer by as much.

## Only in the library

NetworkX has no function like these, or one that takes or returns something else.

| Function                                                                                                 | What it finds                                                    |
| -------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------- |
| [`ga.personalized_pagerank`, `ga.personalized_pagerank_push`](reference/centrality.md#link-analysis)     | The PageRank around each of many seeds; `_push` is approximate   |
| [`ga.node_similarity`](reference/links.md#similar-nodes)                                                 | The nodes most like each node, by the neighbors they share       |
| [`ga.project`](reference/links.md#similar-nodes)                                                         | Which nodes on one side share a neighbor, as a graph             |
| [`ga.approximate_harmonic_centrality`](reference/centrality.md#centrality)                               | How close each node is to the others, estimated from a sample    |
| [`ga.component_labels`](reference/components.md#components)                                              | The component of each node                                       |
| [`ga.label_propagation`](reference/clustering.md#communities)                                            | Communities, quickly                                             |
| [`ga.maximal_matching(G, weighted=True)`](reference/structure.md#matchings)                              | Pairs of nodes along the heaviest edges                          |
| [`ga.local_cluster`](reference/clustering.md#communities)                                                | The group around each of some nodes, and how well it stands out  |
| [`ga.classify_nodes`](reference/clustering.md#labels-for-nodes)                                          | A label for each node, from the labels of a few                  |
| [`ga.fast_random_projection`](reference/links.md#vectors-for-nodes)                                      | A vector for each node, to compare, search or learn from         |
| [`ga.graphlet_counts`](reference/structure.md#small-subgraphs)                                           | How many small subgraphs of each kind each node is in            |
| [`ga.bfs`](reference/components.md#searches)                                                             | The level and the parent of each node in a breadth-first search  |
| [`ga.nearest_source`](reference/paths.md#shortest-paths)                                                 | Which of several nodes each node is nearest to, and how far away |
| [`ga.lowest_common_ancestors`](reference/components.md#lowest-common-ancestors)                          | The nearest ancestor that two nodes share, for many pairs        |
| [`ga.effective_resistance`](reference/paths.md#effective-resistance)                                     | How far apart two nodes are when every path between them counts  |
| [`ga.approximate_diameter`](reference/paths.md#distance-measures)                                        | A lower bound of the diameter, from two or four searches         |
| [`ga.strongest_neighbors`](reference/structure.md#subgraphs)                                             | The graph of the strongest edges of each node                    |
| [`ga.contract`](reference/structure.md#contraction)                                                      | The graph between groups of nodes                                |
| [`ga.rewire`](reference/structure.md#random-graphs)                                                      | A random graph with the same degrees, to compare with            |
| [`ga.truss_number`](reference/clustering.md#cores-and-trusses)                                           | The largest k-truss that holds each edge                         |
| [`ga.maximal_independent_set`, `ga.greedy_color`](reference/structure.md#independent-sets-and-colorings) | Nodes with no edge between them                                  |

They take a plain `Matrix` too, and read it as a directed graph; one that needs an undirected graph asks
for `ga.Graph(A)`. To estimate `ga.betweenness_centrality` on a large graph, give it a sample of the nodes
as `sources`.

They fit together. Find communities, see how good they are, and how they connect. If the graph has
weights, say `weighted=True` in the first call, as the others count them anyway:

```pycon
>>> source = [0, 0, 1, 2, 3, 3, 4]
>>> target = [1, 2, 2, 3, 4, 5, 5]
>>> G = ga.Graph.from_coo(source, target)
>>> labels = ga.label_propagation(G, ties="largest")
>>> labels.to_dense()
array([0, 0, 0, 3, 3, 3])
>>> round(ga.modularity(G, labels), 3)
0.357
>>> between = ga.contract(G, labels)
>>> between.matrix.to_dense(fill_value=0)
array([[3, 1],
       [1, 3]])
>>> list(between)
[0, 3]
```

The nodes of `between` are the labels, so its row 1 is for the group with label 3. If the nodes of `G`
have names, `G.list_to_keys(np.flatnonzero(labels.to_dense() == 3))` gives those of the nodes in that group.

Look at the modularity. If groups stand out little, as in many social networks, one community can take most
of the nodes, and the modularity is near 0. Then try
`nx.community.louvain_communities(G.to_networkx())`, which is slower.

Which nodes are most like node 0, going by the neighbors they share? `top_k=2` keeps the best two:

```pycon
>>> similar = ga.node_similarity(G, top_k=2, nodes=[0])
>>> G.vector_to_nodemap(similar[0, :].new())
{1: 0.3333333333333333, 2: 0.25}
```

`ga.pagerank`, `ga.hits`, `ga.eigenvector_centrality` and `ga.katz_centrality` stop when a step changes
the values by less than `tol` times their sum, so `tol` means the same for a graph of any size. NetworkX
multiplies `tol` by the number of nodes for all but `hits`, so on a large graph it stops sooner, with
less accurate values. `tol=None` takes exactly `max_iter` steps.

## Changing a graph

Make a new graph of the old one. Names, their order and the data of nodes stay. In a graph of two million
edges, adding or leaving out a few edges takes some milliseconds. Leaving out nodes takes longer, up to a
quarter of a second with 300,000 names, as the other nodes get new rows:

```pycon
>>> friends = ga.Graph.from_edges(["ann", "bob"], ["bob", "cat"], [1.0, 2.0])
>>> more = friends.with_edges(["cat", "ann"], ["dan", "bob"], [3.0, 5.0])
>>> list(more), more.has_edge("cat", "dan"), more["ann"]["bob"]["weight"]
(['ann', 'bob', 'cat', 'dan'], True, 5.0)
>>> more.without_edges(["bob"], ["cat"]).number_of_edges()
2
>>> list(more.without_nodes(["bob"]))
['ann', 'cat', 'dan']
```

A new name becomes a node after the others, and an edge that is there gets the new value. For nodes
without edges, give `ga.compose(G, H)` a graph `H` of them, from `from_edges([], [], nodes=names)`.
`compose` also adds all of one graph to another.

The old graph stays as it was. So a program that answers questions while its graph changes can make the
new one and then let its variable refer to that, as in `graph = graph.with_edges(...)`. Threads that still
read the old graph carry on. The new graph has to find degrees and the like again, so its first answers take
longer.

You can also change the values of `G.matrix` itself, such as all weights at once. Then call
`G.clear_cache()`, or you get answers about the old values. Do this only while nothing else uses the graph:
not another thread, and not a generator such as `ga.all_simple_paths` that you have yet to finish, which would
go on with wrong paths and no error. A `ga.Graph` holds each edge twice, so change both entries. Never
resize the matrix: the graph would have no names for the new rows.

## Keeping a graph

`pickle` keeps all of a graph: names, weights, direction and attributes. With 5 million edges that took 0.3
seconds and 81 MB:

```pycon
>>> import io
>>> import pickle
>>> file = io.BytesIO()  # or open("roads.pickle", "wb")
>>> pickle.dump(roads, file)
>>> _ = file.seek(0)
>>> again = pickle.load(file)
```

Only the version of this package that wrote a pickle is sure to read it, and as with any pickle, open only files
that you trust. To keep a graph for years, or to read it in another program, save its arrays:

```pycon
>>> rows, cols, values = roads.matrix.to_coo()
>>> file = io.BytesIO()  # or "roads.npz"
>>> np.savez(file, rows=rows, cols=cols, values=values, nodes=list(roads))
>>> _ = file.seek(0)
>>> saved = np.load(file)
>>> again = ga.Graph.from_coo(saved["rows"], saved["cols"], saved["values"], id_to_key=saved["nodes"])
```

- The list of nodes keeps their order, and those without edges. NumPy stores names as they are if all are text or
  all are integers. A mix of the two becomes text without a word: use a pickle for that graph.
- The file does not say whether the graph was a `ga.Graph` or a `ga.DiGraph`. Save `directed=roads.is_directed()`
  too, if you may forget.
- If the graph has no weights, leave out the values.
- For a table, such as a parquet file, `roads.to_edges()` has the edges by name. Save the list of nodes too, and
  pass it to `from_edges` as `nodes`.

**Several processes.** First try threads, which [may share a graph](performance.md#threads). If you need
processes, load the graph once in each, such as in the `initializer` of a pool. Do not pass it with every task: that
copies it each time, without [what it remembers](performance.md#what-a-graph-remembers), so each task works that out
again. And [limit the threads](performance.md#threads) of each process.

## With NetworkX

The same graph objects work in NetworkX calls: see
[Without a NetworkX graph](networkx.md#without-a-networkx-graph). The functions often differ in
what they take and return. `nx.pagerank(G)` takes names and gives a mapping, and
`ga.pagerank(G)` takes vectors and gives a vector. The [API reference](reference/index.md) has the
library's functions.
