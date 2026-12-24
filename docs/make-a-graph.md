---
title: Make a graph from a table, arrays or a matrix
description: "Make a graph from a pandas table, arrays of edges, a matrix or an nx.Graph, and what to look for in real data: repeated edges, missing weights, ids of two kinds."
---

# Make a graph

A graph that you make here works with NetworkX's functions and with the library's. `ga.Graph` is undirected and
`ga.DiGraph` directed, and both have the same methods. No `nx.Graph` is made on the way, which would keep each edge in
Python dictionaries.

| You have                                                     | Use                                                                                                                                                        |
| ------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| a pandas table of edges                                      | `nx.from_pandas_edgelist(df, backend="graphblas")`; for a directed graph, add `create_using=nx.DiGraph`                                                    |
| the same, with repeated edges to add up                      | `ga.DiGraph.from_edges(df["source"], df["target"], df["n"], dup_op="plus")`                                                                                |
| the same, with roads listed twice, to keep the shorter       | `ga.Graph.from_edges(df["source"], df["target"], df["km"], dup_op="min")`                                                                                  |
| the same, and nodes without edges                            | `ga.DiGraph.from_edges(df["source"], df["target"], nodes=names)`                                                                                           |
| names of nodes, without pandas or NetworkX                   | `ga.DiGraph.from_edges(source, target)`                                                                                                                    |
| a list of pairs, or of `(u, v, data)`                        | `nx.from_edgelist(edges, backend="graphblas")`                                                                                                             |
| a dict of the neighbors of each node                         | `nx.from_dict_of_lists(d, backend="graphblas")`, or `nx.from_dict_of_dicts` if edges have data                                                             |
| nodes that are numbered from 0                               | `ga.DiGraph.from_coo(source, target)`, the fastest                                                                                                         |
| a table with a row and a column for each node                | `ga.DiGraph.from_dense(df)`, or `nx.from_pandas_adjacency(df, create_using=nx.DiGraph, backend="graphblas")`; for an array, `nx.from_numpy_array` likewise |
| a SciPy sparse array                                         | `nx.from_scipy_sparse_array(S, create_using=nx.DiGraph, backend="graphblas")`                                                                              |
| the same, a row for each buyer and a column for each product | `nx.bipartite.from_biadjacency_matrix(S, backend="graphblas")`, which numbers the rows first, then the columns                                             |
| a Matrix Market file                                         | `ga.DiGraph(gb.io.mmread("graph.mtx"))`                                                                                                                    |
| a text file of edges                                         | [NumPy and `from_edges`](library.md#from-a-file-to-an-answer)                                                                                              |
| a Parquet file of edges                                      | `df = pd.read_parquet("edges.parquet")`, then as from any table                                                                                            |
| an `nx.Graph`                                                | `ga.Graph.from_networkx(G)`, or `ga.DiGraph` for an `nx.DiGraph`                                                                                           |
| an `nx.MultiDiGraph`, such as roads from OSMnx               | `ga.DiGraph.from_networkx(M, weight="travel_time", dup_op="min")`; see [Parallel edges](#parallel-edges)                                                   |

If your data has missing weights, repeated edges or ids of two kinds, see [What to look for](#what-to-look-for) first.
[Graphs](reference/graphs.md) in the API reference has every argument.

## From a table of edges

NetworkX's functions that read a table or a matrix make a GraphBLAS graph if you add `backend="graphblas"` to the call:

```pycon
>>> import networkx as nx
>>> import pandas as pd
>>> trips = pd.DataFrame(
...     {
...         "source": ["ann", "bob", "ann"],
...         "target": ["bob", "cat", "cat"],
...         "miles": [5, 2, 9],
...     }
... )
>>> T = nx.from_pandas_edgelist(trips, edge_attr="miles", backend="graphblas")
>>> print(T)
Graph with 3 nodes and 3 edges
```

The names are in the columns `source` and `target` unless you say which:
`nx.from_pandas_edgelist(df, "from", "to", backend="graphblas")`.
The graph is undirected unless you add `create_using=nx.DiGraph`. It can have one column of values, which must be
numbers. **If an edge is in the table twice, the last row counts**, without an error, so the longer of two roads may
stay. `from_edges`, below, asks what to do.

Without NetworkX, `from_edges` takes the columns, or lists or arrays of names:

```pycon
>>> import graphblas_algorithms as ga
>>> M = ga.Graph.from_edges(trips["source"], trips["target"], trips["miles"], weight="miles")
>>> ga.shortest_path(M, "ann", "cat")
['ann', 'bob', 'cat']
```

Results go back into pandas by name. Tell NetworkX's functions which values to read:

```pycon
>>> pd.Series(nx.single_source_dijkstra_path_length(T, "ann", weight="miles"))
ann    0
bob    5
cat    7
dtype: int64
>>> ranks = pd.Series(M.vector_to_dict(ga.pagerank(M)))
```

## From arrays of numbers

If the nodes are numbered from 0, `from_coo` is the fastest way. If the edges have no weights, give none, and not an array
of ones: GraphBLAS then stores one number for all of them. The names, if there are any, go in `id_to_key`, in the
order of the numbers:

```pycon
>>> D = ga.DiGraph.from_coo([0, 0, 1, 2, 3], [1, 2, 2, 0, 2], [5.0, 1.0, 2.0, 4.0, 3.0])
>>> names = ["ann", "bob", "cat", "dan", "eve"]
>>> U = ga.Graph.from_coo([0, 1, 3], [1, 2, 4], id_to_key=names)
>>> nx.degree_centrality(U)
{'ann': 0.25, 'bob': 0.5, 'cat': 0.25, 'dan': 0.25, 'eve': 0.25}
```

## From a table with a row and a column for each node

Such as distances, or trade between countries. 0 and NaN mean no edge. The columns of a `DataFrame` name the nodes; for
a NumPy array, give `id_to_key=names`:

```pycon
>>> places = ["home", "shop", "lake"]
>>> km = pd.DataFrame([[0, 2, 9], [2, 0, 4], [9, 4, 0]], index=places, columns=places)
>>> ga.shortest_path(ga.Graph.from_dense(km), "home", "lake")
['home', 'shop', 'lake']
```

If the numbers say how alike each two are, see [From a table of correlations to a network](correlations.md).

## From a matrix

A GraphBLAS `Matrix` is a graph with an edge from `i` to `j` wherever `A[i, j]` has a value, whatever that value is: a
stored 0 is an edge, and so is NaN. `A.select("<=", np.inf)` leaves out the NaN.

```pycon
>>> import graphblas as gb
>>> A = gb.Matrix.from_coo([0, 0, 1, 2], [1, 2, 2, 3], [5.0, 1.0, 2.0, 4.0], nrows=4, ncols=4)
>>> print(ga.DiGraph(A))
DiGraph with 4 nodes and 4 edges
```

`ga.Graph(A)` refuses a matrix that is not symmetric. If yours lists each edge once, `ga.DiGraph(A).to_undirected()`
makes an undirected graph of it. If it has edges in both directions,
[say what to do with the two weights](change.md#both-directions-as-one-edge).

`gb.io.from_scipy_sparse(S)` makes a `Matrix` of a SciPy sparse array. If yours is a `csc_array`, as the `.T` of a
`csr_array` is, give it `S.tocsr()`. The `Matrix` of a `csc_array` stays stored by column, and searches can then take
several times as long.

## From an `nx.Graph`

`from_networkx` keeps the attributes of the graph and of its nodes, but only one edge attribute: `"weight"`, or the one
you name, as in `from_networkx(G, weight="distance")`. If your edges have no `"weight"` but other numbers, and you name
none, it warns you, as each edge then counts 1. Functions that need more, such as flows with both a capacity and a
cost, need the `nx.Graph`.

An edge without the attribute gets a 1, or the `default` that you give. For [flows](flows.md) that should be infinity,
because NetworkX takes an edge without a capacity for no limit:

```pycon
>>> pipes = nx.DiGraph()
>>> pipes.add_edge("spring", "mill", capacity=5)
>>> pipes.add_edge("mill", "town")
>>> P = ga.DiGraph.from_networkx(pipes, weight="capacity", default=float("inf"))
>>> ga.maximum_flow(P, "spring", "town").value
5
```

### Parallel edges

In an `nx.MultiGraph` or `nx.MultiDiGraph`, two nodes can have several edges. A graph here has one, so say with `dup_op`
what becomes of the weights: `"min"` keeps the smallest, as for lengths and times, and `"plus"` adds them up, as for
amounts, or counts the edges if they have no weights.

The road networks that OSMnx loads are such graphs, and [Roads from OSMnx](routes.md#roads-from-osmnx) goes from there
to a route. Here is a small one like them, where two roads lead from the station to the market:

```pycon
>>> M = nx.MultiDiGraph()
>>> M.add_edges_from(
...     [
...         ("station", "market", {"length": 700, "travel_time": 50}),
...         ("station", "market", {"length": 450, "travel_time": 90}),
...         ("market", "harbor", {"length": 800, "travel_time": 60}),
...         ("station", "harbor", {"length": 1200, "travel_time": 120}),
...     ]
... )
[0, 1, 0, 0]
>>> quick = ga.DiGraph.from_networkx(M, weight="travel_time", dup_op="min")
>>> short = ga.DiGraph.from_networkx(M, weight="length", dup_op="min")
>>> ga.shortest_path(quick, "station", "harbor"), ga.shortest_path(short, "station", "harbor")
(['station', 'market', 'harbor'], ['station', 'harbor'])
>>> nx.shortest_path_length(quick, "station", "harbor", weight="travel_time")
110
```

Each weight needs a graph of its own. A path says which nodes it visits. Which of two roads it takes is in `M`:

```pycon
>>> min(M["station"]["market"].values(), key=lambda road: road["travel_time"])
{'length': 700, 'travel_time': 50}
```

An edge without the attribute gets a 1, or your `default`, before parallel edges are combined, and nothing says so. A
road of length 1 would be the shortest of all, so give `default=float("inf")` if some may lack a length. If it matters
only which nodes are linked, give `weight=None` and no `dup_op`.

Degrees, as in `nx.degree_centrality`, count parallel edges once. To count each of them, take
`G.degree(weight="weight")` of a graph made with `ga.DiGraph.from_networkx(M, dup_op="plus")`, if the edges of `M` have
no `"weight"`, or with `from_edges`, `values=1` and `dup_op="plus"`.

## What the values are

To the library they are the weights, and [its functions](library.md#graphs) say whether they use them. Without values
each edge counts 1. So it does if you say `weight=None`, as in `ga.DiGraph(A, weight=None)`, or if a matrix, or a table
for `from_dense`, holds bools. Those only say which edges exist.

To NetworkX they are the edge attribute `"weight"`, which many of its functions read by default. Pass `weight=None` to
a function to ignore them. If your values are something else, name them, with `edge_attr="miles"` or `weight="miles"` as
above, or `ga.DiGraph(A, weight="miles")`. NetworkX's functions then use them only when you ask for `weight="miles"`. If you
ask for a name that the graph does not have, they count edges, without an error.

## What to look for

Real data makes a wrong graph in a few ways, most of them without an error:

- **Repeated edges.** NetworkX's functions keep the last row. `from_edges` and `from_coo` raise an error if the values
  differ, unless you say what to do. `dup_op="min"` keeps the smallest, as for lengths and times, and
  `dup_op="plus"` adds them up, as for amounts. Without values, repeated rows are one edge, and `dup_op="plus"` counts
  them, such as payments. Paths read sums and counts as lengths, unless you say `weighted=False`. For ratings, keep
  the last with `df.drop_duplicates(["source", "target"], keep="last")`, or the stars are added up.
- **True or False**, such as whether a login worked. `dup_op="plus"` counts the True, and a pair that has only False stays,
  as an edge of weight 0. Keep the rows that you want first, `df[df["worked"]]`.
- **Times.** Paths do not know when an edge happened, and may go on from a timestamp of Wednesday to one of Tuesday. If
  that matters, make a graph for each period, such as a day, all with the same `nodes`. Start the search in each,
  `ga.distance_from(day, reached)`, from all that was reached before.
- **Missing weights.** An edge whose weight is NaN is still an edge. Paths
  [avoid it](differences.md#nan-and-infinite-weights), but PageRank fails and sums are NaN. If pandas shows it as
  `<NA>` or `None`, it is an error that names the row, and so is a missing name. With NetworkX's functions, the row is
  named [higher up in the error](networkx.md#when-something-is-not-supported). Drop those rows first,
  `df.dropna(subset=["source", "target", "miles"])`, or fill them.
- **Ids such as `101.0`.** pandas makes a column of integers float if one is missing. After `dropna`, add
  `.astype({"source": int, "target": int})`.
- **Ids of two kinds.** An id that is in both columns is one node. If the columns are different things, such as buyers
  and products that are both numbered from 1, see [Two kinds of things in one table](two-kinds.md#make-the-graph).
- **One direction or two.** Give `ga.Graph` each edge once, in either direction. In a `ga.DiGraph` a street that goes
  both ways is two edges; [One-way roads](routes.md#one-way-roads) shows how to add the way back.
- **A row with the same name twice** is a self-loop. Some functions refuse it, such as `nx.core_number`. In others it
  counts: PageRank puts somebody who pays themselves higher. `G.without_self_loops()` is the graph without them.
- **Nodes without an edge** are not in a table of edges. List all nodes in `nodes=` if they should count.

To change a graph later, [make a new one of it](change.md).
