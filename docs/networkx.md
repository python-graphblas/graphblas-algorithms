---
title: 'Make NetworkX faster with backend="graphblas"'
description: Run NetworkX functions on GraphBLAS with one argument. How to choose the backend, make a graph from a table or arrays, and what happens when something is not supported.
---

# Use it with NetworkX

NetworkX can hand a call to another package, called a
[backend](https://networkx.org/documentation/stable/reference/backends.html). This one is named
`"graphblas"`. The function you call, its arguments and its documentation stay NetworkX's.

## One call

Add `backend="graphblas"`:

```pycon
>>> import networkx as nx
>>> G = nx.karate_club_graph()
>>> nx.average_clustering(G, backend="graphblas")
0.5706...
```

NetworkX converts `G` to a GraphBLAS graph and keeps the converted copy on `G`, so the next call
does not convert it again. Methods such as `G.add_edge` clear that copy. Editing an edge's
dictionary in place (`G[0][1]["weight"] = 5`) does not, so call `G.__networkx_cache__.clear()`
after you do. NetworkX warns about this the first time it reuses a copy;
`nx.config.warnings_to_ignore.add("cache")` turns the warning off.

A pickle of `G` has the copy in it, and then cannot be read where this package is not installed. Call
`G.__networkx_cache__.clear()` first, or set `nx.config.cache_converted_graphs = False` to keep no copies.

## Every call

Give NetworkX a list of backends to try before its own code. For a block:

```pycon
>>> with nx.config(backend_priority=["graphblas"]):
...     ranks = nx.pagerank(G)
...     clustering = nx.clustering(G)
```

For a whole program, set `nx.config.backend_priority = ["graphblas"]` at the top, or change no code
and set it from outside:

```bash
NETWORKX_BACKEND_PRIORITY=graphblas python my_script.py
```

A call that this backend does not support runs in NetworkX as before. Two things to know:

- For a small graph, NetworkX is often faster. Time your own. Calls that take less time than a
  conversion run in NetworkX for an `nx.Graph`, unless you say `backend="graphblas"`. Examples are
  `nx.degree_centrality(G)`, `nx.volume(G, S)` if `S` has at most 100 nodes, and one search of a graph
  with fewer than 1000 nodes, such as `nx.is_connected(G)`.
- The list covers functions that compute something _about_ a graph. A function that returns a new
  graph, such as `nx.complement`, still gives you an `nx.Graph`. For a GraphBLAS graph, add
  `backend="graphblas"` to that call. Do not use the setting for all of them,
  `nx.config.backend_priority.generators`: some of NetworkX's own functions make a graph and count on
  an `nx.Graph`. `nx.windmill_graph` and `nx.approximation.max_clique` then raise an error.

## Without a NetworkX graph

If your edges are in a table, arrays, a file or a sparse matrix, you can skip `nx.Graph`, which stores
each edge in Python dictionaries. Make a GraphBLAS graph and pass it to the same functions.
NetworkX sees what it is and calls this backend; no `backend=`, no configuration, no conversion.

### From a table

NetworkX's functions that read a table or a matrix make a GraphBLAS graph if you add
`backend="graphblas"`. Results go back into a table by name, each as a `Series`:

```pycon
>>> import pandas as pd
>>> trips = pd.DataFrame(
...     {
...         "source": ["ann", "bob", "ann"],
...         "target": ["bob", "cat", "cat"],
...         "miles": [5, 2, 9],
...     }
... )
>>> T = nx.from_pandas_edgelist(trips, edge_attr="miles", backend="graphblas")
>>> miles = nx.single_source_dijkstra_path_length(T, "ann", weight="miles")
>>> pd.DataFrame({"miles": pd.Series(miles), "triangles": pd.Series(nx.triangles(T))})
     miles  triangles
ann      0          1
bob      5          1
cat      7          1
```

The graph is the one NetworkX would make. The names are in the columns `source` and `target` unless you say
which: `nx.from_pandas_edgelist(df, "from", "to")`. It is undirected unless you add `create_using=nx.DiGraph`,
and if an edge is in the table twice, the last row counts. It can have one column of values, which must be
numbers. Three things to look for in real data:

- A missing weight is NaN. Paths [avoid such an edge](differences.md#nan-and-infinite-weights), but
  PageRank fails and sums are NaN. If pandas shows it as `<NA>` or `None`, it is an error that
  [names the row](#when-something-is-not-supported), and so is a missing name. Drop those rows first,
  `df.dropna(subset=["source", "target", "miles"])`, or fill them.
- A row with the same name twice is a self-loop, which some functions refuse, such as `nx.core_number`.
  `T.without_self_loops()` is the graph without them.
- An id that is in both columns is one node. If the columns are different things, such as buyers and products
  that are both numbered from 1, see [Two kinds of things in one table](two-kinds.md).

From a table of a million rows with names to a table of PageRank and triangles took 0.7 seconds this way, and
more than 7 with an `nx.Graph` in between.

`nx.from_pandas_adjacency`, `nx.from_numpy_array`, `nx.from_scipy_sparse_array` and
`nx.bipartite.from_biadjacency_matrix` can do this too. They return a graph, so `nx.config.backend_priority = ["graphblas"]` does not cover them: each call
needs its `backend="graphblas"`.

### From arrays

```pycon
>>> import graphblas as gb
>>> import graphblas_algorithms as ga
>>> source = [0, 0, 1, 2, 3]
>>> target = [1, 2, 2, 0, 2]
>>> D = ga.DiGraph.from_coo(source, target, [5.0, 1.0, 2.0, 4.0, 3.0])
>>> nx.pagerank(D)
{0: 0.335..., 1: 0.275..., 2: 0.351..., 3: 0.037...}
>>> nx.single_source_bellman_ford_path_length(D, 3)
{0: 7.0, 1: 12.0, 2: 3.0, 3: 0.0}
```

To NetworkX the values are the edge attribute `"weight"`, which many functions read by default. Pass
`weight=None` to a function to ignore them. If your values are something else, `miles` say, name them
with `ga.DiGraph(A, weight="miles")`; a function then uses them only when you ask for `weight="miles"`.

For an undirected graph, use `ga.Graph.from_coo` and give each edge once. **Nodes are numbered from
0** unless you name them:

```pycon
>>> names = ["ann", "bob", "cat", "dan", "eve"]
>>> U = ga.Graph.from_coo([0, 1, 3], [1, 2, 4], id_to_key=names)
>>> nx.degree_centrality(U)
{'ann': 0.25, 'bob': 0.5, 'cat': 0.25, 'dan': 0.25, 'eve': 0.25}
```

You can also wrap an adjacency matrix: `ga.DiGraph(A)`, or `ga.Graph(A)` if `A` is symmetric. See
[Graphs](library.md#graphs).

### Which way to make a graph

| You have                                      | Use                                                                                                     |
| --------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| a pandas table of edges                       | `nx.from_pandas_edgelist(df, backend="graphblas")`; for a directed graph, add `create_using=nx.DiGraph` |
| the same, with repeated edges to add up       | `ga.DiGraph.from_edges(df["source"], df["target"], df["n"], dup_op=gb.binary.plus)`                     |
| the same, and nodes without edges             | `ga.DiGraph.from_edges(df["source"], df["target"], nodes=names)`                                        |
| names of nodes, without pandas or NetworkX    | `ga.DiGraph.from_edges(source, target)`                                                                 |
| nodes that are numbered from 0                | `ga.DiGraph.from_coo(source, target)`, the fastest                                                      |
| a table with a row and a column for each node | `ga.DiGraph.from_dense(df)`, or `nx.from_pandas_adjacency(df, backend="graphblas")`                     |
| a SciPy sparse array                          | `nx.from_scipy_sparse_array(S, create_using=nx.DiGraph, backend="graphblas")`                           |
| a Matrix Market file                          | `ga.DiGraph(gb.io.mmread("graph.mtx"))`                                                                 |
| an `nx.Graph`                                 | `ga.Graph.from_networkx(G)`, or `ga.DiGraph` for an `nx.DiGraph`                                        |

`from_networkx` keeps the attributes of the graph and of its nodes, but only one edge attribute: `"weight"`,
or the one you name, as in `from_networkx(G, weight="distance")`. An edge without it gets a 1. Functions that need
more, such as flows with both a capacity and a cost, need the `nx.Graph`.

For [flows](flows.md), call `from_networkx(G, weight="capacity")`. NetworkX takes an edge without a capacity for no
limit, so set those to infinity first, or they get a 1 as well:

```pycon
>>> pipes = nx.DiGraph()
>>> pipes.add_edge("spring", "mill", capacity=5)
>>> pipes.add_edge("mill", "town")
>>> for u, v, data in pipes.edges(data=True):
...     _ = data.setdefault("capacity", float("inf"))
>>> ga.maximum_flow(ga.DiGraph.from_networkx(pipes, weight="capacity"), "spring", "town").value
5
```

All of them make the same kind of graph, for NetworkX's functions and the library's. `ga.Graph` and `ga.DiGraph`
have the same methods, for undirected and directed graphs.

Edges in a text file? See [From a file to an answer](library.md#from-a-file-to-an-answer).

## What you get back

A result with a value for each node is a `dict`, as in NetworkX. It also has the GraphBLAS vector the
values come from, and is not filled in until you read it, so code that only wants the vector never pays
for a dictionary:

```pycon
>>> centrality = nx.degree_centrality(U)
>>> centrality["bob"]
0.5
>>> type(centrality.vector)
<class 'graphblas.core.vector.Vector'>
>>> isinstance(centrality, dict)
True
```

Several of them make a table, with a row for each node:

```pycon
>>> import pandas as pd
>>> table = pd.DataFrame({"degree": centrality, "harmonic": nx.harmonic_centrality(U)})
>>> table.loc["bob"].tolist()
[0.5, 2.0]
```

Some libraries written in C read a dictionary without its methods, so they do not fill it in: ujson, orjson,
msgspec, pyarrow and polars, and `to_json` of pandas for a dictionary inside a table. Give them
`dict(centrality)`, and for a result of dictionaries, such as that of `nx.floyd_warshall`,
`{u: dict(row) for u, row in lengths.items()}`. Most of them raise an error if you forget, but
`msgspec.convert`, and pyarrow with a struct type, return a wrong result.

A result that is a graph is a GraphBLAS graph. You can read it like a NetworkX graph:

```pycon
>>> C = nx.complement(U)
>>> C
<graphblas_algorithms.classes.graph.Graph object at ...>
>>> C.number_of_edges()
7
>>> list(C["bob"])
['dan', 'eve']
```

Where NetworkX returns a view, such as from `nx.induced_subgraph(C, nodes)` or `nx.to_undirected(C)`, you
get a new graph.

For pandas or SciPy, use `nx.to_pandas_edgelist(C)` or `nx.to_scipy_sparse_array(C)`, which make no
`nx.Graph`.

You cannot change its nodes or edges; `C.to_networkx()` gives you an `nx.Graph`, which you can.
`nx.set_node_attributes(C, ...)` works.

## Drawing

Convert a GraphBLAS graph before you draw it: `nx.draw(C.to_networkx())`. For a part of a large one,
use `C.subgraph(nodes).to_networkx()`.

Do not give our graph to a layout. `nx.spring_layout`, which `nx.draw` and `nx.display` use, and the
Kamada-Kawai, spectral and planar layouts take it for a list of nodes and **place them as if there were no
edges, without an error**. The picture has every edge, but between nodes in the wrong places. If you have
positions already, `nx.draw(C, pos)` is right.

## When something is not supported

What happens depends on how you asked.

| You called                                   | You get               |
| -------------------------------------------- | --------------------- |
| with an `nx.Graph` and `backend_priority`    | NetworkX's own answer |
| with an `nx.Graph` and `backend="graphblas"` | `NotImplementedError` |
| with a GraphBLAS graph                       | `NotImplementedError` |

An error for a GraphBLAS graph is deliberate: converting it to an `nx.Graph` can take far longer
than the call you made. If you want that anyway, say so for one call, or for all of them:

```pycon
>>> nx.is_planar(U)
Traceback (most recent call last):
NotImplementedError: 'is_planar' is not implemented by ['graphblas'] backends. ...
```

```pycon
>>> nx.is_planar(U, backend="networkx")
True
>>> nx.config.fallback_to_nx = True
>>> nx.is_planar(U)
True
```

NetworkX then gets what our graph holds, which is one value for each edge. **A function that reads two edge
attributes, or node data that you did not keep, can give a wrong answer without an error.**
`nx.min_cost_flow_cost` reads `weight` and `capacity`, and takes a missing capacity as infinite. Call such
functions on your `nx.Graph`.

NetworkX writes the last line of the error, without the reason. If that line says
`'graphblas' backend raised NotImplementedError`, the reason is higher up, just above the last "The above
exception was the direct cause". If it says `is not implemented by`, NetworkX's log has the reason, unless the
function is not supported at all:

```python
import logging

logging.basicConfig()
logging.getLogger("networkx").setLevel(logging.DEBUG)
```

[Algorithms](algorithms.md) lists what is supported, and which arguments are not. Multigraphs are
not: a matrix has one value for each pair of nodes.
