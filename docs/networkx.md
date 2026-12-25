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

NetworkX converts `G` to a GraphBLAS graph and [keeps the copy](#the-converted-copy) on `G`, so the next call
does not convert it again. If you edit an edge's dictionary in place, as in `G[0][1]["weight"] = 5`, call
`G.__networkx_cache__.clear()`, or you get answers about the old weight. Methods such as `G.add_edge` do that
for you.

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

A call that this backend does not support runs in NetworkX as before. Three things to know:

- For a small graph, NetworkX is often faster. Time your own. Calls that take less time than a
  conversion run in NetworkX for an `nx.Graph`, unless you say `backend="graphblas"`. Examples are
  `nx.degree_centrality(G)`, `nx.volume(G, S)` if `S` has at most 100 nodes, and one search of a graph
  with fewer than 1000 nodes, such as `nx.is_connected(G)`.
- The list covers functions that compute something _about_ a graph. A function that returns a new
  graph, such as `nx.complement`, still gives you an `nx.Graph`. For a GraphBLAS graph, add
  `backend="graphblas"` to that call. Do not set `nx.config.backend_priority.generators` for all of them:
  some of NetworkX's own functions, such as `nx.windmill_graph`, then raise an error.
- An `nx.Graph` that changes is converted again at the next call, and so is each subgraph. A loop that removes a node
  and asks again can take longer than before. [Write it for a GraphBLAS graph](change.md#in-a-loop).

To see which calls run here, turn on NetworkX's log:

```python
import logging

logging.basicConfig()
logging.getLogger("networkx.utils.backends").setLevel(logging.DEBUG)
```

It says `Using backend 'graphblas' for call to 'pagerank'`, or why not, as in
`Backend 'graphblas' does not implement 'louvain_communities'`. `Caching converted graph` is a conversion.

## Without a NetworkX graph

If your edges are in a table, arrays, a file or a sparse matrix, you can skip `nx.Graph`, which stores
each edge in Python dictionaries. Make a GraphBLAS graph and pass it to the same functions.
NetworkX sees what it is and calls this backend; no `backend=`, no configuration, no conversion.
Results go back into a table by name, each as a `Series`:

```pycon
>>> import pandas as pd
>>> trips = pd.DataFrame(
...     {
...         "source": ["ann", "bob", "ann", "cat"],
...         "target": ["bob", "cat", "cat", "dan"],
...         "miles": [5, 2, 9, 4],
...     }
... )
>>> T = nx.from_pandas_edgelist(trips, edge_attr="miles", backend="graphblas")
>>> miles = nx.single_source_dijkstra_path_length(T, "ann", weight="miles")
>>> pd.DataFrame({"miles": pd.Series(miles), "triangles": pd.Series(nx.triangles(T))})
     miles  triangles
ann      0          1
bob      5          1
cat      7          1
dan     11          0
```

From a table of a million rows with names to a table of PageRank and triangles took 0.21 seconds this way,
and 2.1 with an `nx.Graph` in between.

[Make a graph](make-a-graph.md) shows the other ways, from arrays, a matrix or an `nx.Graph`, and what to look
for in real data, such as missing weights.

## What you get back

A result with a value for each node is a plain `dict`, as in NetworkX. For a million nodes with names it takes a few
tenths of a second to fill, often longer than the computation, and less if the nodes are numbers. If you don't need
the dictionary, call the library's function instead, which gives a GraphBLAS vector:

```pycon
>>> import graphblas_algorithms as ga
>>> centrality = nx.degree_centrality(T)
>>> centrality["cat"]
1.0
>>> type(ga.degree_centrality(T))
<class 'graphblas.core.vector.Vector'>
```

Several of them make a table, with a row for each node:

```pycon
>>> table = pd.DataFrame({"degree": centrality, "harmonic": nx.harmonic_centrality(T)})
>>> table.loc["cat"].tolist()
[1.0, 3.0]
```

A result with a value for each pair of nodes, such as that of `nx.floyd_warshall`, is a dictionary of
dictionaries. That needs up to 110 bytes for each pair, or 11 GB for 10,000 nodes. `ga.distances(T)` gives a
matrix.

A result that is a graph is a GraphBLAS graph. You can read it like a NetworkX graph:

```pycon
>>> C = nx.complement(T)
>>> C
<graphblas_algorithms.classes.graph.Graph object at ...>
>>> C.number_of_edges()
2
>>> list(C["dan"])
['ann', 'bob']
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
>>> nx.is_planar(T)
Traceback (most recent call last):
NotImplementedError: 'is_planar' is not implemented by ['graphblas'] backends. ...
```

```pycon
>>> nx.is_planar(T, backend="networkx")
True
>>> nx.config.fallback_to_nx = True
>>> nx.is_planar(T)
True
```

NetworkX then gets what our graph holds, which is one value for each edge. **A function that reads two edge
attributes, or node data that you did not keep, can give a wrong answer without an error.**
`nx.min_cost_flow_cost` reads `weight` and `capacity`, and takes a missing capacity as infinite. Call such
functions on your `nx.Graph`.

[Algorithms](algorithms.md) lists what is supported, and which arguments are not. Multigraphs are
not: a matrix has one value for each pair of nodes. For a multigraph,
[make a graph with one edge in place of parallel ones](make-a-graph.md#parallel-edges), and call the function on that.

The last line of an error does not give the reason. If it says `'graphblas' backend raised NotImplementedError`,
the reason is higher up, just above the last "The above exception was the direct cause". If it says
`is not implemented by`, and Algorithms has the function, [NetworkX's log](#every-call) has the reason.

## The converted copy

NetworkX warns about the copy on `G` the first time it reuses one, as an edit in place does not reach it.
`nx.config.warnings_to_ignore.add("cache")` turns the warning off.

A pickle of `G` has the copy in it, and then cannot be read where this package is not installed. Call
`G.__networkx_cache__.clear()` first, or set `nx.config.cache_converted_graphs = False` to keep no copies.
