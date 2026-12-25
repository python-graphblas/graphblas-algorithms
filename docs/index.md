---
title: Fast graph algorithms for Python
description: PageRank, components, shortest paths, communities and more than 300 other functions for graphs with millions of edges, from a table, arrays or NetworkX.
hide:
  - toc
---

# graphblas-algorithms

Graph algorithms for Python, for graphs with millions of edges: PageRank, connected components,
shortest paths, clustering and many more. Bring your edges as a table or as arrays, or keep your NetworkX
code and let this package run it.

Install it with `pip install graphblas-algorithms` or `conda install -c conda-forge graphblas-algorithms`.
[Which of the two?](install.md)

<div class="grid" markdown>

<div markdown>

## From a table to a table

NetworkX reads the table, and `backend="graphblas"` makes our graph of it. No `nx.Graph` is made, and the
calls that follow need no argument.

```pycon
>>> import networkx as nx
>>> import pandas as pd
>>> df = pd.DataFrame(
...     {
...         "source": ["ann", "ann", "bob", "cat"],
...         "target": ["bob", "cat", "cat", "dan"],
...     }
... )
>>> G = nx.from_pandas_edgelist(df, backend="graphblas")
>>> ranks = pd.Series(nx.pagerank(G))
>>> triangles = pd.Series(nx.triangles(G))
>>> pd.DataFrame({"rank": ranks, "triangles": triangles})
         rank  triangles
ann  0.245...          1
bob  0.245...          1
cat  0.366...          1
dan  0.141...          0
```

If your columns have other names, or one has weights, say which. Without
`weight="km"`, the shortest path is the one with the fewest steps.

```pycon
>>> trips = pd.DataFrame(
...     {
...         "from": ["ann", "ann", "bob"],
...         "to": ["bob", "cat", "cat"],
...         "km": [5, 9, 2],
...     }
... )
>>> T = nx.from_pandas_edgelist(
...     trips, "from", "to", edge_attr="km", backend="graphblas"
... )
>>> nx.shortest_path(T, "ann", "cat", weight="km")
['ann', 'bob', 'cat']
```

[Make a graph](make-a-graph.md){ .md-button }

</div>

<div markdown>

## From NetworkX

Add an argument to a call you already make.

```pycon
>>> import networkx as nx
>>> G = nx.karate_club_graph()
>>> ranks = nx.pagerank(G, backend="graphblas")
```

[Use it with NetworkX](networkx.md){ .md-button }

## From arrays

Without NetworkX: give the two ends of each edge.

```pycon
>>> import graphblas_algorithms as ga
>>> G = ga.DiGraph.from_coo([0, 0, 1, 2], [1, 2, 2, 0])
>>> ga.pagerank(G).to_dict()
{0: 0.387..., 1: 0.214..., 2: 0.397...}
```

[Use it as a library](library.md){ .md-button }

</div>

</div>

A graph made from a table or from arrays works with the library and with NetworkX: `ga.pagerank(G)` gives a
vector, and `nx.pagerank(G)` is a NetworkX call that never builds a NetworkX graph.

The algorithms are written as sparse linear algebra. They run on
[python-graphblas](https://python-graphblas.readthedocs.io/), and through it on
[SuiteSparse:GraphBLAS](https://github.com/DrTimothyAldenDavis/GraphBLAS), a multithreaded C
library. You do not need to know either to use them.

## Next

- [From a file to an answer](library.md#from-a-file-to-an-answer): PageRank on an edge list, start to
  finish.
- [What do you want to know?](library.md#what-do-you-want-to-know) Who matters most, what belongs together, how to
  get from here to there, what goes together in a table of correlations, and more: a page for each question.
- [Algorithms](algorithms.md): the NetworkX functions this package implements, more than 300 of them.
- [Differences from NetworkX](differences.md): worth reading before you rely on it.
- [Contributing](contributing.md): you do not need to know GraphBLAS to start.
- Missing an algorithm, or found a bug?
  [Open an issue](https://github.com/python-graphblas/graphblas-algorithms/issues), or say hello
  on [Discord](https://discord.com/invite/vur45CbwMz).
