---
title: Fast graph algorithms for Python
description: PageRank, connected components, shortest paths, communities and about 300 more functions for graphs with millions of edges, from a table, from arrays or through NetworkX.
hide:
  - toc
---

# graphblas-algorithms

Graph algorithms for Python, for graphs with millions of edges: PageRank, connected components,
shortest paths, clustering and many more. Bring your edges as a table or as arrays, or keep your NetworkX
code and let this package run it.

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

[Which way to make a graph](networkx.md#which-way-to-make-a-graph){ .md-button }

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

- [Install](install.md) with conda or pip.
- [From a file to an answer](library.md#from-a-file-to-an-answer): PageRank on an edge list, start to
  finish.
- [Two kinds of things in one table](two-kinds.md): buyers and products, what is alike, and what to
  recommend.
- [From a table of correlations to a network](correlations.md): which links to keep, what is central, and
  modules.
- [Algorithms](algorithms.md): the NetworkX functions this package implements, about 300 of them.
- [Differences from NetworkX](differences.md): worth reading before you rely on it.
- [Contributing](contributing.md): you do not need to know GraphBLAS to start.
- Missing an algorithm, or found a bug?
  [Open an issue](https://github.com/python-graphblas/graphblas-algorithms/issues), or say hello
  on [Discord](https://discord.com/invite/vur45CbwMz).
