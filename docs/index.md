---
title: Home
hide:
  - toc
---

# graphblas-algorithms

Graph algorithms for Python, for graphs with millions of edges: PageRank, connected components,
shortest paths, clustering and many more. Bring your edges as a table or as arrays, or keep your NetworkX
code and let this package run it.

<div class="grid" markdown>

<div markdown>

## From NetworkX

Add an argument to a call you already make.

```pycon
>>> import networkx as nx
>>> G = nx.karate_club_graph()
>>> ranks = nx.pagerank(G, backend="graphblas")
>>> max(ranks, key=ranks.get)
33
```

[Use it with NetworkX](networkx.md){ .md-button }

</div>

<div markdown>

## From arrays of edges

Give the two ends of each edge, and get a value for each node.

```pycon
>>> import graphblas_algorithms as ga
>>> G = ga.DiGraph.from_coo([0, 0, 1, 2], [1, 2, 2, 0])
>>> ga.pagerank(G).to_dict()
{0: 0.387..., 1: 0.214..., 2: 0.397...}
```

[Use it as a library](library.md){ .md-button }

</div>

</div>

The two meet: this second `G` works in both, so `nx.pagerank(G)` is a NetworkX call that never builds
a NetworkX graph.

## From a table to a table

For edges in a pandas `DataFrame`, this is the shortest way. NetworkX's own function reads the table, and
`backend="graphblas"` makes our graph of it. The calls that follow need no argument:

```pycon
>>> import pandas as pd
>>> friends = pd.DataFrame(
...     {"source": ["ann", "ann", "bob", "cat"], "target": ["bob", "cat", "cat", "dan"]}
... )
>>> G = nx.from_pandas_edgelist(friends, backend="graphblas")
>>> pd.DataFrame({"pagerank": pd.Series(nx.pagerank(G)), "triangles": pd.Series(nx.triangles(G))})
     pagerank  triangles
ann  0.245...          1
bob  0.245...          1
cat  0.366...          1
dan  0.141...          0
```

[Which way to make a graph](networkx.md#which-way-to-make-a-graph) compares it with the others.

The algorithms are written as sparse linear algebra. They run on
[python-graphblas](https://python-graphblas.readthedocs.io/), and through it on
[SuiteSparse:GraphBLAS](https://github.com/DrTimothyAldenDavis/GraphBLAS), a multithreaded C
library. You do not need to know either to use them.

## Next

- [Install](install.md) with conda or pip.
- [From a file to an answer](library.md#from-a-file-to-an-answer): PageRank on an edge list, start to
  finish.
- [Algorithms](algorithms.md): the NetworkX functions this package implements, more than 200 of them.
- [Differences from NetworkX](differences.md): worth reading before you rely on it.
- [Contributing](contributing.md): you do not need to know GraphBLAS to start.
- Missing an algorithm, or found a bug?
  [Open an issue](https://github.com/python-graphblas/graphblas-algorithms/issues), or say hello
  on [Discord](https://discord.com/invite/vur45CbwMz).
