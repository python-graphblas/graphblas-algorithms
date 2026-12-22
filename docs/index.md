---
title: Home
hide:
  - toc
---

# graphblas-algorithms

Graph algorithms written as sparse linear algebra, in Python. They run on
[python-graphblas](https://python-graphblas.readthedocs.io/), and through it on
[SuiteSparse:GraphBLAS](https://github.com/DrTimothyAldenDavis/GraphBLAS), a multithreaded C
library. There are two ways in.

<div class="grid" markdown>

<div markdown>

## From NetworkX

Keep your NetworkX code, and let this package run it.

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

## From GraphBLAS

Pass arrays of edges or a matrix, get a `Vector` or `Matrix` back.

```pycon
>>> import graphblas_algorithms as ga
>>> G = ga.DiGraph.from_coo([0, 0, 1, 2], [1, 2, 2, 0])
>>> ga.pagerank(G).to_dict()
{0: 0.387..., 1: 0.214..., 2: 0.397...}
```

[Use it as a library](library.md){ .md-button }

</div>

</div>

The two meet: `G` works in both, so `nx.pagerank(G)` is a NetworkX call that never builds a NetworkX
graph.

## Next

- [Install](install.md) with conda or pip.
- [From a file to an answer](library.md#from-a-file-to-an-answer): PageRank on an edge list, start to
  finish.
- [Algorithms](algorithms.md): the NetworkX functions this package implements.
- [Differences from NetworkX](differences.md): worth reading before you rely on it.
- [Contributing](contributing.md): you do not need to know GraphBLAS to start.
- Missing an algorithm, or found a bug?
  [Open an issue](https://github.com/python-graphblas/graphblas-algorithms/issues), or say hello
  on [Discord](https://discord.com/invite/vur45CbwMz).
