---
title: "Performance: conversion, threads and the JIT"
description: "What decides how fast a graph algorithm runs: the conversion from NetworkX, the number of threads, compiled kernels, what a graph remembers, and memory."
---

# Performance

Four things decide how fast a call is: whether a graph is converted first, how many threads run,
whether SuiteSparse may compile kernels, and what the graph already remembers.

## Skip the conversion

Turning an `nx.Graph` into a matrix walks every edge in Python, and for a quick algorithm that can
take longer than the algorithm. [Build a GraphBLAS graph](networkx.md#without-a-networkx-graph)
from your data, or convert once and keep the result:

```pycon
>>> import networkx as nx
>>> import graphblas_algorithms as ga
>>> K = nx.karate_club_graph()
>>> G = ga.Graph.from_networkx(K)
>>> triangles = nx.triangles(G)
>>> clustering = nx.clustering(G)
```

If your edges have no weights, give `ga.Graph.from_coo` no values, or build a matrix with the number
`1` and not an array of ones: `gb.Matrix.from_coo(source, target, 1)`. GraphBLAS then stores the value
once.

## Many small graphs: put them in one

A call takes about a tenth of a millisecond or more, however small the graph is. So a graph for each of many
molecules, families or sentences is slow. Put them all in one graph, with pairs as names, so that atom 0 of
one is not atom 0 of another:

```pycon
>>> import pandas as pd
>>> bonds = pd.DataFrame(
...     {
...         "molecule": ["propane", "propane", "cyclopropane", "cyclopropane", "cyclopropane"],
...         "a": [0, 1, 0, 1, 2],
...         "b": [1, 2, 1, 2, 0],
...     }
... )
>>> a, b = zip(bonds["molecule"], bonds["a"]), zip(bonds["molecule"], bonds["b"])
>>> G = ga.Graph.from_edges(list(a), list(b))
```

One call then answers for all of them, and pandas groups the answer. A molecule has as many rings as it has
bonds, less its atoms, plus the pieces it is in:

```pycon
>>> atoms = pd.Series(G.vector_to_dict(ga.component_labels(G))).groupby(level=0)
>>> rings = bonds.groupby("molecule").size() - atoms.size() + atoms.nunique()
>>> rings.to_dict()
{'cyclopropane': 1, 'propane': 0}
```

For 20,000 molecules, components and spanning trees took 20 seconds with a graph for each, 4 in NetworkX, and
0.8 in one graph, most of it to make the graph. This works for what each part has to itself: components,
spanning forests, bridges, triangles, degrees. It does not for what depends on the size of the whole graph,
such as `ga.pagerank`, or needs a connected one, such as `ga.diameter`. If you do not know which nodes belong
together, group by the labels: each component has one of its own.

## Threads

SuiteSparse uses all the threads OpenMP gives it, and fewer for small work. To limit it, set
`OMP_NUM_THREADS` before Python starts, or change it as you go:

```pycon
>>> import graphblas as gb
>>> threads = gb.ss.config["nthreads"]
>>> gb.ss.config["nthreads"] = 4
>>> gb.ss.config["nthreads"] = threads
```

Threads may share a graph and call algorithms on it at the same time, and may read the same
result of a NetworkX function. A Matrix or Vector, whether your own or the result of a function in `ga`,
is not safe that way until you have called its `wait()`, since SuiteSparse finishes some work when it is
first read. Do not change a graph's Matrix while
another thread uses the graph. `with nx.config(...)` changes the settings of every thread, so set
them once at the start, or pass `backend=`.

If you run several processes at once, limit each one. Otherwise they compete for the same cores.

## The JIT

SuiteSparse ships with fast kernels for common operations and data types. For the rest it can
compile one with your C compiler, or run a generic kernel, which is slower. It does not compile unless
you ask:

```pycon
>>> gb.ss.config["jit_c_control"] = "on"
```

or, without touching the code:

```bash
GRAPHBLAS_JIT_C_CONTROL=on python my_script.py
```

Then:

- The first use of a kernel is slow, because it is compiled. Kernels are kept on disk, so later
  runs load them.
- You need a build that can do it. The conda packages can, once a C compiler is there
  (`conda install c-compiler`). The PyPI wheels cannot. Read the setting back to see what you got:
  where the JIT cannot work it says `"run"`, not `"on"`.
- Do not let several processes compile into the same cache at once; that can give wrong results,
  raise `JitError` or hang.
  With multiprocessing, dask or pytest-xdist, leave the JIT off or give each process its own
  `GRAPHBLAS_CACHE_PATH`.

The python-graphblas guide has
[the details](https://python-graphblas.readthedocs.io/en/stable/user_guide/init.html#the-suitesparse-graphblas-jit).

## What a graph remembers

An algorithm often needs something derived from the matrix: its degrees, its upper triangle,
whether it has self-loops. The graph keeps these once computed, so the second call on a graph can be
much cheaper than the first, and the graph takes more memory than its matrix. Reuse the graph object
to benefit. `G.clear_cache()` frees the memory and keeps the graph.

One of these is a copy of the edges as arrays, for reading them one node at a time. It takes 16 bytes
for each entry of the matrix, which has two for an undirected edge, or 8 without weights. The graph
makes it when you read edges as in NetworkX, with `G[node]` or `G.edges`, and for some searches between
two nodes: a shortest path or its length by weight, A* and all simple paths.

## Memory and `chunksize`

Some algorithms search from many nodes at once, which is fast and needs memory. Those have a
`chunksize` argument, a memory budget or a count, that splits the work:

```pycon
>>> centrality = nx.betweenness_centrality(G, chunksize="64 MiB")
>>> centrality = nx.betweenness_centrality(G, chunksize=16)
```

Raise it if you have memory to spare, and lower it if you run out. NetworkX passes `chunksize` on to
this backend; its own functions do not have it. [Algorithms](algorithms.md) shows which functions
take it, and each default.

## Timing it yourself

Run the call twice and time the second one. The first includes compiling kernels and filling in what
the graph remembers. Then compare with NetworkX on a graph of the size you care about: on a graph
with a few dozen nodes NetworkX often wins. If you have many of those, [put them in
one](#many-small-graphs-put-them-in-one).
