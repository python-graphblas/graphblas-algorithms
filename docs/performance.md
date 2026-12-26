---
title: "Performance: conversion, threads and the JIT"
description: "What decides how fast a graph algorithm runs: the conversion from NetworkX, the number of threads, compiled kernels, what a graph remembers, and memory."
---

# Performance

How fast a call is depends most on whether a graph is converted first, and on how many threads run. For some
functions it also matters what the graph already remembers, and whether SuiteSparse:GraphBLAS may compile kernels.
[How long does it take?](how-long.md) has the times of more functions, and says what to ask instead in a large graph.

## What will I gain?

Seconds for a call of NetworkX's own code, and of the same function here. Two graphs of about a million edges each: one
with hubs, which are nodes with very many edges, as among people and web pages (R-MAT, 131,072 nodes), and one like a
road map (a grid of 490,000 places). The weights are whole numbers from 1 to 100. "Here" starts from a `ga.Graph`:

| Function                                | Hubs: NetworkX | Hubs: here | Roads: NetworkX | Roads: here |
| --------------------------------------- | -------------- | ---------- | --------------- | ----------- |
| `nx.pagerank`                           | 0.48           | 0.0095     | 0.46            | 0.020       |
| `nx.connected_components`               | 0.096          | 0.014      | 0.10            | 0.017       |
| `nx.single_source_dijkstra_path_length` | 0.48           | 0.020      | 0.49            | 0.073       |
| `nx.minimum_spanning_edges`             | 0.92           | 0.039      | 1.2             | 0.11        |
| `nx.core_number`                        | 2.3            | 0.028      | 0.48            | 0.043       |
| `nx.clustering`                         | 46             | 0.11       | 1.2             | 0.023       |
| `nx.square_clustering`                  | Over 60        | 3.4        | 1.1             | 0.040       |
| `nx.betweenness_centrality` with `k=16` | 3.9            | 0.072      | 10              | 0.53        |

**The conversion is not in these times.** You can [make a `ga.Graph` without NetworkX](make-a-graph.md), as from a
table. If you have an `nx.Graph`, the first call converts it. That takes 0.1 to 0.25 seconds for these two graphs, and
the copy is kept for later calls. With the conversion, a first PageRank or Dijkstra takes about half as long as in
NetworkX. Of the functions in the table, only `nx.connected_components` is then no faster.

**On this road map NetworkX's betweenness is NaN for nearly every node,** and so is igraph's. It has [more shortest paths
than a float can hold](differences.md#very-many-shortest-paths). Here the values are right.

**These are large graphs.** With a thousand edges, two of three functions are faster in NetworkX, counting the
conversion. Those that search from every node, such as closeness, gain even there. With a hundred thousand edges, three
of five are faster here, counting the conversion.

The times are medians of up to five calls on a quiet machine, an Apple M5 Pro, in December 2026, with four threads and
NetworkX 3.7. Making the graph is in neither. A second call on the same graph saved less than a fifth, but a third to
a half in `nx.connected_components`. [The JIT](#the-jit) was on, which made a difference only for PageRank.

Other libraries can be faster still. Next to the times here, igraph took less than half for core numbers. On the road
map it took about half for connected components. There SciPy took two fifths for these, two thirds for Dijkstra, and a
third for a breadth-first search, which is not in the table. If you have one such question about one graph, you may be
better off there. This package is for you if you want NetworkX's functions and names, or have many questions about one
graph.

## Skip the conversion

Turning an `nx.Graph` into a matrix walks every edge in Python, and that can take longer than a quick algorithm.
[Make a GraphBLAS graph](make-a-graph.md) from your data, or convert once and keep the result:

```pycon
>>> import networkx as nx
>>> import graphblas_algorithms as ga
>>> G = ga.Graph.from_networkx(nx.karate_club_graph())
>>> triangles = nx.triangles(G)
>>> clustering = nx.clustering(G)
```

## Threads

SuiteSparse:GraphBLAS uses all the threads OpenMP gives it, and fewer for small work. To limit it, set
`OMP_NUM_THREADS` before Python starts, or change it as you go:

```pycon
>>> import graphblas as gb
>>> threads = gb.ss.config["nthreads"]
>>> gb.ss.config["nthreads"] = 4
>>> gb.ss.config["nthreads"] = threads
```

Threads of Python may share a graph and call algorithms on it at the same time. [A graph in a
service](service.md#threads) says what else is safe, what it gains, and what to do with several processes.

## The JIT

SuiteSparse:GraphBLAS ships with fast kernels for common operations and data types. For the rest it can compile one with
your C compiler, or run a generic kernel, which is slower. We timed twelve functions on the two graphs
[above](#what-will-i-gain), and eleven took as long without compiling, to within a few percent. PageRank took 1.2 times
as long with hubs, and 1.1 times on the road map. With python-graphblas, SuiteSparse:GraphBLAS compiles nothing for
built-in types unless you ask:

```python
import graphblas as gb

gb.ss.fix_jit_config()
```

This tries the compiler and returns `True` if it works. If not, nothing is compiled and everything runs as before.

- The first use of a kernel is slow, because it is compiled. Kernels are kept on disk, so later
  runs load them.
- You need a build that can do it. The conda packages can, once a C compiler is there
  (`conda install c-compiler`). The PyPI wheels cannot.
- `GRAPHBLAS_JIT_C_CONTROL=on python my_script.py` does the same without touching the code.
- Setting `gb.ss.config["jit_c_control"] = "on"` does not try the compiler. If it does not work, the first call
  that needs it raises `JitError` or, rarely, returns a wrong result.
- Do not let several processes compile into the same cache at once; that can give wrong results,
  raise `JitError` or hang.
  With multiprocessing, dask or pytest-xdist, leave the JIT off or give each process its own
  `GRAPHBLAS_CACHE_PATH`.

The python-graphblas guide has
[the details](https://python-graphblas.readthedocs.io/en/stable/user_guide/init.html#the-suitesparse-graphblas-jit).

## What a graph remembers

An algorithm often needs something derived from the matrix: its degrees, its upper triangle,
whether it has self-loops. The graph keeps these once computed, so it takes more memory than its matrix, and
a second call on it is often a little faster, and a short search much faster, as said below. Reuse the graph
object to benefit. `G.clear_cache()` frees the memory and keeps the graph.

One of these is a copy of the edges as arrays, for reading them one node at a time. It takes 16 bytes for each entry of
the matrix, which has two for an undirected edge, or 8 without weights. The graph makes it when you read edges as in
NetworkX, with `G[node]` or `G.edges`, and for some searches between two nodes: a shortest path or its length by weight,
A* and all simple paths. With 400,000 edges that took a millisecond, and a path between two near nodes then took less
than a tenth of one.

Another is for a dense graph, such as one made from a table of similarities. PageRank, betweenness, lengths from
many nodes and others make a copy that has only the edges, and are often ten times as fast with it. The copy can
take four times the memory of the matrix: 3.6 GB beside 0.9 GB for 30,000 nodes that are all joined. A directed graph
can keep two.

## Memory and `chunksize`

Some algorithms search from many nodes at once, which is fast and needs memory. Those have a
`chunksize` argument that splits the work. It is a count, or about how much memory to use:

```pycon
>>> centrality = nx.betweenness_centrality(G, chunksize="64 MiB")
>>> centrality = nx.betweenness_centrality(G, chunksize=16)
```

Raise it if you have memory to spare, and lower it if you run out. NetworkX passes `chunksize` on to
this backend; its own functions do not have it. [Algorithms](algorithms.md) shows which functions
take it, and each default.

## Timing it yourself

Use a graph of the size you care about, run the call twice and time the second one. The first also loads or
compiles kernels, and fills in what the graph remembers.
