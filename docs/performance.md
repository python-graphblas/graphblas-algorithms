---
title: "Performance: conversion, threads and the JIT"
description: "What decides how fast a graph algorithm runs: the conversion from NetworkX, the number of threads, compiled kernels, what a graph remembers, and memory."
---

# Performance

How fast a call is depends most on whether a graph is converted first, and on how many threads run. For some
functions it also matters what the graph already remembers, and whether SuiteSparse may compile kernels.

## What will I gain?

Seconds for a call of NetworkX's own code, and of the same function here. Two graphs of about a million edges each: one
with hubs, which are nodes with very many edges, as among people and web pages (R-MAT, 131,072 nodes), and one like a
road map (a grid of 490,000 places). The weights are whole numbers from 1 to 100.

**"Here" starts from a `ga.Graph`,** which you can [make without NetworkX](networkx.md#without-a-networkx-graph), as from
a table. If you have an `nx.Graph`, the first call converts it. That takes 0.1 to 0.25 seconds for these two graphs, and
the copy is kept for later calls. With the conversion, a first PageRank or Dijkstra takes about half as long as in
NetworkX. Of the functions in the table, only `nx.connected_components` is then no faster.

**These are large graphs.** With a thousand edges, two of three functions are faster in NetworkX, counting the
conversion. Those that search from every node, such as closeness, gain even there. With a hundred thousand edges, three
of five are faster here, counting the conversion.

| Function                                | Hubs: NetworkX | Hubs: here | Roads: NetworkX | Roads: here |
| --------------------------------------- | -------------- | ---------- | --------------- | ----------- |
| `nx.pagerank`                           | 0.48           | 0.0096     | 0.46            | 0.021       |
| `nx.connected_components`               | 0.10           | 0.014      | 0.10            | 0.030       |
| `nx.single_source_dijkstra_path_length` | 0.49           | 0.020      | 0.64            | 0.073       |
| `nx.minimum_spanning_edges`             | 0.96           | 0.16       | 1.2             | 0.23        |
| `nx.core_number`                        | 2.4            | 0.059      | 0.48            | 0.091       |
| `nx.clustering`                         | 47             | 0.29       | 1.2             | 0.021       |
| `nx.square_clustering`                  | Over 60        | 3.4        | 1.1             | 0.041       |
| `nx.betweenness_centrality` with `k=16` | 4.2            | 0.077      | 11              | 0.54        |

They are medians of up to five calls on a quiet machine, an Apple M5 Pro, in December 2026, with four threads and
NetworkX 3.7. Making the graph is in neither. A second call on the same graph saved a sixth at most.
[The JIT](#the-jit) was on, but you get nearly the same times without it. Only PageRank then took longer: 1.7 times as
long with hubs, and 1.1 times on the road map.

Other libraries can be faster still. Next to the times here, igraph took less than a quarter for core numbers, and two
fifths for clustering with hubs. On the road map, SciPy took a quarter for connected components, and a fifth for a
breadth-first search, which is not in the table. If you have one such question about one graph, you may be better off
there. This package is for you if you want NetworkX's functions and names, or have many questions about one graph.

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

Threads may share a graph and call algorithms on it at the same time. A Matrix or Vector, whether your own or
the result of a function in `ga`, is not safe that way until you have called its `wait()`, since SuiteSparse
finishes some work when it is first read. Do not change a graph's Matrix while another thread uses the graph.
Nor change a NetworkX graph while another thread converts it: that raises RuntimeError in most cases, not in all.
`with nx.config(...)` changes the settings of every thread, so set them once at the start, or pass `backend=`.

If you run several processes at once, limit each one. Otherwise they compete for the same cores.

On macOS, conda-forge's OpenBLAS 0.3.31 to 0.3.33 gives wrong numbers, without an error, when several
Python threads call `np.linalg.inv` or `np.linalg.solve` at once. Dense algebra that runs beside them can go
wrong too, such as `ga.all_pairs_effective_resistance` and `ga.current_flow_closeness_centrality`.
`conda list openblas` shows your version; 0.3.34 is right. If you cannot upgrade, set `OMP_NUM_THREADS=1`
before Python starts (`OPENBLAS_NUM_THREADS=1` does not help), then raise `gb.ss.config["nthreads"]` for
GraphBLAS.

## The JIT

SuiteSparse ships with fast kernels for common operations and data types. For the rest it can compile one with your C
compiler, or run a generic kernel, which is slower. We timed twelve functions on the two graphs
[above](#what-will-i-gain), and nine took as long without compiling, to within a few percent. Breadth-first search
took up to 1.1 times as long, PageRank 1.7 and eigenvector centrality 1.8. SuiteSparse does not compile unless you
ask:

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
  that needs it raises `JitError`.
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

One of these is a copy of the edges as arrays, for reading them one node at a time. It takes 16 bytes
for each entry of the matrix, which has two for an undirected edge, or 8 without weights. The graph
makes it when you read edges as in NetworkX, with `G[node]` or `G.edges`, and for some searches between
two nodes: a shortest path or its length by weight, A* and all simple paths. With 400,000 edges that took 0.2
seconds, and a path between two near nodes then took less than a millisecond.

Another is for a dense graph, such as one made from a table of similarities. Its matrix is stored with a
place for every pair of nodes, which is slow to multiply by. So PageRank, betweenness, lengths from many
nodes and others make a copy that has only the edges, and are often ten times as fast with it. A copy takes 4
bytes for each entry, or 12 with weights. Without weights that is up to four times as much as the matrix: 3.6
GB beside 0.9 GB for 30,000 nodes that are all joined. A directed graph can keep two copies, one for each
direction of its edges, and so can an undirected one with self-loops, one of them without the loops. If a
graph has weights, calls that do not read them can add copies without weights.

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

## What a call costs

Most functions are quick: two thirds of the library's took less than a second on each of three graphs with 400,000 to
a million edges. Here are seconds for those used most, with four threads on a busy machine, so read them as a rough
guide. The road map is a grid of 250,000 places. The people are as many, with 2.5 million links, and a few of them
have very many. Only the paths use weights, and where it says so:

| Function                                                   | Road map                    | People |
| ---------------------------------------------------------- | --------------------------- | ------ |
| `ga.shortest_path`                                         | 0.04                        | 0.2    |
| The same with `weighted=False`                             | 0.05                        | 0.002  |
| `ga.distance_from` one place, to all                       | 0.04                        | 0.1    |
| `ga.distances` from 20 places                              | 0.8                         | 1.6    |
| `ga.pagerank`, `ga.component_labels`                       | 0.03                        | 0.03   |
| `ga.core_number`, `ga.clustering`                          | 0.07                        | 0.4    |
| `ga.approximate_harmonic_centrality`                       | 6                           | 0.5    |
| `ga.k_truss(G, 4)`                                         | 0.01                        | 1.2    |
| `ga.local_cluster` around one node                         | 0.01                        | 0.003  |
| `ga.label_propagation`                                     | 0.3                         | 2      |
| `ga.eigenvector_centrality`, `ga.hits`                     | No answer after 1,000 steps | 3      |
| `ga.betweenness_centrality` with 100 nodes as `sources`    | 3                           | 4      |
| The same with weights, or `ga.edge_betweenness_centrality` | 26                          | 35     |

- **From every node.** With 10,000 people and 100,000 links, `ga.closeness_centrality` and `ga.harmonic_centrality` took
  half a second, and `ga.betweenness_centrality` 6. With weights that was 10 to 15 seconds, and 70, so say
  `weighted=False` if steps will do. A graph ten times as large takes about a hundred times as long.
- **Ends of a path.** `targets` in `ga.distances` saves memory. It saves time only where they are near the
  starts.
- **Flows.** `ga.maximum_flow` between two nodes of a graph with a million edges took 0.2 seconds if the edges are
  random, and 3 in a road-like grid. From one side of a grid to the other, 360,000 edges took 20 seconds.
- **The weakest place.** With 100,000 nodes and a million random edges, `ga.edge_connectivity` of the whole graph took
  3 seconds and `ga.node_connectivity` 14. Between two nodes, both took less than half a second. By nodes, a dense
  graph takes longer: 10 seconds for 1,000 nodes with 100 neighbors each.
- **Every path.** `ga.all_simple_paths` can go on forever: 12 places that are all linked have 10 million paths between
  any two. Give it a `cutoff`, the most edges a path may have.
- **Others that take long.** On the three graphs with up to a million edges, `ga.rewire` and `ga.local_efficiency` took
  up to half a minute, and `ga.cycle_basis` up to 13 seconds.
- **When to stop.** `ga.pagerank`, `ga.hits`, `ga.eigenvector_centrality` and `ga.katz_centrality` stop when a step
  changes the values by less than `tol` times their sum, so `tol` means the same for a graph of any size. NetworkX
  multiplies `tol` by the number of nodes for all but `hits`, so on a large graph it stops sooner, with less accurate
  values. `tol=None` takes exactly `max_iter` steps.

## Functions for small graphs

Some functions search from every node, or have a number for every pair of nodes. That is fine for a few thousand nodes.
In a large graph, ask for less, or for an estimate. Here `some` is a random sample of the nodes, such as
`random.sample(list(G), 100)`:

- **`ga.closeness_centrality`, `ga.harmonic_centrality`.** For some nodes, `ga.closeness_centrality(G, nodes=some)` or
  `ga.harmonic_centrality(G, nodes=some)`. `ga.approximate_harmonic_centrality(G)` estimates the harmonic one of all.
- **`ga.betweenness_centrality`, `ga.edge_betweenness_centrality`.** An estimate is
  `ga.betweenness_centrality(G, sources=some)`, multiplied by `len(G) / len(some)`, and the same for edges. It is right
  on average, but rough for a single node.
- **`ga.diameter`, `ga.radius`, `ga.center`, `ga.periphery`.** Try them if the graph is undirected: on a road-like grid
  of half a million places they took 7 to 30 seconds. If it is directed, or its nodes are much alike, as in a random
  graph, they search from every node. `ga.approximate_diameter(G)` is quick, never too high, and at least half of the
  diameter.
- **`ga.eccentricity`.** For some nodes, `ga.eccentricity(G, nodes=some)`.
- **`ga.average_shortest_path_length`, `ga.wiener_index`.** If every node can reach every other, an estimate of the
  first is `ga.distances(G, some).reduce_scalar("mean").value`. The second is that times
  `len(G) * (len(G) - 1) / 2`, without the `/ 2` if the graph is directed.
- **`ga.global_efficiency`, `ga.harmonic_diameter`.** An estimate of the first is
  `ga.approximate_harmonic_centrality(G).centrality.reduce("mean").value / (len(G) - 1)`. The second is 1 divided by it.
- **`ga.distances`, `ga.all_pairs_shortest_path`, `ga.all_pairs_lengths_and_paths`,
  `ga.floyd_warshall_predecessor_and_distance`.** Ask for what you need: `ga.distances(G, some)`,
  `ga.distance_from(G, [node])`, `ga.lengths_and_paths(G, [node])` or `ga.shortest_path(G, start, end)`.
- **`ga.all_pairs_effective_resistance`.** For one pair, `ga.effective_resistance(G, start, end)`.
- **`ga.transitive_closure`.** `ga.descendants(G, node)` or `ga.has_path(G, start, end)`.
- **`ga.lowest_common_ancestors`.** For some pairs, `ga.lowest_common_ancestors(G, starts, ends)`, with two lists.
- **`ga.simrank_similarity`.** `ga.node_similarity(G, nodes=some, top_k=10)` is another measure, which compares only
  neighbors.

There is no such way around for `ga.load_centrality`, `ga.closeness_vitality`, `ga.global_reaching_centrality`,
`ga.hyper_wiener_index`, `ga.gutman_index`, `ga.schultz_index`, `ga.number_of_spanning_trees`, `ga.complement`,
`ga.modularity_matrix`, `ga.google_matrix`, the spectra, such as `ga.laplacian_spectrum`, and centrality by current
flow, such as `ga.current_flow_betweenness_centrality`. `ga.number_of_walks` is quick only for a few steps.

## Timing it yourself

Run the call twice and time the second one. The first includes compiling kernels and filling in what
the graph remembers. Then compare with NetworkX on a graph of the size you care about: on a graph
with a few dozen nodes NetworkX often wins. If you have many of those, [put them in
one](#many-small-graphs-put-them-in-one).
