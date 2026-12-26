---
title: One graph in a web service
description: "Hold a graph in memory for many requests in Python: load and warm it, share it between threads, change it while it is read, and turn errors into answers."
---

# A graph in a service

A service holds one graph and answers many requests from it. The numbers here are for a made-up graph of 100,000
accounts and a million follows, on a laptop that did other work too. This is a small one:

```pycon
>>> import threading
>>> import graphblas_algorithms as ga
>>> one = ["ann", "bob", "cat", "dan", "ann"]
>>> other = ["bob", "cat", "ann", "ann", "cat"]
>>> follows = ga.DiGraph.from_edges(one, other)
```

## Change it while it is read

Keep the graph in one object with everything that you computed from it. For a change, make a new object, and let the
name `now` refer to that:

```pycon
>>> class Version:
...     def __init__(self, graph):
...         self.graph = graph
...         self.rank = graph.vector_to_dict(ga.pagerank(graph))
...         list(graph.predecessors("ann"))  # so that no request is the first of its kind
>>> now = Version(follows)
>>> writing = threading.Lock()
>>> def follow(one, other):
...     global now
...     with writing:
...         now = Version(now.graph.with_edges(one, other))
>>> def profile(name):
...     version = now  # the same for the whole answer
...     if name not in version.graph:
...         return None  # and the service answers 404
...     followers = list(version.graph.predecessors(name))
...     return {"followers": followers, "rank": round(version.rank[name], 2)}
>>> follow(["eve"], ["ann"])
>>> profile("ann")
{'followers': ['cat', 'dan', 'eve'], 'rank': 0.39}
```

[`with_edges`](change.md) leaves the old graph as it is, so a request that still reads it gets a whole answer, and never
looks up a new account in old ranks. Adding 100 follows took 3 to 5 ms, and the rest of the new version some 30. Beside
threads that are busy in Python it can take a second or more, unless you [set one number](#threads). If changes come all
the time, collect them and make a version every second or so.

`vector_to_dict` gives Python's numbers, which `json` takes. `json` refuses NumPy's integers and arrays, as `to_dense()`
gives.

## Before the first request

The first call of a kind takes longer. It may import NetworkX, load kernels or [compile](performance.md#the-jit) them,
and work out what the graph [remembers](performance.md#what-a-graph-remembers). Here the first `predecessors` took 80
ms, and later ones less than 0.1. So `Version` calls one of each kind that the service answers, before `now` refers to
it. Six kinds of calls took 0.12 seconds for the first graph.

A [pickle](change.md#save-and-load) of the graph loaded in 0.01 seconds. It does not have what the graph remembers, so a
loaded graph needs these calls too.

## Threads

Threads may share a graph and call algorithms on it at the same time.

- **A Matrix or Vector,** your own or the result of a function in `ga`, is not safe that way until you have called its
  `wait()`, since SuiteSparse:GraphBLAS finishes some work when it is first read.
- **Do not change** a graph's Matrix while another thread uses the graph. Nor change a NetworkX graph while another
  thread converts it: that raises `RuntimeError` in most cases, not in all.
- **`with nx.config(...)`** changes the settings of every thread. Set them once at the start, or pass `backend=`.
- **NumPy on macOS:** conda-forge's OpenBLAS 0.3.31 to 0.3.33 gives wrong numbers, without an error, when several Python
  threads call `np.linalg.inv` or `np.linalg.solve` at once. What runs beside them can go wrong too, such as
  `ga.all_pairs_effective_resistance`. `conda list openblas` shows your version. 0.3.34 repairs this, but not the next
  one. If you cannot upgrade, set `OMP_NUM_THREADS=1` before Python starts (`OPENBLAS_NUM_THREADS=1` does not help),
  then raise `gb.ss.config["nthreads"]` for GraphBLAS.
- **OpenBLAS up to 0.3.34, with two threads or more,** can end the process while a function such as
  `ga.effective_graph_resistance` or `ga.kemeny_constant` inverts a large dense matrix: on macOS from about 12,000 nodes
  with two threads, and 16,000 with three. With one it does not, so set `OMP_NUM_THREADS=1` and then `nthreads`, as
  above.

**Set `sys.setswitchinterval(0.0002)` at the start.** A call gives up Python's lock many times, and to get it back from
a thread that is busy in Python it waits up to this long, by default 5 ms. Beside three such threads, a new version took
1 to 3 seconds and one `ga.personalized_pagerank` took 1. With this setting, each took some 0.1. It costs a little:
calls that are mostly GraphBLAS took about as long as before, and code that is mostly Python 3 to 24% longer.

**What threads gain:** long calls run side by side. With `OMP_NUM_THREADS=1`, eight threads gave 98 answers a second
from `ga.personalized_pagerank`, and one gave 23. With 4, one call took half as long, but eight threads gave 88. Short
calls, and those that go from node to node in Python, such as `G[name]` or a shortest path by weight, gained little or
nothing. For more of these, run more processes.

## Processes

Load the graph in each process, and do not pass it with every task: each task would have to work out again what the
graph remembers. A worker was ready in less than a second and took 270 MB, some 120 of them without a graph.

- **Do not fork after the first call,** as Python before 3.14 does on Linux. With
  [GNU's OpenMP](https://gcc.gnu.org/bugzilla/show_bug.cgi?id=58378), the new process can then wait forever for threads
  that it does not have. Use `multiprocessing.get_context("spawn")`, and gunicorn without `--preload`.
- **Limit the threads of each** with `OMP_NUM_THREADS`, or they compete for the same cores.
- **The JIT:** let [only one process at a time](performance.md#the-jit) compile into a cache.

## What to answer

| What happened                               | The library raises          | NetworkX's functions raise            | Answer                |
| ------------------------------------------- | --------------------------- | ------------------------------------- | --------------------- |
| No node has this name                       | `KeyError`                  | `nx.NodeNotFound`, `nx.NetworkXError` | 404                   |
| There is no path                            | `ga.exceptions.NoPath`      | `nx.NetworkXNoPath`                   | 404, or an empty path |
| An argument is of a wrong type or value     | `TypeError`, `ValueError`   | Mostly the same                       | 400                   |
| There is no answer, or it does not converge | Others from `ga.exceptions` | Others from `nx.exception`            | 500, and look into it |

`except nx.NetworkXNoPath` does not catch the library's `NoPath`. All in `ga.exceptions` are a
`GraphBlasAlgorithmException`.

Ask `name in graph` first, as `profile` does. A graph's own methods answer an unknown name as NetworkX does:
`graph.predecessors("nobody")` raises `nx.NetworkXError`, and `graph.in_degree("nobody")` is no error, but an empty
answer. A name from a URL is text, and `"7"` is not the node 7.

**A call cannot be stopped from another thread,** and `future.cancel()` does nothing once it runs. Run what may take
[long](how-long.md) in a process, which `terminate()` ends at once.

**[NetworkX's log](networkx.md#every-call)** shows the calls of its functions. The library's own log nothing.

Another question? See [What do you want to know?](library.md#what-do-you-want-to-know)
