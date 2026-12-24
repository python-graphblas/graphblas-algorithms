---
title: Write your own graph algorithm with GraphBLAS
description: "When no function answers your question: the matrix of a graph, names and rows, a worked example with a mask, a test, and what a graph keeps for you."
---

# Your own algorithm

This is for a question that no function here answers, if you know some GraphBLAS. If you do not, start with the
[python-graphblas primer](https://python-graphblas.readthedocs.io/en/stable/getting_started/primer.html).

## From names to rows and back

| You want                                                    | Write                                                 |
| ----------------------------------------------------------- | ----------------------------------------------------- |
| The matrix, where `A[i, j]` is the edge from row `i` to `j` | `G.matrix`, which is the graph's own and not a copy   |
| The rows of some nodes, or the names of some rows           | `G.list_to_ids(nodes)`, `G.list_to_keys(rows)`        |
| A Vector of some nodes, or of a value for each              | `G.list_to_vector(nodes)`, `G.dict_to_vector(values)` |
| Your result by name                                         | `G.vector_to_dict(v)`, `G.matrix_to_dicts(C)`         |
| Your result as a graph of the same nodes                    | `G.with_matrix(C)`                                    |
| A graph of a Matrix that you have                           | `ga.DiGraph(A)`, or `ga.Graph(A)` if it is symmetric  |

A `ga.Graph` has each edge in its matrix twice, once in each direction. Every value is 1 if the graph has no weights. Do
not change `G.matrix`: make a new Matrix.

## An example: friends of friends

Whom do my friends know that I do not know yet, and how many of them?

```pycon
>>> import graphblas as gb
>>> import graphblas_algorithms as ga
>>> def friends_of_friends(G, nodes):
...     A = G.matrix
...     rows = G.list_to_ids(nodes)
...     friends = A[rows, :].new()
...     itself = gb.Matrix.from_coo(range(len(rows)), rows, 1, nrows=len(rows), ncols=len(G))
...     known = gb.binary.any(friends | itself).new()
...     return gb.semiring.plus_pair(friends @ A).new(mask=~known.S)
>>> G = ga.Graph.from_edges(["ann", "ann", "bob", "cat", "cat"], ["bob", "cat", "dan", "dan", "eve"])
>>> result = friends_of_friends(G, ["ann", "eve"])
>>> G.vector_to_dict(result[0, :].new())
{'dan': 2, 'eve': 1}
```

- The result has a row for each node that you ask for, so one product answers for many. For 1,000 of 100,000 people with
  a million friendships it took 5 milliseconds.
- `plus_pair` counts, whatever the weights are. `plus_times` would multiply them.
- The mask `~known.S` leaves out the friends one has, and oneself. `.S` goes by which entries are there, not by their
  values.
- In a `ga.DiGraph`, `A` goes along the edges. For the other way, take `A.T`.

## Try it on small graphs

Write the same in plain Python, as slow as you like, and compare the two on small random graphs. These have one-way
edges, edges from a node to itself, nodes without edges, and at first no edges at all:

```pycon
>>> import random
>>> def by_hand(G, node):
...     friends, count = set(G[node]), {}
...     for friend in friends:
...         for far in G[friend]:
...             if far != node and far not in friends:
...                 count[far] = count.get(far, 0) + 1
...     return count
>>> names = "abcdefgh"
>>> for edges in range(30):
...     one, other = random.choices(names, k=edges), random.choices(names, k=edges)
...     for kind in [ga.Graph, ga.DiGraph]:
...         G = kind.from_edges(one, other, nodes=names)
...         result = friends_of_friends(G, names)
...         for row, name in enumerate(names):
...             assert G.vector_to_dict(result[row, :].new()) == by_hand(G, name)
```

## With a loop: breadth-first search

How many steps is each node from one? `front` has the nodes that were reached last:

```pycon
>>> def steps_from(G, node):
...     A = G.matrix
...     front = G.list_to_vector([node])
...     steps = gb.Vector(int, size=len(G))
...     step = 0
...     while front.nvals:
...         steps(front.S) << step
...         front(~steps.S, replace=True) << gb.semiring.any_pair(front @ A)
...         step += 1
...     return steps
>>> G = ga.DiGraph.from_edges(["ann", "bob", "cat", "dan"], ["bob", "cat", "ann", "ann"])
>>> steps = steps_from(G, "ann")
>>> G.vector_to_dict(steps)
{'ann': 0, 'bob': 1, 'cat': 2}
>>> steps.isequal(ga.distance_from(G, ["ann"], weighted=False))
True
```

- **The nodes go on the left.** `front @ A` is a step along the edges, and `A @ front` one against them, which gives
  other numbers in a `ga.DiGraph`, without an error.
- `any_pair` asks only whether there is an edge, so it can stop at the first that it finds. For a sum over the edges, as
  in PageRank, it would be `plus_times`.
- The mask `~steps.S` lets in only nodes that have no number yet. `replace=True` also takes the old ones out of `front`.
  Without it they stay, and the loop never ends.
- `steps(front.S) << step` writes where `front` has an entry, and leaves the rest as it is.

## What a graph keeps for you

A second call gets these for next to nothing, so ask for them as often as you like: `ga.component_labels(G)`,
`ga.number_connected_components(G)`, the degrees in `G.degree`, `ga.overall_reciprocity(G)`, and
`ga.topological_generations(D)` of a graph without circles.

Other results are computed again at each call, such as those of `ga.pagerank`, `ga.triangles`, `ga.core_number` and
`ga.component_labels(D, strong=True)`. The graph keeps only [parts of the work](performance.md#what-a-graph-remembers),
so keep the result yourself.

## Would others want it?

[AGENTS.md](https://github.com/python-graphblas/graphblas-algorithms/blob/main/AGENTS.md) says how a function of the
library is written, for people as well as for coding agents, and what it can build on. [Contributing](contributing.md)
says how to propose it.
