---
title: Maximum flow and minimum cut in Python
description: "How much gets through a network of pipes, roads or cables, what holds it back, and how many links must fail before two nodes are cut off."
---

# Flows and cuts

How much water gets from the spring to the town, and what holds it back? Here are some pipes, with the liters per
second each can carry, its capacity. Water runs one way in a `ga.DiGraph`, and either way in a `ga.Graph`.

```pycon
>>> import graphblas as gb
>>> import graphblas_algorithms as ga
>>> import numpy as np
>>> start = ["spring", "spring", "mill", "mill", "farm"]
>>> end = ["mill", "farm", "farm", "town", "town"]
>>> pipes = ga.DiGraph.from_edges(start, end, [9, 4, 3, 5, 9])
```

| What do you want to know?                                      | Call                                                                           |
| -------------------------------------------------------------- | ------------------------------------------------------------------------------ |
| How much gets from one node to another, and along which edges  | `ga.maximum_flow(pipes, "spring", "town")`                                     |
| Which edges hold it back, or cut the two apart at least cost   | `ga.minimum_cut(pipes, "spring", "town")`                                      |
| How many edges or nodes must fail before two nodes are cut off | `ga.edge_connectivity(G, "ann", "dan")`, `ga.node_connectivity`                |
| How many must fail before any node is cut off from another     | `ga.edge_connectivity(G)`, `ga.node_connectivity(G)`                           |
| Where a network falls in two at least cost                     | `ga.global_minimum_cut(G)`, for a `ga.Graph`                                   |
| Which single edges (bridges) or nodes cut others off if lost   | `G.matrix_to_dicts(ga.bridges(G))`, `ga.articulation_points`, for a `ga.Graph` |
| How much crosses a border that you know                        | `ga.cut_size(pipes, inside, weighted=True)`                                    |

Here `inside` is the set of nodes on one side, such as `pipes.list_to_vector(["spring", "mill"])`. In a `ga.DiGraph`,
`ga.cut_size` adds up what crosses in both directions. For what leaves `inside` only, use
`ga.edge_boundary(pipes, inside, weighted=True).reduce_scalar().get()`.

## How much gets through

```pycon
>>> value, flow = ga.maximum_flow(pipes, "spring", "town")
>>> value
12
>>> for one, other, liters in zip(*ga.DiGraph(flow, id_to_key=list(pipes)).to_edges()):
...     print(one, other, liters)
spring mill 8
spring farm 4
mill farm 3
mill town 5
farm town 7
```

For pipes side by side, which are two rows with the same ends, say `dup_op="plus"` to `from_edges`. Otherwise
two of 9 count as one of 9. In a `ga.Graph`, list each pipe from one end only, or that adds it up twice. A pipe whose
capacity is NaN carries nothing.

## What holds it back

`ga.minimum_cut` splits the nodes in two, and gives those on the side of the spring. The pipes from there to the
other side are full. For more water at least one of them must be wider, and closing them all cuts the town off:

```pycon
>>> value, side = ga.minimum_cut(pipes, "spring", "town")
>>> sorted(pipes.vector_to_set(side))
['mill', 'spring']
>>> cut = ga.edge_boundary(pipes, side, weighted=True)
>>> pipes.matrix_to_dicts(cut)
{'spring': {'farm': 4}, 'mill': {'farm': 3, 'town': 5}}
```

Several cuts can be as small, and then each of them needs a wider pipe. You get the one nearest to the town. For the
one nearest to the spring, as the nodes on the side of the town, ask
`ga.minimum_cut(pipes.reverse(), "town", "spring")`, or `ga.minimum_cut(pipes, "town", "spring")` in a `ga.Graph`. If
the two cuts differ, start with a pipe that is in both.

## From several springs, or to several towns

Add a node that feeds all the springs, or one that all the towns lead to. `np.inf` is a pipe without a limit:

```pycon
>>> start = ["rain", "rain", "well"]
>>> end = ["spring", "well", "farm"]
>>> more = pipes.with_edges(start, end, [np.inf, np.inf, 5])
>>> ga.maximum_flow(more, "rain", "town").value
14
```

## How many links must fail

`ga.edge_connectivity` is the fewest links that must fail before one node is cut off from another. There are as
many ways between the two that share no link. Weights do not count here, as they do in `ga.global_minimum_cut`.

```pycon
>>> cables = ga.Graph.from_edges(["ann", "ann", "bob", "cat", "cat"], ["bob", "cat", "cat", "dan", "eve"])
>>> ga.edge_connectivity(cables, "ann", "dan")
1
>>> ga.edge_connectivity(cables, "ann", "cat")
2
>>> sorted(ga.edge_disjoint_paths(cables, "ann", "cat"))
[['ann', 'bob', 'cat'], ['ann', 'cat']]
```

`ga.node_connectivity` and `ga.node_disjoint_paths` ask the same about the nodes in between. Without the two names,
these look for the weakest place in the whole graph. `ga.minimum_edge_cut` and `ga.minimum_node_cut` say where it is:

```pycon
>>> ga.node_connectivity(cables)
1
>>> cables.vector_to_set(ga.minimum_node_cut(cables))
{'cat'}
```

## Fractions

A capacity must be a whole number, or `np.inf` for no limit. For liters like 2.5, multiply all of them first, and
divide the answer by as much:

```pycon
>>> fine = pipes.with_matrix(gb.unary.round(1000 * pipes.matrix))
>>> ga.maximum_flow(fine, "spring", "town").value / 1000
12.0
```

## In a large graph

The time grows with the amount of flow and the length of its paths, more than with the size of the graph.
[How long does it take?](how-long.md) has times.

Another question? See [What do you want to know?](library.md#what-do-you-want-to-know)
