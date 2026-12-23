---
title: Communities and components in Python
description: "Find out what belongs together in a graph: separate pieces, communities, tight cores, and how good the groups are, with names and in pandas."
---

# Groups

What belongs together? Here are two circles of friends, and one friendship between them:

```pycon
>>> import graphblas_algorithms as ga
>>> import pandas as pd
>>> one = ["ann", "ann", "bob", "cat", "dan", "dan", "eve"]
>>> other = ["bob", "cat", "cat", "dan", "eve", "fay", "fay"]
>>> friends = ga.Graph.from_edges(one, other)
```

| What do you want to know?                                       | Call                                                    |
| --------------------------------------------------------------- | ------------------------------------------------------- |
| Which nodes have any way to each other                          | `ga.component_labels`, `ga.connected_components`        |
| The same for one-way edges, there and back                      | `ga.strongly_connected_components`                      |
| Which nodes have many edges among themselves, and few to others | `ga.label_propagation`                                  |
| How good the groups are                                         | `ga.modularity`                                         |
| How the groups are linked                                       | `ga.contract`                                           |
| Who is in the thick of it, with `k` links to others who are     | `ga.k_core(friends, k)`, `ga.core_number`, `ga.k_truss` |
| Whether my friends know each other                              | `ga.clustering`, `ga.triangles`                         |
| The group of each node, if I know that of a few                 | `ga.classify_nodes`                                     |
| Which nodes are most like one of them                           | `ga.node_similarity`                                    |

## Groups with many edges inside

The result has a number for each node, the same for all of a group. In pandas, by name:

```pycon
>>> labels = ga.label_propagation(friends, ties="largest")
>>> group = pd.Series(friends.vector_to_dict(labels))
>>> group.to_dict()
{'ann': 0, 'bob': 0, 'cat': 0, 'dan': 3, 'eve': 3, 'fay': 3}
>>> group.index[group == group["ann"]].tolist()
['ann', 'bob', 'cat']
```

The number is the row of one of the nodes, so `friends.vector_to_nodemap(labels, values_are_keys=True)` names each
group after a node in it.

Then look how good the groups are. 0 is no better than chance:

```pycon
>>> round(ga.modularity(friends, labels), 2)
0.36
```

If groups stand out little, as in many social networks, one group can take most of the nodes, and the modularity is
near 0. Then try these:

- `ga.label_propagation(friends, seed=0)`, which chooses at random between groups that are as good. Try a few seeds,
  and keep the groups of the greatest modularity.
- `ga.label_propagation(ga.strongest_neighbors(friends, 10), weighted=True)`, if there are weights and nearly everything is
  linked, as in a [table of correlations](correlations.md#modules).
- `nx.community.louvain_communities(friends.to_networkx())`, which is slower.

If the graph has weights, say `weighted=True` to `ga.label_propagation`. `ga.modularity` counts them unless you say
`weighted=False`.

## How the groups are linked

`ga.contract` makes a graph of the groups. The weight is the number of edges between two, or inside one:

```pycon
>>> names = list(friends)
>>> between = ga.contract(friends, labels)
>>> for a, b, number in zip(*between.to_edges()):
...     print(names[a], names[b], number)
ann ann 3
ann dan 1
dan dan 3
```

## Separate pieces

`ga.component_labels` gives a number for each node too. The nodes of the largest piece, and a graph of them:

```pycon
>>> G = ga.Graph.from_edges(["ann", "cat", "dan"], ["bob", "dan", "eve"])
>>> largest = max(ga.connected_components(G), key=len)
>>> sorted(largest)
['cat', 'dan', 'eve']
>>> print(G.subgraph(largest))
Graph with 3 nodes and 2 edges
```

For how large all the pieces are, count the numbers: `np.unique(ga.component_labels(G).to_dense(), return_counts=True)`.

## The tight core

In the 2-core, everyone has at least two friends who are in it too:

```pycon
>>> G = ga.Graph.from_edges(["ann", "ann", "bob", "cat", "dan"], ["bob", "cat", "cat", "dan", "eve"])
>>> list(ga.k_core(G, 2))
['ann', 'bob', 'cat']
>>> G.vector_to_dict(ga.core_number(G))
{'ann': 2, 'bob': 2, 'cat': 2, 'dan': 1, 'eve': 1}
```

`ga.k_truss` asks for more: each link of its graph is part of `k - 2` triangles.

## What it costs

These took, with 250,000 people and 2.5 million links:

| Function                          | Seconds |
| --------------------------------- | ------- |
| `ga.component_labels`             | 0.02    |
| `ga.core_number`, `ga.clustering` | 0.4     |
| `ga.k_truss(G, 4)`                | 1.2     |
| `ga.label_propagation`            | 2       |

`ga.connected_components` makes a set of names for each piece, which takes longer if there are many. For a large graph
use `ga.component_labels`.
