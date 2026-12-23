---
title: Communities and components in Python
description: "Find out what belongs together in a graph: separate pieces, communities, tight cores, and how good the groups are, with names and in pandas."
---

# Groups

What belongs together? If you have a table of correlations, start with
[From a table of correlations to a network](correlations.md). Here are two circles of friends with one friendship
between them, and how often they write to each other:

```pycon
>>> import graphblas as gb
>>> import graphblas_algorithms as ga
>>> import pandas as pd
>>> one = ["ann", "ann", "bob", "cat", "dan", "dan", "eve"]
>>> other = ["bob", "cat", "cat", "dan", "eve", "fay", "fay"]
>>> friends = ga.Graph.from_edges(one, other, [3, 2, 4, 1, 2, 5, 3])
```

| What do you want to know?                                           | Call                                                                |
| ------------------------------------------------------------------- | ------------------------------------------------------------------- |
| Is it all one piece? If not, which nodes have any way to each other | `ga.is_connected`, `ga.connected_components`, `ga.component_labels` |
| The same for one-way edges, there and back                          | `ga.strongly_connected_components`                                  |
| Which nodes have many edges among themselves, and few to others     | `ga.label_propagation`                                              |
| Only the [group around one node](#the-group-around-one-node)        | `ga.local_cluster(friends, ["ann"], size=6)`                        |
| How good the groups are                                             | `ga.modularity(friends, labels)`                                    |
| Who is the [hub of each group](#the-hub-of-each-group)              | `friends.subgraph(members)` and its degrees                         |
| How the groups are linked                                           | `ga.contract`                                                       |
| Which nodes have `k` links or more among themselves                 | `ga.k_core(friends, k)`, `ga.core_number`, `ga.k_truss`             |
| Whether my friends know each other                                  | `ga.clustering`, `ga.triangles`                                     |
| The group of each node, if I know that of a few                     | `ga.classify_nodes`                                                 |
| Which nodes are most like one of them                               | `ga.node_similarity`                                                |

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

Here each friendship counts the same. With `weighted=True` it counts as much as its weight. **Do not say so if the
weights differ a lot, as amounts of money do.** Each node then follows its heaviest edge, and the groups fall apart
without a warning: of 2,000 made-up customers in 20 groups, the amounts gave some 500 groups. No weights gave the 20.
So did logarithms with `weighted=True`, where `least` is the least amount:
`friends.with_matrix(gb.unary.log1p(friends.matrix / least))`.

The number is the row of one of the nodes, so `friends.vector_to_dict(labels, values_are_keys=True)` names each
group after a node in it.

Modularity says how good the groups are, and 0 is no better than chance. It counts the weights unless you say
`weighted=False`. Say so if you compare groups, as a few heavy edges can make the pieces look just as good:

```pycon
>>> round(ga.modularity(friends, labels, weighted=False), 2)
0.36
```

If groups stand out little, as in many social networks, one group can take most of the nodes, and the modularity is
near 0. Then try these:

- `ga.label_propagation(friends, seed=0)`, which breaks ties at random. Try a few seeds,
  and keep the groups of the greatest modularity.
- For a [table of correlations](correlations.md#modules), where nearly everything is linked,
  `ga.label_propagation(ga.strongest_neighbors(G, 10), weighted=True)`.
- `nx.community.louvain_communities(friends.to_networkx())`, which is slower.

## The group around one node

`ga.local_cluster` finds it without looking at the rest, so it takes milliseconds in a large graph. Two to four times
the size you expect is a good `size`:

```pycon
>>> members, conductance = ga.local_cluster(friends, ["ann"], size=6)
>>> sorted(friends.vector_to_set(members[0, :]))
['ann', 'bob', 'cat']
>>> round(conductance[0].new().get(), 2)
0.05
```

Always look at the conductance, the share of the group's edges that lead out of it. Near 0 the group stands out, and
above 0.5 it hardly is one. A node without links has no conductance.

## The hub of each group

Who has the most mail within the group?

```pycon
>>> for _, members in group.groupby(group):
...     inside = friends.subgraph(list(members.index))
...     mail = pd.Series(dict(inside.degree(weight="weight")))
...     print(list(members.index), mail.idxmax())
['ann', 'bob', 'cat'] bob
['dan', 'eve', 'fay'] fay
```

## Who links the groups

The participation coefficient of a node is 0 if all its links stay in one group, and near 1 if they go to many groups
alike. Here the matrix of the graph, times one with a row for each node and a column for each group, gives the weight
from each node to each group:

```pycon
>>> member = gb.Matrix.from_coo(range(len(friends)), labels.to_dense(), 1)
>>> to_group = gb.semiring.plus_times(friends.matrix @ member).new()
>>> total = to_group.reduce_rowwise().new()
>>> friends.vector_to_dict(1 - (to_group**2).reduce_rowwise() / total**2)
{'ann': 0.0, 'bob': 0.0, 'cat': 0.244..., 'dan': 0.218..., 'eve': 0.0, 'fay': 0.0}
```

## How the groups are linked

`ga.contract` makes a graph of the groups, with the sum of the weights between two, or inside one:

```pycon
>>> names = list(friends)
>>> between = ga.contract(friends, labels)
>>> for a, b, number in zip(*between.to_edges()):
...     print(names[a], names[b], number)
ann ann 9
ann dan 1
dan dan 10
```

## Separate pieces

`ga.is_connected(friends)` says whether it is all one piece. If not, here is the largest, and a graph of it:

```pycon
>>> G = ga.Graph.from_edges(["ann", "cat", "dan"], ["bob", "dan", "eve"])
>>> largest = max(ga.connected_components(G), key=len)
>>> sorted(largest)
['cat', 'dan', 'eve']
>>> print(G.subgraph(largest))
Graph with 3 nodes and 2 edges
```

`pd.Series(G.vector_to_dict(ga.component_labels(G))).value_counts()` has the sizes of all, and is quicker if there are
many.

## The tight core

In the 2-core, everyone has at least two friends who are in it too:

```pycon
>>> one = ["ann", "ann", "bob", "cat", "dan"]
>>> other = ["bob", "cat", "cat", "dan", "eve"]
>>> G = ga.Graph.from_edges(one, other)
>>> list(ga.k_core(G, 2))
['ann', 'bob', 'cat']
>>> G.vector_to_dict(ga.core_number(G))
{'ann': 2, 'bob': 2, 'cat': 2, 'dan': 1, 'eve': 1}
```

`ga.k_truss` asks for more: each link of its graph is part of `k - 2` triangles.

## Many small graphs: put them in one

A call takes about a tenth of a millisecond or more, however small the graph is. So put many molecules, families or
sentences in one graph, with pairs as names, so that atom 0 of one is not atom 0 of another:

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
0.8 in one graph. This works for components, spanning forests, bridges, triangles and degrees, and not for what
depends on the whole graph, such as `ga.pagerank` or `ga.diameter`.

[How long does it take?](how-long.md) has times for a large graph.

Another question? See [What do you want to know?](library.md#what-do-you-want-to-know)
