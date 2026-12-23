---
title: Shortest paths and distances in Python
description: "Find a route, the distances from one place or from many, the nearest of several depots, and what to do when a greater weight means closer."
---

# Routes and distances

How do I get from here to there, how far is it, and which of these places is nearest? Here are some roads, with the
minutes each takes. If some of yours go one way, see [One-way roads](#one-way-roads) first.

```pycon
>>> import graphblas_algorithms as ga
>>> import numpy as np
>>> import pandas as pd
>>> start = ["home", "home", "park", "shop", "park", "lake"]
>>> end = ["shop", "park", "shop", "lake", "lake", "pier"]
>>> places = ["home", "park", "shop", "lake", "pier", "isle"]
>>> roads = ga.Graph.from_edges(start, end, [4, 1, 2, 5, 9, 3], nodes=places)
```

| What do you want to know?                                           | Call                                                                 |
| ------------------------------------------------------------------- | -------------------------------------------------------------------- |
| The quickest way from one place to another                          | `ga.shortest_path(roads, "home", "lake")`                            |
| Only how long it takes                                              | `ga.shortest_path_length(roads, "home", "lake")`                     |
| Every way that is as quick                                          | `ga.all_shortest_paths(roads, "home", "lake")`                       |
| How far every place is from one                                     | `ga.distance_from(roads, ["home"])`                                  |
| Everywhere within 10 minutes                                        | `ga.distance_from(roads, ["home"], cutoff=10)`                       |
| Everywhere within 3 steps                                           | `ga.distance_from(roads, ["home"], weighted=False, cutoff=3)`        |
| The same for the way back, on roads that go one way                 | `ga.distance_to(roads, ["home"])`                                    |
| A table of distances, from some places to others                    | `ga.distances(roads, sources, targets)`                              |
| Which of several places is the nearest, for every place             | `ga.nearest_source(roads, ["home", "lake"])`                         |
| The longest of all shortest ways, in a graph of one piece           | `ga.diameter`, or `ga.approximate_diameter`                          |
| [What hurts most if it is closed](#what-hurts-most-if-it-is-closed) | `ga.distance_from` on `roads.without_edges(...)`                     |
| Whether there is a way at all, or where one can get to              | `ga.has_path`, `ga.descendants`                                      |
| Which roads cut others off if closed (bridges), and which places    | `roads.matrix_to_dicts(ga.bridges(roads))`, `ga.articulation_points` |
| Every way that visits no place twice                                | `ga.all_simple_paths(roads, "home", ["lake"])`                       |

All but the last three rows take `weighted=False`, to count roads instead of minutes, as on an
unweighted graph.

## From one place to another

```pycon
>>> ga.shortest_path(roads, "home", "lake")
['home', 'park', 'shop', 'lake']
>>> ga.shortest_path_length(roads, "home", "lake")
8
```

If there is no way, as from home to the isle, both raise `ga.exceptions.NoPath`. A name that is not in the graph
raises a `KeyError`.

If you can estimate how far a place is from the end, as on a map, give that as a function,
`heuristic=lambda place, end: ...`. The search then goes toward the end first. The path is still a shortest one if no
estimate is more than the real length.

## From one place to all, or from several to several

Starts go in a list, also if there is only one. A place that is not in the result cannot be reached:

```pycon
>>> roads.vector_to_dict(ga.distance_from(roads, ["home"]))
{'home': 0, 'park': 1, 'shop': 3, 'lake': 8, 'pier': 11}
```

Between several, the result is a matrix with a row for each start and a column for each end, in the order of your
lists. With pandas it becomes a table with names:

```pycon
>>> sources, targets = ["home", "lake"], ["shop", "park", "isle"]
>>> lengths = ga.distances(roads, sources, targets)
>>> pd.DataFrame(lengths.to_dense(np.inf, float), index=sources, columns=targets)
      shop  park  isle
home   3.0   1.0   inf
lake   5.0   7.0   inf
```

## From the nearest of several places

Which depot is nearest to each place, and how far is it?

```pycon
>>> distance, depot = ga.nearest_source(roads, ["home", "lake"])
>>> roads.vector_to_dict(distance)
{'home': 0, 'park': 1, 'shop': 3, 'lake': 0, 'pier': 3}
>>> roads.vector_to_dict(depot, values_are_keys=True)
{'home': 'home', 'park': 'home', 'shop': 'home', 'lake': 'lake', 'pier': 'lake'}
```

## What hurts most if it is closed

Close one road at a time, and compare how far everything is from home. The places that are cut off are not in the
result, so count them apart:

```pycon
>>> before = pd.Series(roads.vector_to_dict(ga.distance_from(roads, ["home"])))
>>> for one, other, _ in zip(*roads.to_edges()):
...     closed = roads.without_edges([one], [other])
...     after = pd.Series(closed.vector_to_dict(ga.distance_from(closed, ["home"])))
...     more, lost = (after - before).sum(), len(before) - len(after)
...     print(f"{one}-{other}: {more:.0f} minutes more, {lost} cut off")
home-park: 8 minutes more, 0 cut off
home-shop: 0 minutes more, 0 cut off
park-shop: 3 minutes more, 0 cut off
park-lake: 0 minutes more, 0 cut off
shop-lake: 4 minutes more, 0 cut off
lake-pier: 0 minutes more, 1 cut off
```

In a `ga.DiGraph`, close both directions: `without_edges([one, other], [other, one])`. The loop then comes to each
two-way road twice.

On a large map, try only the roads that cut others off, `ga.bridges(roads)`, and the busiest.
`ga.edge_betweenness_centrality(roads, sources=some)` says how many shortest paths go along each road, from a random
sample such as `some = random.sample(list(roads), 100)`.

## One-way roads

A `ga.DiGraph` has a road only in the direction you give. So give each two-way road twice, or you get detours
without an error. Drop the rows without a time first, with `table.dropna()`, or they are roads of NaN minutes:

```pycon
>>> table = pd.DataFrame(
...     {
...         "from": ["home", "shop", "park"],
...         "to": ["shop", "park", "home"],
...         "minutes": [1, 2, 1],
...         "oneway": ["yes", "no", "no"],
...     }
... )
>>> back = table[table["oneway"] == "no"].rename(columns={"from": "to", "to": "from"})
>>> both = pd.concat([table, back])
>>> town = ga.DiGraph.from_edges(both["from"], both["to"], both["minutes"])
>>> ga.shortest_path(town, "home", "shop"), ga.shortest_path(town, "shop", "home")
(['home', 'shop'], ['shop', 'park', 'home'])
```

## Lengths or strengths

Everything along paths that takes `weighted=` reads the weights as lengths: shortest paths and distances,
`ga.diameter`, `ga.closeness_centrality`, `ga.betweenness_centrality` and others. Say `weighted=False` to
count edges. `ga.bfs` and `ga.efficiency`, among others, do not take it and count edges.

For trade, messages or correlations, a greater weight means closer. Then the answer is wrong, without an error,
unless you turn strengths into lengths. Here is what each country sells to another. The first path takes the two
smallest sales, because they are the shortest:

```pycon
>>> seller = ["us", "cn", "us", "de"]
>>> buyer = ["cn", "us", "de", "cn"]
>>> trade = ga.DiGraph.from_edges(seller, buyer, [100, 400, 20, 50])
>>> ga.shortest_path(trade, "us", "cn")
['us', 'de', 'cn']
>>> lengths = trade.with_matrix(1 / trade.matrix)
>>> ga.shortest_path(lengths, "us", "cn")
['us', 'cn']
```

The strengths must be above 0, because 0 would become an edge of infinite length, and a negative one a negative
length. `trade.matrix.select(">", 0)` has only those. For correlations, people use `1 / abs(r)`, where a weak link is very
long, as well as [`1 - abs(r)`](correlations.md#a-tree-and-distances), where it is at most 1. The answers differ, so say
which you took.

Keep both graphs, and use `lengths` only for what goes along paths. `ga.pagerank`, `ga.label_propagation`,
`ga.maximum_spanning_forest` and `ga.strongest_neighbors` want the strengths, and would read `lengths` backward.
`ga.effective_resistance` takes `lengths`, or the strengths with `conductance=True`.

## In a circle

Who pays in a circle? This counts the circles of two and of three that each is in. Those who pay themselves would count
too, so leave that out first:

```pycon
>>> import graphblas as gb
>>> payer = ["ann", "bob", "cat", "dan", "eve", "ann"]
>>> payee = ["bob", "ann", "dan", "eve", "cat", "cat"]
>>> pay = ga.DiGraph.from_edges(payer, payee).without_self_loops()
>>> A, back = pay.matrix, pay.matrix.T.new()
>>> pay.vector_to_dict(gb.binary.pair(A & back).new().reduce_rowwise())
{'ann': 1, 'bob': 1}
>>> pay.vector_to_dict(gb.semiring.plus_pair(A @ A).new(mask=back.S).reduce_rowwise())
{'cat': 1, 'dan': 1, 'eve': 1}
```

`ga.find_cycle(pay)` gives one circle of any length. `ga.strongly_connected_components(pay)` puts all together who are
linked by circles, which in a large table can be nearly everybody.

## In a large graph

Each start is a search of its own, and one search finds the distances to all places. So do not ask once for each end,
nor for every pair: 10,000 places have 100 million distances, or 0.8 GB. [How long does it take?](how-long.md)
has times.

Another question? See [What do you want to know?](library.md#what-do-you-want-to-know)
