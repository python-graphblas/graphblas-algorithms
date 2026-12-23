---
title: Shortest paths and distances in Python
description: "Find a route, the distances from one place or from many, the nearest of several depots, and what to do when a greater weight means closer."
---

# Routes and distances

How do I get from here to there, how far is it, and which of these places is nearest? Here are some roads, with the
minutes each takes. For roads that go one way, make a `ga.DiGraph`.

```pycon
>>> import graphblas_algorithms as ga
>>> import numpy as np
>>> start = ["home", "home", "park", "shop", "park"]
>>> end = ["shop", "park", "shop", "lake", "lake"]
>>> places = ["home", "park", "shop", "lake", "isle"]
>>> roads = ga.Graph.from_edges(start, end, [4, 1, 2, 5, 9], nodes=places)
```

| What do you want to know?                               | Call                                                |
| ------------------------------------------------------- | --------------------------------------------------- |
| The quickest way from one place to another              | `ga.shortest_path(roads, "home", "lake")`           |
| Only how long it takes                                  | `ga.shortest_path_length(roads, "home", "lake")`    |
| Every way that is as quick                              | `ga.all_shortest_paths(roads, "home", "lake")`      |
| How far every place is from one                         | `ga.distance_from(roads, ["home"])`                 |
| The same for the way back, on roads that go one way     | `ga.distance_to(roads, ["home"])`                   |
| A table of distances, from some places to others        | `ga.shortest_path_lengths(roads, sources, targets)` |
| Which of several places is the nearest, for every place | `ga.nearest_source(roads, ["home", "lake"])`        |
| How long the longest of all shortest ways is            | `ga.diameter`, or `ga.approximate_diameter`         |
| Whether there is a way at all, or where one can get to  | `ga.has_path`, `ga.descendants`                     |
| Which roads, or places, cut others off if closed        | `ga.bridges`, `ga.articulation_points`              |
| Every way that visits no place twice                    | `ga.all_simple_paths(roads, "home", ["lake"])`      |

All but the last three rows take `weighted=False`, to count roads instead of minutes.

## From one place to another

```pycon
>>> ga.shortest_path(roads, "home", "lake")
['home', 'park', 'shop', 'lake']
>>> ga.shortest_path_length(roads, "home", "lake")
8
```

If there is no way, as from home to the isle, both raise `ga.exceptions.NoPath`. A name that is not in the graph
raises a `KeyError`.

What if a road is closed? Make a graph without it. This takes little time, also if the graph is large:

```pycon
>>> closed = roads.without_edges(["park"], ["shop"])
>>> ga.shortest_path(closed, "home", "lake")
['home', 'shop', 'lake']
```

If you can estimate how far a place is from the end, as on a map, pass that as `heuristic`. The search then goes
toward the end first (A*). The path is still a shortest one if no estimate is more than the real length:

```pycon
>>> at_least = {"home": 6, "park": 5, "shop": 4, "lake": 0}
>>> ga.shortest_path(roads, "home", "lake", heuristic=lambda place, end: at_least[place])
['home', 'park', 'shop', 'lake']
```

## From one place to all, or from several to several

Starts go in a list, also if there is only one. A place that is not in the result cannot be reached:

```pycon
>>> roads.vector_to_dict(ga.distance_from(roads, ["home"]))
{'home': 0, 'park': 1, 'shop': 3, 'lake': 8}
```

Between several, the result is a matrix with a row for each start and a column for each end, in the order of your
lists. With pandas it becomes a table with names:

```pycon
>>> import pandas as pd
>>> sources, targets = ["home", "lake"], ["shop", "park", "isle"]
>>> lengths = ga.shortest_path_lengths(roads, sources, targets)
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
{'home': 0, 'park': 1, 'shop': 3, 'lake': 0}
>>> roads.vector_to_nodemap(depot, values_are_keys=True)
{'home': 'home', 'park': 'home', 'shop': 'home', 'lake': 'lake'}
```

## Lengths or strengths

Everything along paths that takes `weighted=` reads the weights as lengths: shortest paths and distances,
`ga.diameter`, `ga.closeness_centrality`, `ga.betweenness_centrality` and others. Say `weighted=False` to
count edges. `ga.bfs` and `ga.efficiency`, among others, do not take it and count edges.

For trade, messages or correlations, a greater weight means closer. Then the answer is wrong, without an
error, unless you turn strengths into lengths. Here is what each country sells to another. The path takes the
two smallest sales, because they are the shortest:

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

`with_matrix` makes a graph with the same names and another matrix. The strengths must be above 0, because 0
would become an edge of infinite length, and a negative one a negative length. `trade.matrix.select(">", 0)`
has only those. For correlations, `1 - abs(G.matrix)` is another way to make lengths, as in
[From a table of correlations to a network](correlations.md#a-tree-and-distances).

Keep both graphs, and use `lengths` only for what goes along paths. `ga.pagerank`, `ga.label_propagation`,
`ga.maximum_spanning_forest` and `ga.strongest_neighbors` want the strengths, and would read `lengths` backward.
`ga.effective_resistance` takes either: `lengths`, or the strengths with `conductance=True`, but not both.

## What it costs

On a grid of 250,000 places, much like a road map, one route from corner to corner took 0.04 seconds, and one between
places near each other less than a thousandth. The distances from one place to all took 0.04 seconds too, so ask once for
all of them, not once for each end. The [page on performance](performance.md) says more.

- **Each start is a search of its own.** 20 starts took 0.8 seconds. A list of ends saves memory, and saves time only if
  they are near. `ga.nearest_source` takes about as long for many starts as for a few.
- **Do not ask for every pair in a large graph.** 10,000 places have 100 million distances, or 0.8 GB. Give a list of
  starts, or a `cutoff`, which leaves out what is farther.
- **Counting roads can be much faster** in a graph where a few nodes have many edges, such as people and whom they know.
  With 2.5 million edges, one path took 0.002 seconds with `weighted=False`, and 0.2 with weights.
- `ga.all_simple_paths` can have no end: 12 places that are all linked have 10 million paths between any two. Give it a
  `cutoff`, the most edges a path may have.
