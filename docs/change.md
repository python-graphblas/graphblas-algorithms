---
title: Change a graph, and save and load it
description: "Add and remove edges and nodes, set new weights, combine both directions, keep the strongest links, and save a graph to a file or share it between processes."
---

# Change and keep a graph

To change a graph, make a new one of it. That takes little time, and names, their order and the data of nodes stay.
Here is what each country sells to another:

```pycon
>>> import graphblas_algorithms as ga
>>> import numpy as np
>>> seller = ["us", "cn", "us", "de"]
>>> buyer = ["cn", "us", "de", "cn"]
>>> trade = ga.DiGraph.from_edges(seller, buyer, [100, 400, 20, 50])
```

| What do you want?                                  | Call                                                                |
| -------------------------------------------------- | ------------------------------------------------------------------- |
| More edges or nodes, or new weights for some edges | `trade.with_edges(source, target, values)`                          |
| New amounts, added to the old ones                 | `trade.with_edges(source, target, values, dup_op="plus")`           |
| Fewer edges, or fewer nodes                        | `trade.without_edges(source, target)`, `trade.without_nodes(nodes)` |
| Only some nodes, and the edges between them        | `trade.subgraph(nodes)`                                             |
| Only the edges with a weight above 30              | `trade.with_matrix(trade.matrix.select(">", 30))`                   |
| Only the strongest edges of each node              | `ga.strongest_neighbors(trade, k)`                                  |
| New weights everywhere                             | `trade.with_matrix(A)`, such as `1 / trade.matrix`                  |
| No edges from a node to itself                     | `trade.without_self_loops()`                                        |
| One edge for both directions                       | `trade.to_undirected(dup_op="plus")`                                |
| Every edge the other way round                     | `trade.reverse()`                                                   |
| All of another graph as well, or what both have    | `ga.compose(G, H)`, `ga.intersection(G, H)`                         |

## Edges and nodes

```pycon
>>> more = trade.with_edges(["de", "us"], ["fr", "cn"], [30, 110])
>>> list(more), more["us"]["cn"]["weight"]
(['us', 'cn', 'de', 'fr'], 110)
>>> more.without_edges(["us"], ["de"]).number_of_edges()
4
>>> list(more.without_nodes(["cn"]))
['us', 'de', 'fr']
```

A new name becomes a node after the others, and an edge that is there gets the new value. For nodes without edges,
give `ga.compose(G, H)` a graph `H` of them, from `from_edges([], [], nodes=names)`.

To add new amounts to the old ones, say `dup_op="plus"`. Without values, that goes on counting, such as the logins of a
night and then those of the morning:

```pycon
>>> added = trade.with_edges(["us", "us"], ["cn", "cn"], [30, 5], dup_op="plus")
>>> added["us"]["cn"]["weight"]
135
>>> users, machines = ["ann", "ann", "bob"], ["pc1", "pc1", "pc1"]
>>> logins = ga.Graph.from_edges(users, machines, dup_op="plus")
>>> logins = logins.with_edges(["ann", "eve"], ["pc1", "pc2"], dup_op="plus")
>>> logins["ann"]["pc1"]["weight"], logins["eve"]["pc2"]["weight"]
(3, 1)
```

In a graph of two million edges, adding or leaving out a few edges takes some milliseconds. Leaving out nodes takes
up to a quarter of a second with 300,000 names, as the other nodes get new rows. The new graph has to find degrees
and the like again, so its first answers take longer.

The old graph stays as it was, and threads that still read it carry on. See [A graph in a service](service.md).

## In a loop

An `nx.Graph` that changes is converted again at every call. So start such a loop from a graph of ours, or from
`ga.Graph.from_networkx(G)`. How large is the largest part after each country leaves?

```pycon
>>> left = more
>>> for country in ["cn", "de"]:
...     left = left.without_nodes([country])
...     print(country, max(len(part) for part in ga.weakly_connected_components(left)))
cn 3
de 1
```

In NetworkX's words, the line that removes one is `left = nx.induced_subgraph(left, set(left) - {country})`.

## Both directions as one edge

As in NetworkX, `to_undirected` keeps one of the two weights. Here it happens to be the greater one. For lengths, keep
the smaller with `dup_op="min"`. Amounts are added up:

```pycon
>>> trade.to_undirected()["us"]["cn"]
{'weight': 400}
>>> trade.to_undirected(dup_op="plus")["us"]["cn"]
{'weight': 500}
```

## The strongest links

If nearly everything is linked, keep the best few of each node, here the greatest sale of each country:

```pycon
>>> best = ga.strongest_neighbors(trade, 1)
>>> best.matrix_to_dicts(best.matrix)
{'us': {'cn': 100}, 'cn': {'us': 400}, 'de': {'cn': 50}}
```

## New weights

For other weights everywhere, `trade.with_matrix(A)` makes a graph of a new matrix. You can also change the values of
`trade.matrix` itself. Then call `trade.clear_cache()`, or you get answers about the old values. Do this only while
nothing else uses the graph: not another thread, and not a generator such as `ga.all_simple_paths` that you have yet
to finish, which would go on with wrong paths and no error. A `ga.Graph` holds each edge twice, so change both
entries. Never resize the matrix: the graph would have no names for the new rows.

## Save and load

`pickle` keeps all of a graph: names, weights, direction and attributes. With 5 million edges that took 0.3
seconds and 81 MB:

```pycon
>>> import io
>>> import pickle
>>> file = io.BytesIO()  # or open("trade.pickle", "wb")
>>> pickle.dump(trade, file)
>>> _ = file.seek(0)
>>> again = pickle.load(file)
```

Only the version of this package that wrote a pickle is sure to read it, and as with any pickle, open only files
that you trust. To keep a graph for years, or to read it in another program, save its arrays:

```pycon
>>> rows, cols, values = trade.matrix.to_coo()
>>> file = io.BytesIO()  # or "trade.npz"
>>> np.savez(file, rows=rows, cols=cols, values=values, nodes=list(trade))
>>> _ = file.seek(0)
>>> saved = np.load(file)
>>> rows, cols, values = saved["rows"], saved["cols"], saved["values"]
>>> again = ga.DiGraph.from_coo(rows, cols, values, id_to_key=saved["nodes"])
```

- The list of nodes keeps their order, and those without edges. NumPy stores names as they are if all are text or
  all are integers. A mix of the two becomes text without a word: use a pickle for that graph.
- The file does not say whether the graph was a `ga.Graph` or a `ga.DiGraph`. Save `directed=trade.is_directed()`
  too, if you may forget.
- If the graph has no weights, leave out the values.
- For a table, such as a parquet file, `trade.to_edges()` has the edges by name. Save the list of nodes too, and
  pass it to `from_edges` as `nodes`.

Another question? See [What do you want to know?](library.md#what-do-you-want-to-know)
