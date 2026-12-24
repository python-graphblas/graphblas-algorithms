---
title: "ga.Graph and ga.DiGraph"
description: Every argument of the ways to make a ga.Graph or ga.DiGraph, what you can read from it, and how to turn results into names.
---

# Graphs

`ga.Graph` is an undirected graph and `ga.DiGraph` a directed one. Both hold an adjacency
`Matrix` and the names of the nodes. [Make a graph](../make-a-graph.md) helps to choose a way to make one, and says
what to look for in real data.

```pycon
>>> import graphblas as gb
>>> import graphblas_algorithms as ga
>>> G = ga.DiGraph.from_coo([0, 1], [1, 2], [0.5, 2.0], id_to_key=["a", "b", "c"])
```

## From arrays of edges

`ga.Graph.from_coo(source, target, values=None, *, n=None, id_to_key=None, dup_op=None)`, and the same
for `ga.DiGraph`, where `source` and `target` are row numbers.

- `values` are the weights of the edges. Without them the graph is unweighted.
- `n` is the number of nodes. Give it, or `id_to_key`, if the last nodes may have no edges.
- `id_to_key` lists the nodes' names in row order. Without it, a node's name is its row number.
- `dup_op` combines the values of an edge that you give more than once: `"min"` keeps the smallest, as for
  lengths, and `"plus"` adds them up, as for amounts. Without it, such an edge is an error, unless its values
  are the same. Everything in `gb.binary` works, by name or as `gb.binary.min`.
- With a `dup_op` and no `values`, each edge that you give counts 1, and the graph has weights: `"plus"` counts how often
  an edge is given. With bools it counts how often it is given as True, which can be 0.

Give `ga.Graph` each edge in one direction, whichever it is; it adds the other.

## From edges between names

`ga.Graph.from_edges(source, target, values=None, *, nodes=None, dup_op=None)`, and the same for
`ga.DiGraph`, where `source` and `target` are names, or ids that are not row numbers. A label that is in both is one
node.

- `nodes` lists every node, in the order of the rows. Without it, the nodes are those that have an edge,
  in the order they first appear.
- `values` and `dup_op` are as for `from_coo`. In all these ways, `weight="miles"` gives the values a name.

```pycon
>>> U = ga.Graph.from_edges(["ann", "bob"], ["bob", "cat"], nodes=["ann", "bob", "cat", "dan"])
>>> U.number_of_nodes(), U.number_of_edges()
(4, 2)
```

## From a table

`ga.Graph.from_dense(table, *, id_to_key=None)`, and the same for `ga.DiGraph`, where `table` has a row and a
column for each node: a pandas `DataFrame`, a NumPy array or a list of lists. `table[i, j]` is the weight of the
edge from `i` to `j`.

- 0, NaN and other missing values mean no edge. To keep edges of weight 0, use `from_coo`.
- The columns of a `DataFrame` name the nodes, and its rows need the same names, in any order. `id_to_key` names
  the nodes of an array.
- What is on the diagonal is a self-loop, such as the 1 of each thing's correlation with itself.
  `G.without_self_loops()` leaves them out.
- For `ga.Graph` the table must be symmetric, up to rounding. If not, the error shows the greatest difference.
- A table of bools only says which edges exist, and the graph is unweighted.

```pycon
>>> trade = ga.DiGraph.from_dense([[0, 5, 2], [1, 0, 0], [0, 3, 0]], id_to_key=["fr", "it", "es"])
>>> source, target, values = trade.to_edges()
>>> list(zip(source, target, values.tolist()))
[('fr', 'it', 5), ('fr', 'es', 2), ('it', 'fr', 1), ('es', 'it', 3)]
```

## From a matrix

`ga.Graph(A, *, id_to_key=None, key_to_id=None, weight=..., assume_symmetric=False)` wraps a square
`Matrix`. `A[i, j]` is the edge from `i` to `j`, whatever its value: a stored 0 is an edge too, and so is
NaN.

- For `ga.Graph` the matrix must be symmetric, or it is an error. The weights of the two directions may
  differ by rounding. The check takes about as long as transposing the matrix; `assume_symmetric=True`
  skips it, and then a matrix that is not symmetric gives wrong answers.
- `key_to_id`, a dictionary from each name to its row, is another way to give the names.
- `weight` says what the values are. By default they are the weights, under the name `"weight"` for
  NetworkX calls, unless they are bools: a bool matrix only says which edges exist. Any other name
  works too. With `weight=None` the graph is unweighted: each edge counts 1, whatever its value.

If `A` holds weights, the graph holds `A` itself, not a copy. An unweighted graph holds the integer 1 for
each edge, usually in a matrix of its own, so do not count on a later change to `A` reaching it.

## From NetworkX

`ga.Graph.from_networkx(G, weight="weight", dtype=None, node_attrs=True, *, default=1, dup_op=None)` converts a
NetworkX graph.

- `weight` is the edge attribute to read as the weights. All others are left out. With `weight=None`, or if no
  edge has a `"weight"`, the graph has no weights, and each edge counts 1. There is a warning if the edges have
  no `"weight"` but other numbers. It is an error if no edge has the attribute that you name.
- `default` is the weight of an edge without that attribute. It is 1, as in most of NetworkX's functions. For the
  capacities of a flow, give infinity.
- `dup_op` makes one edge of the parallel edges of a multigraph, as in `from_coo`. If no edge has a weight, `"plus"`
  counts them, and the graph has weights. Without `dup_op`, parallel edges are an error, unless you give `weight=None`. See
  [Parallel edges](../make-a-graph.md#parallel-edges).
- `dtype` is the type of the weights. `dtype=float` also converts numbers that GraphBLAS has no type for, such
  as those of `decimal.Decimal`, which are an error otherwise.
- `node_attrs` names the node attributes to keep. By default it keeps them all, and with `()` none.

## Using one

| Expression                       | Value                                                               |
| -------------------------------- | ------------------------------------------------------------------- |
| `G.matrix`                       | The adjacency matrix.                                               |
| `len(G)`, `list(G)`, `node in G` | The nodes, by name, in row order.                                   |
| `G.is_directed()`                | `False` for `ga.Graph` and `True` for `ga.DiGraph`.                 |
| `G.edges`, `G.degree`, `G[u][v]` | As in NetworkX, but only to read.                                   |
| `G.to_edges()`                   | Three arrays, `source, target, values`, as `from_edges` takes them. |
| `G.to_networkx()`                | The same graph as an `nx.Graph` or `nx.DiGraph`.                    |
| `G.clear_cache()`                | Forgets what was computed; see below.                               |

```pycon
>>> list(G)
['a', 'b', 'c']
>>> G.to_networkx().edges(data=True)
OutEdgeDataView([('a', 'b', {'weight': 0.5}), ('b', 'c', {'weight': 2.0})])
```

`G.to_edges()` has each edge of a `ga.Graph` once. `source` is the node that comes first in `list(G)`, whichever way you
gave the edge. Nodes without edges are left out, so `ga.Graph.from_edges(*G.to_edges(), nodes=list(G))` makes the same
graph again. If the graph has no weights, `values` is `None`.

`G.nodes`, `G.edges`, `G.degree`, `G.neighbors(u)` and others like them need NetworkX installed.
`list(G)`, `list(G[u])`, `G.has_edge(u, v)` and `G.matrix` do not.

For a large graph, take the degrees as a Vector: `G.matrix.reduce_rowwise("count").new()`, or `reduce_columnwise` for the
in-degrees of a `ga.DiGraph`. With `"plus"` instead of `"count"` it is the sum of the weights, or strength. A node without
edges has no entry, and an edge from a node to itself counts once, but twice in `G.degree`.

A graph keeps what algorithms compute from its matrix, such as the degrees. If you change an entry of
the matrix, call `G.clear_cache()`, or you get answers about the old one. In a `ga.Graph` each edge has two
entries, `[i, j]` and `[j, i]`: change both. Do not change its size.

## Changing one

You cannot add or remove nodes and edges, but these make a new graph with the same names, order and data of
nodes. [The guide](../change.md) says how to use them.

| Expression                                               | The new graph                                                                   |
| -------------------------------------------------------- | ------------------------------------------------------------------------------- |
| `G.with_edges(source, target, values=None, dup_op=None)` | Has these edges and nodes too, with the new values, or `dup_op` of old and new. |
| `G.without_edges(source, target)`                        | Lacks these edges, if they were there.                                          |
| `G.without_nodes(nodes)`                                 | Lacks these nodes and their edges.                                              |
| `G.without_self_loops()`                                 | Lacks the edges from a node to itself, as `ga.k_core` and some others need.     |
| `G.with_matrix(A)`                                       | Has the edges and weights of `A` in place of its own.                           |
| `G.subgraph(nodes)`                                      | Has only these nodes, and the edges between them.                               |
| `G.reverse()`                                            | Of a `ga.DiGraph`: has each edge the other way round.                           |
| `G.to_undirected(dup_op=None)`                           | Of a `ga.DiGraph`: has one edge for both directions, `dup_op` of their weights. |

`source`, `target` and `nodes` are lists or arrays of names. `A` may be an expression, and has a row for each
node of `G`:

```pycon
>>> list(G.with_matrix(1 / G.matrix).edges(data="weight"))
[('a', 'b', 2.0), ('b', 'c', 0.5)]
>>> D = ga.DiGraph.from_coo([0, 1], [1, 0], [2, 3])
>>> D.to_undirected(dup_op="plus").matrix.to_coo()
(array([0, 1], dtype=uint64), array([1, 0], dtype=uint64), array([5, 5]))
```

## Between names and numbers

Vectors are indexed by row number. These translate:

| Method                    | Result                                                 |
| ------------------------- | ------------------------------------------------------ |
| `G.vector_to_dict(v)`     | A dictionary from names to values.                     |
| `G.vector_to_set(v)`      | The names of the nodes in `v`, as a set.               |
| `G.dict_to_vector(d)`     | A `Vector` of the values of `d`, whose keys are names. |
| `G.list_to_vector(nodes)` | A `Vector` that is `True` at the nodes named.          |
| `G.list_to_ids(nodes)`    | An array of the rows of the nodes named.               |
| `G.list_to_keys(rows)`    | A list of the names of these rows.                     |
| `G.matrix_to_dicts(A)`    | A dictionary from two names to a value: `d["a"]["b"]`. |

```pycon
>>> reached = ga.descendants(G, "a")
>>> sorted(G.vector_to_set(reached))
['b', 'c']
>>> G.list_to_vector(["a", "c"]).to_dict()
{0: True, 2: True}
```

`vector_to_dict` leaves out the nodes without a value, unless you give a `fill_value`. With `nodes=`, it has only the
nodes you name, in that order: `G.vector_to_dict(v, nodes=["c", "a"], fill_value=0)`. `vector_to_set` names each node with a
value, even 0. In a Vector of bools, False means that the node is not in the set, as wherever a function takes one.

A name that is not in the graph raises `KeyError`, but `dict_to_vector` leaves it out.

Some results hold row numbers as values, such as the node that stands for each component. With
`values_are_keys=True`, `vector_to_dict` translates those as well:

```pycon
>>> G.vector_to_dict(ga.component_labels(G), values_are_keys=True)
{'a': 'a', 'b': 'a', 'c': 'a'}
```

A result with a value for each edge or pair is a `Matrix`. This makes a table with names of it. A
symmetric result has each pair twice, and `gb.select.triu` keeps one of the two:

```pycon
>>> N = ga.Graph.from_edges(["ann", "ann", "bob", "cat"], ["bob", "cat", "cat", "dan"])
>>> truss = ga.truss_number(N)
>>> rows, cols, values = gb.select.triu(truss).new().to_coo()
>>> list(zip(N.list_to_keys(rows), N.list_to_keys(cols), values.tolist()))
[('ann', 'bob', 3), ('ann', 'cat', 3), ('bob', 'cat', 3), ('cat', 'dan', 2)]
```

For pandas, that is `pd.DataFrame({"a": N.list_to_keys(rows), "b": N.list_to_keys(cols), "truss": values})`.
Leave `triu` out if the result is not symmetric, or it drops entries that you need. With `top_k`,
`ga.node_similarity` gives each node a row with the nodes most like it, and `a` can be in the row of `b` without
`b` in the row of `a`.
To look up one value, `truss.get(*N.list_to_ids(["cat", "dan"]))` does.

If you gave a list of `nodes`, `seeds` or sources, row `i` of the result is for the node `nodes[i]`, not for row
`i` of the graph. The names of the rows are then `[nodes[i] for i in rows]`, and `list_to_keys` is for the columns.
