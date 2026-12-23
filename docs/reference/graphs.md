# Graphs

`ga.Graph` is an undirected graph and `ga.DiGraph` a directed one. Both hold an adjacency
`Matrix` and the names of the nodes.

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
- `dup_op`, such as `gb.binary.plus`, combines the values of an edge that you give more than once.
  Without it, such an edge is an error, unless its values are the same. With bools, `gb.binary.plus`
  counts how often an edge is given as True.

Give `ga.Graph` each edge in one direction, whichever it is; it adds the other.

## From edges between names

`ga.Graph.from_edges(source, target, values=None, *, nodes=None, dup_op=None)`, and the same for
`ga.DiGraph`, where `source` and `target` are names, or ids that are not row numbers. A label that is in both is one
node; see [Two kinds of things in one table](../two-kinds.md) if that is not what you mean.

- `nodes` lists every node, in the order of the rows. Without it, the nodes are those that have an edge,
  in the order they first appear.
- `values` and `dup_op` are as for `from_coo`.

```pycon
>>> U = ga.Graph.from_edges(["ann", "bob"], ["bob", "cat"], nodes=["ann", "bob", "cat", "dan"])
>>> U.number_of_nodes(), U.number_of_edges()
(4, 2)
```

## From a matrix

`ga.Graph(A, *, id_to_key=None, key_to_id=None, weight=..., assume_symmetric=False)` wraps a square
`Matrix`. `A[i, j]` is the edge from `i` to `j`, whatever its value: a stored 0 is an edge too, and so is
NaN. [From a table of correlations to a network](../correlations.md) shows how to leave some out.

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

`ga.Graph.from_networkx(G, weight=None, dtype=None, node_attrs=())` converts a NetworkX graph,
reading its edge values from the attribute `weight`, or none. It leaves out all other edge attributes. Of the
node attributes it keeps those that `node_attrs` names, or all with `node_attrs=True`.

## Using one

| Expression                       | Value                                               |
| -------------------------------- | --------------------------------------------------- |
| `G.matrix`                       | The adjacency matrix.                               |
| `len(G)`, `list(G)`, `node in G` | The nodes, by name, in row order.                   |
| `G.is_directed()`                | `False` for `ga.Graph` and `True` for `ga.DiGraph`. |
| `G.edges`, `G.degree`, `G[u][v]` | As in NetworkX, but only to read.                   |
| `G.to_networkx()`                | The same graph as an `nx.Graph` or `nx.DiGraph`.    |
| `G.clear_cache()`                | Forgets what was computed; see below.               |

```pycon
>>> list(G)
['a', 'b', 'c']
>>> G.to_networkx().edges(data=True)
OutEdgeDataView([('a', 'b', {'weight': 0.5}), ('b', 'c', {'weight': 2.0})])
```

`G.nodes`, `G.edges`, `G.degree`, `G.neighbors(u)` and others like them need NetworkX installed.
`list(G)`, `list(G[u])`, `G.has_edge(u, v)` and `G.matrix` do not.

A graph keeps what algorithms compute from its matrix, such as the degrees. If you change an entry of
the matrix, call `G.clear_cache()`, or you get answers about the old one. In a `ga.Graph` each edge has two
entries, `[i, j]` and `[j, i]`: change both. Do not change its size.

You cannot add or remove nodes and edges, but you can make a new graph:

| Expression               | The new graph                                                                         |
| ------------------------ | ------------------------------------------------------------------------------------- |
| `G.with_matrix(A)`       | The same nodes and names, with the edges and weights of `A`.                          |
| `G.without_self_loops()` | The same without self-loops, as `ga.k_core` and some other functions need.            |
| `G.reverse()`            | Of a `ga.DiGraph`: each edge the other way round.                                     |
| `G.to_undirected()`      | Of a `ga.DiGraph`: one edge for both directions. `dup_op` combines their two weights. |
| `G.subgraph(nodes)`      | The nodes named, and the edges between them.                                          |

`A` may be an expression, and has a row for each node of `G`:

```pycon
>>> list(G.with_matrix(1 / G.matrix).edges(data="weight"))
[('a', 'b', 2.0), ('b', 'c', 0.5)]
>>> D = ga.DiGraph.from_coo([0, 1], [1, 0], [2, 3])
>>> D.to_undirected(dup_op=gb.binary.plus).matrix.to_coo()
(array([0, 1], dtype=uint64), array([1, 0], dtype=uint64), array([5, 5]))
```

## Between names and numbers

Vectors are indexed by row number. These translate:

| Method                       | Result                                                          |
| ---------------------------- | --------------------------------------------------------------- |
| `G.vector_to_nodemap(v)`     | A mapping from names to the values of `v`; it holds `v` itself. |
| `G.vector_to_dict(v)`        | A dictionary from names to values.                              |
| `G.vector_to_set(v)`         | The names of the nodes that have a value.                       |
| `G.dict_to_vector(d)`        | A `Vector` of the values of `d`, whose keys are names.          |
| `G.list_to_vector(nodes)`    | A `Vector` that is `True` at the nodes named.                   |
| `G.list_to_ids(nodes)`       | An array of the rows of the nodes named.                        |
| `G.list_to_keys(rows)`       | A list of the names of these rows.                              |
| `G.matrix_to_nodenodemap(A)` | A mapping from two names to a value: `m["a"]["b"]`.             |

```pycon
>>> reached = ga.descendants(G, "a")
>>> sorted(G.vector_to_set(reached))
['b', 'c']
>>> G.list_to_vector(["a", "c"]).to_dict()
{0: True, 2: True}
```

Some results hold row numbers as values, such as the node that stands for each component. With
`values_are_keys=True`, `vector_to_nodemap` translates those as well:

```pycon
>>> G.vector_to_nodemap(ga.component_labels(G), values_are_keys=True)
{'a': 'a', 'b': 'a', 'c': 'a'}
```
