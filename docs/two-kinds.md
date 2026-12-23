# Two kinds of things in one table

Buyers and products, people and papers, viewers and films: each row joins one thing of each kind. This
page goes from such a table to answers, and back to tables. Here is who bought what:

```pycon
>>> import graphblas as gb
>>> import graphblas_algorithms as ga
>>> import pandas as pd
>>> df = pd.DataFrame(
...     {
...         "buyer": [1, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5, 5, 6, 6, 6],
...         "product": [1, 2, 3, 1, 2, 2, 3, 1, 4, 5, 4, 6, 4, 5, 6],
...         "amount": [5, 3, 2, 5, 3, 3, 2, 5, 9, 4, 9, 7, 9, 4, 7],
...     }
... )
```

## Make the graph

**Say which kind each id is.** Buyer 1 and product 1 have the same name here, so `from_edges` would make one
node of them, without an error. A pair is a good name:

```pycon
>>> buyers = [("buyer", i) for i in df["buyer"]]
>>> products = [("product", i) for i in df["product"]]
>>> G = ga.Graph.from_edges(buyers, products, df["amount"], dup_op=gb.binary.plus)
```

- `dup_op` adds up the amounts if someone bought a product twice.
- Drop the rows with a missing id or amount first, `df.dropna()`. Inside a pair, nothing notices a missing id.
- Use `ga.Graph`, though buying seems to have a direction. In a `ga.DiGraph` nothing leads from a product back
  to its buyers, so products have nothing in common.

What follows works for any names, but pairs make it short: if `scores` is a pandas `Series` of a result,
`scores["product"]` has the products alone, by the ids in your table.

## What matters most

Rank one kind at a time. Ranks of buyers and products are not on the same scale:

```pycon
>>> ranks = pd.Series(G.vector_to_dict(ga.pagerank(G)))
>>> ranks["product"].nlargest(2).round(3)
4    0.135
1    0.110
dtype: float64
```

In a graph like this, PageRank is close to the total amount of each product. If that is your question,
`df.groupby("product")["amount"].sum()` answers it.

## What is alike

Two products are alike if the same people buy them. By default the number is the share of their buyers that
they have in common; `"cosine"` compares the amounts as well:

```pycon
>>> alike = ga.node_similarity(G, top_k=2, nodes=[("product", 1)])
>>> pd.Series(G.vector_to_dict(alike[0, :].new()))["product"]
2    0.50
3    0.25
dtype: float64
```

Buyers are alike in the same way: ask for `nodes=[("buyer", 1)]`. In a large table, first leave out the products
that very many people bought. They say little about who is alike, and take most of the time. For 4,000 users and
the machines they log in to, 93 seconds became 1 without the machines of more than 100 users. Make the graph from
these rows:

```pycon
>>> some = df[df.groupby("product")["buyer"].transform("nunique") <= 100]
```

For several nodes, row `i` of the result is for `nodes[i]`, and its columns are the nodes of `G`. This makes a
table of it:

```pycon
>>> ask = [("product", 1), ("product", 6)]
>>> rows, cols, values = ga.node_similarity(G, top_k=2, nodes=ask).to_coo()
>>> pd.DataFrame(
...     {
...         "product": [ask[i][1] for i in rows],
...         "like": [i for _, i in G.list_to_keys(cols)],
...         "score": values.round(2),
...     }
... )
   product  like  score
0        1     2   0.50
1        1     3   0.25
2        6     4   0.67
3        6     5   0.33
```

## What goes together

`ga.project(G, nodes, "shared")` is a graph of the products alone, where an edge counts the people who bought
both. It is a good answer for pairs, but not for groups: a few best sellers join almost every two products, and
`ga.label_propagation` then finds one group. Keep only the products that are most like each: ten or so, or
two in this small table.

```pycon
>>> nodes = [node for node in G if node[0] == "product"]
>>> bought = G.matrix[G.list_to_ids(nodes), :].new()  # a row for each product
>>> near = ga.DiGraph(ga.node_similarity(bought, top_k=2), id_to_key=nodes)
>>> groups = ga.label_propagation(near, weighted=True, seed=0)
>>> pd.Series(near.vector_to_dict(groups))["product"].to_dict()
{1: 0, 2: 0, 3: 0, 4: 3, 5: 3, 6: 3}
```

Products with the same number are in one group. If nearly all of them are, the table has no clear groups.

## What to recommend

`ga.personalized_pagerank` measures how near everything is to one buyer. Leave out what they have, and take the
nearest products:

```pycon
>>> nearness = ga.personalized_pagerank(G, [("buyer", 2)])
>>> scores = pd.Series(G.vector_to_dict(nearness[0, :].new()))
>>> scores.drop(list(G["buyer", 2]))["product"].nlargest(2).round(3)
4    0.059
3    0.036
dtype: float64
```

The result has a row for each buyer that you ask for, with a number for every node, so ask for a thousand or so at
a time. `ga.personalized_pagerank_push(G, some_buyers)` takes less time and memory, and finds nearly the same
products.

## More

- [Similar nodes](reference/links.md#similar-nodes) has the other ways to compare.
- [Bipartite graphs](reference/bipartite.md) has what else there is for a graph with two sides.
- `G` works in NetworkX too: `nx.bipartite.density(G, nodes)`.
