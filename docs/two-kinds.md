---
title: "Customers and products: a bipartite graph"
description: "Buyers and products, or people and papers, in one pandas table: what matters most, what is alike, what goes together, and what to recommend."
---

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
>>> G = ga.Graph.from_edges(buyers, products, df["amount"], dup_op="plus")
```

- `dup_op` adds up the amounts if someone bought a product twice, or counts the rows if you give no amounts. Paths
  read these numbers as lengths, unless you say `weighted=False`.
- If a row may be in the table twice by mistake, call `df.drop_duplicates()` first. If the numbers are ratings, keep the
  last of each instead, or the stars are added up: `df.drop_duplicates(["buyer", "product"], keep="last")`.
- Drop the rows with a missing id or amount first, `df.dropna()`. Inside a pair, nothing notices a missing id.
- If some rows are returns, with an amount below 0, add up first and leave out what comes to 0 or less:
  `df.groupby(["buyer", "product"], as_index=False)["amount"].sum().query("amount > 0")`. Otherwise PageRank can fail
  with `ConvergenceFailure`, and a product that was sent back counts as bought.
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
they have in common; `"cosine"` compares the amounts as well. The other methods, such as `"shared"` and
`"adamic_adar"`, mostly name the best sellers, whatever the product:

```pycon
>>> alike = ga.node_similarity(G, top_k=2, nodes=[("product", 1)])
>>> pd.Series(G.vector_to_dict(alike[0, :].new()))["product"]
2    0.50
3    0.25
dtype: float64
```

If nothing is alike, there is no `"product"` in the result, and this raises `KeyError`. `.get("product")` gives
`None` instead.

Buyers are alike in the same way: ask for `nodes=[("buyer", 1)]`.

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

If this takes long in a large table, leave out the products that a large share of the buyers bought, such as more
than 5%. They take most of the time and say little about who is alike:

```pycon
>>> how_many = df.groupby("product")["buyer"].transform("nunique")
>>> some = df[how_many <= 0.05 * df["buyer"].nunique()]
```

Make a second graph from these rows, and keep `G`: the second raises `KeyError` if you ask it for what you left out. A
lower limit is faster, and finds fewer of those who are alike. In a table of 93,000 users and the machines they log in
to, comparing 4,000 of the users took 93 seconds, and 1 without the machines that more than 1 in 1,000 users had. For
products that are alike, the same goes for a buyer who bought nearly everything.

If both columns are of one kind, such as who pays whom, make a `ga.DiGraph` of the plain names. `ga.node_similarity`
then compares whom they pay, and with `G.reverse()` who pays them.

## What goes together

`ga.project(G, nodes, "shared")` is a graph of the products alone, where an edge counts the people who bought
both. It is a good answer for pairs, but often not for groups. A few best sellers share buyers with nearly all
products, and someone who bought nearly everything links every two. `ga.label_propagation` can then find one group.
If it does, keep only each product's most similar ones: ten or so, or two in this small table.

```pycon
>>> nodes = [node for node in G if node[0] == "product"]
>>> near = ga.project(G, nodes, "jaccard", top_k=2)
>>> groups = ga.label_propagation(near, weighted=True, seed=0)
>>> pd.Series(near.vector_to_dict(groups))["product"].to_dict()
{1: 0, 2: 0, 3: 0, 4: 3, 5: 3, 6: 3}
```

Products with the same number are in one group. If nearly all of them are, the table may have no clear groups. With
ratings, try a graph of only the good ones, which brought out groups that all ratings together hid. For groups of
buyers, take the `nodes` of that kind.

## What to recommend

What is most like the things that a buyer has? This gives the best `k` for many buyers at once, without what they have:

```pycon
>>> def recommend(G, alike, buyers, k):
...     has = G.matrix[G.list_to_ids(buyers), :].new()
...     amounts = has[:, G.list_to_ids(nodes)].new()
...     scores = gb.semiring.plus_times(amounts @ alike).new(mask=~has.S)
...     row, col, score = scores.to_coo()
...     best = pd.DataFrame({"row": row, "col": col, "score": score})
...     best = best.sort_values("score", ascending=False).groupby("row").head(k)
...     best = best.sort_values("row", kind="stable")
...     best["buyer"] = [buyers[i][1] for i in best["row"]]
...     best["product"] = [i for _, i in G.list_to_keys(best["col"])]
...     return best[["buyer", "product", "score"]].reset_index(drop=True)
>>> alike = ga.node_similarity(G, "cosine", top_k=50, nodes=nodes)
>>> recommend(G, alike, [("buyer", 2), ("buyer", 3)], 2).round(2)
   buyer  product  score
0      2        3   4.49
1      2        5   2.04
2      3        1   2.82
```

Buyer 3 gets only one, as nothing else is like what they have. `alike` has a row for each product, and is made once. For
everybody, go in blocks. With 300,000 buyers and 3 million rows this took half a minute:

```pycon
>>> everybody = [node for node in G if node[0] == "buyer"]
>>> blocks = [everybody[i : i + 1000] for i in range(0, len(everybody), 1000)]
>>> table = pd.concat(recommend(G, alike, some, 20) for some in blocks)
```

**Does it find what your buyers want?** Hide one row of each buyer, and count how often its product is among those
recommended. In a real table, ask for 20 instead of 2, and first make one row of each buyer and product. With ratings,
hide only good ones:

```pycon
>>> def graph(rows):
...     ends = [[(kind, i) for i in rows[kind]] for kind in ["buyer", "product"]]
...     return ga.Graph.from_edges(*ends, rows["amount"], dup_op="plus", nodes=list(G))
>>> hidden = df.groupby("buyer").sample(1, random_state=0)
>>> rest = df.drop(hidden.index)
>>> H = graph(rest)
>>> alike = ga.node_similarity(H, "cosine", top_k=50, nodes=nodes)
>>> table = recommend(H, alike, [("buyer", i) for i in hidden["buyer"]], 2)
>>> len(table.merge(hidden, on=["buyer", "product"])) / len(hidden)
0.5
```

So you can also see which way is best for your table. In made-up ones it was not always the same. Make all that you
compare from `rest`: a way that has seen the hidden rows looks better than it is.

- **Likeness from good ratings alone.** A bad rating is an edge like any other. Make `alike` from a graph of only those
  that mean liking, such as `graph(rest[rest["stars"] >= 4])`, and pass `H` as before.
- **PageRank around each buyer.** It also reaches products that share no buyer with theirs, and it follows what is
  popular. `less` makes up for some of that, and has only the products. For this, the line in `recommend` is
  `scores = around(G, buyers).new(mask=~has.S)`:

```pycon
>>> def around(G, buyers):
...     count = G.matrix.reduce_rowwise("count").new(mask=G.list_to_vector(nodes).S)
...     less = (1 / gb.unary.sqrt(count)).new().diag()
...     return gb.semiring.plus_times(ga.personalized_pagerank(G, buyers) @ less)
```

PageRank took 30 to 130 times as long as likeness. It has a number for each buyer and every node, so 1,000 buyers in a
graph of 100,000 nodes are 0.8 GB, and it needs about twice that while it runs.

## Back to a table of pairs

`G.to_edges()` has each pair once, and either of the two may come first. The names say which is which:

```pycon
>>> pairs = [dict(ends, amount=n) for *ends, n in zip(*G.to_edges())]
>>> pd.DataFrame(pairs, columns=["buyer", "product", "amount"]).head(3)
   buyer  product  amount
0      1        1       5
1      1        2       3
2      1        3       2
```

If your names are not pairs, swap the two where the first is not a buyer.

## More

- [Similar nodes](reference/links.md#similar-nodes) has the other ways to compare.
- [Bipartite graphs](reference/bipartite.md) has what else there is for a graph with two sides.
- [`ga.bipartite.birank`](reference/bipartite.md) ranks both kinds by each other, starting from what you know, such as
  what one buyer has.
- If each can have only one, as with people and shifts, `ga.bipartite.maximum_matching` pairs up as many as it can, and
  `ga.bipartite.minimum_weight_full_matching` at the least cost.
- `G` works in NetworkX too: `nx.bipartite.density(G, nodes)`.
- Another question? See [What do you want to know?](library.md#what-do-you-want-to-know)
