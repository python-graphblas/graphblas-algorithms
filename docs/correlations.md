---
title: Correlation matrix to network in Python
description: "From a pandas table of correlations to a network: which links to keep, which genes or stocks are central, modules, a spanning tree and distances."
---

# From a table of correlations to a network

Genes, stocks, sensors, survey questions: a table says how much each two of them go together, and you want
to know what is linked, what is central and what belongs together. Here are made-up numbers for a few genes,
the kind of table that `expression.corr()` makes if `expression` has a column for each gene:

```pycon
>>> import graphblas as gb
>>> import graphblas_algorithms as ga
>>> import numpy as np
>>> import pandas as pd
>>> genes = ["RPL3", "RPL5", "RPS6", "CDK1", "PLK1", "CCNB1", "INS"]
>>> values = [
...     [1.0, 0.9, 0.8, -0.2, -0.6, 0.1, 0.3],
...     [0.9, 1.0, 0.7, -0.1, -0.3, np.nan, 0.1],
...     [0.8, 0.7, 1.0, 0.2, -0.4, -0.2, -0.1],
...     [-0.2, -0.1, 0.2, 1.0, 0.8, 0.9, 0.2],
...     [-0.6, -0.3, -0.4, 0.8, 1.0, 0.6, -0.2],
...     [0.1, np.nan, -0.2, 0.9, 0.6, 1.0, 0.4],
...     [0.3, 0.1, -0.1, 0.2, -0.2, 0.4, 1.0],
... ]
>>> df = pd.DataFrame(values, index=genes, columns=genes)
```

## Make the graph

Choose the links in pandas, and make a graph of what is left:

```pycon
>>> def to_graph(table):
...     A = gb.Matrix.from_dense(table.fillna(0).to_numpy(), missing_value=0)
...     return ga.Graph(A, id_to_key=table.columns)
>>> r = df.abs().mask(np.eye(len(df), dtype=bool))
>>> links = r.where(r > 0.5)
>>> G = to_graph(links)
>>> print(G)
Graph with 7 nodes and 7 edges
```

- `mask` takes out the diagonal. A gene's correlation with itself is a link to itself, the strongest it has, and
  many answers go wrong with it.
- `r > 0.5` is false for NaN, so missing correlations go too. `fillna(0)` matters: a GraphBLAS matrix would keep
  a NaN as a link.
- `abs` links genes that move in opposite ways as well. To link only those that move together, leave it out.
- Without pandas, start from `A = gb.Matrix.from_dense(np.abs(array))`. Then
  `A.select("offdiag").new().select(">", 0.5).new()` leaves out the diagonal, the weak links and NaN.
- The rows need the same names as the columns, in the same order. `df.loc[df.columns]` puts them so. If the
  order is right and only the names of the rows differ, use `df.index = df.columns`.

## Which genes are central

The degree is how many links a gene has, and the strength is the sum of them. The table has both:

```pycon
>>> central = pd.DataFrame({"degree": links.count(), "strength": links.sum()})
>>> central.nlargest(3, "strength")
      degree  strength
RPL3       3       2.3
PLK1       3       2.0
CDK1       2       1.7
```

The strength needs no threshold: `r.sum()` counts every correlation. For a graph without a table, it is
`dict(G.degree(weight="weight"))`.

Other measures may add less than you expect. Within a module, `ga.pagerank(G)` puts the genes in nearly the same
order as the strength, and each module gets a share by its number of genes. `ga.eigenvector_centrality(G)` finds the middle of the most strongly linked module, and
genes of other modules get almost 0. It also takes correlations with their signs. The sign
of its result then says which of two opposing sides of that module a gene is on, and only the size says how
central it is. Most
others, such as `ga.pagerank`, need weights that are not negative.

## Modules

Do not look for groups in the graph of all correlations: everything is linked to everything, and
`ga.label_propagation` can find one group. Keep the strongest links of each gene: ten or so, or two in this small
table.

```pycon
>>> best = r.rank(ascending=False) <= 2
>>> near = to_graph(r.where(best | best.T))
>>> modules = ga.label_propagation(near, weighted=True, seed=0)
>>> near.vector_to_dict(modules)
{'RPL3': 0, 'RPL5': 0, 'RPS6': 0, 'CDK1': 3, 'PLK1': 3, 'CCNB1': 3, 'INS': 3}
```

Genes with the same number are in one module. INS is in one though it goes with nothing much, because every gene
has a strongest link. Use `links.rank` instead of `r.rank` to leave the weak ones out. If nearly all genes are in one
module, the table has no clear modules.

## A tree, and distances

A spanning tree is the fewest links that still connect what is connected, and the strongest such. It is a matrix with
a row for each gene; the part above the diagonal has each link once:

```pycon
>>> tree = ga.maximum_spanning_forest(G)
>>> rows, cols, values = gb.select.triu(tree).new().to_coo()
>>> gene, other = G.list_to_keys(rows), G.list_to_keys(cols)
>>> pd.DataFrame({"gene": gene, "with": other, "r": values})
   gene   with    r
0  RPL3   RPL5  0.9
1  RPL3   RPS6  0.8
2  RPL3   PLK1  0.6
3  CDK1   PLK1  0.8
4  CDK1  CCNB1  0.9
```

With `G.matrix` instead of `tree` this lists all links, for a file that another program can read.

For shortest paths, a strong link must be a short one. Take `1 - |r|`:

```pycon
>>> far = ga.Graph((1 - G.matrix).new(), id_to_key=list(G))
>>> ga.shortest_path(far, "RPL3", "CCNB1")
['RPL3', 'PLK1', 'CDK1', 'CCNB1']
```

An `r` that rounding left a little above 1 would give a negative length, which is an error. pandas makes none;
for another source, start with `df.clip(-1, 1)`.

## Compare with a measured network

`ga.intersection` has the links that are in both graphs. It goes by the names, so the other graph may have other genes,
and in another order:

```pycon
>>> measured = ga.Graph.from_edges(["CDK1", "TP53", "RPL3"], ["CCNB1", "PLK1", "RPL5"])
>>> both = ga.intersection(G, measured)
>>> both.number_of_edges()
2
>>> both.has_edge("CDK1", "CCNB1")
True
```

Is that many? `ga.intersection(ga.rewire(G, seed=0), measured)` shows how many there are by chance, if each gene
keeps its number of links.

Do not combine `G.matrix` with `measured.matrix` yourself. Row 0 is RPL3 in one and CDK1 in the other, and if
the sizes match there is no error.

## More

- [Use it as a library](library.md) has more on names, results and routes.
- [Two kinds of things in one table](two-kinds.md) is for a table that is a list of pairs.
