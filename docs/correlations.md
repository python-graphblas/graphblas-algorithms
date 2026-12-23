---
title: Correlation matrix to network in Python
description: "From a pandas table of correlations to a network: which links to keep, which genes or stocks are central, modules, a spanning tree and distances."
---

# From a table of correlations to a network

Genes, stocks, sensors, survey questions: a table says how much each two of them go together, and you want
to know what is linked, what is central and what belongs together. Here are made-up numbers for a few genes,
the kind of table that `expression.corr()` makes if `expression` has a column for each gene:

```pycon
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
>>> r = df.abs().mask(np.eye(len(df), dtype=bool))
>>> links = r.where(r > 0.5)
>>> G = ga.Graph.from_dense(links)
>>> print(G)
Graph with 7 nodes and 7 edges
```

- `mask` takes out the diagonal. A gene's correlation with itself is a link to itself, the strongest it has, and
  many answers go wrong with it.
- `where` makes NaN of the weak links, which `from_dense` leaves out. A missing correlation is NaN already, and is
  no link either. To keep the strongest tenth instead, say `r.where(r >= np.nanquantile(r, 0.9))`.
- A gene without any correlation stays in the graph, and counts as 0 in averages such as `ga.average_clustering(G)`.
  `G.without_nodes(r.columns[r.isna().all()])` leaves it out.
- `abs` links genes that move in opposite ways as well. To link only those that move together, leave it out.
- Without pandas, start from `r = np.abs(array)`. Then
  `ga.Graph.from_dense(np.where(r > 0.5, r, 0), id_to_key=names).without_self_loops()` is the same graph.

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
order as the strength, and each module gets a share by its number of genes. `ga.eigenvector_centrality(G)` finds
the middle of the most strongly linked module, and genes of other modules get almost 0. It also takes correlations
with their signs, and so does `ga.clustering(G, weighted=True)`, where a triangle with one negative link counts as
negative. `ga.pagerank`, `ga.modularity` and others that read a weight as a share of a sum raise a `ValueError` if a
weight is negative.

## Modules

Do not look for groups in the graph of all correlations: everything is linked to everything, and
`ga.label_propagation` can find one group. Keep the strongest links of each gene: ten or so, or two in this small
table.

```pycon
>>> near = ga.strongest_neighbors(G, 2)
>>> labels = ga.label_propagation(near, weighted=True, seed=0)
>>> module = pd.Series(near.vector_to_dict(labels), name="module")
>>> module
RPL3     0
RPL5     0
RPS6     0
CDK1     3
PLK1     3
CCNB1    3
INS      6
Name: module, dtype: int64
```

Genes with the same number are in one module. INS has no link above 0.5, so it is alone;
`module[module.groupby(module).transform("size") > 1]` leaves out such genes. If nearly all genes are in one module,
the table has no clear modules.

Start from `G`, which has only the links above 0.5. In the graph of all correlations every gene has ten strongest
ones too, and where these are weak, it is chance that puts the gene in a module.

For the gene with the strongest links within each module, see [The hub of each group](groups.md#the-hub-of-each-group).

## A tree, and distances

A spanning tree is the fewest links that still connect what is connected, and the strongest such. It is a graph of the
same genes:

```pycon
>>> tree = ga.maximum_spanning_forest(G)
>>> gene, other, size = tree.to_edges()
>>> pd.DataFrame({"gene": gene, "with": other, "r": size})
   gene   with    r
0  RPL3   RPL5  0.9
1  RPL3   RPS6  0.8
2  RPL3   PLK1  0.6
3  CDK1   PLK1  0.8
4  CDK1  CCNB1  0.9
```

`G.to_edges()` lists all links, for a file that another program can read.

For shortest paths, a strong link must be a short one. Take `1 - |r|`:

```pycon
>>> far = G.with_matrix(1 - abs(G.matrix))
>>> ga.shortest_path(far, "RPL3", "CCNB1")
['RPL3', 'PLK1', 'CDK1', 'CCNB1']
```

If no chain of links joins the two, as is usual between modules, this raises `ga.exceptions.NoPath`.

`ga.closeness_centrality`, `ga.betweenness_centrality`, `ga.global_efficiency` and `ga.average_shortest_path_length`
read the weights as lengths too, so give them `far` and not `G`. [Lengths or strengths](routes.md#lengths-or-strengths)
has more on this.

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
keeps its number of links. Try a few seeds.

Do not combine `G.matrix` with `measured.matrix` yourself. Row 0 is RPL3 in one and CDK1 in the other, and if
the sizes match there is no error.

## More

- [Use it as a library](library.md) has more on names, results and routes.
- [Two kinds of things in one table](two-kinds.md) is for a table that is a list of pairs.
- Another question? See [What do you want to know?](library.md#what-do-you-want-to-know)
