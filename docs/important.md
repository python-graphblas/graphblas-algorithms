---
title: "Important nodes: PageRank, betweenness and more"
description: "Which measure says who matters in a graph: links, PageRank, closeness, betweenness and others, with names, what they cost, and how to read them."
---

# Important nodes

Who matters most? That depends on what you mean by it. Here are some people who write to each other, in two circles
that only Dan joins:

```pycon
>>> import graphblas_algorithms as ga
>>> import pandas as pd
>>> one = ["ann", "ann", "ann", "bob", "bob", "cat", "dan", "eve", "eve", "fay"]
>>> other = ["bob", "cat", "dan", "cat", "gus", "gus", "eve", "fay", "hal", "hal"]
>>> G = ga.Graph.from_edges(one, other)
>>> table = pd.DataFrame(
...     {
...         "links": dict(G.degree()),
...         "pagerank": G.vector_to_dict(ga.pagerank(G)),
...         "closeness": G.vector_to_dict(ga.closeness_centrality(G)),
...         "betweenness": G.vector_to_dict(ga.betweenness_centrality(G)),
...     }
... )
>>> table.round(2)
     links  pagerank  closeness  betweenness
ann      3      0.14       0.54         24.0
bob      3      0.14       0.44          5.0
cat      3      0.14       0.44          5.0
dan      2      0.10       0.54         24.0
gus      2      0.10       0.33          0.0
eve      3      0.16       0.47         20.0
fay      2      0.11       0.35          0.0
hal      2      0.11       0.35          0.0
```

Dan has only two links and little PageRank. But every message from one circle to the other goes through Dan, and that
is what the last column shows.

| Who matters is who...                                     | Call                                                                   |
| --------------------------------------------------------- | ---------------------------------------------------------------------- |
| has many links                                            | `dict(G.degree())`, or `ga.degree_centrality(G)` as a share of all     |
| has links, or much weight, from others who matter         | `ga.pagerank(G)`; `ga.eigenvector_centrality(G)` if edges go both ways |
| points to the good ones, or is pointed to by those who do | `ga.hits(G)`, for a `ga.DiGraph`                                       |
| is few steps from everyone                                | `ga.closeness_centrality(G)`, `ga.harmonic_centrality(G)`              |
| is on the way between many others                         | `ga.betweenness_centrality(G)`                                         |
| would cut others off by leaving                           | `ga.articulation_points(G)`                                            |
| is in the thick of it, among others with many links       | `ga.core_number(G)`                                                    |
| is near one person, or a few                              | `ga.personalized_pagerank(G, ["ann"])`                                 |
| should be told first, so that news reaches the most       | `ga.voterank(G, 10)`                                                   |

## The best ten

Most of these give a vector with a value for each node, by row. `vector_to_dict` puts the names to it:

```pycon
>>> ranks = pd.Series(G.vector_to_dict(ga.pagerank(G)))
>>> ranks.nlargest(3).round(3)
eve    0.155
ann    0.142
bob    0.141
dtype: float64
```

`ga.voterank` gives a list of names, best first. `ga.articulation_points` gives a set:
`G.vector_to_set(ga.articulation_points(G))`.

## With weights

If your graph has weights, look up which way a function reads them.

- **More is better** for `ga.pagerank`, `ga.hits`, `ga.eigenvector_centrality` and `G.degree(weight="weight")`. A
  weight is how much goes along the edge.
- **More is farther** for `ga.closeness_centrality`, `ga.harmonic_centrality` and `ga.betweenness_centrality`. A
  weight is a length. If yours count mails or money, the answer is wrong, without an error. Give them
  [lengths](routes.md#lengths-or-strengths), as in `G.with_matrix(1 / G.matrix)`.
- `weighted=False` leaves the weights out where a function has it. `ga.pagerank(ga.DiGraph(A, weight=None))` is the
  same for the others.

## How to read the numbers

- PageRank adds up to 1 over all nodes. In a graph of a million, 0.00001 is ten times the average.
- Closeness is 1 for a node with a link to each other one. If the graph is in pieces, use `ga.harmonic_centrality`.
- Betweenness counts each pair of others twice, once from either end. Divide by `(n - 1) * (n - 2)` for the share of
  all pairs, which NetworkX gives.
- In a `ga.DiGraph`, PageRank and closeness are about the edges that lead **to** a node. Pass `G.reverse()` for
  those out of it.

`ga.pagerank`, `ga.hits`, `ga.eigenvector_centrality` and `ga.katz_centrality` stop when a step changes the values by
less than `tol` times their sum, so `tol` means the same for a graph of any size. NetworkX multiplies `tol` by the
number of nodes for all but `hits`, so on a large graph it stops sooner, with less accurate values. `tol=None` takes
exactly `max_iter` steps.

## What it costs

These took, with 250,000 people and 2.5 million links:

| Function                                                | Seconds |
| ------------------------------------------------------- | ------- |
| `ga.pagerank`                                           | 0.03    |
| `ga.core_number`, `ga.voterank(G, 100)`                 | 0.5     |
| `ga.approximate_harmonic_centrality`                    | 0.5     |
| `ga.eigenvector_centrality`, `ga.hits`                  | 3       |
| `ga.betweenness_centrality` with 100 nodes as `sources` | 4       |

Closeness, harmonic and betweenness centrality search from every node. With 10,000 people and 100,000 links that took
half a second for the first two and 6 for betweenness, and a graph ten times as large takes about a hundred times
as long. For a large graph, estimate:

- `ga.approximate_harmonic_centrality(G).centrality` says who is close to all, from 256 searches. The order is about
  right where most nodes are a few steps apart, as among people, and less so on a road map.
- `ga.betweenness_centrality(G, sources=random.sample(list(G), k))`, times `len(G) / k`, is right on average.
