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

Buyers and products in one table? Rank one kind at a time, as in [Two kinds of things](two-kinds.md#what-matters-most).

| Who matters is who...                                     | Call                                                                   |
| --------------------------------------------------------- | ---------------------------------------------------------------------- |
| has many links                                            | `dict(G.degree())`, or `ga.degree_centrality(G)` as a share of all     |
| has links, or much weight, from others who matter         | `ga.pagerank(G)`; `ga.eigenvector_centrality(G)` if edges go both ways |
| points to the good ones, or is pointed to by those who do | `ga.hits(G)`, for a `ga.DiGraph`                                       |
| is few steps from everyone                                | `ga.closeness_centrality(G)`, `ga.harmonic_centrality(G)`              |
| is on the way between many others                         | `ga.betweenness_centrality(G)`                                         |
| is on many ways between others, not only the shortest     | `ga.current_flow_betweenness_centrality(G)`, up to 10,000 nodes or so  |
| is in many small, dense groups                            | `ga.subgraph_centrality(G)`, up to 10,000 nodes or so                  |
| would cut others off by leaving                           | `ga.articulation_points(G)`                                            |
| is in the thick of it, among others with many links       | `ga.core_number(G)`                                                    |
| is near one person                                        | `ga.personalized_pagerank(G, ["ann"])`, a row for each name            |
| is near a few people, taken together                      | `ga.pagerank(G, personalization=G.list_to_vector(["ann", "bob"]))`     |
| should be told first, so that news reaches the most       | `ga.voterank(G, 10)`                                                   |

## The best few

Most of these give a vector, which has the nodes by number. `vector_to_dict` puts the names to it:

```pycon
>>> ranks = pd.Series(G.vector_to_dict(ga.pagerank(G)))
>>> ranks.nlargest(3).round(3)
eve    0.155
ann    0.142
bob    0.141
dtype: float64
```

To pick nodes by a condition, compare the vector with a number. The result is a set of nodes, which other functions take,
such as `G.subgraph`:

```pycon
>>> near = ga.closeness_centrality(G) > 0.5
>>> sorted(G.vector_to_set(near))
['ann', 'dan']
```

For those below a limit, take the rest, `set(G) - G.vector_to_set(near)`. With `<`, a node whose 0 is left out of the
vector would be missing, without an error.

`ga.voterank` gives a list of names, best first. `ga.articulation_points` gives a set:
`G.vector_to_set(ga.articulation_points(G))`. To see how much one of them cuts off, or several at once,
[leave them out](change.md#in-a-loop) and look at the parts. For a large graph, take the
[degrees as a vector](reference/graphs.md#using-one) too, which is quicker than `G.degree`.

## With weights

If your graph has weights, look up which way a function reads them.

- **More is better** for `ga.pagerank`, `ga.hits`, `ga.eigenvector_centrality` and `G.degree(weight="weight")`. A
  weight is how much goes along the edge.
- **More is farther** for `ga.closeness_centrality`, `ga.harmonic_centrality` and `ga.betweenness_centrality`. A
  weight is a length. If yours count mails or money, the answer is wrong, without an error. Give them
  [lengths](routes.md#lengths-or-strengths), as in `G.with_matrix(1 / G.matrix)`.
- `weighted=False` leaves the weights out, as in `ga.pagerank(G, weighted=False)`.
- **Round decimal weights** for `ga.betweenness_centrality`, which looks for paths of the same length: 0.1 + 0.2 is not
  quite 0.3. Whole numbers are exact, as in `G.with_matrix(gb.unary.round(G.matrix * 1000).new(int))`, after
  `import graphblas as gb`.

## How to read the numbers

- PageRank adds up to 1 over all nodes. In a graph of a million, 0.00001 is ten times the average.
- Closeness is 1 for a node with a link to each other one. If the graph is in pieces, use `ga.harmonic_centrality`.
- In a `ga.Graph`, betweenness counts each pair of others twice, once from either end. The number in a textbook is half
  of it, `ga.betweenness_centrality(G) / 2`. For the share of all pairs, which NetworkX gives, divide by
  `(n - 1) * (n - 2)`, in a `ga.DiGraph` too.
- The largest eigenvalue, to which `ga.eigenvector_centrality(G)` belongs, is `ga.adjacency_spectrum(G).real.max()`, for
  up to a few thousand nodes.
- In a `ga.DiGraph`, PageRank and closeness are about the edges that lead **to** a node. Pass `G.reverse()` for
  those out of it.

## In a large graph

Closeness, harmonic and betweenness centrality search from every node, and take about a hundred times as long for a
graph ten times as large. Ask for less, or for an estimate:

- `ga.approximate_harmonic_centrality(G).centrality` says who is close to all, from 256 searches. The order is about
  right where most nodes are a few steps apart, as among people, and less so on a road map.
- `ga.closeness_centrality(G, nodes=some)` and `ga.harmonic_centrality(G, nodes=some)` are exact, for the nodes that you
  ask for.
- `ga.betweenness_centrality(G, sources=some)`, with a random sample such as `some = random.sample(list(G), 100)`, is
  right on average if you multiply it by `len(G) / 100`, but rough for a single node. The same goes for
  `ga.edge_betweenness_centrality`. With `targets` too it is no estimate, but the exact answer to
  who is on the way from these nodes to those. That takes a search for each source, or for each target if those are
  fewer and the edges have no weights.

The others are quick; [How long does it take?](how-long.md) has times. But `ga.eigenvector_centrality` and
`ga.hits` may find no answer where paths are long, as on a road map.

Another question? See [What do you want to know?](library.md#what-do-you-want-to-know)
