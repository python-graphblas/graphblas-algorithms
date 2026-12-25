---
title: Bipartite graph functions
description: Tell whether a graph is bipartite, find its two sides, pair them up, rank them by each other, and measure its density, butterflies, clustering and redundancy.
render_macros: true
---

# Bipartite graphs

Call these from `ga.bipartite`, as in `ga.bipartite.density`. NetworkX has them in `nx.bipartite`.

Use a `ga.Graph`, also where the edges seem to have a direction, as from buyers to products.
[Two kinds of things in one table](../two-kinds.md) shows how to go from a table to answers.

To project a graph onto one side, use [`project`](links.md#similar-nodes). For a matrix with a row for
each node of that side, use `node_similarity`, which can also keep only the best of each node.

{{ reference("bipartite") }}
