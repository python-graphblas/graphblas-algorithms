---
render_macros: true
---

# Bipartite graphs

Call these from `ga.bipartite`, as in `ga.bipartite.density`. NetworkX has them in `nx.bipartite`.

To project a bipartite graph onto one side, pass the matrix with a row for each node of that side to
[`node_similarity`](links.md#similar-nodes) with `method="shared"`.

{{ reference("bipartite") }}
