---
render_macros: true
---

# Algorithms

The NetworkX functions this backend implements. The first column links to NetworkX's documentation
and the second to the library function that does the work, where there is one with the same name.

In the notes, "left to NetworkX" means this backend declines the call: NetworkX runs its own code
for an `nx.Graph`, and a GraphBLAS graph gets `NotImplementedError`. See
[When something is not supported](networkx.md#when-something-is-not-supported).

{{ algorithms() }}
