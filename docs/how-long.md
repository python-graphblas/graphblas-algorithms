---
title: How long does it take?
description: "Seconds for PageRank, shortest paths, communities, flows and more on graphs with a million edges, what takes long, and what to ask instead in a large graph."
---

# How long does it take?

Most functions are quick: at least two thirds of the library's take less than a second on each of three graphs with
400,000 to a million edges. Here are seconds for those used most, for the first call on a graph, with four threads of an
Apple M5 Pro in December 2026. The road map is a grid of 250,000 places. The people are as many, with 2.5 million links,
and a few of them have very many. Only the paths use weights, and where it says so:

| Function                                                | Road map                    | People |
| ------------------------------------------------------- | --------------------------- | ------ |
| `ga.shortest_path`                                      | 0.03                        | 0.1    |
| The same with `weighted=False`                          | 0.02                        | 0.0009 |
| `ga.distance_from` one place, to all                    | 0.03                        | 0.08   |
| `ga.distances` from 20 places                           | 0.5                         | 0.8    |
| `ga.pagerank`                                           | 0.01                        | 0.02   |
| `ga.component_labels`                                   | 0.002                       | 0.003  |
| `ga.core_number`                                        | 0.01                        | 0.06   |
| `ga.clustering`                                         | 0.005                       | 0.09   |
| `ga.approximate_harmonic_centrality`                    | 1.4                         | 0.04   |
| `ga.k_truss(G, 4)`                                      | 0.004                       | 0.2    |
| `ga.local_cluster` around one node                      | 0.006                       | 0.004  |
| `ga.label_propagation`                                  | 0.2                         | 0.6    |
| `ga.eigenvector_centrality`, `ga.hits`                  | No answer after 1,000 steps | 0.2    |
| `ga.betweenness_centrality` with 100 nodes as `sources` | 1.3                         | 1      |
| The same with weights                                   | 8                           | 14     |
| `ga.edge_betweenness_centrality` with 100 nodes         | 3                           | 2      |

- **From every node.** With 10,000 people and 100,000 links, `ga.closeness_centrality` and `ga.harmonic_centrality` took
  0.025 seconds, and `ga.betweenness_centrality` 3. With weights that was 5 seconds, and 24, so say `weighted=False` if
  steps will do. A graph ten times as large takes about a hundred times as long.
- **Ends of a path.** `targets` in `ga.distances` saves memory. It saves time only where they are near the
  starts.
- **Flows.** `ga.maximum_flow` between two nodes of a graph with a million edges took 0.1 seconds if the edges are
  random, and up to 0.8 in a road-like grid. From one side of a grid to the other, 360,000 edges took 4.5 seconds.
- **The weakest place.** With 100,000 nodes and a million random edges, `ga.edge_connectivity` of the whole graph took
  0.6 seconds and `ga.node_connectivity` 2.4. Between two nodes, both took less than 0.2 seconds. By nodes, a dense
  graph takes long for its size: 1.7 seconds for 1,000 nodes with 100 neighbors each.
- **Every path.** `ga.all_simple_paths` can go on forever: 12 places that are all linked have 10 million paths between
  any two. Give it a `cutoff`, the most edges a path may have.
- **Others that take long.** On the three graphs with up to a million edges, `ga.rewire` and `ga.local_efficiency` took
  up to 6 seconds, and `ga.cycle_basis` up to 2.4.

## Functions for small graphs

Some functions search from every node, or have a number for every pair of nodes. That is fine for a few thousand nodes.
In a large graph, ask for less, or for an estimate. Here `some` is a random sample of the nodes, such as
`random.sample(list(G), 100)`:

- **`ga.closeness_centrality`, `ga.harmonic_centrality`, `ga.betweenness_centrality`,
  `ga.edge_betweenness_centrality`.** Ask for some nodes, or estimate them all from a sample, as in
  [Important nodes](important.md#in-a-large-graph).
- **`ga.diameter`, `ga.radius`, `ga.center`, `ga.periphery`.** Try them if the graph is undirected: on a road-like grid
  of half a million places they took up to 0.3 seconds without weights, and `ga.diameter` 4.3 with them. If it is
  directed, or its nodes are much alike, as in a random graph, they search from every node. `ga.approximate_diameter(G)`
  is quick, never too high, and at least half of the diameter.
- **`ga.eccentricity`.** For some nodes, `ga.eccentricity(G, nodes=some)`.
- **`ga.average_shortest_path_length`, `ga.wiener_index`.** If every node can reach every other, an estimate of the
  first is `ga.distances(G, some).reduce_scalar("mean").value`. The second is that times
  `len(G) * (len(G) - 1) / 2`, without the `/ 2` if the graph is directed.
- **`ga.sigma`.** It searches from every node of 11 graphs. With `samples=1` there are only two, but in a sparse graph
  the value can then be twice what it should be, or infinite.
- **`ga.global_efficiency`, `ga.harmonic_diameter`.** An estimate of the first is
  `ga.approximate_harmonic_centrality(G).centrality.reduce("mean").value / (len(G) - 1)`. The second is 1 divided by it.
- **`ga.distances`, `ga.all_pairs_shortest_path`, `ga.all_pairs_lengths_and_paths`,
  `ga.floyd_warshall_predecessor_and_distance`.** Ask for what you need: `ga.distances(G, some)`,
  `ga.distance_from(G, [node])`, `ga.lengths_and_paths(G, [node])` or `ga.shortest_path(G, start, end)`.
- **`ga.all_pairs_effective_resistance`.** For one pair, `ga.effective_resistance(G, start, end)`.
- **`ga.transitive_closure`.** `ga.descendants(G, node)` or `ga.has_path(G, start, end)`.
- **`ga.lowest_common_ancestors`.** For some pairs, `ga.lowest_common_ancestors(G, starts, ends)`, with two lists.
- **`ga.simrank_similarity`.** `ga.node_similarity(G, nodes=some, top_k=10)` is another measure, which compares only
  neighbors.

Most of the others that are "for small graphs" by the [API reference](reference/index.md) have no such way around:
`ga.load_centrality`, `ga.closeness_vitality`, `ga.current_flow_betweenness_centrality`, `ga.subgraph_centrality`,
`ga.number_of_spanning_trees` and `ga.laplacian_spectrum`, for example. `ga.number_of_walks` is quick only for a few
steps. Those that need a dense matrix of all the nodes raise `MemoryError` at once if it cannot fit.
