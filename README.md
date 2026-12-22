![GraphBLAS Algorithms](https://raw.githubusercontent.com/python-graphblas/graphblas-algorithms/main/docs/_static/img/logo-name-medium.svg)
<br>
[![conda-forge](https://img.shields.io/conda/vn/conda-forge/graphblas-algorithms.svg)](https://anaconda.org/conda-forge/graphblas-algorithms)
[![pypi](https://img.shields.io/pypi/v/graphblas-algorithms.svg)](https://pypi.python.org/pypi/graphblas-algorithms/)
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/graphblas-algorithms)](https://pypi.python.org/pypi/graphblas-algorithms/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://github.com/python-graphblas/graphblas-algorithms/blob/main/LICENSE)
<br>
[![Tests](https://github.com/python-graphblas/graphblas-algorithms/workflows/Tests/badge.svg?branch=main)](https://github.com/python-graphblas/graphblas-algorithms/actions)
[![Coverage](https://codecov.io/gh/python-graphblas/graphblas-algorithms/branch/main/graph/badge.svg)](https://codecov.io/gh/python-graphblas/graphblas-algorithms)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.7329185.svg)](https://doi.org/10.5281/zenodo.7329185)
[![Discord](https://img.shields.io/badge/Chat-Discord-blue)](https://discord.com/invite/vur45CbwMz)

<!--- [![Docs](https://readthedocs.org/projects/graphblas-algorithms/badge/?version=latest)](https://graphblas-algorithms.readthedocs.io/en/latest/) --->

`graphblas-algorithms` is a collection of GraphBLAS algorithms written using
[`python-graphblas`](https://python-graphblas.readthedocs.io/en/latest/).
It may be used directly or as an experimental
[backend to NetworkX](https://networkx.org/documentation/stable/reference/classes/index.html#backends).

Why use GraphBLAS Algorithms? Because it is _fast_, _flexible_, and _familiar_ by using the NetworkX API.

Are we missing any [algorithms](#plugin-algorithms) that you want?
[Please let us know!](https://github.com/python-graphblas/graphblas-algorithms/issues)
Or [help us add them](#contributing).
<br>
<img src="https://raw.githubusercontent.com/python-graphblas/graphblas-algorithms/main/docs/_static/img/graphblas-vs-networkx.png" alt="GraphBLAS vs NetworkX" title="Even faster than scipy.sparse!" width="640" />
<br>
<img src="https://raw.githubusercontent.com/python-graphblas/graphblas-algorithms/main/docs/_static/img/graphblas-vs-igraph.png" alt="GraphBLAS vs igraph" title="igraph may use different algorithms for PageRank" width="600" />

### Installation

```
conda install -c conda-forge graphblas-algorithms
```

```
pip install graphblas-algorithms
```

graphblas-algorithms depends on scipy: python-graphblas converts a NetworkX graph through a scipy
sparse array, and `adjacency_matrix`, `laplacian_matrix`, `normalized_laplacian_matrix`,
`bethe_hessian_matrix` and `tournament_matrix` return scipy sparse arrays.

## Basic Usage

Build a graph from arrays of edges.

```python
import graphblas_algorithms as ga

source = [0, 0, 1, 2, 2, 3]
target = [1, 3, 0, 0, 1, 2]
weight = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
G = ga.DiGraph.from_coo(source, target, weight)
```

Use `ga.Graph` for an undirected graph, and give each edge once. If you already have a square
[`gb.Matrix`](https://python-graphblas.readthedocs.io/en/stable/api_reference/collections.html),
`ga.DiGraph(M)` wraps it without a copy, `M[i, j]` being the edge from `i` to `j`. `ga.Graph(M)`
does too, and needs a symmetric matrix.

Then call an algorithm.

```python
hubs, authorities = ga.hits(G)
```

When the result is a value per node, a `gb.Vector` will be returned.
In the case of [HITS](https://en.wikipedia.org/wiki/HITS_algorithm),
two Vectors are returned representing the hubs and authorities values.

Algorithms whose result is a subgraph will return `ga.Graph`.

## Plugin for NetworkX

When both `networkx` and `graphblas-algorithms` are installed in an
environment, calls to NetworkX algorithms can be dispatched to the
equivalent version in `graphblas-algorithms`.

### Dispatch Example

```python
import networkx as nx
import graphblas_algorithms as ga

# Generate a random graph (5000 nodes, 1_000_000 edges)
G = nx.erdos_renyi_graph(5000, 0.08)

# Explicitly convert to ga.Graph
G2 = ga.Graph.from_networkx(G)

# Pass G2 to NetworkX's k_truss
T5 = nx.k_truss(G2, 5)
```

`G2` is not a `nx.Graph`, but it does have an attribute
`__networkx_backend__ = "graphblas"`. This tells NetworkX to
dispatch the k_truss call to graphblas-algorithms. That link
exists because graphblas-algorithms registers itself under
the "networkx.backends" entry point group.

The result `T5` is a `ga.Graph` representing the 5-truss structure of the
original graph. To convert to a NetworkX Graph, use:

```python
T5.to_networkx()
```

A `ga.Graph` can also be read as it is. It has `nodes`, `edges`, `adj`, `degree` and the other
attributes and methods that read a `nx.Graph`, but none that change one. Its nodes can have
attributes, which NetworkX's functions set and read:

```python
nx.set_node_attributes(T5, nx.pagerank(T5), "rank")
T5.nodes[0]["rank"]
```

Note that even with the conversions to and from `ga.Graph`, this example still runs 10x
faster than using the native NetworkX k-truss implementation. Speed improvements scale
with graph size, so larger graphs will see an even larger speed-up relative to NetworkX.

### Converting once

Converting an `nx.Graph` reads every edge in Python, which can take longer than the algorithm.
Pay for it once. NetworkX caches the converted graph and uses it again, until you change the graph
through its methods:

```python
nx.config.warnings_to_ignore.add("cache")  # do not warn about each use of the cache

G = nx.karate_club_graph()
nx.pagerank(G, backend="graphblas")  # converts G
nx.pagerank(G, backend="graphblas", alpha=0.9)  # uses the converted graph again
```

Or skip the `nx.Graph`. NetworkX functions accept a `ga.Graph` made from a Matrix, whose values
they read as the edge attribute "weight":

```python
A = gb.io.from_scipy_sparse(scipy_array)
nx.pagerank(ga.DiGraph(A))
```

### Plugin Algorithms

The following NetworkX algorithms have been implemented
by graphblas-algorithms and can be used following the
dispatch pattern shown above.

[//]: # "Begin auto-generated code"

```
graphblas_algorithms.nxapi
├── assortativity
│   ├── connectivity
│   │   └── average_degree_connectivity
│   ├── correlation
│   │   ├── attribute_assortativity_coefficient
│   │   ├── degree_assortativity_coefficient
│   │   ├── degree_pearson_correlation_coefficient
│   │   └── numeric_assortativity_coefficient
│   ├── mixing
│   │   ├── attribute_mixing_dict
│   │   ├── attribute_mixing_matrix
│   │   ├── degree_mixing_dict
│   │   └── degree_mixing_matrix
│   ├── neighbor_degree
│   │   └── average_neighbor_degree
│   └── pairs
│       ├── node_attribute_xy
│       └── node_degree_xy
├── bipartite
│   ├── basic
│   │   ├── color
│   │   ├── density
│   │   ├── is_bipartite
│   │   ├── is_bipartite_node_set
│   │   └── sets
│   ├── cluster
│   │   ├── average_clustering (bipartite_average_clustering)
│   │   ├── butterflies
│   │   ├── latapy_clustering
│   │   └── robins_alexander_clustering
│   └── redundancy
│       └── node_redundancy
├── boundary
│   ├── edge_boundary
│   └── node_boundary
├── bridges
│   ├── bridges
│   ├── has_bridges
│   └── local_bridges
├── centrality
│   ├── betweenness
│   │   ├── betweenness_centrality
│   │   └── edge_betweenness_centrality
│   ├── betweenness_subset
│   │   ├── betweenness_centrality_subset
│   │   └── edge_betweenness_centrality_subset
│   ├── closeness
│   │   └── closeness_centrality
│   ├── degree_alg
│   │   ├── degree_centrality
│   │   ├── in_degree_centrality
│   │   └── out_degree_centrality
│   ├── eigenvector
│   │   └── eigenvector_centrality
│   ├── group
│   │   ├── group_closeness_centrality
│   │   ├── group_degree_centrality
│   │   ├── group_in_degree_centrality
│   │   └── group_out_degree_centrality
│   ├── harmonic
│   │   └── harmonic_centrality
│   ├── katz
│   │   └── katz_centrality
│   ├── laplacian
│   │   └── laplacian_centrality
│   ├── load
│   │   └── newman_betweenness_centrality
│   └── reaching
│       ├── global_reaching_centrality
│       └── local_reaching_centrality
├── classes
│   └── function
│       ├── get_node_attributes
│       ├── number_of_selfloops
│       ├── remove_node_attributes
│       └── set_node_attributes
├── cluster
│   ├── average_clustering
│   ├── clustering
│   ├── generalized_degree
│   ├── square_clustering
│   ├── transitivity
│   └── triangles
├── community
│   ├── community_utils
│   │   ├── is_cover
│   │   └── is_partition
│   └── quality
│       ├── inter_community_edges
│       ├── inter_community_non_edges
│       ├── intra_community_edges
│       ├── modularity
│       ├── overlapping_modularity
│       └── partition_quality
├── components
│   ├── attracting
│   │   ├── attracting_components
│   │   ├── is_attracting_component
│   │   └── number_attracting_components
│   ├── biconnected
│   │   ├── articulation_points
│   │   ├── biconnected_component_edges
│   │   ├── biconnected_components
│   │   └── is_biconnected
│   ├── connected
│   │   ├── connected_components
│   │   ├── is_connected
│   │   ├── node_connected_component
│   │   └── number_connected_components
│   ├── semiconnected
│   │   └── is_semiconnected
│   ├── strongly_connected
│   │   ├── condensation
│   │   ├── is_strongly_connected
│   │   ├── kosaraju_strongly_connected_components
│   │   ├── number_strongly_connected_components
│   │   └── strongly_connected_components
│   └── weakly_connected
│       ├── is_weakly_connected
│       ├── number_weakly_connected_components
│       └── weakly_connected_components
├── core
│   ├── core_number
│   ├── k_core
│   ├── k_corona
│   ├── k_crust
│   ├── k_shell
│   ├── k_truss
│   └── onion_layers
├── cuts
│   ├── boundary_expansion
│   ├── conductance
│   ├── cut_size
│   ├── edge_expansion
│   ├── mixing_expansion
│   ├── node_expansion
│   ├── normalized_cut_size
│   └── volume
├── cycles
│   └── girth
├── dag
│   ├── ancestors
│   ├── dag_longest_path
│   ├── dag_longest_path_length
│   ├── descendants
│   ├── has_cycle
│   ├── is_aperiodic
│   ├── is_directed_acyclic_graph
│   ├── topological_generations
│   ├── topological_sort
│   ├── transitive_closure
│   ├── transitive_closure_dag
│   └── transitive_reduction
├── distance_measures
│   ├── center
│   ├── diameter
│   ├── eccentricity
│   ├── harmonic_diameter
│   ├── periphery
│   └── radius
├── distance_regular
│   ├── intersection_array
│   ├── is_distance_regular
│   └── is_strongly_regular
├── dominating
│   └── is_dominating_set
├── efficiency_measures
│   ├── efficiency
│   ├── global_efficiency
│   └── local_efficiency
├── euler
│   ├── eulerian_circuit
│   ├── eulerian_path
│   ├── has_eulerian_path
│   ├── is_eulerian
│   └── is_semieulerian
├── generators
│   └── ego
│       └── ego_graph
├── hierarchy
│   └── flow_hierarchy
├── isolate
│   ├── is_isolate
│   ├── isolates
│   └── number_of_isolates
├── isomorphism
│   └── isomorph
│       ├── fast_could_be_isomorphic
│       └── faster_could_be_isomorphic
├── linalg
│   ├── bethehessianmatrix
│   │   └── bethe_hessian_matrix
│   ├── graphmatrix
│   │   └── adjacency_matrix
│   ├── laplacianmatrix
│   │   ├── laplacian_matrix
│   │   └── normalized_laplacian_matrix
│   └── modularitymatrix
│       ├── directed_modularity_matrix
│       └── modularity_matrix
├── link_analysis
│   ├── hits_alg
│   │   └── hits
│   └── pagerank_alg
│       ├── google_matrix
│       └── pagerank
├── link_prediction
│   ├── adamic_adar_index
│   ├── cn_soundarajan_hopcroft
│   ├── common_neighbor_centrality
│   ├── jaccard_coefficient
│   ├── preferential_attachment
│   ├── ra_index_soundarajan_hopcroft
│   ├── resource_allocation_index
│   └── within_inter_cluster
├── lowest_common_ancestors
│   └── lowest_common_ancestor
├── moral
│   └── moral_graph
├── operators
│   ├── binary
│   │   ├── compose
│   │   ├── difference
│   │   ├── disjoint_union
│   │   ├── full_join
│   │   ├── intersection
│   │   ├── symmetric_difference
│   │   └── union
│   └── unary
│       ├── complement
│       └── reverse
├── reciprocity
│   ├── overall_reciprocity
│   └── reciprocity
├── regular
│   ├── is_k_regular
│   └── is_regular
├── richclub
│   └── rich_club_coefficient
├── shortest_paths
│   ├── dense
│   │   ├── floyd_warshall
│   │   ├── floyd_warshall_numpy
│   │   └── floyd_warshall_predecessor_and_distance
│   ├── generic
│   │   ├── average_shortest_path_length
│   │   ├── has_path
│   │   ├── shortest_path
│   │   └── shortest_path_length
│   ├── unweighted
│   │   ├── all_pairs_shortest_path
│   │   ├── all_pairs_shortest_path_length
│   │   ├── predecessor
│   │   ├── single_source_shortest_path
│   │   ├── single_source_shortest_path_length
│   │   ├── single_target_shortest_path
│   │   └── single_target_shortest_path_length
│   └── weighted
│       ├── all_pairs_bellman_ford_path
│       ├── all_pairs_bellman_ford_path_length
│       ├── all_pairs_dijkstra
│       ├── all_pairs_dijkstra_path
│       ├── all_pairs_dijkstra_path_length
│       ├── bellman_ford_path
│       ├── bellman_ford_path_length
│       ├── bidirectional_dijkstra
│       ├── dijkstra_path
│       ├── dijkstra_path_length
│       ├── johnson
│       ├── multi_source_dijkstra
│       ├── multi_source_dijkstra_path
│       ├── multi_source_dijkstra_path_length
│       ├── negative_edge_cycle
│       ├── single_source_bellman_ford
│       ├── single_source_bellman_ford_path
│       ├── single_source_bellman_ford_path_length
│       ├── single_source_dijkstra
│       ├── single_source_dijkstra_path
│       └── single_source_dijkstra_path_length
├── similarity
│   └── simrank_similarity
├── simple_paths
│   └── is_simple_path
├── smetric
│   └── s_metric
├── structuralholes
│   ├── constraint
│   ├── effective_size
│   └── mutual_weight
├── tournament
│   ├── is_tournament
│   ├── score_sequence
│   └── tournament_matrix
├── traversal
│   ├── breadth_first_search
│   │   ├── bfs_edges
│   │   ├── bfs_labeled_edges
│   │   ├── bfs_layers
│   │   ├── bfs_successors
│   │   ├── bfs_tree
│   │   └── descendants_at_distance
│   └── edgebfs
│       └── edge_bfs
├── tree
│   ├── mst
│   │   ├── maximum_spanning_edges
│   │   ├── maximum_spanning_tree
│   │   ├── minimum_spanning_edges
│   │   └── minimum_spanning_tree
│   └── recognition
│       ├── is_arborescence
│       ├── is_branching
│       ├── is_forest
│       └── is_tree
├── triads
│   ├── is_triad
│   └── triadic_census
├── vitality
│   └── closeness_vitality
├── walks
│   └── number_of_walks
└── wiener
    ├── gutman_index
    ├── hyper_wiener_index
    ├── schultz_index
    └── wiener_index
```

[//]: # "End auto-generated code"

## Contributing

Contributions are welcome, from bug reports to new algorithms, and so is the help of coding agents.
[CONTRIBUTING.md](https://github.com/python-graphblas/graphblas-algorithms/blob/main/CONTRIBUTING.md)
says how to set up and what we look for, and
[AGENTS.md](https://github.com/python-graphblas/graphblas-algorithms/blob/main/AGENTS.md) is the short
guide to the code, for agents and people alike.
