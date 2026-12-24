"""What the `Dispatcher` offers, for the tests that walk every dispatched name."""


def dispatcher_functions(*, every=False):
    """The algorithms the `Dispatcher` offers the running NetworkX, without the protocol hooks.

    A name this NetworkX predates is left out, since it has nothing to compare with;
    `_nx_graphblas.core.get_functions` has every name. So are the few that take no graph and make
    one, unless `every` is true.
    """
    from networkx.utils.backends import _registered_algorithms

    from _nx_graphblas.core import get_functions

    return {
        key: val
        for key, val in get_functions().items()
        if key in _registered_algorithms and (every or _registered_algorithms[key].graphs)
    }


# The graphs the calls below are made on. Each carries graph attributes, and each but the
# tournament and the cycle an isolated node: neither is visible in a graph that is only its edges.
_SQUARE = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 3)]
_CYCLE = [(0, 1), (1, 2), (2, 3), (3, 0)]  # bipartite and Eulerian
_DAG = [(0, 1), (0, 2), (1, 3), (2, 3)]
_DIRECTED_KINDS = {"directed", "plain directed", "tournament", "dag", "plain dag"}
_UNWEIGHTED_KINDS = {"plain", "plain directed", "plain dag", "labeled"}

# Placeholders for the second graph a binary operator takes, replaced when the call is made.
SECOND = "<the second graph, over the same nodes>"
SECOND_DISJOINT = "<the second graph, over nodes of its own>"
# In place of the first graph too: the call takes a list of graphs
BOTH = "<a list of two graphs over the same nodes>"
BOTH_DISJOINT = "<a list of two graphs over nodes of their own>"


def make_graph(kind, *, shift=0, drop=0, label="first"):
    """A small NetworkX graph of `kind`: weighted unless "plain", directed unless undirected."""
    import networkx as nx

    if kind == "tournament":
        edges = _SQUARE  # exactly one edge per pair, which is what a tournament is
    elif kind == "cycle":
        edges = _CYCLE
    elif kind in {"dag", "plain dag"}:
        edges = _DAG
    elif kind in _DIRECTED_KINDS:
        edges = _SQUARE + [(v, u) for u, v in _SQUARE]
    else:
        edges = _SQUARE
    edges = [(u + shift, v + shift) for u, v in edges]
    if drop:
        edges = edges[: len(edges) - drop]
    G = nx.DiGraph() if kind in _DIRECTED_KINDS else nx.Graph()
    if kind in _UNWEIGHTED_KINDS:
        G.add_edges_from(edges)
    else:
        G.add_weighted_edges_from((u, v, float(i + 2)) for i, (u, v) in enumerate(edges))
    if kind not in {"tournament", "cycle"}:  # neither can have an isolated node
        G.add_node(4 + shift)
    if kind == "labeled":
        G.nodes[0]["label"] = "red"
    G.graph.update({"name": label, "extra": [1, 2], label: True})
    return G


def call_args(kind, args):
    """The graph and arguments for one call; fresh graphs, since NetworkX caches conversions."""
    G = make_graph(kind)
    built = []
    if args[:1] == (BOTH,):
        G, args = [G, make_graph(kind, drop=1, label="second")], args[1:]
    elif args[:1] == (BOTH_DISJOINT,):
        G, args = [G, make_graph(kind, shift=10, label="second")], args[1:]
    for arg in args:
        if arg is SECOND:
            built.append(make_graph(kind, drop=1, label="second"))
        elif arg is SECOND_DISJOINT:
            built.append(make_graph(kind, shift=10, label="second"))
        else:
            built.append(arg)
    return G, tuple(built)


# How to call each dispatched name once: (graph kind, arguments after the graph). The graphs
# are small and the arguments dull: what the tests read is the kind of object that comes back.
CALLS = {
    "adamic_adar_index": ("undirected", ([(0, 1), (0, 4)],)),
    "adjacency_matrix": ("undirected", ()),
    "adjacency_spectrum": ("undirected", ()),
    "algebraic_connectivity": ("cycle", ()),
    "all_simple_edge_paths": ("undirected", (0, 2)),
    "all_simple_paths": ("undirected", (0, 2)),
    "astar_path": ("undirected", (0, 2)),
    "astar_path_length": ("undirected", (0, 2)),
    "bethe_hessian_spectrum": ("plain", ()),
    "current_flow_betweenness_centrality": ("cycle", ()),
    "current_flow_closeness_centrality": ("cycle", ()),
    "edge_current_flow_betweenness_centrality": ("cycle", ()),
    "laplacian_spectrum": ("undirected", ()),
    "magnetic_spectrum": ("directed", ()),
    "modularity_spectrum": ("undirected", ()),
    "normalized_laplacian_spectrum": ("undirected", ()),
    "all_pairs_all_shortest_paths": ("undirected", ()),
    "all_pairs_bellman_ford_path": ("undirected", ()),
    "all_pairs_bellman_ford_path_length": ("undirected", ()),
    "all_pairs_dijkstra": ("undirected", ()),
    "all_pairs_dijkstra_path": ("undirected", ()),
    "all_pairs_dijkstra_path_length": ("undirected", ()),
    "all_pairs_shortest_path": ("undirected", ()),
    "all_pairs_shortest_path_length": ("undirected", ()),
    "all_shortest_paths": ("undirected", (0, 2)),
    "ancestors": ("dag", (3,)),
    "antichain_width": ("dag", ()),
    "approximate_diameter": ("cycle", ()),  # 2 whatever the random start
    "articulation_points": ("undirected", ()),
    "asyn_lpa_communities": ("undirected", ()),
    "attracting_components": ("dag", ()),
    "attribute_assortativity_coefficient": ("undirected", ("colour",)),
    "attribute_mixing_dict": ("undirected", ("colour",)),
    "attribute_mixing_matrix": ("undirected", ("colour",)),
    "average_clustering": ("undirected", ()),
    "average_degree_connectivity": ("undirected", ()),
    "average_neighbor_degree": ("undirected", ()),
    # Raises on a graph in pieces, as `center` and its kin below do.
    "average_shortest_path_length": ("tournament", ()),
    "bellman_ford_path": ("undirected", (0, 2)),
    "bellman_ford_path_length": ("undirected", (0, 2)),
    "bellman_ford_predecessor_and_distance": ("undirected", (0,)),
    "bethe_hessian_matrix": ("plain", ()),
    "betweenness_centrality": ("undirected", ()),
    "betweenness_centrality_subset": ("undirected", ([0, 1], [2, 3])),
    "bfs_edges": ("undirected", (0,)),
    "bfs_labeled_edges": ("directed", ([0, 2],)),
    "bfs_layers": ("undirected", ([0],)),
    "bfs_successors": ("undirected", (0,)),
    "biconnected_component_edges": ("undirected", ()),
    "biconnected_components": ("undirected", ()),
    "bfs_tree": ("directed", (0, True)),
    "bidirectional_dijkstra": ("undirected", (0, 2)),
    "bidirectional_shortest_path": ("undirected", (0, 2)),
    "biadjacency_matrix": ("cycle", ([0, 2],)),
    "bipartite_average_clustering": ("cycle", ()),
    "bipartite_betweenness_centrality": ("cycle", ([0, 2],)),
    "bipartite_closeness_centrality": ("cycle", ([0, 2],)),
    "bipartite_degree_centrality": ("cycle", ([0, 2],)),
    "bipartite_min_edge_cover": ("cycle", ()),
    "birank": ("cycle", ([0, 2],)),
    "boundary_expansion": ("undirected", ([0, 1],)),
    "bridge_components": ("undirected", ()),
    "bridges": ("undirected", ()),
    "butterflies": ("cycle", ()),
    "center": ("tournament", ()),
    "closeness_centrality": ("undirected", ()),
    "closeness_vitality": ("tournament", ()),
    "clustering": ("undirected", ()),
    "cn_soundarajan_hopcroft": ("undirected", ([],)),
    "collaboration_weighted_projected_graph": ("plain", ([0, 2],)),
    "color": ("cycle", ()),
    "common_neighbor_centrality": ("undirected", ([(0, 1), (0, 4)],)),
    "communicability": ("undirected", ()),
    "communicability_betweenness_centrality": ("undirected", ()),
    "communicability_exp": ("undirected", ()),
    "complement": ("undirected", ()),
    "compose": ("undirected", (SECOND,)),
    "cartesian_product": ("plain", (SECOND,)),
    "compose_all": ("undirected", (BOTH,)),
    "lexicographic_product": ("plain", (SECOND,)),
    "power": ("plain", (2,)),
    "random_reference": ("cycle", ()),
    "sigma": ("cycle", (1, 1)),
    "strong_product": ("plain", (SECOND,)),
    "tensor_product": ("plain", (SECOND,)),
    "condensation": ("directed", ()),
    "conductance": ("undirected", ([0, 1], [2, 3])),
    "connected_components": ("undirected", ()),
    "constraint": ("undirected", ()),
    "contracted_edge": ("cycle", ((0, 1),)),
    "contracted_nodes": ("cycle", (0, 1)),
    "convert_node_labels_to_integers": ("undirected", ()),
    "core_number": ("undirected", ()),
    "cut_size": ("undirected", ([0, 1], [2, 3])),
    "dag_longest_path": ("dag", ()),
    "dag_longest_path_length": ("dag", ()),
    "degree_assortativity_coefficient": ("dag", ()),
    "degree_centrality": ("undirected", ()),
    "degree_mixing_dict": ("undirected", ()),
    "degree_mixing_matrix": ("undirected", ()),
    "degree_pearson_correlation_coefficient": ("dag", ()),
    "density": ("cycle", ([0, 2],)),
    "descendants": ("dag", (0,)),
    "descendants_at_distance": ("dag", (0, 1)),
    "dfs_edges": ("directed", (0,)),
    "dfs_labeled_edges": ("directed", (0,)),
    "dfs_postorder_nodes": ("directed", (0,)),
    "dfs_predecessors": ("directed", (0,)),
    "dfs_preorder_nodes": ("directed", (0,)),
    "dfs_successors": ("directed", (0,)),
    "dfs_tree": ("directed", (0,)),
    "diameter": ("tournament", ()),
    "difference": ("plain", (SECOND,)),
    "dijkstra_path": ("undirected", (0, 2)),
    "dijkstra_path_length": ("undirected", (0, 2)),
    "dijkstra_predecessor_and_distance": ("undirected", (0,)),
    "directed_combinatorial_laplacian_matrix": ("directed", ()),
    "directed_laplacian_matrix": ("directed", ()),
    "directed_modularity_matrix": ("directed", ()),
    "disjoint_union": ("undirected", (SECOND_DISJOINT,)),
    "disjoint_union_all": ("undirected", (BOTH_DISJOINT,)),
    "dominating_set": ("undirected", ()),
    "eccentricity": ("tournament", ()),
    "edge_betweenness_centrality": ("undirected", ()),
    "edge_betweenness_centrality_subset": ("undirected", ([0, 1], [2, 3])),
    "edge_bfs": ("directed", (0, "ignore")),
    "edge_boundary": ("undirected", ([0, 1], [2, 3], True)),
    "edge_connectivity": ("undirected", ()),
    "edge_disjoint_paths": ("undirected", (0, 2)),
    "edge_expansion": ("undirected", ([0, 1], [2, 3])),
    "effective_size": ("undirected", ()),
    "efficiency": ("undirected", (0, 2)),
    "ego_graph": ("undirected", (0,)),
    "line_graph": ("undirected", ()),
    "effective_graph_resistance": ("cycle", ()),
    "eigenvector_centrality": ("undirected", ()),
    "eigenvector_centrality_numpy": ("cycle", ()),
    "eppstein_matching": ("cycle", ([0, 2],)),
    "eulerian_circuit": ("cycle", ()),
    "eulerian_path": ("cycle", ()),
    "fast_could_be_isomorphic": ("undirected", (SECOND,)),
    "fast_label_propagation_communities": ("directed", ()),
    "faster_could_be_isomorphic": ("undirected", (SECOND,)),
    "cycle_basis": ("undirected", ()),
    "fiedler_vector": ("cycle", ()),
    "find_cycle": ("cycle", ()),
    "flow_hierarchy": ("directed", ("weight",)),
    "floyd_warshall": ("undirected", ()),
    "floyd_warshall_numpy": ("undirected", ()),
    "floyd_warshall_predecessor_and_distance": ("undirected", ()),
    "floyd_warshall_tree": ("undirected", ()),
    "full_join": ("undirected", (SECOND_DISJOINT,)),
    "generalized_degree": ("undirected", ()),
    "generic_bfs_edges": ("undirected", (0,)),
    "generic_weighted_projected_graph": ("plain", ([0, 2],)),
    "get_edge_attributes": ("undirected", ("weight",)),
    "get_node_attributes": ("undirected", ("colour",)),
    "girth": ("undirected", ()),
    "global_efficiency": ("undirected", ()),
    "global_reaching_centrality": ("directed", ()),
    "google_matrix": ("undirected", ()),
    "greedy_color": ("undirected", ()),
    "group_closeness_centrality": ("undirected", ([0, 1],)),
    "group_degree_centrality": ("undirected", ([0, 1],)),
    "group_in_degree_centrality": ("directed", ([0, 1],)),
    "group_out_degree_centrality": ("directed", ([0, 1],)),
    "gutman_index": ("undirected", ()),
    "harmonic_centrality": ("undirected", ()),
    "harmonic_diameter": ("undirected", ()),
    "harmonic_function": ("labeled", ()),
    "has_bridges": ("undirected", ()),
    "has_cycle": ("dag", ()),
    "has_eulerian_path": ("cycle", ()),
    "has_path": ("undirected", (0, 2)),
    "hits": ("directed", ()),
    "hopcroft_karp_matching": ("cycle", ([0, 2],)),
    "hyper_wiener_index": ("undirected", ()),
    "in_degree_centrality": ("directed", ()),
    "incidence_matrix": ("undirected", (None, [(1, 0), (2, 3)])),
    "inter_community_edges": ("undirected", ([{0, 1}, {2, 3, 4}],)),
    "inter_community_non_edges": ("undirected", ([{0, 1}, {2, 3, 4}],)),
    "intersection": ("plain", (SECOND,)),
    "intersection_all": ("plain", (BOTH,)),
    "intersection_array": ("cycle", ()),
    "intra_community_edges": ("undirected", ([{0, 1}, {2, 3, 4}],)),
    "is_aperiodic": ("tournament", ()),
    "is_arborescence": ("dag", ()),
    "is_attracting_component": ("directed", ()),
    "is_biconnected": ("undirected", ()),
    "is_bipartite": ("cycle", ()),
    "is_bipartite_node_set": ("cycle", ([0, 2],)),
    "is_branching": ("dag", ()),
    "is_connected": ("undirected", ()),
    "is_cover": ("undirected", ([{0, 1, 2}, {2, 3, 4}],)),
    "is_distance_regular": ("cycle", ()),
    "is_connected_dominating_set": ("undirected", ([0, 1],)),
    "is_directed_acyclic_graph": ("dag", ()),
    "is_dominating_set": ("undirected", ([0, 1],)),
    "is_empty": ("undirected", ()),
    "is_eulerian": ("cycle", ()),
    "is_forest": ("undirected", ()),
    "is_isolate": ("undirected", (4,)),
    "is_edge_cover": ("undirected", ([(0, 1), (2, 3)],)),
    "is_k_regular": ("undirected", (3,)),
    "is_matching": ("undirected", ([(0, 1), (2, 3)],)),
    "is_maximal_matching": ("undirected", ([(0, 1), (2, 3)],)),
    "is_perfect_matching": ("undirected", ([(0, 1), (2, 3)],)),
    "is_negatively_weighted": ("undirected", ()),
    "is_partition": ("undirected", ([{0, 1}, {2, 3, 4}],)),
    "is_regular": ("undirected", ()),
    "is_semiconnected": ("dag", ()),
    "is_semieulerian": ("cycle", ()),
    "is_simple_path": ("undirected", ([0, 1, 2],)),
    "is_strongly_connected": ("directed", ()),
    "is_strongly_regular": ("cycle", ()),
    "is_tournament": ("tournament", ()),
    "is_tree": ("undirected", ()),
    "is_triad": ("tournament", ()),
    "is_weakly_connected": ("directed", ()),
    "is_weighted": ("undirected", ()),
    "isolates": ("undirected", ()),
    "jaccard_coefficient": ("undirected", ([(0, 1), (0, 4)],)),
    "johnson": ("undirected", ()),
    "k_core": ("undirected", ()),
    # At k = 3 these keep edges, where a carried weight can be seen.
    "k_corona": ("undirected", (3,)),
    "k_crust": ("undirected", (3,)),
    "k_edge_components": ("undirected", (2,)),
    "k_edge_subgraphs": ("undirected", (2,)),
    "k_shell": ("undirected", ()),
    "k_truss": ("undirected", (3,)),
    "katz_centrality": ("undirected", ()),
    "katz_centrality_numpy": ("undirected", ()),
    "kemeny_constant": ("cycle", ()),
    "laplacian_centrality": ("undirected", ()),
    "kosaraju_strongly_connected_components": ("dag", ()),
    "label_propagation_communities": ("undirected", ()),
    "laplacian_matrix": ("undirected", ()),
    "magnetic_laplacian_matrix": ("directed", ()),
    "latapy_clustering": ("cycle", ()),
    "local_and_global_consistency": ("labeled", ()),
    "local_bridges": ("undirected", ()),
    "local_constraint": ("directed", (0, 1)),
    "local_edge_connectivity": ("undirected", (0, 2)),
    "local_efficiency": ("undirected", ()),
    "local_node_connectivity": ("undirected", (0, 2)),
    "local_reaching_centrality": ("directed", (0,)),
    "lowest_common_ancestor": ("dag", (1, 2)),
    "all_pairs_lowest_common_ancestor": ("dag", ()),
    "tree_all_pairs_lowest_common_ancestor": ("dag", (1,)),
    "maximal_independent_set": ("undirected", ([0],)),
    "maximal_matching": ("undirected", ()),
    "maximum_flow": ("directed", (0, 2, "weight")),
    "maximum_flow_value": ("directed", (0, 2, "weight")),
    "boruvka_mst_edges": ("undirected", ()),
    "kruskal_mst_edges": ("undirected", (True,)),
    "prim_mst_edges": ("undirected", (True,)),
    "maximum_spanning_edges": ("undirected", ()),
    "maximum_spanning_tree": ("undirected", ()),
    "minimum_cut": ("directed", (0, 2, "weight")),
    "minimum_cut_value": ("directed", (0, 2, "weight")),
    "minimum_edge_cut": ("undirected", (0, 2)),
    "minimum_node_cut": ("undirected", (0, 2)),
    "minimum_spanning_edges": ("undirected", ()),
    "minimum_spanning_tree": ("undirected", ()),
    "minimum_st_edge_cut": ("undirected", (0, 2)),
    "minimum_st_node_cut": ("undirected", (0, 2)),
    "minimum_weight_full_matching": ("cycle", ([0, 2],)),
    "mixing_expansion": ("undirected", ([0, 1], [2, 3])),
    "modularity": ("undirected", ([{0, 1}, {2, 3, 4}],)),
    "modularity_matrix": ("undirected", ()),
    "moral_graph": ("plain dag", ()),
    "multi_source_dijkstra": ("undirected", ([0, 2],)),
    "multi_source_dijkstra_path": ("undirected", ([0, 2],)),
    "multi_source_dijkstra_path_length": ("undirected", ([0, 2],)),
    "mutual_weight": ("directed", (0, 1)),
    "negative_edge_cycle": ("undirected", ()),
    "node_attribute_xy": ("undirected", ("colour",)),
    "node_boundary": ("undirected", ([0, 1], [2, 3])),
    "newman_betweenness_centrality": ("undirected", ()),
    "node_connected_component": ("undirected", (0,)),
    "node_connectivity": ("undirected", ()),
    "node_degree_xy": ("undirected", ()),
    "node_disjoint_paths": ("undirected", (0, 2)),
    "node_expansion": ("undirected", ([0, 1],)),
    "node_redundancy": ("cycle", ()),
    "normalized_cut_size": ("undirected", ([0, 1], [2, 3])),
    "normalized_laplacian_matrix": ("undirected", ()),
    "normalized_mutual_weight": ("directed", (0, 1)),
    "number_attracting_components": ("dag", ()),
    "number_connected_components": ("undirected", ()),
    "number_of_isolates": ("undirected", ()),
    "number_of_walks": ("directed", (3,)),
    "number_of_selfloops": ("undirected", ()),
    "number_strongly_connected_components": ("dag", ()),
    "number_weakly_connected_components": ("directed", ()),
    "numeric_assortativity_coefficient": ("undirected", ("size", [])),
    "onion_layers": ("undirected", ()),
    "out_degree_centrality": ("directed", ()),
    "number_of_spanning_trees": ("undirected", ()),
    "overall_reciprocity": ("directed", ()),
    "overlap_weighted_projected_graph": ("plain", ([0, 2],)),
    "overlapping_modularity": ("undirected", ([{0, 1, 2}, {2, 3, 4}],)),
    "pagerank": ("undirected", ()),
    "partition_quality": ("undirected", ([{0, 1}, {2, 3, 4}],)),
    "percolation_centrality": ("undirected", ()),
    "periphery": ("tournament", ()),
    "predecessor": ("undirected", (0,)),
    "preferential_attachment": ("undirected", ([(0, 1), (0, 4)],)),
    "projected_graph": ("plain", ([0, 2],)),
    "ra_index_soundarajan_hopcroft": ("undirected", ([],)),
    # By default its node data has graphs, which are equal only if they are the same object
    "quotient_graph": ("undirected", ([{0, 1}, {2, 3, 4}], None, lambda block: {"n": len(block)})),
    "radius": ("tournament", ()),
    "reciprocity": ("directed", ()),
    "relabel_nodes": ("undirected", ({0: 10},)),
    "remove_node_attributes": ("undirected", ("colour",)),
    "resource_allocation_index": ("undirected", ([(0, 1), (0, 4)],)),
    "resistance_distance": ("cycle", ()),
    # Unnormalized: in NetworkX, too few swaps succeed on this graph
    "rich_club_coefficient": ("undirected", (False,)),
    # Unweighted: NetworkX 3.6.1 does not ask for `reverse`'s edge data, so a weighted graph
    # is declined there and answered on 3.7; the version is not what these tests are about.
    "reverse": ("plain directed", ()),
    "robins_alexander_clustering": ("cycle", ()),
    "s_metric": ("undirected", ()),
    "schultz_index": ("undirected", ()),
    "score_sequence": ("tournament", ()),
    "set_node_attributes": ("undirected", ("red", "colour")),
    "sets": ("cycle", ()),
    "simrank_similarity": ("plain", ()),
    "shortest_path": ("undirected", (0,)),
    "shortest_path_length": ("undirected", (0,)),
    "single_source_all_shortest_paths": ("undirected", (0,)),
    "single_source_bellman_ford": ("undirected", (0,)),
    "single_source_bellman_ford_path": ("undirected", (0,)),
    "single_source_bellman_ford_path_length": ("undirected", (0,)),
    "single_source_dijkstra": ("undirected", (0,)),
    "single_source_dijkstra_path": ("undirected", (0,)),
    "single_source_dijkstra_path_length": ("undirected", (0,)),
    "single_source_shortest_path": ("undirected", (0,)),
    "single_source_shortest_path_length": ("undirected", (0,)),
    "single_target_shortest_path": ("undirected", (0,)),
    "single_target_shortest_path_length": ("undirected", (0,)),
    "spectral_bisection": ("cycle", ()),
    "stoer_wagner": ("cycle", ()),
    "spectral_ordering": ("undirected", ()),
    "square_clustering": ("undirected", ()),
    "steiner_tree": ("cycle", ([0, 2],)),
    "estrada_index": ("undirected", ()),
    "strongly_connected_components": ("dag", ()),
    "subgraph_centrality": ("undirected", ()),
    "subgraph_centrality_exp": ("undirected", ()),
    "symmetric_difference": ("plain", (SECOND,)),
    "to_dict_of_lists": ("undirected", ()),
    "to_edgelist": ("undirected", ()),
    "to_numpy_array": ("undirected", ()),
    "to_pandas_adjacency": ("undirected", ()),
    "to_pandas_edgelist": ("undirected", ()),
    "to_scipy_sparse_array": ("undirected", ()),
    "trophic_differences": ("dag", ()),
    "trophic_incoherence_parameter": ("dag", ()),
    "trophic_levels": ("dag", ()),
    "to_vertex_cover": ("cycle", ({0: 1, 1: 0, 2: 3, 3: 2}, [0, 2])),
    "topological_generations": ("dag", ()),
    "topological_sort": ("dag", ()),
    "tournament_matrix": ("tournament", ()),
    "transitive_closure": ("dag", ()),
    "transitive_closure_dag": ("dag", ()),
    "transitive_reduction": ("dag", ()),
    "transitivity": ("undirected", ()),
    "triadic_census": ("directed", ()),
    "triangles": ("undirected", ()),
    "union": ("undirected", (SECOND_DISJOINT,)),
    "union_all": ("undirected", (BOTH_DISJOINT,)),
    "volume": ("undirected", ([0, 1],)),
    "voterank": ("undirected", ()),
    "voronoi_cells": ("undirected", ([0, 1],)),
    "weakly_connected_components": ("directed", ()),
    "weighted_projected_graph": ("plain", ([0, 2],)),
    "wiener_index": ("tournament", ()),
    "within_inter_cluster": ("undirected", ([],)),
}
