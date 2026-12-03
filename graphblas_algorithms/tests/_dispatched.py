"""What the `Dispatcher` offers, for the tests that walk every dispatched name."""


def dispatcher_functions():
    """The algorithms the `Dispatcher` offers the running NetworkX, without the protocol hooks.

    A name this NetworkX predates (`_ADDED_IN`) is left out, since it has nothing to compare
    with; `_nx_graphblas.core.get_functions` has every name.
    """
    from networkx.utils.backends import _registered_algorithms

    from _nx_graphblas.core import get_functions

    return {key: val for key, val in get_functions().items() if key in _registered_algorithms}


# The graphs the calls below are made on. Each carries graph attributes, and each but the
# tournament an isolated node: neither is visible in a graph that is only its edges.
_SQUARE = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 3)]
_DAG = [(0, 1), (0, 2), (1, 3), (2, 3)]
_DIRECTED_KINDS = {"directed", "plain directed", "tournament", "dag"}
_UNWEIGHTED_KINDS = {"plain", "plain directed"}

# Placeholders for the second graph a binary operator takes, replaced when the call is made.
SECOND = "<the second graph, over the same nodes>"
SECOND_DISJOINT = "<the second graph, over nodes of its own>"


def make_graph(kind, *, shift=0, drop=0, label="first"):
    """A small NetworkX graph of `kind`: weighted unless "plain", directed unless undirected.

    The "attributed" graph's nodes carry a string "colour" and an int "size".
    """
    import networkx as nx

    if kind == "tournament":
        edges = _SQUARE  # exactly one edge per pair, which is what a tournament is
    elif kind == "dag":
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
    if kind != "tournament":  # a tournament has an edge for every pair, so no isolates
        G.add_node(4 + shift)
    G.graph.update({"name": label, "extra": [1, 2], label: True})
    if kind == "attributed":
        for node in G:
            G.nodes[node].update(colour=["red", "blue"][node % 2], size=node % 3)
    return G


def call_args(kind, args):
    """The graph and arguments for one call; fresh graphs, since NetworkX caches conversions."""
    G = make_graph(kind)
    built = []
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
    "all_pairs_bellman_ford_path_length": ("undirected", ()),
    "all_pairs_shortest_path_length": ("undirected", ()),
    "ancestors": ("dag", (3,)),
    "attribute_assortativity_coefficient": ("attributed", ("colour",)),
    "attribute_mixing_dict": ("attributed", ("colour",)),
    "attribute_mixing_matrix": ("attributed", ("colour",)),
    "average_clustering": ("undirected", ()),
    "average_degree_connectivity": ("undirected", ()),
    "average_neighbor_degree": ("undirected", ()),
    # Raises on a graph in pieces, as `center` and its kin below do.
    "average_shortest_path_length": ("tournament", ()),
    "bellman_ford_path": ("undirected", (0, 2)),
    "bellman_ford_path_length": ("undirected", (0, 2)),
    # Unweighted: the backend declines a weighted graph here (see its `can_run` hook).
    "bethe_hessian_matrix": ("plain", ()),
    "betweenness_centrality": ("undirected", ()),
    "betweenness_centrality_subset": ("undirected", ([0, 1], [2, 3])),
    "bfs_edges": ("undirected", (0,)),
    "bfs_layers": ("undirected", ([0],)),
    "bfs_successors": ("undirected", (0,)),
    "boundary_expansion": ("undirected", ([0, 1],)),
    # The tournament is the kind without an isolated node: eccentricity, and the names read
    # off it, raise on a graph in pieces.
    "center": ("tournament", ()),
    "closeness_centrality": ("undirected", ()),
    "clustering": ("undirected", ()),
    "cn_soundarajan_hopcroft": ("attributed", ([(0, 1), (0, 2), (1, 3)], "colour")),
    "common_neighbor_centrality": ("undirected", ([(0, 1), (0, 4)],)),
    # Unweighted: the complement's new edges would have no weight to carry.
    "complement": ("plain", ()),
    "compose": ("undirected", (SECOND,)),
    "conductance": ("undirected", ([0, 1], [2, 3])),
    "connected_components": ("undirected", ()),
    "core_number": ("undirected", ()),
    "cut_size": ("undirected", ([0, 1], [2, 3])),
    "degree_assortativity_coefficient": ("dag", ()),
    "degree_centrality": ("undirected", ()),
    "degree_mixing_dict": ("undirected", ()),
    "degree_mixing_matrix": ("undirected", ()),
    "degree_pearson_correlation_coefficient": ("dag", ()),
    "descendants": ("dag", (0,)),
    "descendants_at_distance": ("dag", (0, 1)),
    "diameter": ("tournament", ()),
    "difference": ("plain", (SECOND,)),
    "directed_modularity_matrix": ("directed", ()),
    "disjoint_union": ("undirected", (SECOND_DISJOINT,)),
    "eccentricity": ("tournament", ()),
    "edge_betweenness_centrality": ("undirected", ()),
    "edge_betweenness_centrality_subset": ("undirected", ([0, 1], [2, 3])),
    "edge_boundary": ("undirected", ([0, 1], [2, 3], True)),
    "edge_expansion": ("undirected", ([0, 1], [2, 3])),
    "efficiency": ("undirected", (0, 2)),
    "ego_graph": ("undirected", (0,)),
    "eigenvector_centrality": ("undirected", ()),
    "fast_could_be_isomorphic": ("undirected", (SECOND,)),
    "faster_could_be_isomorphic": ("undirected", (SECOND,)),
    "floyd_warshall": ("undirected", ()),
    "floyd_warshall_numpy": ("undirected", ()),
    "floyd_warshall_predecessor_and_distance": ("undirected", ()),
    # Unweighted: the backend declines a full_join with edge data (NetworkX builds it).
    "full_join": ("plain", (SECOND_DISJOINT,)),
    "generalized_degree": ("undirected", ()),
    "global_efficiency": ("undirected", ()),
    "google_matrix": ("undirected", ()),
    "group_closeness_centrality": ("undirected", ([0, 1],)),
    "group_degree_centrality": ("undirected", ([0, 1],)),
    "group_in_degree_centrality": ("directed", ([0, 1],)),
    "group_out_degree_centrality": ("directed", ([0, 1],)),
    "gutman_index": ("undirected", ()),
    "harmonic_centrality": ("undirected", ()),
    "harmonic_diameter": ("undirected", ()),
    "has_path": ("undirected", (0, 2)),
    "hits": ("directed", ()),
    "hyper_wiener_index": ("undirected", ()),
    "in_degree_centrality": ("directed", ()),
    "inter_community_edges": ("undirected", ([{0, 1}, {2, 3, 4}],)),
    "intersection": ("plain", (SECOND,)),
    "intra_community_edges": ("undirected", ([{0, 1}, {2, 3, 4}],)),
    "is_arborescence": ("dag", ()),
    "is_branching": ("dag", ()),
    "is_connected": ("undirected", ()),
    "is_cover": ("undirected", ([{0, 1, 2}, {2, 3, 4}],)),
    "is_dominating_set": ("undirected", ([0, 1],)),
    "is_forest": ("undirected", ()),
    "is_isolate": ("undirected", (4,)),
    "is_k_regular": ("undirected", (3,)),
    "is_partition": ("undirected", ([{0, 1}, {2, 3, 4}],)),
    "is_regular": ("undirected", ()),
    "is_simple_path": ("undirected", ([0, 1, 2],)),
    "is_tournament": ("tournament", ()),
    "is_tree": ("undirected", ()),
    "is_triad": ("tournament", ()),
    "is_weakly_connected": ("directed", ()),
    "isolates": ("undirected", ()),
    "jaccard_coefficient": ("undirected", ([(0, 1), (0, 4)],)),
    "k_core": ("undirected", ()),
    # At k = 3 these keep edges, where a carried weight can be seen.
    "k_corona": ("undirected", (3,)),
    "k_crust": ("undirected", (3,)),
    "k_shell": ("undirected", ()),
    "k_truss": ("undirected", (3,)),
    "katz_centrality": ("undirected", ()),
    "laplacian_matrix": ("undirected", ()),
    "local_efficiency": ("undirected", ()),
    "lowest_common_ancestor": ("dag", (1, 2)),
    "mixing_expansion": ("undirected", ([0, 1], [2, 3])),
    "modularity": ("undirected", ([{0, 1}, {2, 3, 4}],)),
    "modularity_matrix": ("undirected", ()),
    "mutual_weight": ("directed", (0, 1)),
    "negative_edge_cycle": ("undirected", ()),
    "node_boundary": ("undirected", ([0, 1], [2, 3])),
    "node_connected_component": ("undirected", (0,)),
    "node_degree_xy": ("undirected", ()),
    "node_expansion": ("undirected", ([0, 1],)),
    "normalized_cut_size": ("undirected", ([0, 1], [2, 3])),
    "normalized_laplacian_matrix": ("undirected", ()),
    "number_connected_components": ("undirected", ()),
    "number_of_isolates": ("undirected", ()),
    "number_weakly_connected_components": ("directed", ()),
    "node_attribute_xy": ("attributed", ("colour",)),
    "numeric_assortativity_coefficient": ("attributed", ("size",)),
    "onion_layers": ("undirected", ()),
    "out_degree_centrality": ("directed", ()),
    "overall_reciprocity": ("directed", ()),
    "overlapping_modularity": ("undirected", ([{0, 1, 2}, {2, 3, 4}],)),
    "pagerank": ("undirected", ()),
    "partition_quality": ("undirected", ([{0, 1}, {2, 3, 4}],)),
    "periphery": ("tournament", ()),
    "preferential_attachment": ("undirected", ([(0, 1), (0, 4)],)),
    "ra_index_soundarajan_hopcroft": ("attributed", ([(0, 1), (0, 2), (1, 3)], "colour")),
    "radius": ("tournament", ()),
    "reciprocity": ("directed", ()),
    "resource_allocation_index": ("undirected", ([(0, 1), (0, 4)],)),
    # Unweighted: NetworkX 3.6.1 does not ask for `reverse`'s edge data, so a weighted graph
    # is declined there and answered on 3.7; the version is not what these tests are about.
    "reverse": ("plain directed", ()),
    "s_metric": ("undirected", ()),
    "schultz_index": ("undirected", ()),
    "score_sequence": ("tournament", ()),
    "single_source_bellman_ford_path_length": ("undirected", (0,)),
    "single_source_shortest_path_length": ("undirected", (0,)),
    "single_target_shortest_path_length": ("undirected", (0,)),
    "square_clustering": ("undirected", ()),
    "symmetric_difference": ("plain", (SECOND,)),
    "tournament_matrix": ("tournament", ()),
    "transitivity": ("undirected", ()),
    "triangles": ("undirected", ()),
    "union": ("undirected", (SECOND_DISJOINT,)),
    "volume": ("undirected", ([0, 1],)),
    "weakly_connected_components": ("directed", ()),
    "wiener_index": ("tournament", ()),
    "within_inter_cluster": ("attributed", ([(0, 1), (0, 2), (1, 3)], 0.001, "colour")),
}
