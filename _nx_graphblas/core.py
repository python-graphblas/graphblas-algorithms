"""Keep the backend info in ``_nx_graphblas/__init__.py`` in step with the dispatcher.

Run ``python _nx_graphblas/__init__.py``, or ``make all``, after adding or removing
an algorithm. The generated blocks are delimited by ``BEGIN:``/``END:`` comments.
"""

import inspect
from pathlib import Path

# Backend protocol hooks on the Dispatcher; not algorithms.
_BACKEND_METHODS = {"convert_from_nx", "convert_to_nx", "on_start_tests", "can_run", "should_run"}

# NetworkX parameters newer than its oldest supported release. Absent from that release's
# signatures, they would count as extra there and not elsewhere, so the generated file would
# depend on which NetworkX ran the generator.
_NOT_EXTRA = {
    ("adjacency_matrix", "format"),
    ("closeness_centrality", "sp"),
    ("from_numpy_array", "nonedge"),
    ("from_pandas_adjacency", "nonedge"),
    ("group_closeness_centrality", "wf_improved"),
    ("hits", "method"),
    ("rich_club_coefficient", "n_samples"),
}

# Docs for our parameters that NetworkX does not have. The generator appends the default.
_PARAM_DOCS = {
    "chunksize": (
        "chunksize : int or str, optional",
        (
            "How many nodes to process at once: a count, or about how much memory to use, such as "
            '``"1 GiB"``. Smaller values use less memory. ``None`` means all nodes.'
        ),
    ),
}

# Not supported.
_UNWEIGHTED = "``weight`` is not supported."
_POSITIVE_CYCLES = (
    "With ``weight``, every cycle needs a positive total weight, so an undirected graph needs "
    "positive weights."
)
_SMALL_K = "``k`` can be at most 2, or 1 in a directed graph."
_NO_WEIGHTED_NX = "Weighted NetworkX graphs are not supported."
_NO_NEGATIVE = "Negative weights are not supported."
_ONLY_POSITIVE = "Negative and zero weights are not supported."
_ONLY_OURS = (
    "NetworkX graphs are not supported, only GraphBLAS graphs (``graphblas_algorithms.Graph``)."
)
_NO_NODE_DATA = "NetworkX graphs with node data are not supported."
_NO_EDGE_DATA = "Graphs with edge data are not supported."
_NO_NX_EDGE_DATA = "NetworkX graphs with edge data are not supported."
_EDGE_DATA = "Edge data, if any, must be one numeric attribute, present on every edge."
_WITH_DATA = (
    "With ``data``, edge data, if any, must be one numeric attribute, present on every edge."
)

# Different from NetworkX.
_NEGATIVE = "Negative weights are supported only in directed graphs without negative cycles."
_NEGATIVE_VALUES = "With negative weights, values may differ from NetworkX's."
_OTHER_SEED = "With the same ``seed``, results may differ from NetworkX's."
_NODES = "values may differ from NetworkX's. NetworkX's can depend on whether ``nodes`` is given."
_ORDER = "Results may be in a different order from NetworkX's."
_EDGE_ORDER = "The order and direction of the edges may differ from NetworkX's."
_SEARCH_TREE = (
    "Unless ``sort_neighbors`` is given, the tree and the order of its edges may differ from "
    "NetworkX's."
)
_DEPTH_FIRST_TREE = (
    "Unless ``sort_neighbors`` is given, the tree, the order of its edges and, with "
    "``depth_limit``, the nodes in it may differ from NetworkX's."
)
_DEPTH_FIRST_ORDER = (
    "Unless ``sort_neighbors`` is given, the order and, with ``depth_limit``, the nodes that are "
    "reached may differ from NetworkX's."
)
_NO_REPEATS = "Each path is given once. NetworkX may repeat one if edges have weight 0."
_PREDECESSORS = "The predecessors of a node may be in a different order from NetworkX's."
_ONE_PATH = "Among several shortest paths, the one returned may differ from NetworkX's."
_ONE_LABEL = "Among equally likely labels, the one a node gets may differ from NetworkX's."
_ONE_MINIMUM = "Among several minimum spanning trees, the one returned may differ from NetworkX's."
_ONE_MAXIMUM = "Among several maximum spanning trees, the one returned may differ from NetworkX's."
_ONE_CUT = "Among several minimum cuts, the one returned may differ from NetworkX's."
_ONE_MATCHING = "Among several matchings, the one returned may differ from NetworkX's."
_ONE_SET_OF_PATHS = "Among several sets of paths, the one returned may differ from NetworkX's."
_EIGENVALUES = (
    "The eigenvalues may be in a different order from NetworkX's. ``.real.max()`` is the largest."
)
_TOO_MANY_WALKS = (
    "Graphs with so many walks that a float cannot hold their numbers, as nodes have some 700 "
    "neighbors or more, are not supported."
)
_ZEROS_COUNT = "Edges of weight 0 count, unlike in NetworkX."
_STRONG_NODES = (
    "With the ``walk_type`` ``random`` or ``lazy``, this raises an error if the nodes are not "
    "strongly connected. NetworkX's values then have no meaning."
)
_LOOPS = "Unlike in NetworkX, no current goes through a self-loop."
_UNDIRECTED = "Directed graphs are not supported."
_EITHER_WAY = (
    "The direction of edges does not matter. NetworkX reads only those that go out from "
    "``top_nodes``."
)
_ONE_METHOD = (
    "``method`` makes no difference, and ``tol`` is relative to the eigenvalue. If some weights "
    "are so small beside the others that rounding hides the answer, this raises ``ValueError``."
)
_REUSED = "``auxiliary`` and ``residual`` are not supported."
_ADDED_EDGES = "If the graph has edge data, added edges get the attribute, set to 1."
_BARE_EDGES = "If any graph has edge data, edges without the attribute get it, set to 1."


def _join(*notes):
    return "\n\n".join(notes)


def _every_pair(library_function, size=110):
    return (
        f"The call needs up to {size} bytes for each pair of nodes, or {size // 10} GB for "
        f"10,000 nodes. ``graphblas_algorithms.{library_function}`` returns a matrix, "
        "which takes less memory."
    )


_PATH_TO_EACH = _join(
    "Among several shortest paths, the one the predecessors follow may differ from NetworkX's.",
    _every_pair("floyd_warshall_predecessor_and_distance", 160).replace(
        "a matrix, which takes", "matrices, which take"
    ),
)
_CAPACITIES = "Capacities must be whole numbers or inf."
_TAKES_A_CLASS = (
    "``create_using`` must be the class ``nx.Graph`` or ``nx.DiGraph``, not a graph instance."
)
_MAKES_A_GRAPH = f"{_TAKES_A_CLASS} Edge values must be numbers."
_ONE_ATTRIBUTE = "At most one edge attribute is supported."


_CONTRACTED = _join(
    _EDGE_DATA,
    "``copy=False`` is not supported.",
    "``store_contraction_as`` records the merged nodes, but not the data of merged edges. A new "
    "self-loop may keep other data than in NetworkX.",
)


# Notes NetworkX shows under its own documentation of a function: what is not supported, and
# results that visibly differ. They are reStructuredText, with a blank line between two points.
# Leave out what NetworkX does too, and what an error message says when it happens.
_ADDITIONAL_DOCS = {
    "adjacency_spectrum": _EIGENVALUES,
    "algebraic_connectivity": _ONE_METHOD,
    "all_pairs_bellman_ford_path": _ONE_PATH,
    "all_pairs_dijkstra": _join(_NEGATIVE, _ONE_PATH),
    "all_pairs_dijkstra_path": _join(_NEGATIVE, _ONE_PATH),
    "all_pairs_dijkstra_path_length": _NEGATIVE,
    "all_pairs_lowest_common_ancestor": (
        "Among several lowest common ancestors, the one returned may differ from NetworkX's."
    ),
    "all_pairs_shortest_path": _ONE_PATH,
    "all_simple_edge_paths": _ORDER,
    "all_simple_paths": _ORDER,
    "approximate_diameter": _OTHER_SEED,
    "articulation_points": _ORDER,
    "astar_path": _join(_NEGATIVE, _ONE_PATH),
    "astar_path_length": _NEGATIVE,
    "asyn_lpa_communities": _join(_UNDIRECTED, _NO_NEGATIVE, _OTHER_SEED),
    "attracting_components": _ORDER,
    "attribute_mixing_matrix": (
        "Without ``mapping``, the values are in the order they first appear among the nodes. "
        "NetworkX's may differ."
    ),
    "average_shortest_path_length": _NEGATIVE,
    "bellman_ford_path": _ONE_PATH,
    "bethe_hessian_matrix": _NO_WEIGHTED_NX,
    "bethe_hessian_spectrum": _NO_WEIGHTED_NX,
    "betweenness_centrality": _join(_POSITIVE_CYCLES, _NEGATIVE_VALUES),
    "betweenness_centrality_subset": _join(_POSITIVE_CYCLES, _NEGATIVE_VALUES),
    "bfs_edges": _SEARCH_TREE,
    "bfs_labeled_edges": (
        "The order of the edges, and which are labeled tree or forward, may differ from NetworkX's."
    ),
    "bfs_layers": "Nodes of the same layer may be in a different order from NetworkX's.",
    "bfs_successors": _SEARCH_TREE,
    "bfs_tree": _SEARCH_TREE,
    "biconnected_component_edges": _EDGE_ORDER,
    "biconnected_components": _ORDER,
    "bidirectional_dijkstra": _join(_NEGATIVE, _ONE_PATH),
    "bipartite_min_edge_cover": (
        "``matching_algorithm`` can only be ``hopcroft_karp_matching`` or ``eppstein_matching``. "
        "Among several smallest covers, the one returned may differ from NetworkX's."
    ),
    "birank": (
        "The direction of edges does not matter. NetworkX reads only those that lead to ``nodes``."
    ),
    "bridges": _ORDER,
    "collaboration_weighted_projected_graph": _NO_NODE_DATA,
    "color": "On a directed graph, a component's two colors may be the reverse of NetworkX's.",
    "cartesian_product": _NO_NX_EDGE_DATA,
    "communicability": _join(
        _TOO_MANY_WALKS, "Edges of weight 0 count, unlike in NetworkX before 3.7."
    ),
    "communicability_betweenness_centrality": _join(
        "Two nodes that no walk joins count as 0, where NetworkX has only ``nan``. Graphs with "
        "nodes some 160 edges apart or more, or with some 700 neighbors or more, are not "
        "supported, nor are some with a little less of both.",
        _ZEROS_COUNT,
    ),
    "communicability_exp": _join(_TOO_MANY_WALKS, _ZEROS_COUNT),
    "compose": _join(_EDGE_DATA, _BARE_EDGES),
    "compose_all": _join(_EDGE_DATA, _BARE_EDGES),
    "condensation": "The components may be numbered in a different order from NetworkX's.",
    "constraint": f"If the graph is directed or has self-loops or negative weights, {_NODES}",
    "contracted_edge": _CONTRACTED,
    "contracted_nodes": _CONTRACTED,
    "convert_node_labels_to_integers": _EDGE_DATA,
    "dag_longest_path": "Among several longest paths, the one returned may differ from NetworkX's.",
    "degree_mixing_matrix": (
        "Without ``mapping``, the degrees are in increasing order. NetworkX's may differ. If the "
        "weights are not whole numbers, rounding can make one degree come out as several, so there "
        "can be more rows than in NetworkX. With ``mapping``, even one made from "
        "``G.degree(weight=...)``, many edges may then be left out without an error."
    ),
    "dfs_edges": _DEPTH_FIRST_TREE,
    "dfs_labeled_edges": _DEPTH_FIRST_ORDER,
    "dfs_postorder_nodes": _DEPTH_FIRST_ORDER,
    "dfs_predecessors": _DEPTH_FIRST_TREE,
    "dfs_preorder_nodes": _DEPTH_FIRST_ORDER,
    "dfs_successors": _DEPTH_FIRST_TREE,
    "dfs_tree": _DEPTH_FIRST_TREE,
    "dijkstra_path": _join(_NEGATIVE, _ONE_PATH),
    "dijkstra_path_length": _NEGATIVE,
    "directed_combinatorial_laplacian_matrix": _STRONG_NODES,
    "directed_laplacian_matrix": _STRONG_NODES,
    "lexicographic_product": _NO_NX_EDGE_DATA,
    "strong_product": _NO_EDGE_DATA,
    "tensor_product": _NO_EDGE_DATA,
    "difference": "If ``H`` is directed, ``G`` must be too.",
    "disjoint_union": _join(_EDGE_DATA, _BARE_EDGES),
    "disjoint_union_all": _join(_EDGE_DATA, _BARE_EDGES),
    "dominating_set": "Among several dominating sets, the one returned may differ from NetworkX's.",
    "edge_betweenness_centrality": _join(_POSITIVE_CYCLES, _NEGATIVE_VALUES),
    "edge_betweenness_centrality_subset": _join(
        _POSITIVE_CYCLES,
        "Values may differ from NetworkX's, which are not always the edge's share of the shortest "
        "paths.",
    ),
    "edge_bfs": _EDGE_ORDER,
    "edge_boundary": _join(_WITH_DATA, _ORDER),
    "edge_current_flow_betweenness_centrality": _join(_ONLY_POSITIVE, _LOOPS),
    "edge_disjoint_paths": _join(_REUSED, _ONE_SET_OF_PATHS),
    "effective_graph_resistance": _ONLY_POSITIVE,
    "effective_size": f"If the graph is directed or weighted or has self-loops, {_NODES}",
    "ego_graph": _EDGE_DATA,
    "eppstein_matching": _join(_ONE_MATCHING, _EITHER_WAY),
    "estrada_index": _ZEROS_COUNT,
    "eulerian_circuit": (
        "Among several Eulerian circuits, the one returned may differ from NetworkX's."
    ),
    "eulerian_path": "Among several Eulerian paths, the one returned may differ from NetworkX's.",
    "fast_label_propagation_communities": _join(_NO_NEGATIVE, _OTHER_SEED),
    "current_flow_betweenness_centrality": _join(_ONLY_POSITIVE, _LOOPS),
    "current_flow_closeness_centrality": _ONLY_POSITIVE,
    "cycle_basis": "The cycles, and their order, may differ from NetworkX's.",
    "fiedler_vector": _join(
        _ONE_METHOD,
        "The sign may differ from NetworkX's. If several vectors have the same eigenvalue, the one "
        "returned may differ too.",
    ),
    "find_cycle": "Among several cycles, the one returned may differ from NetworkX's.",
    "floyd_warshall": _every_pair("distances"),
    "floyd_warshall_predecessor_and_distance": _PATH_TO_EACH,
    "floyd_warshall_tree": _PATH_TO_EACH,
    "from_biadjacency_matrix": _MAKES_A_GRAPH,
    "from_dict_of_dicts": _join(
        _TAKES_A_CLASS, _EDGE_DATA, "``multigraph_input=True`` is not supported."
    ),
    "from_dict_of_lists": _TAKES_A_CLASS,
    "from_edgelist": _join(_TAKES_A_CLASS, _EDGE_DATA),
    "from_numpy_array": _MAKES_A_GRAPH,
    "from_pandas_adjacency": _MAKES_A_GRAPH,
    "from_pandas_edgelist": _join(_MAKES_A_GRAPH, _ONE_ATTRIBUTE),
    "from_scipy_sparse_array": _MAKES_A_GRAPH,
    "full_join": _join(_EDGE_DATA, _BARE_EDGES),
    "generic_bfs_edges": (
        "Without ``neighbors``, the tree and the order of its edges may differ from NetworkX's."
    ),
    "generic_weighted_projected_graph": "``weight_function`` is not supported.",
    "get_edge_attributes": "The attribute must be a number. Edges without it need a ``default``.",
    "global_reaching_centrality": _UNWEIGHTED,
    "greedy_color": _join(
        '``strategy`` must be ``"largest_first"`` or ``"random_sequential"``, and '
        "``interchange=True`` is not supported.",
        "In a directed graph, nodes joined by an edge always get different colors. In NetworkX "
        "they may share one.",
    ),
    "harmonic_function": _join(_NO_WEIGHTED_NX, _NO_NEGATIVE, _ONE_LABEL),
    "hopcroft_karp_matching": _join(_ONE_MATCHING, _EITHER_WAY),
    "incidence_matrix": "With a NetworkX graph, ``edgelist`` is required.",
    "johnson": _ONE_PATH,
    "k_core": _EDGE_DATA,
    "k_corona": _EDGE_DATA,
    "k_crust": _EDGE_DATA,
    "k_edge_components": _SMALL_K,
    "k_edge_subgraphs": _SMALL_K,
    "k_shell": _EDGE_DATA,
    "k_truss": _EDGE_DATA,
    "kosaraju_strongly_connected_components": _join("``source`` is not supported.", _ORDER),
    "katz_centrality_numpy": (
        "``alpha`` should be below 1 over the largest eigenvalue. Above it, the values are not "
        "Katz centralities, as in NetworkX. With more than 10,000 nodes, this may raise "
        "``NetworkXError``, most often for an ``alpha`` near or above that limit."
    ),
    "kemeny_constant": "An edge of weight 0 counts as no edge.",
    "laplacian_centrality": _join(_UNDIRECTED, _NEGATIVE_VALUES),
    "local_and_global_consistency": _join(
        _NO_WEIGHTED_NX,
        _NO_NEGATIVE,
        "``alpha`` must be between 0 and 1.",
        _ONE_LABEL,
    ),
    "line_graph": "``create_using`` must be directed if ``G`` is, and undirected if not.",
    "local_bridges": _ORDER,
    "local_edge_connectivity": _REUSED,
    "local_node_connectivity": _REUSED,
    "local_reaching_centrality": _UNWEIGHTED,
    "maximal_independent_set": _OTHER_SEED,
    "maximal_matching": _ONE_MATCHING,
    "boruvka_mst_edges": _join(_UNDIRECTED, _WITH_DATA, _ONE_MINIMUM, _ORDER),
    "kruskal_mst_edges": _join(
        _UNDIRECTED, "``partition`` is not supported.", _WITH_DATA, _ONE_MINIMUM, _ORDER
    ),
    "prim_mst_edges": _join(_UNDIRECTED, _WITH_DATA, _ONE_MINIMUM, _ORDER),
    "maximum_flow": _join(
        _CAPACITIES, "Among several maximum flows, the one returned may differ from NetworkX's."
    ),
    "maximum_flow_value": _CAPACITIES,
    "maximum_spanning_edges": _join(_WITH_DATA, _ONE_MAXIMUM, _ORDER),
    "maximum_spanning_tree": _join(_EDGE_DATA, _ONE_MAXIMUM),
    "minimum_cut": _CAPACITIES,
    "minimum_cut_value": _CAPACITIES,
    "minimum_edge_cut": _ONE_CUT,
    "minimum_node_cut": _ONE_CUT,
    "minimum_spanning_edges": _join(_WITH_DATA, _ONE_MINIMUM, _ORDER),
    "minimum_spanning_tree": _join(_EDGE_DATA, _ONE_MINIMUM),
    "minimum_st_edge_cut": _join(_REUSED, _ONE_CUT),
    "minimum_st_node_cut": _join(_REUSED, _ONE_CUT),
    "minimum_weight_full_matching": _join(_ONE_MATCHING, _EITHER_WAY),
    "modularity_spectrum": _EIGENVALUES,
    "moral_graph": "NetworkX graphs with node or edge data are not supported.",
    "multi_source_dijkstra": _join(_NEGATIVE, _ONE_PATH),
    "multi_source_dijkstra_path": _join(_NEGATIVE, _ONE_PATH),
    "multi_source_dijkstra_path_length": _NEGATIVE,
    "newman_betweenness_centrality": _UNWEIGHTED,
    "node_attribute_xy": _ORDER,
    "node_degree_xy": _ORDER,
    "node_disjoint_paths": _join(_REUSED, _ONE_SET_OF_PATHS),
    "number_of_spanning_trees": (
        "NetworkX's number can be far off for a directed graph, or for weights of very different "
        "sizes. This one is not, unless a weight is negative."
    ),
    "number_of_walks": _every_pair("number_of_walks"),
    "overlap_weighted_projected_graph": _NO_NODE_DATA,
    "percolation_centrality": _join(_POSITIVE_CYCLES, _NEGATIVE_VALUES),
    "predecessor": _PREDECESSORS,
    "projected_graph": "``multigraph=True`` is not supported.",
    "quotient_graph": _join(
        "``edge_relation``, ``edge_data`` and ``create_using`` are not supported.",
        "NetworkX graphs with node data, or edge data other than ``weight``, are not supported "
        "unless ``node_data`` is given.",
    ),
    "remove_node_attributes": _ONLY_OURS,
    "reverse": _EDGE_DATA,
    "relabel_nodes": _join(
        _EDGE_DATA,
        "When the mapping merges nodes, a merged edge may keep other data than in NetworkX.",
    ),
    "random_reference": _join(_NO_NODE_DATA, "The edges of the result have no data.", _OTHER_SEED),
    "resistance_distance": _ONLY_POSITIVE,
    "rich_club_coefficient": _OTHER_SEED,
    "robins_alexander_clustering": _UNDIRECTED,
    "set_node_attributes": _ONLY_OURS,
    "shortest_path": _join(_NEGATIVE, _ONE_PATH),
    "shortest_path_length": _NEGATIVE,
    "sigma": _OTHER_SEED,
    "simrank_similarity": _join(_NO_WEIGHTED_NX, _every_pair("simrank_similarity")),
    "single_source_bellman_ford": _ONE_PATH,
    "single_source_bellman_ford_path": _ONE_PATH,
    "single_source_dijkstra": _join(_NEGATIVE, _ONE_PATH),
    "single_source_dijkstra_path": _join(_NEGATIVE, _ONE_PATH),
    "single_source_dijkstra_path_length": _NEGATIVE,
    "single_source_shortest_path": _ONE_PATH,
    "single_target_shortest_path": _ONE_PATH,
    "spectral_bisection": _join(
        _ONE_METHOD, "The two sets may be the other way round, or another cut that is as good."
    ),
    "spectral_ordering": _join(
        _ONE_METHOD, "The nodes of a component may be in the reverse order, or another as good."
    ),
    "steiner_tree": _join(
        _EDGE_DATA, "The tree may differ from NetworkX's, and weigh a little less or more."
    ),
    "stoer_wagner": _join(_ONE_CUT, "``heap`` makes no difference."),
    "strongly_connected_components": _ORDER,
    "subgraph_centrality": _join(
        f"{_TOO_MANY_WALKS} With ``normalized=True`` they are.", _ZEROS_COUNT
    ),
    "subgraph_centrality_exp": _join(
        f"{_TOO_MANY_WALKS} With ``normalized=True`` they are.", _ZEROS_COUNT
    ),
    "symmetric_difference": "Both graphs must be directed, or both undirected.",
    "to_dict_of_lists": _ORDER,
    "to_edgelist": _join(_EDGE_DATA, _ORDER),
    "to_numpy_array": "A structured ``dtype`` is not supported.",
    "to_pandas_edgelist": _join(_EDGE_DATA, _ORDER),
    "to_vertex_cover": _EITHER_WAY,
    "topological_generations": (
        "Nodes of the same generation may be in a different order from NetworkX's."
    ),
    "topological_sort": "Among several valid orders, the one returned may differ from NetworkX's.",
    "transitive_closure": _join(_EDGE_DATA, _ADDED_EDGES),
    "transitive_closure_dag": _join(_EDGE_DATA, _ADDED_EDGES),
    "tree_all_pairs_lowest_common_ancestor": _join(
        "The order of the pairs, and of the two nodes in each, may differ from NetworkX's.",
        "Raises ``NetworkXError`` if the nodes that can be reached from ``root`` do not form a "
        "tree, which NetworkX does not check.",
    ),
    "triadic_census": (
        "Self-loops are ignored. With ``nodelist``, they change some of NetworkX's counts."
    ),
    "union": _join(_EDGE_DATA, _BARE_EDGES),
    "union_all": _join(_EDGE_DATA, _BARE_EDGES),
    "voronoi_cells": (
        "A node equally far from several centers may be in another cell than in NetworkX."
    ),
    "voterank": "Among nodes with equally many votes, the one chosen may differ from NetworkX's.",
    "weighted_projected_graph": _NO_NODE_DATA,
    "all_pairs_all_shortest_paths": _join(_NEGATIVE, _NO_REPEATS, _ORDER),
    "all_shortest_paths": _join(_NEGATIVE, _NO_REPEATS, _ORDER),
    "bellman_ford_predecessor_and_distance": _PREDECESSORS,
    "bidirectional_shortest_path": _ONE_PATH,
    "dijkstra_predecessor_and_distance": _join(_NEGATIVE, _PREDECESSORS),
    "single_source_all_shortest_paths": _join(_NEGATIVE, _NO_REPEATS, _ORDER),
}


def get_functions():
    from graphblas_algorithms.interface import Dispatcher

    return {
        key: val
        for key, val in sorted(vars(Dispatcher).items())
        if callable(val) and not key.startswith("_") and key not in _BACKEND_METHODS
    }


def dq_repr(s):
    """Quote like black does: double quotes unless the string itself contains one."""
    rs = repr(s)
    if rs.startswith("'") and '"' not in rs:
        return f'"{rs[1:-1]}"'
    return rs


def get_extra_parameters(functions):
    """Our parameters that NetworkX does not have, and the functions that this NetworkX lacks."""
    from networkx.utils.backends import _registered_algorithms

    rv = {}
    unregistered = []
    for name, func in functions.items():
        if name not in _registered_algorithms:
            unregistered.append(name)
            continue
        nx_params = set(inspect.signature(_registered_algorithms[name].orig_func).parameters)
        our_sig = inspect.signature(func)
        params = {}
        for pname in sorted(set(our_sig.parameters) - nx_params):
            if (name, pname) in _NOT_EXTRA:
                continue
            header, prose = _PARAM_DOCS[pname]
            default = our_sig.parameters[pname].default
            if isinstance(default, str):
                default = f'"{default}"'
            params[header] = f"{prose} Default ``{default}``."
        if params:
            rv[name] = params
    return rv, unregistered


def get_additional_docs(functions):
    """The `_ADDITIONAL_DOCS` entries for dispatched names, and the keys that are not one."""
    rv = {name: doc for name, doc in _ADDITIONAL_DOCS.items() if name in functions}
    return rv, sorted(_ADDITIONAL_DOCS.keys() - functions.keys())


def update_text(text, lines, target):
    """`text` with `lines` between the two comments for `target`, each of which is there once."""
    before, rest = text.split(f"    # BEGIN: {target}\n")
    _old, after = rest.split(f"    # END: {target}\n")
    block = [f"# BEGIN: {target}", *lines, f"# END: {target}"]
    return before + "".join(f"    {line}\n" for line in block) + after


def main(filepath=None):
    filepath = Path(__file__).parent / "__init__.py" if filepath is None else Path(filepath)
    orig_text = filepath.read_text()

    functions = get_functions()
    text = update_text(orig_text, [f'"{name}",' for name in sorted(functions)], "functions")

    extra_params, unregistered = get_extra_parameters(functions)
    lines = []
    for name in sorted(extra_params):
        params = extra_params[name]
        lines.append(f'"{name}": {{')
        lines.extend(f"    {dq_repr(h)}: {dq_repr(params[h])}," for h in sorted(params))
        lines.append("},")
    text = update_text(text, lines, "extra_parameters")

    additional_docs, undispatched = get_additional_docs(functions)
    lines = [f"{dq_repr(name)}: {dq_repr(doc)}," for name, doc in sorted(additional_docs.items())]
    text = update_text(text, lines, "additional_docs")

    if undispatched:
        print("In _ADDITIONAL_DOCS but not dispatched: " + ", ".join(undispatched))
    if unregistered:
        print("Not dispatchable in this NetworkX, so not documented: " + ", ".join(unregistered))
    if text != orig_text:
        filepath.write_text(text)
        print(f"Updated {filepath}")
    else:
        print(f"No changes needed for {filepath}")
    return text
