"""Backend info NetworkX reads through the ``networkx.backend_info`` entry point.

``_functions``, ``_extra_parameters`` and ``_additional_docs`` are generated from the dispatcher,
our signatures and ``_nx_graphblas/core.py``, which holds the code that writes them: run
``python _nx_graphblas/__init__.py``, or ``make plugin-info``, after changing any of them.
"""


def get_info():
    # NetworkX reads `extra_parameters` and `additional_docs` inside each function's own dict.
    functions = {}
    for name in _functions:
        info = functions[name] = {}
        if name in _extra_parameters:
            info["extra_parameters"] = _extra_parameters[name]
        if name in _additional_docs:
            info["additional_docs"] = _additional_docs[name]
    return {
        "backend_name": "graphblas",
        "project": "graphblas-algorithms",
        "package": "graphblas_algorithms",
        "url": "https://github.com/python-graphblas/graphblas-algorithms",
        "short_summary": "OpenMP-enabled sparse linear algebra backend.",
        # "description": "TODO",
        "functions": functions,
    }


# fmt: off
_functions = (
    # BEGIN: functions
    "adamic_adar_index",
    "adjacency_matrix",
    "all_pairs_bellman_ford_path_length",
    "all_pairs_shortest_path_length",
    "ancestors",
    "average_clustering",
    "average_shortest_path_length",
    "bellman_ford_path",
    "bellman_ford_path_length",
    "bethe_hessian_matrix",
    "betweenness_centrality",
    "betweenness_centrality_subset",
    "bfs_edges",
    "bfs_labeled_edges",
    "bfs_layers",
    "bfs_predecessors",
    "bfs_successors",
    "bfs_tree",
    "boundary_expansion",
    "center",
    "closeness_centrality",
    "clustering",
    "common_neighbor_centrality",
    "complement",
    "compose",
    "conductance",
    "connected_components",
    "core_number",
    "cut_size",
    "degree_centrality",
    "descendants",
    "descendants_at_distance",
    "diameter",
    "difference",
    "directed_modularity_matrix",
    "disjoint_union",
    "eccentricity",
    "edge_betweenness_centrality",
    "edge_betweenness_centrality_subset",
    "edge_bfs",
    "edge_boundary",
    "edge_expansion",
    "efficiency",
    "ego_graph",
    "eigenvector_centrality",
    "fast_could_be_isomorphic",
    "faster_could_be_isomorphic",
    "floyd_warshall",
    "floyd_warshall_numpy",
    "floyd_warshall_predecessor_and_distance",
    "full_join",
    "generalized_degree",
    "global_efficiency",
    "google_matrix",
    "group_closeness_centrality",
    "group_degree_centrality",
    "group_in_degree_centrality",
    "group_out_degree_centrality",
    "gutman_index",
    "harmonic_centrality",
    "harmonic_diameter",
    "has_path",
    "hits",
    "hyper_wiener_index",
    "in_degree_centrality",
    "inter_community_edges",
    "intersection",
    "intra_community_edges",
    "is_arborescence",
    "is_branching",
    "is_connected",
    "is_cover",
    "is_dominating_set",
    "is_forest",
    "is_isolate",
    "is_k_regular",
    "is_partition",
    "is_regular",
    "is_simple_path",
    "is_tournament",
    "is_tree",
    "is_triad",
    "is_weakly_connected",
    "isolates",
    "jaccard_coefficient",
    "k_core",
    "k_corona",
    "k_crust",
    "k_shell",
    "k_truss",
    "katz_centrality",
    "laplacian_matrix",
    "local_efficiency",
    "lowest_common_ancestor",
    "mixing_expansion",
    "modularity",
    "modularity_matrix",
    "mutual_weight",
    "negative_edge_cycle",
    "node_boundary",
    "node_connected_component",
    "node_expansion",
    "normalized_cut_size",
    "normalized_laplacian_matrix",
    "number_connected_components",
    "number_of_isolates",
    "number_weakly_connected_components",
    "onion_layers",
    "out_degree_centrality",
    "overall_reciprocity",
    "overlapping_modularity",
    "pagerank",
    "partition_quality",
    "periphery",
    "preferential_attachment",
    "radius",
    "reciprocity",
    "resource_allocation_index",
    "reverse",
    "s_metric",
    "schultz_index",
    "score_sequence",
    "single_source_bellman_ford_path_length",
    "single_source_shortest_path_length",
    "single_target_shortest_path_length",
    "square_clustering",
    "symmetric_difference",
    "tournament_matrix",
    "transitivity",
    "triangles",
    "union",
    "volume",
    "weakly_connected_components",
    "wiener_index",
    # END: functions
)

_extra_parameters = {
    # BEGIN: extra_parameters
    "all_pairs_bellman_ford_path_length": {
        "chunksize : int or str, optional": 'Split the computation into chunks; may specify size as string or number of rows. Default "10 MiB"',
    },
    "all_pairs_shortest_path_length": {
        "chunksize : int or str, optional": 'Split the computation into chunks; may specify size as string or number of rows. Default "10 MiB"',
    },
    "betweenness_centrality": {
        "chunksize : int or str, optional": 'Sources walked together, as a count or a memory budget such as "1 GiB" (about 64 bytes a node per source); a wider batch is faster and holds more memory. Default "256 MiB"',
    },
    "betweenness_centrality_subset": {
        "chunksize : int or str, optional": 'Sources walked together, as a count or a memory budget such as "1 GiB" (about 64 bytes a node per source); a wider batch is faster and holds more memory. Default "256 MiB"',
    },
    "edge_betweenness_centrality": {
        "chunksize : int or str, optional": 'Sources walked together, as a count or a memory budget such as "1 GiB" (about 128 bytes a node per source); a wider batch is faster and holds more memory. Default "256 MiB"',
    },
    "edge_betweenness_centrality_subset": {
        "chunksize : int or str, optional": 'Sources walked together, as a count or a memory budget such as "1 GiB" (about 160 bytes a node per source); a wider batch is faster and holds more memory. Default "256 MiB"',
    },
    "square_clustering": {
        "chunksize : int or str, optional": 'Split the computation into chunks; may specify size as string or number of rows. Default "256 MiB"',
    },
    # END: extra_parameters
}

_additional_docs = {
    # BEGIN: additional_docs
    "all_pairs_bellman_ford_path_length": "Raises OverflowError rather than add integer weights where the number of nodes times the\nheaviest absolute weight reaches 2**62, as a length could then pass 2**63.",
    "average_shortest_path_length": 'A `method` other than None, "unweighted", "dijkstra" and "bellman-ford" is left to\nNetworkX. Lengths are Bellman-Ford\'s, with `method="dijkstra"` too, so a negative edge\nwithout a negative cycle is answered where NetworkX\'s Dijkstra raises\n"Contradictory paths found".',
    "bellman_ford_path": "Raises OverflowError rather than add integer weights where the number of nodes times the\nheaviest absolute weight reaches 2**62, as a length could then pass 2**63.",
    "bellman_ford_path_length": "Raises OverflowError rather than add integer weights where the number of nodes times the\nheaviest absolute weight reaches 2**62, as a length could then pass 2**63.",
    "betweenness_centrality": "Unweighted: a call with `weight`, or with `k` short of every node, is left to NetworkX.",
    "betweenness_centrality_subset": "Unweighted: a call with `weight` is left to NetworkX.",
    "bfs_edges": 'A breadth-first tree with NetworkX\'s nodes and depths, which may differ from NetworkX\'s\ntree, as may the order: a node\'s parent is its neighbor on the level above first in\nnode order, and the edges come level by level, each level by child in node order. A\nparent\'s children need not come together.\n`sort_neighbors` is left to NetworkX for a NetworkX graph on the automatic path; for this\nbackend\'s graph, or with `backend="graphblas"`, it raises NotImplementedError.',
    "bfs_labeled_edges": "NetworkX's edges and labels, from `bfs_edges`'s tree, so which edges are tree edges and\nwhich forward edges may differ from NetworkX's, as may the direction of an undirected\nlevel edge and the order: the sources first, then each level in node order, each\nnode's edges by the other end's node order. Served for this backend's graphs; a\nNetworkX graph is left to NetworkX, which is faster than converting it, and faster too\nwhere a caller reads a few edges from many sources, as `girth` does.",
    "bfs_predecessors": 'The parents in `bfs_edges`\'s tree, which may differ from NetworkX\'s, in its order, with\nNetworkX\'s DeprecationWarning where NetworkX gives one.\n`sort_neighbors` is left to NetworkX for a NetworkX graph on the automatic path; for this\nbackend\'s graph, or with `backend="graphblas"`, it raises NotImplementedError.\nA NetworkX graph is served where it is converted either way: where a conversion of it is\ncached, or where this backend serves `bfs_edges`, which NetworkX\'s own version calls.\nElsewhere it is left to NetworkX, which is faster than converting it.',
    "bfs_successors": 'The children in `bfs_edges`\'s tree, which may differ from NetworkX\'s, as may the order:\nlevel by level, each level\'s parents in node order.\n`sort_neighbors` is left to NetworkX for a NetworkX graph on the automatic path; for this\nbackend\'s graph, or with `backend="graphblas"`, it raises NotImplementedError.',
    "bfs_tree": '`bfs_edges`\'s tree, which may differ from NetworkX\'s: the source, then each level\'s\nnodes in node order. For this backend\'s graph it is this backend\'s DiGraph; for a\nNetworkX graph, NetworkX\'s DiGraph, built as NetworkX builds it.\n`sort_neighbors` is left to NetworkX for a NetworkX graph on the automatic path; for this\nbackend\'s graph, or with `backend="graphblas"`, it raises NotImplementedError.\nServed for this backend\'s graphs and with `backend="graphblas"`. On the automatic\npath a NetworkX graph is left to NetworkX, whose own `bfs_tree` walks with the\n`bfs_edges` its priority names, this backend\'s included: building NetworkX\'s DiGraph\ncosts the same either way, and a deep graph\'s walk costs more here.',
    "center": '`usebounds` bounds the eccentricities on an undirected graph whose lengths are integers;\nelsewhere every one is computed. The null graph is left to NetworkX.\nLengths are Bellman-Ford\'s, so a negative edge without a negative cycle is answered where\nNetworkX\'s Dijkstra raises "Contradictory paths found".\nRaises OverflowError rather than add integer weights where the number of nodes times the\nheaviest absolute weight reaches 2**62, as a length could then pass 2**63.',
    "closeness_centrality": 'Lengths are Bellman-Ford\'s, so a negative edge without a negative cycle is answered where\nNetworkX\'s Dijkstra raises "Contradictory paths found".',
    "common_neighbor_centrality": "An `alpha` other than a Python int or float, unless it equals 1, is left to NetworkX.",
    "compose": "Edge weights come back in the one type their matrix holds: mixed ints and floats, or\n`np.uint64` beside signed ints, as floats (1 as 1.0), bools mixed with numbers as\nnumbers (True as 1 or 1.0), and NumPy scalars as Python numbers. A mix that would\nchange a value, such as an int past 2**53 beside a float, is left to NetworkX.",
    "cut_size": "Raises OverflowError rather than add integer weights whose absolute values sum to 2**63\nor more.",
    "diameter": '`usebounds` bounds the eccentricities on an undirected graph whose lengths are integers;\nelsewhere every one is computed. The null graph is left to NetworkX.\nLengths are Bellman-Ford\'s, so a negative edge without a negative cycle is answered where\nNetworkX\'s Dijkstra raises "Contradictory paths found".\nRaises OverflowError rather than add integer weights where the number of nodes times the\nheaviest absolute weight reaches 2**62, as a length could then pass 2**63.',
    "disjoint_union": "Edge weights come back in the one type their matrix holds: mixed ints and floats, or\n`np.uint64` beside signed ints, as floats (1 as 1.0), bools mixed with numbers as\nnumbers (True as 1 or 1.0), and NumPy scalars as Python numbers. A mix that would\nchange a value, such as an int past 2**53 beside a float, is left to NetworkX.",
    "eccentricity": 'A precomputed `sp`, and the null graph, are left to NetworkX.\nLengths are Bellman-Ford\'s, so a negative edge without a negative cycle is answered where\nNetworkX\'s Dijkstra raises "Contradictory paths found".\nRaises OverflowError rather than add integer weights where the number of nodes times the\nheaviest absolute weight reaches 2**62, as a length could then pass 2**63.',
    "edge_betweenness_centrality": "Unweighted: a call with `weight`, or with `k` short of every node, is left to NetworkX.\nThe edges come by their first ends in node order, then by their second ends in node\norder, which may differ from the order of `G.edges()`.",
    "edge_betweenness_centrality_subset": "Unweighted: a call with `weight` is left to NetworkX. The edges come by their first ends\nin node order, then by their second ends in node order, which may differ from the order\nof `G.edges()`.",
    "edge_bfs": 'Each edge NetworkX yields, once, with NetworkX\'s orientation where it is fixed, in a\nbreadth-first order that may differ from NetworkX\'s: the nodes in `source` first, then\neach level by node order, each node\'s edges by the other end\'s node order, out-edges\nbefore in-edges. An undirected edge, or with `orientation="ignore"` a directed one,\ncomes from the end met first, so between two nodes at one depth its direction or label\nmay differ.',
    "ego_graph": 'With `distance`, lengths are Bellman-Ford\'s, so a negative edge without a negative\ncycle is answered where NetworkX\'s Dijkstra raises "Contradictory paths found", and the\ncall raises OverflowError rather than add integer weights where the number of nodes\ntimes the heaviest absolute weight reaches 2**62, as a length could then pass 2**63.\nEdge weights come back in the one type their matrix holds: mixed ints and floats, or\n`np.uint64` beside signed ints, as floats (1 as 1.0), bools mixed with numbers as\nnumbers (True as 1 or 1.0), and NumPy scalars as Python numbers. A mix that would\nchange a value, such as an int past 2**53 beside a float, is left to NetworkX.',
    "floyd_warshall": "Raises OverflowError rather than add integer weights where the number of nodes times the\nheaviest absolute weight reaches 2**62, as a length could then pass 2**63.",
    "floyd_warshall_predecessor_and_distance": "Raises OverflowError rather than add integer weights where the number of nodes times the\nheaviest absolute weight reaches 2**62, as a length could then pass 2**63.",
    "group_closeness_centrality": "Unweighted: a call with `weight` is left to NetworkX.",
    "gutman_index": 'A graph with a node named "weight" is left to NetworkX.\nRaises OverflowError rather than add integer weights where the number of nodes times the\nheaviest absolute weight reaches 2**62, or where the sum over one node\'s targets could\nreach 2**63.',
    "harmonic_centrality": 'Lengths are Bellman-Ford\'s, so a negative edge without a negative cycle is answered where\nNetworkX\'s Dijkstra raises "Contradictory paths found".',
    "harmonic_diameter": 'A precomputed `sp` is left to NetworkX.\nLengths are Bellman-Ford\'s, so a negative edge without a negative cycle is answered where\nNetworkX\'s Dijkstra raises "Contradictory paths found".',
    "hits": 'A graph with nodes and no edges gets 0.0 for every node, where NetworkX\'s power\niteration does not converge. `method="svd"` is left to NetworkX.',
    "hyper_wiener_index": "Raises OverflowError rather than add integer weights where the number of nodes times the\nheaviest absolute weight reaches 2**62, or where the sum over one node's targets could\nreach 2**63.",
    "k_core": "A precomputed `core_number`, or a `k` that is not a real number, is left to NetworkX.\nEdge weights come back in the one type their matrix holds: mixed ints and floats, or\n`np.uint64` beside signed ints, as floats (1 as 1.0), bools mixed with numbers as\nnumbers (True as 1 or 1.0), and NumPy scalars as Python numbers. A mix that would\nchange a value, such as an int past 2**53 beside a float, is left to NetworkX.",
    "k_corona": "A precomputed `core_number`, or a `k` that is not a real number, is left to NetworkX.\nEdge weights come back in the one type their matrix holds: mixed ints and floats, or\n`np.uint64` beside signed ints, as floats (1 as 1.0), bools mixed with numbers as\nnumbers (True as 1 or 1.0), and NumPy scalars as Python numbers. A mix that would\nchange a value, such as an int past 2**53 beside a float, is left to NetworkX.",
    "k_crust": "A precomputed `core_number`, or a `k` that is not a real number, is left to NetworkX.\nEdge weights come back in the one type their matrix holds: mixed ints and floats, or\n`np.uint64` beside signed ints, as floats (1 as 1.0), bools mixed with numbers as\nnumbers (True as 1 or 1.0), and NumPy scalars as Python numbers. A mix that would\nchange a value, such as an int past 2**53 beside a float, is left to NetworkX.",
    "k_shell": "A precomputed `core_number`, or a `k` that is not a real number, is left to NetworkX.\nEdge weights come back in the one type their matrix holds: mixed ints and floats, or\n`np.uint64` beside signed ints, as floats (1 as 1.0), bools mixed with numbers as\nnumbers (True as 1 or 1.0), and NumPy scalars as Python numbers. A mix that would\nchange a value, such as an int past 2**53 beside a float, is left to NetworkX.",
    "k_truss": "Edge weights come back in the one type their matrix holds: mixed ints and floats, or\n`np.uint64` beside signed ints, as floats (1 as 1.0), bools mixed with numbers as\nnumbers (True as 1 or 1.0), and NumPy scalars as Python numbers. A mix that would\nchange a value, such as an int past 2**53 beside a float, is left to NetworkX.",
    "local_efficiency": "The cost is the breadth-first levels times the chunks of walks, so a node whose\nneighbors induce long paths (the hub of a wheel) is no faster than in NetworkX; the\nmemory stays bounded.",
    "negative_edge_cycle": "Raises OverflowError rather than add integer weights where the number of nodes times the\nheaviest absolute weight reaches 2**62, as a length could then pass 2**63.",
    "periphery": '`usebounds` bounds the eccentricities on an undirected graph whose lengths are integers;\nelsewhere every one is computed. The null graph is left to NetworkX.\nLengths are Bellman-Ford\'s, so a negative edge without a negative cycle is answered where\nNetworkX\'s Dijkstra raises "Contradictory paths found".\nRaises OverflowError rather than add integer weights where the number of nodes times the\nheaviest absolute weight reaches 2**62, as a length could then pass 2**63.',
    "radius": '`usebounds` bounds the eccentricities on an undirected graph whose lengths are integers;\nelsewhere every one is computed. The null graph is left to NetworkX.\nLengths are Bellman-Ford\'s, so a negative edge without a negative cycle is answered where\nNetworkX\'s Dijkstra raises "Contradictory paths found".\nRaises OverflowError rather than add integer weights where the number of nodes times the\nheaviest absolute weight reaches 2**62, as a length could then pass 2**63.',
    "reverse": "Edge weights come back in the one type their matrix holds: mixed ints and floats, or\n`np.uint64` beside signed ints, as floats (1 as 1.0), bools mixed with numbers as\nnumbers (True as 1 or 1.0), and NumPy scalars as Python numbers. A mix that would\nchange a value, such as an int past 2**53 beside a float, is left to NetworkX.",
    "schultz_index": 'A graph with a node named "weight" is left to NetworkX.\nRaises OverflowError rather than add integer weights where the number of nodes times the\nheaviest absolute weight reaches 2**62, or where the sum over one node\'s targets could\nreach 2**63.',
    "single_source_bellman_ford_path_length": "Raises OverflowError rather than add integer weights where the number of nodes times the\nheaviest absolute weight reaches 2**62, as a length could then pass 2**63.",
    "union": "Edge weights come back in the one type their matrix holds: mixed ints and floats, or\n`np.uint64` beside signed ints, as floats (1 as 1.0), bools mixed with numbers as\nnumbers (True as 1 or 1.0), and NumPy scalars as Python numbers. A mix that would\nchange a value, such as an int past 2**53 beside a float, is left to NetworkX.",
    "volume": "Raises OverflowError rather than add integer weights whose absolute values sum to 2**63\nor more, or to 2**63 over the most times `S` names one node.",
    "wiener_index": 'Lengths are Bellman-Ford\'s, so a negative edge without a negative cycle is answered where\nNetworkX\'s Dijkstra raises "Contradictory paths found".\nRaises OverflowError rather than add integer weights where the number of nodes times the\nheaviest absolute weight reaches 2**62, or where the sum over one node\'s targets could\nreach 2**63.',
    # END: additional_docs
}
# fmt: on

if __name__ == "__main__":
    import sys
    from pathlib import Path

    # Running this file as a script puts _nx_graphblas/ on sys.path, not the repo root,
    # so the package it lives in would not be importable without this.
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from _nx_graphblas.core import main

    main()
