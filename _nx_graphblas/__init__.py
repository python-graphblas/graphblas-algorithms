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
    "articulation_points",
    "average_clustering",
    "average_shortest_path_length",
    "bellman_ford_path",
    "bellman_ford_path_length",
    "bethe_hessian_matrix",
    "betweenness_centrality",
    "betweenness_centrality_subset",
    "bfs_edges",
    "bfs_layers",
    "bfs_successors",
    "biconnected_component_edges",
    "biconnected_components",
    "boundary_expansion",
    "bridges",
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
    "has_bridges",
    "has_path",
    "hits",
    "hyper_wiener_index",
    "in_degree_centrality",
    "inter_community_edges",
    "intersection",
    "intra_community_edges",
    "is_arborescence",
    "is_biconnected",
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
    "articulation_points": "Each cut node once, in node order, where NetworkX's follow its search.\nA NetworkX graph that would have to be converted is left to NetworkX: with the conversion\ncounted the wins were small, and no floor of nodes and edges per node kept out the losses\non more than one kind of graph. One NetworkX has converted already is served from 10000\nnodes. A backend graph is always served.",
    "average_shortest_path_length": 'A `method` other than None, "unweighted", "dijkstra" and "bellman-ford" is left to\nNetworkX. Lengths are Bellman-Ford\'s, with `method="dijkstra"` too, so a negative edge\nwithout a negative cycle is answered where NetworkX\'s Dijkstra raises\n"Contradictory paths found".',
    "bellman_ford_path": "Raises OverflowError rather than add integer weights where the number of nodes times the\nheaviest absolute weight reaches 2**62, as a length could then pass 2**63.",
    "bellman_ford_path_length": "Raises OverflowError rather than add integer weights where the number of nodes times the\nheaviest absolute weight reaches 2**62, as a length could then pass 2**63.",
    "betweenness_centrality": "Unweighted: a call with `weight`, or with `k` short of every node, is left to NetworkX.",
    "betweenness_centrality_subset": "Unweighted: a call with `weight` is left to NetworkX.",
    "bfs_edges": "A breadth-first tree that may differ from NetworkX's, as may the order: a node's parent\nis its neighbor on the level above first in node order, and each level comes by parent,\nthen child, in node order. `sort_neighbors` is left to NetworkX.",
    "bfs_successors": "The children in `bfs_edges`'s tree, which may differ from NetworkX's, as may the order.\n`sort_neighbors` is left to NetworkX.",
    "biconnected_component_edges": "Each block's edges come in an order and an orientation of their own, and a self-loop\nin one block of its node, where NetworkX lists it in the block its search meets it by,\nor not at all at a node its search starts from, so on the automatic path a NetworkX\ngraph with a self-loop is left to NetworkX.\nA NetworkX graph that would have to be converted is left to NetworkX: with the conversion\ncounted the wins were small, and no floor of nodes and edges per node kept out the losses\non more than one kind of graph. One NetworkX has converted already is served from 10000\nnodes. A backend graph is always served.",
    "biconnected_components": "The blocks come in an order of their own.\nA NetworkX graph that would have to be converted is left to NetworkX: with the conversion\ncounted the wins were small, and no floor of nodes and edges per node kept out the losses\non more than one kind of graph. One NetworkX has converted already is served from 10000\nnodes. A backend graph is always served.",
    "bridges": "Each bridge comes once, as `(u, v)` with `u` before `v` in node order, by `u` and then\n`v` in node order, which may differ from the order of `G.edges()`. A NetworkX graph\nthat would have to be converted is left to NetworkX, the faster there, unless it has\n100000 nodes or more and 1.2 edges per node or more; one NetworkX will give a cached\nconversion is served from 10000 nodes.\nWith `root`, NetworkX searches the root's component alone, so a NetworkX graph is served\nonly on a cached conversion, or, unless it is a view, where this backend serves\n`node_connected_component`, which NetworkX's own `bridges` then calls. A backend graph\nis always served; with `root`, the root's component alone is searched where a short walk\nfrom the root finds it.",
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
    "ego_graph": 'With `distance`, lengths are Bellman-Ford\'s, so a negative edge without a negative\ncycle is answered where NetworkX\'s Dijkstra raises "Contradictory paths found", and the\ncall raises OverflowError rather than add integer weights where the number of nodes\ntimes the heaviest absolute weight reaches 2**62, as a length could then pass 2**63.\nEdge weights come back in the one type their matrix holds: mixed ints and floats, or\n`np.uint64` beside signed ints, as floats (1 as 1.0), bools mixed with numbers as\nnumbers (True as 1 or 1.0), and NumPy scalars as Python numbers. A mix that would\nchange a value, such as an int past 2**53 beside a float, is left to NetworkX.',
    "floyd_warshall": "Raises OverflowError rather than add integer weights where the number of nodes times the\nheaviest absolute weight reaches 2**62, as a length could then pass 2**63.",
    "floyd_warshall_predecessor_and_distance": "Raises OverflowError rather than add integer weights where the number of nodes times the\nheaviest absolute weight reaches 2**62, as a length could then pass 2**63.",
    "group_closeness_centrality": "Unweighted: a call with `weight` is left to NetworkX.",
    "gutman_index": 'A graph with a node named "weight" is left to NetworkX.\nRaises OverflowError rather than add integer weights where the number of nodes times the\nheaviest absolute weight reaches 2**62, or where the sum over one node\'s targets could\nreach 2**63.',
    "harmonic_centrality": 'Lengths are Bellman-Ford\'s, so a negative edge without a negative cycle is answered where\nNetworkX\'s Dijkstra raises "Contradictory paths found".',
    "harmonic_diameter": 'A precomputed `sp` is left to NetworkX.\nLengths are Bellman-Ford\'s, so a negative edge without a negative cycle is answered where\nNetworkX\'s Dijkstra raises "Contradictory paths found".',
    "has_bridges": "Served wherever `bridges` would serve the call NetworkX's own `has_bridges` makes to\nit, as this backend is then in `bridges`' priority. Elsewhere a NetworkX graph that\nwould have to be converted is left to NetworkX, the faster there (its scan of the edges\nstops at the first bridge), unless it has 200000 nodes or more and 2 edges per node or\nmore, or 300000 nodes and 1.2 edges per node; one NetworkX will give a cached\nconversion is served from 10000 nodes.\nWith `root`, NetworkX searches the root's component alone, so a NetworkX graph is served\nonly on a cached conversion, or, unless it is a view, where this backend serves\n`node_connected_component`, which NetworkX's own `bridges` then calls. A backend graph\nis always served; with `root`, the root's component alone is searched where a short walk\nfrom the root finds it.",
    "hits": 'A graph with nodes and no edges gets 0.0 for every node, where NetworkX\'s power\niteration does not converge. `method="svd"` is left to NetworkX.',
    "hyper_wiener_index": "Raises OverflowError rather than add integer weights where the number of nodes times the\nheaviest absolute weight reaches 2**62, or where the sum over one node's targets could\nreach 2**63.",
    "is_biconnected": "A NetworkX graph that would have to be converted is left to NetworkX: with the conversion\ncounted the wins were small, and no floor of nodes and edges per node kept out the losses\non more than one kind of graph. One NetworkX has converted already is served from 10000\nnodes. A backend graph is always served.",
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
