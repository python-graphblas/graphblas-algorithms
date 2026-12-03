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
    "average_degree_connectivity",
    "average_neighbor_degree",
    "average_shortest_path_length",
    "bellman_ford_path",
    "bellman_ford_path_length",
    "bethe_hessian_matrix",
    "betweenness_centrality",
    "betweenness_centrality_subset",
    "bfs_edges",
    "bfs_layers",
    "bfs_successors",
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
    "degree_assortativity_coefficient",
    "degree_centrality",
    "degree_mixing_dict",
    "degree_mixing_matrix",
    "degree_pearson_correlation_coefficient",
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
    "node_degree_xy",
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
    "all_pairs_bellman_ford_path_length": "Integer weights are left to NetworkX where the number of nodes times the heaviest absolute\nweight reaches 2**62, as a length could then pass 2**63.",
    "average_degree_connectivity": "Complex weights are left to NetworkX. Float weights are added in another order than\nNetworkX's, so a value may differ from NetworkX's in its last bits. Integer weights are\nleft to NetworkX where a node's weighted degree, or its sum of each weight times the\nneighbor's degree, could reach 2**63 (by the sum of the absolute values it adds).\nWith `weight`, an iterator `nodes` is left to NetworkX.",
    "average_neighbor_degree": "`nodes` one node, which raises in NetworkX, is left to it.\nComplex weights are left to NetworkX. Float weights are added in another order than\nNetworkX's, so a value may differ from NetworkX's in its last bits. Integer weights are\nleft to NetworkX where a node's weighted degree, or its sum of each weight times the\nneighbor's degree, could reach 2**63 (by the sum of the absolute values it adds).",
    "average_shortest_path_length": 'A `method` other than None, "unweighted", "dijkstra" and "bellman-ford" is left to\nNetworkX. Lengths are Bellman-Ford\'s, with `method="dijkstra"` too, so a negative edge\nwithout a negative cycle is answered where NetworkX\'s Dijkstra raises\n"Contradictory paths found".',
    "bellman_ford_path": "Integer weights are left to NetworkX where the number of nodes times the heaviest absolute\nweight reaches 2**62, as a length could then pass 2**63.",
    "bellman_ford_path_length": "Integer weights are left to NetworkX where the number of nodes times the heaviest absolute\nweight reaches 2**62, as a length could then pass 2**63.",
    "betweenness_centrality": "Unweighted: a call with `weight`, or with `k` short of every node, is left to NetworkX.",
    "betweenness_centrality_subset": "Unweighted: a call with `weight` is left to NetworkX.",
    "bfs_edges": "A breadth-first tree that may differ from NetworkX's, as may the order: a node's parent\nis its neighbor on the level above first in node order, and each level comes by parent,\nthen child, in node order. `sort_neighbors` is left to NetworkX.",
    "bfs_successors": "The children in `bfs_edges`'s tree, which may differ from NetworkX's, as may the order.\n`sort_neighbors` is left to NetworkX.",
    "center": '`usebounds` bounds the eccentricities on an undirected graph whose lengths are integers;\nelsewhere every one is computed. The null graph is left to NetworkX.\nLengths are Bellman-Ford\'s, so a negative edge without a negative cycle is answered where\nNetworkX\'s Dijkstra raises "Contradictory paths found".\nInteger weights are left to NetworkX where the number of nodes times the heaviest absolute\nweight reaches 2**62, as a length could then pass 2**63.',
    "closeness_centrality": 'Lengths are Bellman-Ford\'s, so a negative edge without a negative cycle is answered where\nNetworkX\'s Dijkstra raises "Contradictory paths found".',
    "common_neighbor_centrality": "An `alpha` other than a Python int or float, unless it equals 1, is left to NetworkX.",
    "compose": "Edge weights come back in the one type their matrix holds: mixed ints and floats as\nfloats (1 as 1.0), bools mixed with numbers as numbers (True as 1 or 1.0), and NumPy\nscalars as Python numbers. Weights that would hold an int past 2**53 as a float, such as\none beside a float, or that are all ints held as floats, such as `np.uint64` beside a\nsigned int, are left to NetworkX.",
    "cut_size": "Integer weights are left to NetworkX where their absolute values sum to 2**63 or more.\nWith `weight`, an iterator `S` or `T` is left to NetworkX.",
    "degree_assortativity_coefficient": '`nodes` one node, or an iterator, which NetworkX reads twice, is left to NetworkX.\nThe coefficient is taken from the counts of degree pairs in closed form, not from\nNetworkX\'s dense matrix, so it may differ from NetworkX\'s in its last bits. Where every\nx-degree, or every y-degree, is the same it is nan, where NetworkX\'s 0 / 0 may round to\nan infinity; where integer weighted degrees pass 2**31, NetworkX squares them in 64-bit\nintegers, which wrap, and here it is Pearson\'s r of the pairs, as\n`degree_pearson_correlation_coefficient` gives.\nOn a directed graph, an `x` or `y` other than "in" or "out" is left to NetworkX, as are\ncomplex weights. Float weights are added in another order than NetworkX\'s, so a weighted\ndegree may differ from NetworkX\'s in its last bits.\nInteger weights are left to NetworkX where a weighted degree could reach 2**63: where the\nabsolute values one node adds (a self-loop\'s twice) sum to that.',
    "degree_mixing_dict": 'The keys come in increasing order of degree, not in the order NetworkX meets them.\nA weighted degree is an int where the weights are all integers, and a float where any is\na float; NetworkX adds up an int for a node whose own weights are all integers, or that\nhas none, so there an equal float stands for its int.\nOn a directed graph, an `x` or `y` other than "in" or "out" is left to NetworkX, as are\ncomplex weights and float weights whose sums FP64 could round: the weighted degrees are\nkeys, so the weights must all be multiples of one power of two whose sums stay below\n2**52 of it, so that each weighted degree is NetworkX\'s, bit for bit.\nInteger weights are left to NetworkX where a weighted degree could reach 2**63: where the\nabsolute values one node adds (a self-loop\'s twice) sum to that.',
    "degree_mixing_matrix": 'Without `mapping`, the degrees are numbered in increasing order; NetworkX numbers\nthem in the order a Python set of them iterates, which it documents as arbitrary.\nOn a directed graph, an `x` or `y` other than "in" or "out" is left to NetworkX, as are\ncomplex weights and float weights whose sums FP64 could round: the weighted degrees are\nkeys, so the weights must all be multiples of one power of two whose sums stay below\n2**52 of it, so that each weighted degree is NetworkX\'s, bit for bit.\nInteger weights are left to NetworkX where a weighted degree could reach 2**63: where the\nabsolute values one node adds (a self-loop\'s twice) sum to that.',
    "degree_pearson_correlation_coefficient": 'SciPy\'s `pearsonr` of the same pairs in another order, so the value may differ from\nNetworkX\'s in its last bits; past 2**24 stored edges it is taken from the counts of\ndegree pairs.\nOn a directed graph, an `x` or `y` other than "in" or "out" is left to NetworkX, as are\ncomplex weights. Float weights are added in another order than NetworkX\'s, so a weighted\ndegree may differ from NetworkX\'s in its last bits.\nInteger weights are left to NetworkX where a weighted degree could reach 2**63: where the\nabsolute values one node adds (a self-loop\'s twice) sum to that.\nWith `weight`, an iterator `nodes` is left to NetworkX.',
    "diameter": '`usebounds` bounds the eccentricities on an undirected graph whose lengths are integers;\nelsewhere every one is computed. The null graph is left to NetworkX.\nLengths are Bellman-Ford\'s, so a negative edge without a negative cycle is answered where\nNetworkX\'s Dijkstra raises "Contradictory paths found".\nInteger weights are left to NetworkX where the number of nodes times the heaviest absolute\nweight reaches 2**62, as a length could then pass 2**63.',
    "disjoint_union": "Edge weights come back in the one type their matrix holds: mixed ints and floats as\nfloats (1 as 1.0), bools mixed with numbers as numbers (True as 1 or 1.0), and NumPy\nscalars as Python numbers. Weights that would hold an int past 2**53 as a float, such as\none beside a float, or that are all ints held as floats, such as `np.uint64` beside a\nsigned int, are left to NetworkX.",
    "eccentricity": 'A precomputed `sp`, the null graph, and with `weight` an iterator `v`, are\nleft to NetworkX.\nLengths are Bellman-Ford\'s, so a negative edge without a negative cycle is answered where\nNetworkX\'s Dijkstra raises "Contradictory paths found".\nInteger weights are left to NetworkX where the number of nodes times the heaviest absolute\nweight reaches 2**62, as a length could then pass 2**63.',
    "edge_betweenness_centrality": "Unweighted: a call with `weight`, or with `k` short of every node, is left to NetworkX.\nThe edges come by their first ends in node order, then by their second ends in node\norder, which may differ from the order of `G.edges()`.",
    "edge_betweenness_centrality_subset": "Unweighted: a call with `weight` is left to NetworkX. The edges come by their first ends\nin node order, then by their second ends in node order, which may differ from the order\nof `G.edges()`.",
    "ego_graph": 'With `distance`, lengths are Bellman-Ford\'s, so a negative edge without a negative\ncycle is answered where NetworkX\'s Dijkstra raises "Contradictory paths found", and\ninteger weights are left to NetworkX where the number of nodes times the heaviest\nabsolute weight reaches 2**62, as a length could then pass 2**63.\nEdge weights come back in the one type their matrix holds: mixed ints and floats as\nfloats (1 as 1.0), bools mixed with numbers as numbers (True as 1 or 1.0), and NumPy\nscalars as Python numbers. Weights that would hold an int past 2**53 as a float, such as\none beside a float, or that are all ints held as floats, such as `np.uint64` beside a\nsigned int, are left to NetworkX.',
    "floyd_warshall": "Integer weights are left to NetworkX where the number of nodes times the heaviest absolute\nweight reaches 2**62, as a length could then pass 2**63.",
    "floyd_warshall_predecessor_and_distance": "Integer weights are left to NetworkX where the number of nodes times the heaviest absolute\nweight reaches 2**62, as a length could then pass 2**63.",
    "group_closeness_centrality": "Unweighted: a call with `weight` is left to NetworkX.",
    "gutman_index": 'A graph with a node named "weight" is left to NetworkX.\nInteger weights are left to NetworkX where the number of nodes times the heaviest absolute\nweight reaches 2**62, or where the sum over one node\'s targets could reach 2**63.',
    "harmonic_centrality": 'Lengths are Bellman-Ford\'s, so a negative edge without a negative cycle is answered where\nNetworkX\'s Dijkstra raises "Contradictory paths found".',
    "harmonic_diameter": 'A precomputed `sp` is left to NetworkX.\nLengths are Bellman-Ford\'s, so a negative edge without a negative cycle is answered where\nNetworkX\'s Dijkstra raises "Contradictory paths found".',
    "hits": 'A graph with nodes and no edges gets 0.0 for every node, where NetworkX\'s power\niteration does not converge. `method="svd"` is left to NetworkX.',
    "hyper_wiener_index": "Integer weights are left to NetworkX where the number of nodes times the heaviest absolute\nweight reaches 2**62, or where the sum over one node's targets could reach 2**63.",
    "k_core": "A precomputed `core_number`, or a `k` that is not a real number, is left to NetworkX.\nEdge weights come back in the one type their matrix holds: mixed ints and floats as\nfloats (1 as 1.0), bools mixed with numbers as numbers (True as 1 or 1.0), and NumPy\nscalars as Python numbers. Weights that would hold an int past 2**53 as a float, such as\none beside a float, or that are all ints held as floats, such as `np.uint64` beside a\nsigned int, are left to NetworkX.",
    "k_corona": "A precomputed `core_number`, or a `k` that is not a real number, is left to NetworkX.\nEdge weights come back in the one type their matrix holds: mixed ints and floats as\nfloats (1 as 1.0), bools mixed with numbers as numbers (True as 1 or 1.0), and NumPy\nscalars as Python numbers. Weights that would hold an int past 2**53 as a float, such as\none beside a float, or that are all ints held as floats, such as `np.uint64` beside a\nsigned int, are left to NetworkX.",
    "k_crust": "A precomputed `core_number`, or a `k` that is not a real number, is left to NetworkX.\nEdge weights come back in the one type their matrix holds: mixed ints and floats as\nfloats (1 as 1.0), bools mixed with numbers as numbers (True as 1 or 1.0), and NumPy\nscalars as Python numbers. Weights that would hold an int past 2**53 as a float, such as\none beside a float, or that are all ints held as floats, such as `np.uint64` beside a\nsigned int, are left to NetworkX.",
    "k_shell": "A precomputed `core_number`, or a `k` that is not a real number, is left to NetworkX.\nEdge weights come back in the one type their matrix holds: mixed ints and floats as\nfloats (1 as 1.0), bools mixed with numbers as numbers (True as 1 or 1.0), and NumPy\nscalars as Python numbers. Weights that would hold an int past 2**53 as a float, such as\none beside a float, or that are all ints held as floats, such as `np.uint64` beside a\nsigned int, are left to NetworkX.",
    "k_truss": "Edge weights come back in the one type their matrix holds: mixed ints and floats as\nfloats (1 as 1.0), bools mixed with numbers as numbers (True as 1 or 1.0), and NumPy\nscalars as Python numbers. Weights that would hold an int past 2**53 as a float, such as\none beside a float, or that are all ints held as floats, such as `np.uint64` beside a\nsigned int, are left to NetworkX.",
    "local_efficiency": "The cost is the breadth-first levels times the chunks of walks, so a node whose\nneighbors induce long paths (the hub of a wheel) is no faster than in NetworkX; the\nmemory stays bounded.",
    "negative_edge_cycle": "Integer weights are left to NetworkX where the number of nodes times the heaviest absolute\nweight reaches 2**62, as a length could then pass 2**63.",
    "node_degree_xy": 'The pairs come by edge, both ends in node order, not in NetworkX\'s adjacency order.\nNetworkX\'s own `degree_mixing_dict` takes these degrees as keys.\nA weighted degree is an int where the weights are all integers, and a float where any is\na float; NetworkX adds up an int for a node whose own weights are all integers, or that\nhas none, so there an equal float stands for its int.\nOn a directed graph, an `x` or `y` other than "in" or "out" is left to NetworkX, as are\ncomplex weights and float weights whose sums FP64 could round: the weighted degrees are\nkeys, so the weights must all be multiples of one power of two whose sums stay below\n2**52 of it, so that each weighted degree is NetworkX\'s, bit for bit.\nInteger weights are left to NetworkX where a weighted degree could reach 2**63: where the\nabsolute values one node adds (a self-loop\'s twice) sum to that.',
    "periphery": '`usebounds` bounds the eccentricities on an undirected graph whose lengths are integers;\nelsewhere every one is computed. The null graph is left to NetworkX.\nLengths are Bellman-Ford\'s, so a negative edge without a negative cycle is answered where\nNetworkX\'s Dijkstra raises "Contradictory paths found".\nInteger weights are left to NetworkX where the number of nodes times the heaviest absolute\nweight reaches 2**62, as a length could then pass 2**63.',
    "radius": '`usebounds` bounds the eccentricities on an undirected graph whose lengths are integers;\nelsewhere every one is computed. The null graph is left to NetworkX.\nLengths are Bellman-Ford\'s, so a negative edge without a negative cycle is answered where\nNetworkX\'s Dijkstra raises "Contradictory paths found".\nInteger weights are left to NetworkX where the number of nodes times the heaviest absolute\nweight reaches 2**62, as a length could then pass 2**63.',
    "reverse": "Edge weights come back in the one type their matrix holds: mixed ints and floats as\nfloats (1 as 1.0), bools mixed with numbers as numbers (True as 1 or 1.0), and NumPy\nscalars as Python numbers. Weights that would hold an int past 2**53 as a float, such as\none beside a float, or that are all ints held as floats, such as `np.uint64` beside a\nsigned int, are left to NetworkX.",
    "schultz_index": 'A graph with a node named "weight" is left to NetworkX.\nInteger weights are left to NetworkX where the number of nodes times the heaviest absolute\nweight reaches 2**62, or where the sum over one node\'s targets could reach 2**63.',
    "single_source_bellman_ford_path_length": "Integer weights are left to NetworkX where the number of nodes times the heaviest absolute\nweight reaches 2**62, as a length could then pass 2**63.",
    "union": "Edge weights come back in the one type their matrix holds: mixed ints and floats as\nfloats (1 as 1.0), bools mixed with numbers as numbers (True as 1 or 1.0), and NumPy\nscalars as Python numbers. Weights that would hold an int past 2**53 as a float, such as\none beside a float, or that are all ints held as floats, such as `np.uint64` beside a\nsigned int, are left to NetworkX.",
    "volume": "Integer weights are left to NetworkX where their absolute values sum to 2**63 or more, or to 2**63 over the most times `S` names one node.\nWith `weight`, an iterator `S` is left to NetworkX.",
    "wiener_index": 'Lengths are Bellman-Ford\'s, so a negative edge without a negative cycle is answered where\nNetworkX\'s Dijkstra raises "Contradictory paths found".\nInteger weights are left to NetworkX where the number of nodes times the heaviest absolute\nweight reaches 2**62, or where the sum over one node\'s targets could reach 2**63.',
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
