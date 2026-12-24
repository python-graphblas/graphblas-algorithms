from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.shortest_paths._lengths import without_nan_and_inf
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import check_dense_nodelist, networkx_errors, writable
from ..exception import NetworkXError

__all__ = [
    "floyd_warshall",
    "floyd_warshall_numpy",
    "floyd_warshall_predecessor_and_distance",
    "floyd_warshall_tree",
]


def floyd_warshall(G, weight="weight"):
    G = without_nan_and_inf(to_graph(G, weight=weight))
    with networkx_errors():
        D = algorithms.distances(G, weighted=True)
    # Every pair is present, inf when unreachable, as in NetworkX's defaultdict.
    return G.matrix_to_dicts(D, fill_value=float("inf"))


def floyd_warshall_predecessor_and_distance(G, weight="weight"):
    G = without_nan_and_inf(to_graph(G, weight=weight))
    with networkx_errors():
        P, D = algorithms.floyd_warshall_predecessor_and_distance(G, weighted=True)
    return (
        G.matrix_to_dicts(P, values_are_keys=True),
        G.matrix_to_dicts(D, fill_value=float("inf")),
    )


def floyd_warshall_tree(G, weight="weight"):
    # NetworkX has another algorithm for the same answer. It leaves some of the pairs without a path
    # out of its rows until they are read.
    return floyd_warshall_predecessor_and_distance(G, weight=weight)


def floyd_warshall_numpy(G, nodelist=None, weight="weight"):
    G = without_nan_and_inf(to_graph(G, weight=weight))
    if nodelist is not None:
        if not (len(nodelist) == len(G) == len(set(nodelist))):
            raise NetworkXError("nodelist must contain every node in G with no repeats.")
        check_dense_nodelist(G, nodelist)
    with networkx_errors():
        # In floats, as NetworkX's array is: integer distances could pass 2**63, and an integer
        # array cannot hold `inf` for unreachable pairs.
        D = algorithms.distances(G, weighted=True, dtype=float)
    if nodelist is not None:
        ids = G.list_to_ids(nodelist)
        D = D[ids, ids].new()
    return writable(D.to_dense(fill_value=float("inf"), dtype=float))
