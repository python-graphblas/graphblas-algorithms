from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.shortest_paths.weighted import without_nan_and_inf
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import check_dense_nodelist, writable
from ..exception import NetworkXError, NetworkXUnbounded

__all__ = ["floyd_warshall", "floyd_warshall_numpy", "floyd_warshall_predecessor_and_distance"]


def floyd_warshall(G, weight="weight"):
    G = without_nan_and_inf(to_graph(G, weight=weight))
    try:
        D = algorithms.floyd_warshall(G, is_weighted=weight is not None)
    except algorithms.exceptions.Unbounded as e:
        raise NetworkXUnbounded(*e.args) from e
    # Every pair is present, inf when unreachable, as in NetworkX's defaultdict.
    return G.matrix_to_nodenodemap(D, fill_value=float("inf"))


def floyd_warshall_predecessor_and_distance(G, weight="weight"):
    G = without_nan_and_inf(to_graph(G, weight=weight))
    try:
        P, D = algorithms.floyd_warshall_predecessor_and_distance(G, is_weighted=weight is not None)
    except algorithms.exceptions.Unbounded as e:
        raise NetworkXUnbounded(*e.args) from e
    return (
        G.matrix_to_nodenodemap(P, values_are_keys=True),
        G.matrix_to_nodenodemap(D, fill_value=float("inf")),
    )


def floyd_warshall_numpy(G, nodelist=None, weight="weight"):
    G = without_nan_and_inf(to_graph(G, weight=weight))
    if nodelist is not None:
        if not (len(nodelist) == len(G) == len(set(nodelist))):
            raise NetworkXError("nodelist must contain every node in G with no repeats.")
        check_dense_nodelist(G, nodelist)
    try:
        # In floats, as NetworkX's array is: integer distances could pass 2**63, and an integer
        # array cannot hold `inf` for unreachable pairs.
        D = algorithms.floyd_warshall(G, is_weighted=weight is not None, dtype=float)
    except algorithms.exceptions.Unbounded as e:
        raise NetworkXUnbounded(*e.args) from e
    if nodelist is not None:
        ids = G.list_to_ids(nodelist)
        D = D[ids, ids].new()
    return writable(D.to_dense(fill_value=float("inf"), dtype=float))
