from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import check_dense_nodelist
from ..exception import NetworkXError

__all__ = ["floyd_warshall", "floyd_warshall_numpy", "floyd_warshall_predecessor_and_distance"]


def floyd_warshall(G, weight="weight"):
    G = to_graph(G, weight=weight)
    D = algorithms.floyd_warshall(G, is_weighted=weight is not None)
    return G.matrix_to_nodenodemap(D)


def floyd_warshall_predecessor_and_distance(G, weight="weight"):
    G = to_graph(G, weight=weight)
    P, D = algorithms.floyd_warshall_predecessor_and_distance(G, is_weighted=weight is not None)
    return (
        G.matrix_to_nodenodemap(P, values_are_keys=True),
        G.matrix_to_nodenodemap(D, fill_value=float("inf")),
    )


def floyd_warshall_numpy(G, nodelist=None, weight="weight"):
    G = to_graph(G, weight=weight)
    if nodelist is not None:
        if not (len(nodelist) == len(G) == len(set(nodelist))):
            raise NetworkXError("nodelist must contain every node in G with no repeats.")
        check_dense_nodelist(G, nodelist)
        permutation = G.list_to_ids(nodelist)
    else:
        permutation = None
    try:
        D = algorithms.floyd_warshall_predecessor_and_distance(
            G, is_weighted=weight is not None, compute_predecessors=False, permutation=permutation
        )[1]
    except algorithms.exceptions.GraphBlasAlgorithmException as e:
        raise NetworkXError(*e.args) from e
    # A float array, as NetworkX's: an integer one cannot hold `inf` for unreachable pairs.
    return D.dup(float).to_dense(fill_value=float("inf"))
