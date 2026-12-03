from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import check_dense_nodelist, check_finite_weights, check_float_sums
from ..exception import NetworkXError, NetworkXUnbounded

__all__ = ["floyd_warshall", "floyd_warshall_numpy", "floyd_warshall_predecessor_and_distance"]


def floyd_warshall(G, weight="weight"):
    G = to_graph(G, weight=weight)
    check_finite_weights(G, "floyd_warshall")
    check_float_sums(G, "floyd_warshall")
    try:
        D = algorithms.floyd_warshall(G, is_weighted=weight is not None)
    except algorithms.exceptions.Unbounded as e:
        raise NetworkXUnbounded(*e.args) from e
    # Every pair is present, inf when unreachable, as in NetworkX's defaultdict.
    return G.matrix_to_nodenodemap(D, fill_value=float("inf"))


def floyd_warshall_predecessor_and_distance(G, weight="weight"):
    G = to_graph(G, weight=weight)
    check_finite_weights(G, "floyd_warshall_predecessor_and_distance")
    check_float_sums(G, "floyd_warshall_predecessor_and_distance")
    try:
        P, D = algorithms.floyd_warshall_predecessor_and_distance(G, is_weighted=weight is not None)
    except algorithms.exceptions.Unbounded as e:
        raise NetworkXUnbounded(*e.args) from e
    return (
        G.matrix_to_nodenodemap(P, values_are_keys=True),
        G.matrix_to_nodenodemap(D, fill_value=float("inf")),
    )


def floyd_warshall_numpy(G, nodelist=None, weight="weight"):
    G = to_graph(G, weight=weight)
    check_finite_weights(G, "floyd_warshall_numpy")
    check_float_sums(G, "floyd_warshall_numpy")
    if nodelist is not None:
        if not (len(nodelist) == len(G) == len(set(nodelist))):
            raise NetworkXError("nodelist must contain every node in G with no repeats.")
        check_dense_nodelist(G, nodelist)
        permutation = G.list_to_ids(nodelist)
    else:
        permutation = None
    try:
        # In floats, as NetworkX's array is: integer distances could pass 2**63, and an integer
        # array cannot hold `inf` for unreachable pairs.
        D = algorithms.floyd_warshall_predecessor_and_distance(
            G,
            is_weighted=weight is not None,
            compute_predecessors=False,
            permutation=permutation,
            dtype=float,
        )[1]
    # Unbounded first: it subclasses the exception below.
    except algorithms.exceptions.Unbounded as e:
        raise NetworkXUnbounded(*e.args) from e
    except algorithms.exceptions.GraphBlasAlgorithmException as e:
        raise NetworkXError(*e.args) from e
    return D.to_dense(fill_value=float("inf"))
