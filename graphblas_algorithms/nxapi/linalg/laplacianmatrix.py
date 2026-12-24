from graphblas_algorithms import linalg
from graphblas_algorithms.algorithms._chunks import check_dense
from graphblas_algorithms.classes.digraph import to_directed_graph, to_graph

from .._utils import check_dense_nodelist, check_nodelist, networkx_errors, to_scipy, writable
from ..exception import NetworkXError

__all__ = [
    "directed_combinatorial_laplacian_matrix",
    "directed_laplacian_matrix",
    "laplacian_matrix",
    "magnetic_laplacian_matrix",
    "normalized_laplacian_matrix",
]


def directed_laplacian_matrix(G, nodelist=None, weight="weight", walk_type=None, alpha=0.95):
    G = to_directed_graph(G, weight=weight)
    return _directed_laplacian(G, nodelist, walk_type, alpha, normalized=True)


def directed_combinatorial_laplacian_matrix(
    G, nodelist=None, weight="weight", walk_type=None, alpha=0.95
):
    G = to_directed_graph(G, weight=weight)
    return _directed_laplacian(G, nodelist, walk_type, alpha, normalized=False)


@networkx_errors()
def _directed_laplacian(G, nodelist, walk_type, alpha, *, normalized):
    if walk_type is not None or len(G) > 0:  # or else NetworkX has another error for no nodes
        check_nodelist(G, nodelist)
    options = {"walk_type": walk_type, "alpha": alpha, "normalized": normalized}
    try:
        L = linalg.directed_laplacian_matrix.unchecked(G, nodelist, weighted=True, **options)
    except ValueError as e:
        raise NetworkXError(*e.args) from e
    check_dense(*L.shape)
    return writable(L.to_dense(fill_value=0))


def laplacian_matrix(G, nodelist=None, weight="weight"):
    G = to_graph(G, weight=weight)
    check_nodelist(G, nodelist)
    rv = linalg.laplacian_matrix(G, nodelist, weighted=True)
    return to_scipy(rv)


def magnetic_laplacian_matrix(G, *, nodelist=None, normalized=False, q=0.25, weight="weight"):
    G = to_directed_graph(G, weight=weight)
    # Not `check_nodelist`: NetworkX has a 0 by 0 answer for no nodes
    check_dense_nodelist(G, nodelist)
    rv = linalg.magnetic_laplacian_matrix(G, nodelist, q=q, normalized=normalized, weighted=True)
    return to_scipy(rv)


def normalized_laplacian_matrix(G, nodelist=None, weight="weight"):
    G = to_graph(G, weight=weight)
    check_nodelist(G, nodelist)
    rv = linalg.normalized_laplacian_matrix.unchecked(G, nodelist, weighted=True)
    return to_scipy(rv)
