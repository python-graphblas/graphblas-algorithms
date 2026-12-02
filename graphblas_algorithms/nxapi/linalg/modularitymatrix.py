import numpy as np
from graphblas import io as gb_io

from graphblas_algorithms import linalg
from graphblas_algorithms.classes.digraph import to_directed_graph
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from .._utils import _read_apart, _signs, check_nodelist

__all__ = ["directed_modularity_matrix", "modularity_matrix"]


def _all_nan_if_no_edges(G, nodelist):
    """NetworkX's answer when the rows `nodelist` selects hold no edge, or None.

    `A - outer(k, k) / (2 * m)` with `m` zero is 0/0 in every entry.
    """
    if nodelist is None:
        n, nvals = len(G), G._A.nvals
    else:
        ids = G.list_to_ids(nodelist)
        n, nvals = len(ids), G._A[ids, ids].new().nvals
    return np.full((n, n), np.nan) if nvals == 0 else None


def _for_networkx_arithmetic(G, nodelist, weight):
    """The weights `nodelist` selects as NetworkX holds them, if NetworkX's arithmetic decides.

    A NaN or infinite value makes `m` NaN or infinite, and NetworkX's
    `A - outer(k, k) / (2 * m)` then gives NaN in every row and column whose `k` is not finite,
    and in a zero row or column beside one (0 times inf), where the sparse product here has no
    entry. Every other entry is `A` less a zero, as a finite product over an infinite `m` is
    zero. Weights that are all 0 make `m` 0, and NetworkX divides by it; weights of both signs
    can make `m` cancel, to 0 or to a small number, by the order NetworkX adds in. So these are
    computed with NetworkX's own arithmetic on the same SciPy array. Otherwise None.
    """
    if weight is None:
        return None
    largest, negative = _signs(G)
    positive = largest is not None and largest > 0
    if positive and nodelist is None and not negative and not any(_read_apart(G)):
        return None
    if nodelist is None:
        A = G._A
    else:
        ids = G.list_to_ids(nodelist)
        A = G._A[ids, ids].new()
    import scipy as sp

    A = sp.sparse.csr_array(gb_io.to_scipy_sparse(A, format="csr"))
    if np.isfinite(A.data).all() and (A.data >= 0).all() and (A.data > 0).any():
        return None
    return A


@not_implemented_for("directed")
@not_implemented_for("multigraph")
def modularity_matrix(G, nodelist=None, weight=None):
    G = to_undirected_graph(G, weight=weight)
    check_nodelist(G, nodelist)
    if (all_nan := _all_nan_if_no_edges(G, nodelist)) is not None:
        return all_nan
    if (A := _for_networkx_arithmetic(G, nodelist, weight)) is not None:
        k = A.sum(axis=1)
        m = k.sum() * 0.5
        with np.errstate(invalid="ignore", divide="ignore"):
            X = np.outer(k, k) / (2 * m)
            return A - X
    rv = linalg.modularity_matrix(G, nodelist, is_weighted=weight is not None)
    return rv.to_dense(fill_value=0)


@not_implemented_for("undirected")
@not_implemented_for("multigraph")
def directed_modularity_matrix(G, nodelist=None, weight=None):
    G = to_directed_graph(G, weight=weight)
    check_nodelist(G, nodelist)
    if (all_nan := _all_nan_if_no_edges(G, nodelist)) is not None:
        return all_nan
    if (A := _for_networkx_arithmetic(G, nodelist, weight)) is not None:
        k_in = A.sum(axis=0)
        k_out = A.sum(axis=1)
        m = k_in.sum()
        with np.errstate(invalid="ignore", divide="ignore"):
            X = np.outer(k_out, k_in) / m
            return A - X
    rv = linalg.directed_modularity_matrix(G, nodelist, is_weighted=weight is not None)
    return rv.to_dense(fill_value=0)
