import numpy as np

from graphblas_algorithms import linalg
from graphblas_algorithms.classes.digraph import to_directed_graph
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from .._utils import check_nodelist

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


@not_implemented_for("directed")
@not_implemented_for("multigraph")
def modularity_matrix(G, nodelist=None, weight=None):
    G = to_undirected_graph(G, weight=weight)
    check_nodelist(G, nodelist)
    if (all_nan := _all_nan_if_no_edges(G, nodelist)) is not None:
        return all_nan
    rv = linalg.modularity_matrix(G, nodelist, is_weighted=weight is not None)
    return rv.to_dense(fill_value=0)


@not_implemented_for("undirected")
@not_implemented_for("multigraph")
def directed_modularity_matrix(G, nodelist=None, weight=None):
    G = to_directed_graph(G, weight=weight)
    check_nodelist(G, nodelist)
    if (all_nan := _all_nan_if_no_edges(G, nodelist)) is not None:
        return all_nan
    rv = linalg.directed_modularity_matrix(G, nodelist, is_weighted=weight is not None)
    return rv.to_dense(fill_value=0)
