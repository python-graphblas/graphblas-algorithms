import numpy as np
from graphblas import io as gb_io

from graphblas_algorithms import linalg
from graphblas_algorithms.algorithms._helpers import check_real
from graphblas_algorithms.classes._utils import check_fits
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.classes.graph import Graph

from .._utils import can_run, check_nodelist, no_other_edges, should_run, to_scipy_sparse
from ..exception import NetworkXError

__all__ = ["adjacency_matrix", "incidence_matrix"]


def adjacency_matrix(G, nodelist=None, dtype=None, weight="weight", *, format="csr"):
    G = to_graph(G, weight=weight, dtype=dtype)
    check_nodelist(G, nodelist)
    rv = linalg.adjacency_matrix(G, nodelist, dtype=dtype)
    rv = to_scipy_sparse(rv) if dtype is None else gb_io.to_scipy_sparse(rv)
    try:
        return rv.asformat(format)
    except ValueError as err:
        raise NetworkXError(f"Unknown sparse matrix format: {format}") from err


def _order_is_known(bound):
    if bound["edgelist"] is not None or isinstance(bound["G"], Graph):
        return None
    return "the columns are in the order of the graph's edges, which a conversion does not keep"


@can_run(_order_is_known)
@should_run(no_other_edges)
def incidence_matrix(G, nodelist=None, edgelist=None, oriented=False, weight=None, *, dtype=None):
    G = to_graph(G, weight=weight)
    if edgelist is not None:
        import networkx as nx

        return nx.incidence_matrix.orig_func(G, nodelist, edgelist, oriented, weight, dtype=dtype)
    import scipy as sp

    # In the order of `G.edges`
    A = G.matrix if G.is_directed() else G.get_property("U+")
    tails, heads, weights = A.to_coo(sort=True)
    columns = np.flatnonzero(tails != heads)  # that of a self-loop is empty
    tails, heads, weights = tails[columns], heads[columns], weights[columns]
    shape = (len(G), A.nvals)
    if nodelist is not None:
        place = {node: i for i, node in enumerate(nodelist)}
        rows = np.array([place.get(node, -1) for node in G], np.int64)
        if (outside := (rows[tails] < 0) | (rows[heads] < 0)).any():
            u, v = G.list_to_keys([tails[outside][0], heads[outside][0]])
            raise NetworkXError(f"node {u} or {v} in edgelist but not in nodelist")
        tails, heads = rows[tails], rows[heads]
        shape = (len(nodelist), A.nvals)
    dtype = np.dtype(dtype)  # float64 for None
    if dtype.kind in "iuf":
        check_real(A, "The weights")
    if oriented:  # needs a signed type
        weights = weights.astype(np.result_type(weights, np.int64))
    values = np.r_[-weights if oriented else weights, weights]
    check_fits(values, dtype)
    ends = (np.r_[tails, heads], np.r_[columns, columns])
    return sp.sparse.csc_array((values.astype(dtype), ends), shape)
