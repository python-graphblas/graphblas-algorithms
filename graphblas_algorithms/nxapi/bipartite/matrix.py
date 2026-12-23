import numpy as np
from scipy.sparse import coo_array

from graphblas_algorithms.classes._values import check_fits
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import class_to_make, make_graph
from ..exception import NetworkXError

__all__ = ["biadjacency_matrix", "from_biadjacency_matrix"]


def from_biadjacency_matrix(
    A, create_using=None, edge_attribute="weight", *, row_order=None, column_order=None
):
    cls = class_to_make(create_using)
    n, m = A.shape
    labels = None
    if row_order is not None or column_order is not None:
        rows = range(n) if row_order is None else list(row_order)
        cols = range(n, n + m) if column_order is None else list(column_order)
        if len(rows) != n:
            raise ValueError(f"Length of row_order does not match number of rows in A ({n})")
        if len(cols) != m:
            raise ValueError(f"Length of column_order does not match number of columns in A ({m})")
        labels = [*rows, *cols]
    A = A.tocoo()  # with its entries in the order in which NetworkX adds them as edges
    G = make_graph(
        cls.from_coo,
        A.row,
        n + A.col.astype(np.int64),
        A.data,
        weight=edge_attribute,
        n=n + m,
        id_to_key=labels,
    )
    G._node_attrs["bipartite"] = dict(zip(G, [0] * n + [1] * m, strict=True))
    return G


def biadjacency_matrix(G, row_order, column_order=None, dtype=None, weight="weight", format="csr"):
    G = to_graph(G, weight=weight)
    if len(row_order) == 0:
        raise NetworkXError("row_order is empty list")
    row_set = set(row_order)
    if len(row_set) < len(row_order):
        raise NetworkXError("Ambiguous ordering: `row_order` contained duplicates.")
    if column_order is None:
        column_order = [node for node in G if node not in row_set]
    if len(set(column_order)) < len(column_order):
        raise NetworkXError("Ambiguous ordering: `column_order` contained duplicates.")
    row_ids, row_places = _in_graph(G, row_order)
    col_ids, col_places = _in_graph(G, column_order)
    rows, cols, values = G._A[row_ids, col_ids].new().to_coo()
    rows, col_ids, cols = row_places[rows], col_ids[cols], col_places[cols]
    if not G.is_directed():
        # NetworkX takes each edge once. It matters for an edge between two nodes of `row_order`:
        # only the first of them has it.
        first = np.full(len(G), len(row_order))
        first[row_ids] = row_places
        once = rows <= first[col_ids]
        rows, cols, values = rows[once], cols[once], values[once]
    if dtype is not None:
        check_fits(values, dtype)
    A = coo_array((values, (rows, cols)), (len(row_order), len(column_order)), dtype)
    try:
        return A.asformat(format)
    except ValueError as err:
        raise NetworkXError(f"Unknown sparse array format: {format}") from err


def _in_graph(G, nodes):
    """The ids of the `nodes` that `G` has, and their places among `nodes`."""
    ids = np.array([G._key_to_id.get(node, -1) for node in nodes], np.int64)
    [places] = np.nonzero(ids >= 0)
    return ids[places], places
