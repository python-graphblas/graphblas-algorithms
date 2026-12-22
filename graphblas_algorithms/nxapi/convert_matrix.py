import numpy as np

from graphblas_algorithms.classes._utils import PRESERVE, check_fits
from graphblas_algorithms.classes.digraph import to_graph

from ._utils import can_run, check_dense_nodelist
from .exception import NetworkXError
from .linalg import graphmatrix

__all__ = [
    "to_numpy_array",
    "to_pandas_adjacency",
    "to_pandas_edgelist",
    "to_scipy_sparse_array",
]


def to_scipy_sparse_array(G, nodelist=None, dtype=None, weight="weight", format="csr"):
    G = to_graph(G, weight=weight, dtype=dtype)
    return graphmatrix.adjacency_matrix(G, nodelist, dtype, weight, format=format)


def _one_value_for_an_edge(bound):
    if bound["dtype"] is not None and np.dtype(bound["dtype"]).names:
        return "a structured dtype takes several values for an edge"
    return None


@can_run(_one_value_for_an_edge)
def to_numpy_array(
    G,
    nodelist=None,
    dtype=None,
    order=None,
    multigraph_weight=sum,
    weight="weight",
    nonedge=0.0,
):
    G = to_graph(G, weight=weight)
    check_dense_nodelist(G, nodelist)
    A = G.matrix
    if nodelist is not None:
        ids = G.list_to_ids(nodelist)
        A = A[ids, ids].new() if ids.size else type(A)(A.dtype)
    rows, cols, values = A.to_coo(values=weight is not None, sort=False)
    rv = np.full(A.shape, nonedge, dtype, order)
    if weight is not None:
        check_fits(values, rv.dtype)
    rv[rows, cols] = 1 if weight is None else values
    return rv


@can_run(_one_value_for_an_edge)
def to_pandas_adjacency(
    G,
    nodelist=None,
    dtype=None,
    order=None,
    multigraph_weight=sum,
    weight="weight",
    nonedge=0.0,
):
    import pandas as pd

    G = to_graph(G, weight=weight)
    labels = list(G) if nodelist is None else nodelist
    rv = to_numpy_array(G, nodelist, dtype, order, weight=weight, nonedge=nonedge)
    return pd.DataFrame(rv, index=labels, columns=labels)


def to_pandas_edgelist(
    G, source="source", target="target", nodelist=None, dtype=None, edge_key=None
):
    import networkx as nx
    import pandas as pd

    G = to_graph(G, weight=PRESERVE)
    if nodelist is not None:
        # The edges of a few nodes, in the order of the nodes: NetworkX's code reads those views.
        return nx.to_pandas_edgelist.orig_func(G, source, target, nodelist, dtype)
    A = G.matrix if G.is_directed() else G.get_property("U+")
    has_data = G._weight is not None and A.nvals > 0
    for which, name in [("Source", source), ("Target", target)]:
        if has_data and name == G._weight:
            raise NetworkXError(f"{which} name {name!r} is an edge attr name")
    rows, cols, values = A.to_coo(values=has_data, sort=True)
    labels = pd.Series(G.id_to_key)
    # Labels of several types may have edges in only one.
    columns = {
        name: labels.take(ids).reset_index(drop=True).infer_objects()
        for name, ids in [(source, rows), (target, cols)]
    }
    if has_data:
        columns[G._weight] = values
    return pd.DataFrame(columns, dtype=dtype)
