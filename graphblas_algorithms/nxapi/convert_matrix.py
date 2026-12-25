import networkx as nx
import numpy as np

from graphblas_algorithms.algorithms._chunks import check_dense
from graphblas_algorithms.classes._properties import rowwise
from graphblas_algorithms.classes._values import PRESERVE, check_fits
from graphblas_algorithms.classes.digraph import to_graph

from ._utils import can_run, check_dense_nodelist, class_to_make, make_graph
from .exception import NetworkXError
from .linalg import graphmatrix

__all__ = [
    "from_numpy_array",
    "from_pandas_adjacency",
    "from_pandas_edgelist",
    "from_scipy_sparse_array",
    "to_numpy_array",
    "to_pandas_adjacency",
    "to_pandas_edgelist",
    "to_scipy_sparse_array",
]


def from_pandas_edgelist(
    df, source="source", target="target", edge_attr=None, create_using=None, edge_key=None
):
    cls = class_to_make(create_using)
    if edge_attr is None:
        return make_graph(cls.from_edges, df[source], df[target], None, weight=None)
    if edge_attr is True:
        names = [name for name in df.columns if name not in (source, target)]
    else:
        names = edge_attr if isinstance(edge_attr, list | tuple) else [edge_attr]
    if len(names) == 0:
        raise NetworkXError(f"Invalid edge_attr argument: No columns found with name: {names}")
    if len(names) > 1:
        raise NotImplementedError(
            f"A GraphBLAS graph holds one value for each edge. Pass one name of {list(names)} as "
            "`edge_attr`, or None"
        )
    [name] = names
    try:
        values = df[name]
    except (KeyError, TypeError) as err:
        raise NetworkXError(f"Invalid edge_attr argument: {edge_attr}") from err
    return make_graph(cls.from_edges, df[source], df[target], values, weight=name)


def from_scipy_sparse_array(A, parallel_edges=False, create_using=None, edge_attribute="weight"):
    cls = class_to_make(create_using)
    n, m = A.shape
    if n != m:
        raise NetworkXError(f"Adjacency matrix not square: nx,ny={A.shape}")
    A = A.tocoo()  # with its entries in the order in which NetworkX adds them as edges
    return make_graph(cls.from_coo, A.row, A.col, A.data, weight=edge_attribute, n=n)


def from_numpy_array(
    A,
    parallel_edges=False,
    create_using=None,
    edge_attr="weight",
    *,
    nodelist=None,
    nonedge=0,
):
    cls = class_to_make(create_using)
    if A.ndim != 2:
        raise NetworkXError(f"Input array must be 2D, not {A.ndim}")
    n, m = A.shape
    if n != m:
        raise NetworkXError(f"Adjacency matrix not square: nx,ny={A.shape}")
    if A.dtype.kind not in "biufc":
        raise NotImplementedError(f"The array must be of numbers; got the type {A.dtype}")
    if nodelist is not None and len(nodelist) != n:
        raise ValueError("nodelist must have the same length as A.shape[0]")
    is_edge = A == A if nonedge != nonedge else A != nonedge  # noqa: PLR0124, SIM300 (NaN)
    rows, cols = np.nonzero(is_edge)
    if edge_attr in (None, False):  # as in NetworkX: 0 too, and not ""
        values = edge_attr = None
    else:
        values = np.asarray(A[rows, cols]).ravel()  # of a matrix too, or of a masked array
    return make_graph(cls.from_coo, rows, cols, values, weight=edge_attr, n=n, id_to_key=nodelist)


def from_pandas_adjacency(df, create_using=None, *, nonedge=0):
    try:
        df = df[df.index]
    except Exception as err:
        missing = list(set(df.index).difference(set(df.columns)))
        raise NetworkXError("Columns must match Indices.", f"{missing} not in columns") from err
    return from_numpy_array(df.values, False, create_using, nodelist=df.columns, nonedge=nonedge)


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
    check_dense(*A.shape, np.full(0, nonedge, dtype).itemsize)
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
    rows, cols, values = rowwise(A).to_coo(values=has_data)
    ends = [(source, rows), (target, cols)]
    if dtype is None:
        labels = pd.Series(G.id_to_key)
        # Labels of several types may have edges in only one.
        columns = {
            name: labels.take(ids).reset_index(drop=True).infer_objects() for name, ids in ends
        }
    else:
        # Lists, as in NetworkX: `dtype` does not make 1 of the label 1.5, and leaves tuples alone.
        columns = {name: G.list_to_keys(ids) for name, ids in ends}
    if has_data:
        columns[G._weight] = values
    return pd.DataFrame(columns, dtype=dtype)
