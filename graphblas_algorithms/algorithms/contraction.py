import numpy as np
from graphblas import Matrix, Vector, binary, select
from graphblas.core.utils import ensure_type
from graphblas.semiring import plus_first, plus_second

from ._helpers import as_graph, checked_sum_type

__all__ = ["contract"]


def contract(G, labels):
    """The graph between groups of nodes, with one node for each group.

    Parameters
    ----------
    G : Graph, DiGraph or Matrix
    labels : Vector
        The group of each node, such as the result of `component_labels` or `label_propagation`,
        or a column of data. A node without a value is left out, and its edges with it.

    Returns
    -------
    Graph or DiGraph
        Undirected if `G` is. Its nodes are the labels, in increasing order. Row `i` of its matrix
        is the `i`-th of them, not label `i`: in a result `Q`, `Q.list_to_ids([2, 5])` gives the
        rows of labels 2 and 5.

        The weight of an edge is the sum of the weights of the edges from one group to the other, or
        their number if `G` has no weights. The edges inside a group make a self-loop, so the
        degrees of the nodes in a group add up to the degree of the group.
    """
    G = as_graph(G)
    labels = ensure_type(labels, Vector)
    if labels.size != len(G):
        raise ValueError(f"`labels` has size {labels.size}, but the graph has {len(G)} nodes")
    nodes, values = labels.to_coo()
    names, groups = np.unique(values, return_inverse=True)
    members = Matrix.from_coo(groups, nodes, True, nrows=names.size, ncols=len(G))
    dtype = checked_sum_type(G, "sum")
    # One direction of each undirected edge, so that an edge inside a group is added once
    A = G._A if G.is_directed() else G.get_property("U+")
    A = plus_first[dtype](A @ members.T).new()
    A = plus_second[dtype](members @ A).new(name="contracted")
    if not G.is_directed():
        A(binary.plus) << select.offdiag(A).new().T
    weight = G._weight or "weight"
    return type(G)(A, id_to_key=names.tolist(), weight=weight, assume_symmetric=True)
