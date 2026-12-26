import numpy as np
from graphblas import Matrix, binary, select
from graphblas.semiring import plus_first, plus_second

from ._helpers import as_graph, check_argument, checked_sum_type

__all__ = ["contract", "contracted_nodes"]


def contract(G, labels):
    """The graph between groups of nodes, with one node for each group.

    Parameters
    ----------
    G : Graph, DiGraph or Matrix
    labels : Vector
        The group of each node, such as the result of `component_labels` or `label_propagation`,
        or a column of data. A node without a value is left out, and its edges with it, so a set of
        nodes, such as `dominating_set` returns, makes a graph of one node. For the pairs of a
        matching, see `maximal_matching`, whose result is not a label for each pair.

    Returns
    -------
    Graph or DiGraph
        Undirected if `G` is. Its nodes are the labels, in increasing order. Row `i` of its matrix
        is the `i`-th of them, not label `i`: in a result `Q`, `Q.list_to_ids([2, 5])` gives the
        rows of labels 2 and 5.

        The weight of an edge is the sum of the weights of the edges from one group to the other, or
        their number if `G` has no weights. The edges inside a group make a self-loop, so the
        degrees of the nodes in a group add up to the degree of the group.

    Examples
    --------
    Friendships within and between two school years. Those within a year make a self-loop:

    >>> import graphblas_algorithms as ga
    >>> one = ["ann", "ann", "bob", "cat", "dan", "dan", "eve"]
    >>> other = ["bob", "cat", "cat", "dan", "eve", "fay", "fay"]
    >>> friends = ga.Graph.from_edges(one, other)
    >>> year = {"ann": 7, "bob": 7, "cat": 7, "dan": 8, "eve": 8, "fay": 8}
    >>> years = ga.contract(friends, friends.dict_to_vector(year))
    >>> for a, b, number in zip(*years.to_edges()):
    ...     print(a, b, number)
    7 7 3
    7 8 1
    8 8 3
    """
    G = as_graph(G)
    check_argument(G, labels, "labels")
    nodes, values = labels.to_coo()
    names, groups = np.unique(values, return_inverse=True)
    members = Matrix.from_coo(groups, nodes, True, nrows=names.size, ncols=len(G))
    A = sums_between(G, members)
    weight = G._weight or "weight"
    return type(G)(A, id_to_key=names.tolist(), weight=weight, assume_symmetric=True)


def sums_between(G, members):
    """The sum of the weights of the edges from one group to another, or their number.

    Row `i` of the Matrix `members` has an entry for each node of group `i`.
    """
    dtype = checked_sum_type(G, "sum")
    # One direction of each undirected edge, so that an edge inside a group is added once
    A = G._A if G.is_directed() else G.get_property("U+")
    A = plus_first[dtype](A @ members.T).new()
    A = plus_second[dtype](members @ A).new(name="contracted")
    if not G.is_directed():
        A(binary.plus) << select.offdiag(A).new().T
    return A


def contracted_nodes(G, u, v, *, self_loops=True):
    """A new graph in which node `v` is merged into node `u`.

    The edges of `v` become edges of `u`. Where `u` has the same edge already, that one stays, with
    its weight. An edge between the two becomes a self-loop, or is left out if `self_loops` is
    False. To merge many nodes, and add up the weights, use `contract`.

    Parameters
    ----------
    G : Graph, DiGraph or Matrix
    u, v : label
    self_loops : bool

    Returns
    -------
    Graph or DiGraph
        Undirected if `G` is. Row `i` of its matrix is node `list(result)[i]`, not row `i` of `G`.
    """
    G = as_graph(G)
    i, j = G.list_to_ids([u, v]).tolist()
    if i == j:
        raise ValueError(f"A node cannot be merged into itself: {u!r}")
    A = G._A
    B = A.dup()
    B[i, :] << binary.first(A[i, :].new() | A[j, :].new())
    column = binary.first(A[:, i].new() | A[:, j].new()).new()
    # The self-loop of `u`, in the order NetworkX finds the edges that become one. To delete it from
    # `B`, which may have changes that wait, can crash SuiteSparse:GraphBLAS 10.5.
    del column[i]
    for edge in [(i, i), (i, j), (j, j), (j, i)] if self_loops else [(i, i), (j, j)]:
        if edge in A:
            column[i] = A.get(*edge)
            break
    B[:, i] << column
    kept = np.delete(np.arange(len(G)), j)
    return G.subgraph_of(B[kept, kept].new(), kept)
