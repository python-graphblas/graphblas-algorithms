from graphblas import Matrix, binary, unary

from graphblas_algorithms.classes._values import joint_dtype

from .._chunks import check_memory
from .._helpers import as_graph
from ..exceptions import GraphBlasAlgorithmException

__all__ = [
    "compose",
    "difference",
    "disjoint_union",
    "full_join",
    "intersection",
    "symmetric_difference",
    "union",
]


def _check_kinds(first, *others):
    """Refuse directed graphs with undirected ones."""
    if any(G.is_directed() != first.is_directed() for G in others):
        raise GraphBlasAlgorithmException("All graphs must be directed or undirected.")


def _renamed(G, prefix):
    if prefix is None:
        return G
    labels = [f"{prefix}{key}" for key in G]
    if len(set(labels)) < len(G):
        raise NotImplementedError("`rename` gives two nodes, such as 1 and '1', the same name")
    return G._relabeled(labels)


def _aligned(G, H):
    """`H`'s matrix with its rows and columns in the order of `G`'s, which needs the same nodes."""
    if G._key_to_id == H._key_to_id:
        return H._A
    if G._key_to_id.keys() != H._key_to_id.keys():
        raise GraphBlasAlgorithmException(
            "Node sets of graphs not equal. `from_edges` takes a list of all nodes as `nodes`"
        )
    ids = H.list_to_ids(G)
    return H._A[ids, ids].new()


def _merge_attrs(rv, graphs):
    """Give `rv` the inputs' graph and node attributes; as in NetworkX, the last wins a clash."""
    for graph in graphs:
        rv.graph.update(graph.graph)
        for name, column in graph._node_attrs.items():
            rv._node_attrs.setdefault(name, {}).update(column)
    return rv


def _shared_weight(graphs, name):
    """The edge attribute the result of `name` carries, or a refusal.

    Where one graph is weighted and another is not, the result is weighted, and each bare
    edge weighs 1, as NetworkX reads an edge without data. One matrix cannot hold two
    attributes.
    """
    # a graph with no edges has no weight to disagree about
    weights = {graph._weight for graph in graphs if graph._A.nvals} - {None}
    if len(weights) > 1:
        first, second, *_ = sorted(weights, key=repr)
        raise NotImplementedError(
            f"{name} of graphs weighted by {first!r} and by {second!r} would need two values "
            "on an edge of one matrix"
        )
    return weights.pop() if weights else None


def _weighed(G, graphs, weight):
    """`G`'s matrix, with 1 on each edge if the result is weighted and `G` is bare."""
    if weight is None or G._weight is not None or not G._A.nvals:
        return G._A
    dtype = next(H._A.dtype for H in graphs if H._weight is not None and H._A.nvals)
    return unary.one(G._A).new(dtype=dtype)


def _result_dtype(A, B):
    """The dtype that holds the values of both; a Matrix with none has no say (it is often FP64)."""
    if not A.nvals:
        return B.dtype
    return joint_dtype(A, B) if B.nvals else A.dtype


def union(G, H, rename=()):
    """The graph with the nodes and edges of two graphs that have no node in common.

    `rename` holds a prefix for the labels of each, such as `("a-", "b-")`, or None to leave them.
    The nodes of `G` come first. If only one graph has weights, the edges of the other get 1.

    Raises GraphBlasAlgorithmException if a label is in both graphs, or if one is directed and the
    other is not, NotImplementedError if their weights have different names, and OverflowError if no
    type holds all weights exactly: neither int64 nor uint64 for -1 and 2**63, nor float for
    2**53 + 1.
    """
    return _union(G, H, rename, "union")


def _union(G, H, rename, name):
    G, H = as_graph(G), as_graph(H)
    _check_kinds(G, H)
    if rename:
        G = _renamed(G, rename[0])
        if len(rename) > 1:
            H = _renamed(H, rename[1])
    return _side_by_side(G, H, _labels_in_turn((G, H)), name)


def _labels_in_turn(graphs):
    """The `key_to_id` for the nodes of the first graph, then those of the second, and so on."""
    key_to_id = graphs[0]._key_to_id.copy()
    for G in graphs[1:]:
        n = len(key_to_id)
        key_to_id.update((key, n + i) for key, i in G._key_to_id.items())
        if len(key_to_id) < n + len(G):
            raise GraphBlasAlgorithmException(
                "The node sets of the graphs are not disjoint.\n"
                "Use `rename` to specify prefixes for the graphs or use\n"
                "disjoint_union(G1, G2, ..., GN)."
            )
    return key_to_id


def _side_by_side(G, H, key_to_id, name):
    """The graph with the edges of `G`, then of `H`; without `key_to_id`, ids are the labels."""
    weight = _shared_weight((G, H), name)
    A = _weighed(G, (G, H), weight)
    B = _weighed(H, (G, H), weight)
    C = Matrix(_result_dtype(A, B), A.nrows + B.nrows, A.ncols + B.ncols, name=name)
    C[: A.nrows, : A.ncols] = A
    C[A.nrows :, A.ncols :] = B
    return _merge_attrs(G._of(C, weight, key_to_id), (G, H))


def _numbered(G, start):
    """`G` as it goes into a disjoint union, where its nodes are numbered from `start` on."""
    # Its labels are not read after this, so none are made: a dict takes long for a large graph
    rv = G._of(G._A, G._weight)
    rv.graph.update(G.graph)
    rv._node_attrs = {
        name: {start + G._key_to_id[node]: value for node, value in column.items()}
        for name, column in G._node_attrs.items()
    }
    return rv


def disjoint_union(G, H):
    """The `union` of two graphs with nodes numbered from 0: those of `G`, then those of `H`."""
    G, H = as_graph(G), as_graph(H)
    _check_kinds(G, H)
    return _side_by_side(_numbered(G, 0), _numbered(H, len(G)), None, "disjoint_union")


def intersection(G, H):
    """The graph with the nodes and edges that are in both graphs, without weights.

    Raises GraphBlasAlgorithmException if one graph is directed and the other is not.
    """
    G, H = as_graph(G), as_graph(H)
    _check_kinds(G, H)
    return _in_all((G, H), "intersection")


def _in_all(graphs, name):
    """The graph of the nodes and edges that are in all of `graphs`."""
    first, *rest = graphs
    key_to_id = first._key_to_id
    matrices = [G._A for G in graphs]
    if any(G._key_to_id != key_to_id for G in rest):
        keys = list(key_to_id)
        for G in rest:
            keys = [key for key in keys if key in G._key_to_id]
        key_to_id = {key: i for i, key in enumerate(keys)}
        ids = [G.list_to_ids(keys) for G in graphs]
        matrices = [A[i, i].new() for A, i in zip(matrices, ids, strict=True)]
    C, *others = matrices
    for A in others or matrices:  # one by itself, as the result needs a matrix of its own
        C = binary.pair[int](C & A).new(name=name)
    # Bare edges, as in NetworkX, here and in the two differences
    return first._of(C, None, key_to_id)


def difference(G, H):
    """The graph with the edges of `G` that are not in `H`, without weights.

    Both need the same nodes, or this raises GraphBlasAlgorithmException. It also does if only `H`
    is directed. If only `G` is, an edge of `H` stands for one in each direction.
    """
    G, H = as_graph(G), as_graph(H)
    if not G.is_directed():
        # A directed G may lose the edges an undirected H has in either direction.
        _check_kinds(G, H)
    B = _aligned(G, H)
    C = unary.one[int](G._A).new(mask=~B.S, name="difference")
    return G._of(C, None, G._key_to_id)


def symmetric_difference(G, H):
    """The graph with the edges that are in one of two graphs and not in the other, without weights.

    Raises GraphBlasAlgorithmException if the graphs do not have the same nodes, or if one is
    directed and the other is not.
    """
    G, H = as_graph(G), as_graph(H)
    _check_kinds(G, H)
    A = G._A
    B = _aligned(G, H)
    both = binary.pair[bool](A & B).new(name="both")
    C = binary.pair[int](A | B, left_default=1, right_default=1).new(
        mask=~both.S, name="symmetric_difference"
    )
    return G._of(C, None, G._key_to_id)


def compose(G, H):
    """The graph with the nodes and edges that are in either of two graphs.

    Nodes with the same label are one node. The nodes of `G` come first. An edge in both graphs has
    the weight it has in `H`. If only one graph has weights, its edges keep them, and the edges that
    are only in the other get 1. Raises as `union` does, except that labels may be in both.
    """
    G, H = as_graph(G), as_graph(H)
    _check_kinds(G, H)
    weight = _shared_weight((G, H), "compose")
    A = _weighed(G, (G, H), weight)
    B = _weighed(H, (G, H), weight)
    C = A.dup(_result_dtype(A, B), name="compose")
    # An edge in both graphs takes H's value, as in NetworkX, unless H's edge is bare.
    accum = binary.first if weight is not None and H._weight is None else binary.second
    key_to_id = G._key_to_id
    if key_to_id == H._key_to_id:
        C(accum) << B
    elif len(H):  # an empty id list has no dtype, and there is nothing to write
        # G's nodes keep their ids, and H's other nodes follow
        if new := [key for key in H._key_to_id if key not in key_to_id]:
            key_to_id = key_to_id.copy()
            key_to_id.update(zip(new, range(len(G), len(G) + len(new)), strict=True))
        n = len(key_to_id)
        C.resize(n, n)  # many times faster than writing A into a larger Matrix
        h_ids = [key_to_id[key] for key in H]
        C[h_ids, h_ids](accum) << B
    return _merge_attrs(G._of(C, weight, key_to_id), (G, H))


def full_join(G, H, rename=()):
    """The `union` of two graphs, with an edge between each node of `G` and each node of `H`.

    `rename` is as for `union`. That adds `len(G) * len(H)` edges, or twice that if directed, one in
    each direction. If a graph has weights, the new edges get 1. If the result cannot fit in memory,
    this raises MemoryError before it begins.
    """
    G, H = as_graph(G), as_graph(H)
    n, m = len(G), len(H)
    check_memory("full_join", n + m, G._A.nvals + H._A.nvals + 2 * n * m)
    rv = _union(G, H, rename, "full_join")
    rv._A[:n, n:] = True
    rv._A[n:, :n] = True
    rv.clear_cache()
    return rv
