from graphblas import Matrix, binary, dtypes, unary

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


def _check_kinds(G, H):
    """Refuse a directed graph with an undirected one."""
    if G.is_directed() != H.is_directed():
        raise GraphBlasAlgorithmException("All graphs must be directed or undirected.")


def _relabeled(node_attrs, label):
    """`node_attrs`, `{attribute: {node: value}}`, with `label(node)` for each node."""
    return {
        name: {label(node): value for node, value in column.items()}
        for name, column in node_attrs.items()
    }


def _renamed(G, prefix):
    """`G` with every node key prefixed, keeping its weight and its other data."""
    if prefix is None:
        return G
    key_to_id = {f"{prefix}{key}": val for key, val in G._key_to_id.items()}
    if len(key_to_id) < len(G):
        raise NotImplementedError("`rename` gives two nodes, such as 1 and '1', the same name")
    rv = type(G)(G._A, key_to_id=key_to_id, weight=G._weight)
    rv.graph.update(G.graph)
    rv._node_attrs = _relabeled(G._node_attrs, lambda node: f"{prefix}{node}")
    return rv


def _aligned(G, H):
    """`H`'s matrix with its rows and columns in the order of `G`'s, which has the same nodes."""
    if G._key_to_id == H._key_to_id:
        return H._A
    ids = H.list_to_ids(G.list_to_keys(range(len(G))))
    return H._A[ids, ids].new()


def _merge_attrs(rv, G, H, *node_attrs):
    """Give `rv` both inputs' graph and node attributes; as in NetworkX, `H`'s win a clash.

    `node_attrs` are theirs relabeled, where the nodes of `rv` have other labels.
    """
    rv.graph.update(G.graph)
    rv.graph.update(H.graph)
    for attrs in node_attrs or (G._node_attrs, H._node_attrs):
        for name, column in attrs.items():
            rv._node_attrs.setdefault(name, {}).update(column)
    return rv


def _shared_weight(G, H, name):
    """The edge attribute the result of `name` carries, or a refusal.

    NetworkX copies both inputs' edge data, so inputs that disagree make a result with two
    kinds of edge, which one matrix cannot hold.
    """
    # a graph with no edges has no weight to disagree about
    weights = {graph._weight for graph in (G, H) if graph._A.nvals}
    if len(weights) < 2:
        return weights.pop() if weights else None

    def describe(weight):
        return "an unweighted graph" if weight is None else f"a graph weighted by {weight!r}"

    raise NotImplementedError(
        f"{name} of {describe(G._weight)} and {describe(H._weight)} would need two kinds "
        "of edge in one matrix"
    )


def _result_dtype(A, B):
    """The dtype that holds the values of both; a Matrix with none has no say (it is often FP64)."""
    if not A.nvals:
        return B.dtype
    return dtypes.unify(A.dtype, B.dtype) if B.nvals else A.dtype


def union(G, H, rename=(), *, name="union"):
    _check_kinds(G, H)
    if rename:
        G = _renamed(G, rename[0])
        if len(rename) > 1:
            H = _renamed(H, rename[1])
    A = G._A
    B = H._A
    if not G._key_to_id.keys().isdisjoint(H._key_to_id.keys()):
        raise GraphBlasAlgorithmException(
            "The node sets of the graphs are not disjoint.\n"
            "Use `rename` to specify prefixes for the graphs or use\n"
            "disjoint_union(G1, G2, ..., GN)."
        )
    weight = _shared_weight(G, H, "union")
    C = Matrix(_result_dtype(A, B), A.nrows + B.nrows, A.ncols + B.ncols, name=name)
    C[: A.nrows, : A.ncols] = A
    C[A.nrows :, A.ncols :] = B
    key_to_id = dict(G._key_to_id)
    key_to_id.update((key, A.nrows + val) for key, val in H._key_to_id.items())
    return _merge_attrs(type(G)(C, key_to_id=key_to_id, weight=weight), G, H)


def disjoint_union(G, H, *, name="disjoint_union"):
    _check_kinds(G, H)
    weight = _shared_weight(G, H, "disjoint_union")
    A = G._A
    B = H._A
    C = Matrix(_result_dtype(A, B), A.nrows + B.nrows, A.ncols + B.ncols, name=name)
    C[: A.nrows, : A.ncols] = A
    C[A.nrows :, A.ncols :] = B
    return _merge_attrs(
        type(G)(C, weight=weight),
        G,
        H,
        _relabeled(G._node_attrs, lambda node: G._key_to_id[node]),
        _relabeled(H._node_attrs, lambda node: A.nrows + H._key_to_id[node]),
    )


def intersection(G, H, *, name="intersection"):
    _check_kinds(G, H)
    if G._key_to_id == H._key_to_id:
        A, B, key_to_id = G._A, H._A, G._key_to_id
    else:
        keys = [key for key in G._key_to_id if key in H._key_to_id]
        key_to_id = {key: i for i, key in enumerate(keys)}
        ids = G.list_to_ids(keys)
        A = G._A[ids, ids].new()
        ids = H.list_to_ids(keys)
        B = H._A[ids, ids].new()
    C = binary.pair[int](A & B).new(name=name)
    # Bare edges, as in NetworkX, here and in the two differences
    return type(G)(C, key_to_id=key_to_id, weight=None)


def difference(G, H, *, name="difference"):
    if not G.is_directed():
        # A directed G may lose the edges an undirected H has in either direction.
        _check_kinds(G, H)
    if G._key_to_id.keys() != H._key_to_id.keys():
        raise GraphBlasAlgorithmException("Node sets of graphs not equal")
    B = _aligned(G, H)
    C = unary.one[int](G._A).new(mask=~B.S, name=name)
    return type(G)(C, key_to_id=G._key_to_id, weight=None)


def symmetric_difference(G, H, *, name="symmetric_difference"):
    _check_kinds(G, H)
    if G._key_to_id.keys() != H._key_to_id.keys():
        raise GraphBlasAlgorithmException("Node sets of graphs not equal")
    A = G._A
    B = _aligned(G, H)
    both = binary.pair[bool](A & B).new(name="both")
    C = binary.pair[int](A | B, left_default=1, right_default=1).new(mask=~both.S, name=name)
    return type(G)(C, key_to_id=G._key_to_id, weight=None)


def compose(G, H, *, name="compose"):
    _check_kinds(G, H)
    weight = _shared_weight(G, H, "compose")
    A = G._A
    B = H._A
    # G's nodes keep their ids, and H's other nodes follow
    key_to_id = dict(G._key_to_id)
    for key in H._key_to_id:
        key_to_id.setdefault(key, len(key_to_id))
    n = len(key_to_id)
    C = Matrix(_result_dtype(A, B), n, n, name=name)
    C[: A.nrows, : A.ncols] = A
    if len(H):  # an empty id list has no dtype, and there is nothing to write
        h_ids = [key_to_id[key] for key in H.list_to_keys(range(len(H)))]
        # an edge in both graphs takes H's value, as in NetworkX
        C[h_ids, h_ids](accum=binary.second) << B
    return _merge_attrs(type(G)(C, key_to_id=key_to_id, weight=weight), G, H)


def full_join(G, H, rename=(), *, name="full_join"):
    _check_kinds(G, H)  # before the edge data: NetworkX refuses a mixed pair whatever it holds
    if _shared_weight(G, H, "full_join") is not None:
        # NetworkX gives the edges the join adds no data, so the result mixes two kinds of edge.
        raise NotImplementedError(
            "full_join of weighted graphs would need weighted and unweighted edges in one "
            "matrix: the edges it adds carry no weight"
        )
    rv = union(G, H, rename, name=name)
    nrows, ncols = G._A.shape
    rv._A[:nrows, ncols:] = True
    rv._A[nrows:, :ncols] = True
    return rv
