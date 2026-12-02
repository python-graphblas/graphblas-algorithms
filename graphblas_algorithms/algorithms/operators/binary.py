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


def _merge_graph_attrs(rv, G, H):
    """Give `rv` both inputs' graph attributes, the second winning a clash, as NetworkX does."""
    rv.graph.update(G.graph)
    rv.graph.update(H.graph)
    return rv


def _shared_weight(G, H, name):
    """The edge attribute the result of `name` carries, or a refusal.

    NetworkX copies both inputs' edge data, so inputs that disagree make a result with two
    kinds of edge, which one matrix cannot hold.
    """
    if G._weight == H._weight:
        return G._weight

    def describe(weight):
        return "an unweighted graph" if weight is None else f"a graph weighted by {weight!r}"

    raise NotImplementedError(
        f"{name} of {describe(G._weight)} and {describe(H._weight)} would need two kinds "
        "of edge in one matrix"
    )


def union(G, H, rename=(), *, name="union"):
    if G.is_multigraph() != H.is_multigraph():
        raise GraphBlasAlgorithmException("All graphs must be graphs or multigraphs.")
    if G.is_multigraph():
        raise NotImplementedError("Not yet implemented for multigraphs")
    weight = _shared_weight(G, H, "union")
    if rename:
        prefix = rename[0]
        if prefix is not None:
            G = type(G)(
                G._A,
                key_to_id={f"{prefix}{key}": val for key, val in G._key_to_id.items()},
                weight=G._weight,
            )
        if len(rename) > 1:
            prefix = rename[1]
            if prefix is not None:
                H = type(H)(
                    H._A,
                    key_to_id={f"{prefix}{key}": val for key, val in H._key_to_id.items()},
                    weight=H._weight,
                )
    A = G._A
    B = H._A
    if not G._key_to_id.keys().isdisjoint(H._key_to_id.keys()):
        raise GraphBlasAlgorithmException("The node sets of the graphs are not disjoint.")
    C = Matrix(dtypes.unify(A.dtype, B.dtype), A.nrows + B.nrows, A.ncols + B.ncols, name=name)
    C[: A.nrows, : A.ncols] = A
    C[A.nrows :, A.ncols :] = B
    offset = A.nrows
    key_to_id = {key: val + offset for key, val in H._key_to_id.items()}
    key_to_id.update(G._key_to_id)
    return _merge_graph_attrs(type(G)(C, key_to_id=key_to_id, weight=weight), G, H)


def disjoint_union(G, H, *, name="disjoint_union"):
    if G.is_multigraph() != H.is_multigraph():
        raise GraphBlasAlgorithmException("All graphs must be graphs or multigraphs.")
    if G.is_multigraph():
        raise NotImplementedError("Not yet implemented for multigraphs")
    weight = _shared_weight(G, H, "disjoint_union")
    A = G._A
    B = H._A
    C = Matrix(dtypes.unify(A.dtype, B.dtype), A.nrows + B.nrows, A.ncols + B.ncols, name=name)
    C[: A.nrows, : A.ncols] = A
    C[A.nrows :, A.ncols :] = B
    return _merge_graph_attrs(type(G)(C, weight=weight), G, H)


def intersection(G, H, *, name="intersection"):
    if G.is_multigraph() != H.is_multigraph():
        raise GraphBlasAlgorithmException("All graphs must be graphs or multigraphs.")
    if G.is_multigraph():
        raise NotImplementedError("Not yet implemented for multigraphs")
    keys = sorted(G._key_to_id.keys() & H._key_to_id.keys(), key=G._key_to_id.__getitem__)
    ids = G.list_to_ids(keys)
    A = G._A[ids, ids].new()
    ids = H.list_to_ids(keys)
    B = H._A[ids, ids].new(dtypes.unify(A.dtype, H._A.dtype), mask=A.S, name=name)
    B << unary.one(B)
    # NetworkX's result has bare edges, whatever the inputs carry.
    return type(G)(B, key_to_id=dict(zip(keys, range(len(keys)), strict=True)), weight=None)


def difference(G, H, *, name="difference"):
    if G.is_multigraph() != H.is_multigraph():
        raise GraphBlasAlgorithmException("All graphs must be graphs or multigraphs.")
    if G.is_multigraph():
        raise NotImplementedError("Not yet implemented for multigraphs")
    if G._key_to_id.keys() != H._key_to_id.keys():
        raise GraphBlasAlgorithmException("Node sets of graphs not equal")
    A = G._A
    if G._key_to_id == H._key_to_id:
        B = H._A
    else:
        # Need to perform a permutation
        keys = sorted(G._key_to_id, key=G._key_to_id.__getitem__)
        ids = H.list_to_ids(keys)
        B = H._A[ids, ids].new()
    C = unary.one(A).new(mask=~B.S, name=name)
    # Bare edges, as NetworkX's.
    return type(G)(C, key_to_id=G._key_to_id, weight=None)


def symmetric_difference(G, H, *, name="symmetric_difference"):
    if G.is_multigraph() != H.is_multigraph():
        raise GraphBlasAlgorithmException("All graphs must be graphs or multigraphs.")
    if G.is_multigraph():
        raise NotImplementedError("Not yet implemented for multigraphs")
    if G._key_to_id.keys() != H._key_to_id.keys():
        raise GraphBlasAlgorithmException("Node sets of graphs not equal")
    A = G._A
    if G._key_to_id == H._key_to_id:
        B = H._A
    else:
        # Need to perform a permutation
        keys = sorted(G._key_to_id, key=G._key_to_id.__getitem__)
        ids = H.list_to_ids(keys)
        B = H._A[ids, ids].new()
    Mask = binary.pair[bool](A & B).new(name="mask")
    C = binary.pair(A | B, left_default=True, right_default=True).new(mask=~Mask.S, name=name)
    # Bare edges, as NetworkX's.
    return type(G)(C, key_to_id=G._key_to_id, weight=None)


def compose(G, H, *, name="compose"):
    if G.is_multigraph() != H.is_multigraph():
        raise GraphBlasAlgorithmException("All graphs must be graphs or multigraphs.")
    if G.is_multigraph():
        raise NotImplementedError("Not yet implemented for multigraphs")
    weight = _shared_weight(G, H, "compose")
    A = G._A
    B = H._A
    if G._key_to_id.keys() == H._key_to_id.keys():
        if G._key_to_id != H._key_to_id:
            # Need to perform a permutation
            keys = sorted(G._key_to_id, key=G._key_to_id.__getitem__)
            ids = H.list_to_ids(keys)
            B = B[ids, ids].new()
        C = binary.second(A | B).new(name=name)
        key_to_id = G._key_to_id
    else:
        keys = sorted(G._key_to_id.keys() & H._key_to_id.keys(), key=G._key_to_id.__getitem__)
        B = H._A
        C = Matrix(
            dtypes.unify(A.dtype, B.dtype),
            A.nrows + B.nrows - len(keys),
            A.ncols + B.ncols - len(keys),
            name=name,
        )
        C[: A.nrows, : A.ncols] = A
        ids1 = G.list_to_ids(keys)
        ids2 = H.list_to_ids(keys)
        C[ids1, ids1] = B[ids2, ids2]
        newkeys = sorted(H._key_to_id.keys() - G._key_to_id.keys(), key=H._key_to_id.__getitem__)
        ids = H.list_to_ids(newkeys)
        C[A.nrows :, A.ncols :] = B[ids, ids]
        # Now make new `key_to_id`
        ids += A.nrows
        key_to_id = dict(zip(newkeys, ids.tolist(), strict=True))
        key_to_id.update(G._key_to_id)
    return _merge_graph_attrs(type(G)(C, key_to_id=key_to_id, weight=weight), G, H)


def full_join(G, H, rename=(), *, name="full_join"):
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
