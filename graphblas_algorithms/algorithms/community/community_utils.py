import numpy as np
from graphblas import Matrix, Vector, dtypes, monoid, select
from graphblas.core.matrix import TransposedMatrix
from graphblas.core.utils import output_type

from .._helpers import as_graph, check_size

__all__ = ["is_cover", "is_partition"]


def as_memberships(G, S):
    """`S`, which counts how many times each community names each node, without its zeros.

    `S` is node by community, and may be BOOL. The counts become wide enough to add up. Or it is a
    Vector with the label of each node's community. Those are then in increasing order.
    """
    if output_type(S) is Vector:
        check_size(G, S, "S")
        nodes, labels = S.to_coo()
        if labels.dtype.kind == "f" and (scores := labels != np.floor(labels)).any():
            raise ValueError(
                "Expected the label of each node's community, and a label is a whole number; got "
                f"{labels[scores][0]}"
            )
        names, community = np.unique(labels, return_inverse=True)
        return Matrix.from_coo(nodes, community, 1, nrows=S.size, ncols=max(len(names), 1))
    if output_type(S) not in {Matrix, TransposedMatrix}:
        raise TypeError(
            f"Expected a node-by-community Matrix, or a Vector with the label of each node's "
            f"community; got {type(S)}"
        )
    if S.nrows != len(G):
        raise ValueError(f"`S` has nrows {S.nrows}, but the graph has {len(G)} nodes")
    return select.valuene(S, 0).new(dtypes.unify(S.dtype, dtypes.INT64))


def is_cover(G, S):
    """True if `S`, a node-by-community matrix, names every node of `G`.

    0 or False in `S` is the same as a missing entry. `S` may also be a Vector with the label of
    each node's community.
    """
    G = as_graph(G)
    return as_memberships(G, S).reduce_rowwise(monoid.any).new().nvals == len(G)


def is_partition(G, S):
    """True if `S` names every node of `G` exactly once.

    `S` is a node-by-community matrix whose entry counts how many times a community names a node.
    0 or False in `S` is the same as a missing entry. `S` may also be a Vector with the label of
    each node's community, which is a partition if every node has one.
    """
    G = as_graph(G)
    named = as_memberships(G, S).reduce_rowwise(monoid.plus).new()
    return named.nvals == len(G) and named.reduce(monoid.plus).get(0) == len(G)
