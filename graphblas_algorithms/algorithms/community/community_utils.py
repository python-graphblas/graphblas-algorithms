from graphblas import Matrix, dtypes, monoid, select
from graphblas.core.matrix import TransposedMatrix
from graphblas.core.utils import output_type

from .._helpers import as_graph

__all__ = ["is_cover", "is_partition"]


def as_memberships(G, S):
    """`S`, which counts how many times each community names each node, without its zeros.

    `S` is node by community, and may be BOOL. The counts become wide enough to add up.
    """
    if output_type(S) not in {Matrix, TransposedMatrix}:
        raise TypeError(f"Expected a node-by-community Matrix; got {type(S)}")
    if S.nrows != len(G):
        raise ValueError(f"`S` has nrows {S.nrows}, but the graph has {len(G)} nodes")
    return select.valuene(S, 0).new(dtypes.unify(S.dtype, dtypes.INT64))


def is_cover(G, S):
    """True if `S`, a node-by-community matrix, names every node of `G`.

    0 or False in `S` is the same as a missing entry.
    """
    G = as_graph(G)
    return as_memberships(G, S).reduce_rowwise(monoid.any).new().nvals == len(G)


def is_partition(G, S):
    """True if `S` names every node of `G` exactly once.

    `S` is a node-by-community matrix whose entry counts how many times a community names a node.
    0 or False in `S` is the same as a missing entry.
    """
    G = as_graph(G)
    named = as_memberships(G, S).reduce_rowwise(monoid.plus).new()
    return named.nvals == len(G) and named.reduce(monoid.plus).get(0) == len(G)
