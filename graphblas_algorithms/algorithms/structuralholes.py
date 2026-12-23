from graphblas import binary, dtypes, monoid, select, unary
from graphblas.semiring import any_times, plus_times

from ._helpers import as_graph, axb_options, check_real, new_sparse, no_negative_weights

__all__ = ["constraint", "effective_size", "mutual_weight"]


def mutual_weight(G, u, v):
    """The weight of the edge from `u` to `v`, both labels, plus that of the edge from `v` to `u`.

    An edge or node that is not there adds 0. So an undirected edge's weight counts twice.
    """
    G = as_graph(G)
    key_to_id = G._key_to_id
    if u not in key_to_id or v not in key_to_id:
        return 0
    u = key_to_id[u]
    v = key_to_id[v]
    A = G._A
    return A.get(u, v, 0) + A.get(v, u, 0)


def _ties(G, mask):
    """The ties of `G`, the share of its node's total that each is, and the shares in `mask`.

    A tie is the weight between two nodes in both directions. The rows of a node whose only tie is
    to itself, and of one not in `mask`, are left out of the last matrix.
    """
    A = G._A
    check_real(A, "The edge weights")
    if G.is_directed():
        ties = binary.plus[dtypes.FP64](A | A.T).new()
    else:
        ties = A.dup(dtype=dtypes.FP64)  # Doubling each would change no share
    ties << select.valuene(ties, 0)
    totals = ties.reduce_rowwise(monoid.plus).new()
    shares = new_sparse(any_times(unary.minv(totals).new().diag() @ ties))
    # The mask is not for the reduction, where SuiteSparse can loop forever; see `axb_options`
    tied = select.offdiag(ties).new().reduce_rowwise(monoid.any).new().dup(mask=mask)
    rows = new_sparse(any_times(unary.one(tied).new().diag() @ shares))
    return ties, shares, rows


@no_negative_weights
def constraint(G, *, weighted=True, mask=None):
    """How much each node's ties are concentrated in a few nodes that are tied to each other.

    This is Burt's constraint. A weight is the strength of a tie, and ValueError is raised if one is
    negative. The direction of an edge does not matter. An entry is missing for a node with no ties
    to others. `mask`, such as `v.S`, says which nodes to answer for; by default all.

    `weighted=False` leaves out the weights, so each edge counts as 1. `mask`, such as `v.S`, says
    which nodes to look at; by default all.
    """
    G = as_graph(G, weighted=weighted)
    _, shares, rows = _ties(G, mask)
    indirect = plus_times(rows @ shares).new(mask=rows.S, **axb_options(rows.S))
    both = binary.plus(rows | indirect).new()
    return binary.times(both & both).new().reduce_rowwise(monoid.plus).new(name="constraint")


@no_negative_weights
def effective_size(G, *, weighted=True, mask=None):
    """How many neighbors each node has, less how much they are tied to each other.

    This is Burt's effective size: the number of neighbors if no two of them are tied, and 1 if they
    all are, without weights. A weight is the strength of a tie, and ValueError is raised if one is
    negative. The direction of an edge does not matter. An entry is missing for a node with no ties
    to others. `mask`, such as `v.S`, says which nodes to answer for; by default all.

    `weighted=False` leaves out the weights, so each edge counts as 1. `mask`, such as `v.S`, says
    which nodes to look at; by default all.
    """
    G = as_graph(G, weighted=weighted)
    ties, _, rows = _ties(G, mask)
    strongest = ties.reduce_rowwise(monoid.max).new()
    # Not as sparse: the product below is a dot product, which is faster by a bitmap on one side
    relative = any_times(unary.minv(strongest).new().diag() @ ties).new()
    redundancy = plus_times(rows @ relative.T).new(mask=rows.S, **axb_options(rows.S, "dot"))
    sizes = unary.one(rows).new().reduce_rowwise(monoid.plus).new(name="effective_size")
    sizes(binary.minus) << redundancy.reduce_rowwise(monoid.plus)
    return sizes
