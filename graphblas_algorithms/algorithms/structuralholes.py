from graphblas import Vector, binary, dtypes, monoid, select, unary
from graphblas.semiring import any_times, plus_times

from ._helpers import as_graph, axb_options, check_real, new_sparse, no_negative_weights

__all__ = ["constraint", "effective_size", "local_constraint", "mutual_weight"]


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

    `weighted=False` leaves out the weights, so each edge counts as 1.
    """
    G = as_graph(G, weighted=weighted)
    _, shares, rows = _ties(G, mask)
    indirect = plus_times(rows @ shares).new(mask=rows.S, **axb_options(rows.S))
    both = binary.plus(rows | indirect).new()
    return binary.times(both & both).new().reduce_rowwise(monoid.plus).new(name="constraint")


def _ties_of(G, ids):
    """The rows of the ties of these nodes; those of an undirected graph are half as large."""
    ties = new_sparse(G._A[ids, :], dtypes.FP64)
    if G.is_directed():
        ties(binary.plus) << G.get_property("AT")[ids, :]
    return ties


@no_negative_weights
def local_constraint(G, u, v, *, weighted=True):
    """How much `v` constrains `u`: the part of the `constraint` of `u` that is due to one node.

    Take the share of `v` in the ties of `u` and, for each node tied to both, add its share in the
    ties of `u` times the share of `v` in its own. The result is the square of that sum, a float.
    `u` and `v` are labels, and need not be tied. The results for all nodes that `u` is tied to add
    up to its `constraint`. For a node `u` without ties it is 0.

    A weight is the strength of a tie, and ValueError is raised if one is negative. The direction of
    an edge does not matter. `weighted=False` leaves out the weights, so each edge counts as 1.

    It reads the edges of the two nodes and of those tied to both, so it takes no longer in a larger
    graph. Only the first call for a graph looks at all weights and, if it is directed, transposes
    it.
    """
    G = as_graph(G, weighted=weighted)
    check_real(G._A, "The edge weights")
    ids = [G._key_to_id[u], G._key_to_id[v]]
    ties = _ties_of(G, ids)
    of_u, of_v = ties[0, :].new(), ties[1, :].new()
    total = of_u.reduce().get(0)
    if total == 0:
        return 0.0
    # The product of two weights may be more than a float can hold, and that of two shares is not
    shares = binary.truediv(of_u, total).new()
    common, values = binary.second(shares & of_v).new().to_coo()
    totals = _ties_of(G, common).reduce_rowwise().new()
    of_v = binary.truediv(Vector.from_dense(values) & select.valuene(totals, 0)).new()
    indirect = plus_times(shares[common].new() @ of_v).new().get(0)
    return (shares.get(ids[1], 0) + indirect) ** 2


@no_negative_weights
def effective_size(G, *, weighted=True, mask=None):
    """How many neighbors each node has, less how much they are tied to each other.

    This is Burt's effective size: the number of neighbors if no two of them are tied, and 1 if they
    all are, without weights. A weight is the strength of a tie, and ValueError is raised if one is
    negative. The direction of an edge does not matter. An entry is missing for a node with no ties
    to others. `mask`, such as `v.S`, says which nodes to answer for; by default all.

    `weighted=False` leaves out the weights, so each edge counts as 1.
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
