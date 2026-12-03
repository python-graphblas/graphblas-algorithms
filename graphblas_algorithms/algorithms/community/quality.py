from graphblas import Vector, binary, monoid, unary
from graphblas.semiring import any_first, plus_pair, plus_second, plus_times

from .._helpers import float_type

__all__ = [
    "inter_community_edges",
    "inter_community_non_edges",
    "intra_community_edges",
    "modularity",
    "overlapping_modularity",
    "partition_quality",
]


def intra_community_edges(G, partition):
    A = G._A
    count = 0
    for block in partition:
        count += plus_pair(A @ block).new(mask=block.S).reduce().get(0)
    if not G.is_directed():
        # an undirected edge is stored twice and a self-loop once, so count the loops again
        diag = G.get_property("diag")
        count += sum(diag.dup(mask=block.S).nvals for block in partition)
        count //= 2
    return count


def inter_community_edges(G, partition):
    A = G._A
    count = 0
    # an edge to a node no block holds is not counted
    covered = Vector(bool, size=A.nrows)
    for block in partition:
        covered(block.S) << True
    for block in partition:
        outside = covered.dup(mask=~block.S)
        count += plus_pair(A @ block).new(mask=outside.S).reduce().get(0)
    if not G.is_directed():
        count //= 2  # once from each end's block
    return count


def inter_community_non_edges(G, S):
    """The pairs of nodes in different blocks of a partition that `G` does not join.

    `S` is node by block, with a 1 for each node in its block; a node no block holds is not
    counted. Ordered pairs in a directed graph, unordered in an undirected one.
    """
    A = G._A
    sizes = S.reduce_columnwise(monoid.plus).new()
    held = int(sizes.reduce(monoid.plus).get(0))
    across = held * held - int(sizes.ewise_mult(sizes, binary.times).reduce(monoid.plus).get(0))
    # Each node's neighbors in each block. A held node's neighbors in other blocks are its
    # edges across, and a self-loop is counted in both sums.
    T = plus_pair(A @ S).new()
    held_nodes = S.reduce_rowwise(monoid.any).new()
    reached = int(T.reduce_rowwise(monoid.plus).new(mask=held_nodes.S).reduce(monoid.plus).get(0))
    inside = int(T.dup(mask=S.S).reduce_scalar(monoid.plus).get(0))
    count = across - (reached - inside)
    if not G.is_directed():
        count //= 2  # an edge is stored at both ends and a pair counted from both
    return count


def _inside(A, S, weighted):
    """The values of `A` between members of one community, each weighed by `S` at both ends.

    `S` is node by community; a mask keeps only each node's own communities.
    """
    semiring = plus_times[float_type(A)] if weighted else plus_second
    T = semiring(A @ S).new(mask=S.S)
    return T.ewise_mult(S, binary.times).new().reduce_scalar().get(0)


def _undirected_terms(G, S, weighted):
    """2m, twice the weight inside communities, and the sum of each community's degree squared.

    `S` holds each node's share of a community: 1 in a partition. A self-loop counts at both
    ends of its node, as in NetworkX's degree.
    """
    A = G._A
    diag = G.get_property("diag")
    if weighted:
        k = A.reduce_rowwise(monoid.plus[float_type(A)]).new()
        diag = diag.dup(dtype=float_type(A))
    else:
        k = G.get_property("row_degrees+").dup()
        diag = unary.one[int](diag).new()
    k(binary.plus) << diag
    inside = _inside(A, S, weighted)
    if diag.nvals:
        # the second end of each self-loop, inside every community its node is in
        shares = S.ewise_mult(S, binary.times).new().reduce_rowwise(monoid.plus).new()
        inside += diag.ewise_mult(shares, binary.times).reduce().get(0)
    K = plus_times(S.T @ k).new()
    sum_K2 = K.ewise_mult(K, binary.times[float_type(K)]).reduce().get(0)
    return k.reduce().get(0), inside, sum_K2


def modularity(G, S, *, resolution=1, weighted=True):
    """The modularity of the partition `S`, a node-by-community matrix of ones.

    Edges count by their values if `weighted`, else once each. A graph whose degrees add up to 0
    has modularity 0.
    """
    A = G._A
    if not G.is_directed():
        two_m, inside, sum_K2 = _undirected_terms(G, S, weighted)
        if two_m == 0:
            return 0
        return inside / two_m - resolution * sum_K2 / two_m**2
    if weighted:
        dtype = float_type(A)
        k_out = A.reduce_rowwise(monoid.plus[dtype]).new()
        k_in = A.reduce_columnwise(monoid.plus[dtype]).new()
    else:
        k_out, k_in = G.get_properties("row_degrees+ column_degrees+")
    m = k_out.reduce().get(0)
    if m == 0:
        return 0
    K_out = plus_times(S.T @ k_out).new()
    K_in = plus_times(S.T @ k_in).new()
    sum_K2 = K_out.ewise_mult(K_in, binary.times[float_type(K_out)]).reduce().get(0)
    return _inside(A, S, weighted) / m - resolution * sum_K2 / m**2


def overlapping_modularity(G, S, *, resolution=1, weighted=True):
    """Shen et al.'s modularity of the cover `S` of an undirected graph.

    `S` is node by community and counts how many times a community names a node; a node named
    `O` times holds a share of 1/O in each of its communities. Edges count by their values if
    `weighted`, else once each. A graph whose degrees add up to 0 has modularity 0.0.
    """
    shares = unary.minv(S.reduce_rowwise(monoid.plus[float]).new()).new()
    two_m, inside, sum_K2 = _undirected_terms(G, any_first(shares.diag() @ S).new(), weighted)
    if two_m == 0:
        return 0.0
    return inside / two_m - resolution * sum_K2 / two_m**2


def partition_quality(G, S):
    """The coverage and performance of the partition `S`, a node-by-community matrix of ones."""
    A = G._A
    n = len(G)
    inside = plus_pair(A @ S).new(mask=S.S).reduce_scalar().get(0)
    edges = A.nvals
    pairs = n * (n - 1)
    sizes = S.reduce_columnwise(monoid.plus).new()
    across = n * n - sizes.ewise_mult(sizes, binary.times).reduce().get(0)
    if not G.is_directed():
        # an undirected edge is stored twice and a self-loop once, inside its node's community
        loops = G.get_property("diag").nvals
        inside = (inside + loops) // 2
        edges = (edges + loops) // 2
        pairs //= 2
        across //= 2
    coverage = inside / edges
    performance = (inside + across - (edges - inside)) / pairs
    return coverage, performance
