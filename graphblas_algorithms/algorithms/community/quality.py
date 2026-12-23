from typing import NamedTuple

from graphblas import Vector, binary, dtypes, monoid, unary
from graphblas.core.utils import output_type
from graphblas.semiring import any_first, plus_pair, plus_second, plus_times

from .._helpers import (
    as_graph,
    as_memberships,
    as_undirected_graph,
    axb_options,
    float_type,
    no_negative_weights,
)

__all__ = [
    "inter_community_edges",
    "intra_community_edges",
    "modularity",
    "overlapping_modularity",
    "partition_quality",
]


class PartitionQuality(NamedTuple):
    coverage: float
    performance: float


def _entries_inside(A, S):
    """The number of entries of `A` between two members of one community."""
    return plus_pair(A @ S).new(mask=S.S, **axb_options(S.S)).reduce_scalar().get(0)


def intra_community_edges(G, S):
    """The number of edges inside the communities of `S`, a node-by-community matrix.

    0 or False in `S` is the same as a missing entry. `S` may also be a Vector with the label of
    each node's community, such as `label_propagation` or `component_labels` returns.

    A Matrix is read as directed, even if symmetric. For an undirected graph pass `Graph(A)`.
    """
    G = as_graph(G)
    S = as_memberships(G, S)
    count = _entries_inside(G.get_property("A"), S)
    if not G.is_directed():
        # An undirected edge is stored twice and a self-loop once, so count the loops again
        loops = binary.pair(G.get_property("diag") & S).new().nvals
        count = (count + loops) // 2
    return count


def inter_community_edges(G, S):
    """The number of edges between communities of `S`, a node-by-community matrix.

    No node may be in two of them. An edge to a node in no community is not counted. 0 or False in
    `S` is the same as a missing entry. `S` may also be a Vector with the label of each node's
    community, such as `label_propagation` or `component_labels` returns.

    A Matrix is read as directed, even if symmetric. For an undirected graph pass `Graph(A)`.
    """
    G = as_graph(G)
    is_bool = output_type(S) is Vector and S.dtype == dtypes.BOOL
    if is_bool and S.nvals < S.size and S.reduce(monoid.land).get(True):
        raise ValueError(
            "`S` is a set of nodes, not a label for each node. The number of edges between it and "
            "the other nodes is `cut_size(G, S)`"
        )
    S = as_memberships(G, S)
    covered = S.reduce_rowwise(monoid.any).new()
    A = G.get_property("A")
    ends = plus_pair(A @ covered).new(mask=covered.S, **axb_options(covered.S, "dot"))
    count = ends.reduce().get(0)
    count -= _entries_inside(A, S)
    return count if G.is_directed() else count // 2


def _inside(A, S, weighted):
    """The values of `A` between members of one community, each weighed by `S` at both ends.

    `S` is node by community; a mask keeps only each node's own communities.
    """
    semiring = plus_times[float_type(A)] if weighted else plus_second
    T = semiring(A @ S).new(mask=S.S, **axb_options(S.S))
    return T.ewise_mult(S, binary.times).new().reduce_scalar().get(0)


def _modularity(G, S, resolution, weighted):
    """The modularity of `S`, node by community, which holds each node's share of a community.

    A share is 1 in a partition.
    """
    A = G.get_property("A")
    inside = _inside(A, S, weighted)
    if weighted:
        plus = monoid.plus[float_type(A)]
        k_out = A.reduce_rowwise(plus).new()
        k_in = A.reduce_columnwise(plus).new() if G.is_directed() else k_out
    else:
        k_out, k_in = G.get_properties("row_degrees+ column_degrees+")
    if not G.is_directed() and G.get_property("has_self_edges"):
        # A self-loop counts at both ends of its node, as in NetworkX's degree, and both are inside
        # every community that the node is in
        diag = G.get_property("diag")
        diag = diag.dup(float_type(A)) if weighted else unary.one[int](diag).new()
        k_out = k_in = binary.plus(k_out | diag).new()
        shares = S.ewise_mult(S, binary.times).new().reduce_rowwise(monoid.plus).new()
        inside += diag.ewise_mult(shares, binary.times).reduce().get(0)
    total = k_out.reduce().get(0)
    if total == 0:
        return 0
    K_out = plus_times(S.T @ k_out).new()
    K_in = plus_times(S.T @ k_in).new() if G.is_directed() else K_out
    products = K_out.ewise_mult(K_in, binary.times[float_type(K_out)]).reduce().get(0)
    return inside / total - resolution * products / total**2


def _partition(G, S):
    """`as_memberships`, with a ValueError for labels that leave out a node."""
    memberships = as_memberships(G, S)
    if output_type(S) is Vector and S.nvals < S.size:
        raise ValueError(f"{S.size - S.nvals} nodes have no community")
    return memberships


@no_negative_weights
def modularity(G, S, *, resolution=1, weighted=True):
    """The modularity of the partition `S`, a node-by-community matrix of ones.

    0 or False in the matrix is the same as a missing entry. `S` may also be a Vector with the
    label of each node's community, such as `label_propagation` or `component_labels` returns.

    Edges count by their weights if `weighted`, else once each. With weights, ValueError is raised
    if one is negative. A `resolution` above 1 favors smaller communities, and one below 1 larger
    ones. A graph whose degrees add up to 0 has modularity 0.

    Examples
    --------
    How well do these groups divide the graph? 0 is no better than chance, and 1 is out of reach.
    `label_propagation` ignores the weights by default and `modularity` counts them, so say
    `weighted` for both:

    >>> import graphblas_algorithms as ga
    >>> one = ["ann", "ann", "bob", "cat", "dan", "dan", "eve"]
    >>> other = ["bob", "cat", "cat", "dan", "eve", "fay", "fay"]
    >>> mails = ga.Graph.from_edges(one, other, [3, 2, 4, 1, 2, 5, 3])
    >>> groups = ga.label_propagation(mails, weighted=True, ties="largest")
    >>> round(ga.modularity(mails, groups, weighted=True), 2)
    0.45
    """
    G = as_graph(G)
    return _modularity(G, _partition(G, S), resolution, weighted)


@no_negative_weights
def overlapping_modularity(G, S, *, resolution=1, weighted=True):
    """Shen et al.'s modularity of the cover `S` of an undirected graph.

    `S` is node by community and counts how many times a community names a node; a node named `O`
    times holds a share of 1/O in each of its communities. 0 or False in `S` is the same as a
    missing entry. A Vector with the label of each node's community does for a partition. Edges
    count by their weights if `weighted`, else once each. With weights, ValueError is raised if one
    is negative. A `resolution` above 1 favors smaller communities, and one below 1 larger ones. A
    graph whose degrees add up to 0 has modularity 0.0.
    """
    G = as_undirected_graph(G)
    S = as_memberships(G, S)
    shares = unary.minv(S.reduce_rowwise(monoid.plus[float]).new()).new()
    # NetworkX's 0 is an integer in `modularity` and a float here
    return _modularity(G, any_first(shares.diag() @ S).new(), resolution, weighted) or 0.0


def partition_quality(G, S):
    """The coverage and performance of the partition `S`, a node-by-community matrix of ones.

    0 or False in `S` is the same as a missing entry. `S` may also be a Vector with the label of
    each node's community, such as `label_propagation` or `component_labels` returns.

    Returns
    -------
    coverage : float
        The share of the edges that are inside a community.
    performance : float
        The share of the pairs of nodes that are as they should be: joined by an edge if they are
        in one community, and not joined if they are in two.
    """
    G = as_graph(G)
    S = _partition(G, S)
    A = G.get_property("A")
    n = len(G)
    inside = _entries_inside(A, S)
    edges = A.nvals
    pairs = n * (n - 1)
    sizes = S.reduce_columnwise(monoid.plus[float]).new()
    across = n * n - int(sizes.ewise_mult(sizes, binary.times).reduce().get(0))
    if not G.is_directed():
        # an undirected edge is stored twice and a self-loop once, inside its node's community
        loops = G.get_property("diag").nvals
        inside = (inside + loops) // 2
        edges = (edges + loops) // 2
        pairs //= 2
        across //= 2
    coverage = inside / edges
    performance = (inside + across - (edges - inside)) / pairs
    return PartitionQuality(coverage, performance)
