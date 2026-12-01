"""Centrality of a group of nodes taken together."""

from graphblas import replace
from graphblas.semiring import any_pair

__all__ = [
    "group_closeness_centrality",
    "group_degree_centrality",
    "group_in_degree_centrality",
    "group_out_degree_centrality",
]


def group_degree_centrality(G, S):
    """The nodes outside the group `S` that a member has an edge to, over `len(G) - len(S)`.

    On a directed graph, the edges out of the group. `S` is a list of node keys; a key listed
    twice counts once as a member and twice in the denominator, as NetworkX counts it.
    """
    return _group_degree(G, S, inward=False)


def group_in_degree_centrality(G, S):
    """As `group_degree_centrality`, with the nodes that have an edge into the group."""
    return _group_degree(G, S, inward=True)


def group_out_degree_centrality(G, S):
    """`group_degree_centrality`, which on a directed graph counts the edges out."""
    return group_degree_centrality(G, S)


def _group_degree(G, S, *, inward):
    A = G.get_property("A")
    members = G.set_to_vector(S)
    product = A @ members if inward else members @ A
    neighbors = any_pair[bool](product).new(mask=~members.S)
    return neighbors.nvals / (len(G) - len(S))


def group_closeness_centrality(G, S):
    """Unweighted: the nodes outside `S` over the sum of their distances to the nearest member.

    On a directed graph, the distance along the edges toward the group. A node that cannot
    reach the group adds nothing to the sum, and a sum of 0 gives 0, as NetworkX has it. `S` is
    a collection of node keys.
    """
    A = G.get_property("offdiag")
    # Toward the group is against the edges: the transpose's rows are the edges in.
    AT = G.get_property("AT") if G.is_directed() else A
    frontier = G.set_to_vector(S)
    outside = len(G) - frontier.nvals
    seen = frontier.dup()
    total = 0
    distance = 0
    while frontier.nvals:
        distance += 1
        frontier(~seen.S, replace) << any_pair[bool](frontier @ AT)
        total += distance * frontier.nvals
        seen(frontier.S) << True
    return outside / total if total else 0
