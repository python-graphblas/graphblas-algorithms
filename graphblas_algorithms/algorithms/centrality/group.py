"""Centrality of a group of nodes taken together."""

from graphblas import Vector
from graphblas.core.utils import output_type
from graphblas.semiring import any_pair

from .._bfs import walk
from .._helpers import as_graph, as_labels, as_set
from ..shortest_paths._lengths import equal_weight, reverse
from ..shortest_paths.weighted import _bellman_ford_path_length

__all__ = [
    "group_closeness_centrality",
    "group_degree_centrality",
    "group_in_degree_centrality",
    "group_out_degree_centrality",
]


def group_degree_centrality(G, S):
    """The nodes outside the group `S` that a member has an edge to, over `len(G) - len(S)`.

    On a directed graph, the edges out of the group. `S` is a list of labels, or a Vector with an
    entry for each member. A label listed twice counts once as a member and twice in the
    denominator, as NetworkX counts it.
    """
    return _group_degree(G, S, inward=False)


def group_in_degree_centrality(G, S):
    """As `group_degree_centrality`, with the nodes that have an edge into the group."""
    return _group_degree(G, S, inward=True)


def group_out_degree_centrality(G, S):
    """`group_degree_centrality`, which on a directed graph counts the edges out."""
    return group_degree_centrality(G, S)


def _keys(G, S):
    """The group `S` as a list of labels."""
    return as_labels(G, as_set(G, S) if output_type(S) is Vector else S)


def _group_degree(G, S, *, inward):
    G = as_graph(G)
    S = _keys(G, S)
    A = G._A
    members = G.set_to_vector(S)
    product = A @ members if inward else members @ A
    neighbors = any_pair[bool](product).new(mask=~members.S)
    return neighbors.nvals / (len(G) - len(S))


def group_closeness_centrality(G, S, *, weighted=True, wf_improved=True):
    """How near the group `S` is to the other nodes: 1 over the mean length of the paths to it.

    A path leads from a node outside to the nearest member, along the edges. The mean is over the
    nodes that have one. With `wf_improved`, the value is multiplied by their share of all nodes
    outside, or a group that few can reach would seem near to everyone (Wasserman and Faust). It is
    0 if no other node reaches the group, or if the lengths add up to 0. `S` is a list of labels, or
    a Vector with an entry for each member.

    NetworkX 3.7 and older divide the number of all nodes outside by the sum of the lengths, so
    their value is greater where only some of them reach the group.

    The weights are lengths; `weighted=False` counts edges. If a greater weight means a closer link,
    pass `G.with_matrix(1 / G.matrix)`, or `1 - abs(G.matrix)` for correlations.
    """
    G = as_graph(G)
    ids = G.list_to_ids(list(set(_keys(G, S))))
    outside = len(G) - len(ids)
    if len(ids) == 0 or outside == 0:
        return 0.0
    reached, total = lengths_to_group(G, ids, weighted=weighted)
    if total == 0:
        return 0.0
    closeness = reached / total
    if wf_improved:
        closeness *= reached / outside
    return closeness


def lengths_to_group(G, ids, *, weighted):
    """From how many nodes outside it the group `ids` is reached, and the sum of those lengths."""
    # Toward the group is against the edges.
    if (weight := equal_weight(G) if weighted else 1) is not None:
        distances, _ = walk(G, ids, direction="in")
    else:
        distances = _bellman_ford_path_length(reverse(G), ids, dtype=float, name="distances")
        distances[ids] = 0  # with negative weights, a member can be less than 0 from another
        weight = 1
    return distances.nvals - len(ids), distances.reduce().get(0) * weight
