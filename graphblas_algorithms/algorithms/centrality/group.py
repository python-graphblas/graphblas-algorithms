"""Centrality of a group of nodes taken together."""

from graphblas import Vector, binary, monoid
from graphblas.core.utils import output_type
from graphblas.semiring import any_pair

from .._bfs import walk
from .._helpers import as_graph, as_set
from ..shortest_paths._distance_batches import distance_batches, reverse
from ..shortest_paths._hop_counts import equal_weight

__all__ = [
    "group_closeness_centrality",
    "group_degree_centrality",
    "group_in_degree_centrality",
    "group_out_degree_centrality",
]


def group_degree_centrality(G, S):
    """The nodes outside the group `S` that a member has an edge to, over `len(G) - len(S)`.

    On a directed graph, the edges out of the group. `S` is a list of node keys, or a Vector with an
    entry for each member. A key listed twice counts once as a member and twice in the denominator,
    as NetworkX counts it.
    """
    return _group_degree(G, S, inward=False)


def group_in_degree_centrality(G, S):
    """As `group_degree_centrality`, with the nodes that have an edge into the group."""
    return _group_degree(G, S, inward=True)


def group_out_degree_centrality(G, S):
    """`group_degree_centrality`, which on a directed graph counts the edges out."""
    return group_degree_centrality(G, S)


def _keys(G, S):
    """The group `S` as a list of node keys, if it is a Vector."""
    return G.list_to_keys(as_set(G, S).to_coo(values=False)[0]) if output_type(S) is Vector else S


def _group_degree(G, S, *, inward):
    G = as_graph(G)
    S = _keys(G, S)
    A = G.get_property("A")
    members = G.set_to_vector(S)
    product = A @ members if inward else members @ A
    neighbors = any_pair[bool](product).new(mask=~members.S)
    return neighbors.nvals / (len(G) - len(S))


def group_closeness_centrality(G, S, *, weighted=True):
    """The nodes outside `S` over the sum of their distances to the nearest member.

    On a directed graph, the distance along the edges toward the group. A node that cannot
    reach the group adds nothing to the sum, and a sum of 0 gives 0, as NetworkX has it. `S` is
    a collection of node keys, or a Vector with an entry for each.

    The weights are lengths; `weighted=False` counts edges. If a greater weight means a closer link,
    pass `G.with_matrix(1 / G.matrix)`, or `1 - G.matrix` for correlations.
    """
    G = as_graph(G)
    members = list(set(_keys(G, S)))
    outside = len(G) - len(members)
    # Toward the group is against the edges.
    if (weight := equal_weight(G) if weighted else 1) is not None:
        distances, _ = walk(G, G.list_to_ids(members), direction="in")
        total = distances.reduce().get(0) * weight
    else:
        distances = Vector(float, len(G))
        for _ids, D in distance_batches(reverse(G), members, dtype=float):
            distances(binary.min) << D.reduce_columnwise(monoid.min)
        total = distances.reduce().get(0)
    return outside / total if total else 0
