from graphblas import binary

from ..algorithms._bfs import check_direction, walk
from ..algorithms._helpers import as_graph, check_real
from ..algorithms.shortest_paths.distances_alg import distance_from, distance_to

__all__ = ["ego_graph"]


def ego_graph(G, node, radius=1, *, center=True, direction="out", weighted=False):
    """The nodes within `radius` of the node labeled `node` and the edges between them, as a graph.

    The distance is the number of edges on a path from `node`, or its total weight if `weighted`. By
    weight, the default `radius` of 1 would leave out the neighbors that are farther than 1, so here
    edges are counted unless you ask. `direction` is how a directed graph's edges are followed:
    "out", "in" or "both" ways. With "both", the distance between two nodes goes by the lighter of
    their two edges. The result is directed if `G` is, and keeps its labels and weights. With
    `center=False`, `node` is left out. Row `i` of its matrix is node `list(result)[i]`, not row `i`
    of `G`.
    """
    G = as_graph(G)
    check_direction(direction)
    if not weighted:
        v, _ = walk(G, [G._key_to_id[node]], max_level=radius, direction=direction)
    elif direction == "in":
        v = distance_to(G, [node], weighted=True, cutoff=radius)
    else:
        searched = G
        if direction == "both" and G.is_directed():
            check_real(G._A, "The edge weights")
            searched = G.to_undirected(dup_op=binary.min)
        v = distance_from(searched, [node], weighted=True, cutoff=radius)
    return _subgraph_near(G, node, v, center)


def _subgraph_near(G, node, distances, center):
    """The subgraph of the nodes with an entry in `distances`, without `node` if not `center`."""
    if not center:
        del distances[G._key_to_id[node]]
    indices, _ = distances.to_coo(values=False)
    A = G._A[indices, indices].new(name="ego")
    return G.subgraph_of(A, indices.tolist())
