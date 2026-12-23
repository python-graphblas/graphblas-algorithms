from graphblas import binary

from ..algorithms._bfs import check_direction, walk
from ..algorithms._helpers import as_graph, check_real
from ..algorithms.shortest_paths.distances_alg import distance_from, distance_to

__all__ = ["ego_graph"]


def ego_graph(G, node, radius=1, *, center=True, direction="out", weighted=False):
    """The nodes within `radius` of a node and the edges between them, as a graph.

    Parameters
    ----------
    G : Graph, DiGraph or Matrix
    node : label
    radius : number or None
        The greatest distance from `node`, or None for all nodes that a path leads to.
    center : bool
        Whether `node` is in the result.
    direction : {"out", "in", "both"}
        How to follow the edges of a directed graph.
    weighted : bool
        Whether the distance is the total weight of a path, or its number of edges. By weight, a
        neighbor can be farther away than the default `radius` of 1. If `direction` is "both", the
        lighter of the two edges between two nodes counts.

    Returns
    -------
    Graph or DiGraph
        Directed if `G` is, with its labels and weights. Row `i` of its matrix is the node
        `list(result)[i]`, not row `i` of `G`.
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
