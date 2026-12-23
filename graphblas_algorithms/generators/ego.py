from ..algorithms._bfs import walk
from ..algorithms._helpers import as_graph
from ..algorithms.shortest_paths.distances import distance_from

__all__ = ["ego_graph"]


def ego_graph(G, n, radius=1, center=True, undirected=False, is_weighted=False):
    """The nodes within `radius` of the node labeled `n` and the edges between them, as a graph.

    The distance is the number of edges on a path from `n`, or its total weight if `is_weighted`. By
    weight, the default `radius` of 1 would leave out the neighbors that are farther than 1, so here
    edges are counted unless you ask. A directed graph's edges are followed forward only, or both
    ways with `undirected`; the result is directed either way. It keeps the labels and weights of
    `G`. With `center=False`, `n` is left out. Row `i` of its matrix is node `list(result)[i]`, not
    row `i` of `G`.
    """
    G = as_graph(G)
    if is_weighted:
        searched = G.to_undirected() if undirected and G.is_directed() else G
        v = distance_from(searched, [n], cutoff=radius)
    else:
        direction = "both" if undirected else "out"
        v, _ = walk(G, [G._key_to_id[n]], max_level=radius, direction=direction)
    if not center:
        del v[G._key_to_id[n]]

    indices, _ = v.to_coo(values=False)
    A = G._A[indices, indices].new(name="ego")
    return G.subgraph_of(A, indices.tolist())
