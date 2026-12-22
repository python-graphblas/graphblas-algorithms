from ..algorithms._bfs import walk
from ..algorithms.shortest_paths.weighted import single_source_bellman_ford_path_length

__all__ = ["ego_graph"]


def ego_graph(G, n, radius=1, center=True, undirected=False, is_weighted=False):
    """The nodes within `radius` of the node labeled `n` and the edges between them, as a graph.

    The distance is the number of edges on a path from `n`, or its total weight if `is_weighted`. A
    directed graph's edges are followed forward only, or both ways with `undirected`; the result is
    directed either way. It keeps the labels and weights of `G`. With `center=False`, `n` is left
    out.
    """
    # TODO: should we have an option to keep the output matrix the same size?
    if undirected and G.is_directed():
        # NOT COVERED
        G2 = G.to_undirected()
    else:
        G2 = G
    if is_weighted:
        v = single_source_bellman_ford_path_length(G2, n, cutoff=radius)
    else:
        v, _ = walk(G2, [G2._key_to_id[n]], max_level=radius)
    if not center:
        del v[G._key_to_id[n]]

    indices, _ = v.to_coo(values=False)
    A = G._A[indices, indices].new(name="ego")
    key_to_id = G.renumber_key_to_id(indices.tolist())
    # A subgraph, so it keeps G's values, their name and the graph attributes.
    rv = type(G)(A, key_to_id=key_to_id, weight=G._weight)
    rv.graph.update(G.graph)
    return rv
