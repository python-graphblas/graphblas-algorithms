from ..algorithms._bfs import walk
from ..algorithms.shortest_paths.weighted import single_source_bellman_ford_path_length

__all__ = ["ego_graph"]


def ego_graph(G, n, radius=1, center=True, undirected=False, is_weighted=False):
    if is_weighted:
        searched = G.to_undirected() if undirected and G.is_directed() else G
        v = single_source_bellman_ford_path_length(searched, n, cutoff=radius)
    else:
        direction = "both" if undirected else "out"
        v, _ = walk(G, [G._key_to_id[n]], max_level=radius, direction=direction)
    if not center:
        del v[G._key_to_id[n]]

    indices, _ = v.to_coo(values=False)
    A = G._A[indices, indices].new(name="ego")
    key_to_id = G.renumber_key_to_id(indices.tolist())
    # A subgraph, so it keeps G's values, their name and the graph attributes.
    rv = type(G)(A, key_to_id=key_to_id, weight=G._weight)
    rv.graph.update(G.graph)
    return rv
