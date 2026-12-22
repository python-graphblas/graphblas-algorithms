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
    return G.subgraph_of(A, indices.tolist())
