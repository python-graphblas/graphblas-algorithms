from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import direction_of, nbunch_keys

__all__ = ["edge_bfs"]


def edge_bfs(G, source=None, orientation=None):
    G = to_graph(G)
    sources = nbunch_keys(G, source, unique=True)
    if len(G) == 0 or sources == []:
        return
    direction = direction_of(G, orientation)
    tails, heads, forward = algorithms.edge_bfs(G, sources, direction=direction)
    keys = G.keys_by_id()
    edges = [keys[tails].tolist(), keys[heads].tolist()]
    if orientation is not None:
        edges.append(["forward" if f else "reverse" for f in forward.tolist()])
    yield from zip(*edges, strict=True)
