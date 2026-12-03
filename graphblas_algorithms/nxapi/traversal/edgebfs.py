import numpy as np

from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.components._labels import _keys_by_id
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import nbunch_keys
from ..exception import NetworkXError

__all__ = ["edge_bfs"]

_HOW = np.array(["forward", "reverse"], dtype=object)  # NetworkX's FORWARD and REVERSE


def edge_bfs(G, source=None, orientation=None):
    """The edges NetworkX's `edge_bfs` yields, in a breadth-first order of this backend's own.

    Errors come as NetworkX raises them, when the first edge is asked for: those of `source`
    as an nbunch, then, only if it names a node of `G` and `G` is directed, an orientation
    other than None, "original", "reverse" or "ignore".
    """
    G = to_graph(G)
    keys = nbunch_keys(G, source, unique=True)
    if keys is None:
        source_ids = None
        if len(G) == 0:
            return
    elif not keys:
        return
    else:
        source_ids = G.list_to_ids(keys).astype(np.int64)
    directed = G.is_directed()
    if directed and orientation not in (None, "original", "reverse", "ignore"):
        raise NetworkXError("invalid orientation argument.")
    tails, heads, how = algorithms.edge_bfs(
        G,
        source_ids,
        reverse=directed and orientation == "reverse",
        ignore=directed and orientation == "ignore",
    )
    # The cache's entry, which the components and core names read too.
    id_to_keys, _places = G._cacheit("keys_by_id", _keys_by_id, G)
    tails, heads = id_to_keys[tails].tolist(), id_to_keys[heads].tolist()
    if orientation is None:
        yield from zip(tails, heads, strict=True)
    else:
        yield from zip(tails, heads, _HOW[how].tolist(), strict=True)
