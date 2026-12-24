import numpy as np

from .._bfs import by_level, walk
from .._helpers import as_graph, rowwise
from .breadth_first_search import _places

__all__ = ["edge_bfs"]


def edge_bfs(G, sources=None, *, direction="out"):
    """`(tails, heads, forward)`: each edge a breadth-first search crosses, once.

    `sources` is a list of labels or a Vector, by default all nodes. `direction` is how a directed
    graph's edges are followed: "out", "in" or "both" ways. The first two arrays hold row numbers;
    `G.list_to_keys(tails)` gives the labels. The last says whether the edge was crossed from tail
    to head. Edges are in the order the search reaches the end it crosses them from, and there by
    the other end.
    """
    G = as_graph(G)
    ids = np.arange(len(G), dtype=np.uint64) if sources is None else G.list_to_ids(sources)
    nodes = by_level(walk(G, ids, direction=direction)[0])[1]
    places = _places(G, nodes)
    if direction == "in":
        near, far = _edges(G.get_property("AT"), nodes, places)
        return nodes[far], nodes[near], np.zeros(len(near), bool)
    near, far = _edges(G._A, nodes, places)
    if G.is_directed() and direction == "out":
        return nodes[near], nodes[far], np.ones(len(near), bool)
    # Each edge is at hand from both its ends: keep it at the end the search reached first.
    first = near <= far
    near, far = near[first], far[first]
    if not G.is_directed():
        return nodes[near], nodes[far], np.ones(len(near), bool)
    back_near, back_far = _edges(G.get_property("AT"), nodes, places)
    first = back_near < back_far
    back_near, back_far = back_near[first], back_far[first]
    tails, heads = np.r_[near, back_far], np.r_[far, back_near]
    forward = np.r_[np.ones(len(near), bool), np.zeros(len(back_near), bool)]
    order = np.argsort(np.r_[near, back_near], kind="stable")
    return nodes[tails[order]], nodes[heads[order]], forward[order]


def _edges(A, nodes, places):
    """The entries of the rows `nodes`, in that order, both ends given by place in the walk."""
    near, far, _ = rowwise(A[nodes, :].new()).to_coo(values=False)
    return near.astype(np.int64), places[far]
