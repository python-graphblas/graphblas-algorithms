"""Blocks and cut nodes, as NetworkX's generators give them.

On the automatic path each name is left to NetworkX wherever a NetworkX graph would have to be
converted: with the conversion counted the wins were small, and no floor of nodes and edges per
node kept out the losses on more than one kind of graph (Watts-Strogatz graphs lost where grids
of their size won). A call NetworkX will give a cached conversion is served from 10000 nodes,
as `_faster_from` serves any name.
"""

from itertools import pairwise

from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.components._labels import _keys_by_id
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from .._cache import remembered
from .._utils import should_run
from ..bridges import _check, _faster_from

__all__ = [
    "articulation_points",
    "biconnected_component_edges",
    "biconnected_components",
    "is_biconnected",
]


def _a_self_loop(G):
    """The reason to leave a NetworkX graph with a self-loop to NetworkX, or None.

    NetworkX lists a self-loop where its search meets it, and this backend in a block of its own
    choosing: both valid, but on the automatic path a call gets NetworkX's. The scan reads every
    node of a graph without one, so it is read once per version of the graph.
    """
    if remembered(G, "a self-loop", _has_a_self_loop):
        return "networkx lists a self-loop in a block of its search's choosing"
    return None


def _has_a_self_loop(G):
    return any(u in nbrs for u, nbrs in G._adj.items())


@not_implemented_for("directed")
@should_run(_faster_from("is_biconnected", "whether it is biconnected"))
def is_biconnected(G):
    _check(G)
    return algorithms.is_biconnected(to_undirected_graph(G))


@not_implemented_for("directed")
@should_run(_faster_from("biconnected_component_edges", "the blocks' edges", unless=_a_self_loop))
def biconnected_component_edges(G):
    """Yield each block's edges as a list of pairs, a self-loop in one block of its node.

    NetworkX lists a self-loop in the block of its node's edge up in its search, or not at all
    at a node its search starts from. A directed graph raises at the call, and the graph is read
    at the first `next()`, as in NetworkX's generators.
    """
    _check(G)

    def block_edges():
        H = to_undirected_graph(G)
        us, vs, starts = algorithms.block_edge_ids(H)
        keys, _ = H._cacheit("keys_by_id", _keys_by_id, H)
        edges = list(zip(keys[us].tolist(), keys[vs].tolist(), strict=True))
        for start, end in pairwise(starts.tolist()):
            yield edges[start:end]

    return block_edges()


@not_implemented_for("directed")
@should_run(_faster_from("biconnected_components", "the blocks"))
def biconnected_components(G):
    """Yield each block's nodes as a set."""
    _check(G)

    def blocks():
        H = to_undirected_graph(G)
        nodes, starts = algorithms.block_node_ids(H)
        keys, _ = H._cacheit("keys_by_id", _keys_by_id, H)
        nodes = keys[nodes].tolist()
        for start, end in pairwise(starts.tolist()):
            yield set(nodes[start:end])

    return blocks()


@not_implemented_for("directed")
@should_run(_faster_from("articulation_points", "the cut nodes"))
def articulation_points(G):
    """Yield each cut node once, in the graph's node order, where NetworkX's follow its search."""
    _check(G)

    def cut_nodes():
        H = to_undirected_graph(G)
        ids = algorithms.articulation_ids(H)
        keys, places = H._cacheit("keys_by_id", _keys_by_id, H)
        if places is not None:
            ids = ids[places[ids].argsort(kind="stable")]
        yield from keys[ids].tolist()

    return cut_nodes()
