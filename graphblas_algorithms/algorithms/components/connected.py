from .._bfs import walk
from .._helpers import as_undirected_graph
from ..exceptions import PointlessConcept
from . import _labels

__all__ = [
    "connected_components",
    "is_connected",
    "node_connected_component",
    "number_connected_components",
]


def is_connected(G):
    """Whether there is a path between every two nodes of an undirected graph.

    Raises PointlessConcept if the graph has no nodes.
    """
    G = as_undirected_graph(G, values=False)
    if len(G) == 0:
        raise PointlessConcept("Connectivity is undefined for the null graph.")
    return walk(G, [0])[0].nvals == len(G)


def node_connected_component(G, n):
    """The nodes of an undirected graph that can be reached from the node labeled `n`.

    An integer Vector with an entry for each, `n` included: the fewest edges on a path to it.
    """
    G = as_undirected_graph(G, values=False)
    return walk(G, [G._key_to_id[n]])[0]


def connected_components(G):
    """Yield the node sets of `G`'s components, by smallest node id."""
    G = as_undirected_graph(G, values=False)
    yield from _labels.node_sets(G, _labels.component_labels(G._A))


def number_connected_components(G):
    """The number of connected components: the separate parts that an undirected graph falls into.

    A node without edges is one by itself.
    """
    G = as_undirected_graph(G, values=False)
    return _labels.count_roots(_labels.component_labels(G._A))
