from .._bfs import walk
from .._helpers import as_graph
from ..exceptions import PointlessConcept
from . import _labels

__all__ = [
    "is_weakly_connected",
    "number_weakly_connected_components",
    "weakly_connected_components",
]


def is_weakly_connected(G):
    """Whether a directed graph is connected if the direction of its edges is ignored.

    Raises PointlessConcept if the graph has no nodes.
    """
    G = as_graph(G)
    if len(G) == 0:
        raise PointlessConcept("Connectivity is undefined for the null graph.")
    return walk(G, [0], direction="both")[0].nvals == len(G)


def weakly_connected_components(G):
    """Yield `G`'s weak components as sets of labels, by smallest row number."""
    G = as_graph(G)
    yield from _labels.node_sets(G, _labels.weak_component_labels(G._A, directed=True))


def number_weakly_connected_components(G):
    """The number of weakly connected components: the separate parts a directed graph falls into.

    The direction of edges is ignored, and a node without edges is one by itself.
    """
    G = as_graph(G)
    return _labels.count_roots(_labels.weak_component_labels(G._A, directed=True))
