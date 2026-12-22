from .._bfs import walk
from ..exceptions import PointlessConcept
from . import _labels


def is_weakly_connected(G):
    """Whether a directed graph is connected if the direction of its edges is ignored.

    Raises PointlessConcept if the graph has no nodes.
    """
    if len(G) == 0:
        raise PointlessConcept("Connectivity is undefined for the null graph.")
    return walk(G, [0], direction="both")[0].nvals == len(G)


def weakly_connected_components(G):
    """Yield the node sets of `G`'s weak components, by smallest node id."""
    yield from _labels.node_sets(G, _labels.component_labels(G._A, directed=True))


def number_weakly_connected_components(G):
    """How many connected parts a directed graph has if the direction of edges is ignored."""
    return _labels.count_roots(_labels.component_labels(G._A, directed=True))
