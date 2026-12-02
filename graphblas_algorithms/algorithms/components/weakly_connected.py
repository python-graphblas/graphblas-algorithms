from .._bfs import _bfs_plain_bidirectional
from ..exceptions import PointlessConcept
from . import _labels


def is_weakly_connected(G):
    if len(G) == 0:
        raise PointlessConcept("Connectivity is undefined for the null graph.")
    return _bfs_plain_bidirectional(G, next(iter(G))).nvals == len(G)


def weakly_connected_components(G):
    """Yield the node sets of `G`'s weak components, by first node in `G`, as NetworkX does."""
    yield from _labels.node_sets(G, _labels.component_labels(G._A, directed=True))


def number_weakly_connected_components(G):
    return _labels.count_roots(_labels.component_labels(G._A, directed=True))
