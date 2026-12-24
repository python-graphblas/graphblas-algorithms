from graphblas import unary

from .._bfs import walk
from .._helpers import as_undirected_graph
from . import _labels
from .weakly_connected import is_weakly_connected

__all__ = [
    "connected_components",
    "is_connected",
    "node_connected_component",
    "number_connected_components",
]

_DIRECTED = (
    "For a directed one, call `ga.{}(G)`, or `ga.{}(G)` if paths have to follow the directions. "
)


def is_connected(G):
    """Whether there is a path between every two nodes of an undirected graph.

    Raises PointlessConcept if the graph has no nodes.
    """
    directed = _DIRECTED.format("is_weakly_connected", "is_strongly_connected")
    return is_weakly_connected(as_undirected_graph(G, directed=directed))


def node_connected_component(G, node):
    """The nodes of an undirected graph that can be reached from the node labeled `node`.

    The result is a set: a Vector with True at each of them, `node` included, and no entry
    elsewhere.
    """
    G = as_undirected_graph(G)
    level, _ = walk(G, [G._key_to_id[node]])
    return unary.one[bool](level).new(name="node_connected_component")


def connected_components(G):
    """Yield `G`'s components as sets of labels, by smallest row number.

    Examples
    --------
    The largest component, as names and as a graph:

    >>> import graphblas_algorithms as ga
    >>> G = ga.Graph.from_edges(["ann", "cat", "dan"], ["bob", "dan", "eve"])
    >>> largest = max(ga.connected_components(G), key=len)
    >>> sorted(largest)
    ['cat', 'dan', 'eve']
    >>> print(G.subgraph(largest))
    Graph with 3 nodes and 2 edges
    """
    directed = _DIRECTED.format("weakly_connected_components", "strongly_connected_components")
    G = as_undirected_graph(G, directed=directed)
    yield from _labels.node_sets(G, _labels.weak_labels(G))


def number_connected_components(G):
    """The number of connected components: the separate parts that an undirected graph falls into.

    A node without edges is one by itself.
    """
    names = "number_weakly_connected_components", "number_strongly_connected_components"
    G = as_undirected_graph(G, directed=_DIRECTED.format(*names))
    return _labels.count_roots(_labels.weak_labels(G))
