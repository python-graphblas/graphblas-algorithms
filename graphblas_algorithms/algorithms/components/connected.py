from graphblas import unary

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
    G = as_undirected_graph(G)
    if len(G) == 0:
        raise PointlessConcept("Connectivity is undefined for the null graph.")
    return walk(G, [0])[0].nvals == len(G)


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
    G = as_undirected_graph(G)
    yield from _labels.node_sets(G, _labels.weak_component_labels(G._A))


def number_connected_components(G):
    """The number of connected components: the separate parts that an undirected graph falls into.

    A node without edges is one by itself.
    """
    G = as_undirected_graph(G)
    return _labels.count_roots(_labels.weak_component_labels(G._A))
