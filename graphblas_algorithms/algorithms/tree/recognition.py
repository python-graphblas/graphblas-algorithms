from .._helpers import as_graph
from ..components._labels import component_labels, count_roots
from ..cuts import _number_of_edges
from ..exceptions import PointlessConcept

__all__ = ["is_arborescence", "is_branching", "is_forest", "is_tree"]

# As in NetworkX, a directed graph is a tree or a forest when it is one with its directions
# ignored; edges both ways between two nodes count as two, and so make a cycle. A self-loop is
# an edge that joins nothing, so a graph with one is no forest.


def _number_of_components(G):
    return count_roots(component_labels(G._A, directed=G.is_directed()))


def _in_degrees_at_most_one(G):
    # As many nodes with an incoming edge as edges.
    return G.get_property("column_degrees+").nvals == G._A.nvals


def is_tree(G):
    """Whether the graph is connected and has no cycle.

    The direction of edges is ignored, but edges both ways between two nodes make a cycle. A
    self-loop is one too. Raises PointlessConcept if the graph has no nodes.
    """
    G = as_graph(G)
    n = len(G)
    if n == 0:
        raise PointlessConcept("G has no nodes.")
    return _number_of_edges(G) == n - 1 and _number_of_components(G) == 1


def is_forest(G):
    """Whether the graph has no cycle, so that each of its components is a tree.

    What counts as a cycle is as for `is_tree`. Raises PointlessConcept if the graph has no nodes.
    """
    G = as_graph(G)
    n = len(G)
    if n == 0:
        raise PointlessConcept("G has no nodes.")
    # A component of k nodes has at least k - 1 edges, and exactly that many when it is a tree,
    # so the components are all trees when the edges number n less the components.
    edges = _number_of_edges(G)
    return edges < n and edges == n - _number_of_components(G)


def is_branching(G):
    """Whether a directed graph is a forest in which no node has two incoming edges.

    Each tree's edges then all lead away from one node, its root. Raises PointlessConcept if the
    graph has no nodes.
    """
    G = as_graph(G)
    return is_forest(G) and _in_degrees_at_most_one(G)


def is_arborescence(G):
    """Whether a directed graph is a tree whose edges all lead away from one node, its root.

    Raises PointlessConcept if the graph has no nodes.
    """
    G = as_graph(G)
    return is_tree(G) and _in_degrees_at_most_one(G)
