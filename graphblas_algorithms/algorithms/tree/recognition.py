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
    n = len(G)
    if n == 0:
        raise PointlessConcept("G has no nodes.")
    return _number_of_edges(G) == n - 1 and _number_of_components(G) == 1


def is_forest(G):
    n = len(G)
    if n == 0:
        raise PointlessConcept("G has no nodes.")
    # A component of k nodes has at least k - 1 edges, and exactly that many when it is a tree,
    # so the components are all trees when the edges number n less the components.
    edges = _number_of_edges(G)
    return edges < n and edges == n - _number_of_components(G)


def is_branching(G):
    return is_forest(G) and _in_degrees_at_most_one(G)


def is_arborescence(G):
    return is_tree(G) and _in_degrees_at_most_one(G)
