from ._helpers import as_graph

__all__ = ["number_of_selfloops"]


def number_of_selfloops(G):
    """How many nodes have an edge to themselves."""
    G = as_graph(G)
    return G.get_property("diag").nvals
