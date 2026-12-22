__all__ = ["number_of_selfloops"]


def number_of_selfloops(G):
    """How many nodes have an edge to themselves."""
    return G.get_property("diag").nvals
