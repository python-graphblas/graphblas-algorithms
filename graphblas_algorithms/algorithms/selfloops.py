__all__ = ["number_of_selfloops"]


def number_of_selfloops(G):
    return G.get_property("diag").nvals
