from ._helpers import as_graph

__all__ = ["is_isolate", "isolates", "number_of_isolates"]


def is_isolate(G, node):
    """Whether the node labeled `node` has no edges, in or out. A self-loop is an edge."""
    G = as_graph(G)
    index = G._key_to_id[node]
    if G.is_directed():
        degrees = G.get_property("total_degrees+")
    else:
        degrees = G.get_property("degrees+")
    return index not in degrees


def isolates(G):
    """The nodes without edges, in or out: a BOOL Vector with True for each and no other entry.

    A node with a self-loop is not one of them.
    """
    G = as_graph(G)
    if G.is_directed():
        degrees = G.get_property("total_degrees+")
    else:
        degrees = G.get_property("degrees+")
    return (~degrees.S).new(name="isolates")


def number_of_isolates(G):
    """How many nodes have no edges, in or out. A self-loop is an edge."""
    G = as_graph(G)
    if G.is_directed():
        degrees = G.get_property("total_degrees+")
    else:
        degrees = G.get_property("degrees+")
    return degrees.size - degrees.nvals
