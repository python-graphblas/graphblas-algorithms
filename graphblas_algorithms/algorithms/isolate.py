from ._helpers import as_graph

__all__ = ["is_isolate", "isolates", "number_of_isolates"]


def _degrees(G):
    """The degree of each node, with no entry for one without edges."""
    return G.get_property("total_degrees+" if G.is_directed() else "degrees+")


def is_isolate(G, node):
    """Whether the node labeled `node` has no edges, in or out. A self-loop is an edge."""
    G = as_graph(G)
    return G._key_to_id[node] not in _degrees(G)


def isolates(G):
    """The nodes without edges, in or out: a BOOL Vector with True for each and no other entry.

    A node with a self-loop is not one of them.
    """
    return (~_degrees(as_graph(G)).S).new(name="isolates")


def number_of_isolates(G):
    """How many nodes have no edges, in or out. A self-loop is an edge."""
    degrees = _degrees(as_graph(G))
    return degrees.size - degrees.nvals
