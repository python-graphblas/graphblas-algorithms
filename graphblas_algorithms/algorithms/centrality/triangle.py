from graphblas import Vector, monoid, select
from graphblas.semiring import plus_second

from .._helpers import as_undirected_graph
from ..cluster import edge_triangles

__all__ = ["triangle_centrality"]


def triangle_centrality(G):
    """How much of a graph's triangles are at or next to each node.

    A node is central if its neighbors are in many triangles, even if it is in few or none itself.
    It is the number of triangles at each neighbor, summed, over the number in the graph. The node
    itself and the neighbors it shares a triangle with count a third, since each triangle they share
    is counted at all three of its corners.

    Parameters
    ----------
    G : Graph
        Edge weights and self-loops are ignored.

    Returns
    -------
    Vector
        A float from 0 to 1 for every node; all 0 if there are no triangles.

    References
    ----------
    Paul Burkhardt, "Triangle centrality", https://arxiv.org/abs/2105.00110
    """
    G = as_undirected_graph(G, values=False)
    result = Vector(float, len(G), name="triangle_centrality")
    result[:] = 0
    shared = select.valuegt(edge_triangles(G), 0).new()  # the edges in a triangle
    at_node = shared.reduce_rowwise(monoid.plus).new(float)  # twice the triangles at each node
    total = at_node.reduce().get(0)  # six times the triangles in the graph
    if total == 0:
        return result
    result(monoid.plus) << 3 * plus_second(G.get_property("offdiag") @ at_node)
    result(monoid.plus) << -2 * plus_second(shared @ at_node)
    result(monoid.plus) << at_node
    result << result / total
    return result
