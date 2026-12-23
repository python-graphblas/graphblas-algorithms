"""The usual centralities, as shares of the most that a node on its side of the graph can have.

`nodes` is one of the two sides, and all other nodes are the other. As in NetworkX, nothing checks
that no edge joins two nodes of one side.
"""

import numpy as np
from graphblas import Vector, select, unary

from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms._helpers import undirected_degrees
from graphblas_algorithms.algorithms.centrality.closeness import lengths_into
from graphblas_algorithms.algorithms.shortest_paths._distance_batches import reverse
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import only_degrees, should_run
from ..exception import NodeNotFound

__all__ = ["betweenness_centrality", "closeness_centrality", "degree_centrality"]


def _sizes(G, side):
    """How many nodes `side` has, and how many others there are."""
    return len(side), len(G) - sum(node in G for node in side)


def _by_side(G, side, factor, other_factor):
    """A Vector with `factor` at the nodes of `side` and `other_factor` at the others."""
    factors = np.full(len(G), float(other_factor))
    factors[G.list_to_ids(side)] = factor
    return Vector.from_dense(factors)


@should_run(only_degrees)
def degree_centrality(G, nodes):
    G = to_graph(G)
    side = set(nodes)
    n, m = _sizes(G, side)
    # NetworkX counts the nodes that `G` does not have, but leaves them out of the result
    shares = _by_side(G, [node for node in side if node in G], 1 / m, 1 / n)
    degrees = G.get_property("total_degrees+") if G.is_directed() else undirected_degrees(G)
    return G.vector_to_dict((degrees * shares).new(), fill_value=0.0)


degree_centrality._dispatch_name = "bipartite_degree_centrality"


def betweenness_centrality(G, nodes):
    G = to_graph(G)
    side = set(nodes)
    n, m = _sizes(G, side)
    shares = _by_side(G, side, 1 / _most_betweenness(n, m), 1 / _most_betweenness(m, n))
    result = algorithms.betweenness_centrality(G, weighted=False)
    if not G.is_directed():
        result << result / 2  # each pair is counted from both ends
    return G.vector_to_dict((result * shares).new(), fill_value=0.0)


betweenness_centrality._dispatch_name = "bipartite_betweenness_centrality"


def _most_betweenness(n, m):
    """The most that a node can have on a side of `n` nodes, with `m` on the other."""
    s, t = divmod(n - 1, m)
    return (m**2 * (s + 1) ** 2 + m * (s + 1) * (2 * t - s - 1) - t * (2 * s - t + 3)) / 2


def closeness_centrality(G, nodes, normalized=True):
    G = to_graph(G)
    side = set(nodes)
    for node in side:
        if node not in G:
            raise NodeNotFound(f"Source {node} is not in G")
    n, m = _sizes(G, side)
    # The lengths from a node. NetworkX's `closeness_centrality` for any graph has those to it.
    totals, reached = lengths_into(reverse(G))
    # The least they can sum to: 1 for each node of the other side, 2 for each one of its own
    result = unary.minv(select.valuegt(totals, 0)).new()
    result << result * _by_side(G, side, m + 2 * (n - 1), n + 2 * (m - 1))
    if normalized:
        result << result * ((reached - 1) / (len(G) - 1))
    return G.vector_to_dict(result, fill_value=0.0)


closeness_centrality._dispatch_name = "bipartite_closeness_centrality"
