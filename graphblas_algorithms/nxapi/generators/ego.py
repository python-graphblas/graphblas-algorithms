from math import floor, isfinite

from graphblas_algorithms import algorithms, generators
from graphblas_algorithms.classes._utils import PRESERVE
from graphblas_algorithms.classes.digraph import to_graph

from ..exception import NodeNotFound

__all__ = ["ego_graph"]


def ego_graph(G, n, radius=1, center=True, undirected=False, distance=None):
    # A subgraph keeps the input's edge data whatever `distance` names. NetworkX reads a
    # `distance` the edges do not carry as 1, so the radius is then a hop count.
    G = to_graph(G, weight=PRESERVE)
    if n not in G:
        # NetworkX's shortest-path helpers raise these, by whether `distance` is given.
        if distance is None:
            raise NodeNotFound(f"Source {n} is not in G")
        raise NodeNotFound(f"Node {n} not found in graph")
    weighted = distance is not None and G._weight == distance
    if distance is not None and not weighted and radius is not None:
        # Every edge counts as 1 in a sum, so 1.5 allows one; as a number of hops it allows two.
        radius = floor(radius) if isfinite(radius) else None
    try:
        return generators.ego_graph(
            G,
            n,
            radius=radius,
            center=center,
            direction="both" if undirected else "out",
            weighted=weighted,
        )
    except algorithms.exceptions.Unbounded as e:
        # What NetworkX's Dijkstra raises on a negative cycle.
        raise ValueError("Contradictory paths found:", "negative weights?") from e
