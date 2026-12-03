import math
import sys

import numpy as np

from graphblas_algorithms import generators
from graphblas_algorithms.classes._utils import PRESERVE
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import can_run, check_dijkstra_weights, check_level_bound, level_bound
from ..exception import NodeNotFound

__all__ = ["ego_graph"]


def _radius(radius, distance, is_weighted):
    """`radius` as the walks here read it: a length, a count of edges, or None for no bound.

    Without `distance` NetworkX walks while `radius > level`, which the breadth-first walk
    reads too. With it, Dijkstra drops a length `> radius`, which keeps every length when
    `radius` is NaN; where the edges lack `distance`, each is 1 long, so floor(radius) edges.
    """
    if distance is None or radius is None:
        return radius
    if isinstance(radius, np.generic):
        radius = radius.item()  # a Python number: numpy warns on casting to a narrow float
    # NaN, inf, or an int past every float, which a float conversion would refuse
    if (isinstance(radius, float) and math.isnan(radius)) or radius > sys.float_info.max:
        return None
    if radius < 0:
        return -1  # the center alone
    return radius if is_weighted else math.floor(radius)


@can_run(level_bound("radius"))
def ego_graph(G, n, radius=1, center=True, undirected=False, distance=None):
    # A subgraph keeps the input's edge data whatever `distance` names. NetworkX reads a
    # `distance` the edges do not carry as 1, so the radius is then a hop count.
    check_level_bound("radius", radius)
    G = to_graph(G, weight=PRESERVE)
    if n not in G:
        # NetworkX's shortest-path helpers raise these, by whether `distance` is given.
        if distance is None:
            raise NodeNotFound(f"Source {n} is not in G")
        raise NodeNotFound(f"Node {n} not found in graph")
    is_weighted = distance is not None and G._weight == distance
    if is_weighted:
        # NetworkX walks `distance` with Dijkstra.
        check_dijkstra_weights(G, "ego_graph")
    return generators.ego_graph(
        G,
        n,
        radius=_radius(radius, distance, is_weighted),
        center=center,
        undirected=undirected,
        is_weighted=is_weighted,
    )
