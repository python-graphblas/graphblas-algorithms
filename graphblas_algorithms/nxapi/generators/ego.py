from graphblas_algorithms import generators
from graphblas_algorithms.classes._utils import PRESERVE
from graphblas_algorithms.classes.digraph import to_graph

__all__ = ["ego_graph"]


def ego_graph(G, n, radius=1, center=True, undirected=False, distance=None):
    # A subgraph keeps the input's edge data whatever `distance` names. NetworkX reads a
    # `distance` the edges do not carry as 1, so the radius is then a hop count.
    G = to_graph(G, weight=PRESERVE)
    return generators.ego_graph(
        G,
        n,
        radius=radius,
        center=center,
        undirected=undirected,
        is_weighted=distance is not None and G._weight == distance,
    )
