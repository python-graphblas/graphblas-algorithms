import numpy as np

from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.components._labels import node_sets
from graphblas_algorithms.classes.digraph import to_graph

from ._utils import networkx_errors
from .shortest_paths.weighted import _check_sources

__all__ = ["voronoi_cells"]


def voronoi_cells(G, center_nodes, weight="weight"):
    G = to_graph(G, weight=weight)
    centers = _check_sources(G, center_nodes)
    with networkx_errors(dijkstra=True):
        nearest = algorithms.nearest_source(G, centers, weighted=weight is not None).source
    labels = nearest.to_dense(fill_value=len(G))
    names = [*G, "unreachable"]
    return dict(zip([names[i] for i in np.unique(labels)], node_sets(G, labels), strict=True))
