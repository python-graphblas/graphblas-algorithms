from itertools import pairwise

import numpy as np
from graphblas import select

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from .._utils import often_stops_early, should_run

__all__ = [
    "articulation_points",
    "biconnected_component_edges",
    "biconnected_components",
    "is_biconnected",
]


@should_run(often_stops_early)
@not_implemented_for("directed")
def is_biconnected(G):
    G = to_undirected_graph(G)
    return algorithms.is_biconnected(G)


@not_implemented_for("directed")
def biconnected_component_edges(G):
    G = to_undirected_graph(G)
    E = algorithms.biconnected_component_edges(G)
    us, vs, numbers = select.triu(E).new().to_coo()
    order = np.argsort(numbers, kind="stable")
    us = G.list_to_keys(us[order].tolist())
    vs = G.list_to_keys(vs[order].tolist())
    edges = list(zip(us, vs, strict=True))
    for start, stop in pairwise([0, *np.cumsum(np.bincount(numbers)).tolist()]):
        yield edges[start:stop]


@not_implemented_for("directed")
def biconnected_components(G):
    G = to_undirected_graph(G)
    indptr, ids, _ = algorithms.biconnected_components(G).to_csr()
    nodes = G.list_to_keys(ids.tolist())
    for start, stop in pairwise(indptr.tolist()):
        yield set(nodes[start:stop])


@not_implemented_for("directed")
def articulation_points(G):
    G = to_undirected_graph(G)
    ids, _ = algorithms.articulation_points(G).to_coo(values=False)
    yield from G.list_to_keys(ids.tolist())
