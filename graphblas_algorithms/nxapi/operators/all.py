from graphblas_algorithms import algorithms
from graphblas_algorithms.classes._values import PRESERVE
from graphblas_algorithms.classes.digraph import to_graph

from .._errors import networkx_error
from .._utils import should_run
from .binary import _data_kept

__all__ = ["compose_all", "disjoint_union_all", "intersection_all", "union_all"]


@should_run(_data_kept())
@networkx_error()
def union_all(graphs, rename=()):
    graphs = [to_graph(G, weight=PRESERVE) for G in graphs]
    return algorithms.union_all(graphs, rename=rename)


@should_run(_data_kept())
@networkx_error()
def disjoint_union_all(graphs):
    graphs = [to_graph(G, weight=PRESERVE) for G in graphs]
    return algorithms.disjoint_union_all(graphs)


@should_run(_data_kept())
@networkx_error()
def compose_all(graphs):
    graphs = [to_graph(G, weight=PRESERVE) for G in graphs]
    return algorithms.compose_all(graphs)


@networkx_error()
def intersection_all(graphs):
    graphs = [to_graph(G) for G in graphs]
    return algorithms.intersection_all(graphs)
