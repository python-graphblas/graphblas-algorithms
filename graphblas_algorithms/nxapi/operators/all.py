from graphblas_algorithms import algorithms
from graphblas_algorithms.classes._utils import PRESERVE
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import should_run
from ..exception import NetworkXError
from .binary import _data_kept

__all__ = ["compose_all", "disjoint_union_all", "intersection_all", "union_all"]


@should_run(_data_kept())
def union_all(graphs, rename=()):
    graphs = [to_graph(G, weight=PRESERVE) for G in graphs]
    try:
        return algorithms.union_all(graphs, rename=rename)
    except algorithms.exceptions.GraphBlasAlgorithmException as e:
        raise NetworkXError(*e.args) from e


@should_run(_data_kept())
def disjoint_union_all(graphs):
    graphs = [to_graph(G, weight=PRESERVE) for G in graphs]
    try:
        return algorithms.disjoint_union_all(graphs)
    except algorithms.exceptions.GraphBlasAlgorithmException as e:
        raise NetworkXError(*e.args) from e


@should_run(_data_kept())
def compose_all(graphs):
    graphs = [to_graph(G, weight=PRESERVE) for G in graphs]
    try:
        return algorithms.compose_all(graphs)
    except algorithms.exceptions.GraphBlasAlgorithmException as e:
        raise NetworkXError(*e.args) from e


def intersection_all(graphs):
    graphs = [to_graph(G) for G in graphs]
    try:
        return algorithms.intersection_all(graphs)
    except algorithms.exceptions.GraphBlasAlgorithmException as e:
        raise NetworkXError(*e.args) from e
