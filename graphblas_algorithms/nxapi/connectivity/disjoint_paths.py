from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import can_run
from ..exception import NetworkXNoPath
from ._utils import check_options, from_scratch, is_pair

__all__ = ["edge_disjoint_paths", "node_disjoint_paths"]


@can_run(from_scratch)
def edge_disjoint_paths(G, s, t, flow_func=None, cutoff=None, auxiliary=None, residual=None):
    check_options(flow_func, auxiliary, residual)
    G = to_graph(G)
    is_pair(G, s, t)
    yield from _up_to(cutoff, algorithms.edge_disjoint_paths(G, s, t))


@can_run(from_scratch)
def node_disjoint_paths(G, s, t, flow_func=None, cutoff=None, auxiliary=None, residual=None):
    check_options(flow_func, auxiliary, residual)
    G = to_graph(G)
    is_pair(G, s, t)
    yield from _up_to(cutoff, algorithms.node_disjoint_paths(G, s, t))


def _up_to(cutoff, paths):
    if cutoff is not None:
        paths = [path for i, path in enumerate(paths) if i < cutoff]
    if not paths:
        raise NetworkXNoPath
    return paths
