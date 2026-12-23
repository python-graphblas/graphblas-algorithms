from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import can_run
from ..exception import NetworkXNoPath
from ..flow.maxflow import _check_flow_func, _check_two_nodes
from ._utils import from_scratch

__all__ = ["edge_disjoint_paths", "node_disjoint_paths"]


@can_run(from_scratch)
def edge_disjoint_paths(G, s, t, flow_func=None, cutoff=None, auxiliary=None, residual=None):
    _check_flow_func(flow_func)
    G = to_graph(G)
    _check_two_nodes(G, s, t)
    yield from _up_to(cutoff, algorithms.edge_disjoint_paths(G, s, t))


@can_run(from_scratch)
def node_disjoint_paths(G, s, t, flow_func=None, cutoff=None, auxiliary=None, residual=None):
    _check_flow_func(flow_func)
    G = to_graph(G)
    _check_two_nodes(G, s, t)
    yield from _up_to(cutoff, algorithms.node_disjoint_paths(G, s, t))


def _up_to(cutoff, paths):
    if cutoff is not None:
        paths = [path for i, path in enumerate(paths) if i < cutoff]
    if not paths:
        raise NetworkXNoPath
    return paths
