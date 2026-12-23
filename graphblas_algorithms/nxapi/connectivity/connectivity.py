from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import can_run, networkx_errors
from ._utils import check_options, from_scratch, is_pair, up_to

__all__ = [
    "edge_connectivity",
    "local_edge_connectivity",
    "local_node_connectivity",
    "node_connectivity",
]


@can_run(from_scratch)
@networkx_errors()
def edge_connectivity(G, s=None, t=None, flow_func=None, cutoff=None):
    check_options(flow_func)
    G = to_graph(G)
    if is_pair(G, s, t):
        return up_to(cutoff, algorithms.edge_connectivity(G, s, t), flow_func)
    value = algorithms.edge_connectivity(G)
    return value if cutoff is None else min(value, cutoff)


@can_run(from_scratch)
@networkx_errors()
def node_connectivity(G, s=None, t=None, flow_func=None):
    check_options(flow_func)
    G = to_graph(G)
    if is_pair(G, s, t):
        return algorithms.node_connectivity(G, s, t)
    return algorithms.node_connectivity(G)


@can_run(from_scratch)
def local_edge_connectivity(G, s, t, flow_func=None, auxiliary=None, residual=None, cutoff=None):
    check_options(flow_func, auxiliary, residual)
    G = to_graph(G)
    is_pair(G, s, t)
    return up_to(cutoff, algorithms.edge_connectivity(G, s, t), flow_func)


@can_run(from_scratch)
def local_node_connectivity(G, s, t, flow_func=None, auxiliary=None, residual=None, cutoff=None):
    check_options(flow_func, auxiliary, residual)
    G = to_graph(G)
    is_pair(G, s, t)
    return up_to(cutoff, algorithms.node_connectivity(G, s, t), flow_func)
