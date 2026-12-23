from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import can_run, networkx_errors
from ..exception import NetworkXError
from ..flow.maxflow import _check_flow_func, _check_two_nodes
from ._utils import from_scratch, is_pair

__all__ = ["minimum_edge_cut", "minimum_node_cut", "minimum_st_edge_cut", "minimum_st_node_cut"]


@can_run(from_scratch)
def minimum_edge_cut(G, s=None, t=None, flow_func=None):
    _check_flow_func(flow_func)
    G = to_graph(G)
    if not is_pair(G, s, t):
        _check_connected(G)
    return _edges(G, algorithms.minimum_edge_cut(G, s, t))


@can_run(from_scratch)
def minimum_node_cut(G, s=None, t=None, flow_func=None):
    _check_flow_func(flow_func)
    G = to_graph(G)
    if is_pair(G, s, t):
        return _node_cut(G, s, t)
    _check_connected(G)
    return G.vector_to_set(algorithms.minimum_node_cut(G))


@can_run(from_scratch)
def minimum_st_edge_cut(G, s, t, flow_func=None, auxiliary=None, residual=None):
    _check_flow_func(flow_func)
    G = to_graph(G)
    _check_two_nodes(G, s, t)
    return _edges(G, algorithms.minimum_edge_cut(G, s, t))


@can_run(from_scratch)
def minimum_st_node_cut(G, s, t, flow_func=None, auxiliary=None, residual=None):
    _check_flow_func(flow_func)
    G = to_graph(G)
    _check_two_nodes(G, s, t)
    return _node_cut(G, s, t)


@networkx_errors()
def _check_connected(G):
    is_connected = algorithms.is_weakly_connected if G.is_directed() else algorithms.is_connected
    if not is_connected(G):
        raise NetworkXError("Input graph is not connected")


def _edges(G, cut):
    rows, cols, _ = cut.to_coo(values=False)
    return set(zip(G.list_to_keys(rows.tolist()), G.list_to_keys(cols.tolist()), strict=True))


def _node_cut(G, s, t):
    if G.has_edge(s, t):
        return set()  # as in NetworkX, although no nodes separate the two
    return G.vector_to_set(algorithms.minimum_node_cut(G, s, t))
