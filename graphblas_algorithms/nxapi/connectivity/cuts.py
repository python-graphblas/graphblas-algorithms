from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.exceptions import PointlessConcept
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import can_run
from ..exception import NetworkXError, NetworkXPointlessConcept
from ._utils import check_options, from_scratch, is_pair

__all__ = ["minimum_edge_cut", "minimum_node_cut", "minimum_st_edge_cut", "minimum_st_node_cut"]


@can_run(from_scratch)
def minimum_edge_cut(G, s=None, t=None, flow_func=None):
    check_options(flow_func)
    G = to_graph(G)
    if not is_pair(G, s, t):
        _check_connected(G)
    return _edges(G, algorithms.minimum_edge_cut(G, s, t))


@can_run(from_scratch)
def minimum_node_cut(G, s=None, t=None, flow_func=None):
    check_options(flow_func)
    G = to_graph(G)
    if is_pair(G, s, t):
        return _node_cut(G, s, t)
    _check_connected(G)
    return G.vector_to_set(algorithms.minimum_node_cut(G))


@can_run(from_scratch)
def minimum_st_edge_cut(G, s, t, flow_func=None, auxiliary=None, residual=None):
    check_options(flow_func, auxiliary, residual)
    G = to_graph(G)
    is_pair(G, s, t)
    return _edges(G, algorithms.minimum_edge_cut(G, s, t))


@can_run(from_scratch)
def minimum_st_node_cut(G, s, t, flow_func=None, auxiliary=None, residual=None):
    check_options(flow_func, auxiliary, residual)
    G = to_graph(G)
    is_pair(G, s, t)
    return _node_cut(G, s, t)


def _check_connected(G):
    is_connected = algorithms.is_weakly_connected if G.is_directed() else algorithms.is_connected
    try:
        if not is_connected(G):
            raise NetworkXError("Input graph is not connected")
    except PointlessConcept as e:
        raise NetworkXPointlessConcept(*e.args) from e


def _edges(G, cut):
    rows, cols, _ = cut.to_coo(values=False)
    return set(zip(G.list_to_keys(rows.tolist()), G.list_to_keys(cols.tolist()), strict=True))


def _node_cut(G, s, t):
    if G.has_edge(s, t):
        return set()  # as in NetworkX, although no nodes separate the two
    return G.vector_to_set(algorithms.minimum_node_cut(G, s, t))
