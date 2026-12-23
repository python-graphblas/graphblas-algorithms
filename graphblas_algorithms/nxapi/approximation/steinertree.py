import functools

import networkx as nx
import numpy as np
from graphblas import monoid

from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.shortest_paths._lengths import without_nan
from graphblas_algorithms.classes._values import PRESERVE
from graphblas_algorithms.classes.digraph import to_undirected_graph

from .._utils import networkx_errors
from ..exception import NetworkXError
from ..shortest_paths.weighted import _check_sources

__all__ = ["steiner_tree"]


@functools.cache
def _refuses_one_terminal():
    """Whether the installed NetworkX does; 3.7 returns an empty graph."""
    try:
        nx.approximation.steiner_tree(nx.path_graph(2), [0], backend="networkx")
    except ValueError:
        return True
    return False


def steiner_tree(G, terminal_nodes, weight="weight", method=None):
    if method not in {None, "mehlhorn", "kou"}:
        raise ValueError(f"{method} is not a valid choice for an algorithm.")
    if _refuses_one_terminal() and len(terminal_nodes) < 2:
        raise ValueError(
            "The steiner tree problem with fewer than 2 terminal nodes is not well defined"
        )
    G = to_undirected_graph(G, weight=PRESERVE)
    H = to_undirected_graph(G, weight=weight)
    terminals = _check_sources(H, terminal_nodes)
    if without_nan(H) is not H:
        raise ValueError("NaN found as an edge weight.")
    # NetworkX's rules: "kou" needs a connected graph, and "mehlhorn" a terminal in each part
    label = algorithms.component_labels(H).to_dense()
    if method == "kou":
        if (label != 0).any():
            raise NetworkXError("G is not a connected graph.")
    elif not (joined := np.isin(label, label[H.list_to_ids(terminals)])).all():
        node = H.list_to_keys([int(np.argmin(joined))])[0]
        raise KeyError(f"No terminal node is in the part of the graph with node {node}")
    with networkx_errors(dijkstra=True):
        T = algorithms.steiner_tree(H, terminals, weighted=True)._A
    nodes = T.reduce_rowwise(monoid.any).new().to_coo(values=False)[0]
    return G.subgraph_of(G._A.dup(mask=T.S)[nodes, nodes].new(), nodes)
