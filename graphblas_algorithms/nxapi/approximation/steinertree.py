import numpy as np
from graphblas import monoid

from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.shortest_paths.weighted import without_nan
from graphblas_algorithms.classes._utils import PRESERVE
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from ..exception import NetworkXError
from ..shortest_paths.weighted import _CONTRADICTORY, _check_sources

__all__ = ["steiner_tree"]


@not_implemented_for("directed")
def steiner_tree(G, terminal_nodes, weight="weight", method=None):
    if method not in {None, "mehlhorn", "kou"}:
        raise ValueError(f"{method} is not a valid choice for an algorithm.")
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
    try:
        T = algorithms.steiner_tree(H, terminals)
    except algorithms.exceptions.Unbounded as e:
        raise ValueError(*_CONTRADICTORY) from e
    nodes = T.reduce_rowwise(monoid.any).new().to_coo(values=False)[0]
    return G.subgraph_of(G._A.dup(mask=T.S)[nodes, nodes].new(), nodes)
