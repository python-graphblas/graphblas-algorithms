import numpy as np
from graphblas import Vector

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import networkx_errors

__all__ = ["percolation_centrality"]


@networkx_errors()
def percolation_centrality(
    G, attribute="percolation", states=None, weight=None, *, chunksize="256 MiB"
):
    G = to_graph(G, weight=weight, node_attrs=[attribute])
    n = len(G)
    if states is None:
        column = G._node_attrs.get(attribute, {})
        states = {node: column.get(node, 1) for node in G}
    total = sum(states.values(), 0.0)  # with those of keys that are not nodes, as in NetworkX
    values = np.array([states[node] for node in G], float)
    # The result of a node is divided by the states of the others, if one of those reaches it
    others = total - values
    reached = G.get_property("column_degrees-").to_dense(0) > 0
    if n == 2 or (others[reached] == 0).any():
        raise ZeroDivisionError(
            "percolation centrality is undefined for 2 nodes, and for a node if the states of all "
            "the others add up to 0"
        )
    # Only the ratios of the states matter, and a tiny one divided by many paths could become 0
    largest = np.abs(values).max(initial=0) or 1
    result = algorithms.betweenness_centrality(
        G,
        weighted=weight is not None,
        source_values=Vector.from_dense(values / largest),
        chunksize=chunksize,
    ).to_dense(0.0)
    result = np.divide(result, others / largest * (n - 2), out=np.zeros(n), where=reached)
    return G.vector_to_dict(Vector.from_dense(result))
