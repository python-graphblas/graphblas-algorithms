import numpy as np
from networkx import NetworkXError

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.graph import to_undirected_graph

from .._utils import can_run
from .cluster import _left_if_directed, _refuse_directed, _refuse_self_loops

__all__ = ["node_redundancy"]


@can_run(_left_if_directed)
def node_redundancy(G, nodes=None):
    _refuse_directed(G)
    G = to_undirected_graph(G)
    # NetworkX counts a self-loop as a neighbor, and a node as a neighbor two of its neighbors
    # meet at. Raised before `nodes` is read, NetworkX's dispatcher hands it the call intact.
    _refuse_self_loops(G, "node_redundancy")
    if nodes is None:
        nodes = G
    key_to_id = G._key_to_id
    degrees = G.get_property("degrees-").to_dense(fill_value=0, dtype=np.int64)
    # As NetworkX: `nodes` is read once for the check and again for the answer.
    if any(degrees[key_to_id[v]] < 2 for v in nodes):
        raise NetworkXError(
            "Cannot compute redundancy coefficient for a node that has fewer than two neighbors."
        )
    ids = {}
    for v in nodes:
        ids.setdefault(v, key_to_id[v])
    values = algorithms.node_redundancy(G, np.fromiter(ids.values(), np.int64))
    return dict(zip(ids, values.tolist(), strict=True))
