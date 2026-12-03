from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from .._utils import can_run, nbunch_keys

__all__ = ["butterflies", "robins_alexander_clustering"]


def _undirected(bound):
    # NetworkX answers a directed graph from its successors in 3.6.1 and raises from
    # `butterflies` in 3.7, after early returns of 0: its answer to give.
    if bound["G"].is_directed():
        return "robins_alexander_clustering of a directed graph is left to networkx"
    return None


def _refuse_self_loops(G, name):
    # NetworkX's loops read a self-loop as a neighbor, so its counts with one are its own.
    # Raised after the conversion, NetworkX's dispatcher still hands the call to NetworkX.
    if G.get_property("has_self_edges"):
        raise NotImplementedError(f"{name} of a graph with self-loops is left to networkx")


@can_run(_undirected)
def robins_alexander_clustering(G):
    if G.is_directed():
        raise NotImplementedError(_undirected({"G": G}))
    G = to_undirected_graph(G)
    _refuse_self_loops(G, "robins_alexander_clustering")
    return algorithms.robins_alexander_clustering(G)  # OverflowError where counts could pass int64


@not_implemented_for("directed")
def butterflies(G, nodes=None):
    G = to_undirected_graph(G)
    _refuse_self_loops(G, "butterflies")
    counts = algorithms.butterflies(G).tolist()
    key_to_id = G._key_to_id
    if nodes is None:
        return {key: counts[i] for key, i in key_to_id.items()}
    return {key: counts[key_to_id[key]] for key in nbunch_keys(G, nodes)}
