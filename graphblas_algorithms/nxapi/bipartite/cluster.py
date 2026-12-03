import numpy as np
from networkx import NetworkXError

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from .._utils import can_run, nbunch_keys

# Where two names are one function, the later is the one listed: `latapy_clustering`, after
# its alias `clustering`, as in NetworkX.
__all__ = [
    "average_clustering",
    "butterflies",
    "clustering",
    "latapy_clustering",
    "robins_alexander_clustering",
]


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


# NetworkX's `modes`, looked up the same way, so a bad mode raises what NetworkX raises.
_MODES = {"dot": "dot", "min": "min", "max": "max"}


def _left_if_directed(bound):
    # NetworkX reads a directed graph's successors as its neighbors: its answer to give.
    if bound["G"].is_directed():
        return "a directed graph is left to networkx"
    return None


def _refuse_directed(G):
    if G.is_directed():
        raise NotImplementedError(_left_if_directed({"G": G}))


def _clustering(G, nodes, mode):
    """NetworkX's checks in NetworkX's order, then a dict of the nodes in `nodes`'s order."""
    if not G._cacheit("is_bipartite", algorithms.is_bipartite, G):
        raise NetworkXError("Graph is not bipartite")
    try:
        mode = _MODES[mode]
    except KeyError as err:
        raise NetworkXError("Mode for bipartite clustering must be: dot, min or max") from err
    if nodes is None:
        nodes = G
    key_to_id = G._key_to_id
    # Each lookup as NetworkX's `G[v]`: KeyError for a node not in the graph, TypeError for
    # one that cannot be.
    ids = {}
    for v in nodes:
        ids.setdefault(v, key_to_id[v])
    values = algorithms.latapy_clustering(G, np.fromiter(ids.values(), np.int64), mode)
    return dict(zip(ids, values.tolist(), strict=True))


@can_run(_left_if_directed)
def latapy_clustering(G, nodes=None, mode="dot"):
    _refuse_directed(G)
    G = to_undirected_graph(G)
    return _clustering(G, nodes, mode)


clustering = latapy_clustering


@can_run(_left_if_directed)
def average_clustering(G, nodes=None, mode="dot"):
    _refuse_directed(G)
    G = to_undirected_graph(G)
    if nodes is None:
        nodes = G
    ccs = _clustering(G, nodes, mode)
    return sum(ccs[v] for v in nodes) / len(nodes)
