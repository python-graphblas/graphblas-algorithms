import math
from collections.abc import Hashable

import numpy as np
from graphblas import dtypes

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import can_run

__all__ = ["edge_load_centrality", "load_centrality"]

_NAME = "newman_betweenness_centrality"
_EDGE_NAME = "edge_load_centrality"
_NUMBERS = (int, float, np.integer, np.floating)  # bool is an int
# Weights whose sums NetworkX's Dijkstra makes in one arithmetic: an int and a NumPy int64 add
# as integers, a float and a NumPy float64 as doubles.
_KINDS = {int: int, np.int64: int, float: float, np.float64: float, np.float32: np.float32}
# The arithmetic of a conversion's weights, by its dtype.
_ARITHMETIC = {dtypes.INT64: int, dtypes.FP64: float, dtypes.FP32: np.float32}


def _cutoff_reason(name, cutoff):
    if cutoff is not None and not isinstance(cutoff, _NUMBERS):
        # NetworkX compares it with each level, or each length, as Python does.
        return f"{name} compares a cutoff of {type(cutoff).__name__} as networkx does"
    return None


def _weights_reason(G, weight):
    """Why NetworkX's Dijkstra may not walk `G`'s levels exactly, from the graph's own weights.

    Its lengths are sums of the weights as Python adds them, so they must be one kind of number
    for every walk of `d` edges to have one length; their values are checked once converted.
    """
    if not isinstance(weight, Hashable) or callable(weight):
        return f"{_NAME} with a weight of {type(weight).__name__} is left to networkx"
    if not hasattr(G, "_adj"):
        return None  # this backend's own graph: its matrix is its data
    import networkx as nx

    if getattr(type(G), "adjacency", None) is not nx.Graph.adjacency:
        # NetworkX's Dijkstra walks `G._adj`, and a conversion reads the adjacency this class
        # reports instead, as `_AntiGraph`'s complement.
        return f"{_NAME} walks `G._adj` when weighted, which this graph does not report"
    kinds = set()
    for *_, value in G.edges(data=weight, default=1):
        kind = _KINDS.get(type(value))
        if kind is None or kind is int and not -(2**63) <= value < 2**63:
            return f"{_NAME} with a weight of {type(value).__name__} is left to networkx"
        kinds.add(kind)
        if len(kinds) > 1:
            return f"{_NAME} with weights of several types is left to networkx"
    return None


def _node_rule(bound):
    if (reason := _cutoff_reason(_NAME, bound.get("cutoff"))) is not None:
        return reason
    if (weight := bound.get("weight")) is not None:
        return _weights_reason(bound["G"], weight)
    return None


def _edge_rule(bound):
    return _cutoff_reason(_EDGE_NAME, bound.get("cutoff"))


def _bfs_levels(cutoff):
    """The most levels NetworkX's `predecessor` walks below a source, None for all.

    It stops after the first level `cutoff` is at most, so a cutoff of 2.5 walks 3 levels and
    any cutoff of 1 or less one; a false cutoff, 0 included, and NaN or inf walk them all.
    """
    if not cutoff:
        return None
    if cutoff <= 1:
        return 1
    if isinstance(cutoff, (int, np.integer)):
        return int(cutoff)
    if math.isnan(cutoff) or cutoff == math.inf:
        return None
    return math.ceil(cutoff)


def _one_weight(G):
    """What every edge between two nodes weighs, in the arithmetic NetworkX adds it in.

    NetworkX's Dijkstra then finds a level-by-level walk's predecessors, ties exactly, if that
    weight is positive and finite. A self-loop at least that heavy changes nothing; a lighter
    one may tie with a node's own length, and NetworkX then lists the node among its own
    predecessors (or raises "Contradictory paths" if negative).
    """
    A = G._A
    if (arithmetic := _ARITHMETIC.get(A.dtype)) is None:
        raise NotImplementedError(f"{_NAME} with {A.dtype} weights is left to networkx")
    values = G.get_property("offdiag").to_coo(rows=False, columns=False)[2]
    if values.size == 0:
        return 1  # no walk leaves a source
    weight = values[0]
    if not (values == weight).all() or not 0 < weight < math.inf:
        # NetworkX's predecessors then follow its sums and the order of its walk.
        raise NotImplementedError(
            f"{_NAME} is served weighted only where every edge weighs one positive value"
        )
    loops = G.get_property("diag").to_coo(indices=False)[1]
    if not (loops >= weight).all():  # NaN too
        raise NotImplementedError(
            f"{_NAME} with a self-loop lighter than its edges is left to networkx"
        )
    return weight.item() if arithmetic is not np.float32 else weight


def _dijkstra_levels(weight, cutoff, n):
    """The most levels whose lengths NetworkX's Dijkstra keeps, None for all.

    A node `d` levels below a source is at `weight` added `d` times to the integer 0, as
    NetworkX adds it, and a length past `cutoff` is not kept: None and NaN keep all, and False
    keeps the source alone. Lengths must rise at every level below `n` that is kept, or two
    levels would tie.
    """
    length = 0
    for d in range(n - 1):
        below = length + weight
        if cutoff is not None and below > cutoff:
            return d
        if not length < below < math.inf:
            raise NotImplementedError(f"{_NAME} with lengths that stop rising is left to networkx")
        length = below
    return None


def _keys_compare(G):
    """True if any two of `G`'s nodes compare with `<`, as NetworkX's sort may compare them.

    It sorts `(length, node)` pairs, so two nodes at one length are compared. Numbers compare
    with numbers and strings with strings, and tuples of them where each position holds one kind.
    """
    kinds = set()
    positions = {}
    for key in G._key_to_id:
        if isinstance(key, _NUMBERS):
            kinds.add("number")
        elif isinstance(key, str):
            kinds.add("str")
        elif isinstance(key, tuple):
            kinds.add("tuple")
            for i, item in enumerate(key):
                if isinstance(item, _NUMBERS):
                    positions.setdefault(i, set()).add("number")
                elif isinstance(item, str):
                    positions.setdefault(i, set()).add("str")
                else:
                    return False
        else:
            return False
        if len(kinds) > 1:
            return False
    return all(len(kind) == 1 for kind in positions.values())


@can_run(_node_rule)
def newman_betweenness_centrality(G, v=None, cutoff=None, normalized=True, weight=None):
    bound = {"G": G, "v": v, "cutoff": cutoff, "normalized": normalized, "weight": weight}
    if (reason := _node_rule(bound)) is not None:
        raise NotImplementedError(reason)
    G = to_graph(G, weight=weight)
    n = len(G)
    # Below three nodes no source reaches two nodes at one length.
    if n > 2 and not G._cacheit("keys_compare", _keys_compare, G):
        raise NotImplementedError(
            f"{_NAME} sorts nodes at one length, and these may not compare; networkx serves it"
        )
    if weight is None:
        levels = _bfs_levels(cutoff)
    else:
        levels = _dijkstra_levels(_one_weight(G), cutoff, n)
    result = algorithms.load_centrality(G, levels=levels)
    scale = 1.0 / ((n - 1) * (n - 2)) if normalized and n > 2 else None
    if v is not None:
        # NetworkX looks `v` up in each source's dict, so an unhashable one raises there.
        betweenness = 0.0
        if n and v in G._key_to_id:
            betweenness += result.get(G._key_to_id[v], 0.0)
        return betweenness if scale is None else betweenness * scale
    if scale is not None:
        result << result * scale
    return G.vector_to_nodemap(result, fill_value=0.0)


load_centrality = newman_betweenness_centrality  # as NetworkX names it


@can_run(_edge_rule)
def edge_load_centrality(G, cutoff=False):
    if (reason := _edge_rule({"G": G, "cutoff": cutoff})) is not None:
        raise NotImplementedError(reason)
    G = to_graph(G)
    E = algorithms.edge_load_centrality(G, levels=_bfs_levels(cutoff))
    rows, cols, values = E.to_coo()
    id_to_key = G.id_to_key
    return {
        (id_to_key[row], id_to_key[col]): value
        for row, col, value in zip(rows.tolist(), cols.tolist(), values.tolist(), strict=True)
    }
