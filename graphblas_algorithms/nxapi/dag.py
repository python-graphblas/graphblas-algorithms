import itertools
import math

import numpy as np

from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms._helpers import checked_sum_type
from graphblas_algorithms.algorithms.components._labels import _keys_by_id
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.utils import not_implemented_for

from ._utils import can_run, edges_read_its_own_way
from .exception import NetworkXError, NetworkXUnfeasible

# `has_cycle` too, which NetworkX keeps out of its own namespace.
__all__ = [
    "ancestors",
    "dag_longest_path",
    "dag_longest_path_length",
    "descendants",
    "is_directed_acyclic_graph",
    "topological_generations",
    "topological_sort",
]

_UNDIRECTED = "Topological sort not defined on undirected graphs."
_CYCLE = "Graph contains a cycle or graph changed during iteration"
_CHANGED = "Graph changed during iteration"


def descendants(G, source):
    G = to_graph(G)
    try:
        result = algorithms.descendants(G, source)
    except KeyError as e:
        raise NetworkXError(*e.args) from e
    else:
        return G.vector_to_nodeset(result)


def ancestors(G, source):
    G = to_graph(G)
    try:
        result = algorithms.ancestors(G, source)
    except KeyError as e:
        raise NetworkXError(*e.args) from e
    else:
        return G.vector_to_nodeset(result)


def _drop_stale_conversions(G):
    """Forget each conversion cached on the NetworkX graph `G` that may not be `G` as it is now.

    NetworkX empties the cache of a graph that changes, but not the cache of a view of it, and
    a copy of a graph carries a copy of the cache; NetworkX would serve such a conversion all
    the same. A conversion is current while it is watched: it was made from `G`, and its token
    is still in the cache of the graph under `G`. NetworkX converts `G` anew for the rest.
    """
    from ..classes import Graph
    from ..interface import _SOURCES, _WATCH, _root

    cache = getattr(G, "__networkx_cache__", None)
    if not G.is_directed() or not isinstance(cache, dict):
        return  # only a directed conversion is watched
    converted = cache.get("backends", {}).get("graphblas")
    if not converted:
        return
    root_cache = getattr(_root(G), "__networkx_cache__", None)
    token = root_cache.get(_WATCH) if isinstance(root_cache, dict) else None
    for key, H in list(converted.items()):
        if not isinstance(H, Graph):
            # NetworkX's mark of a failed conversion, or a value put there by hand: nothing
            # this backend reads.
            continue
        watch = _SOURCES.get(H)
        if watch is None or watch[0]() is not G or watch[1] is not token:
            converted.pop(key, None)  # as NetworkX removes its entries


def _directed_only(name):
    def hook(bound):
        G = bound["G"]
        if not hasattr(G, "_adj"):
            return None
        if not G.is_directed():
            return f"{name} needs no work on an undirected graph; networkx answers it"
        if (reason := edges_read_its_own_way(name, G)) is not None:
            return reason  # NetworkX answers through topological_sort
        _drop_stale_conversions(G)
        return None

    return hook


@can_run(_directed_only("is_directed_acyclic_graph"))
def is_directed_acyclic_graph(G):
    G = to_graph(G)
    return G.is_directed() and algorithms.is_acyclic(G)


@can_run(_directed_only("has_cycle"))
def has_cycle(G):
    G = to_graph(G)
    if not G.is_directed():
        raise NetworkXError(_UNDIRECTED)
    return not algorithms.is_acyclic(G)


def _watched(name):
    def hook(bound):
        from ..interface import _root

        G = bound["G"]
        if not hasattr(G, "_adj"):
            return None  # this backend's graph
        if not G.is_directed():
            return f"{name} raises on an undirected graph; networkx raises it"
        if (reason := edges_read_its_own_way(name, G)) is not None:
            return reason
        if not isinstance(getattr(_root(G), "__networkx_cache__", None), dict):
            return (
                f"{name} must notice a change made to the graph while it is consumed, which "
                "is told by the graph's `__networkx_cache__`, and this graph has none; "
                "networkx serves it"
            )
        _drop_stale_conversions(G)
        return None

    return hook


def _watch(G):
    """The NetworkX graph `G` was converted from, and a function that tells if it has changed.

    (None, None) when there is none to watch: `G` was built directly, or was converted before
    a change to its source, so that `G` is what the caller asks about.
    """
    from ..interface import _SOURCES, _WATCH, _root

    source = _SOURCES.get(G)
    graph = source[0]() if source is not None else None
    if graph is None:
        return None, None
    token = source[1]
    root = _root(graph)

    def changed():
        cache = getattr(root, "__networkx_cache__", None)
        return not isinstance(cache, dict) or cache.get(_WATCH) is not token

    if changed():
        return None, None
    return graph, changed


def _networkx_generations(G, zero_indegree=None, indegree_map=None):
    """NetworkX's own loop of `topological_generations`, from the start or from a given state.

    Run on the NetworkX graph once it changes while a generator served here is read, so what
    the change does (an error, or none) is NetworkX's to decide.
    """
    if zero_indegree is None:
        indegree_map = {v: d for v, d in G.in_degree() if d > 0}
        zero_indegree = [v for v, d in G.in_degree() if d == 0]
    while zero_indegree:
        this_generation = zero_indegree
        zero_indegree = []
        for node in this_generation:
            if node not in G:
                raise RuntimeError(_CHANGED)
            for child in G.neighbors(node):
                try:
                    indegree_map[child] -= 1
                except KeyError as err:
                    raise RuntimeError(_CHANGED) from err
                if indegree_map[child] == 0:
                    zero_indegree.append(child)
                    del indegree_map[child]
        yield this_generation
    if indegree_map:
        raise NetworkXUnfeasible(_CYCLE)


def _generations(G, graph, changed):
    # Nothing runs until the first `next`, as in NetworkX.
    if not G.is_directed():
        raise NetworkXError(_UNDIRECTED)
    if changed is not None and changed():
        yield from _networkx_generations(graph)
        return
    keys, _places = G._cacheit("keys_by_id", _keys_by_id, G)
    names = keys.tolist()
    peel = algorithms.Generations(G)
    first = True
    while len(peel.current):
        if changed is not None and not first and changed():
            # NetworkX walks the next generation's out-edges now, on the graph as it is.
            current = peel.current
            current = current if isinstance(current, list) else current.tolist()
            residual = peel.residual()
            waiting = np.flatnonzero(residual)
            indegree_map = dict(
                zip(keys[waiting].tolist(), residual[waiting].tolist(), strict=True)
            )
            yield from _networkx_generations(graph, [names[i] for i in current], indegree_map)
            return
        first = False
        this = peel.advance()
        yield [names[i] for i in this] if isinstance(this, list) else keys[this].tolist()
    if peel.peeled < len(G):
        raise NetworkXUnfeasible(_CYCLE)


def _sort(generations):
    for generation in generations:
        yield from generation


@can_run(_watched("topological_generations"))
def topological_generations(G):
    G = to_graph(G)
    graph, changed = _watch(G)
    return _generations(G, graph, changed)


@can_run(_watched("topological_sort"))
def topological_sort(G):
    G = to_graph(G)
    graph, changed = _watch(G)
    return _sort(_generations(G, graph, changed))


def _real(x):
    return type(x) in {int, bool, float} and math.isfinite(x)


def _longest(name):
    def hook(bound):
        G = bound["G"]
        if bound["weight"] is None and not _real(bound["default_weight"]):
            return (
                f"{name} weighs every edge {bound['default_weight']!r} here, which is not a "
                "finite Python int or float; networkx serves it"
            )
        if (order := bound.get("topo_order")) is not None:
            try:
                once = iter(order) is order
            except TypeError:
                return f"{name}: networkx says what a `topo_order` that is not iterable does"
            if once:
                # Read here, an iterator would reach NetworkX empty if the order is declined.
                return f"{name} reads a `topo_order` it can read twice; networkx serves an iterator"
        if not hasattr(G, "_adj"):
            return None
        if (reason := edges_read_its_own_way(name, G)) is not None:
            return reason  # NetworkX answers through topological_sort and G.pred
        _drop_stale_conversions(G)
        return None

    return hook


def _lengths(G, weight, default_weight):
    """The longest-path lengths as NetworkX finds them, in its order of errors.

    A cycle raises first, as NetworkX's topological sort does whatever the weights. A weight
    that is NaN or infinite, or a float of 2**53 or more (where float64 may hold an int
    NetworkX adds exactly) is left to NetworkX; an int one raises OverflowError where a sum
    could pass int64.
    """
    name = "dag_longest_path"
    A = G._A
    if weight is None or weight != G._weight:
        # No value is named, so each edge weighs the default, as NetworkX reads a missing one.
        uniform = int(default_weight) if type(default_weight) is bool else default_weight
        if not _real(uniform):
            raise NotImplementedError(
                f"{name} weighs every edge {default_weight!r}; networkx serves it"
            )
        np_type = np.float64 if isinstance(uniform, float) else np.int64
    else:
        uniform = None
        kind = A.dtype.np_type.kind
        if kind not in "biuf":
            raise NotImplementedError(f"{name} of {A.dtype} weights is left to networkx")
        np_type = np.float64 if kind == "f" else np.int64
    layers = algorithms.generations(G)
    if layers is None:
        raise NetworkXUnfeasible(_CYCLE)
    if np_type is np.float64:
        values = (
            np.array([uniform]) if uniform is not None else A.to_coo(rows=False, columns=False)[2]
        )
        if len(values) and not np.isfinite(values).all():
            raise NotImplementedError(f"{name} with NaN or infinite weights is left to networkx")
        if len(values) and np.abs(values).max() >= 2**53:
            raise NotImplementedError(
                f"{name} with float weights of 2**53 or more is left to networkx, which may "
                "hold them as ints"
            )
    elif uniform is None:
        checked_sum_type(G, "path")
    elif len(G) * abs(uniform) >= 2**62:
        raise OverflowError(
            f"every edge weighing {uniform} on {len(G)} nodes could make a path length reach "
            "2**63, which 64-bit integers cannot hold; NetworkX computes with Python integers. "
            "Call with backend='networkx'."
        )
    return algorithms.longest_path_lengths(G, layers, np_type, uniform)


def _in_order(G, topo_order):
    """`topo_order` as ids, if it is a topological order of every node once; otherwise None."""
    key_to_id = G._key_to_id
    try:
        ids = np.array([key_to_id[v] for v in topo_order], np.int64)
    except (KeyError, TypeError):
        return None
    n = len(G)
    if len(ids) != n:
        return None
    position = np.full(n, -1, np.int64)
    position[ids] = np.arange(n)
    if (position < 0).any():
        return None  # a node twice, so another not at all
    rows, cols, _ = G._A.to_coo(values=False)
    if (position[rows] >= position[cols]).any():
        return None
    return ids


def _networkx_path(graph, G, dist, ids, weight, default_weight):
    """NetworkX's own path for its topological order `ids`.

    It ends at the first node in that order of the greatest length, and each step back takes
    the first predecessor, in `graph.pred`'s order, of the greatest sum, while that sum is not
    negative.
    """
    keys, _places = G._cacheit("keys_by_id", _keys_by_id, G)
    key_to_id = G._key_to_id
    d = dist.tolist()
    v = keys[ids[int(np.argmax(dist[ids]))]]
    path = [v]
    while True:
        best = None
        for u, data in graph.pred[v].items():
            total = d[key_to_id[u]] + data.get(weight, default_weight)
            if best is None or total > best[0]:
                best = (total, u)
        if best is None or not best[0] >= 0:
            break
        v = best[1]
        path.append(v)
    path.reverse()
    return path


@can_run(_longest("dag_longest_path"))
@not_implemented_for("undirected")
def dag_longest_path(G, weight="weight", default_weight=1, topo_order=None):
    graph, _changed = _watch(G)  # before `to_graph`, which may give a copy without values
    G = to_graph(G, weight=weight)
    if len(G) == 0:
        return []
    if topo_order is None:
        dist, in_edges = _lengths(G, weight, default_weight)
        keys, _places = G._cacheit("keys_by_id", _keys_by_id, G)
        return keys[algorithms.longest_path(dist, in_edges)].tolist()
    # A caller picks among equal paths with the order, so the path is NetworkX's for it. Its
    # ties go to the first node of the order and the first predecessor in `graph.pred`, and
    # the lengths compared are NetworkX's, so the ties are too.
    if graph is None:
        raise NotImplementedError(
            "dag_longest_path with `topo_order` reads the NetworkX graph's order of "
            "predecessors, and this graph has none; networkx serves it"
        )
    ids = _in_order(G, topo_order)
    if ids is None:
        raise NotImplementedError(
            "dag_longest_path serves a `topo_order` that is a topological order of every "
            "node once; networkx says what this one gives"
        )
    dist, _in_edges = _lengths(G, weight, default_weight)  # an order of every node: no cycle
    return _networkx_path(graph, G, dist, ids, weight, default_weight)


def _unit(G, weight, default_weight):
    """Whether every edge weighs the int 1, so the length is the number of generations less one."""
    if type(default_weight) not in {int, bool} or default_weight != 1:
        return False  # where NetworkX adds a default of 1.0, its length is a float
    A = G._A
    if weight is None or weight != G._weight or A.nvals == 0:
        return True
    if A.dtype.np_type.kind not in "biu":
        return False
    # Off the diagonal: a self-loop is a cycle, which the generations find.
    least, greatest = G.get_properties("min_element- max_element-")
    return least.get(1) == greatest.get(1) == 1


@can_run(_longest("dag_longest_path_length"))
@not_implemented_for("undirected")
def dag_longest_path_length(G, weight="weight", default_weight=1):
    graph, _changed = _watch(G)  # before `to_graph`, which may give a copy without values
    G = to_graph(G, weight=weight)
    if len(G) == 0:
        return 0
    if _unit(G, weight, default_weight):
        rv = algorithms.dag_longest_path_length(G)
        if rv is None:
            raise NetworkXUnfeasible(_CYCLE)
        return rv
    dist, in_edges = _lengths(G, weight, default_weight)
    ids = algorithms.longest_path(dist, in_edges)
    if len(ids) < 2:
        return 0
    if graph is None:
        return dist[ids[-1]].item()
    # NetworkX's sum, of its own numbers, along this path: the same total, of its types.
    keys, _places = G._cacheit("keys_by_id", _keys_by_id, G)
    path = keys[ids].tolist()
    total = 0
    for u, v in itertools.pairwise(path):
        total += graph[u][v].get(weight, default_weight)
    return total
