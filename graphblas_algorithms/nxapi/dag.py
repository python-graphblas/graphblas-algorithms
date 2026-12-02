import numpy as np

from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.components._labels import _keys_by_id
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.utils import not_implemented_for

from ._utils import can_run, edges_read_its_own_way
from .exception import NetworkXError, NetworkXUnfeasible

# `has_cycle` too, which NetworkX keeps out of its own namespace.
__all__ = [
    "ancestors",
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


def _unit_weights(bound):
    # Only the unweighted length falls out of the generations.
    default = bound["default_weight"]
    if type(default) not in {int, bool} or default != 1:
        return (
            "dag_longest_path_length serves edges that weigh the int 1; networkx serves "
            f"default_weight={default!r}"
        )
    weight = bound["weight"]
    G = bound["G"]
    if (reason := edges_read_its_own_way("dag_longest_path_length", G)) is not None:
        return reason  # NetworkX answers through topological_sort
    if weight is not None and hasattr(G, "_adj"):
        import networkx as nx

        from ..interface import _root

        root = _root(G)
        cache = (
            getattr(root, "__networkx_cache__", None) if nx.config.cache_converted_graphs else None
        )
        memo = cache.setdefault("graphblas_weighted", {}) if root is G and cache is not None else {}
        if weight not in memo:
            memo[weight] = any(weight in datadict for _u, _v, datadict in G.edges(data=True))
        if memo[weight]:
            return f"dag_longest_path_length serves unweighted graphs; networkx reads {weight!r}"
    elif weight is not None and G._weight == weight:
        return f"dag_longest_path_length serves unweighted graphs; networkx reads {weight!r}"
    if hasattr(G, "_adj"):
        _drop_stale_conversions(G)
    return None


@can_run(_unit_weights)
@not_implemented_for("undirected")
def dag_longest_path_length(G, weight="weight", default_weight=1):
    if reason := _unit_weights({"G": G, "weight": weight, "default_weight": default_weight}):
        raise NotImplementedError(reason)
    G = to_graph(G)
    rv = algorithms.dag_longest_path_length(G)
    if rv is None:
        raise NetworkXUnfeasible(_CYCLE)
    return rv
