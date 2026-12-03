import warnings
from functools import cache

import numpy as np

from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.components._labels import _keys_by_id
from graphblas_algorithms.classes._utils import source_of
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.classes.graph import Graph

from .._utils import can_run, should_run
from ..exception import NetworkXError

__all__ = [
    "bfs_edges",
    "bfs_labeled_edges",
    "bfs_layers",
    "bfs_predecessors",
    "bfs_successors",
    "bfs_tree",
    "descendants_at_distance",
]

_LABELS = np.array(["tree", "level", "forward", "reverse"], dtype=object)  # NetworkX's names


def _without_sort_neighbors(bound):
    # The order a node's neighbors are walked in picks the tree, and a matrix keeps none.
    if bound.get("sort_neighbors") is not None:
        return (
            "a GraphBLAS matrix keeps no neighbor order to sort; networkx serves `sort_neighbors`"
        )
    return None


def _check_source(G, source):
    # The mapping, not `G`, so that an unhashable source raises TypeError, as in NetworkX.
    if source not in G._key_to_id:
        # NetworkX's message is its neighbor iterator's.
        kind = "digraph" if G.is_directed() else "graph"
        raise NetworkXError(f"The node {source} is not in the {kind}.")


@can_run(_without_sort_neighbors)
def bfs_edges(G, source, reverse=False, depth_limit=None, sort_neighbors=None):
    """A breadth-first tree that may differ from NetworkX's (see the backend's notes)."""
    if (reason := _without_sort_neighbors({"sort_neighbors": sort_neighbors})) is not None:
        raise NotImplementedError(reason)
    G = to_graph(G)
    _check_source(G, source)
    yield from algorithms.bfs_edges(G, source, reverse=reverse, depth_limit=depth_limit)


@can_run(_without_sort_neighbors)
def bfs_successors(G, source, depth_limit=None, sort_neighbors=None):
    """The children in `bfs_edges`'s tree, which may differ from NetworkX's."""
    if (reason := _without_sort_neighbors({"sort_neighbors": sort_neighbors})) is not None:
        raise NotImplementedError(reason)
    G = to_graph(G)
    _check_source(G, source)
    yield from algorithms.bfs_successors(G, source, depth_limit=depth_limit)


def _converted(G):
    """Whether NetworkX's cache holds a conversion of `G` to this backend.

    NetworkX reuses any conversion for a name that reads no attributes, as these do.
    """
    import networkx as nx

    cache = getattr(G, "__networkx_cache__", None)
    if not cache or not nx.config.cache_converted_graphs:
        return False
    converted = cache.get("backends", {}).get("graphblas", {})
    return any(isinstance(graph, Graph) for graph in list(converted.values()))


def _with_a_conversion(bound):
    # Converting the graph costs more than NetworkX's walk on most graphs, and far more on a
    # deep one or one the walk reaches little of, which nothing can see before the walk.
    if _converted(bound["G"]):
        return None
    return "networkx is faster than converting this graph, of which no conversion is cached"


def _converted_either_way(bound):
    """None where the graph is converted to this backend whether or not this call is served.

    NetworkX's own `bfs_predecessors` walks with the dispatched `bfs_edges`, which this backend
    serves wherever it is in `bfs_edges`'s priority. Elsewhere NetworkX's walk costs less than
    converting the graph, but for a conversion already cached.
    """
    import networkx as nx

    priority = nx.config.backend_priority
    if "graphblas" in priority.get("bfs_edges", priority.algos):
        return None
    return _with_a_conversion(bound)


@cache
def _networkx_deprecates_bfs_predecessors():
    import networkx as nx

    return tuple(int(part) for part in nx.__version__.split(".")[:2]) >= (3, 7)


@can_run(_without_sort_neighbors)
@should_run(_converted_either_way)
def bfs_predecessors(G, source, depth_limit=None, sort_neighbors=None):
    """The parents in `bfs_edges`'s tree, which may differ from NetworkX's."""
    if _networkx_deprecates_bfs_predecessors():
        # NetworkX's own message, raised where its generator raises it.
        warnings.warn(
            (
                "\n\nbfs_predecessors is deprecated and will be removed in NetworkX 3.9\n"
                "Use ``(t, s) for (s, t) in bfs_edges`` instead"
            ),
            category=DeprecationWarning,
            stacklevel=2,
        )
    if (reason := _without_sort_neighbors({"sort_neighbors": sort_neighbors})) is not None:
        raise NotImplementedError(reason)
    G = to_graph(G)
    _check_source(G, source)
    yield from algorithms.bfs_predecessors(G, source, depth_limit=depth_limit)


def _tree_left_to_networkx(bound):
    # NetworkX's own `bfs_tree` builds the same DiGraph from the dispatched `bfs_edges`, which
    # this backend serves wherever it is in that priority, so serving it here gains little; and
    # with a conversion cached, building NetworkX's DiGraph costs what it costs NetworkX, so the
    # gain is small against this backend's cost per level on a deep graph.
    return (
        "networkx builds the same tree from the bfs_edges its priority names, and a deep "
        "graph's walk costs more here"
    )


@can_run(_without_sort_neighbors)
@should_run(_tree_left_to_networkx)
def bfs_tree(G, source, reverse=False, depth_limit=None, sort_neighbors=None):
    """`bfs_edges`'s tree, which may differ from NetworkX's.

    This backend's DiGraph for this backend's graph; for a NetworkX graph, NetworkX's DiGraph,
    built as NetworkX builds it, so a NetworkX caller gets the graph it would have.
    """
    if (reason := _without_sort_neighbors({"sort_neighbors": sort_neighbors})) is not None:
        raise NotImplementedError(reason)
    if source is None:
        # NetworkX adds the source to the tree before it walks.
        raise ValueError("None cannot be a node")
    import networkx as nx

    # A NetworkX graph, or this backend's conversion of one
    of_networkx = isinstance(G, nx.Graph) or source_of(G) is not None
    G = to_graph(G)
    _check_source(G, source)
    if not of_networkx:
        return algorithms.bfs_tree(G, source, reverse=reverse, depth_limit=depth_limit)
    T = nx.DiGraph()
    T.add_node(source)
    T.add_edges_from(algorithms.bfs_edges(G, source, reverse=reverse, depth_limit=depth_limit))
    return T


def _has(key_to_id, node):
    try:
        return node in key_to_id
    except TypeError:
        return False


def _left_to_networkx(bound):
    # Converting the graph costs more than NetworkX's whole walk, and with a conversion cached
    # a caller that reads a few edges from each of many sources, as NetworkX's `girth` does,
    # pays this backend's cost of starting a walk each time.
    return (
        "networkx is faster: converting the graph costs more than its walk, and its girth "
        "reads a few edges from every node"
    )


@should_run(_left_to_networkx)
def bfs_labeled_edges(G, sources):
    """NetworkX's labeled edges, in a breadth-first order of this backend's own.

    The tree is `bfs_edges`'s, so which edges are "tree" and which "forward" may differ from
    NetworkX's, as may the direction of an undirected "level" edge. Errors come where NetworkX
    raises them: when the first edge is asked for, or for a source that is not a node, after
    the edges of the sources before it.
    """
    G = to_graph(G)
    key_to_id = G._key_to_id
    if _has(key_to_id, sources):
        sources = [sources]
    sources = list(dict.fromkeys(sources))
    absent = next((i for i, node in enumerate(sources) if node not in key_to_id), None)
    if absent is not None:
        # NetworkX walks the sources first, in order, and raises KeyError, from its adjacency,
        # at the first that is not a node, having yielded the edges of those before it, which
        # are the first of the walk's parts.
        missing = sources[absent]
        sources = [node for node in sources if node in key_to_id]
    if sources and absent != 0:
        source_ids = np.fromiter(map(key_to_id.__getitem__, sources), np.int64, len(sources))
        parts = algorithms.bfs_labeled_edges(G, source_ids)
        keys, _places = G._cacheit("keys_by_id", _keys_by_id, G)
        # The sources' edges, NetworkX's tails as given
        tails, heads, labels = next(parts)
        if absent is not None:
            parts, keep = (), np.isin(tails, source_ids[:absent])
            tails, heads, labels = tails[keep], heads[keep], labels[keep]
        given = dict(zip(source_ids.tolist(), sources, strict=True))
        yield from zip(
            map(given.__getitem__, tails.tolist()),
            keys[heads].tolist(),
            _LABELS[labels].tolist(),
            strict=True,
        )
        for tails, heads, labels in parts:
            yield from zip(
                keys[tails].tolist(), keys[heads].tolist(), _LABELS[labels].tolist(), strict=True
            )
    if absent is not None:
        raise KeyError(missing)


def bfs_layers(G, sources):
    G = to_graph(G)
    try:
        for layer in algorithms.bfs_layers(G, sources):
            yield G.vector_to_list(layer)
    except KeyError as e:
        raise NetworkXError(f"The node {e.args[0]} is not in the graph.") from e


def descendants_at_distance(G, source, distance):
    G = to_graph(G)
    if not _has(G._key_to_id, source):
        # NetworkX's `source not in G`, which is False for an unhashable source too
        raise NetworkXError(f"The node {source} is not in the graph.")
    v = algorithms.descendants_at_distance(G, source, distance)
    return G.vector_to_nodeset(v)
