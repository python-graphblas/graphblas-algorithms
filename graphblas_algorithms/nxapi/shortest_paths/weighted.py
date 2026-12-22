from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.shortest_paths.weighted import without_nan_and_inf
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.utils import normalize_chunksize

from .._utils import one_search, partition, should_run
from ..exception import NetworkXNoPath, NetworkXUnbounded, NodeNotFound

__all__ = [
    "all_pairs_bellman_ford_path_length",
    "all_pairs_dijkstra_path_length",
    "bellman_ford_path",
    "bellman_ford_path_length",
    "dijkstra_path_length",
    "multi_source_dijkstra_path_length",
    "negative_edge_cycle",
    "single_source_bellman_ford_path_length",
    "single_source_dijkstra_path_length",
]


# What NetworkX's Dijkstra raises where it finds a negative cycle
_CONTRADICTORY = ("Contradictory paths found:", "negative weights?")


def _all_pairs(G, chunksize, cutoff=None):
    # Larger chunksize offers more parallelism, but uses more memory.
    # Chunksize indicates for how many source nodes to compute at one time.
    # The default is to choose the number of rows so the result, if dense,
    # will be about 10MB.
    chunksize = normalize_chunksize(chunksize, len(G) * G._A.dtype.np_type.itemsize, len(G))
    if chunksize is None:
        # All at once
        D = algorithms.bellman_ford_path_lengths(G, cutoff=cutoff)
        yield from G.matrix_to_nodenodemap(D).items()
    elif chunksize < 2:
        for source in G:
            d = algorithms.single_source_bellman_ford_path_length(G, source, cutoff=cutoff)
            yield (source, G.vector_to_nodemap(d))
    else:
        for cur_nodes in partition(chunksize, list(G)):
            D = algorithms.bellman_ford_path_lengths(G, cur_nodes, cutoff=cutoff)
            for i, source in enumerate(cur_nodes):
                d = D[i, :].new(name=f"all_pairs_path_length_{i}")
                yield (source, G.vector_to_nodemap(d))


def all_pairs_bellman_ford_path_length(G, weight="weight", *, chunksize="10 MiB"):
    G = without_nan_and_inf(to_graph(G, weight=weight))
    try:
        yield from _all_pairs(G, chunksize)
    except algorithms.exceptions.Unbounded as e:
        raise NetworkXUnbounded(*e.args) from e


def all_pairs_dijkstra_path_length(G, cutoff=None, weight="weight", *, chunksize="10 MiB"):
    G = to_graph(G, weight=weight)
    try:
        yield from _all_pairs(G, chunksize, cutoff)
    except algorithms.exceptions.Unbounded as e:
        raise ValueError(*_CONTRADICTORY) from e


@should_run(one_search)
def multi_source_dijkstra_path_length(G, sources, cutoff=None, weight="weight"):
    G = to_graph(G, weight=weight)
    if not sources:
        raise ValueError("sources must not be empty")
    sources = list(sources)
    for source in sources:
        if source not in G:
            raise NodeNotFound(f"Node {source} not found in graph")
    try:
        d = algorithms.multi_source_bellman_ford_path_length(G, sources, cutoff=cutoff)
    except algorithms.exceptions.Unbounded as e:
        raise ValueError(*_CONTRADICTORY) from e
    return G.vector_to_nodemap(d)


@should_run(one_search)
def single_source_dijkstra_path_length(G, source, cutoff=None, weight="weight"):
    G = to_graph(G, weight=weight)
    return multi_source_dijkstra_path_length(G, [source], cutoff=cutoff, weight=weight)


@should_run(one_search)
def dijkstra_path_length(G, source, target, weight="weight"):
    G = to_graph(G, weight=weight)
    if source not in G:
        raise NodeNotFound(f"Node {source} not found in graph")
    if source == target:
        return 0
    if target not in G:
        raise NetworkXNoPath(f"Node {target} not reachable from {source}")
    try:
        return algorithms.bellman_ford_path_length(G, source, target)
    except algorithms.exceptions.NoPath as e:
        raise NetworkXNoPath(f"Node {target} not reachable from {source}") from e
    except algorithms.exceptions.Unbounded as e:
        raise ValueError(*_CONTRADICTORY) from e


def _check_source(G, source):
    # The messages here are NetworkX's, which differ from name to name.
    if source not in G:
        raise NodeNotFound(f"Source {source} not in G")


def single_source_bellman_ford_path_length(G, source, weight="weight"):
    # TODO: what if weight is a function?
    G = without_nan_and_inf(to_graph(G, weight=weight))
    _check_source(G, source)
    try:
        d = algorithms.single_source_bellman_ford_path_length(G, source)
    except algorithms.exceptions.Unbounded as e:
        raise NetworkXUnbounded(*e.args) from e
    return G.vector_to_nodemap(d)


def bellman_ford_path(G, source, target, weight="weight"):
    # TODO: what if weight is a function?
    G = without_nan_and_inf(to_graph(G, weight=weight))
    if source == target:
        if source not in G:
            raise NodeNotFound(f"Node {source} is not found in the graph")
        return [source]
    _check_source(G, source)
    try:
        if target not in G:
            # NetworkX walks before it looks for the target: a negative cycle on the walk wins.
            algorithms.single_source_bellman_ford_path_length(G, source)
            raise NetworkXNoPath(f"Target {target} cannot be reached from given sources")
        return algorithms.bellman_ford_path(G, source, target)
    except algorithms.exceptions.Unbounded as e:
        raise NetworkXUnbounded(*e.args) from e
    except algorithms.exceptions.NoPath as e:
        raise NetworkXNoPath(*e.args) from e


def bellman_ford_path_length(G, source, target, weight="weight"):
    G = without_nan_and_inf(to_graph(G, weight=weight))
    if source == target:
        if source not in G:
            raise NodeNotFound(f"Node {source} not found in graph")
        return 0
    _check_source(G, source)
    try:
        if target not in G:
            # NetworkX walks before it looks for the target: a negative cycle on the walk wins.
            algorithms.single_source_bellman_ford_path_length(G, source)
            raise NetworkXNoPath(f"node {target} not reachable from {source}")
        return algorithms.bellman_ford_path_length(G, source, target)
    except algorithms.exceptions.Unbounded as e:
        raise NetworkXUnbounded(*e.args) from e
    except algorithms.exceptions.NoPath as e:
        raise NetworkXNoPath(*e.args) from e


def negative_edge_cycle(G, weight="weight", heuristic=True):
    # TODO: what if weight is a function?
    # TODO: use a heuristic to try to stop early
    G = without_nan_and_inf(to_graph(G, weight=weight))
    return algorithms.negative_edge_cycle(G)
