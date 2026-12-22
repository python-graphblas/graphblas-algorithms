from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.shortest_paths.weighted import without_nan_and_inf
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.utils import normalize_chunksize

from .._utils import not_one_pair, partition, should_run
from ..exception import NetworkXNoPath, NetworkXUnbounded, NodeNotFound

__all__ = [
    "all_pairs_bellman_ford_path",
    "all_pairs_bellman_ford_path_length",
    "all_pairs_dijkstra",
    "all_pairs_dijkstra_path",
    "all_pairs_dijkstra_path_length",
    "bellman_ford_path",
    "bellman_ford_path_length",
    "bellman_ford_predecessor_and_distance",
    "bidirectional_dijkstra",
    "dijkstra_path",
    "dijkstra_path_length",
    "dijkstra_predecessor_and_distance",
    "johnson",
    "multi_source_dijkstra",
    "multi_source_dijkstra_path",
    "multi_source_dijkstra_path_length",
    "negative_edge_cycle",
    "single_source_bellman_ford",
    "single_source_bellman_ford_path",
    "single_source_bellman_ford_path_length",
    "single_source_dijkstra",
    "single_source_dijkstra_path",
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


def _check_sources(G, sources):
    if not sources:
        raise ValueError("sources must not be empty")
    sources = list(sources)
    for source in sources:
        if source not in G:
            raise NodeNotFound(f"Node {source} not found in graph")
    return sources


def multi_source_dijkstra(G, sources, target=None, cutoff=None, weight="weight"):
    G = to_graph(G, weight=weight)
    sources = _check_sources(G, sources)
    if target in sources:
        return 0, [target]
    try:
        if target is None:
            lengths, paths = algorithms.lengths_and_paths(G, sources, cutoff=cutoff)
            return G.vector_to_nodemap(lengths), paths
        if target in G:
            return algorithms.length_and_path(G, sources, target, cutoff=cutoff)
    except algorithms.exceptions.NoPath as e:
        raise NetworkXNoPath(f"No path to {target}.") from e
    except algorithms.exceptions.Unbounded as e:
        raise ValueError(*_CONTRADICTORY) from e
    raise NetworkXNoPath(f"No path to {target}.")


def multi_source_dijkstra_path(G, sources, cutoff=None, weight="weight"):
    G = to_graph(G, weight=weight)
    return multi_source_dijkstra(G, sources, cutoff=cutoff, weight=weight)[1]


def single_source_dijkstra(G, source, target=None, cutoff=None, weight="weight"):
    G = to_graph(G, weight=weight)
    return multi_source_dijkstra(G, [source], target, cutoff, weight)


def single_source_dijkstra_path(G, source, cutoff=None, weight="weight"):
    G = to_graph(G, weight=weight)
    return single_source_dijkstra(G, source, cutoff=cutoff, weight=weight)[1]


def dijkstra_path(G, source, target, weight="weight"):
    G = to_graph(G, weight=weight)
    return single_source_dijkstra(G, source, target, weight=weight)[1]


@should_run(not_one_pair)
def bidirectional_dijkstra(G, source, target, weight="weight"):
    G = to_graph(G, weight=weight)
    for kind, node in (("Source", source), ("Target", target)):
        if node not in G:
            raise NodeNotFound(f"{kind} {node} is not in G")
    if source == target:
        return 0, [source]
    try:
        return algorithms.length_and_path(G, [source], target)
    except algorithms.exceptions.NoPath as e:
        raise NetworkXNoPath(f"No path between {source} and {target}.") from e
    except algorithms.exceptions.Unbounded as e:
        raise ValueError("Contradictory paths found: negative weights?") from e


def dijkstra_predecessor_and_distance(G, source, cutoff=None, weight="weight"):
    G = to_graph(G, weight=weight)
    if source not in G:
        raise NodeNotFound(f"Node {source} is not found in the graph")
    try:
        return algorithms.predecessor_and_length(G, source, cutoff=cutoff)
    except algorithms.exceptions.Unbounded as e:
        raise ValueError(*_CONTRADICTORY) from e


def all_pairs_dijkstra(G, cutoff=None, weight="weight"):
    G = to_graph(G, weight=weight)
    try:
        found = algorithms.all_pairs_lengths_and_paths(G, cutoff=cutoff)
        for source, (lengths, paths) in found:
            yield source, (G.vector_to_nodemap(lengths), paths)
    except algorithms.exceptions.Unbounded as e:
        raise ValueError(*_CONTRADICTORY) from e


def all_pairs_dijkstra_path(G, cutoff=None, weight="weight"):
    G = to_graph(G, weight=weight)
    for source, (_, paths) in all_pairs_dijkstra(G, cutoff, weight):
        yield source, paths


def multi_source_dijkstra_path_length(G, sources, cutoff=None, weight="weight"):
    G = to_graph(G, weight=weight)
    sources = _check_sources(G, sources)
    try:
        d = algorithms.multi_source_bellman_ford_path_length(G, sources, cutoff=cutoff)
    except algorithms.exceptions.Unbounded as e:
        raise ValueError(*_CONTRADICTORY) from e
    return G.vector_to_nodemap(d)


def single_source_dijkstra_path_length(G, source, cutoff=None, weight="weight"):
    G = to_graph(G, weight=weight)
    return multi_source_dijkstra_path_length(G, [source], cutoff=cutoff, weight=weight)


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


def single_source_bellman_ford(G, source, target=None, weight="weight"):
    G = without_nan_and_inf(to_graph(G, weight=weight))
    if source == target:
        if source not in G:
            raise NodeNotFound(f"Node {source} is not found in the graph")
        return 0, [source]
    _check_source(G, source)
    try:
        if target is None:
            lengths, paths = algorithms.lengths_and_paths(G, [source])
            return G.vector_to_nodemap(lengths), paths
        if target not in G:
            # NetworkX walks before it looks for the target: a negative cycle on the walk wins.
            algorithms.single_source_bellman_ford_path_length(G, source)
            raise NetworkXNoPath(f"Target {target} cannot be reached from given sources")
        return algorithms.length_and_path(G, [source], target)
    except algorithms.exceptions.Unbounded as e:
        raise NetworkXUnbounded(*e.args) from e
    except algorithms.exceptions.NoPath as e:
        raise NetworkXNoPath(*e.args) from e


def bellman_ford_predecessor_and_distance(G, source, target=None, weight="weight", heuristic=False):
    # In NetworkX, `target` changes nothing and `heuristic` only how soon a negative cycle is seen
    G = without_nan_and_inf(to_graph(G, weight=weight))
    if source not in G:
        raise NodeNotFound(f"Node {source} is not found in the graph")
    if G.get_property("has_negative_diagonal"):
        raise NetworkXUnbounded("Negative cycle detected.")  # also where `source` does not reach it
    try:
        return algorithms.predecessor_and_length(G, source)
    except algorithms.exceptions.Unbounded as e:
        raise NetworkXUnbounded(*e.args) from e


def single_source_bellman_ford_path(G, source, weight="weight"):
    G = to_graph(G, weight=weight)
    return single_source_bellman_ford(G, source, weight=weight)[1]


def all_pairs_bellman_ford_path(G, weight="weight"):
    G = without_nan_and_inf(to_graph(G, weight=weight))
    yield from _all_pairs_paths(G)


def johnson(G, weight="weight"):
    return dict(_all_pairs_paths(to_graph(G, weight=weight)))


def _all_pairs_paths(G):
    try:
        for source, (_, paths) in algorithms.all_pairs_lengths_and_paths(G):
            yield source, paths
    except algorithms.exceptions.Unbounded as e:
        raise NetworkXUnbounded(*e.args) from e


def bellman_ford_path(G, source, target, weight="weight"):
    # TODO: what if weight is a function?
    G = without_nan_and_inf(to_graph(G, weight=weight))
    if source == target or source not in G or target not in G:
        return single_source_bellman_ford(G, source, target, weight)[1]
    try:
        return algorithms.bellman_ford_path(G, source, target)
    except algorithms.exceptions.Unbounded as e:
        raise NetworkXUnbounded(*e.args) from e
    except algorithms.exceptions.NoPath as e:
        raise NetworkXNoPath(f"Target {target} cannot be reached from given sources") from e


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
