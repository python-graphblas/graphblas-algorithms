from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import can_run, normalize_chunksize, partition
from ..exception import NetworkXNoPath, NetworkXUnbounded, NodeNotFound

__all__ = [
    "all_pairs_bellman_ford_path_length",
    "bellman_ford_path",
    "bellman_ford_path_length",
    "negative_edge_cycle",
    "single_source_bellman_ford_path_length",
]


def all_pairs_bellman_ford_path_length(G, weight="weight", *, chunksize="10 MiB"):
    # Larger chunksize offers more parallelism, but uses more memory.
    # Chunksize indicates for how many source nodes to compute at one time.
    # The default is to choose the number of rows so the result, if dense,
    # will be about 10MB.
    G = to_graph(G, weight=weight)
    chunksize = normalize_chunksize(chunksize, len(G) * G._A.dtype.np_type.itemsize, len(G))
    if chunksize is None:
        # All at once
        try:
            D = algorithms.bellman_ford_path_lengths(G)
        except algorithms.exceptions.Unbounded as e:
            raise NetworkXUnbounded(*e.args) from e
        yield from G.matrix_to_nodenodemap(D).items()
    elif chunksize < 2:
        for source in G:
            try:
                d = algorithms.single_source_bellman_ford_path_length(G, source)
            except algorithms.exceptions.Unbounded as e:
                raise NetworkXUnbounded(*e.args) from e
            yield (source, G.vector_to_nodemap(d))
    else:
        for cur_nodes in partition(chunksize, list(G)):
            try:
                D = algorithms.bellman_ford_path_lengths(G, cur_nodes)
            except algorithms.exceptions.Unbounded as e:
                raise NetworkXUnbounded(*e.args) from e
            for i, source in enumerate(cur_nodes):
                d = D[i, :].new(name=f"all_pairs_bellman_ford_path_length_{i}")
                yield (source, G.vector_to_nodemap(d))


def _check_source(G, source):
    # The messages here are NetworkX's, which differ from name to name.
    if source not in G:
        raise NodeNotFound(f"Source {source} not in G")


def single_source_bellman_ford_path_length(G, source, weight="weight"):
    # TODO: what if weight is a function?
    G = to_graph(G, weight=weight)
    _check_source(G, source)
    try:
        d = algorithms.single_source_bellman_ford_path_length(G, source)
    except algorithms.exceptions.Unbounded as e:
        raise NetworkXUnbounded(*e.args) from e
    return G.vector_to_nodemap(d)


def bellman_ford_path(G, source, target, weight="weight"):
    # TODO: what if weight is a function?
    G = to_graph(G, weight=weight)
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
    G = to_graph(G, weight=weight)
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


def _not_frozen(bound):
    """Decline a frozen graph or view that has an edge.

    NetworkX joins a new node to every node for the while it walks, then removes it, so on a
    frozen graph it raises NetworkXError ("Frozen graph can't be modified"). An edgeless one it
    answers False first, without the new node.
    """
    G = bound["G"]
    if getattr(G, "frozen", False) and G.number_of_edges():
        return (
            "negative_edge_cycle adds a node to its graph for a while, which a frozen graph "
            "or view refuses; networkx serves it"
        )
    return None


@can_run(_not_frozen)
def negative_edge_cycle(G, weight="weight", heuristic=True):
    # TODO: what if weight is a function?
    # TODO: use a heuristic to try to stop early
    G = to_graph(G, weight=weight)
    return algorithms.negative_edge_cycle(G)
