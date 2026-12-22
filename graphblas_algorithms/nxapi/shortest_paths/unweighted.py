from math import isnan

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.utils import normalize_chunksize

from .._utils import not_one_pair, partition, should_run
from ..exception import NetworkXNoPath, NodeNotFound

__all__ = [
    "all_pairs_shortest_path",
    "all_pairs_shortest_path_length",
    "bidirectional_shortest_path",
    "predecessor",
    "single_source_shortest_path",
    "single_source_shortest_path_length",
    "single_target_shortest_path",
    "single_target_shortest_path_length",
]


def single_source_shortest_path_length(G, source, cutoff=None):
    G = to_graph(G)
    if source not in G:
        raise NodeNotFound(f"Source {source} is not in G")
    v = algorithms.single_source_shortest_path_length(G, source, cutoff)
    return G.vector_to_nodemap(v)


def single_target_shortest_path_length(G, target, cutoff=None):
    G = to_graph(G)
    if target not in G:
        raise NodeNotFound(f"Target {target} is not in G")
    v = algorithms.single_target_shortest_path_length(G, target, cutoff)
    return G.vector_to_nodemap(v)


def all_pairs_shortest_path_length(G, cutoff=None, *, chunksize="10 MiB"):
    G = to_graph(G)
    chunksize = normalize_chunksize(chunksize, len(G) * G._A.dtype.np_type.itemsize, len(G))
    if chunksize is None:
        D = algorithms.all_pairs_shortest_path_length(G, cutoff)
        yield from G.matrix_to_nodenodemap(D).items()
    elif chunksize < 2:
        for source in G:
            d = algorithms.single_source_shortest_path_length(G, source, cutoff)
            yield (source, G.vector_to_nodemap(d))
    else:
        for cur_nodes in partition(chunksize, list(G)):
            D = algorithms.all_pairs_shortest_path_length(G, cutoff, nodes=cur_nodes)
            for i, source in enumerate(cur_nodes):
                d = D[i, :].new(name=f"all_pairs_shortest_path_length_{i}")
                yield (source, G.vector_to_nodemap(d))


def single_source_shortest_path(G, source, cutoff=None):
    G = to_graph(G)
    if source not in G:
        raise NodeNotFound(f"Source {source} not in G")
    return algorithms.single_source_shortest_path(G, source, cutoff)


def single_target_shortest_path(G, target, cutoff=None):
    G = to_graph(G)
    if target not in G:
        raise NodeNotFound(f"Target {target} not in G")
    return algorithms.single_target_shortest_path(G, target, cutoff)


def all_pairs_shortest_path(G, cutoff=None):
    yield from algorithms.all_pairs_shortest_path(to_graph(G), cutoff)


def _check_ends(G, source, target):
    for kind, node in (("Source", source), ("Target", target)):
        if node not in G:
            raise NodeNotFound(f"{kind} {node} is not in G")


@should_run(not_one_pair)
def bidirectional_shortest_path(G, source, target):
    G = to_graph(G)
    _check_ends(G, source, target)
    try:
        return algorithms.bidirectional_shortest_path(G, source, target)
    except algorithms.exceptions.NoPath as e:
        raise NetworkXNoPath(*e.args) from e


def predecessor(G, source, target=None, cutoff=None, return_seen=None):
    G = to_graph(G)
    if source not in G:
        raise NodeNotFound(f"Source {source} not in G")
    # NetworkX compares `cutoff` after each level: 0 and NaN set no limit, and any other takes one
    cutoff = max(cutoff, 1) if cutoff and not isnan(cutoff) else None
    pred, level = algorithms.predecessor(G, source, cutoff)
    if target is not None:
        pred, level = pred.get(target, []), level.get(target, -1)
    return (pred, level) if return_seen else pred
