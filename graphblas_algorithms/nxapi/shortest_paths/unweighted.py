from math import ceil

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import normalize_chunksize, partition
from ..exception import NodeNotFound

__all__ = [
    "all_pairs_shortest_path",
    "all_pairs_shortest_path_length",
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


def _levels_below(cutoff, n):
    """The levels NetworkX's walk takes below its start, which it widens while `cutoff > level`.

    None for every level. The first comparison is NetworkX's, so a cutoff it cannot compare
    raises its TypeError.
    """
    if cutoff is None:
        return None
    if not cutoff > 0:
        return 0
    if cutoff >= n:
        return None
    return ceil(cutoff)


def _levels_through(cutoff, n):
    """The levels `predecessor` walks: it stops after the first level `L` with `cutoff <= L`.

    A falsy cutoff sets no bound (None). NetworkX compares after its first level, so a cutoff it
    cannot compare raises its TypeError here, and a cutoff below 1 still walks one level.
    """
    if not cutoff:
        return None
    if cutoff <= 1:
        return 1
    if not cutoff < n:  # NaN never stops the walk
        return None
    return ceil(cutoff)


def single_source_shortest_path(G, source, cutoff=None):
    """One shortest path to each node, which may differ from NetworkX's (see the notes)."""
    G = to_graph(G)
    if source not in G:
        raise NodeNotFound(f"Source {source} not in G")
    depth = _levels_below(cutoff, len(G))
    return algorithms.single_source_shortest_path(G, source, depth=depth)


def single_target_shortest_path(G, target, cutoff=None):
    """One shortest path from each node, which may differ from NetworkX's (see the notes)."""
    G = to_graph(G)
    if target not in G:
        raise NodeNotFound(f"Target {target} not in G")
    depth = _levels_below(cutoff, len(G))
    return algorithms.single_target_shortest_path(G, target, depth=depth)


def all_pairs_shortest_path(G, cutoff=None):
    """`single_source_shortest_path` from each node in turn, lazily, as NetworkX's generator."""
    G = to_graph(G)
    if len(G) == 0:
        return  # NetworkX reads `cutoff` per source, so a graph with none never does
    depth = _levels_below(cutoff, len(G))
    yield from algorithms.all_pairs_shortest_path(G, depth=depth)


def predecessor(G, source, target=None, cutoff=None, return_seen=None):
    """All of each node's predecessors, as NetworkX's, which may list them in another order."""
    G = to_graph(G)
    if source not in G:
        raise NodeNotFound(f"Source {source} not in G")
    depth = _levels_through(cutoff, len(G))
    if target is None:
        pred, seen = algorithms.predecessor(G, source, depth=depth)
        return (pred, seen) if return_seen else pred
    # NetworkX looks `target` up in a dict, which raises TypeError for an unhashable one.
    if target in G._key_to_id:
        preds, level = algorithms.predecessor(G, source, target, depth=depth)
    else:
        preds, level = [], -1
    return (preds, level) if return_seen else preds
