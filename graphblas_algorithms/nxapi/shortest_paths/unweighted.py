from math import isnan

import numpy as np

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import all_pairs_lengths, few_nodes, few_steps, not_one_pair, should_run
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


def _last_level(cutoff):
    # NetworkX takes another step while the last is below `cutoff`, so 1.5 allows 2
    return None if cutoff is None else np.ceil(cutoff)


@should_run(few_steps("cutoff"))
def single_source_shortest_path_length(G, source, cutoff=None):
    G = to_graph(G)
    if source not in G:
        raise NodeNotFound(f"Source {source} is not in G")
    v = algorithms.distance_from(G, [source], weighted=False, cutoff=_last_level(cutoff))
    return G.vector_to_nodemap(v)


@should_run(few_nodes)
def single_target_shortest_path_length(G, target, cutoff=None):
    G = to_graph(G)
    if target not in G:
        raise NodeNotFound(f"Target {target} is not in G")
    v = algorithms.distance_to(G, [target], weighted=False, cutoff=_last_level(cutoff))
    return G.vector_to_nodemap(v)


def all_pairs_shortest_path_length(G, cutoff=None, *, chunksize="10 MiB"):
    options = {"weighted": False, "cutoff": _last_level(cutoff)}
    yield from all_pairs_lengths(to_graph(G), chunksize, **options)


@should_run(few_nodes)
def single_source_shortest_path(G, source, cutoff=None):
    G = to_graph(G)
    if source not in G:
        raise NodeNotFound(f"Source {source} not in G")
    return algorithms.single_source_shortest_path(G, source, cutoff=cutoff)


@should_run(few_nodes)
def single_target_shortest_path(G, target, cutoff=None):
    G = to_graph(G)
    if target not in G:
        raise NodeNotFound(f"Target {target} not in G")
    return algorithms.single_target_shortest_path(G, target, cutoff=cutoff)


def all_pairs_shortest_path(G, cutoff=None):
    yield from algorithms.all_pairs_shortest_path(to_graph(G), cutoff=cutoff)


def _check_ends(G, source, target):
    for kind, node in (("Source", source), ("Target", target)):
        if node not in G:
            raise NodeNotFound(f"{kind} {node} is not in G")


@should_run(not_one_pair)
def bidirectional_shortest_path(G, source, target):
    G = to_graph(G)
    _check_ends(G, source, target)
    try:
        return algorithms.shortest_path(G, source, target, weighted=False)
    except algorithms.exceptions.NoPath as e:
        raise NetworkXNoPath(*e.args) from e


@should_run(few_nodes)
def predecessor(G, source, target=None, cutoff=None, return_seen=None):
    G = to_graph(G)
    if source not in G:
        raise NodeNotFound(f"Source {source} not in G")
    # NetworkX compares `cutoff` after each level: 0 and NaN set no limit, and any other takes one
    cutoff = max(cutoff, 1) if cutoff and not isnan(cutoff) else None
    pred, level = algorithms.predecessor(G, source, cutoff=cutoff)
    if target is not None:
        pred, level = pred.get(target, []), level.get(target, -1)
    return (pred, level) if return_seen else pred
