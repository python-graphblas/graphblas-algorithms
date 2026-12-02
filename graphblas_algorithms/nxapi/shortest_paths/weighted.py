import numpy as np

from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.shortest_paths.weighted import _length_dtype
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import can_run, normalize_chunksize, partition
from ..exception import NetworkXNoPath, NetworkXUnbounded, NodeNotFound

__all__ = [
    "all_pairs_bellman_ford_path_length",
    "all_pairs_dijkstra_path_length",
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


def negative_edge_cycle(G, weight="weight", heuristic=True):
    # TODO: what if weight is a function?
    # TODO: use a heuristic to try to stop early
    G = to_graph(G, weight=weight)
    return algorithms.negative_edge_cycle(G)


_NAME = "all_pairs_dijkstra_path_length"
_CUTOFF_TYPES = (int, float, np.integer, np.float64)


def _dijkstra_can_run(bound):
    G = bound["G"]
    cutoff = bound["cutoff"]
    if cutoff is not None and (
        not isinstance(cutoff, _CUTOFF_TYPES)
        or (isinstance(cutoff, (int, np.integer)) and abs(int(cutoff)) >= 2**53)
    ):
        # NetworkX compares each length with `cutoff` as Python does, which for other types,
        # or integers beyond float precision, need not be as a matrix of lengths compares.
        return f"{_NAME} compares lengths with a cutoff of {type(cutoff).__name__} as networkx does"
    if not hasattr(G, "_adj"):
        return None  # this backend's graph
    import networkx as nx

    if getattr(type(G), "adjacency", None) is not nx.Graph.adjacency:
        # NetworkX's Dijkstra walks `G._adj`, and a conversion reads the adjacency this class
        # reports instead, as `_AntiGraph`'s complement.
        return f"{_NAME} walks `G._adj`, which this graph does not report as its adjacency"
    return None


@can_run(_dijkstra_can_run)
def all_pairs_dijkstra_path_length(G, cutoff=None, weight="weight"):
    G = to_graph(G, weight=weight)
    A = G._A
    if G.get_property("has_negative_edges+") or (
        A.dtype.np_type.kind == "f" and np.isnan(A.to_coo(rows=False, columns=False)[2]).any()
    ):
        # NetworkX's Dijkstra gives what its walk meets: which nodes a NaN length hides, which
        # lengths a negative weight changes, and the item that raises "Contradictory paths".
        raise NotImplementedError(f"{_NAME} with a negative or NaN weight is left to networkx")
    # Bound integer sums now, when called, rather than at the first item: an error raised
    # then reaches the caller after NetworkX's dispatcher has returned.
    _length_dtype(G, G.get_property("offdiag"))
    return _all_pairs_dijkstra_path_length(G, cutoff)


def _all_pairs_dijkstra_path_length(G, cutoff):
    nodes = list(G)
    id_to_key = G.id_to_key
    keys = [id_to_key[i] for i in range(len(G))]
    identity = all(key == i and type(key) is int for i, key in enumerate(keys))
    for src, ids, lengths in algorithms.dijkstra_path_lengths(G, nodes, cutoff=cutoff):
        if not identity:
            ids = map(keys.__getitem__, ids)
        yield keys[src], dict(zip(ids, lengths, strict=True))
