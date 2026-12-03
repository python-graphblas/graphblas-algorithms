import numpy as np

from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.components._labels import _keys_by_id
from graphblas_algorithms.algorithms.shortest_paths.weighted import _length_dtype
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import can_run, normalize_chunksize, partition, should_run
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


_CUTOFF_TYPES = (int, float, np.integer, np.float64)


def _dijkstra_rule(name):
    """The `can_run` rule of the Dijkstra length name `name`."""

    def rule(bound):
        G = bound["G"]
        cutoff = bound.get("cutoff")
        if cutoff is not None and (
            not isinstance(cutoff, _CUTOFF_TYPES)
            or (isinstance(cutoff, (int, np.integer)) and abs(int(cutoff)) >= 2**53)
        ):
            # NetworkX compares each length with `cutoff` as Python does, which for other
            # types, or integers beyond float precision, need not be as a matrix compares.
            kind = type(cutoff).__name__
            return f"{name} compares lengths with a cutoff of {kind} as networkx does"
        if "target" in bound:
            try:
                hash(bound["target"])
            except TypeError:
                # NetworkX compares each node it reaches with the target, and then looks it up.
                return f"{name} meets a target that is not hashable as networkx does"
        if not hasattr(G, "_adj"):
            return None  # this backend's graph
        import networkx as nx

        if getattr(type(G), "adjacency", None) is not nx.Graph.adjacency:
            # NetworkX's Dijkstra walks `G._adj`, and a conversion reads the adjacency this
            # class reports instead, as `_AntiGraph`'s complement.
            return f"{name} walks `G._adj`, which this graph does not report as its adjacency"
        return None

    return rule


def _negative_or_nan(G):
    A = G._A
    return bool(G.get_property("has_negative_edges+")) or bool(
        A.dtype.np_type.kind == "f" and np.isnan(A.to_coo(rows=False, columns=False)[2]).any()
    )


def _check_walk(G, name):
    """Raise where NetworkX's Dijkstra on `G` gives what its walk meets, not the least lengths.

    That is which nodes a NaN length hides, which lengths a negative weight changes, and where
    it raises "Contradictory paths"; NetworkX answers these. Integer weights whose sums could
    reach 2**63 raise OverflowError. The check is kept with `G`, since NetworkX's own loops,
    such as its `all_pairs_dijkstra_path_length`, ask for one source at a time.
    """
    if G._cacheit("negative_or_nan", _negative_or_nan, G):
        raise NotImplementedError(f"{name} with a negative or NaN weight is left to networkx")
    _length_dtype(G, G.get_property("offdiag"))


@can_run(_dijkstra_rule("all_pairs_dijkstra_path_length"))
def all_pairs_dijkstra_path_length(G, cutoff=None, weight="weight"):
    G = to_graph(G, weight=weight)
    # Checked now, when called, rather than at the first item: an error raised then reaches
    # the caller after NetworkX's dispatcher has returned.
    _check_walk(G, "all_pairs_dijkstra_path_length")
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


def _lengths_from(G, sources, d):
    """`d`, the lengths from `sources`, as a dict of NetworkX's keys and order up to ties.

    Each source comes first, as given, at the integer 0, and then the other nodes by increasing
    length, equal lengths in id order.
    """
    ids, lengths = d.to_coo()
    is_source = np.zeros(len(G), bool)
    is_source[G.list_to_ids(sources)] = True
    others = ~is_source[ids]
    order = np.argsort(lengths[others], kind="stable")
    keys, _ = G._cacheit("keys_by_id", _keys_by_id, G)
    rv = dict.fromkeys(sources, 0)
    rv.update(zip(keys[ids[others][order]].tolist(), lengths[others][order].tolist(), strict=True))
    return rv


def _one_walk(bound):
    # NetworkX's Dijkstra from one source, or from several at once, reads each edge about once,
    # as converting the graph does. Measured with the conversion counted, NetworkX was the
    # faster on graphs of 1e5 edges, and of 1e6 but for random float weights on a random graph.
    # With the conversion cached the backend was faster on random graphs and slower on grids,
    # where it takes a round per edge of the longest path.
    return "networkx walks from a few sources sooner than this backend converts the graph"


def _multi_source(G, sources, cutoff, name):
    # NetworkX's checks, in its order; a generator is spent by the second and gives {}.
    if not sources:
        raise ValueError("sources must not be empty")
    for s in sources:
        if s not in G:
            raise NodeNotFound(f"Node {s} not found in graph")
    _check_walk(G, name)
    sources = list(sources)
    d = algorithms.multi_source_dijkstra_path_length(G, sources, cutoff=cutoff)
    return _lengths_from(G, sources, d)


@can_run(_dijkstra_rule("multi_source_dijkstra_path_length"))
@should_run(_one_walk)
def multi_source_dijkstra_path_length(G, sources, cutoff=None, weight="weight"):
    G = to_graph(G, weight=weight)
    return _multi_source(G, sources, cutoff, "multi_source_dijkstra_path_length")


@can_run(_dijkstra_rule("single_source_dijkstra_path_length"))
@should_run(_one_walk)
def single_source_dijkstra_path_length(G, source, cutoff=None, weight="weight"):
    G = to_graph(G, weight=weight)
    # NetworkX passes `{source}`, whose TypeError an unhashable source raises here too.
    return _multi_source(G, {source}, cutoff, "single_source_dijkstra_path_length")


@can_run(_dijkstra_rule("dijkstra_path_length"))
@should_run(_one_walk)
def dijkstra_path_length(G, source, target, weight="weight"):
    G = to_graph(G, weight=weight)
    if source not in G:
        raise NodeNotFound(f"Node {source} not found in graph")
    if source == target:
        return 0
    _check_walk(G, "dijkstra_path_length")
    if target not in G:
        raise NetworkXNoPath(f"Node {target} not reachable from {source}")
    try:
        return algorithms.dijkstra_path_length(G, source, target)
    except algorithms.exceptions.NoPath as e:
        raise NetworkXNoPath(f"Node {target} not reachable from {source}") from e
