import numpy as np
from graphblas import dtypes

from graphblas_algorithms.classes._values import check_fits, drop_unrequested_values

from .._bfs import walk, walk_each
from .._helpers import as_graph, check_real, node_id
from ..exceptions import NoPath
from ._distance_batches import lengths_between
from ._lengths import equal_weight, reverse, without_nan
from .unweighted import bidirectional_shortest_path
from .weighted import (
    _bellman_ford_path_length,
    _search_by_node,
    bellman_ford_path_lengths,
    length_and_path,
)

__all__ = [
    "distance_from",
    "distance_to",
    "distances",
    "shortest_path",
    "shortest_path_length",
]


def distance_from(G, sources, *, weighted=True, cutoff=None):
    """How far each node is from the nearest of `sources`.

    Parameters
    ----------
    G : Graph, DiGraph or Matrix
        Paths follow the direction of the edges.
    sources : list of labels or Vector
        For one node, give a list of one. A Vector stands for the nodes that have a value in it,
        whatever the value; only False leaves a node out.
    weighted : bool
        The weights are lengths; `weighted=False` counts edges. If a greater weight means a closer
        link, pass `G.with_matrix(1 / G.matrix)`, or `1 - abs(G.matrix)` for correlations.
    cutoff : number, optional
        Leave out the nodes that are farther than this.

    Returns
    -------
    Vector
        The distances by row number, 0 for a source, with no entry for a node that is not reached.
        `G.vector_to_dict` gives them by label. They are integers if `weighted` is False, the
        weights are integers or no edge joins two nodes, and FP64 otherwise.

    Raises
    ------
    Unbounded
        If the weights of a cycle that a source reaches add up to less than 0, so that there is no
        shortest path. A negative edge of an undirected graph is such a cycle, back and forth.
        Other negative weights are fine.
    OverflowError
        If integer weights are so large that a distance could reach 2**63.

    Notes
    -----
    An edge whose weight is NaN is not used. A path with an edge of inf is inf long, also if another
    is -inf. `nearest_source` also says which source is nearest.

    Examples
    --------
    How many minutes is each place from the nearer of two fire stations?

    >>> import graphblas_algorithms as ga
    >>> start, end = ["north", "home", "park", "lake"], ["home", "park", "lake", "south"]
    >>> roads = ga.Graph.from_edges(start, end, [4, 2, 3, 1])
    >>> roads.vector_to_dict(ga.distance_from(roads, ["north", "south"]))
    {'north': 0, 'home': 4, 'park': 4, 'lake': 1, 'south': 0}
    """
    return _distances(as_graph(G), sources, weighted, cutoff, "distance_from")


def distance_to(G, targets, *, weighted=True, cutoff=None):
    """How far it is from each node to the nearest of `targets`.

    This is `distance_from` with every edge turned round, and the arguments, the result and the
    errors are the same.

    The weights are lengths; `weighted=False` counts edges. If a greater weight means a closer link,
    pass `G.with_matrix(1 / G.matrix)`, or `1 - abs(G.matrix)` for correlations.
    """
    return _distances(reverse(as_graph(G)), targets, weighted, cutoff, "distance_to")


def _distances(G, sources, weighted, cutoff, name):
    ids = G.list_to_ids(sources)
    if weighted:
        check_real(G._A, "The edge weights")
        return _bellman_ford_path_length(G, ids, cutoff=cutoff, name=name)
    level, _ = walk(G, ids, max_level=_whole(cutoff))
    level.name = name
    return level


def _whole(cutoff):
    # A walk takes another step while it is below its limit, so 1.5 would allow 2
    return None if cutoff is None else np.floor(cutoff)


def distances(G, sources=None, targets=None, *, weighted=True, cutoff=None, dtype=None):
    """How far it is from each of `sources` to each of `targets`, or to every node.

    This is for small graphs, or for few `sources` or `targets`, as there is a length for each pair.

    Parameters
    ----------
    G : Graph, DiGraph or Matrix
        Paths follow the direction of the edges.
    sources, targets : list of labels or Vector, optional
        The nodes to start from, in the order of the rows, and to go to, in the order of the
        columns; those of a Vector are in row order. By default it is all nodes. With `targets`,
        less memory is used, and less time if they are fewer than `sources`, or near to them in a
        large graph.
    weighted : bool
        The weights are lengths; `weighted=False` counts edges. If a greater weight means a closer
        link, pass `G.with_matrix(1 / G.matrix)`, or `1 - abs(G.matrix)` for correlations.
    cutoff : number, optional
        Leave out the lengths greater than this. Without it, a connected graph fills the matrix:
        `n**2` lengths if neither `sources` nor `targets` is given.
    dtype : optional
        An integer or float type for the lengths; by default as for `distance_from`. A small one
        takes less memory. A float type is also what the weights are added in, and never raises
        OverflowError. An integer type cuts off the fractions of the lengths, and raises
        OverflowError for a length out of its range.

    Returns
    -------
    Matrix
        A row for each source and a column for each target, and no entry where there is no path.
        The values are distances, so this is not a graph to give to `pagerank` and the like, where
        a greater weight means a closer link.

    Notes
    -----
    What `distance_from` says of negative, NaN and large weights holds here too.

    Examples
    --------
    How many minutes is it from home to each place? Row 0 is for the first of the sources:

    >>> import graphblas_algorithms as ga
    >>> start, end, minutes = ["home", "home", "park"], ["lake", "park", "lake"], [9, 2, 3]
    >>> roads = ga.Graph.from_edges(start, end, minutes)
    >>> lengths = ga.distances(roads, ["home", "lake"])
    >>> roads.vector_to_dict(lengths[0, :])
    {'home': 0, 'lake': 5, 'park': 2}
    """
    G = as_graph(G)
    add_in = None
    if dtype is not None:
        dtype = dtypes.lookup_dtype(dtype)
        kind = dtype.np_type.kind
        if kind not in "iuf":
            raise TypeError(f"Lengths need an integer or float `dtype`; got {dtype}")
        add_in = dtype if kind == "f" else None
    if weighted:
        check_real(G._A, "The edge weights")
        weighted = dtype is None or equal_weight(G) != 1  # else count the edges, in `dtype`
    if targets is not None:
        G = G if weighted else drop_unrequested_values(G, None)
        rv = lengths_between(G, sources, targets, cutoff=cutoff, dtype=add_in)
    elif weighted:
        rv = bellman_ford_path_lengths(G, G.list_to_ids(sources), dtype=add_in, cutoff=cutoff)
    else:
        dtype = dtypes.INT64 if dtype is None else dtype
        rv, _ = walk_each(G, G.list_to_ids(sources), max_level=_whole(cutoff), dtype=dtype)
    if dtype is not None and dtype != rv.dtype:
        check_fits(rv.to_coo(rows=False, columns=False)[2], dtype.np_type)
        rv = rv.dup(dtype)
    rv.name = "distances"
    return rv


def shortest_path_length(G, source, target, *, weighted=True):
    """How long a shortest path from `source` to `target` is, as a number. Both are labels.

    Without a path it raises NoPath. The other errors are as for `distance_from`.

    The weights are lengths; `weighted=False` counts edges. If a greater weight means a closer link,
    pass `G.with_matrix(1 / G.matrix)`, or `1 - abs(G.matrix)` for correlations.
    """
    G = as_graph(G)
    if not weighted:
        return len(bidirectional_shortest_path(G, source, target)) - 1
    check_real(G._A, "The edge weights")
    G = without_nan(G)
    src_id, dst_id = node_id(G, source), node_id(G, target, "target", "in")
    if equal_weight(G) is None:
        found = _search_by_node(G, [src_id], target)
        if found is not None:
            return found[0]
    length = _bellman_ford_path_length(G, [src_id], dst_id, name="lengths").get(dst_id)
    if length is None:
        raise NoPath(f"Target {target} cannot be reached from given sources")
    return length


def shortest_path(G, source, target, *, weighted=True, heuristic=None):
    """A shortest path from `source` to `target`, both labels, as a list of labels.

    Without a path it raises NoPath. The other errors are as for `distance_from`.

    The weights are lengths; `weighted=False` counts edges. If a greater weight means a closer link,
    pass `G.with_matrix(1 / G.matrix)`, or `1 - abs(G.matrix)` for correlations.

    `heuristic(node, target)`, if given, estimates how long the path from a node to `target` is, and
    nodes that seem nearer to it are searched first (A*). That can save time in a large graph if the
    two are not far apart. If it is ever more than the length, the path may not be the shortest.

    Examples
    --------
    The path of least total weight, and the one with the fewest steps:

    >>> import graphblas_algorithms as ga
    >>> start, end, minutes = ["home", "home", "park"], ["lake", "park", "lake"], [9, 2, 3]
    >>> roads = ga.Graph.from_edges(start, end, minutes)
    >>> ga.shortest_path(roads, "home", "lake")
    ['home', 'park', 'lake']
    >>> ga.shortest_path(roads, "home", "lake", weighted=False)
    ['home', 'lake']
    """
    G = as_graph(G)
    if weighted:
        check_real(G._A, "The edge weights")
    elif heuristic is not None:
        G = drop_unrequested_values(G, None)
    if heuristic is not None or (weighted and equal_weight(G) is None):
        node_id(G, source)  # raises if it is not a node
        return length_and_path(G, [source], target, heuristic=heuristic)[1]
    return bidirectional_shortest_path(G, source, target)
