from graphblas import monoid

from .._helpers import as_graph
from ..exceptions import NoPath, PointlessConcept
from ._distance_batches import distance_batches
from ._hop_counts import total_hops
from ._lengths import equal_weight, every_pair_has_a_length, not_connected
from .unweighted import bidirectional_shortest_path, predecessor
from .weighted import predecessor_and_length

__all__ = [
    "all_shortest_paths",
    "average_shortest_path_length",
    "has_path",
    "single_source_all_shortest_paths",
]


def has_path(G, source, target):
    """Whether `target` can be reached from `source`, both labels. A node reaches itself."""
    try:
        bidirectional_shortest_path(G, source, target)
    except NoPath:
        return False
    return True


def average_shortest_path_length(G, *, weighted=True):
    """The mean length over ordered pairs of distinct nodes; 0 for one node.

    Raises NoPath, before any length is found, unless every node reaches every node.

    This is for small graphs, as it searches from every node.

    The weights are lengths; `weighted=False` counts edges. If a greater weight means a closer link,
    pass `G.with_matrix(1 / G.matrix)`, or `1 - G.matrix` for correlations.
    """
    G = as_graph(G, weighted=weighted)
    n = len(G)
    if n == 0:
        raise PointlessConcept(
            "the null graph has no paths, thus there is no average shortest path length"
        )
    if n == 1:
        return 0
    if not every_pair_has_a_length(G):
        raise not_connected(G)
    if (weight := equal_weight(G)) is not None:
        return total_hops(G) * weight / (n * (n - 1))
    # Lengths in floats, as the mean is: integer lengths, and their sum, can pass 2**63.
    batches = distance_batches(G, dtype=float)
    total = sum(D.reduce_scalar(monoid.plus).get(0) for _ids, D in batches)
    return total / (n * (n - 1))


def _predecessors(G, source, weighted):
    if weighted:
        return predecessor_and_length(G, source, weighted=True)[0]
    return predecessor(G, source)[0]


def all_shortest_paths(G, source, target, *, weighted=True):
    """Yield each shortest path from `source` to `target`, as a list of nodes.

    No path has a node twice, which matters only where edges of weight 0 make a cycle. Raises NoPath
    if there is no path.

    The weights are lengths; `weighted=False` counts edges. If a greater weight means a closer link,
    pass `G.with_matrix(1 / G.matrix)`, or `1 - G.matrix` for correlations.
    """
    preds = _predecessors(G, source, weighted)
    if target not in preds:
        raise NoPath(f"Target {target} cannot be reached from given sources")
    yield from paths_back(preds, source, target)


def single_source_all_shortest_paths(G, source, *, weighted=True):
    """Yield `(node, paths)` for each node that `source` reaches, the nearest first.

    `paths` is the list of what `all_shortest_paths` yields.

    There can be too many to list. On a grid whose edges are equally long, a node 20 steps away can
    have 184,756 of them.

    The weights are lengths; `weighted=False` counts edges. If a greater weight means a closer link,
    pass `G.with_matrix(1 / G.matrix)`, or `1 - G.matrix` for correlations.
    """
    preds = _predecessors(G, source, weighted)
    for node in preds:
        yield node, list(paths_back(preds, source, node))


def paths_back(preds, source, target):
    """Yield each path from `source` to `target` along `preds`, the nodes before each node."""
    # The nodes on the path back from `target`, each with those before it that are still to try
    path = {target: iter(preds[target])}
    if source == target:
        yield [target]
        return
    while path:
        node = next(path[next(reversed(path))], None)
        if node is None:
            path.popitem()
        elif node == source:
            yield [source, *reversed(path)]
        elif node not in path:
            path[node] = iter(preds[node])
