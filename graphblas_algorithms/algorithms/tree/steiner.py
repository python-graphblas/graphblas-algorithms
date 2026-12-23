import numpy as np
from graphblas import select

from .._helpers import as_undirected_graph
from ..shortest_paths.nearest import _roots, nearest_and_parents
from .mst import _forest, _symmetric

__all__ = ["steiner_tree"]


def steiner_tree(G, terminals, *, weighted=True):
    """A tree of little total weight that joins the given nodes, through others where that helps.

    To find the least weight takes too long for all but a few nodes. This is at most twice that,
    and often close to it (Mehlhorn, 1988). It takes one search of the graph, from all the nodes at
    once.

    Parameters
    ----------
    G : Graph
    terminals : list of labels or Vector
        The nodes to join.
    weighted : bool
        The weights are lengths; `weighted=False` counts edges. If a greater weight means a closer
        link, pass `G.with_matrix(1 / G.matrix)`, or `1 - G.matrix` for correlations.

    Returns
    -------
    Matrix
        Symmetric, with the weights of the tree's edges. If `terminals` are in several components,
        there is a tree in each. `G.with_matrix(tree)` is a graph of it.

    Raises
    ------
    Unbounded
        If a negative weight can be reached.
    """
    G = as_undirected_graph(G, weighted=weighted)
    n = len(G)
    distance, parent = nearest_and_parents(G, np.unique(G.list_to_ids(terminals)), weighted)
    root = _roots(parent).to_dense(fill_value=n)
    parent = parent.to_dense(fill_value=n)
    distance = distance.to_dense(fill_value=np.inf, dtype=float)
    # Each node is in the area of a terminal, the nearest. An edge between two areas is part of a
    # way between their terminals, and the best of these ways make a spanning tree of the areas.
    rows, cols, weights = select.triu(G._A).new().to_coo()
    between = np.flatnonzero(root[rows] != root[cols])
    rows, cols = rows[between].astype(np.int64), cols[between].astype(np.int64)
    length = distance[rows] + weights[between] + distance[cols]
    order = np.argsort(length, kind="stable")
    order = order[: np.count_nonzero(~np.isnan(length))]  # NaN is sorted last
    rows, cols = rows[order], cols[order]
    chosen = _forest(root[rows], root[cols], np.arange(len(rows)), n)
    rows, cols = rows[chosen], cols[chosen]
    # Go up from both ends to the terminals. Each step doubles how far up a node looks.
    on_the_way = np.zeros(n + 1, bool)
    on_the_way[rows] = on_the_way[cols] = True
    above = np.append(parent, n)
    count = 0
    while count < (count := np.count_nonzero(on_the_way)):
        on_the_way[above[on_the_way]] = True
        above = above[above]
    nodes = np.flatnonzero(on_the_way[:n] & (parent != np.arange(n)))
    T = _symmetric(n, np.append(rows, nodes), np.append(cols, parent[nodes]), True)
    return G._A.dup(mask=T.S, name="steiner_tree")
