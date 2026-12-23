import numpy as np

from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms._bfs import walk
from graphblas_algorithms.algorithms.lowest_common_ancestors import common_ancestor_finder
from graphblas_algorithms.classes.digraph import to_directed_graph
from graphblas_algorithms.utils import not_implemented_for

from .exception import NetworkXError, NetworkXPointlessConcept, NodeNotFound

__all__ = [
    "all_pairs_lowest_common_ancestor",
    "lowest_common_ancestor",
    "tree_all_pairs_lowest_common_ancestor",
]


@not_implemented_for("undirected")
def lowest_common_ancestor(G, node1, node2, default=None):
    G = to_directed_graph(G)
    _check(G, [(node1, node2)])
    return algorithms.lowest_common_ancestor(G, node1, node2, default=default)


def _check(G, pairs):
    """NetworkX's checks, in its order."""
    # Ancestor sets are defined on a cycle too, but NetworkX refuses one.
    if not algorithms.is_acyclic(G):
        raise NetworkXError("LCA only defined on directed acyclic graphs.")
    if len(G) == 0:
        raise NetworkXPointlessConcept("LCA meaningless on null graphs.")
    for pair in pairs or ():
        if missing := {node for node in pair if node not in G}:
            raise NodeNotFound(f"Node(s) {missing} from pair {pair} not in G.")


@not_implemented_for("undirected")
def all_pairs_lowest_common_ancestor(G, pairs=None):
    G = to_directed_graph(G)
    if pairs is not None:
        pairs = list(dict.fromkeys(pairs))
    _check(G, pairs)
    return _answers(G, np.arange(len(G)), G, pairs)


def _answers(G, ids, part, pairs):
    """Yield `((u, v), answer)`. `part` is the graph of the nodes `ids` of `G`, or `G` itself."""
    keys = G.keys_by_id()[ids]
    finder = common_ancestor_finder(part)
    if pairs is None:
        found_in_parts = finder.rows()
    else:
        row = np.full(len(G), -1)
        row[ids] = np.arange(len(ids))
        u, v = (
            row[G.list_to_ids(nodes)] for nodes in ([u for u, _ in pairs], [v for _, v in pairs])
        )
        inside = (u >= 0) & (v >= 0)
        u, v = u[inside], v[inside]
        found = finder.pairs(u, v)
        has_one = found >= 0
        found_in_parts = [(u[has_one], v[has_one], found[has_one])]
    for u, v, found in found_in_parts:
        u, v, found = (keys[rows].tolist() for rows in (u, v, found))
        yield from zip(zip(u, v, strict=True), found, strict=True)


@not_implemented_for("undirected")
def tree_all_pairs_lowest_common_ancestor(G, root=None, pairs=None):
    G = to_directed_graph(G)
    if len(G) == 0:
        raise NetworkXPointlessConcept("LCA meaningless on null graphs.")
    if pairs is not None:
        pairs = list(dict.fromkeys(pairs))
        for pair in pairs:
            for node in pair:
                if node not in G:
                    raise NodeNotFound(f"The node {node} is not in the digraph.")
    not_a_tree = "Tree LCA only defined on trees; use DAG routine."
    if root is None:
        n_in = G.get_property("column_degrees+").to_dense(fill_value=0)
        roots = np.flatnonzero(n_in == 0)
        if len(roots) == 0:
            raise NetworkXError("Graph contains a cycle.")
        if len(roots) > 1:
            raise NetworkXError("No root specified and tree has multiple sources.")
        if n_in.max() > 1:
            raise NetworkXError(not_a_tree)
    else:
        if root not in G:
            raise NetworkXError(f"The node {root} is not in the digraph.")
        roots = [G._key_to_id[root]]
    # Only what the root leads to counts, which has to be a tree. NetworkX does not look, and gives
    # an answer that can be wrong.
    ids = walk(G, roots)[0].to_coo(values=False)[0]
    tree = G if len(ids) == len(G) else G._of(G._A[ids, ids].new(), G._weight)
    if tree._A.nvals != len(ids) - 1:
        raise NetworkXError(not_a_tree)
    yield from _answers(G, ids, tree, pairs)
