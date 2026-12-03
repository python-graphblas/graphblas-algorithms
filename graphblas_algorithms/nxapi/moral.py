import numpy as np

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes._utils import source_of
from graphblas_algorithms.classes.digraph import to_directed_graph
from graphblas_algorithms.utils import not_implemented_for

from ._utils import should_run

__all__ = ["moral_graph"]

# Below this many pairs of parents (two predecessors of one node) for each edge, NetworkX's loop
# over the pairs costs less than converting the graph does; the two cross between 4 and 5 on
# random graphs of 1e4 to 6e5 edges (Indicative).
_FEWEST_PARENT_PAIRS_PER_EDGE = 5


def _decline(reason):
    raise NotImplementedError(f"{reason}; networkx serves it")


def _few_parent_pairs(bound):
    pred = getattr(bound["G"], "_pred", None)
    if pred is None:
        return None
    # NetworkX's loop takes every pair of each node's predecessors, as here.
    indegree = np.fromiter(map(len, pred.values()), np.int64)
    pairs = int((indegree * (indegree - 1) // 2).sum())
    if pairs < _FEWEST_PARENT_PAIRS_PER_EDGE * int(indegree.sum()):
        return (
            f"networkx is faster below {_FEWEST_PARENT_PAIRS_PER_EDGE} pairs of parents for each "
            "edge, with no conversion to pay"
        )
    return None


def _join(adj, rows, cols, data, id_to_key):
    """Give each node `rows[k]` the neighbor `cols[k]` with the data dict `data[k]`.

    `rows` is sorted, so each node's new neighbors go in with one `dict.update`.
    """
    nbrs = [id_to_key[col] for col in cols.tolist()]
    bounds = np.append(np.flatnonzero(np.diff(rows, prepend=-1)), len(rows)).tolist()
    starts = bounds[:-1]
    for row, start, stop in zip(rows[starts].tolist(), starts, bounds[1:], strict=True):
        adj[id_to_key[row]].update(zip(nbrs[start:stop], data[start:stop], strict=True))


@should_run(_few_parent_pairs)
@not_implemented_for("undirected")
def moral_graph(G):
    import networkx as nx

    if G.is_multigraph():
        _decline("graphblas-algorithms does not support multigraphs")
    # NetworkX's answer is its graph's `to_undirected()`, which copies the graph's, nodes' and
    # edges' data, with the pairs that share a child joined where they were not. The matrix
    # holds none of that data, so the answer starts from the NetworkX graph itself: a direct
    # call's, or the one the conversion was made from.
    source = G if isinstance(G, nx.Graph) else source_of(G)
    if source is None:
        _decline(
            "The moral graph carries the data of the NetworkX graph it is taken from, and this "
            "graph was not converted from one that is still alive"
        )
    G = to_directed_graph(G)
    rows, cols, _ = algorithms.co_parents(G).to_coo(values=False)
    H = source.to_undirected()
    if type(H) is not nx.Graph:
        # A subclass may build its edges its own way, so it is asked to.
        id_to_key = G.id_to_key
        us = [id_to_key[row] for row in rows.tolist()]
        H.add_edges_from(zip(us, [id_to_key[col] for col in cols.tolist()], strict=True))
        return H
    # As `add_edges_from` joins them: an empty dict for each new edge, the same in both
    # directions. Each node is reached in both passes, as a row in one of them.
    data = [{} for _ in range(len(rows))]
    order = np.argsort(cols, kind="stable")  # by column, and by row within one
    try:
        _join(H._adj, rows, cols, data, G.id_to_key)
        _join(H._adj, cols[order], rows[order], [data[k] for k in order.tolist()], G.id_to_key)
    except KeyError:
        # A view's conversion is not dropped when a node leaves the graph under it.
        _decline("The graph has changed since it was converted")
    return H
