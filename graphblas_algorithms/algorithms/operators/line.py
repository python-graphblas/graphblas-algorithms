import numpy as np
from graphblas import Matrix, select
from graphblas.semiring import any_pair

from .._chunks import check_memory
from .._helpers import as_graph, rowwise

__all__ = ["line_graph"]


def line_graph(G):
    """The graph whose nodes are the edges of `G`, with an edge between two that share a node.

    In a directed graph, an edge leads from `(a, b)` to `(b, c)`, which can be walked after it. What
    `pagerank`, `label_propagation` and others say of nodes, they then say of the edges of `G`.

    A node with `d` edges alone makes `d * (d - 1) / 2` edges, so with hubs the result can be far
    larger than `G`. If it cannot fit in memory, this raises MemoryError before it begins.

    Parameters
    ----------
    G : Graph, DiGraph or Matrix
        Weights are not read.

    Returns
    -------
    Graph or DiGraph
        Directed if `G` is, and without weights. Each node is a pair of labels, and of an undirected
        edge the node that comes first in `G` is first. A self-loop of `G` is a node like the
        others. The result has self-loops only if `G` is directed, at the self-loops of `G`.

    Examples
    --------
    Which street sees most of somebody who turns at random at every corner?

    >>> import graphblas_algorithms as ga
    >>> start, end = ["home", "shop", "shop", "park"], ["shop", "home", "park", "home"]
    >>> streets = ga.line_graph(ga.DiGraph.from_edges(start, end))
    >>> list(streets["home", "shop"])
    [('shop', 'home'), ('shop', 'park')]
    >>> rank = streets.vector_to_dict(ga.pagerank(streets))
    >>> max(rank, key=rank.get)
    ('home', 'shop')
    """
    G = as_graph(G)
    into, out = (d.to_dense(0) for d in G.get_properties("column_degrees+ row_degrees+"))
    check_memory("line_graph", G.number_of_edges(), int(into.astype(float) @ out))
    A = G._A if G.is_directed() else G.get_property("U+")
    rows, cols, _ = rowwise(A).to_coo(values=False)
    ids = np.arange(len(rows))
    shape = {"nrows": len(rows), "ncols": len(G)}
    if G.is_directed():
        heads = Matrix.from_coo(ids, cols, True, **shape)
        tails = Matrix.from_coo(ids, rows, True, **shape)
        A = any_pair[int](heads @ tails.T).new(name="line_graph")
    else:
        ends = Matrix.from_coo(np.append(ids, ids), np.append(rows, cols), True, **shape)
        A = select.offdiag(any_pair[int](ends @ ends.T)).new(name="line_graph")
    names = G.keys_by_id()
    pairs = list(zip(names[rows].tolist(), names[cols].tolist(), strict=True))
    return type(G)(A, id_to_key=pairs, weight=None, assume_symmetric=True)
