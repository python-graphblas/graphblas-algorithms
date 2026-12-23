from graphblas import Vector

from .._helpers import as_graph
from . import _labels

__all__ = ["component_labels"]


def component_labels(G, *, strong=False):
    """The connected component of each node, as a number the whole component shares.

    In a directed graph these are the weakly connected components, for which the direction of edges
    does not matter, or with `strong` the strongly connected ones.

    Parameters
    ----------
    G : Graph, DiGraph or Matrix
        Every entry of a Matrix is an edge, whatever its value, even 0.
    strong : bool
        Whether paths must lead both ways between two nodes of a component. An undirected graph has
        the same components either way.

    Returns
    -------
    Vector
        An integer for every node: the smallest row number in its component. As an array,
        `labels = component_labels(G).to_dense()`, it groups any other values of the nodes, and
        `np.unique(labels, return_counts=True)` gives the components and their sizes. On a graph
        with labels, `G.vector_to_nodemap(v, values_are_keys=True)` names each component's node.

    Examples
    --------
    Each component is named after one of its nodes:

    >>> import graphblas_algorithms as ga
    >>> G = ga.Graph.from_edges(["ann", "cat", "dan"], ["bob", "dan", "eve"])
    >>> G.vector_to_nodemap(ga.component_labels(G), values_are_keys=True)
    {'ann': 'ann', 'bob': 'ann', 'cat': 'cat', 'dan': 'cat', 'eve': 'cat'}
    """
    G = as_graph(G)
    if strong and G.is_directed():
        labels = _labels.strong_component_labels(G._A)
    else:
        labels = _labels.component_labels(G._A, directed=G.is_directed())
    return Vector.from_dense(labels, name="component_labels")
