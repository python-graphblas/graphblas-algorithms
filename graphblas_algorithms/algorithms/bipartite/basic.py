"""Two-colorings, from the components of the bipartite double cover.

The double cover holds two copies of each node, `v` and `v + n`, and joins `u` with `v + n` and
`u + n` with `v` for each edge u-v. A step along an edge changes copies, so the two copies of a
node are connected exactly when its component has an odd cycle (or a self-loop), and then the
component has no two-coloring. Labeling components takes few rounds on a long path, where a
breadth-first search takes one per level.
"""

from operator import index

import numpy as np
from graphblas import Matrix, Vector, binary, unary

from .._helpers import as_graph, as_set
from ..components._labels import weak_component_labels
from ..exceptions import NotBipartite

__all__ = ["color", "density", "is_bipartite", "is_bipartite_node_set"]


def _two_coloring(G):
    """Three arrays by node: its component, whether that is two-colorable, and the node's color.

    A component is named by its smallest node, which has the color True unless it has no edges.
    """
    n = len(G)
    swap = Matrix.from_coo([0, 1], [1, 0], True, nrows=2, ncols=2)
    cover = swap.kronecker(G._A, binary.pair).new()  # [[0, A], [A, 0]]
    labels = weak_component_labels(cover, directed=G.is_directed())
    first, second = labels[:n], labels[n:]
    component = np.minimum(first, second)
    has_edges = second < n
    return component, first != second, (first == component) & has_edges


def is_bipartite(G):
    """Whether the nodes can be split in two sets with every edge between the sets."""
    G = as_graph(G)
    _, two_colorable, _ = _two_coloring(G)
    return bool(two_colorable.all())


def color(G):
    """A color for each node, 0 or 1, such that every edge joins two colors.

    Raises NotBipartite if there is none. In each component the smallest node has color 1, and
    a node with no edges has color 0. The direction of edges does not matter.
    """
    G = as_graph(G)
    _, two_colorable, colors = _two_coloring(G)
    if not two_colorable.all():
        raise NotBipartite("Graph is not bipartite.")
    return Vector.from_dense(colors.astype(np.int64), name="color")


def is_bipartite_node_set(G, S):
    """Whether a set is one side of a two-coloring of `G`; raises NotBipartite if none exists.

    A set is a Vector with an entry for each of its nodes; in a BOOL Vector, False means not in the
    set.
    """
    G = as_graph(G)
    component, two_colorable, colors = _two_coloring(G)
    if not two_colorable.all():
        raise NotBipartite("Graph is not bipartite.")
    chosen = unary.one[bool](as_set(G, S)).new().to_dense(fill_value=False)
    # In each component `S` must hold all of one color and none of the other
    n_agree = np.bincount(component, weights=chosen == colors)
    return bool(((n_agree == 0) | (n_agree == np.bincount(component))).all())


def density(G, size):
    """The number of edges over the most there could be when one side has `size` nodes."""
    G = as_graph(G)
    m = G.number_of_edges()
    if m == 0:
        return 0.0
    size = index(size)  # the product of an `np.uint8` would wrap
    pairs = size * (len(G) - size)
    return m / (2 * pairs if G.is_directed() else pairs)
