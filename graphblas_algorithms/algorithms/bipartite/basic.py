"""Bipartite recognition by the components of the bipartite double cover.

The double cover of a graph has two copies, (v, 0) and (v, 1), of each node v, and joins
(u, 0) with (v, 1) and (u, 1) with (v, 0) for each edge u-v. A walk in the cover alternates
copies, so (v, 0) reaches (v, 1) exactly when v's component has a closed walk of odd length:
an odd cycle, or a self-loop. A component is therefore two-colorable exactly when its two
copies are two components of the cover, and then (v, 0) lies in the copy that holds the
component's smallest id exactly when v has that node's color. One FastSV labelling of the
cover answers every question here, in a few rounds even where a breadth-first search would
take one per level.
"""

import numpy as np
from graphblas import Matrix, binary

from ..components._labels import _keys_by_id, component_labels
from ..cuts import _number_of_edges
from ..exceptions import AmbiguousSolution, NotBipartite, PointlessConcept

__all__ = ["color", "density", "is_bipartite", "is_bipartite_node_set", "sets"]


def _cover_labels(G):
    """FastSV labels of the double cover: (v, 0) has id v and (v, 1) has id v + n.

    A directed graph's cover is read both ways, as NetworkX colors along predecessors and
    successors alike.
    """
    swap = Matrix.from_coo([0, 1], [1, 0], True, nrows=2, ncols=2)
    cover = swap.kronecker(G._A, binary.pair).new()  # [[0, A], [A, 0]]
    return component_labels(cover, directed=G.is_directed())


def _sides(G):
    """Per node by id: its component's smallest id, two-colorability, and color.

    The color is whether the node has the color of its component's smallest id. In a
    two-colorable component one copy is labelled by the component's smallest id, and the
    other by the smallest id of the other color (or, for a lone node, by its own id plus n),
    so the smaller of a node's two labels is the component's smallest id. In a component
    that is not two-colorable both copies of each node carry that same smallest id.
    """
    n = len(G)
    labels = _cover_labels(G)
    first, second = labels[:n], labels[n:]
    component = np.minimum(first, second)
    return component, first != second, first == component


def is_bipartite(G):
    if G.get_property("has_self_edges"):
        # A fast path: the cover joins a looped node's two copies, so it would answer False
        # too, but only after labelling every component.
        return False
    _, two_colorable, _ = _sides(G)
    return bool(two_colorable.all())


def color(G):
    """A two-coloring of `G` as 0 or 1 per node by id, or NotBipartite if there is none.

    In each component the nodes with the color of its smallest id get 1, the others 0, and a
    node without edges gets 0, as NetworkX colors those.
    """
    if G.get_property("has_self_edges"):
        raise NotBipartite("Graph is not bipartite.")
    _, two_colorable, side = _sides(G)
    if not two_colorable.all():
        raise NotBipartite("Graph is not bipartite.")
    rv = side.astype(np.int64)
    has_edges = G.get_property("row_degrees+").to_coo(values=False)[0]
    if G.is_directed():
        has_edges = np.union1d(has_edges, G.get_property("column_degrees+").to_coo(values=False)[0])
    isolated = np.ones(len(G), bool)
    isolated[has_edges] = False
    rv[isolated] = 0
    return rv


def is_bipartite_node_set(G, nodes):
    """Whether `nodes`, a set, holds one color of each component of the undirected `G`.

    As NetworkX does, take the components by first node in `G`; the first that is not
    two-colorable raises NotBipartite unless an earlier one has already failed the test.
    """
    n = len(G)
    key_to_id = G._key_to_id
    chosen = np.zeros(n, bool)
    chosen[[key_to_id[node] for node in nodes if node in key_to_id]] = True
    component, two_colorable, side = _sides(G)
    ones = np.bincount(component, weights=side, minlength=n)
    others = np.bincount(component, weights=~side, minlength=n)
    ones_chosen = np.bincount(component, weights=side & chosen, minlength=n)
    others_chosen = np.bincount(component, weights=~side & chosen, minlength=n)
    passes = ((ones_chosen == ones) & (others_chosen == 0)) | (
        (others_chosen == others) & (ones_chosen == 0)
    )
    roots = np.flatnonzero(component == np.arange(n))
    _, places = G._cacheit("keys_by_id", _keys_by_id, G)
    if places is not None:
        # The smallest id is not always the first node in `G`.
        first = np.full(n, n, np.int64)
        np.minimum.at(first, component, places)
        roots = roots[np.argsort(first[roots], kind="stable")]
    failing = roots[~two_colorable[roots] | ~passes[roots]]
    if failing.size == 0:
        return True
    if not two_colorable[failing[0]]:
        raise NotBipartite("Graph is not bipartite.")
    return False


def sets(G, top_nodes=None):
    """The two colors of the connected `G`, the first node with a successor's color first.

    NetworkX colors from the first node in `G` whose adjacency is not empty, its successors on
    a directed graph. With `top_nodes` the graph is not read: they are one side and the rest
    are the other.
    """
    if top_nodes is not None:
        X = set(top_nodes)
        return X, set(G._key_to_id) - X
    n = len(G)
    if n == 0:
        raise PointlessConcept("Connectivity is undefined for the null graph.")
    component, two_colorable, side = _sides(G)
    if not (component == 0).all():
        raise AmbiguousSolution("Disconnected graph: Ambiguous solution for bipartite sets.")
    if not two_colorable.all():
        raise NotBipartite("Graph is not bipartite.")
    keys, places = G._cacheit("keys_by_id", _keys_by_id, G)
    starts = G.get_property("row_degrees+").to_coo(values=False)[0].astype(np.int64)
    if starts.size == 0:
        return set(), set(keys.tolist())  # one node and no edge: NetworkX colors it 0
    start = starts[0] if places is None else starts[np.argmin(places[starts])]
    top = side == side[start]
    return set(keys[top].tolist()), set(keys[~top].tolist())


def density(G, nodes):
    """NetworkX's bipartite density, from the size of `nodes` alone, as there."""
    n = len(G)
    m = _number_of_edges(G)
    nb = len(nodes)
    nt = n - nb
    if m == 0:  # includes cases n==0 and n==1
        return 0.0
    if G.is_directed():
        return m / (2 * nb * nt)
    return m / (nb * nt)
