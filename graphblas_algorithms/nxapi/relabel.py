import numpy as np
from graphblas import binary

from graphblas_algorithms.classes._labels import IdLabels
from graphblas_algorithms.classes._values import PRESERVE
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.classes.graph import Graph

from ._utils import can_run
from .exception import NetworkXError

__all__ = ["convert_node_labels_to_integers", "relabel_nodes"]


def _makes_a_copy(bound):
    if bound["copy"] or isinstance(bound["G"], Graph):
        return None
    return "only a converted copy would be changed"


@can_run(_makes_a_copy)
def relabel_nodes(G, mapping, copy=True):
    if not copy:
        # As for a frozen graph. NetworkX would replace the text of a NotImplementedError.
        raise NetworkXError(
            "A graph of graphblas_algorithms is never changed in place; use `copy=True`, which "
            "returns the graph with the new labels"
        )
    G = to_graph(G, weight=PRESERVE)
    if callable(mapping):
        labels = [mapping(node) for node in G]
    else:
        labels = [mapping.get(node, node) for node in G]
    row = {}
    ids = [row.setdefault(label, len(row)) for label in labels]
    if None in row:
        raise ValueError("None cannot be a node")
    if len(row) == len(G):
        return G._relabeled(labels, G._A.dup())
    # Some nodes become one. Of edges that become one, the last in node order gives the weight.
    ids = np.array(ids)
    rows, cols, values = (G._A if G.is_directed() else G.get_property("U+")).to_coo(sort=True)
    H = type(G).from_coo(ids[rows], ids[cols], values, n=len(row), dup_op=binary.second)
    return G._relabeled(labels, H._A)


def convert_node_labels_to_integers(G, first_label=0, ordering="default", label_attribute=None):
    G = to_graph(G, weight=PRESERVE)
    numbers = range(first_label, first_label + len(G))
    if ordering == "default":
        labels = numbers if first_label else IdLabels(len(G))
    else:
        if ordering == "sorted":
            nodes = sorted(G)
        elif ordering in {"increasing degree", "decreasing degree"}:
            nodes = [node for _, node in sorted((degree, node) for node, degree in G.degree())]
            if ordering == "decreasing degree":
                nodes.reverse()
        else:
            raise NetworkXError(f"Unknown node ordering: {ordering}")
        number = dict(zip(nodes, numbers, strict=True))
        labels = [number[node] for node in G]
    rv = G._relabeled(labels, G._A.dup())
    if label_attribute is not None:
        rv._node_attrs[label_attribute] = dict(zip(labels, G, strict=True))
    return rv
