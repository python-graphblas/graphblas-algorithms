import numpy as np
from graphblas import Vector

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from ._utils import can_run, undeclared_weight
from .exception import NetworkXError

__all__ = ["harmonic_function", "local_and_global_consistency"]


def _classify(G, label_name, **kwargs):
    """The label of each node, as a list. A node that none reaches gets the first one."""
    if len(G) == 0:
        raise NetworkXError("Graph has no nodes or edges")
    column = G._node_attrs.get(label_name, {})
    known = {i: column[node] for i, node in enumerate(G) if node in column}
    if not known:
        raise NetworkXError(f"No node on the input graph is labeled by '{label_name}'.")
    number = {label: i for i, label in enumerate(dict.fromkeys(known.values()))}
    labels = Vector.from_coo(list(known), [number[label] for label in known.values()], size=len(G))
    found = algorithms.classify_nodes(G, labels, **kwargs)
    return np.array(list(number))[found.to_dense(0)].tolist()


@not_implemented_for("directed")
@can_run(undeclared_weight)
def harmonic_function(G, max_iter=30, label_name="label"):
    G = to_undirected_graph(G, weight="weight", node_attrs=[label_name])
    return _classify(G, label_name, max_iter=max_iter)


def _alpha_and_weight(bound):
    if not 0 <= bound["alpha"] <= 1:
        return "`alpha` must be between 0 and 1"
    return undeclared_weight(bound)


@not_implemented_for("directed")
@can_run(_alpha_and_weight)
def local_and_global_consistency(G, alpha=0.99, max_iter=30, label_name="label"):
    G = to_undirected_graph(G, weight="weight", node_attrs=[label_name])
    return _classify(G, label_name, alpha=alpha, max_iter=max_iter)
