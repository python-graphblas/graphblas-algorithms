from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.components._labels import node_sets
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from .._utils import can_run, draw_seed

__all__ = [
    "asyn_lpa_communities",
    "fast_label_propagation_communities",
    "label_propagation_communities",
]


def _communities(G, weight, ties, seed):
    # Not later, when a set is read, so that NetworkX can still answer for its own graphs
    try:
        labels = algorithms.settled_label_propagation(
            G, weighted=weight is not None, ties=ties, seed=seed
        )
    except ValueError as e:
        raise NotImplementedError("Negative weights are not supported") from e
    return node_sets(G, labels.to_dense())


def _undirected(bound):
    if bound["G"].is_directed():
        return (
            "a directed graph is not supported, as its labels might never settle; "
            "`fast_label_propagation_communities` ignores the directions"
        )
    return None


@can_run(_undirected)
def asyn_lpa_communities(G, weight=None, seed=None):
    if (reason := _undirected({"G": G})) is not None:
        raise NotImplementedError(reason)
    G = to_undirected_graph(G, weight=weight)
    return _communities(G, weight, "stay", draw_seed(seed))


def fast_label_propagation_communities(G, *, weight=None, seed=None):
    G = to_graph(G, weight=weight)
    return _communities(G, weight, "random", draw_seed(seed))


@not_implemented_for("directed")
def label_propagation_communities(G):
    G = to_undirected_graph(G)
    # NetworkX's gives the same answer each time
    return list(_communities(G, None, "largest", 0))
