from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.bipartite.link_analysis import ChangePerNode
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import networkx_errors, should_run
from ..exception import NetworkXAlgorithmError
from .matching import _edges_go_both_ways

__all__ = ["birank"]


@should_run(_edges_go_both_ways)
@networkx_errors()
def birank(
    G,
    nodes,
    *,
    alpha=None,
    beta=None,
    top_personalization=None,
    bottom_personalization=None,
    max_iter=100,
    tol=1.0e-6,
    weight="weight",
):
    G = to_graph(G, weight=weight, dtype=float)
    top = set(nodes)
    top_given, bottom_given = top_personalization or {}, bottom_personalization or {}
    if any(value < 0 for side in (top_given, bottom_given) for value in side.values()):
        raise NetworkXAlgorithmError("Personalization values must be non-negative.")
    # NetworkX overlooks a node that is given for the wrong side, but counts it for the default
    if alpha is None:
        alpha = 0.8 if any(top_given.values()) else 1
    if beta is None:
        beta = 0.8 if any(bottom_given.values()) else 1
    given = {node: value for node, value in bottom_given.items() if node not in top}
    given |= {node: value for node, value in top_given.items() if node in top}
    try:
        ranks = algorithms.bipartite.birank.unchecked(
            G,
            list(top),
            alpha=alpha,
            beta=beta,
            personalization=G.dict_to_vector(given, dtype=float),
            max_iter=max_iter,
            tol=ChangePerNode(tol),
        )
    except ValueError as e:
        raise NetworkXAlgorithmError(*e.args) from e
    return G.vector_to_dict(ranks)
