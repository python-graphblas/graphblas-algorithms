from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import check_dense_nodelist
from ..exception import PowerIterationFailedConvergence

_all = ["pagerank", "google_matrix"]


def pagerank(
    G,
    alpha=0.85,
    personalization=None,
    max_iter=100,
    tol=1e-06,
    nstart=None,
    weight="weight",
    dangling=None,
):
    G = to_graph(G, weight=weight, dtype=float)
    if len(G) == 0:
        return {}
    # We'll normalize initial, personalization, and dangling vectors later
    x = G.dict_to_vector(nstart, dtype=float, name="nstart")
    p = G.dict_to_vector(personalization, dtype=float, name="personalization")
    d = G.dict_to_vector(dangling, dtype=float, name="dangling")
    try:
        result = algorithms.pagerank.unchecked(
            G,
            alpha=alpha,
            personalization=p,
            weighted=True,
            max_iter=max_iter,
            tol=len(G) * tol,  # NetworkX's `tol` is per node
            nstart=x,
            dangling=d,
        )
    except algorithms.exceptions.ConvergenceFailure as e:
        raise PowerIterationFailedConvergence(e.iterations) from e
    else:
        return G.vector_to_dict(result, fill_value=0.0)


def google_matrix(
    G, alpha=0.85, personalization=None, nodelist=None, weight="weight", dangling=None
):
    G = to_graph(G, weight=weight, dtype=float)
    check_dense_nodelist(G, nodelist)
    p = G.dict_to_vector(personalization, dtype=float, name="personalization")
    d = G.dict_to_vector(dangling, dtype=float, name="dangling")
    rv = algorithms.google_matrix.unchecked(
        G, nodelist, alpha=alpha, personalization=p, dangling=d, weighted=True
    )
    return rv.to_dense(fill_value=0)
