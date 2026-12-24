from operator import index

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from ._utils import can_run, undeclared_weight
from .exception import ExceededMaxIterations, NodeNotFound

__all__ = ["simrank_similarity"]


@can_run(undeclared_weight)
def simrank_similarity(
    G, source=None, target=None, importance_factor=0.9, max_iterations=1000, tolerance=1e-4
):
    G = to_graph(G, weight="weight")
    if source is not None and source not in G:
        raise NodeNotFound(f"Source node {source} not in G")
    if target is not None and target not in G:
        raise NodeNotFound(f"Target node {target} not in G")
    try:
        # NetworkX raises when it takes the last step it may, even if that one converged.
        S = algorithms.simrank_similarity.unchecked(
            G,
            weighted=True,
            importance_factor=importance_factor,
            tol=tolerance,
            max_iter=index(max_iterations) - 1,
        )
    except algorithms.exceptions.ConvergenceFailure as e:
        raise ExceededMaxIterations(
            f"simrank did not converge after {max_iterations} iterations."
        ) from e
    if source is None:
        return G.matrix_to_dicts(S, fill_value=0.0)
    if target is None:
        return G.vector_to_dict(S[G._key_to_id[source], :], fill_value=0.0)
    return S.get(G._key_to_id[source], G._key_to_id[target], 0.0)
