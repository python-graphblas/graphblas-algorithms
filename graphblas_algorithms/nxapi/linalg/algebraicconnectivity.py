import numpy as np
from graphblas import unary

from graphblas_algorithms import linalg
from graphblas_algorithms.algorithms.exceptions import (
    ConvergenceFailure,
    NoPath,
    PointlessConcept,
)
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from .._utils import draw_seed
from ..exception import ExceededMaxIterations, NetworkXError

__all__ = [
    "algebraic_connectivity",
    "fiedler_vector",
    "spectral_bisection",
    "spectral_ordering",
]

# NetworkX has no limit. This takes minutes for a graph with a million edges.
_MAX_ITER = 100_000
_METHODS = {"tracemin", "tracemin_pcg", "tracemin_lu", "lanczos", "lobpcg"}


def _call(function, G, method, seed, **options):
    """`function` of `G`, whose weights NetworkX reads without their signs."""
    if method not in _METHODS:
        raise NetworkXError(f"unknown method {method!r}.")
    G = G.with_matrix(unary.abs(G._A).new())
    try:
        return function(G, max_iter=_MAX_ITER, seed=draw_seed(seed), **options)
    except PointlessConcept as exc:
        raise NetworkXError("graph has less than two nodes.") from exc
    except NoPath as exc:
        raise NetworkXError("graph is not connected.") from exc
    except ConvergenceFailure as exc:
        raise ExceededMaxIterations(
            f"did not converge in {exc.iterations} iterations. NetworkX may find the answer, with "
            "method='tracemin_lu' and backend='networkx'"
        ) from exc


@not_implemented_for("directed")
def algebraic_connectivity(
    G, weight="weight", normalized=False, tol=1e-08, method="tracemin_pcg", seed=None
):
    G = to_undirected_graph(G, weight=weight)
    return _call(
        linalg.algebraic_connectivity,
        G,
        method,
        seed,
        weighted=True,
        normalized=normalized,
        tol=tol,
    )


@not_implemented_for("directed")
def fiedler_vector(
    G, weight="weight", normalized=False, tol=1e-08, method="tracemin_pcg", seed=None
):
    G = to_undirected_graph(G, weight=weight)
    x = _call(
        linalg.fiedler_vector, G, method, seed, weighted=True, normalized=normalized, tol=tol
    ).to_dense()
    return np.array([1.0, -1.0]) if len(x) == 2 else x  # not of length 1, in NetworkX


def spectral_ordering(
    G, weight="weight", normalized=False, tol=1e-08, method="tracemin_pcg", seed=None
):
    G = to_graph(G, weight=weight)
    if len(G) == 0:
        raise NetworkXError("graph is empty.")
    return _call(
        linalg.spectral_ordering, G, method, seed, weighted=True, normalized=normalized, tol=tol
    )


@not_implemented_for("directed")
def spectral_bisection(
    G, weight="weight", normalized=False, tol=1e-08, method="tracemin_pcg", seed=None
):
    G = to_undirected_graph(G, weight=weight)
    part = _call(
        linalg.spectral_bisection, G, method, seed, weighted=True, normalized=normalized, tol=tol
    )
    return tuple(G.vector_to_set(part.select("==", side).new()) for side in (False, True))
