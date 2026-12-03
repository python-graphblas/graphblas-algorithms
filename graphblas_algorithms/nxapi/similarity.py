import numbers
import operator

import numpy as np
from graphblas import monoid

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from ._utils import can_run
from .exception import ExceededMaxIterations, NodeNotFound

__all__ = ["simrank_similarity"]

# The most bytes the iteration's n by n matrices may take, so 5181 nodes; past it the call is
# declined before anything is converted. Measured on graphs of 3000 to 5792 nodes, dense and
# sparse, they peak at 49 to 70 bytes a pair of nodes, more at some sizes than at larger ones.
_MOST_BYTES = 2 * 2**30
_BYTES_PER_PAIR = 80
# Numbers whose arithmetic with float64 arrays is float64's, as in NetworkX's numpy loop.
_NUMBERS = (int, float, np.integer, np.float16, np.float32, np.float64)


def _number(x):
    if not isinstance(x, _NUMBERS):
        return None
    try:
        return float(x)
    except OverflowError:
        return None


def _weighted(G):
    """Whether `G` has an edge "weight" other than 1, which NetworkX's adjacency matrix reads."""
    if hasattr(G, "_adj"):
        return any(
            not isinstance(w, numbers.Real) or w != 1
            for _u, _v, w in G.edges(data="weight", default=1)
        )
    if getattr(G, "_weight", None) != "weight" or G._A.nvals == 0:
        return False
    A = G._A
    return not (A.reduce_scalar(monoid.min).get() == A.reduce_scalar(monoid.max).get() == 1)


def _rule(bound):
    G = bound["G"]
    n = len(G)
    if n * n * _BYTES_PER_PAIR > _MOST_BYTES:
        return (
            f"simrank_similarity on {n} nodes would hold more than {_MOST_BYTES / 2**30:g} GiB "
            "of n by n matrices; networkx serves it"
        )
    for name in ("source", "target"):
        try:
            hash(bound[name])
        except TypeError:
            # NetworkX looks it up in a list of the nodes.
            return f"simrank_similarity with an unhashable {name}; networkx serves it"
    try:
        max_iterations = operator.index(bound["max_iterations"])
    except TypeError:
        max_iterations = 0
    if max_iterations < 1:
        # Below 1 NetworkX's loop does not run and reading its counter raises UnboundLocalError;
        # its range() raises TypeError for a number that is not an int.
        return "simrank_similarity with max_iterations not an int of at least 1; networkx serves it"
    factor = _number(bound["importance_factor"])
    if factor is None or not abs(factor) < 1:
        return (
            "simrank_similarity with an importance_factor that is not a float in (-1, 1); "
            "networkx serves it"
        )
    tolerance = _number(bound["tolerance"])
    if tolerance is None:
        return "simrank_similarity with a tolerance that is not a float; networkx serves it"
    if not tolerance >= 0:
        # np.allclose also takes exactly equal entries as close, which decides only when the
        # tolerance is negative or NaN; which entries NetworkX finds equal to the bit is its
        # own rounding's.
        return "simrank_similarity with a negative or NaN tolerance; networkx serves it"
    if _weighted(G):
        # The dispatcher converts no edge attribute for this name, as NetworkX declares none.
        return (
            'simrank_similarity on a graph with an edge "weight" other than 1, which NetworkX '
            "reads; networkx serves it"
        )
    return None


@can_run(_rule)
def simrank_similarity(
    G, source=None, target=None, importance_factor=0.9, max_iterations=1000, tolerance=1e-4
):
    # Again here: a direct call does not pass through `can_run`.
    bound = {
        "G": G,
        "source": source,
        "target": target,
        "importance_factor": importance_factor,
        "max_iterations": max_iterations,
        "tolerance": tolerance,
    }
    if (reason := _rule(bound)) is not None:
        raise NotImplementedError(reason)
    G = to_graph(G)
    key_to_id = G._key_to_id
    if source is not None and source not in key_to_id:
        raise NodeNotFound(f"Source node {source} not in G")
    if target is not None and target not in key_to_id:
        raise NodeNotFound(f"Target node {target} not in G")
    try:
        S, its = algorithms.simrank_similarity(
            G, float(importance_factor), operator.index(max_iterations), float(tolerance)
        )
    except algorithms.exceptions.GraphBlasAlgorithmException as e:
        raise NotImplementedError(
            f"simrank_similarity where {e.args[0]}, so rounding could decide the step NetworkX "
            "stops at; networkx serves it"
        ) from e
    if its + 1 == max_iterations:
        # NetworkX raises when its last allowed step is taken, even one that converged.
        raise ExceededMaxIterations(f"simrank did not converge after {max_iterations} iterations.")
    keys = list(key_to_id)
    if source is not None:
        row = key_to_id[source]
        if target is not None:
            return float(S[row, key_to_id[target]].new().get(0.0))
        return dict(zip(keys, S[row, :].new().to_dense(fill_value=0.0).tolist(), strict=True))
    rows = S.to_dense(fill_value=0.0).tolist()
    return {key: dict(zip(keys, row, strict=True)) for key, row in zip(keys, rows, strict=True)}
