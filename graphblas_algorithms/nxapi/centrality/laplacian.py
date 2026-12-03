import math

import numpy as np

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import can_run
from ..exception import NetworkXError, NetworkXPointlessConcept

__all__ = ["laplacian_centrality"]


def _rule(bound):
    G = bound["G"]
    nodelist = bound["nodelist"]
    if G.is_directed():
        return (
            "laplacian_centrality of a directed graph is NetworkX's dense directed Laplacian, "
            "from an eigenvector it finds iteratively; networkx serves it"
        )
    if nodelist is None:
        return None
    if not isinstance(nodelist, list):
        # NetworkX adds a list to it: a tuple raises TypeError, an array broadcasts.
        return f"laplacian_centrality with a {type(nodelist).__name__} nodelist; networkx serves it"
    for node in nodelist:
        try:
            hash(node)
        except TypeError:
            # NetworkX's nbunch_iter words this error.
            return "laplacian_centrality with an unhashable node in nodelist; networkx serves it"
    return None


def _weightless(G):
    """Whether NetworkX finds `G.size(weight)` to be 0; None when its order of summation decides.

    NetworkX sums the weighted degrees: each weight twice, a self-loop's too. The order does not
    matter for weights of one sign, nor for weights that are multiples of one power of 2 whose
    sizes sum to less than 2**52 of it (integers, halves), as every partial sum is then exact.
    Otherwise the sum is 0 in no order when its exact value is past the rounding that a sum of
    these terms can make.
    """
    A = G._A
    if A.nvals == 0:
        return True
    terms = np.concatenate([A.to_coo(rows=False, columns=False)[2], A.diag().to_coo()[1]])
    if terms.dtype == bool:
        return not terms.any()
    if terms.dtype.kind in "iu":
        return sum(terms.tolist()) == 0
    if not np.isfinite(terms).all():
        return False  # NaN or infinite: never 0
    if not (terms > 0).any() or not (terms < 0).any():
        return not terms.any()
    magnitude = float(np.abs(terms).sum())
    if not math.isfinite(magnitude):
        return None  # a partial sum may overflow
    low = _lowest_bit(terms)
    if 52 + low >= 1024 or magnitude < math.ldexp(1.0, 52 + low):
        return float(terms.sum()) / 2 == 0  # NetworkX's size halves the sum
    exact = math.fsum(terms.tolist())
    if abs(exact) > 2 * terms.size * 2**-53 * magnitude + 2**-1000:
        return False
    return None


def _lowest_bit(values):
    """The exponent of the lowest bit set in any of the nonzero float `values`."""
    mantissas, exponents = np.frexp(values[values != 0])
    whole = (mantissas * 2.0**53).astype(np.int64)  # exact: a mantissa has 53 bits
    lowest = np.frexp((whole & -whole).astype(np.float64))[1] - 1
    return int((exponents - 53 + lowest).min())


@can_run(_rule)
def laplacian_centrality(
    G, normalized=True, nodelist=None, weight="weight", walk_type=None, alpha=0.95
):
    # Again here: a direct call does not pass through `can_run`.
    if (reason := _rule({"G": G, "nodelist": nodelist})) is not None:
        raise NotImplementedError(reason)
    G = to_graph(G, weight=weight)
    if weight is not None and weight == G._weight and G._A.dtype.np_type.kind == "c":
        # The kernel would read only the real parts. Refused by the converted matrix's type,
        # which needs no pass over the edges and sees a cached or given graph as well.
        raise NotImplementedError(
            f"Edge attribute {weight!r} has complex values; networkx serves the call"
        )
    if len(G) == 0:
        raise NetworkXPointlessConcept("null graph has no centrality defined")
    weightless = _weightless(G)
    if weightless is None:
        raise NotImplementedError(
            "laplacian_centrality on edge weights that nearly cancel: whether NetworkX finds "
            "their sum to be 0 depends on its order of summation; networkx serves it"
        )
    if weightless:
        if normalized:
            raise ZeroDivisionError("graph with no edges has zero full energy")
        return dict.fromkeys(G._key_to_id, 0)
    key_to_id = G._key_to_id
    if nodelist is not None:
        present = {node for node in nodelist if node in key_to_id}
        if len(present) != len(nodelist):
            raise NetworkXError("nodelist has duplicate nodes or nodes not in G")
    try:
        result = algorithms.laplacian_centrality(G, normalized)
    except algorithms.exceptions.GraphBlasAlgorithmException as e:
        raise NotImplementedError(
            f"laplacian_centrality where {e.args[0]} (a NaN or infinite weight, or a square "
            "past the float range); networkx serves it"
        ) from e
    result = result.to_dense()
    if nodelist is None:
        return dict(zip(key_to_id, result.tolist(), strict=True))
    ids = [key_to_id[node] for node in nodelist]
    return dict(zip(nodelist, result[ids].tolist(), strict=True))
