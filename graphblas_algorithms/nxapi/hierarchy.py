import math

import numpy as np

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .exception import NetworkXError

__all__ = ["flow_hierarchy"]


def flow_hierarchy(G, weight=None):
    """1 less the share of the edges' weight that lies on cycles, as NetworkX finds it.

    NetworkX sums each strongly connected component's subgraph size and divides by the graph's.
    Integer weights, or none, give its value exactly: both sums are exact here, and so are
    NetworkX's while they stay below 2**53, so both divide the same integers. Float weights of
    one sign agree to within about `4 * m * 2**-53`, for `m` edges, the rounding of the sums.
    """
    G = to_graph(G, weight=weight)
    if G._A.nvals == 0:
        raise NetworkXError("flow_hierarchy not applicable to empty graphs")
    if not G.is_directed():
        raise NetworkXError("G must be a digraph in flow_hierarchy")
    reads_values = weight is not None and weight == G._weight
    if reads_values and G._A.dtype.np_type.kind == "c":
        raise NotImplementedError(
            f"Edge attribute {weight!r} has complex values; networkx serves the call"
        )
    values, on_cycle = algorithms.flow_hierarchy(G)
    if not reads_values:
        # NetworkX's sizes are then ints, and so is its division's numerator.
        return 1 - int(on_cycle.sum()) / len(values)
    if values.dtype.kind == "f":
        return _float_hierarchy(values, on_cycle)
    total = _exact_sum(values)
    if total == 0:
        raise NotImplementedError(_ZERO)
    return 1 - _exact_sum(values[on_cycle]) / total


_ZERO = (
    "flow_hierarchy where the weights sum to 0: NetworkX raises ZeroDivisionError for Python "
    "numbers and gives NaN for NumPy ones, which a conversion does not tell apart; networkx "
    "serves it"
)


def _exact_sum(values):
    """The sum of integer (or bool) `values` as a Python int."""
    if values.size == 0:
        return 0
    largest = max(abs(int(values.min())), abs(int(values.max())))
    if largest * values.size < 2**63:
        return int(values.sum(dtype=np.int64))
    return sum(values.tolist())


def _float_hierarchy(values, on_cycle):
    if np.isnan(values).any():
        return math.nan  # NetworkX's sums are NaN, and so is what it divides
    if (values < 0).any() and (values > 0).any():
        raise NotImplementedError(
            "flow_hierarchy on float weights of both signs, whose sums can cancel to what "
            "NetworkX's order of summation decides; networkx serves it"
        )
    finite = values[np.isfinite(values)]
    if not float(np.abs(finite).sum()) < 2.0**1023:
        # NetworkX sums each edge twice (once each way) before halving, and would overflow.
        raise NotImplementedError(
            "flow_hierarchy on weights whose sum is past half the float range; networkx serves it"
        )
    total = float(values.sum())
    if total == 0:
        raise NotImplementedError(_ZERO)
    return 1 - float(values[on_cycle].sum()) / total
