from math import ceil

import numpy as np
from networkx.utils import create_py_random_state

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from .exception import NetworkXError

__all__ = ["rich_club_coefficient"]


@not_implemented_for("directed")
@not_implemented_for("multigraph")
def rich_club_coefficient(G, normalized=True, Q=100, seed=None, *, n_samples=1):
    G = to_undirected_graph(G)
    if G.get_property("has_self_edges"):
        raise Exception(  # noqa: TRY002 (as NetworkX does)
            "rich_club_coefficient is not implemented for graphs with self loops."
        )
    if normalized and n_samples < 1:
        raise ValueError("n_samples must be >= 1 if 'normalized' = True")
    result = algorithms.rich_club_coefficient(G).to_dense()
    if normalized:
        result = result / _mean_of_random_graphs(G, Q, seed, n_samples)
    return dict(enumerate(result.tolist()))


def _mean_of_random_graphs(G, Q, seed, n_samples):
    """The mean coefficients of `n_samples` graphs with the degrees of `G`."""
    if Q < 0:
        raise NetworkXError("Number of swaps > number of tries allowed.")
    if len(G) < 4:
        raise NetworkXError("Graph has fewer than four nodes.")
    if G.number_of_edges() < 2:
        raise NetworkXError("Graph has fewer than 2 edges")
    rng = np.random.default_rng(create_py_random_state(seed).randrange(2**32))
    # A round tries half a swap for each edge. In fewer than 100, a dense graph stays too much as
    # it was, which NetworkX avoids by not counting the swaps that fail.
    rounds = max(100, ceil(2 * Q))
    total = 0
    for _ in range(n_samples):
        R = algorithms.rewire(G, rounds, seed=rng)
        total = total + algorithms.rich_club_coefficient(R).to_dense()
    if not total.all():
        raise NetworkXError(
            f"Rich-club coefficient normalization failed at degree {np.argmin(total)}. "
            f"The average rich-club coefficient of {n_samples} random "
            f"graphs is zero. Try increasing n_samples."
        )
    return total / n_samples
