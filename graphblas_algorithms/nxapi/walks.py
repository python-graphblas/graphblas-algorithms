import numpy as np

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from ._utils import can_run
from .exception import NetworkXError

__all__ = ["number_of_walks"]


def _int_walk_length(bound):
    if not isinstance(bound.get("walk_length"), int | np.integer):
        # NetworkX compares it with 0, then SciPy's matrix power raises its own errors.
        return "a `walk_length` that is not an int is left to networkx; networkx serves it"
    return None


@can_run(_int_walk_length)
def number_of_walks(G, walk_length):
    if walk_length < 0:
        raise ValueError(f"`walk_length` cannot be negative: {walk_length}")
    G = to_graph(G)
    if len(G) == 0:
        raise NetworkXError("Graph has no nodes or edges")
    if (reason := _int_walk_length({"walk_length": walk_length})) is not None:
        raise NotImplementedError(reason)
    counts = algorithms.number_of_walks(G, int(walk_length)).tolist()
    nodes = G.list_to_keys(range(len(G)))
    return {u: dict(zip(nodes, row, strict=True)) for u, row in zip(nodes, counts, strict=True)}
