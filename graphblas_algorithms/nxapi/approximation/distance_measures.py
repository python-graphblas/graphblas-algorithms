from networkx.utils import create_py_random_state

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from ..exception import NetworkXError

__all__ = ["diameter"]


def diameter(G, seed=None):
    G = to_graph(G)
    if len(G) == 0:
        raise NetworkXError("Expected non-empty NetworkX graph!")
    source = create_py_random_state(seed).choice(list(G))
    try:
        return algorithms.approximate_diameter(G, source, weighted=False)
    except algorithms.exceptions.NoPath as e:
        kind = "DiGraph not strongly" if G.is_directed() else "Graph not"
        raise NetworkXError(f"{kind} connected.") from e


# NetworkX's name for it when it dispatches, as `distance_measures.diameter` has the plain one
diameter._dispatch_name = "approximate_diameter"
