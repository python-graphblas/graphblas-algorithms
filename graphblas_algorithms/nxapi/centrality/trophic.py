import numpy as np

from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.exceptions import NoPath
from graphblas_algorithms.classes.digraph import to_directed_graph

from .._utils import networkx_errors
from ..exception import NetworkXError

__all__ = ["trophic_differences", "trophic_incoherence_parameter", "trophic_levels"]


def _call(func, G, **kwargs):
    """Call the library's `func`, and raise NetworkX's errors for graphs without levels."""
    with networkx_errors():
        try:
            if len(G) > 0:
                return func(G, **kwargs)
        # The second comes with negative weights, or if some are larger than others by far
        except (NoPath, np.linalg.LinAlgError) as e:
            if G.get_property("column_degrees+").nvals < len(G):
                raise NetworkXError(
                    "Trophic levels are only defined for graphs where every node has a path from a "
                    "basal node (basal nodes are nodes with no incoming edges)."
                ) from e
        raise NetworkXError(
            "This graph has no basal nodes (nodes with no incoming edges)."
            "Trophic levels are not defined without at least one basal node."
        )


def trophic_levels(G, weight="weight"):
    G = to_directed_graph(G, weight=weight)
    return G.vector_to_dict(_call(algorithms.trophic_levels.unchecked, G, weighted=True))


def trophic_differences(G, weight="weight"):
    G = to_directed_graph(G, weight=weight)
    D = _call(algorithms.trophic_differences.unchecked, G, weighted=True)
    rows, cols, values = D.to_coo()
    edges = zip(G.list_to_keys(rows), G.list_to_keys(cols), strict=True)
    return dict(zip(edges, values.tolist(), strict=True))


def trophic_incoherence_parameter(G, weight="weight", cannibalism=False):
    G = to_directed_graph(G, weight=weight)
    if not cannibalism:
        G = G.subgraph_of(G.get_property("offdiag"))
    if len(G) > 0 and G.size() == 0:
        return float("nan")
    return _call(
        algorithms.trophic_incoherence_parameter.unchecked, G, weighted=True, cannibalism=True
    )
