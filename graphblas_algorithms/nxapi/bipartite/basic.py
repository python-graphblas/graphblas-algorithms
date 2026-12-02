from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms import exceptions
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.classes.graph import to_undirected_graph

from .._utils import can_run
from ..components import connected_components  # noqa: F401  (NetworkX's module has it too)
from ..exception import AmbiguousSolution, NetworkXError, NetworkXPointlessConcept

__all__ = ["color", "density", "is_bipartite", "is_bipartite_node_set", "sets"]


def _networkx_errors(kernel, *args):
    try:
        return kernel(*args)
    except exceptions.NotBipartite as e:
        raise NetworkXError(*e.args) from e
    except exceptions.AmbiguousSolution as e:
        raise AmbiguousSolution(*e.args) from e
    except exceptions.PointlessConcept as e:
        raise NetworkXPointlessConcept(*e.args) from e


def color(G):
    """A two-coloring of `G`, which need not be the one NetworkX finds; isolates get 0."""
    G = to_graph(G)
    colors = _networkx_errors(algorithms.bipartite.color, G).tolist()
    return {key: colors[i] for key, i in G._key_to_id.items()}


def is_bipartite(G):
    return algorithms.bipartite.is_bipartite(to_graph(G))


def _undirected(bound):
    # NetworkX takes the components with `connected_components`, which refuses a directed graph.
    if bound["G"].is_directed():
        return "is_bipartite_node_set of a directed graph raises in networkx"
    return None


@can_run(_undirected)
def is_bipartite_node_set(G, nodes):
    if (reason := _undirected({"G": G})) is not None:
        raise NotImplementedError(reason)
    S = set(nodes)
    if len(S) < len(nodes):
        # NetworkX's own test and message, made before it reads the graph
        raise AmbiguousSolution(
            "The input node set contains duplicates.\n"
            "This may lead to incorrect results when using it in bipartite algorithms.\n"
            "Consider using set(nodes) as the input"
        )
    G = to_undirected_graph(G)
    return _networkx_errors(algorithms.bipartite.is_bipartite_node_set, G, S)


def sets(G, top_nodes=None):
    return _networkx_errors(algorithms.bipartite.sets, to_graph(G), top_nodes)


def density(B, nodes):
    return algorithms.bipartite.density(to_graph(B), nodes)
