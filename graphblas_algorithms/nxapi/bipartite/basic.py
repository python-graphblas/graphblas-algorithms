from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.exceptions import NotBipartite
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from .._utils import often_stops_early, only_degrees, should_run
from ..components import connected_components  # noqa: F401  (NetworkX's module has it too)
from ..exception import AmbiguousSolution, NetworkXError, NetworkXPointlessConcept

__all__ = ["color", "density", "is_bipartite", "is_bipartite_node_set", "sets"]


@should_run(often_stops_early)
def color(G):
    G = to_graph(G)
    try:
        colors = algorithms.bipartite.color(G)
    except NotBipartite as e:
        raise NetworkXError(*e.args) from e
    return G.vector_to_nodemap(colors)


@should_run(often_stops_early)
def is_bipartite(G):
    return algorithms.bipartite.is_bipartite(to_graph(G))


@not_implemented_for("directed")
def is_bipartite_node_set(G, nodes):
    if len(set(nodes)) < len(nodes):
        raise AmbiguousSolution(
            "The input node set contains duplicates.\n"
            "This may lead to incorrect results when using it in bipartite algorithms.\n"
            "Consider using set(nodes) as the input"
        )
    G = to_undirected_graph(G)
    try:
        return algorithms.bipartite.is_bipartite_node_set(
            G, G.set_to_vector(nodes, ignore_extra=True)
        )
    except NotBipartite as e:
        raise NetworkXError(*e.args) from e


def sets(G, top_nodes=None):
    G = to_graph(G)
    if top_nodes is not None:
        X = set(top_nodes)
        return X, set(G) - X
    if len(G) == 0:
        raise NetworkXPointlessConcept("Connectivity is undefined for the null graph.")
    if G.is_directed():
        n_components = algorithms.number_weakly_connected_components(G)
    else:
        n_components = algorithms.number_connected_components(G)
    if n_components > 1:
        raise AmbiguousSolution("Disconnected graph: Ambiguous solution for bipartite sets.")
    X = {node for node, is_top in color(G).items() if is_top}
    return X, set(G) - X


@should_run(only_degrees)
def density(B, nodes):
    B = to_graph(B)
    return algorithms.bipartite.density(B, len(nodes))
