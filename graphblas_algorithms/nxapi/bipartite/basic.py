from networkx.utils import not_implemented_for

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph, to_undirected_graph

from .._utils import networkx_errors, often_stops_early, only_degrees, should_run
from ..components import connected_components  # noqa: F401  (NetworkX's module has it too)
from ..exception import AmbiguousSolution, NetworkXPointlessConcept

__all__ = ["color", "density", "is_bipartite", "is_bipartite_node_set", "sets"]


@should_run(often_stops_early)
@networkx_errors()
def color(G):
    G = to_graph(G)
    return G.vector_to_dict(algorithms.bipartite.color(G))


@should_run(often_stops_early)
def is_bipartite(G):
    return algorithms.bipartite.is_bipartite(to_graph(G))


@not_implemented_for("directed")
@networkx_errors()
def is_bipartite_node_set(G, nodes):
    if len(set(nodes)) < len(nodes):
        raise AmbiguousSolution(
            "The input node set contains duplicates.\n"
            "This may lead to incorrect results when using it in bipartite algorithms.\n"
            "Consider using set(nodes) as the input"
        )
    G = to_undirected_graph(G)
    v = G.set_to_vector(nodes, ignore_extra=True)
    return algorithms.bipartite.is_bipartite_node_set(G, v)


def _check_one_way_to_split(G):
    """Raise as NetworkX does where it would look for the two sides of a graph and cannot."""
    if len(G) == 0:
        raise NetworkXPointlessConcept("Connectivity is undefined for the null graph.")
    # The graph keeps the labels that this counts, and `color` needs them
    if algorithms.number_weakly_connected_components(G) > 1:
        raise AmbiguousSolution("Disconnected graph: Ambiguous solution for bipartite sets.")


def sets(G, top_nodes=None):
    G = to_graph(G)
    if top_nodes is not None:
        X = set(top_nodes)
        return X, set(G) - X
    _check_one_way_to_split(G)
    X = {node for node, is_top in color(G).items() if is_top}
    return X, set(G) - X


@should_run(only_degrees)
def density(B, nodes):
    B = to_graph(B)
    return algorithms.bipartite.density(B, len(nodes))
