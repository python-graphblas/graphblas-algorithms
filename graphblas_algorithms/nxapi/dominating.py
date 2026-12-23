from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.exceptions import PointlessConcept
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from ._utils import few_given, one_pass, should_run
from .exception import NetworkXError, NetworkXPointlessConcept

__all__ = ["dominating_set", "is_connected_dominating_set", "is_dominating_set"]


@should_run(one_pass)
def dominating_set(G, start_with=None):
    G = to_graph(G)
    if start_with is not None and start_with not in G:
        raise NetworkXError(f"node {start_with} is not in G")
    nodes = () if start_with is None else [start_with]
    # NetworkX's function takes no seed, so give the same answer each time
    return G.vector_to_nodeset(algorithms.dominating_set(G, nodes, seed=0))


@should_run(few_given("nbunch"))
@not_implemented_for("directed")
def is_connected_dominating_set(G, nbunch):
    G = to_undirected_graph(G)
    v = G.set_to_vector(nbunch, ignore_extra=True)
    try:
        return algorithms.is_connected_dominating_set(G, v)
    except PointlessConcept as e:
        raise NetworkXPointlessConcept(*e.args) from e


@should_run(few_given("nbunch"))
def is_dominating_set(G, nbunch):
    G = to_graph(G)
    v = G.set_to_vector(nbunch, ignore_extra=True)
    return algorithms.is_dominating_set(G, v)
