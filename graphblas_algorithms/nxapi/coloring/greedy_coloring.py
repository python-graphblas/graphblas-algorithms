from networkx.algorithms.coloring.greedy_coloring import STRATEGIES

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import can_run, draw_seed, should_run
from ..exception import NetworkXError

__all__ = ["greedy_color"]

_LARGEST_FIRST = STRATEGIES["largest_first"]
_RANDOM = STRATEGIES["random_sequential"]


def _one_of_two_strategies(bound):
    strategy = STRATEGIES.get(bound["strategy"], bound["strategy"])
    if bound["interchange"] or callable(strategy) and strategy not in {_LARGEST_FIRST, _RANDOM}:
        return (
            'only the strategies "largest_first" and "random_sequential" are supported, without '
            "`interchange`"
        )
    return None


@can_run(_one_of_two_strategies)
@should_run(lambda bound: "NetworkX colors a graph in one pass, before it would be converted")
def greedy_color(G, strategy="largest_first", interchange=False):
    bound = {"strategy": strategy, "interchange": interchange}
    if (reason := _one_of_two_strategies(bound)) is not None:
        raise NotImplementedError(reason)
    G = to_graph(G)
    strategy = STRATEGIES.get(strategy, strategy)
    if not callable(strategy) and len(G) > 0:
        raise NetworkXError(f"strategy must be callable or a valid string. {strategy} not valid.")
    # NetworkX looks only along the edges out of a node, and so gives neighbors the same color
    H = G.to_undirected() if G.is_directed() else G
    # NetworkX's first strategy gives the same answer each time, and its second never takes a seed
    largest_first = strategy is not _RANDOM
    seed = 0 if largest_first else draw_seed(None)
    rv = algorithms.greedy_color(H, largest_first=largest_first, seed=seed)
    return G.vector_to_nodemap(rv)
