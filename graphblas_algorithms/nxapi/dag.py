from itertools import pairwise

import numpy as np
from graphblas import binary, monoid

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_directed_graph, to_graph
from graphblas_algorithms.utils import not_implemented_for

from .exception import NetworkXError, NetworkXPointlessConcept, NetworkXUnfeasible

# NetworkX keeps `has_cycle` out of its top level.
__all__ = [
    "ancestors",
    "dag_longest_path",
    "dag_longest_path_length",
    "descendants",
    "is_aperiodic",
    "is_directed_acyclic_graph",
    "topological_generations",
    "topological_sort",
]


def descendants(G, source):
    G = to_graph(G)
    try:
        result = algorithms.descendants(G, source)
    except KeyError as e:
        raise NetworkXError(*e.args) from e
    else:
        return G.vector_to_nodeset(result)


def ancestors(G, source):
    G = to_graph(G)
    try:
        result = algorithms.ancestors(G, source)
    except KeyError as e:
        raise NetworkXError(*e.args) from e
    else:
        return G.vector_to_nodeset(result)


def is_directed_acyclic_graph(G):
    G = to_graph(G)
    return G.is_directed() and algorithms.is_acyclic(G)


def _refuse_undirected(G):
    if not G.is_directed():
        raise NetworkXError("Topological sort not defined on undirected graphs.")


def has_cycle(G):
    G = to_graph(G)
    _refuse_undirected(G)
    return not algorithms.is_acyclic(G)


def _generations(G):
    """Yield the generations as lists. All of them are found before the first is yielded."""
    _refuse_undirected(G)
    ids, generation = algorithms.topological_generations(G).to_coo()
    keys = G.list_to_keys(ids[np.argsort(generation, kind="stable")].tolist())
    ends = np.cumsum(np.bincount(generation)).tolist()
    for start, stop in pairwise([0, *ends]):
        yield keys[start:stop]
    if len(ids) < len(G):
        raise NetworkXUnfeasible("Graph contains a cycle.")


def topological_generations(G):
    G = to_graph(G)
    yield from _generations(G)


def topological_sort(G):
    G = to_graph(G)
    for generation in _generations(G):
        yield from generation


def _longest(kernel, G, weight, default_weight):
    if default_weight != 1 and (weight is None or G._weight != weight):
        # `G` has no values for `weight`, so every edge takes the default.
        A = G._A.apply(binary.second, right=default_weight).new()
        G = type(G)(A, key_to_id=G._key_to_id)
    try:
        return kernel(G)
    except algorithms.exceptions.Unbounded as e:
        raise NetworkXUnfeasible(*e.args) from e


@not_implemented_for("undirected")
def dag_longest_path(G, weight="weight", default_weight=1, topo_order=None):
    # `topo_order` saves NetworkX a sort; the walk here is its own.
    G = to_directed_graph(G, weight=weight)
    return _longest(algorithms.dag_longest_path, G, weight, default_weight)


@not_implemented_for("undirected")
def dag_longest_path_length(G, weight="weight", default_weight=1):
    G = to_directed_graph(G, weight=weight)
    lengths = _longest(algorithms.dag_longest_path_lengths, G, weight, default_weight)
    return lengths.reduce(monoid.max).get(0)


def is_aperiodic(G):
    G = to_graph(G)
    if not G.is_directed():
        raise NetworkXError("is_aperiodic not defined for undirected graphs")
    if len(G) == 0:
        raise NetworkXPointlessConcept("Graph has no nodes.")
    if not algorithms.is_strongly_connected(G):
        raise NetworkXError("Graph is not strongly connected.")
    return algorithms.is_aperiodic(G)
