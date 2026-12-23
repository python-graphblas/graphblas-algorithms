from itertools import pairwise

import numpy as np
from graphblas import binary, monoid, select, unary

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes._values import PRESERVE
from graphblas_algorithms.classes.digraph import to_directed_graph, to_graph

from ._utils import adds_bare_edges, few_nodes, not_implemented_for, should_run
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
    "transitive_closure",
    "transitive_closure_dag",
    "transitive_reduction",
]


@should_run(few_nodes)
def descendants(G, source):
    G = to_graph(G)
    try:
        result = algorithms.descendants(G, source)
    except KeyError as e:
        raise NetworkXError(*e.args) from e
    else:
        return G.vector_to_set(result)


@should_run(few_nodes)
def ancestors(G, source):
    G = to_graph(G)
    try:
        result = algorithms.ancestors(G, source)
    except KeyError as e:
        raise NetworkXError(*e.args) from e
    else:
        return G.vector_to_set(result)


@should_run(few_nodes)
def is_directed_acyclic_graph(G):
    G = to_graph(G)
    return G.is_directed() and algorithms.is_acyclic(G)


def _refuse_undirected(G):
    if not G.is_directed():
        raise NetworkXError("Topological sort not defined on undirected graphs.")


@should_run(few_nodes)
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


@should_run(few_nodes)
def topological_generations(G):
    G = to_graph(G)
    yield from _generations(G)


@should_run(few_nodes)
def topological_sort(G):
    G = to_graph(G)
    for generation in _generations(G):
        yield from generation


def _longest(kernel, G, weight, default_weight, **kwargs):
    if default_weight != 1 and (weight is None or G._weight != weight):
        # `G` has no values for `weight`, so every edge takes the default.
        A = G._A.apply(binary.second, right=default_weight).new()
        G = G._of(A, "weight", G._key_to_id)
    try:
        return kernel(G, **kwargs)
    except algorithms.exceptions.Unbounded as e:
        raise NetworkXUnfeasible(*e.args) from e


@not_implemented_for("undirected")
def dag_longest_path(G, weight="weight", default_weight=1, topo_order=None):
    # `topo_order` saves NetworkX a sort, and the first of its nodes with a longest path wins.
    G = to_directed_graph(G, weight=weight)
    return _longest(
        algorithms.dag_longest_path, G, weight, default_weight, ends=topo_order, weighted=True
    )


@not_implemented_for("undirected")
def dag_longest_path_length(G, weight="weight", default_weight=1):
    G = to_directed_graph(G, weight=weight)
    lengths = _longest(
        algorithms.dag_longest_path_lengths, G, weight, default_weight, weighted=True
    )
    return lengths.reduce(monoid.max).get(0)


@should_run(few_nodes)
def is_aperiodic(G):
    G = to_graph(G)
    if not G.is_directed():
        raise NetworkXError("is_aperiodic not defined for undirected graphs")
    try:
        return algorithms.is_aperiodic(G)
    except algorithms.exceptions.PointlessConcept as e:
        raise NetworkXPointlessConcept(*e.args) from e
    except algorithms.exceptions.GraphBlasAlgorithmException as e:
        raise NetworkXError(*e.args) from e


def _with_closure(G, R):
    """`G` with an edge for each entry of `R`, of weight 1 where `G` has none."""
    A = unary.one[G._A.dtype](R).new(name=R.name)
    A(binary.second) << G._A
    return G.subgraph_of(A)


@should_run(adds_bare_edges)
def transitive_closure(G, reflexive=False):
    G = to_graph(G, weight=PRESERVE)
    if reflexive not in {None, True, False}:
        raise NetworkXError("Incorrect value for the parameter `reflexive`")
    R = algorithms.transitive_closure(G, reflexive=reflexive is True)._A
    if reflexive is None:  # no self-loop but those `G` has
        R = select.offdiag(R).new(name=R.name)
    return _with_closure(G, R)


@should_run(adds_bare_edges)
@not_implemented_for("undirected")
def transitive_closure_dag(G, topo_order=None):
    # `topo_order` saves NetworkX a sort.
    G = to_directed_graph(G, weight=PRESERVE)
    if not algorithms.is_acyclic(G):
        raise NetworkXUnfeasible("Graph contains a cycle.")
    return _with_closure(G, algorithms.transitive_closure(G)._A)


@not_implemented_for("undirected")
def transitive_reduction(G):
    G = to_directed_graph(G)
    try:
        R = algorithms.transitive_reduction(G)
    except algorithms.exceptions.Unbounded as e:
        raise NetworkXError("Directed Acyclic Graph required for transitive_reduction") from e
    return type(G)(R._A, weight=None, key_to_id=G._key_to_id)
