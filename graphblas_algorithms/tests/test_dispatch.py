"""Tests for the NetworkX backend protocol methods in `graphblas_algorithms.interface`."""

from decimal import Decimal
from fractions import Fraction

import networkx as nx
import numpy as np
import pytest
from networkx.utils.backends import _registered_algorithms

from graphblas_algorithms.classes import DiGraph, Graph
from graphblas_algorithms.interface import Dispatcher, _declared, _materialize_virtual_adjacency


class VirtualAdjacency(nx.Graph):
    """A graph that reports a different adjacency from the one it stores.

    The shape of NetworkX's own `_AntiGraph` (the k-components approximation fixture):
    `_adj` holds one graph and the public accessors report its complement. Written out
    here rather than imported so the test states the shape it is about.
    """

    def __getitem__(self, n):
        return {v: {} for v in self._adj if v != n and v not in self._adj[n]}

    def adjacency(self):
        for n in self._adj:
            yield (n, set(self._adj) - set(self._adj[n]) - {n})


def test_multigraph_conversion_is_refused_rather_than_collapsed():
    """`gb.io.from_networkx` adds parallel edges together, so refuse before it can."""
    M = nx.MultiDiGraph()
    M.add_weighted_edges_from([(0, 1, 3.0), (0, 1, 4.0)])
    with pytest.raises(NotImplementedError, match="multigraph"):
        Dispatcher.convert_from_nx(M)


@pytest.mark.parametrize(
    "value",
    [
        3,
        2.5,
        True,
        1 + 2j,
        np.int64(3),
        np.int32(3),
        np.uint8(3),
        np.float64(2.5),
        np.float32(2.5),
        np.bool_(True),
        np.complex128(1 + 2j),
        0,
        0.0,
        False,
    ],
)
def test_every_value_a_matrix_can_hold_still_converts(value):
    """The refusal must not turn away a value the conversion handles.

    numpy integers are the case that matters: `np.int64` does not subclass `int`, and they
    are what `from_pandas_edgelist` produces, so a graph built that way must convert.
    """
    G = nx.Graph([(0, 1, {"cost": value})])
    converted = Dispatcher.convert_from_nx(G, preserve_edge_attrs=True)
    assert converted._A.nvals == 2
    assert converted._A[0, 1].value == value


@pytest.mark.parametrize("value", ["red", None, [1, 2], Decimal("2.5"), Fraction(1, 2)])
def test_a_value_a_matrix_cannot_hold_is_refused(value):
    """Refused before scipy raises ValueError, which NetworkX does not fall back on."""
    G = nx.Graph([(0, 1, {"cost": value})])
    with pytest.raises(NotImplementedError, match="not numeric"):
        Dispatcher.convert_from_nx(G, preserve_edge_attrs=True)


def test_a_non_graph_first_argument_is_declined_and_refused():
    nodes = nx.path_graph(3).nodes()
    assert isinstance(Dispatcher.can_run("is_simple_path", (nodes, [0, 1]), {}), str)
    with pytest.raises(NotImplementedError, match="not a graph"):
        Dispatcher.convert_from_nx(nodes)


def test_planar_embedding_converts_the_way_it_answers_is_directed():
    """Believe the graph, not the class it inherits from.

    `PlanarEmbedding` subclasses `DiGraph` and reports `is_directed()` False, so
    `isinstance` and the graph itself disagree.
    """
    P = nx.PlanarEmbedding()
    P.add_half_edge(0, 1)
    P.add_half_edge(1, 0)
    assert isinstance(P, nx.DiGraph)
    assert not P.is_directed()
    converted = Dispatcher.convert_from_nx(P)
    assert isinstance(converted, Graph)
    assert not isinstance(converted, DiGraph)


def test_convert_to_nx_returns_anything_that_is_not_a_backend_graph_unchanged():
    obj = object()
    assert Dispatcher.convert_to_nx(obj) is obj
    assert isinstance(
        Dispatcher.convert_to_nx(Dispatcher.convert_from_nx(nx.path_graph(3))), nx.Graph
    )


def test_virtual_adjacency_is_read_through_the_public_adjacency():
    G = VirtualAdjacency([(0, 1), (1, 2), (2, 3), (3, 4)])  # `_adj`; the public view complements it
    public = {frozenset((n, v)) for n in G for v in G[n]}
    stored = {frozenset(e) for e in G.edges}
    assert public != stored  # otherwise the test cannot tell the two apart
    converted = {
        frozenset(e) for e in Dispatcher.convert_to_nx(Dispatcher.convert_from_nx(G)).edges
    }
    assert converted == public


def test_an_ordinary_graph_is_not_snapshotted():
    """Identity, since a snapshot of a path graph has the same edges."""
    G = nx.path_graph(4)
    assert _materialize_virtual_adjacency(G) is G


def test_antigraph_is_the_live_virtual_adjacency_case():
    """NetworkX's own fixture, the reason the snapshot exists."""
    anti = pytest.importorskip("networkx.algorithms.approximation.kcomponents")
    G = anti._AntiGraph(nx.complement(nx.gnp_random_graph(20, 0.8, seed=42)))
    public = {frozenset((u, v)) for u in G for v in G[u]}
    assert {frozenset(e) for e in G.edges} != public  # `edges` iterates the stored `_adj`
    converted = Dispatcher.convert_to_nx(Dispatcher.convert_from_nx(G))
    assert {frozenset(e) for e in converted.edges} == public


def test_multigraph_declined_in_any_graph_argument():
    """`compose(G, H)` with a multigraph second: the first argument alone is not enough."""
    G = nx.Graph([(0, 1)])
    H = nx.MultiGraph([(1, 2)])
    assert isinstance(Dispatcher.can_run("compose", (G, H), {}), str)
    assert isinstance(Dispatcher.can_run("compose", (H, G), {}), str)
    assert isinstance(Dispatcher.can_run("compose", (G,), {"H": H}), str)
    assert Dispatcher.can_run("compose", (G, nx.Graph([(1, 2)])), {}) is True


def test_a_graph_class_argument_is_not_asked_whether_it_is_a_multigraph():
    """`create_using=nx.MultiGraph` passes the class; its methods are unbound."""
    assert Dispatcher.can_run("compose", (nx.Graph(), nx.MultiGraph), {}) is True


def a_weight_function(u, v, data):
    return 1.0


def test_a_callable_weight_is_declined_when_passed_positionally():
    """`weight` is `args[1]` here, which `can_run` reads by binding to the signature."""
    G = nx.complete_graph(3)
    name = "floyd_warshall_predecessor_and_distance"
    assert isinstance(Dispatcher.can_run(name, (G, a_weight_function), {}), str)
    assert isinstance(Dispatcher.can_run(name, (G,), {"weight": a_weight_function}), str)
    assert Dispatcher.can_run(name, (G, "cost"), {}) is True


def _weight_call(name, value):
    [parameter] = _declared(name).attribute_parameters
    return Dispatcher.can_run(name, (nx.path_graph(3),), {parameter: value})


@pytest.mark.parametrize(
    "value", [a_weight_function, True, False], ids=["callable", "True", "False"]
)
@pytest.mark.parametrize(
    "name",
    [
        "adjacency_matrix",
        "bellman_ford_path_length",
        "clustering",
        "cut_size",
        "eigenvector_centrality",
        "floyd_warshall",
        "katz_centrality",
        "pagerank",
    ],
)
def test_a_callable_or_a_bool_is_declined_for_every_name_that_names_an_attribute(name, value):
    """A matrix holds numbers read from one attribute.

    NetworkX applies a callable, and looks for an attribute named `True` when given a bool.
    """
    assert isinstance(_weight_call(name, value), str)


@pytest.mark.parametrize("value", ["weight", None], ids=["a string", "None"])
@pytest.mark.parametrize(
    "name", ["bellman_ford_path_length", "eigenvector_centrality", "katz_centrality", "pagerank"]
)
def test_an_attribute_name_or_none_is_served(name, value):
    assert _weight_call(name, value) is True


def test_the_two_names_whose_parameter_is_not_an_attribute_are_not_declined():
    """`descendants_at_distance` counts hops, and `edge_boundary`'s `data` is a real bool."""
    G = nx.path_graph(3)
    assert Dispatcher.can_run("descendants_at_distance", (G, 0), {"distance": 2}) is True
    for data in (True, False):
        assert Dispatcher.can_run("edge_boundary", (G, [0]), {"data": data}) is True


@pytest.mark.parametrize("value", [a_weight_function, True], ids=["callable", "True"])
def test_networkx_answers_a_declined_weight_on_the_automatic_path(value, backend_priority):
    G = nx.path_graph(4)
    for u, v in G.edges:
        G[u][v]["weight"] = float(u + 1)
    katz = _registered_algorithms["katz_centrality"]
    expected = katz(G, alpha=0.1, weight=value, backend="networkx")
    with backend_priority("algos"):
        got = dict(katz(G, alpha=0.1, weight=value))
    assert got == pytest.approx(expected)


def test_a_hook_gets_the_arguments_by_name_with_defaults(monkeypatch):
    seen = []

    def hook(bound):
        seen.append(dict(bound))
        return "declined by the hook"

    monkeypatch.setattr(Dispatcher.triangles, "_can_run", hook, raising=False)
    G = nx.path_graph(3)
    assert Dispatcher.can_run("triangles", (G, [0]), {}) == "declined by the hook"
    assert Dispatcher.can_run("triangles", (G,), {}) == "declined by the hook"
    # A keyword NetworkX does not declare, this backend's `chunksize`, is left out of the binding.
    assert Dispatcher.can_run("triangles", (G,), {"chunksize": "1 MiB"}) == "declined by the hook"
    assert seen == [{"G": G, "nodes": [0]}, {"G": G, "nodes": None}, {"G": G, "nodes": None}]


def test_reciprocity_declines_an_undirected_graph_networkx_serves():
    for name in ("overall_reciprocity", "reciprocity"):
        assert isinstance(Dispatcher.can_run(name, (nx.path_graph(3),), {}), str)
        directed = nx.path_graph(3, create_using=nx.DiGraph)
        assert Dispatcher.can_run(name, (directed,), {}) is True


def test_square_clustering_declines_a_directed_graph():
    directed = nx.path_graph(4, create_using=nx.DiGraph)
    assert isinstance(Dispatcher.can_run("square_clustering", (directed,), {}), str)
    assert Dispatcher.can_run("square_clustering", (nx.path_graph(4),), {}) is True


def test_bethe_hessian_matrix_declines_a_weighted_graph():
    """NetworkX reads `weight` but declares no edge attribute, so the weights never arrive."""
    weighted = nx.Graph()
    weighted.add_weighted_edges_from([(0, 1, 5.0), (1, 2, 5.0)])
    assert isinstance(Dispatcher.can_run("bethe_hessian_matrix", (weighted,), {}), str)
    assert Dispatcher.can_run("bethe_hessian_matrix", (nx.path_graph(3),), {}) is True


def test_bethe_hessian_matrix_declines_a_backend_graph_with_values():
    G = nx.Graph([(0, 1), (1, 2)])
    weighted = nx.Graph([(0, 1, {"cost": 2.0}), (1, 2, {"cost": 3.0})])
    assert Dispatcher.can_run("bethe_hessian_matrix", (Graph.from_networkx(G),), {}) is True
    backend = Graph.from_networkx(weighted, weight="cost")
    assert isinstance(Dispatcher.can_run("bethe_hessian_matrix", (backend,), {}), str)
