"""Tests for the NetworkX backend protocol methods in `graphblas_algorithms.interface`."""

from decimal import Decimal
from fractions import Fraction

import networkx as nx
import numpy as np
import pytest

from graphblas_algorithms.classes import DiGraph, Graph
from graphblas_algorithms.interface import Dispatcher, _materialize_virtual_adjacency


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


def test_a_non_graph_argument_is_refused():
    with pytest.raises(NotImplementedError, match="not a graph"):
        Dispatcher.convert_from_nx(nx.path_graph(3).nodes())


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
