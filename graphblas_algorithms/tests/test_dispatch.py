"""Tests for the NetworkX backend protocol methods in `graphblas_algorithms.interface`."""

from decimal import Decimal
from fractions import Fraction

import networkx as nx
import numpy as np
import pytest

from graphblas_algorithms.classes import DiGraph, Graph
from graphblas_algorithms.interface import Dispatcher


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
