"""Directed clustering on graphs with self-loops, which no triangle uses."""

import networkx as nx
import pytest

DIRECTED = {
    "triangle": ((0, 1), (1, 2), (2, 0)),
    "triangle with a self-loop at 0": ((0, 1), (1, 2), (2, 0), (0, 0)),
    "triangle with a self-loop at 1": ((0, 1), (1, 2), (2, 0), (1, 1)),
    "triangle with two self-loops": ((0, 1), (1, 2), (2, 0), (0, 0), (1, 1)),
    "reciprocal pair with a self-loop": ((0, 1), (1, 0), (0, 0)),
    "square with a self-loop": ((0, 1), (1, 2), (2, 3), (3, 0), (0, 0)),
    "one self-loop and nothing else": ((0, 0),),
    "two self-loops and nothing else": ((0, 0), (1, 1)),
    "self-loop on an isolated node beside a triangle": ((0, 1), (1, 2), (2, 0), (9, 9)),
}


@pytest.mark.parametrize("name", ["clustering", "average_clustering", "transitivity"])
@pytest.mark.parametrize("label", list(DIRECTED))
def test_directed_clustering_matches_networkx(name, label):
    func = getattr(nx, name)
    expected = func(nx.DiGraph(DIRECTED[label]))
    got = func(nx.DiGraph(DIRECTED[label]), backend="graphblas")
    if isinstance(expected, dict):
        got = dict(got)
        assert got.keys() == expected.keys()
    assert got == pytest.approx(expected)
