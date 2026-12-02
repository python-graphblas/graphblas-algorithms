"""Directed graphs in the could_be_isomorphic names."""

from contextlib import contextmanager

import networkx as nx
import pytest


@contextmanager
def algos_first():
    """Put graphblas first for "algos", `fallback_to_nx` off: a declined call goes to NetworkX."""
    config = nx.config.backend_priority
    before, fallback = list(config.algos), nx.config.fallback_to_nx
    config.algos, nx.config.fallback_to_nx = ["graphblas"], False
    try:
        yield
    finally:
        config.algos, nx.config.fallback_to_nx = before, fallback


def outcome(name, G1, G2, **kwargs):
    try:
        return "value", getattr(nx, name)(G1, G2, **kwargs)
    except NotImplementedError:
        return "declined", None
    except nx.NetworkXException as exc:
        return type(exc).__name__, str(exc)


def path(cls, n=3):
    return cls(list(zip(range(n - 1), range(1, n), strict=True)))


PAIRS = {
    "two directed": lambda: (path(nx.DiGraph), path(nx.DiGraph)),
    "directed, undirected": lambda: (path(nx.DiGraph), path(nx.Graph)),
    "undirected, directed": lambda: (path(nx.Graph), path(nx.DiGraph)),
    "directed, different order": lambda: (path(nx.DiGraph, 3), path(nx.DiGraph, 4)),
    "directed, different degrees": lambda: (
        nx.DiGraph([(0, 1), (0, 2), (0, 3)]),
        nx.DiGraph([(0, 1), (1, 2), (2, 3)]),
    ),
}


@pytest.mark.parametrize("pair", sorted(PAIRS))
def test_fast_could_be_isomorphic_on_a_directed_graph_is_left_to_networkx(pair):
    want = outcome("fast_could_be_isomorphic", *PAIRS[pair](), backend="networkx")
    assert outcome("fast_could_be_isomorphic", *PAIRS[pair](), backend="graphblas") == (
        "declined",
        None,
    )
    with algos_first():
        assert outcome("fast_could_be_isomorphic", *PAIRS[pair]()) == want


def test_fast_could_be_isomorphic_raises_for_a_directed_graph_as_networkx_does():
    want = outcome("fast_could_be_isomorphic", *PAIRS["two directed"](), backend="networkx")
    assert want == ("NetworkXNotImplemented", "not implemented for directed type")
    with algos_first():
        assert outcome("fast_could_be_isomorphic", *PAIRS["two directed"]()) == want


@pytest.mark.parametrize("name", ["fast_could_be_isomorphic", "faster_could_be_isomorphic"])
@pytest.mark.parametrize(
    ("G1", "G2", "expected"),
    [
        (nx.path_graph(4), nx.path_graph(4), True),
        (nx.path_graph(4), nx.star_graph(3), False),
        (nx.cycle_graph(6), nx.Graph([(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)]), None),
    ],
)
def test_undirected_graphs_are_still_served(name, G1, G2, expected):
    # Two triangles and a 6-cycle share their degrees, not their triangles.
    if expected is None:
        expected = name == "faster_could_be_isomorphic"
    assert outcome(name, G1, G2, backend="networkx") == ("value", expected)
    assert outcome(name, G1, G2, backend="graphblas") == ("value", expected)


@pytest.mark.parametrize("pair", sorted(PAIRS))
def test_faster_could_be_isomorphic_answers_a_directed_graph_as_networkx_does(pair):
    # NetworkX compares degrees only, and does not refuse a directed graph.
    want = outcome("faster_could_be_isomorphic", *PAIRS[pair](), backend="networkx")
    assert want[0] == "value"
    assert outcome("faster_could_be_isomorphic", *PAIRS[pair](), backend="graphblas") == want
