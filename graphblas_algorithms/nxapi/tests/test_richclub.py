import networkx as nx
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms import nxapi


@pytest.mark.parametrize(
    "G",
    [
        nx.Graph(),
        nx.empty_graph(3),
        nx.path_graph(2),
        nx.star_graph(4),
        nx.complete_graph(5),
        nx.disjoint_union(nx.star_graph(6), nx.complete_graph(4)),
        *(nx.gnp_random_graph(30, p, seed=1) for p in [0.02, 0.1, 0.5]),
        nx.barabasi_albert_graph(60, 3, seed=1),
    ],
)
def test_rich_club_coefficient(G):
    expected = nx.rich_club_coefficient(G, normalized=False, backend="networkx")
    result = nx.rich_club_coefficient(G, normalized=False, seed=42, backend="graphblas")
    assert list(result) == list(expected)
    assert result == pytest.approx(expected)


def test_normalized():
    """The two nodes of degree 3 are joined in 90 of the 110 graphs with these degrees."""
    G = nx.Graph([(0, 1), (0, 2), (3, 4), (3, 5), (0, 3), (6, 7)])
    H = ga.Graph.from_networkx(G)
    result = nx.rich_club_coefficient(H, n_samples=100, seed=1)
    assert result == pytest.approx({0: 1, 1: 110 / 90, 2: 110 / 90}, abs=0.15)


def test_seed():
    H = ga.Graph.from_networkx(nx.karate_club_graph(), weight=None)
    results = [nx.rich_club_coefficient(H, n_samples=5, seed=seed) for seed in (1, 1, 2)]
    assert results[0] == results[1] != results[2]


@pytest.mark.parametrize("G", [nx.star_graph(5), nx.complete_graph(5)])
def test_normalized_where_no_swap_is_possible(G):
    """These are the only graphs with their degrees."""
    result = nx.rich_club_coefficient(G, backend="graphblas")
    assert result == dict.fromkeys(nx.rich_club_coefficient(G, normalized=False), 1)


@pytest.mark.parametrize(
    ("G", "kwargs", "match"),
    [
        (nx.Graph(), {}, "fewer than four nodes"),
        (nx.complete_graph(3), {}, "fewer than four nodes"),
        (nx.empty_graph(4), {}, "fewer than 2 edges"),
        (nx.path_graph(4), {"Q": -1}, "Number of swaps"),
        # One in 19 of the random graphs joins the only two nodes of degree 3, as `seed=1` does
        (nx.Graph([*nx.cycle_graph(90).edges, (0, 45)]), {"seed": 2}, "failed at degree 2"),
    ],
)
def test_normalized_errors(G, kwargs, match):
    with pytest.raises(nx.NetworkXError, match=match):
        nx.rich_club_coefficient(G, **kwargs, backend="graphblas")


def test_no_samples():
    H = ga.Graph.from_networkx(nx.path_graph(4))
    with pytest.raises(ValueError, match="n_samples"):
        nxapi.rich_club_coefficient(H, n_samples=0)
    assert nxapi.rich_club_coefficient(H, normalized=False, n_samples=0)


def test_errors():
    with pytest.raises(nx.NetworkXNotImplemented, match="directed"):
        nx.rich_club_coefficient(nx.DiGraph([(0, 1)]), normalized=False, backend="graphblas")
    with pytest.raises(Exception, match="self loops"):
        nx.rich_club_coefficient(nx.Graph([(0, 0)]), normalized=False, backend="graphblas")
