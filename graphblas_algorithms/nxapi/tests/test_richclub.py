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


def test_normalized_is_not_supported():
    G = ga.Graph.from_networkx(nx.path_graph(4))
    with pytest.raises(NotImplementedError, match="normalized=True"):
        nxapi.rich_club_coefficient(G)


def test_errors():
    with pytest.raises(nx.NetworkXNotImplemented, match="directed"):
        nx.rich_club_coefficient(nx.DiGraph([(0, 1)]), normalized=False, backend="graphblas")
    with pytest.raises(Exception, match="self loops"):
        nx.rich_club_coefficient(nx.Graph([(0, 0)]), normalized=False, backend="graphblas")
