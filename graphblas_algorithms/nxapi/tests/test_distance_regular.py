import networkx as nx
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms import distance_regular

NAMES = ["intersection_array", "is_distance_regular", "is_strongly_regular"]


def outcome(name, G, backend):
    try:
        return getattr(nx, name)(G, backend=backend)
    except nx.NetworkXException as exc:
        return type(exc)


@pytest.mark.parametrize(
    ("G", "expected"),
    [
        (nx.empty_graph(1), ([], [])),
        (nx.complete_graph(5), ([4], [1])),
        (nx.complete_bipartite_graph(3, 3), ([3, 2], [1, 3])),
        (nx.petersen_graph(), ([3, 2], [1, 1])),
        (nx.hypercube_graph(4), ([4, 3, 2, 1], [1, 2, 3, 4])),
        (nx.dodecahedral_graph(), ([3, 2, 1, 1, 1], [1, 1, 1, 2, 3])),
        # NetworkX says no from 26 nodes: it applies a bound on the diameter that fails for cycles.
        (nx.cycle_graph(26), ([2] + [1] * 12, [1] * 12 + [2])),
    ],
)
def test_distance_regular(G, expected):
    assert nx.intersection_array(G, backend="graphblas") == expected
    assert nx.is_distance_regular(G, backend="graphblas") is True
    assert nx.is_strongly_regular(G, backend="graphblas") is (len(expected[0]) == 2)


@pytest.mark.parametrize("budget", [1, distance_regular._BUDGET])
@pytest.mark.parametrize("name", NAMES)
def test_same_as_networkx(name, budget, monkeypatch):
    monkeypatch.setattr(distance_regular, "_BUDGET", budget)
    graphs = [
        nx.Graph(),
        nx.empty_graph(2),
        nx.path_graph(4),
        nx.disjoint_union(nx.cycle_graph(3), nx.cycle_graph(3)),
        nx.Graph([*nx.petersen_graph().edges, *((v, v) for v in range(10))]),
        nx.Graph([(0, 0), (0, 1), (1, 1), (2, 3), (3, 4), (4, 5), (5, 2), (2, 4), (3, 5)]),
        nx.Graph([(0, 0), (0, 1), (1, 2), (1, 3), (2, 2), (3, 3)]),
        nx.circular_ladder_graph(5),
        nx.moebius_kantor_graph(),
        nx.frucht_graph(),
        nx.DiGraph([(0, 1), (1, 0)]),
        *(nx.random_regular_graph(3, 8, seed=seed) for seed in range(20)),
        *(nx.random_regular_graph(4, 9, seed=seed) for seed in range(20)),
    ]
    for G in graphs:
        assert outcome(name, G, "graphblas") == outcome(name, G, "networkx")


def test_the_library_s_exception_is_among_the_others():
    with pytest.raises(ga.exceptions.NotDistanceRegular):
        ga.intersection_array(ga.Graph.from_coo([0], [1], n=3))
