from collections import Counter

import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga


def edges_of(G):
    rows, cols, _ = G.get_property("U-").to_coo()
    return frozenset(zip(rows.tolist(), cols.tolist(), strict=True))


@pytest.mark.parametrize(
    "G",
    [
        nx.empty_graph(0),
        nx.empty_graph(3),
        nx.path_graph(2),
        nx.disjoint_union(nx.barabasi_albert_graph(200, 3, seed=1), nx.empty_graph(4)),
        nx.gnp_random_graph(40, 0.5, seed=1),
        nx.gnp_random_graph(41, 0.9, seed=1),
        nx.relabel_nodes(nx.karate_club_graph(), str),
    ],
)
def test_rewire_keeps_degrees_and_labels(G):
    H = ga.Graph.from_networkx(G, weight=None)
    before = edges_of(H)
    R = ga.rewire(H, seed=1)
    assert edges_of(H) == before
    assert list(R) == list(G)
    result = nx.Graph(R.to_networkx())
    assert dict(result.degree) == dict(G.degree)
    assert nx.number_of_selfloops(result) == 0
    assert (edges_of(R) != before) == (len(G) > 3)
    assert edges_of(ga.rewire(H, seed=1)) == edges_of(R)
    assert edges_of(ga.rewire(H, 0)) == before


@pytest.mark.parametrize("G", [nx.star_graph(6), nx.complete_graph(6)])
def test_rewire_where_no_swap_is_possible(G):
    H = ga.Graph.from_networkx(G)
    assert edges_of(ga.rewire(H)) == edges_of(H)


def test_rewire_leaves_out_weights_and_self_loops():
    G = nx.cycle_graph(8)
    G.add_edge(0, 0)
    nx.set_edge_attributes(G, 3, "weight")
    R = ga.rewire(ga.Graph.from_networkx(G, weight="weight"), seed=np.random.default_rng(1))
    assert dict(nx.Graph(R.to_networkx()).degree) == dict.fromkeys(range(8), 2)
    assert all(data == {} for *_, data in R.to_networkx().edges(data=True))


@pytest.mark.parametrize(
    ("G", "number", "rounds"),
    [
        (nx.Graph([(0, 1), (2, 3)]), 3, 40),
        (nx.path_graph(5), 7, 40),
        (nx.complement(nx.path_graph(5)), 7, 40),
        (nx.cycle_graph(5), 12, 40),
        (nx.disjoint_union(nx.cycle_graph(4), nx.empty_graph(1)), 3, 100),
    ],
)
def test_rewire_makes_each_graph_equally_often(G, number, rounds):
    """`number` graphs have the degrees of `G`. Chance alone rarely takes chi2 above this bound."""
    H = ga.Graph.from_networkx(G, weight=None)
    seen = Counter(edges_of(ga.rewire(H, rounds, seed=seed)) for seed in range(50 * number))
    assert len(seen) == number
    chi2 = sum((count - 50) ** 2 / 50 for count in seen.values())
    assert chi2 < number - 1 + 4 * (2 * (number - 1)) ** 0.5


def test_rewire_refuses_a_negative_number_of_rounds():
    with pytest.raises(ValueError, match="negative"):
        ga.rewire(ga.Graph.from_networkx(nx.path_graph(4)), -1)


def test_rewire_refuses_a_directed_graph():
    with pytest.raises(TypeError, match="undirected"):
        ga.rewire(ga.DiGraph.from_networkx(nx.DiGraph([(0, 1)])))
