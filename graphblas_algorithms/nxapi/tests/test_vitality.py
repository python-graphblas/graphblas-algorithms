import functools
import math

import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms.shortest_paths import _hop_counts


def weighted(G, *weights):
    for i, (_u, _v, d) in enumerate(G.edges(data=True)):
        d["weight"] = weights[i % len(weights)]
    return G


GRAPHS = {
    "undirected": nx.connected_watts_strogatz_graph(70, 4, 0.2, seed=1),
    "directed": nx.gnp_random_graph(70, 0.08, seed=2, directed=True),
    "cut nodes, self-loops": nx.Graph([*nx.barbell_graph(4, 2).edges, (0, 0), (4, 4)]),
    "an isolated node": nx.disjoint_union(nx.cycle_graph(5), nx.empty_graph(1)),
    "two pieces": nx.disjoint_union(nx.cycle_graph(4), nx.path_graph(3)),
    "directed path": nx.path_graph(4, create_using=nx.DiGraph),
    "two nodes": nx.path_graph(2),
    "equal weights": weighted(nx.cycle_graph(6), 2.5),
    "equal weights that add up past 2**63": weighted(nx.complete_graph(5), 2**62),
    "weights": weighted(nx.gnp_random_graph(15, 0.4, seed=3), 1, 4, 2, 7),
    "directed weights": weighted(nx.gnp_random_graph(12, 0.5, seed=4, directed=True), 3, 1, 2),
}


@pytest.fixture(params=[True, False], ids=["bits", "one at a time"])
def can_count_bits(request, monkeypatch):
    if request.param:
        pytest.importorskip("numpy", minversion="2.0")
    monkeypatch.setattr(ga.algorithms.vitality, "_CAN_COUNT_BITS", request.param)
    monkeypatch.setattr(_hop_counts, "_CAN_COUNT_BITS", request.param)


@functools.cache
def _in_networkx(name):
    return nx.closeness_vitality(GRAPHS[name], weight=_weight(name))


def _weight(name):
    return "weight" if "weights" in name else None


@pytest.mark.parametrize("name", GRAPHS)
def test_matches_networkx(name, can_count_bits):
    G, weight, expected = GRAPHS[name], _weight(name), _in_networkx(name)
    got = nx.closeness_vitality(G, weight=weight, backend="graphblas")
    assert list(got) == list(expected)
    assert dict(got) == pytest.approx(expected, rel=1e-9, nan_ok=True)
    for v in [*list(G)[:3], "absent"]:
        kwargs = {"node": v, "weight": weight, "wiener_index": 100}
        one = nx.closeness_vitality(G, **kwargs, backend="graphblas")
        assert one == pytest.approx(nx.closeness_vitality(G, **kwargs), rel=1e-9, nan_ok=True)


@pytest.mark.parametrize("words", [1, 2])
def test_small_blocks_give_the_same_answer(monkeypatch, words):
    """The bits of 70 nodes need two words; with one, each node is taken in turn."""
    G = ga.Graph.from_networkx(GRAPHS["undirected"])
    expected = ga.closeness_vitality(G)
    monkeypatch.setattr(ga.algorithms.vitality, "_BLOCK_WORDS", words)
    assert ga.closeness_vitality(G).isequal(expected)
    nodes = [5, 2, 69]
    some = ga.closeness_vitality(G, nodes)
    assert some.nvals == 3
    np.testing.assert_array_equal(some[nodes].new().to_dense(), expected[nodes].new().to_dense())


@pytest.mark.parametrize("n", [0, 1])
@pytest.mark.parametrize("wiener_index", [None, 3])
def test_fewer_than_two_nodes(n, wiener_index):
    """The null graph has no Wiener index, and it is what one node leaves behind."""
    G = nx.empty_graph(n)
    if n == 0 and wiener_index is not None:
        assert nx.closeness_vitality(G, wiener_index=wiener_index, backend="graphblas") == {}
        return
    with pytest.raises(nx.NetworkXPointlessConcept) as theirs:
        nx.closeness_vitality(G, wiener_index=wiener_index)
    with pytest.raises(nx.NetworkXPointlessConcept) as ours:
        nx.closeness_vitality(G, wiener_index=wiener_index, backend="graphblas")
    assert str(ours.value) == str(theirs.value)


@pytest.mark.parametrize("n", [0, 1, 3])
def test_no_nodes_to_remove(n):
    result = ga.closeness_vitality(ga.Graph.from_networkx(nx.path_graph(n)), [], wiener_index=3)
    assert (result.size, result.nvals) == (n, 0)


def test_a_cut_node_gets_minus_infinity():
    assert nx.closeness_vitality(nx.path_graph(3), node=1, backend="graphblas") == -math.inf
