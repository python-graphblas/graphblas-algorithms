"""betweenness_centrality_subset and its edge form against NetworkX: unweighted."""

import networkx as nx
import pytest

from graphblas_algorithms import nxapi
from graphblas_algorithms.interface import Dispatcher

from .test_betweenness import GRAPHS, assert_matches

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")

NAMES = ["betweenness_centrality_subset", "edge_betweenness_centrality_subset"]


def subsets(G):
    nodes = list(G)
    third = len(nodes) // 3
    return {
        "every node": (nodes, nodes),
        "the same few": (nodes[::2], nodes[::2]),
        "overlapping": (nodes[: 2 * third + 1], nodes[third:]),
        "disjoint": (nodes[::2], nodes[1::2]),
        "no targets": (nodes, []),
    }


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("graph", sorted(GRAPHS))
@pytest.mark.parametrize("shape", list(subsets(nx.path_graph(3))))
@pytest.mark.parametrize("normalized", [True, False])
def test_matches_networkx(name, graph, shape, normalized):
    G = GRAPHS[graph]()
    sources, targets = subsets(G)[shape]
    func = getattr(nx, name)
    got = func(G, sources, targets, normalized=normalized, backend="graphblas")
    assert_matches(got, func(G, sources, targets, normalized=normalized))


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("chunksize", [1, 2, 7, "1 KiB", None, "all"])
def test_any_batch_width_gives_the_answer(name, chunksize):
    G = nx.les_miserables_graph()
    nodes = list(G)
    sources, targets = nodes[:20], nodes[30:]
    func = getattr(nx, name)
    got = func(G, sources, targets, chunksize=chunksize, backend="graphblas")
    assert_matches(got, func(G, sources, targets), rtol=1e-9)


@pytest.mark.parametrize("directed", [True, False])
def test_every_source_and_target_is_betweenness_centrality(directed):
    G = nx.les_miserables_graph()
    if directed:
        G = nx.DiGraph((u, v) if i % 2 else (v, u) for i, (u, v) in enumerate(sorted(G.edges)))
    got = nx.betweenness_centrality_subset(G, G, G, normalized=True, backend="graphblas")
    assert_matches(got, nx.betweenness_centrality(G, backend="graphblas"))
    got = nx.edge_betweenness_centrality_subset(G, G, G, normalized=True, backend="graphblas")
    assert_matches(got, nx.edge_betweenness_centrality(G, backend="graphblas"))


def test_the_edge_form_splits_a_non_targets_dependency_equally():
    """NetworkX's edge form gives 8's predecessors equal shares, where 6 carries 3 of 4 paths."""
    G = nx.Graph([(1, 2), (1, 3), (1, 4), (1, 5), (2, 6), (3, 6), (4, 6), (5, 7), (6, 8)])
    G.add_edges_from([(7, 8), (8, 9), (1, 10), (10, 11), (11, 12), (12, 9)])
    got = nx.edge_betweenness_centrality_subset(G, [1], [9], backend="graphblas")
    assert_matches(got, nx.edge_betweenness_centrality_subset(G, [1], [9]))
    assert got[(6, 8)] == pytest.approx(0.2, rel=1e-12)
    assert got[(7, 8)] == pytest.approx(got[(6, 8)], rel=1e-12)
    # The node form is the fraction of paths: 3 of the 5 pass through 6.
    got = nx.betweenness_centrality_subset(G, [1], [9], backend="graphblas")
    assert got[6] == pytest.approx(0.3)


@pytest.mark.parametrize("name", NAMES)
def test_sources_count_as_often_as_listed_and_absent_targets_are_skipped(name):
    G = nx.path_graph(5)
    func = getattr(nx, name)
    for sources, targets in [([0, 0, 1], [4, 4]), ([0], [4, "absent"])]:
        got = func(G, sources, targets, backend="graphblas")
        assert_matches(got, func(G, sources, targets))
    with pytest.raises(KeyError):
        func(G, ["absent"], [4], backend="graphblas")


@pytest.mark.parametrize("name", NAMES)
def test_declines_weight(name):
    G = nx.cycle_graph(5)
    nx.set_edge_attributes(G, 2.0, "weight")
    for args, kwargs in [(([0], [2]), {"weight": "weight"}), (([0], [2], False, "weight"), {})]:
        reason = Dispatcher.can_run(name, (G, *args), kwargs)
        assert isinstance(reason, str)
        with pytest.raises(NotImplementedError) as direct:
            getattr(nxapi, name)(G, *args, **kwargs)
        assert str(direct.value) == reason
    assert Dispatcher.can_run(name, (G, [0], [2]), {"weight": None}) is True
