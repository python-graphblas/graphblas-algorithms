"""betweenness_centrality_subset against NetworkX, and its edge form against listed paths.

NetworkX's edge form splits the dependency of a node that is not a target equally among its
predecessors, not by their path counts, so it is no reference for the fraction of paths.
"""

import itertools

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


def expected(name, G, sources, targets, *, normalized=False):
    if name == "betweenness_centrality_subset":
        return nx.betweenness_centrality_subset(G, sources, targets, normalized=normalized)
    shares = dict.fromkeys(G.edges(), 0.0)
    for s in sources:
        for t in set(targets) & set(G):
            if s == t or not nx.has_path(G, s, t):
                continue
            paths = list(nx.all_shortest_paths(G, s, t))
            for path in paths:
                for u, v in itertools.pairwise(path):
                    shares[(u, v) if (u, v) in shares else (v, u)] += 1 / len(paths)
    n = len(G)
    scale = 1 / max(n * (n - 1), 1) if normalized else 1 if G.is_directed() else 0.5
    return {edge: scale * share for edge, share in shares.items()}


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("graph", sorted(GRAPHS))
@pytest.mark.parametrize("shape", list(subsets(nx.path_graph(3))))
@pytest.mark.parametrize("normalized", [True, False])
def test_scores(name, graph, shape, normalized):
    G = GRAPHS[graph]()
    sources, targets = subsets(G)[shape]
    got = getattr(nx, name)(G, sources, targets, normalized=normalized, backend="graphblas")
    assert_matches(got, expected(name, G, sources, targets, normalized=normalized))


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("chunksize", [1, 2, 7, "1 KiB", None, "all"])
def test_any_batch_width_gives_the_answer(name, chunksize):
    G = nx.les_miserables_graph()
    nodes = list(G)
    sources, targets = nodes[:20], nodes[30:]
    got = getattr(nx, name)(G, sources, targets, chunksize=chunksize, backend="graphblas")
    assert_matches(got, expected(name, G, sources, targets), rtol=1e-9)


@pytest.mark.parametrize("directed", [True, False])
def test_every_source_and_target_is_betweenness_centrality(directed):
    G = nx.les_miserables_graph()
    if directed:
        G = nx.DiGraph((u, v) if i % 2 else (v, u) for i, (u, v) in enumerate(sorted(G.edges)))
    got = nx.betweenness_centrality_subset(G, G, G, normalized=True, backend="graphblas")
    assert_matches(got, nx.betweenness_centrality(G, backend="graphblas"))
    got = nx.edge_betweenness_centrality_subset(G, G, G, normalized=True, backend="graphblas")
    assert_matches(got, nx.edge_betweenness_centrality(G, backend="graphblas"))


def test_an_edge_gets_its_share_of_the_paths():
    """3 of the 5 paths take (6, 8) and 1 takes (7, 8); NetworkX's edge form says 0.2 for both."""
    G = nx.Graph([(1, 2), (1, 3), (1, 4), (1, 5), (2, 6), (3, 6), (4, 6), (5, 7), (6, 8)])
    G.add_edges_from([(7, 8), (8, 9), (1, 10), (10, 11), (11, 12), (12, 9)])
    got = nx.edge_betweenness_centrality_subset(G, [1], [9], backend="graphblas")
    assert got[(6, 8)] == pytest.approx(0.3)
    assert got[(7, 8)] == pytest.approx(0.1)
    # The node form agrees, in NetworkX too.
    got = nx.betweenness_centrality_subset(G, [1], [9], backend="graphblas")
    assert got[6] == pytest.approx(0.3)


@pytest.mark.parametrize("directed", [True, False])
@pytest.mark.parametrize("seed", range(5))
def test_the_edge_form_against_listed_paths(directed, seed):
    G = nx.gnm_random_graph(14, 26, seed=seed, directed=directed)
    sources, targets = [0, 1, 2, 3], [3, 4, 5, 6, 7]
    got = nx.edge_betweenness_centrality_subset(G, sources, targets, backend="graphblas")
    assert_matches(got, expected("edge_betweenness_centrality_subset", G, sources, targets))


@pytest.mark.parametrize("name", NAMES)
def test_sources_count_as_often_as_listed_and_absent_targets_are_skipped(name):
    G = nx.path_graph(5)
    func = getattr(nx, name)
    for sources, targets in [([0, 0, 1], [4, 4]), ([0], [4, "absent"])]:
        got = func(G, sources, targets, backend="graphblas")
        assert_matches(got, expected(name, G, sources, targets))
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
