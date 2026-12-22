"""Betweenness of nodes and edges by number of edges, against NetworkX."""

import random
from itertools import combinations

import networkx as nx
import pytest
from graphblas import binary

from graphblas_algorithms import algorithms, nxapi
from graphblas_algorithms.classes.digraph import to_graph

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")


def assert_matches(got, want, rtol=1e-12):
    """The two sum the same terms in another order, so to a tolerance scaled by the values."""
    got, want = dict(got), dict(want)
    assert got.keys() == want.keys()
    assert all(type(value) is float for value in got.values())
    scale = max((abs(v) for v in want.values()), default=1.0) or 1.0
    # `not <=` so that a NaN, which `max` can skip, is a disagreement.
    off = {k: (got[k], want[k]) for k in want if not abs(got[k] - want[k]) <= rtol * scale}
    assert not off, f"{len(off)} of {len(want)} differ: {dict(list(off.items())[:5])}"


def plus_node(G, node):
    G.add_node(node)
    return G


GRAPHS = {
    "empty": nx.Graph,
    "one node": lambda: nx.empty_graph(1),
    "two nodes joined": lambda: nx.Graph([(0, 1)]),
    "two nodes apart": lambda: nx.empty_graph(2),
    "path": lambda: nx.path_graph(7),
    "complete": lambda: nx.complete_graph(5),
    "star": lambda: nx.star_graph(6),
    "cycle": lambda: nx.cycle_graph(7),
    # With K3,3 and P4 below, the graphs NetworkX's bipartite betweenness is tested on.
    "C4": lambda: nx.cycle_graph(4),
    "K2,4": lambda: nx.complete_bipartite_graph(2, 4),
    "ladder": lambda: nx.ladder_graph(4),
    "krackhardt kite": nx.krackhardt_kite_graph,
    "florentine": nx.florentine_families_graph,
    "disconnected": lambda: nx.Graph([(0, 1), (1, 2), (3, 4), (4, 5)]),
    "isolated node": lambda: plus_node(nx.path_graph(3), 9),
    "self-loops": lambda: nx.Graph([(0, 0), (0, 1), (1, 1), (1, 2), (2, 3)]),
    "string labels": lambda: nx.Graph([("z", "m"), ("z", "a"), ("m", "q"), ("a", "q")]),
    "directed path": lambda: nx.path_graph(4, create_using=nx.DiGraph),
    "directed star": lambda: nx.star_graph(4, create_using=nx.DiGraph),
    "directed cycle": lambda: nx.cycle_graph(6, create_using=nx.DiGraph),
    "directed self-loops": lambda: nx.DiGraph([(0, 0), (0, 1), (1, 2), (2, 2), (2, 0)]),
    "directed disconnected": lambda: nx.DiGraph([(0, 1), (2, 3), (3, 4)]),
    "asymmetric": lambda: nx.DiGraph([("a", "b"), ("a", "c"), ("b", "c"), ("c", "d"), ("d", "a")]),
}


@pytest.mark.parametrize("name", sorted(GRAPHS))
@pytest.mark.parametrize("normalized", [True, False])
@pytest.mark.parametrize("endpoints", [True, False])
def test_matches_networkx(name, normalized, endpoints):
    G = GRAPHS[name]()
    kwargs = {"normalized": normalized, "endpoints": endpoints}
    got = nx.betweenness_centrality(G, **kwargs, backend="graphblas")
    assert_matches(got, nx.betweenness_centrality(G, **kwargs))


@pytest.mark.parametrize("name", sorted(GRAPHS))
@pytest.mark.parametrize("normalized", [True, False])
def test_edges_match_networkx(name, normalized):
    G = GRAPHS[name]()
    got = nx.edge_betweenness_centrality(G, normalized=normalized, backend="graphblas")
    assert_matches(got, nx.edge_betweenness_centrality(G, normalized=normalized))


@pytest.mark.parametrize("normalized", [True, False])
@pytest.mark.parametrize("endpoints", [True, False])
def test_les_miserables(endpoints, normalized):
    G = nx.les_miserables_graph()
    kwargs = {"endpoints": endpoints, "normalized": normalized}
    got = nx.betweenness_centrality(G, **kwargs, backend="graphblas")
    assert_matches(got, nx.betweenness_centrality(G, **kwargs))


@pytest.mark.parametrize("normalized", [True, False])
@pytest.mark.parametrize("directed", [True, False])
def test_edges_of_les_miserables(directed, normalized):
    G = nx.les_miserables_graph()
    if directed:
        # Each edge one way, alternating, so some pairs are joined and others not.
        G = nx.DiGraph((u, v) if i % 2 else (v, u) for i, (u, v) in enumerate(sorted(G.edges)))
    got = nx.edge_betweenness_centrality(G, normalized=normalized, backend="graphblas")
    assert_matches(got, nx.edge_betweenness_centrality(G, normalized=normalized))


@pytest.mark.parametrize("chunksize", [1, 2, 7, 64, "1 KiB", "1 MiB", None, "all"])
def test_any_batch_width_gives_the_answer(chunksize):
    G = nx.les_miserables_graph()
    got = nx.betweenness_centrality(G, chunksize=chunksize, backend="graphblas")
    assert_matches(got, nx.betweenness_centrality(G), rtol=1e-9)
    got = nx.edge_betweenness_centrality(G, chunksize=chunksize, backend="graphblas")
    assert_matches(got, nx.edge_betweenness_centrality(G), rtol=1e-9)


def test_the_sources_add_up_to_the_whole():
    """The kernel takes a list of sources; two halves of the nodes sum to all of them."""
    G = to_graph(nx.les_miserables_graph())
    nodes = list(G)
    whole = algorithms.betweenness_centrality(G)
    halves = algorithms.betweenness_centrality(G, nodes[:30], chunksize=7)
    halves(binary.plus) << algorithms.betweenness_centrality(G, nodes[30:])
    assert_matches(G.vector_to_dict(halves), G.vector_to_dict(whole))


def test_a_sink_scores_exactly_zero():
    """`49 * (1 / 49)` rounds below 1, so a sink reached by 49 paths would show a residue."""
    G = nx.DiGraph([("s", i) for i in range(49)] + [(i, "t") for i in range(49)])
    got = nx.betweenness_centrality(G, normalized=False, backend="graphblas")
    assert got["t"] == 0.0
    assert_matches(got, nx.betweenness_centrality(G, normalized=False))


@pytest.mark.parametrize("name", ["betweenness_centrality", "edge_betweenness_centrality"])
@pytest.mark.parametrize("graph", ["krackhardt kite", "disconnected", "asymmetric", "self-loops"])
@pytest.mark.parametrize("normalized", [True, False])
def test_a_sample_of_sources(name, graph, normalized):
    """NetworkX's sample, its scale, its errors and the state it leaves a Random in."""
    G = GRAPHS[graph]()
    n = len(G)

    def outcome(k, backend):
        seed = random.Random(3)
        try:
            scores = getattr(nx, name)(G, k, normalized, seed=seed, backend=backend)
        except Exception as exc:
            return {}, type(exc), seed.getstate()
        return dict(scores), None, seed.getstate()

    for k in (-1, 0, 1, 2, n - 1, n, n + 1, 2.5):
        got, *rest = outcome(k, "graphblas")
        want, *want_rest = outcome(k, "networkx")
        assert got == pytest.approx(want, rel=1e-12, nan_ok=True)
        assert rest == want_rest


def test_a_sample_with_endpoints_and_an_int_seed():
    G = nx.karate_club_graph()
    kwargs = {"k": 10, "seed": 3, "endpoints": True}
    want = nx.betweenness_centrality(G, **kwargs)
    assert_matches(nx.betweenness_centrality(G, **kwargs, backend="graphblas"), want)
    assert_matches(nxapi.betweenness_centrality(G, **kwargs), want)


def diamonds(k):
    """`k` diamonds end to end: `2**k` shortest paths from one end to the other."""
    G = nx.Graph()
    for i in range(k):
        top = 3 * i
        G.add_edges_from([(top, top + 1), (top, top + 2), (top + 1, top + 3), (top + 2, top + 3)])
    return G


@pytest.mark.parametrize("k", [64, 70])
def test_path_counts_past_two_to_the_63_on_a_chain_of_diamonds(k):
    got = nx.betweenness_centrality(diamonds(k), backend="graphblas")
    assert_matches(got, nx.betweenness_centrality(diamonds(k)))


def test_path_counts_past_two_to_the_63_on_a_grid():
    """A 40 x 40 grid's counts pass 2**63; its scores are finite, positive and symmetric."""
    got = nx.betweenness_centrality(nx.grid_2d_graph(40, 40), backend="graphblas")
    scale = max(got.values())
    assert all(0 < value < float("inf") for value in got.values())
    for (i, j), value in got.items():
        for image in ((j, i), (39 - i, j), (i, 39 - j)):
            assert abs(got[image] - value) <= 1e-12 * scale


def test_edge_path_counts_past_two_to_the_63_on_a_grid():
    """The grid's edge scores are finite, positive and symmetric too."""
    got = nx.edge_betweenness_centrality(nx.grid_2d_graph(40, 40), backend="graphblas")
    scale = max(got.values())
    assert all(0 < value < float("inf") for value in got.values())

    def flip(node):
        i, j = node
        return (39 - i, j)

    for (u, v), value in got.items():
        image = got.get((flip(u), flip(v)), got.get((flip(v), flip(u))))
        assert abs(image - value) <= 1e-12 * scale


def test_edges_are_named_as_networkx_names_them():
    """Each undirected edge once, from its end first in node order; self-loops at 0.0."""
    G = nx.Graph([(3, 1), (1, 1), (1, 0), (0, 2)])
    got = nx.edge_betweenness_centrality(G, normalized=False, backend="graphblas")
    assert set(got) == {(3, 1), (1, 1), (1, 0), (0, 2)}
    assert_matches(got, nx.edge_betweenness_centrality(G, normalized=False))
    D = nx.DiGraph([(3, 1), (1, 3), (1, 1), (1, 0)])
    got = nx.edge_betweenness_centrality(D, normalized=False, backend="graphblas")
    assert_matches(got, nx.edge_betweenness_centrality(D, normalized=False))
    assert set(got) == set(D.edges)


@pytest.fixture
def batches(monkeypatch):
    """The width of every batch the kernel walks."""
    from graphblas_algorithms.algorithms.centrality import betweenness

    widths = []
    real = betweenness._forward

    def spy(A, batch):
        widths.append(len(batch))
        return real(A, batch)

    monkeypatch.setattr(betweenness, "_forward", spy)
    return widths


@pytest.mark.parametrize("name", ["betweenness_centrality", "edge_betweenness_centrality"])
@pytest.mark.parametrize(
    ("chunksize", "widths"),
    [
        ("all", [34]),
        (None, [34]),
        (10, [10, 10, 10, 4]),
        ("1 GiB", [34]),
        ("5 rows", [5] * 6 + [4]),
    ],
)
def test_chunksize_bounds_a_batch(batches, name, chunksize, widths):
    from graphblas_algorithms.algorithms.centrality import betweenness

    G = nx.karate_club_graph()
    if chunksize == "5 rows":
        edges = name == "edge_betweenness_centrality"
        pair = betweenness._EDGE_BYTES_PER_PAIR if edges else betweenness._BYTES_PER_PAIR
        chunksize = f"{5 * pair * len(G)} B"
    getattr(algorithms, name)(to_graph(G), chunksize=chunksize)
    getattr(nxapi, name)(G, chunksize=chunksize)
    assert batches == widths * 2


@pytest.mark.parametrize("directed", [False, True])
def test_an_estimate_from_a_sample_is_right_on_average(directed):
    """The mean over every sample of 2 of 6 nodes is exact, and no seed can be a lucky one."""
    G = nx.gnp_random_graph(6, 0.5, seed=2, directed=directed)
    H = to_graph(G)

    def mean(score, **options):
        samples = [score(H, sources, **options) for sources in combinations(G, 2)]
        return sum(sample.to_dense(0) * (6 / 2) for sample in samples) / len(samples)

    shares = mean(algorithms.betweenness_centrality) / (5 * 4)
    assert_matches(enumerate(shares.tolist()), nx.betweenness_centrality(G))
    shares = mean(algorithms.betweenness_centrality, endpoints=True) / (6 * 5)
    assert_matches(enumerate(shares.tolist()), nx.betweenness_centrality(G, endpoints=True))
    shares = mean(algorithms.edge_betweenness_centrality) / (6 * 5)
    got = {edge: shares[edge].item() for edge in G.edges}
    assert_matches(got, nx.edge_betweenness_centrality(G))
