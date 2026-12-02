"""betweenness_centrality against NetworkX: unweighted, from every node or a sample of `k`."""

import math
import random

import networkx as nx
import pytest
from graphblas import binary

from graphblas_algorithms import algorithms, nxapi
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.interface import Dispatcher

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


@pytest.mark.parametrize("graph", ["path", "K3,3"])
def test_matches_networkx_on_the_graphs_its_bipartite_tests_use(graph):
    """`bipartite.betweenness_centrality` scales this answer; here the values are the true ones."""
    G = {"path": nx.path_graph(4), "K3,3": nx.complete_bipartite_graph(3, 3)}[graph]
    got = nx.betweenness_centrality(G, normalized=False, backend="graphblas")
    assert_matches(got, nx.betweenness_centrality(G, normalized=False))


def test_a_sink_scores_exactly_zero():
    """`49 * (1 / 49)` rounds below 1, so a sink reached by 49 paths would show a residue."""
    G = nx.DiGraph([("s", i) for i in range(49)] + [(i, "t") for i in range(49)])
    got = nx.betweenness_centrality(G, normalized=False, backend="graphblas")
    assert got["t"] == 0.0
    assert_matches(got, nx.betweenness_centrality(G, normalized=False))


@pytest.mark.parametrize(
    ("args", "kwargs"),
    [((), {"weight": "weight"}), ((None, True, "weight"), {}), ((3,), {"weight": "weight"})],
    ids=["weight", "weight by position", "weight with k"],
)
def test_declines_weight(args, kwargs):
    G = nx.cycle_graph(5)
    nx.set_edge_attributes(G, 2.0, "weight")
    reason = Dispatcher.can_run("betweenness_centrality", (G, *args), kwargs)
    assert isinstance(reason, str)
    with pytest.raises(NotImplementedError) as direct:
        nxapi.betweenness_centrality(G, *args, **kwargs)
    assert str(direct.value) == reason


def test_serves_k_of_every_node():
    """NetworkX reads `k == len(G)` as every node, and then draws nothing from `seed`."""
    G = nx.cycle_graph(5)
    assert Dispatcher.can_run("betweenness_centrality", (G,), {"k": 5, "seed": 1}) is True
    assert Dispatcher.can_run("betweenness_centrality", (G,), {"weight": None}) is True
    got = nx.betweenness_centrality(G, k=5, seed=1, backend="graphblas")
    assert_matches(got, nx.betweenness_centrality(G, k=5, seed=1))
    seed = random.Random(3)
    state = seed.getstate()
    nx.betweenness_centrality(G, k=5, seed=seed, backend="graphblas")
    assert seed.getstate() == state


def assert_sampled_matches(got, want, rtol=1e-12):
    """As `assert_matches`, with NaN where NetworkX has NaN: a lone source's 0 / 0."""
    got, want = dict(got), dict(want)
    assert got.keys() == want.keys()
    assert {k for k, v in got.items() if math.isnan(v)} == {
        k for k, v in want.items() if math.isnan(v)
    }
    assert_matches(
        {k: v for k, v in got.items() if not math.isnan(v)},
        {k: v for k, v in want.items() if not math.isnan(v)},
        rtol,
    )


SAMPLED = {
    "path": lambda: nx.path_graph(9),
    "star": lambda: nx.star_graph(6),
    "karate": nx.karate_club_graph,
    "florentine": nx.florentine_families_graph,
    "disconnected": lambda: nx.Graph([(0, 1), (1, 2), (3, 4), (4, 5)]),
    "self-loops": lambda: nx.Graph([(0, 0), (0, 1), (1, 1), (1, 2), (2, 3)]),
    "string labels": lambda: nx.Graph([("z", "m"), ("z", "a"), ("m", "q"), ("a", "q")]),
    "two nodes joined": lambda: nx.Graph([(0, 1)]),
    "three nodes": lambda: nx.path_graph(3),
    "directed path": lambda: nx.path_graph(6, create_using=nx.DiGraph),
    "directed gnm": lambda: nx.gnm_random_graph(60, 180, seed=2, directed=True),
    "asymmetric": lambda: nx.DiGraph([("a", "b"), ("a", "c"), ("b", "c"), ("c", "d"), ("d", "a")]),
}


def ks(G):
    n = len(G)
    return sorted({k for k in [1, 2, 3, n // 2, n - 1, n] if 0 < k <= n})


def seeds():
    """An int, and a Random NetworkX draws from as given: each side gets its own copy."""
    return [(7, 7), (random.Random(11), random.Random(11))]


@pytest.mark.parametrize("name", sorted(SAMPLED))
@pytest.mark.parametrize("normalized", [True, False])
@pytest.mark.parametrize("endpoints", [True, False])
def test_k_sources_match_networkx(name, normalized, endpoints):
    """The same sample from the same `seed`, and the same Random state after it."""
    G = SAMPLED[name]()
    kwargs = {"normalized": normalized, "endpoints": endpoints}
    for k in ks(G):
        assert Dispatcher.can_run("betweenness_centrality", (G,), {"k": k}) is True
        for mine, theirs in seeds():
            got = nx.betweenness_centrality(G, k, **kwargs, seed=mine, backend="graphblas")
            want = nx.betweenness_centrality(G, k, **kwargs, seed=theirs)
            assert_sampled_matches(got, want)
            if isinstance(mine, random.Random):
                assert mine.getstate() == theirs.getstate()


@pytest.mark.parametrize("name", sorted(SAMPLED))
@pytest.mark.parametrize("normalized", [True, False])
def test_edges_of_k_sources_match_networkx(name, normalized):
    G = SAMPLED[name]()
    for k in ks(G):
        assert Dispatcher.can_run("edge_betweenness_centrality", (G,), {"k": k}) is True
        for mine, theirs in seeds():
            got = nx.edge_betweenness_centrality(G, k, normalized, seed=mine, backend="graphblas")
            want = nx.edge_betweenness_centrality(G, k, normalized, seed=theirs)
            assert_matches(got, want)
            if isinstance(mine, random.Random):
                assert mine.getstate() == theirs.getstate()


def test_a_lone_source_is_nan_without_endpoints():
    """NetworkX scales a lone sampled source by `1 / 0` taken as NaN; the others are finite."""
    G = nx.path_graph(5)
    for normalized in [True, False]:
        got = nx.betweenness_centrality(G, 1, normalized, seed=4, backend="graphblas")
        want = nx.betweenness_centrality(G, 1, normalized, seed=4)
        [source] = [node for node, value in want.items() if math.isnan(value)]
        assert math.isnan(got[source])
        assert_sampled_matches(got, want)


def test_a_sample_counts_its_sources_apart_without_endpoints():
    """Without endpoints a source is no target of its own paths, so it has its own scale."""
    G = nx.path_graph(7)
    for normalized in [True, False]:
        got = nx.betweenness_centrality(G, 3, normalized, seed=5, backend="graphblas")
        want = nx.betweenness_centrality(G, 3, normalized, seed=5)
        sources = random.Random(5).sample(list(G), 3)
        assert any(want[node] > 0 for node in sources)
        assert_sampled_matches(got, want)


@pytest.mark.parametrize("name", ["betweenness_centrality", "edge_betweenness_centrality"])
@pytest.mark.parametrize("k", [6, -1, 0, 2.5])
def test_a_k_networkx_cannot_draw_or_scale_raises_as_there(name, k):
    """More than `n` or fewer than 0 fail NetworkX's draw, 0 its scale, a float its draw."""
    G = nx.path_graph(5)

    def outcome(backend):
        try:
            getattr(nx, name)(G, k=k, seed=1, backend=backend)
        except Exception as exc:
            return type(exc), str(exc)
        return None

    want = outcome("networkx")
    assert want is not None
    assert outcome("graphblas") == want


@pytest.mark.parametrize("name", ["betweenness_centrality", "edge_betweenness_centrality"])
def test_seed_none_draws_from_the_module_s_random(name):
    """Both draw from the `random` module's state, so seeding it gives the same sample."""
    G = nx.karate_club_graph()
    random.seed(17)
    got = getattr(nx, name)(G, k=10, backend="graphblas")
    random.seed(17)
    assert_matches(got, getattr(nx, name)(G, k=10))


def test_direct_calls_draw_from_an_int_seed():
    G = nx.karate_club_graph()
    got = nxapi.betweenness_centrality(G, k=10, seed=3, endpoints=True)
    assert_matches(got, nx.betweenness_centrality(G, k=10, seed=3, endpoints=True))
    got = nxapi.edge_betweenness_centrality(G, k=10, seed=3)
    assert_matches(got, nx.edge_betweenness_centrality(G, k=10, seed=3))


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
    assert set(got) == {(3, 1), (1, 1), (1, 0), (0, 2)}  # the keys a lookup finds; any order
    assert_matches(got, nx.edge_betweenness_centrality(G, normalized=False))
    D = nx.DiGraph([(3, 1), (1, 3), (1, 1), (1, 0)])
    got = nx.edge_betweenness_centrality(D, normalized=False, backend="graphblas")
    assert_matches(got, nx.edge_betweenness_centrality(D, normalized=False))
    assert set(got) == set(D.edges)


@pytest.mark.parametrize(
    ("args", "kwargs"),
    [((), {"weight": "weight"}), ((None, True, "weight"), {}), ((3,), {"weight": "weight"})],
    ids=["weight", "weight by position", "weight with k"],
)
def test_edges_decline_weight(args, kwargs):
    G = nx.cycle_graph(5)
    nx.set_edge_attributes(G, 2.0, "weight")
    reason = Dispatcher.can_run("edge_betweenness_centrality", (G, *args), kwargs)
    assert isinstance(reason, str)
    with pytest.raises(NotImplementedError) as direct:
        nxapi.edge_betweenness_centrality(G, *args, **kwargs)
    assert str(direct.value) == reason


def test_edges_serve_k_of_every_node():
    """NetworkX draws all `n` here, which moves a Random it is given, and scales as for all."""
    G = nx.cycle_graph(5)
    assert Dispatcher.can_run("edge_betweenness_centrality", (G,), {"k": 5, "seed": 1}) is True
    got = nx.edge_betweenness_centrality(G, k=5, seed=1, backend="graphblas")
    assert_matches(got, nx.edge_betweenness_centrality(G, k=5, seed=1))
    assert_matches(got, nx.edge_betweenness_centrality(G))
    mine, theirs = random.Random(3), random.Random(3)
    nx.edge_betweenness_centrality(G, k=5, seed=mine, backend="graphblas")
    nx.edge_betweenness_centrality(G, k=5, seed=theirs)
    assert mine.getstate() == theirs.getstate() != random.Random(3).getstate()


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


def test_the_kernel_bounds_its_default_batch(batches, monkeypatch):
    from graphblas_algorithms.algorithms.centrality import betweenness

    G = nx.karate_club_graph()
    monkeypatch.setattr(betweenness, "_BATCH_BUDGET", 5 * betweenness._BYTES_PER_PAIR * len(G))
    got = algorithms.betweenness_centrality(to_graph(G))
    assert batches == [5] * 6 + [4]
    whole = algorithms.betweenness_centrality(to_graph(G), chunksize=len(G))
    assert batches[-1] == len(G)
    assert_matches(to_graph(G).vector_to_dict(got), to_graph(G).vector_to_dict(whole))


@pytest.mark.parametrize(
    ("chunksize", "widths"), [("all", [34]), (None, [34]), (10, [10, 10, 10, 4])]
)
def test_the_wrapper_passes_its_batch_through(batches, monkeypatch, chunksize, widths):
    """Its own budget, not the kernel's: "all" is every source even where the kernel's is less."""
    from graphblas_algorithms.algorithms.centrality import betweenness

    monkeypatch.setattr(betweenness, "_BATCH_BUDGET", 5 * betweenness._BYTES_PER_PAIR * 34)
    nxapi.betweenness_centrality(nx.karate_club_graph(), chunksize=chunksize)
    assert batches == widths
