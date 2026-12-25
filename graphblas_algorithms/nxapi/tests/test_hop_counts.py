import collections

import graphblas as gb
import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms.shortest_paths import _hop_counts
from graphblas_algorithms.algorithms.shortest_paths._hop_counts import hop_counts
from graphblas_algorithms.tests._graphs import native

# Each has more than 64 nodes, so more than one batch of a word of bits.
GRAPHS = {
    "random": lambda: nx.gnp_random_graph(150, 0.03, seed=1),
    "directed": lambda: nx.gnp_random_graph(150, 0.02, seed=2, directed=True),
    "deep": lambda: nx.path_graph(140),
    "in pieces": lambda: nx.disjoint_union_all([nx.path_graph(3)] * 40),
    "self-loops": lambda: nx.Graph([(i, i) for i in range(70)] + [(0, 1)]),
    "no edges": lambda: nx.empty_graph(70),
}


@pytest.fixture(params=["chosen", "bits", "levels", "scipy"])
def walk(request, monkeypatch):
    """Let the walk be chosen, or have every batch take one of the three."""
    settings = {
        "chosen": {"_MOST_WORDS": 1, "_PATIENCE": 5},
        "bits": {"_MOST_WORDS": 1, "_PATIENCE": 10**9, "_FEWEST_FOR_BITS": 1},
        "levels": {"_CAN_COUNT_BITS": False, "_PATIENCE": 10**9},
        "scipy": {
            "_CAN_COUNT_BITS": False,
            "_PATIENCE": 1,
            "_NODES_PER_LEVEL": 10**9,
            "_LENGTHS": 300,  # a source or two at once
        },
    }
    for name, value in settings[request.param].items():
        monkeypatch.setattr(_hop_counts, name, value)


@pytest.mark.parametrize("name", GRAPHS)
@pytest.mark.parametrize("sources", [None, [5], [3, 0, *range(20, 66)]])
def test_counts_are_those_of_networkx_lengths(name, sources, walk):
    G = GRAPHS[name]()
    if sources is None and name == "random":
        G.add_edge(0, 0)
    expected = collections.Counter(
        (v, d)
        for source in (G if sources is None else sources)
        for v, d in nx.single_source_shortest_path_length(G, source).items()
        if d > 0
    )
    ids = None if sources is None else np.array(sources, np.uint64)
    got = collections.Counter()
    for d, where, counts in hop_counts(native(G), ids):
        nodes = np.arange(len(G))[where]
        steps = np.broadcast_to(d, counts.shape)
        found = zip(nodes.tolist(), steps.tolist(), counts.tolist(), strict=True)
        got.update({(v, d): c for v, d, c in found if c})
    assert got == expected


@pytest.fixture
def searches(monkeypatch):
    """The sources that SciPy is given."""
    given = []
    search = _hop_counts.scipy_levels
    monkeypatch.setattr(
        _hop_counts, "scipy_levels", lambda graph, i: given.append(i) or search(graph, i)
    )
    return given


def test_a_long_path_is_left_to_scipy(searches):
    """A level costs the same however few nodes it has, and here there would be 3000."""
    G = nx.compose(nx.barabasi_albert_graph(200, 4, seed=1), nx.path_graph(range(199, 3000)))
    got = nx.harmonic_centrality(G, sources=[0, 2999], backend="graphblas")
    assert got == pytest.approx(nx.harmonic_centrality(G, sources=[0, 2999]))
    assert searches == [0, 2999]


@pytest.fixture
def walks(monkeypatch):
    """The numbers of sources and of nodes that each walk is given, with bits soon given up."""
    if not _hop_counts._CAN_COUNT_BITS:
        pytest.skip("needs NumPy 2.0")
    given = []
    walk_each = _hop_counts.walk_each

    def spy(G, sources, **kwargs):
        given.append((len(sources), len(G)))
        return walk_each(G, sources, **kwargs)

    monkeypatch.setattr(_hop_counts, "walk_each", spy)
    monkeypatch.setattr(_hop_counts, "_PATIENCE", 1)
    monkeypatch.setitem(gb.ss.config, "jit_c_control", "run")
    return given


def test_a_batch_given_up_on_bits_is_walked_in_parts(monkeypatch, walks):
    """There is room for the lengths from fewer sources than fit in a batch of bits."""
    monkeypatch.setattr(_hop_counts, "_LENGTHS", 300 * 100)
    monkeypatch.setattr(_hop_counts, "_NODES_PER_LEVEL", 1)  # never SciPy
    G = ga.Graph.from_networkx(nx.path_graph(300))
    assert _hop_counts.total_hops(G) == 301 * 300 * 299 // 3
    assert walks == [(100, 300)] * 3


def test_a_deep_graph_is_walked_once_before_scipy(monkeypatch, walks, searches):
    monkeypatch.setattr(_hop_counts, "_LENGTHS", 300 * 100)
    monkeypatch.setattr(_hop_counts, "_NODES_PER_LEVEL", 10_000)  # three levels for 100 sources
    G = ga.Graph.from_networkx(nx.path_graph(300))
    assert _hop_counts.total_hops(G) == 301 * 300 * 299 // 3
    assert walks == [(100, 300)]
    assert searches == [*range(300)]


def test_no_walk_starts_again_to_go_only_as_far(walks, searches):
    """Few sources are walked from at once, and many as bits. Then SciPy is next."""
    G = ga.Graph.from_networkx(nx.path_graph(300))
    for few in ([0, 299], [150]):
        list(hop_counts(G, np.array(few, np.uint64)))
    assert walks == [(2, 300), (1, 300)]
    assert searches == [0, 299, 150]
    walks.clear()
    list(hop_counts(G, np.arange(20, dtype=np.uint64)))
    assert walks == []
    assert searches[3:] == [*range(20)]


def test_a_batch_without_the_deep_sources_is_still_walked(monkeypatch, searches):
    """Only all sources together went as far as the last walk, and SciPy takes them one by one."""
    u = np.r_[np.arange(9), np.arange(10, 309)]  # paths of 10 and of 300 nodes
    G = ga.Graph.from_coo(u, u + 1, n=310)
    monkeypatch.setattr(_hop_counts, "_LENGTHS", 310)  # a source a batch
    list(hop_counts(G, np.array([0, 10], np.uint64)))
    assert searches == [10]


@pytest.mark.parametrize("cls", [ga.Graph, ga.DiGraph])
def test_a_walk_is_given_only_the_pieces_with_its_sources(monkeypatch, walks, cls):
    """Also where the ids of a piece are not next to each other."""
    monkeypatch.setattr(_hop_counts, "_MOST_WORDS", 1)
    monkeypatch.setattr(_hop_counts, "_TOGETHER", 40)
    monkeypatch.setattr(_hop_counts, "_NODES_PER_LEVEL", 1)  # never SciPy
    ids = np.random.default_rng(0).permutation(400)
    paths = ids.reshape(10, 40)
    G = cls.from_coo(paths[:, :-1].ravel(), paths[:, 1:].ravel(), n=400)
    one_way = 10 * 41 * 40 * 39 // 6
    assert _hop_counts.total_hops(G) == (one_way if G.is_directed() else 2 * one_way)
    # The first 64 sources were given up on bits, and are from any of the paths. After them, 40
    # sources are from at most two.
    assert sum(sources for sources, _ in walks) == 400
    assert max(nodes for _, nodes in walks[2:]) <= 80


@pytest.mark.parametrize(
    "func",
    [
        nx.closeness_centrality,
        nx.harmonic_centrality,
        nx.average_shortest_path_length,
        nx.wiener_index,
        nx.hyper_wiener_index,
        nx.global_efficiency,
    ],
)
@pytest.mark.parametrize("weight", [None, 3, 0.1])
def test_equal_weights_match_networkx(func, weight):
    """Every edge weighing the same is served from hop counts."""
    G = nx.connected_watts_strogatz_graph(150, 4, 0.2, seed=3)
    kwargs = {}
    if weight is not None:
        if func is nx.global_efficiency:
            pytest.skip("takes no weight")
        nx.set_edge_attributes(G, weight, "w")
        is_centrality = func in {nx.closeness_centrality, nx.harmonic_centrality}
        kwargs = {"distance" if is_centrality else "weight": "w"}
    expected = func(G, **kwargs)
    assert func(G, **kwargs, backend="graphblas") == pytest.approx(expected, rel=1e-12)
