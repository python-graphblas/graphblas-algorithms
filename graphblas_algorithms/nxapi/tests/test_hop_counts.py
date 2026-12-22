import collections

import graphblas as gb
import networkx as nx
import numpy as np
import pytest
import scipy as sp

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms.shortest_paths import _hop_counts
from graphblas_algorithms.algorithms.shortest_paths._hop_counts import hop_counts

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
    cls = ga.DiGraph if G.is_directed() else ga.Graph
    ids = None if sources is None else np.array(sources, np.uint64)
    got = collections.Counter()
    for d, where, counts in hop_counts(cls.from_networkx(G), ids):
        nodes = np.arange(len(G))[where]
        steps = np.broadcast_to(d, counts.shape)
        found = zip(nodes.tolist(), steps.tolist(), counts.tolist(), strict=True)
        got.update({(v, d): c for v, d, c in found if c})
    assert got == expected


def test_a_long_path_is_left_to_scipy(monkeypatch):
    """A level costs the same however few nodes it has, and here there would be 3000."""
    searches = []
    dijkstra = sp.sparse.csgraph.dijkstra

    def spy(A, *, indices, **kwargs):
        searches.append(len(indices))
        return dijkstra(A, indices=indices, **kwargs)

    monkeypatch.setattr(sp.sparse.csgraph, "dijkstra", spy)
    G = nx.compose(nx.barabasi_albert_graph(200, 4, seed=1), nx.path_graph(range(199, 3000)))
    got = nx.harmonic_centrality(G, sources=[0, 2999], backend="graphblas")
    assert got == pytest.approx(nx.harmonic_centrality(G, sources=[0, 2999]))
    assert searches == [2]


def test_a_batch_given_up_on_bits_is_walked_in_parts(monkeypatch):
    """There is room for the lengths from fewer sources than fit in a batch of bits."""
    if not _hop_counts._CAN_COUNT_BITS:
        pytest.skip("needs NumPy 2.0")
    G = ga.Graph.from_networkx(nx.path_graph(300))
    expected = 301 * 300 * 299 // 3
    sizes = []
    beyond = _hop_counts._beyond

    def spy(depth, G, ids):
        sizes.append(len(ids))
        return beyond(depth, G, ids)

    monkeypatch.setattr(_hop_counts, "_beyond", spy)
    monkeypatch.setattr(_hop_counts, "_LENGTHS", 300 * 100)
    monkeypatch.setattr(_hop_counts, "_PATIENCE", 1)
    monkeypatch.setitem(gb.ss.config, "jit_c_control", "run")  # gives up on bits sooner
    assert _hop_counts.total_hops(G) == expected
    assert sizes == [100, 100, 100]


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
