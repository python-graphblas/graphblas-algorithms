import collections

import networkx as nx
import numpy as np
import pytest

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


@pytest.fixture(params=["chosen", "bits", "frontier"])
def walk(request, monkeypatch):
    """Let the walk be chosen, or have every batch take one of the two."""
    monkeypatch.setattr(_hop_counts, "_MOST_WORDS", 1)
    monkeypatch.setattr(_hop_counts, "_PATIENCE", 5)
    if request.param == "bits":
        monkeypatch.setattr(
            _hop_counts,
            "_frontier_levels",
            lambda A, ids: _hop_counts._bit_levels(_hop_counts._with_diagonal(A.T.new()), ids),
        )
    elif request.param == "frontier":
        monkeypatch.setattr(_hop_counts, "_CAN_COUNT_BITS", False)


@pytest.mark.parametrize("name", GRAPHS)
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("sources", [None, [3, 0, *range(20, 66)]])
def test_counts_are_those_of_networkx_lengths(name, reverse, sources, walk):
    G = GRAPHS[name]()
    if sources is None and name == "random":
        G.add_edge(0, 0)
    H = G.reverse() if reverse and G.is_directed() else G
    expected = collections.Counter(
        (v, d)
        for source in (G if sources is None else sources)
        for v, d in nx.single_source_shortest_path_length(H, source).items()
        if d > 0
    )
    cls = ga.DiGraph if G.is_directed() else ga.Graph
    ids = None if sources is None else np.array(sources, np.uint64)
    got = collections.Counter()
    for d, where, counts in hop_counts(cls.from_networkx(G), ids, reverse=reverse):
        nodes = np.arange(len(G))[where]
        got.update({(v, d): c for v, c in zip(nodes.tolist(), counts.tolist(), strict=True) if c})
    assert got == expected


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
