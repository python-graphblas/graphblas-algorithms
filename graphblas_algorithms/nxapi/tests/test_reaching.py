"""Reaching centrality against NetworkX, through the backend.

On a directed graph a node's local value is the share of the other nodes it reaches, a ratio of
counts, so every value is NetworkX's to the bit. On an undirected one it adds `1 / d` for each
node at length `d`: the local value sums NetworkX's terms in its order, so it is NetworkX's to the
bit too, while the global one sums each level's count over its length, within 1e-12 of NetworkX's.
"""

import networkx as nx
import numpy as np
import pytest

from graphblas_algorithms import nxapi
from graphblas_algorithms.algorithms.centrality import reaching

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")


def random_graph(seed):
    """A random graph, directed for an even seed.

    Some have self-loops, isolated nodes, or labels whose order is not the order of their
    numbers; each has an edge.
    """
    rng = np.random.default_rng(seed)
    n = int(rng.choice([2, 3, 5, 8, 13, 30, 60]))
    p = float(rng.choice([0.02, 0.05, 0.1, 0.3, 0.7]))
    G = nx.gnp_random_graph(n, p, seed=int(rng.integers(2**32)), directed=seed % 2 == 0)
    for _ in range(int(rng.choice([0, 0, 1, 3]))):
        u = int(rng.integers(n))
        G.add_edge(u, u)
    G.add_nodes_from(range(n, n + int(rng.choice([0, 0, 1, 3]))))
    if rng.random() < 0.3:
        nodes = [f"v{node}" for node in G]
        H = G.__class__()
        H.add_nodes_from(nodes[i] for i in rng.permutation(len(nodes)))
        H.add_edges_from((f"v{u}", f"v{v}") for u, v in G.edges)
        G = H
    if G.size() == 0:
        G.add_edge(*list(G)[:2])
    return G


def outcome(func, *args, **kwargs):
    try:
        return func(*args, **kwargs)
    except Exception as exc:
        return type(exc), str(exc)


@pytest.mark.parametrize("seed", range(320))
def test_random_graphs_as_networkx(seed):
    G = random_graph(seed)
    expected = nx.global_reaching_centrality(G)
    got = nx.global_reaching_centrality(G, backend="graphblas")
    if G.is_directed():
        assert got == expected
    else:
        assert got == pytest.approx(expected, rel=1e-12)
    for v in list(G)[:12]:
        assert nx.local_reaching_centrality(G, v, backend="graphblas") == (
            nx.local_reaching_centrality(G, v)
        )


@pytest.mark.parametrize("slots", [40, 100, 2**26])
@pytest.mark.parametrize("directed", [False, True])
def test_any_block_size(monkeypatch, slots, directed):
    """40 slots over 30 nodes walk one source per block, 100 three."""
    G = nx.gnp_random_graph(30, 0.08, seed=7, directed=directed)
    expected = nx.global_reaching_centrality(G)
    monkeypatch.setattr(reaching, "_BLOCK_SLOTS", slots)
    assert nx.global_reaching_centrality(G, backend="graphblas") == pytest.approx(
        expected, rel=1e-12
    )


def self_loop_only(cls):
    G = cls()
    G.add_edge(0, 0)
    return G


def isolated_pair(cls):
    G = cls()
    G.add_nodes_from([0, 1])
    return G


ERRORS = {
    "no nodes": (lambda cls: cls(), 0),
    "no edges": (isolated_pair, 0),
    "one node with a self-loop": (self_loop_only, 0),
    "an absent node": (lambda cls: cls([(0, 1)]), 5),
    "an unhashable node": (lambda cls: cls([(0, 1)]), [0]),
    "an absent node, no edges": (isolated_pair, 5),
    "an absent node, one node with a self-loop": (self_loop_only, 5),
}


@pytest.mark.parametrize("case", sorted(ERRORS))
@pytest.mark.parametrize("cls", [nx.Graph, nx.DiGraph])
@pytest.mark.parametrize("name", ["global", "local"])
def test_errors_as_networkx(case, cls, name):
    make, v = ERRORS[case]
    if name == "global":
        expected = outcome(nx.global_reaching_centrality, make(cls))
        got = outcome(nx.global_reaching_centrality, make(cls), backend="graphblas")
    else:
        expected = outcome(nx.local_reaching_centrality, make(cls), v)
        got = outcome(nx.local_reaching_centrality, make(cls), v, backend="graphblas")
    assert got == expected


def test_the_errors_are_networkx_s():
    assert outcome(nx.local_reaching_centrality, nx.DiGraph([(0, 1)]), 5, backend="graphblas") == (
        nx.NodeNotFound,
        "Source 5 not in G",
    )
    assert outcome(nx.global_reaching_centrality, nx.Graph(), backend="graphblas") == (
        nx.NetworkXError,
        "Size of G must be positive",
    )


def test_a_self_loop_beside_other_nodes_is_served():
    G = nx.Graph([(0, 1)])
    G.add_edge(2, 2)
    assert nx.global_reaching_centrality(G, backend="graphblas") == 0.25


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("name", ["global", "local"])
def test_a_weight_is_left_to_networkx(directed, name):
    G = nx.gnp_random_graph(12, 0.3, seed=3, directed=directed)
    for u, v in G.edges:
        G[u][v]["weight"] = 1 + (u * v) % 3
    func = nx.global_reaching_centrality if name == "global" else nx.local_reaching_centrality
    args = (G,) if name == "global" else (G, 0)
    with pytest.raises(NotImplementedError, match="not implemented by 'graphblas'"):
        func(*args, weight="weight", backend="graphblas")
    with nx.config.backend_priority(algos=["graphblas"]):
        assert func(*args, weight="weight") == func(*args, weight="weight", backend="networkx")


def test_given_paths_are_left_to_networkx():
    G = nx.DiGraph([(0, 1), (1, 2)])
    paths = nx.shortest_path(G, source=0)
    with pytest.raises(NotImplementedError, match="not implemented by 'graphblas'"):
        nx.local_reaching_centrality(G, 0, paths=paths, backend="graphblas")


@pytest.mark.parametrize(
    ("func", "args"),
    [
        (nxapi.global_reaching_centrality, ()),
        (nxapi.local_reaching_centrality, (0,)),
    ],
)
def test_a_direct_call_refuses_what_can_run_declines(func, args):
    with pytest.raises(NotImplementedError, match="weighted reaching centrality"):
        func(nx.DiGraph([(0, 1)]), *args, weight="weight")


def test_a_direct_call_refuses_given_paths():
    with pytest.raises(NotImplementedError, match="paths"):
        nxapi.local_reaching_centrality(nx.DiGraph([(0, 1)]), 0, paths={0: [0]})


@pytest.mark.parametrize(
    "make", [lambda cls: cls([(0, 1), (1, 2)]), isolated_pair, self_loop_only, lambda cls: cls()]
)
@pytest.mark.parametrize("cls", [nx.Graph, nx.DiGraph])
def test_a_v_of_none_is_left_to_networkx(cls, make):
    """NetworkX reads None as every source and raises on what it gets back, after its checks."""
    expected = outcome(nx.local_reaching_centrality, make(cls), None)
    assert isinstance(expected, tuple)
    with pytest.raises(NotImplementedError, match="not implemented by 'graphblas'"):
        nx.local_reaching_centrality(make(cls), None, backend="graphblas")
    with nx.config.backend_priority(algos=["graphblas"]):
        assert outcome(nx.local_reaching_centrality, make(cls), None) == expected
    with pytest.raises(NotImplementedError, match="`v` of None"):
        nxapi.local_reaching_centrality(make(cls), None)
    # Any other `v` NetworkX's `G` does not hold, hashable or not, is its NodeNotFound.
    for v in [[1], {}, (1,), "1", float("nan")]:
        G = make(cls)
        assert outcome(nx.local_reaching_centrality, G, v, backend="graphblas") == outcome(
            nx.local_reaching_centrality, G, v
        )


@pytest.mark.parametrize("normalized", [True, False])
def test_normalized_does_not_matter_unweighted(normalized):
    G = nx.gnp_random_graph(20, 0.15, seed=5)
    expected = nx.global_reaching_centrality(G, normalized=normalized)
    got = nx.global_reaching_centrality(G, normalized=normalized, backend="graphblas")
    assert got == pytest.approx(expected, rel=1e-12)
