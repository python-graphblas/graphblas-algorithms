"""Distance regularity against NetworkX: the answers, and that the same graphs raise."""

import itertools

import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms import nxapi
from graphblas_algorithms.algorithms import distance_regular
from graphblas_algorithms.interface import Dispatcher

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")

NAMES = ["intersection_array", "is_distance_regular", "is_strongly_regular"]


def outcome(name, G, backend):
    try:
        if backend == "graphblas" and Dispatcher.can_run(name, (G,), {}) is not True:
            # A graph that is not regular is left to NetworkX in a dispatched call; ask the
            # wrapper itself for its answer.
            value = getattr(nxapi, name)(G)
        else:
            value = getattr(nx, name)(G, backend=backend)
    except NotImplementedError:
        raise
    except Exception as exc:
        # Which of NetworkX's two messages a graph raises depends on the order of its pairs,
        # which is not part of the answer; the exception type is.
        if name == "intersection_array" and isinstance(exc, nx.NetworkXError):
            return "raised", type(exc)
        return "raised", type(exc), str(exc)
    if name == "intersection_array":
        assert type(value) is tuple
        assert all(type(x) is int for part in value for x in part)
    else:
        assert type(value) is bool
    return "value", value


def same_as_networkx(G):
    got = {name: outcome(name, G, "graphblas") for name in NAMES}
    want = {name: outcome(name, G, "networkx") for name in NAMES}
    assert got == want
    return got["intersection_array"]


def reordered(G, first):
    """`G` with the nodes `first` placed first in its node order."""
    H = nx.Graph()
    H.add_nodes_from(first)
    H.add_nodes_from(G)
    H.add_edges_from(G.edges)
    return H


def hamming(d, q):
    G = nx.complete_graph(q)
    for _ in range(d - 1):
        G = nx.cartesian_product(G, nx.complete_graph(q))
    return nx.convert_node_labels_to_integers(G)


def johnson(n, k):
    nodes = [frozenset(c) for c in itertools.combinations(range(n), k)]
    G = nx.Graph()
    G.add_nodes_from(nodes)
    G.add_edges_from((a, b) for a, b in itertools.combinations(nodes, 2) if len(a & b) == k - 1)
    return G


DISTANCE_REGULAR = {
    "one node": (lambda: nx.empty_graph(1), ([], [])),
    "K2": (lambda: nx.complete_graph(2), ([1], [1])),
    "K5": (lambda: nx.complete_graph(5), ([4], [1])),
    "C5": (lambda: nx.cycle_graph(5), ([2, 1], [1, 1])),
    "C6": (lambda: nx.cycle_graph(6), ([2, 1, 1], [1, 1, 2])),
    "C25, within NetworkX's diameter bound": (lambda: nx.cycle_graph(25), None),
    "K3,3": (lambda: nx.complete_bipartite_graph(3, 3), ([3, 2], [1, 3])),
    "petersen": (nx.petersen_graph, ([3, 2], [1, 1])),
    "Q4": (lambda: nx.hypercube_graph(4), ([4, 3, 2, 1], [1, 2, 3, 4])),
    "dodecahedral": (nx.dodecahedral_graph, ([3, 2, 1, 1, 1], [1, 1, 1, 2, 3])),
    "heawood": (nx.heawood_graph, ([3, 2, 2], [1, 1, 3])),
    "Hamming(3, 3)": (lambda: hamming(3, 3), ([6, 4, 2], [1, 2, 3])),
    "Johnson(6, 3)": (lambda: johnson(6, 3), ([9, 4, 1], [1, 4, 9])),
    "Paley(13)": (lambda: nx.Graph(nx.paley_graph(13).to_undirected()), ([6, 3], [1, 3])),
    "hoffman-singleton": (nx.hoffman_singleton_graph, ([7, 6], [1, 1])),
    "self-loops on every node": (
        lambda: nx.Graph([*nx.petersen_graph().edges, *((v, v) for v in range(10))]),
        None,
    ),
}


@pytest.mark.parametrize("graph", list(DISTANCE_REGULAR))
def test_distance_regular(graph):
    make, expected = DISTANCE_REGULAR[graph]
    G = make()
    got = same_as_networkx(G)
    assert got[0] == "value"
    if expected is not None:
        assert got[1] == expected
    nodes = list(G)
    np.random.default_rng(0).shuffle(nodes)
    same_as_networkx(reordered(G, nodes))


NOT_DISTANCE_REGULAR = {
    "two nodes": lambda: nx.empty_graph(2),  # not connected
    "path": lambda: nx.path_graph(4),  # not regular
    "two triangles": lambda: nx.disjoint_union(nx.cycle_graph(3), nx.cycle_graph(3)),
    "a self-loop on one node": lambda: nx.Graph([(0, 1), (1, 2), (2, 0), (0, 0)]),
    "C26, past NetworkX's diameter bound": lambda: nx.cycle_graph(26),
    "circular ladder": lambda: nx.circular_ladder_graph(5),
    "frucht": nx.frucht_graph,
    "moebius-kantor": nx.moebius_kantor_graph,
    "a wide circular ladder": lambda: nx.circular_ladder_graph(40),
    # The same ladder in another node order.
    "a wide circular ladder, reordered": lambda: reordered(
        nx.circular_ladder_graph(40), [0, 41, 2]
    ),
    "torus": lambda: nx.grid_2d_graph(5, 5, periodic=True),
    # Regular, with counts that differ, and not connected.
    "two circular ladders": lambda: nx.disjoint_union(
        nx.circular_ladder_graph(5), nx.circular_ladder_graph(5)
    ),
    # Pairs at the largest distance NetworkX allows (18 for 120 nodes) with the same `c` and
    # different `b`, and pairs farther apart (20), in two orders.
    "a wide circulant, counts differing at the bound": lambda: reordered(
        nx.circulant_graph(120, [2, 3]), [0, 52, 53, 60]
    ),
    "a wide circulant, a pair too far apart first": lambda: reordered(
        nx.circulant_graph(120, [2, 3]), [0, 52, 60, 53]
    ),
}


@pytest.mark.parametrize("graph", list(NOT_DISTANCE_REGULAR))
def test_not_distance_regular(graph):
    got = same_as_networkx(NOT_DISTANCE_REGULAR[graph]())
    assert got == ("raised", nx.NetworkXError)


@pytest.mark.parametrize("seed", range(40))
def test_random_regular_graphs_in_random_orders(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(4, 40))
    k = int(rng.integers(2, min(n, 7)))
    G = nx.random_regular_graph(k, n + (n * k) % 2, seed=seed)
    same_as_networkx(G)
    for _ in range(3):
        nodes = list(G)
        rng.shuffle(nodes)
        same_as_networkx(reordered(G, nodes))


@pytest.mark.parametrize("seed", range(20))
def test_distance_regular_graphs_changed_by_an_edge(seed):
    rng = np.random.default_rng(seed)
    G = [nx.petersen_graph, nx.heawood_graph, lambda: nx.hypercube_graph(4)][seed % 3]()
    G = nx.convert_node_labels_to_integers(G)
    G.remove_edge(*list(G.edges)[int(rng.integers(G.number_of_edges()))])
    same_as_networkx(G)
    G.add_edge(*rng.choice(len(G), 2, replace=False).tolist())
    same_as_networkx(G)


def test_strongly_regular():
    for G in [
        nx.petersen_graph(),
        nx.cycle_graph(5),
        nx.complete_bipartite_graph(3, 3),
        johnson(6, 2),
    ]:
        assert nx.is_strongly_regular(G, backend="graphblas") is True
        same_as_networkx(G)
    for G in [nx.complete_graph(5), nx.hypercube_graph(3), nx.empty_graph(1), nx.path_graph(3)]:
        assert nxapi.is_strongly_regular(G) is False
        same_as_networkx(G)


def test_the_null_graph():
    G = nx.Graph()
    for name in NAMES:
        assert outcome(name, G, "graphblas") == (
            "raised",
            nx.NetworkXPointlessConcept,
            "Graph has no nodes.",
        )
    same_as_networkx(G)


def test_small_blocks(monkeypatch):
    monkeypatch.setattr(distance_regular, "_BUDGET", 1)
    for G in [nx.petersen_graph(), nx.hypercube_graph(4), nx.circular_ladder_graph(40)]:
        same_as_networkx(G)


def test_ids_not_in_node_order():
    import graphblas as gb

    H = reordered(nx.circular_ladder_graph(40), [0, 41, 2])
    nodes = list(H)
    for seed in range(3):
        ids = np.random.default_rng(seed).permutation(len(nodes)).tolist()
        key_to_id = dict(zip(nodes, ids, strict=True))
        rows = [key_to_id[u] for u, v in H.edges] + [key_to_id[v] for u, v in H.edges]
        cols = [key_to_id[v] for u, v in H.edges] + [key_to_id[u] for u, v in H.edges]
        A = gb.Matrix.from_coo(rows, cols, True, nrows=len(nodes), ncols=len(nodes))
        G = ga.Graph(A, key_to_id=key_to_id)
        assert list(G.to_networkx()) == nodes
        with pytest.raises(nx.NetworkXError):
            nxapi.intersection_array(G)
        P = nx.petersen_graph()
        key_to_id = dict(zip(P, np.random.default_rng(seed).permutation(10).tolist(), strict=True))
        rows = [key_to_id[u] for u, v in P.edges] + [key_to_id[v] for u, v in P.edges]
        cols = [key_to_id[v] for u, v in P.edges] + [key_to_id[u] for u, v in P.edges]
        G = ga.Graph(gb.Matrix.from_coo(rows, cols, True, nrows=10, ncols=10), key_to_id=key_to_id)
        assert nxapi.intersection_array(G) == ([3, 2], [1, 1])


def test_directed_raises_as_in_networkx():
    G = nx.DiGraph([(0, 1), (1, 0)])
    for name in NAMES:
        with pytest.raises(nx.NetworkXNotImplemented, match="not implemented for directed type"):
            getattr(nx, name)(G, backend="graphblas")
        with pytest.raises(nx.NetworkXNotImplemented, match="not implemented for directed type"):
            getattr(nx, name)(G, backend="networkx")
        with pytest.raises(nx.NetworkXNotImplemented, match="not implemented for directed type"):
            getattr(nxapi, name)(ga.DiGraph.from_networkx(G))


def test_multigraphs_are_left_to_networkx():
    G = nx.MultiGraph([(0, 1), (1, 2), (2, 0)])
    for name in NAMES:
        assert isinstance(Dispatcher.can_run(name, (G,), {}), str)
