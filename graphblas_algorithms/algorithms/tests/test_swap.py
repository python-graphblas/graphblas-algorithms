from collections import Counter
from itertools import combinations

import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga


def edges_of(G):
    rows, cols, _ = G.get_property("U-").to_coo()
    return frozenset(zip(rows.tolist(), cols.tolist(), strict=True))


@pytest.mark.parametrize(
    "G",
    [
        nx.empty_graph(0),
        nx.empty_graph(3),
        nx.path_graph(2),
        nx.disjoint_union(nx.barabasi_albert_graph(200, 3, seed=1), nx.empty_graph(4)),
        nx.gnp_random_graph(40, 0.5, seed=1),
        nx.gnp_random_graph(41, 0.9, seed=1),
        nx.relabel_nodes(nx.karate_club_graph(), str),
    ],
)
def test_rewire_keeps_degrees_and_labels(G):
    H = ga.Graph.from_networkx(G, weight=None)
    before = edges_of(H)
    R = ga.rewire(H, seed=1)
    assert edges_of(H) == before
    assert list(R) == list(G)
    result = nx.Graph(R.to_networkx())
    assert dict(result.degree) == dict(G.degree)
    assert nx.number_of_selfloops(result) == 0
    assert (edges_of(R) != before) == (len(G) > 3)
    assert edges_of(ga.rewire(H, seed=1)) == edges_of(R)
    assert edges_of(ga.rewire(H, 0)) == before


@pytest.mark.parametrize(
    "G",
    [
        nx.path_graph(300),
        nx.random_labeled_tree(300, seed=1),
        nx.watts_strogatz_graph(300, 4, 0),
        nx.grid_2d_graph(15, 20),
        nx.barabasi_albert_graph(300, 3, seed=1),
        nx.gnm_random_graph(300, 250, seed=1),  # in many pieces
        nx.gnp_random_graph(30, 0.8, seed=1),
    ],
)
def test_rewire_keeps_the_components(G):
    H = ga.Graph.from_networkx(G)
    R = ga.rewire(H, connected=True, seed=1)
    assert list(R) == list(G)
    result = nx.Graph(R.to_networkx())
    assert dict(result.degree) == dict(G.degree)
    pieces = {frozenset(piece) for piece in nx.connected_components(G)}
    assert {frozenset(piece) for piece in nx.connected_components(result)} == pieces
    assert edges_of(ga.rewire(H, connected=True, seed=1)) == edges_of(R)
    kept = len(edges_of(H) & edges_of(R)) / G.number_of_edges()
    assert kept < max(0.15, 1.2 * nx.density(G))  # also where the paths are long


def test_rewire_keeps_the_components_of_a_dense_graph():
    G = nx.disjoint_union(nx.gnp_random_graph(12, 0.9, seed=1), nx.path_graph(2))
    H = ga.Graph.from_networkx(G)
    results = [ga.rewire(H, connected=True, seed=seed) for seed in range(5)]
    assert all(R.has_edge(12, 13) for R in results)
    assert len(set(map(edges_of, results))) > 1  # one may be the graph itself: there are only 75


@pytest.mark.parametrize("connected", [False, True])
@pytest.mark.parametrize("G", [nx.star_graph(6), nx.complete_graph(6), nx.path_graph(2)])
def test_rewire_where_no_swap_is_possible(G, connected):
    for few in [G, nx.empty_graph(0), nx.empty_graph(3)]:
        H = ga.Graph.from_networkx(few)
        assert edges_of(ga.rewire(H, connected=connected)) == edges_of(H)


def test_rewire_leaves_out_weights_and_self_loops():
    G = nx.cycle_graph(8)
    G.add_edge(0, 0)
    nx.set_edge_attributes(G, 3, "weight")
    R = ga.rewire(ga.Graph.from_networkx(G, weight="weight"), seed=np.random.default_rng(1))
    assert dict(nx.Graph(R.to_networkx()).degree) == dict.fromkeys(range(8), 2)
    assert all(data == {} for *_, data in R.to_networkx().edges(data=True))


@pytest.mark.parametrize(
    ("G", "number", "rounds"),
    [
        (nx.Graph([(0, 1), (2, 3)]), 3, 40),
        (nx.path_graph(5), 7, 40),
        (nx.complement(nx.path_graph(5)), 7, 40),
        (nx.cycle_graph(5), 12, 40),
        (nx.disjoint_union(nx.cycle_graph(4), nx.empty_graph(1)), 3, 100),
    ],
)
def test_rewire_makes_each_graph_equally_often(G, number, rounds):
    """`number` graphs have the degrees of `G`. Chance alone rarely takes chi2 above this bound."""
    H = ga.Graph.from_networkx(G, weight=None)
    seen = Counter(edges_of(ga.rewire(H, rounds, seed=seed)) for seed in range(50 * number))
    assert len(seen) == number
    chi2 = sum((count - 50) ** 2 / 50 for count in seen.values())
    assert chi2 < number - 1 + 4 * (2 * (number - 1)) ** 0.5


@pytest.mark.parametrize(
    ("edges", "number"),
    [
        ([(0, 1), (1, 2), (2, 3), (3, 4)], 6),  # not a triangle and an edge
        ([(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)], 12),
        ([(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 0)], 7),
        ([(0, 1), (1, 2), (2, 0), (0, 3), (3, 4), (4, 0)], 3),  # two triangles that share a node
        ([(0, 1), (1, 2), (0, 3), (3, 4), (0, 5)], 12),
        ([(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)], 60),
    ],
)
def test_rewire_makes_each_connected_graph_equally_often(edges, number):
    """As above. Each of many copies of the graph is a component, and is rewired by itself."""
    copies, n = 50 * number, 6
    one, other = (
        (np.array(edges)[:, None, :] + n * np.arange(copies)[None, :, None]).reshape(-1, 2).T
    )
    R = ga.rewire(ga.Graph.from_coo(one, other, n=n * copies), connected=True, seed=1)
    seen = [set() for _ in range(copies)]
    for u, v in edges_of(R):
        seen[u // n].add((u % n, v % n))
    seen = Counter(map(frozenset, seen))
    assert len(seen) == number
    chi2 = sum((count - 50) ** 2 / 50 for count in seen.values())
    assert chi2 < number - 1 + 4 * (2 * (number - 1)) ** 0.5


@pytest.mark.parametrize(
    ("G", "number"), [(nx.path_graph(4), 2), (nx.path_graph(5), 6), (nx.cycle_graph(4), 3)]
)
def test_rewire_makes_each_path_or_cycle_equally_often(G, number):
    """Two neighbors in a path swap places only if the edge between them is the root."""
    G = ga.Graph.from_networkx(G)
    # One at a time: among many components, their edges come in another order
    seen = Counter(
        edges_of(ga.rewire(G, 30, connected=True, seed=seed)) for seed in range(30 * number)
    )
    assert len(seen) == number
    chi2 = sum((count - 30) ** 2 / 30 for count in seen.values())
    assert chi2 < number - 1 + 4 * (2 * (number - 1)) ** 0.5


class EvenCoin(np.random.Generator):
    """All components share the coin for the kind of root, which here falls on each side in turn."""

    coin = 0

    def integers(self, low, *args, **kwargs):
        if low == 2:
            self.coin ^= 1
            return self.coin
        return super().integers(low, *args, **kwargs)


def test_a_round_is_as_likely_to_lead_back():
    """Which is why all connected graphs are equally likely in the end, however long it takes."""
    n, copies = 6, 2000
    degrees = [3, 3, 2, 2, 1, 1]
    edges = list(combinations(range(n), 2))
    graphs = [
        graph
        for graph in combinations(edges, sum(degrees) // 2)
        if np.bincount(np.ravel(graph), minlength=n).tolist() == degrees
        and nx.is_connected(nx.Graph(graph))
    ]
    assert len(graphs) == 16
    number = {frozenset(graph): i for i, graph in enumerate(graphs)}
    rng = EvenCoin(np.random.PCG64(1))
    offset = n * np.arange(copies)[:, None]
    steps = np.zeros((16, 16))
    for i, graph in enumerate(graphs):
        rows, cols = np.array(graph).T
        G = ga.Graph.from_coo((rows + offset).ravel(), (cols + offset).ravel(), n=n * copies)
        for _ in range(4):
            found = [[] for _ in range(copies)]
            for u, v in edges_of(ga.rewire(G, 1, connected=True, seed=rng)):
                found[u // n].append((u % n, v % n))
            for graph_found in found:
                steps[i, number[frozenset(graph_found)]] += 1
    there, back = steps[np.triu_indices(16, 1)], steps.T[np.triu_indices(16, 1)]
    seen = there + back > 20
    z2 = (there - back)[seen] ** 2 / (there + back)[seen]
    assert seen.sum() > 40
    assert z2.mean() < 1 + 4 * (2 / seen.sum()) ** 0.5


def test_rewire_refuses_a_negative_number_of_rounds():
    with pytest.raises(ValueError, match="negative"):
        ga.rewire(ga.Graph.from_networkx(nx.path_graph(4)), -1)


def test_rewire_refuses_a_directed_graph():
    with pytest.raises(TypeError, match="undirected"):
        ga.rewire(ga.DiGraph.from_networkx(nx.DiGraph([(0, 1)])))
