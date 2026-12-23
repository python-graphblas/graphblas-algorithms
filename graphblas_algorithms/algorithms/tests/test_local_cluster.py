import networkx as nx
import numpy as np
import pytest
from graphblas import Matrix, Vector

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms.community import local


def groups(result):
    members = result.members
    return [set(members[i, :].new().to_coo()[0].tolist()) for i in range(members.nrows)]


def random_graph(seed, n=40):
    """Groups that stand out, with weights, self-loops, a hub and three nodes without edges."""
    rng = np.random.default_rng(seed)
    group = np.arange(n) // 10
    chance = np.where(group[:, None] == group, 0.5, 0.05)
    chance[0] = 0.5
    chance[-3:] = chance[:, -3:] = 0
    r, c = np.nonzero(np.triu(rng.random((n, n)) < chance))
    return ga.Graph.from_coo(r, c, rng.choice([0.5, 1.0, 3.0], len(r)), n=n)


@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize("seed", range(4))
def test_groups_are_as_promised(seed, weighted):
    G = random_graph(seed)
    if not weighted:
        G = ga.Graph(G.matrix, weight=None)
    n = len(G)
    for size in [1, 5, 12, 10**15]:
        result = ga.local_cluster(G, range(n), size)
        assert result.members.dtype == "BOOL"
        assert result.members.shape == (n, n)
        conductance = result.conductance.to_dense(np.nan)
        for i, group in enumerate(groups(result)):
            assert i in group
            assert len(group) <= size
            if G.degree(i) == 0:
                assert group == {i}
                assert np.isnan(conductance[i])
            else:
                S = result.members[i, :].new()
                expected = ga.conductance(G, S, weighted=True)
                assert conductance[i] == pytest.approx(expected, abs=1e-12)


def test_the_least_conductance_of_the_first_nodes_in_an_order():
    G = random_graph(5)
    links, volumes, _ = local._links_and_volumes(G)
    total = volumes.sum()
    A = G.get_property("offdiag")
    order = np.random.default_rng(0).permutation(np.flatnonzero(volumes))
    every = [
        ga.conductance(G, G.list_to_vector(order[:size].tolist()), weighted=True)
        for size in range(1, len(order))
    ]
    for size in range(1, len(order)):
        count, least = local._sweep(A, order[:size], links, volumes, total)
        assert least == pytest.approx(min(every[:size]))
        assert every[count - 1] == pytest.approx(least)
    # All of the graph is not a group
    assert local._sweep(A, order, links, volumes, total)[0] < len(order)


def test_finds_a_clique_from_each_of_its_nodes():
    G = ga.Graph.from_networkx(nx.ring_of_cliques(10, 8))
    result = ga.local_cluster(G, range(80), 14)
    assert groups(result) == [set(range(i // 8 * 8, i // 8 * 8 + 8)) for i in range(80)]
    np.testing.assert_allclose(result.conductance.to_dense(), 2 / 58)


@pytest.mark.parametrize("scale", [1, 1e-9, 1e9])
def test_weights_alone_make_the_groups(scale):
    """All nodes are joined, and those of a group more closely."""
    group = np.arange(30) // 10
    A = np.where(group[:, None] == group, 10.0, 0.1)
    np.fill_diagonal(A, 0)
    G = ga.Graph.from_dense(A * scale, missing_value=0)
    found = groups(ga.local_cluster(G, range(30), 15))
    assert found == [set(range(i // 10 * 10, i // 10 * 10 + 10)) for i in range(30)]


def test_no_edge_leaves_a_component():
    H = nx.disjoint_union(nx.complete_graph(5), nx.gnp_random_graph(50, 0.2, seed=1))
    result = ga.local_cluster(ga.Graph.from_networkx(H), [2], 20)
    assert groups(result) == [set(range(5))]
    assert result.conductance.to_dense().tolist() == [0]


def test_a_hub_gets_past_its_neighbors():
    """A search as for the other nodes would stop at the hub, which has 1,000 cliques around it."""
    H = nx.disjoint_union_all([nx.complete_graph(4)] * 1000)
    H.add_edges_from(("hub", i) for i in range(0, 4000, 4))
    G = ga.Graph.from_networkx(H)
    hub = G.list_to_ids(["hub"])[0]
    P = Matrix.from_coo([0], [hub], 1.0, nrows=1, ncols=len(G))
    assert local._push(G, P, 1.0, 0.85, Vector.from_dense([500.0])).nvals == 1
    assert ga.local_cluster(G, ["hub"], 10).members.nvals > 1


def test_seeds_as_a_matrix():
    G = ga.Graph.from_networkx(nx.ring_of_cliques(10, 8))
    # An entry of 0 is no seed
    seeds = Matrix.from_coo([0, 0, 1, 1], [1, 5, 17, 40], [1, 1, 1, 0], nrows=2, ncols=80)
    result = ga.local_cluster(G, seeds, 14)
    assert groups(result) == [set(range(8)), set(range(16, 24))]


def test_many_seeds_are_done_in_parts(monkeypatch):
    G = random_graph(7)
    expected = ga.local_cluster(G, range(40), 8)
    monkeypatch.setattr(local, "_ENTRIES_PER_CHUNK", 1000)
    result = ga.local_cluster(G, range(40), 8)
    assert result.members.isequal(expected.members)
    assert result.conductance.isclose(expected.conductance)
    assert result.conductance.nvals == 37  # three nodes have no edges


def test_names_and_the_same_seed_twice():
    H = nx.relabel_nodes(nx.ring_of_cliques(4, 5), lambda i: f"n{i}")
    G = ga.Graph.from_networkx(H)
    result = ga.local_cluster(G, ["n7", "n7"], 8)
    ids, _ = result.members[0, :].new().to_coo(values=False)
    assert G.list_to_keys(ids) == ["n5", "n6", "n7", "n8", "n9"]
    assert groups(result)[0] == groups(result)[1]


def test_small_and_empty():
    G = ga.Graph.from_coo([0], [1], n=3)
    members, conductance = ga.local_cluster(G, [0, 2], 5)
    assert members.to_dense(False).tolist() == [[True, False, False], [False, False, True]]
    assert conductance.isequal(Vector.from_coo([0], [1.0], size=2))
    members, conductance = ga.local_cluster(G, [], 5)
    assert members.shape == (0, 3)
    assert conductance.size == 0
    loop = ga.Graph.from_coo([0], [0], n=1)
    assert ga.local_cluster(loop, [0], 5).conductance.nvals == 0
    nothing = ga.Graph(Matrix(int, 0, 0))
    assert ga.local_cluster(nothing, [], 5).members.shape == (0, 0)


def test_bad_arguments():
    G = ga.Graph.from_coo([0, 1], [1, 2])
    with pytest.raises(ValueError, match="size must be at least 1"):
        ga.local_cluster(G, [0], 0)
    with pytest.raises(KeyError):
        ga.local_cluster(G, [9], 2)
    with pytest.raises(TypeError, match="seeds must be a list"):
        ga.local_cluster(G, Vector.from_coo([0], [1], size=3), 2)
    for size in [2.0, None]:
        with pytest.raises(TypeError):
            ga.local_cluster(G, [0], size)
    for weights in [[1, -1], [1, np.nan], [1, np.inf], [np.inf, np.inf], [1e308, 1e308]]:
        with pytest.raises(ValueError, match="weights"):
            ga.local_cluster(ga.Graph.from_coo([0, 1], [1, 2], weights), [0], 2)


def test_an_edge_of_weight_0_leads_nowhere():
    G = ga.Graph.from_coo([0, 1, 1], [1, 2, 3], [0.0, 1.0, 1.0])
    members, conductance = ga.local_cluster(G, [0, 2], 4)
    assert members[0, :].new().to_coo()[0].tolist() == [0]
    assert conductance.to_coo()[0].tolist() == [1]
