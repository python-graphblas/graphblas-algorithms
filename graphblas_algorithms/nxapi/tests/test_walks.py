import networkx as nx
import pytest

import graphblas_algorithms as ga

GRAPHS = {
    "undirected": nx.gnp_random_graph(20, 0.2, seed=1),
    "directed": nx.gnp_random_graph(20, 0.1, seed=2, directed=True),
    "self-loops, weights": nx.Graph([("a", "b", {"weight": 5}), ("b", "b"), ("c", "c")]),
    "no cycle": nx.DiGraph([(2, 1), (1, 0), (3, 0)]),
    "no edges": nx.empty_graph(3),
}


@pytest.mark.parametrize("name", GRAPHS)
@pytest.mark.parametrize("length", [0, 1, 2, 5, 12])
def test_matches_networkx(name, length):
    G = GRAPHS[name]
    expected = nx.number_of_walks(G, length)
    got = nx.number_of_walks(G, length, backend="graphblas")
    assert list(got) == list(expected)
    assert {u: dict(row) for u, row in got.items()} == expected


def test_counts_up_to_the_limit():
    """Two nodes with a self-loop each and edges both ways double their counts at each step."""
    G = nx.complete_graph(2, create_using=nx.DiGraph)
    G.add_edges_from([(0, 0), (1, 1)])
    assert nx.number_of_walks(G, 63, backend="graphblas")[0][1] == 2**62
    with pytest.raises(OverflowError):
        nx.number_of_walks(G, 64, backend="graphblas")


def test_a_count_that_fits_is_not_refused_for_a_loose_bound():
    """The hub has many edges in, and the walks to it stay few."""
    G = nx.DiGraph([(0, 0), (0, 1), (1, 0), (1, 1)])
    G.add_edges_from((i, "hub") for i in range(100, 200))
    assert nx.number_of_walks(G, 60, backend="graphblas")[0][1] == 2**59


@pytest.mark.parametrize(("G", "length"), [(nx.path_graph(3), -1), (nx.Graph(), 2)])
def test_errors_match_networkx(G, length):
    with pytest.raises((ValueError, nx.NetworkXError)) as theirs:
        nx.number_of_walks(G, length)
    with pytest.raises(type(theirs.value)) as ours:
        nx.number_of_walks(G, length, backend="graphblas")
    assert str(ours.value) == str(theirs.value)


@pytest.mark.parametrize("length", [0.0, 2.0, 2.5])
def test_a_length_that_is_not_an_integer(length):
    for backend in ("networkx", "graphblas"):
        with pytest.raises(ValueError, match=r"must be an integer|Inexact"):
            nx.number_of_walks(nx.empty_graph(2), length, backend=backend)


@pytest.mark.parametrize("n", [0, 3])
def test_the_library_refuses_a_negative_length(n):
    G = ga.Graph.from_networkx(nx.path_graph(n))
    with pytest.raises(ValueError, match="length must not be negative; got -1"):
        ga.number_of_walks(G, -1)
    assert ga.number_of_walks(G, 0).nvals == ga.number_of_walks(G, 1).nrows == n


def test_the_library_returns_a_matrix_of_the_walks_there_are():
    G = ga.DiGraph.from_networkx(GRAPHS["no cycle"])
    assert ga.number_of_walks(G, 2).nvals == 1
    assert ga.number_of_walks(G, 3).nvals == 0
