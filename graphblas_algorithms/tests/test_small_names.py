"""Small names, each against NetworkX's answer to the same call."""

import random

import numpy as np
import pytest
from graphblas import Matrix, Vector

import graphblas_algorithms as ga
from graphblas_algorithms import linalg  # noqa: F401
from graphblas_algorithms.interface import Dispatcher
from graphblas_algorithms.tests._approx import matched

nx = pytest.importorskip("networkx")


def outcome(call):
    try:
        return call()
    except (nx.NetworkXException, ValueError) as exc:
        return type(exc), str(exc)


def random_graph(rng, create_using=nx.Graph, *, weighted=False):
    G = create_using()
    n = rng.randrange(7)
    nodes = rng.sample(range(100), n)  # ids that do not follow the labels
    G.add_nodes_from(nodes)
    for _ in range(rng.randrange(3 * n + 1) if n else 0):
        u, v = rng.choice(nodes), rng.choice(nodes)
        G.add_edge(u, v, **({"weight": rng.randrange(1, 5)} if weighted else {}))
    return G


def calls(name, G, *args, **kwargs):
    """NetworkX's answer, and ours for our graph and for a converted copy."""
    func = getattr(nx, name, None) or getattr(nx.tree.mst, name)
    expected = outcome(lambda: func(G, *args, backend="networkx", **kwargs))
    ours = Dispatcher.convert_from_nx(G, name=name, preserve_edge_attrs=True)
    return (
        expected,
        outcome(lambda: func(ours, *args, **kwargs)),
        outcome(lambda: func(G, *args, backend="graphblas", **kwargs)),
    )


def test_is_edge_cover():
    rng = random.Random(1)
    for _ in range(100):
        G = random_graph(rng)
        nodes = [*G, 101]
        cover = [(rng.choice(nodes), rng.choice(nodes)) for _ in range(rng.randrange(6))]
        # NetworkX only looks at what is in the items
        for pairs in (cover, dict.fromkeys(cover), [(*edge, 1) for edge in cover]):
            expected, native, converted = calls("is_edge_cover", G, pairs)
            assert native == converted == expected


def test_is_edge_cover_reads_a_matrix_by_its_rows():
    G = ga.Graph.from_edges(["a", "b"], ["b", "c"])
    assert nx.is_edge_cover(G, G.matrix)
    assert not nx.is_edge_cover(G, ga.maximal_matching(G))  # a or c is left


def test_is_connected_dominating_set():
    rng = random.Random(2)
    for _ in range(300):
        G = random_graph(rng)
        nodes = [*G, 101]
        chosen = rng.sample(nodes, rng.randrange(len(nodes) + 1))
        expected, native, converted = calls("is_connected_dominating_set", G, chosen)
        assert native == converted == expected


@pytest.mark.parametrize("weight", ["weight", None])
@pytest.mark.parametrize("create_using", [nx.Graph, nx.DiGraph])
def test_adjacency_spectrum(create_using, weight):
    rng = random.Random(3)
    for _ in range(50):
        G = random_graph(rng, create_using, weighted=True)
        expected, native, converted = calls("adjacency_spectrum", G, weight=weight)
        if len(G) == 0:
            assert native == converted == expected
            continue
        # Repeated eigenvalues of a directed graph can differ by more than rounding
        rel = 1e-6 if create_using is nx.Graph else 1e-2
        np.testing.assert_allclose(matched(native, expected), expected, rtol=0, atol=rel)
        np.testing.assert_allclose(matched(converted, expected), expected, rtol=0, atol=rel)


def check_laplacian_spectrum(name, create_using, weight):
    rng = random.Random(4)
    for _ in range(50):
        G = random_graph(rng, create_using, weighted=True)
        expected, native, converted = calls(name, G, weight=weight)
        if len(G) == 0:
            assert native == converted == expected
            continue
        np.testing.assert_allclose(native, expected, atol=1e-8)
        np.testing.assert_allclose(converted, expected, atol=1e-8)


@pytest.mark.parametrize("weight", ["weight", None])
@pytest.mark.parametrize("create_using", [nx.Graph, nx.DiGraph])
def test_number_of_spanning_trees(create_using, weight):
    rng = random.Random(5)
    for _ in range(100):
        G = random_graph(rng, create_using, weighted=True)
        root = rng.choice([None, 101, *G, *G, *G])
        kwargs = {"root": root, "weight": weight}
        expected, native, converted = calls("number_of_spanning_trees", G, **kwargs)
        if isinstance(expected, tuple):
            assert native == converted == expected
            continue
        assert native == pytest.approx(expected, rel=1e-9, abs=1e-9)
        assert converted == pytest.approx(expected, rel=1e-9, abs=1e-9)


def test_library_functions_take_a_matrix():
    A = Matrix.from_coo([0, 1, 1, 2, 2, 0], [1, 0, 2, 1, 0, 2], 1, nrows=3, ncols=3)
    G = ga.Graph(A)
    assert ga.is_edge_cover(A, [(0, 1), (1, 2)])
    assert ga.is_connected_dominating_set(G, Vector.from_coo([0], True, size=3))
    path = ga.Graph.from_coo([0, 1], [1, 2], n=3)
    # A value of 0 is in the set, and the path needs its middle
    assert ga.is_connected_dominating_set(path, Vector.from_coo([0, 1, 2], [1, 0, 1], size=3))
    middle_out = Vector.from_coo([0, 1, 2], [True, False, True], size=3)
    assert not ga.is_connected_dominating_set(path, middle_out)
    assert ga.number_of_spanning_trees(G) == pytest.approx(3)
    np.testing.assert_allclose(ga.linalg.laplacian_spectrum(A), [0, 3, 3], atol=1e-8)


@pytest.mark.parametrize("weight", ["weight", None])
@pytest.mark.parametrize("create_using", [nx.Graph, nx.DiGraph])
@pytest.mark.parametrize("name", ["laplacian_spectrum", "normalized_laplacian_spectrum"])
def test_laplacian_spectra(name, create_using, weight):
    check_laplacian_spectrum(name, create_using, weight)


@pytest.mark.parametrize("create_using", [nx.Graph, nx.DiGraph])
def test_modularity_spectrum(create_using):
    rng = random.Random(6)
    for _ in range(50):
        G = random_graph(rng, create_using)
        expected, native, converted = calls("modularity_spectrum", G)
        if G.number_of_edges() == 0:
            assert native == converted == expected
            continue
        atol = 1e-6 if create_using is nx.Graph else 1e-2
        np.testing.assert_allclose(matched(native, expected), expected, rtol=0, atol=atol)
        np.testing.assert_allclose(matched(converted, expected), expected, rtol=0, atol=atol)


@pytest.mark.parametrize("r", [None, 2, 0.5])
def test_bethe_hessian_spectrum(r):
    rng = random.Random(7)
    for _ in range(50):
        G = random_graph(rng)
        func = nx.bethe_hessian_spectrum
        ours = Dispatcher.convert_from_nx(G, name="bethe_hessian_spectrum")
        try:
            expected = func(G, r, backend="networkx")
        except (ZeroDivisionError, nx.NetworkXError) as exc:
            with pytest.raises(type(exc)):
                func(ours, r)
            continue
        np.testing.assert_allclose(func(ours, r), expected, atol=1e-8)
        np.testing.assert_allclose(func(G, r, backend="graphblas"), expected, atol=1e-8)


def test_bethe_hessian_spectrum_leaves_weights_to_networkx():
    G = nx.Graph([(0, 1, {"weight": 3})])
    with pytest.raises(NotImplementedError):
        nx.bethe_hessian_spectrum(G, backend="graphblas")
    with pytest.raises(nx.NetworkXNotImplemented):
        nx.bethe_hessian_spectrum(ga.DiGraph.from_networkx(nx.DiGraph([(0, 1)])))


@pytest.mark.parametrize(
    "G",
    [
        nx.empty_graph(1),
        nx.Graph([(5, 5)]),
        nx.disjoint_union(nx.path_graph(3), nx.path_graph(2)),
        nx.complete_graph(40),
        nx.complete_graph(200),  # more trees than a float holds
    ],
    ids=["one node", "one loop", "two parts", "K40", "K200"],
)
def test_number_of_spanning_trees_at_the_ends(G):
    with np.errstate(over="ignore"):
        expected, native, converted = calls("number_of_spanning_trees", G)
    assert native == pytest.approx(expected, rel=1e-9)
    assert converted == pytest.approx(expected, rel=1e-9)


def test_number_of_spanning_trees_reads_weights_if_asked():
    G = ga.Graph.from_coo([0, 1, 2], [1, 2, 0], [2.0, 3.0, 5.0])
    assert ga.number_of_spanning_trees(G) == pytest.approx(3)
    assert ga.number_of_spanning_trees(G, weighted=True) == pytest.approx(6 + 10 + 15)


def test_number_of_spanning_trees_of_a_digraph_needs_a_root():
    with pytest.raises(ValueError, match="root"):
        ga.number_of_spanning_trees(ga.DiGraph.from_coo([0, 1], [1, 0]))
