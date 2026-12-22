"""Small names, each against NetworkX's answer to the same call."""

import random

import numpy as np
import pytest

from graphblas_algorithms.interface import Dispatcher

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
        expected, native, converted = calls("is_edge_cover", G, cover)
        assert native == converted == expected


def test_is_connected_dominating_set():
    rng = random.Random(2)
    for _ in range(300):
        G = random_graph(rng)
        nodes = [*G, 101]
        chosen = rng.sample(nodes, rng.randrange(len(nodes) + 1))
        expected, native, converted = calls("is_connected_dominating_set", G, chosen)
        assert native == converted == expected


def ordered(values):
    return np.sort_complex(np.round(values, 6))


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
        np.testing.assert_allclose(ordered(native), ordered(expected), atol=rel)
        np.testing.assert_allclose(ordered(converted), ordered(expected), atol=rel)


@pytest.mark.parametrize("weight", ["weight", None])
@pytest.mark.parametrize("create_using", [nx.Graph, nx.DiGraph])
def test_laplacian_spectrum(create_using, weight):
    rng = random.Random(4)
    for _ in range(50):
        G = random_graph(rng, create_using, weighted=True)
        expected, native, converted = calls("laplacian_spectrum", G, weight=weight)
        if len(G) == 0:
            assert native == converted == expected
            continue
        np.testing.assert_allclose(native, expected, atol=1e-8)
        np.testing.assert_allclose(converted, expected, atol=1e-8)
