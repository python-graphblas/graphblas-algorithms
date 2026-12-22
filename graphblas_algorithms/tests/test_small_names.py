"""Small names, each against NetworkX's answer to the same call."""

import random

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
