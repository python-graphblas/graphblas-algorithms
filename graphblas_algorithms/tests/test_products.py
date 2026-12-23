"""The graph products against NetworkX's answer to the same call."""

import ctypes
import os
import random
from types import SimpleNamespace

import pytest
from graphblas import Matrix

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms._chunks import _memory
from graphblas_algorithms.interface import Dispatcher

nx = pytest.importorskip("networkx")

PRODUCTS = ["cartesian_product", "lexicographic_product", "strong_product", "tensor_product"]


def random_graph(rng, create_using):
    G = create_using()
    n = rng.randrange(5)
    nodes = rng.sample(range(100), n)  # ids that do not follow the labels
    G.add_nodes_from(nodes)
    for _ in range(rng.randrange(2 * n + 1) if n else 0):
        G.add_edge(rng.choice(nodes), rng.choice(nodes))
    for node in nodes:
        if rng.random() < 0.3:
            G.add_node(node, color=rng.choice(["red", "blue"]))
        if rng.random() < 0.2:
            G.add_node(node, size=rng.randrange(3))
    return G


def summarize(G):
    edge = (lambda u, v: (u, v)) if G.is_directed() else (lambda u, v: frozenset((u, v)))
    return (
        G.is_directed(),
        {edge(u, v): data for u, v, data in G.edges(data=True)},
        dict(G.nodes(data=True)),
        list(G),
    )


def convert(G, name):
    return Dispatcher.convert_from_nx(
        G, name=name, preserve_edge_attrs=True, preserve_node_attrs=True
    )


def answer(name, *graphs):
    return summarize(Dispatcher.convert_to_nx(getattr(nx, name)(*graphs)))


@pytest.mark.parametrize("create_using", [nx.Graph, nx.DiGraph])
@pytest.mark.parametrize("name", PRODUCTS)
def test_random_graphs(name, create_using):
    rng = random.Random(3)
    for _ in range(100):
        G, H = random_graph(rng, create_using), random_graph(rng, create_using)
        expected = summarize(getattr(nx, name)(G, H, backend="networkx"))
        assert answer(name, convert(G, name), convert(H, name)) == expected
        got = getattr(nx, name)(G, H, backend="graphblas")
        assert summarize(Dispatcher.convert_to_nx(got)) == expected


@pytest.mark.parametrize("name", ["cartesian_product", "lexicographic_product"])
@pytest.mark.parametrize("bare", [(), ("G",), ("H",)])
def test_native_weights_are_those_networkx_keeps(name, bare):
    """With self-loops, so that some edges are given twice."""
    rng = random.Random(7)
    for _ in range(60):
        G, H = random_graph(rng, nx.DiGraph), random_graph(rng, nx.DiGraph)
        for key, graph in [("G", G), ("H", H)]:
            if key not in bare:
                for _, _, data in graph.edges(data=True):
                    data["weight"] = rng.randrange(2, 9)
        expected = getattr(nx, name)(G, H, backend="networkx")
        # A bare edge of a weighted product weighs 1
        if any(data for *_, data in expected.edges(data=True)):
            for _, _, data in expected.edges(data=True):
                data.setdefault("weight", 1)
        assert answer(name, convert(G, name), convert(H, name)) == summarize(expected)


@pytest.mark.parametrize("name", PRODUCTS)
def test_networkx_graphs_with_edge_data_are_left_to_networkx(name):
    G = nx.Graph([(0, 1, {"weight": 2})])
    with pytest.raises(NotImplementedError):
        getattr(nx, name)(G, nx.path_graph(2), backend="graphblas")


@pytest.mark.parametrize("name", ["strong_product", "tensor_product"])
def test_pairs_of_weights_are_declined(name):
    G = ga.Graph.from_networkx(nx.Graph([(0, 1, {"weight": 2})]), weight="weight")
    with pytest.raises(NotImplementedError):
        getattr(nx, name)(G, G)


@pytest.mark.parametrize("name", PRODUCTS)
def test_one_directed_graph(name):
    G, H = convert(nx.path_graph(2), name), convert(nx.DiGraph([(0, 1)]), name)
    with pytest.raises(nx.NetworkXError, match="both directed or both undirected"):
        getattr(nx, name)(G, H)


@pytest.mark.parametrize("k", [1, 2, 2.5, 3, 50, float("inf"), float("nan")])
def test_power(k):
    rng = random.Random(11)
    for _ in range(50):
        G = random_graph(rng, nx.Graph)
        expected = nx.power(G, k, backend="networkx")
        got = Dispatcher.convert_to_nx(nx.power(convert(G, "power"), k))
        assert summarize(got) == summarize(expected)


@pytest.mark.parametrize("k", [0, -1])
def test_power_of_less_than_one(k):
    with pytest.raises(ValueError, match="positive"):
        nx.power(convert(nx.path_graph(2), "power"), k)


@pytest.mark.parametrize("name", PRODUCTS)
def test_library_functions_take_matrices(name):
    A = Matrix.from_coo([0, 1], [1, 0], 1, nrows=2, ncols=2)
    result = getattr(ga, name)(A, A)
    assert len(result) == 4


@pytest.mark.parametrize("name", PRODUCTS)
def test_too_large_a_product_is_refused(name):
    A = Matrix(bool, 2**40, 2**40)
    with pytest.raises(MemoryError, match="needs at least"):
        getattr(ga, name)(A, A)


def test_this_machine_says_how_much_memory_it_has():
    assert 2**30 <= _memory() <= 2**50
    assert _memory() != 2**40  # what we take if it does not say


@pytest.mark.parametrize("answers", [True, False])
def test_windows_is_asked_for_its_memory(monkeypatch, answers):
    def installed(kib):  # as in Windows, which leaves the number alone if it cannot tell
        if answers:
            kib._obj.value = 2**24
        return answers

    kernel32 = SimpleNamespace(GetPhysicallyInstalledSystemMemory=installed)
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(kernel32=kernel32), raising=False)
    monkeypatch.delattr(os, "sysconf", raising=False)
    assert _memory() == (2**34 if answers else 2**40)


def test_a_system_that_does_not_know_its_memory_refuses_little(monkeypatch):
    monkeypatch.setattr(os, "sysconf", lambda name: -1, raising=False)
    monkeypatch.delattr(ctypes, "windll", raising=False)
    assert _memory() == 2**40


@pytest.mark.parametrize("name", PRODUCTS)
def test_the_order_of_node_attributes(name):
    """That of a set would change from one Python process to the next."""
    G, H = (ga.Graph.from_edges([0], [1]) for _ in range(2))
    for graph, names in [(G, "zebra"), (H, "crane")]:
        for attribute in names:
            nx.set_node_attributes(graph, 1, attribute)
    product = getattr(ga, name)(G, H)
    assert "".join(product.nodes[0, 0]) == "zebracn"
