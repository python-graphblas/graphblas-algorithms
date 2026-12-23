import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms.interface import Dispatcher


def _graph(directed, weight):
    """With self-loops, an isolated node, and labels that are not in order."""
    rng = np.random.default_rng(5)
    G = nx.DiGraph(name="g") if directed else nx.Graph(name="g")
    G.add_nodes_from(rng.permutation(14).tolist())
    G.add_edges_from(rng.integers(0, 13, (22, 2)).tolist())
    if weight is not None:
        for i, (u, v) in enumerate(G.edges):
            G[u][v][weight] = i % 7 - 2
    return G


def _ours(G, weight):
    cls = ga.DiGraph if G.is_directed() else ga.Graph
    H = cls.from_networkx(G, weight=weight, node_attrs=True)
    H.graph.update(G.graph)
    return H


def _data(G):
    """All that a graph holds, and all that the graphs in its node data hold."""
    if hasattr(G, "to_networkx"):
        G = G.to_networkx()
    edges = {
        (u, v) if G.is_directed() else frozenset([u, v]): data for u, v, data in G.edges(data=True)
    }
    nodes = [
        (node, {key: _data(x) if hasattr(x, "is_directed") else x for key, x in data.items()})
        for node, data in G.nodes(data=True)
    ]
    return G.is_directed(), sorted(nodes, key=str), edges, G.graph


BLOCKS = [[3, 1, 7], [0], [2, 4, 5, 6, 8], [13, 12]]
each_kind = pytest.mark.parametrize("directed", [False, True])


@each_kind
@pytest.mark.parametrize("weight", [None, "weight", "w"])
@pytest.mark.parametrize("asked", [None, "weight", "w"])
def test_quotient_graph(directed, weight, asked):
    G = _graph(directed, weight)
    expected = _data(nx.quotient_graph(G, BLOCKS, weight=asked, backend="networkx"))
    result = nx.quotient_graph(_ours(G, weight), BLOCKS, weight=asked)
    assert type(result) is (ga.DiGraph if directed else ga.Graph)
    assert _data(result) == expected
    if asked == weight or weight is None:
        converted = nx.quotient_graph(G, BLOCKS, weight=asked, backend="graphblas")
        assert _data(converted) == expected


@each_kind
@pytest.mark.parametrize(
    "partition",
    [
        dict(enumerate(BLOCKS)),
        [set(block) for block in BLOCKS],
        [*BLOCKS, []],
        [],
        lambda u, v: u % 3 == v % 3,
    ],
    ids=["dict", "sets", "an empty block", "no blocks", "a relation"],
)
def test_quotient_graph_partitions(directed, partition):
    G = _graph(directed, "weight")

    def size(block):
        return {"size": len(block), "odd": True} if len(block) % 2 else {"size": len(block)}

    # NetworkX numbers the blocks of a relation in the order of a set
    options = {"node_data": size, "relabel": not callable(partition)}
    expected = nx.quotient_graph(G, partition, **options)
    assert _data(nx.quotient_graph(_ours(G, "weight"), partition, **options)) == _data(expected)
    assert _data(nx.quotient_graph(G, partition, **options, backend="graphblas")) == _data(expected)


@pytest.mark.parametrize("partition", [[[0, 1], [1, 2]], [[0, 0]], [[0, 99]]])
def test_what_is_no_partition(partition):
    H = _ours(_graph(False, None), None)
    with pytest.raises(nx.NetworkXException, match="exactly one part"):
        nx.quotient_graph(H, partition)


@pytest.mark.parametrize("name", ["edge_relation", "edge_data", "create_using"])
def test_quotient_graph_declines_what_one_attribute_cannot_hold(name):
    G = _graph(False, None)
    for graph in (G, _ours(G, None)):
        with pytest.raises(NotImplementedError):
            nx.quotient_graph(graph, BLOCKS, **{name: nx.Graph}, backend="graphblas")
    G.nodes[3]["color"] = "red"
    with pytest.raises(NotImplementedError):
        nx.quotient_graph(G, BLOCKS, backend="graphblas")
    assert _data(nx.quotient_graph(_ours(G, None), BLOCKS)) == _data(nx.quotient_graph(G, BLOCKS))


@each_kind
@pytest.mark.parametrize("weight", [None, "weight"])
@pytest.mark.parametrize("self_loops", [True, False])
@pytest.mark.parametrize("store", ["contraction", None])
def test_contracted_nodes(directed, weight, self_loops, store):
    """As in NetworkX, but an edge does not keep the data of another that it takes in."""
    G = _graph(directed, weight)
    for node in list(G)[::2]:
        G.nodes[node]["color"] = node
    H = _ours(G, weight)
    before = _data(H)
    options = {"self_loops": self_loops, "store_contraction_as": store}
    merged = 0
    for u in G:
        for v in G:
            # A tie: which edge gives the new self-loop its weight
            if u == v or G.has_edge(v, v) and G.has_edge(u, v):
                continue
            expected = nx.contracted_nodes(G, u, v, **options)
            for *_, data in expected.edges(data=True):
                merged += data.pop(store, None) is not None
            assert _data(nx.contracted_nodes(H, u, v, **options)) == _data(expected)
            if G.has_edge(u, v):
                assert _data(nx.contracted_edge(H, (u, v), **options)) == _data(expected)
            if u == 0:
                got = nx.contracted_nodes(G, u, v, **options, backend="graphblas")
                assert _data(got) == _data(expected)
    assert (merged > 0) == (store is not None)
    assert _data(H) == before


def test_contracting_twice_keeps_both_nodes():
    H = _ours(nx.empty_graph(3), None)
    result = nx.identified_nodes(nx.identified_nodes(H, 0, 1), 0, 2)
    assert dict(result.nodes(data=True)) == {0: {"contraction": {1: {}, 2: {}}}}


def test_networkx_contracts_its_own_graphs_if_edges_may_store_data():
    G = nx.complete_graph(3)
    for name, args in [("contracted_nodes", (G, 0, 1)), ("contracted_edge", (G, (0, 1)))]:
        assert Dispatcher.should_run(name, args, {}) is not True
        assert Dispatcher.should_run(name, args, {"store_contraction_as": None}) is True
        assert Dispatcher.can_run(name, args, {}) is True
        assert Dispatcher.can_run(name, args, {"copy": False}) is not True


def test_contraction_errors():
    H = _ours(nx.path_graph(4), None)
    with pytest.raises(ValueError, match="does not exist"):
        nx.contracted_edge(H, (0, 3))
    with pytest.raises(nx.NetworkXError, match="Node 9 is not in the graph"):
        nx.contracted_nodes(H, 0, 9)
    for func, args in [(nx.contracted_nodes, (0, 1)), (nx.contracted_edge, ((0, 1),))]:
        with pytest.raises(nx.NetworkXError, match="never changed in place"):
            func(H, *args, copy=False)
    with pytest.raises(nx.NetworkXError, match="Node 9 is not in the graph"):
        nx.contracted_nodes(H, 9, 1)
    with pytest.raises(nx.NetworkXError, match="cannot be merged into itself"):
        nx.contracted_nodes(H, 1, 1)


@pytest.mark.parametrize("u", [1, 9])
def test_networkx_contracts_its_own_graph_into_the_same_or_a_new_node(u):
    G = nx.path_graph(4)
    G.add_edge(1, 1)
    calls = [(nx.contracted_nodes, (u, 1))]
    if u == 1:
        calls.append((nx.contracted_edge, ((u, 1),)))
    for func, args in calls:
        expected = func(G, *args, store_contraction_as=None, backend="networkx")
        with nx.config.backend_priority(generators=["graphblas"]):
            result = func(G, *args, store_contraction_as=None)
        assert type(result) is nx.Graph
        assert nx.utils.graphs_equal(result, expected)
