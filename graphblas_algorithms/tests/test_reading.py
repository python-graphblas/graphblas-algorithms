"""Reading a backend graph as NetworkX code reads a NetworkX graph."""

import copy
import json
import pickle
import subprocess
import sys

import networkx as nx
import pytest

from graphblas_algorithms.classes import DiGraph, Graph


@pytest.fixture(params=["graph", "digraph", "weighted graph", "weighted digraph"])
def pair(request):
    """A backend graph and the same graph in NetworkX, nodes and neighbors in the same order."""
    directed = request.param.endswith("digraph")
    G = nx.gnp_random_graph(8, 0.4, seed=5, directed=directed)
    G.add_edges_from([(3, 3), (6, 6)])
    G.add_node("alone")
    weight = None
    if request.param.startswith("weighted"):
        weight = "cost"
        for i, (_u, _v, data) in enumerate(G.edges(data=True)):
            data["cost"] = i + 0.5
    H = (DiGraph if directed else Graph).from_networkx(G, weight=weight)
    return H, H.to_networkx()


def plain(result):
    """`result` as lists, dicts and tuples."""
    if hasattr(result, "items"):
        return {key: plain(val) for key, val in result.items()}
    if hasattr(result, "__iter__") and not isinstance(result, str | tuple):
        return [plain(val) for val in result]
    return result


READS = {
    "nodes": lambda G: [G.nodes, G.nodes(data=True), G.nodes[3], 3 in G.nodes, len(G.nodes)],
    "adj": lambda G: [G.adj, G[3], G[3].get(5), list(G.adjacency()), 5 in G[3], len(G[3])],
    "text": lambda G: [str(G[3]), str(G["alone"]), str(G.nodes)],
    "edge data": lambda G: [
        [G[u][v], G.edges[u, v], G.get_edge_data(u, v), G.has_edge(v, u)] for u, v in G.edges
    ],
    "edges": lambda G: [G.edges, len(G.edges), G.edges(data=True), G.edges([3, 6], data="cost")],
    "degree": lambda G: [G.degree, G.degree(weight="cost"), G.degree(3), G.degree([3, "alone"])],
    "neighbors": lambda G: [sorted(G.neighbors(n)) for n in range(8)],
    "counts": lambda G: [G.number_of_nodes(), G.number_of_edges(), G.size("cost"), G.order()],
    "pairs": lambda G: [G.number_of_edges(3, 3), G.number_of_edges("alone", 3), G.has_edge(3, "x")],
    "nbunch": lambda G: [G.nbunch_iter(), G.nbunch_iter([3, "x"]), G.has_node(3), G.has_node("x")],
    "functions": lambda G: [nx.density(G), nx.degree_histogram(G), nx.to_dict_of_dicts(G)],
}
DIRECTED_READS = {
    "edges": lambda G: [G.in_edges, G.in_edges(3, data=True), G.out_edges, len(G.in_edges)],
    "degree": lambda G: [G.in_degree, G.out_degree, G.in_degree(3), G.in_degree(weight="cost")],
    "neighbors": lambda G: [[sorted(G.successors(n)), sorted(G.predecessors(n))] for n in G],
    "adj": lambda G: [G.succ, G.pred, G.has_successor(3, 5), G.has_predecessor(3, 5)],
}


@pytest.mark.parametrize("read", READS)
def test_reads(pair, read):
    H, G = pair
    assert plain(READS[read](H)) == plain(READS[read](G))


@pytest.mark.parametrize("read", DIRECTED_READS)
def test_directed_reads(pair, read):
    H, G = pair
    if G.is_directed():
        assert plain(DIRECTED_READS[read](H)) == plain(DIRECTED_READS[read](G))


def test_absent_nodes(pair):
    for read in (lambda G: G["x"], lambda G: G[3]["x"], lambda G: G.nodes["x"]):
        for G in pair:
            with pytest.raises(KeyError):
                read(G)
    for G in pair:
        with pytest.raises(nx.NetworkXError, match="The node x is not in the"):
            G.neighbors("x")
        assert not G.has_edge("x", 3)
        assert G.number_of_edges(3, "x") == 0
        with pytest.raises(KeyError):
            G.number_of_edges("x", 3)
        for u, v in [([], 3), (3, [])]:
            with pytest.raises(TypeError):
                G.has_edge(u, v)
            with pytest.raises(TypeError):
                G.number_of_edges(u, v)


def test_copies(pair):
    H, G = pair
    assert nx.utils.graphs_equal(type(G)(H), G)
    assert nx.utils.graphs_equal(H.subgraph([3, 5, 6, "x"]).to_networkx(), G.subgraph([3, 5, 6]))
    assert nx.utils.graphs_equal(H.subgraph(None).to_networkx(), G)
    assert len(H.subgraph([])) == 0
    assert plain(pickle.loads(pickle.dumps(H)).edges) == plain(G.edges)  # noqa: S301


def test_a_name_is_an_attribute_of_the_graph(pair):
    for graph in pair:
        graph.name = "net"
        assert (graph.name, graph.graph) == ("net", {"name": "net"})


@pytest.mark.parametrize("nodes", ["absent", 99, [3, []]])
def test_subgraph_of_what_is_not_nodes(pair, nodes):
    H, G = pair
    if nodes == "absent":  # its letters, none of them a node
        assert len(H.subgraph(nodes)) == len(G.subgraph(nodes)) == 0
        return
    for graph in pair:
        with pytest.raises(nx.NetworkXError):
            graph.subgraph(nodes)


def test_the_data_is_read_only(pair):
    G, _ = pair
    u, v = next(iter(G.edges))
    for data in (G.nodes[u], G[u][v], next(iter(G[u].values())), next(iter(G.edges(data=True)))[2]):
        with pytest.raises(TypeError, match="to_networkx"):
            data["cost"] = 9
        with pytest.raises(TypeError, match="to_networkx"):
            data.update(cost=9)
    with pytest.raises(TypeError):
        G[u][v] = {}


def test_copies_of_the_data_are_ordinary_dicts(pair):
    G, _ = pair
    for data in ([d for *_, d in G.edges(data=True)], [d for _, d in G.nodes(data=True)]):
        for other in (pickle.loads(pickle.dumps(data)), copy.deepcopy(data)):  # noqa: S301
            assert other == data
            assert {type(d) for d in other} == {dict}
        assert json.loads(json.dumps(data)) == data
        assert type(data[0].copy()) is dict


def test_counting_does_not_copy_the_edges(pair):
    G, H = pair
    G = G.subgraph(G)
    assert (G.size(), str(G)) == (H.size(), str(H))
    assert len(G.subgraph([3, 5])) == 2
    assert len(G.subgraph(3)) == 1
    assert G.has_edge(3, 3)
    assert "adjacency" not in G._cache


def test_a_pickle_leaves_the_cache_out(pair):
    G, _ = pair
    list(G.edges)
    assert G._cache
    assert not pickle.loads(pickle.dumps(G))._cache  # noqa: S301
    assert not copy.copy(G)._cache
    assert G._cache


def test_what_reads_a_graph_without_networkx():
    code = """
import sys
sys.modules["networkx"] = None  # so that importing it fails
import graphblas_algorithms as ga
from graphblas import Matrix
for cls in [ga.Graph, ga.DiGraph]:
    G = cls(Matrix.from_coo([0, 1, 1, 2], [1, 0, 2, 1], [1, 1, 2, 2]))
    assert dict(G[1]) == {0: {"weight": 1}, 2: {"weight": 2}} == G.adj[1]
    assert G.has_edge(0, 1) and not G.has_edge(0, 2) and 0 in G and list(G) == [0, 1, 2]
    assert G.size() == G.number_of_edges() == (4 if G.is_directed() else 2)
    assert len(G.subgraph([0, 1])) == 2 and str(G)
"""
    subprocess.run([sys.executable, "-c", code], check=True)  # noqa: S603
