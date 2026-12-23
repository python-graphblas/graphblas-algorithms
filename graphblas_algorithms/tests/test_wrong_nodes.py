"""Errors for a node that a graph lacks, and for a result that does not belong to it."""

import pickle

import networkx as nx
import pytest
from graphblas import Matrix, Vector

import graphblas_algorithms as ga
from graphblas_algorithms import DiGraph, Graph

each_class = pytest.mark.parametrize("cls", [Graph, DiGraph])


def as_undirected(G):
    return G.to_undirected() if G.is_directed() else G


@each_class
@pytest.mark.parametrize(
    "call",
    [
        ga.bfs,
        lambda G, node: ga.shortest_path(G, node, node),
        lambda G, node: ga.effective_resistance(as_undirected(G), [(node, node)]),
        lambda G, node: ga.personalized_pagerank(G, [node]),
        lambda G, node: ga.nearest_source(G, [node]),
        lambda G, node: G.list_to_ids([node]),
        lambda G, node: G.list_to_vector([node]),
        lambda G, node: G[node],
    ],
)
def test_a_node_that_is_not_there(cls, call):
    A = Matrix.from_coo([0, 1], [1, 0], 1.0)
    graphs = [
        cls(A),
        cls(A, id_to_key=["ada", "bo"]),
        cls(A, key_to_id={"bo": 1, "ada": 0}),
        cls.from_edges(["ada"], ["bo"]),
        cls.from_networkx(nx.Graph([("ada", "bo")])),
    ]
    graphs += [pickle.loads(pickle.dumps(G)) for G in graphs]  # noqa: S301
    graphs += [G.subgraph(list(G)) for G in graphs]
    for G in graphs:
        for node in [99, "eve"]:
            with pytest.raises(KeyError) as info:
                call(G, node)
            assert str(info.value) == f"{node!r} is not a node of the graph"
            assert info.value.args == (node,)  # NetworkX's message is made of it


@pytest.mark.parametrize(
    ("call", "hint"),
    [
        (ga.google_matrix, ". For alpha, give alpha=1"),
        (ga.bethe_hessian_matrix, ". For r, give r=1"),
        (lambda G, x: G.list_to_ids(x), ""),
    ],
)
def test_a_number_is_not_a_list_of_nodes(call, hint):
    with pytest.raises(TypeError) as info:
        call(ga.Graph.from_edges(["ada"], ["bo"]), 1)
    assert str(info.value) == f"Expected a list of nodes; got 1{hint}"
    with pytest.raises(TypeError, match=hint or r"For one node, give \[1\]"):
        call(ga.Graph.from_coo([0], [1]), 1)


@pytest.mark.parametrize(
    "call",
    [
        ga.distance_from,
        ga.distance_to,
        ga.shortest_path_lengths,
        ga.nearest_source,
        ga.personalized_pagerank,
        ga.project,
        lambda G, nodes: ga.node_similarity(G, nodes=nodes),
        lambda G, nodes: G.list_to_vector(nodes),
    ],
)
def test_a_node_where_a_list_goes(call):
    pairs = ga.Graph.from_edges([(0, 0), (0, 1)], [(0, 1), (1, 1)])
    text = r"^Expected a list of nodes; got \(0, 0\). For one node, give \[\(0, 0\)\]$"
    with pytest.raises(TypeError, match=text):
        call(pairs, (0, 0))
    with pytest.raises(TypeError, match=r"got 'ada'. For one node, give \['ada'\]$"):
        call(ga.Graph.from_edges(["ada"], ["bo"]), "ada")
    with pytest.raises(TypeError, match=r"^Expected a list .* got 1. For one node, give \[1\]$"):
        call(ga.Graph.from_coo([0], [1]), 1)
    with pytest.raises(KeyError, match=r"^0 is not a node of the graph$"):
        call(pairs, (0, 9))


@each_class
def test_an_old_pickle_gets_the_error_too(cls):
    G = cls(Matrix(float, 2, 2), id_to_key=["ada", "bo"])
    state = G.__getstate__() | {"_key_to_id": {"bo": 1, "ada": 0}}
    old = cls.__new__(cls)
    old.__setstate__(state)
    assert list(old) == ["ada", "bo"]
    with pytest.raises(KeyError, match="'eve' is not a node of the graph"):
        old.list_to_ids(["eve"])


@each_class
def test_results_of_another_size_get_no_labels(cls):
    G = cls.from_edges("abc", "bcd")
    v = Vector.from_coo([0, 1], [5, 6], size=2)
    for translate in [G.vector_to_nodemap, G.vector_to_dict, G.vector_to_set, G.vector_to_list]:
        with pytest.raises(ValueError, match="has size 2, and the graph has 4 nodes"):
            translate(v)
    ranks = ga.personalized_pagerank(G, ["a", "d"])
    with pytest.raises(ValueError, match=r"is 2 x 4, and the graph has 4 nodes. If each row"):
        G.matrix_to_nodenodemap(ranks)
    last = G.vector_to_nodemap(ranks[1, :].new())  # as the message says
    alone = ga.pagerank(G, personalization=G.dict_to_vector({"d": 1.0}))
    assert dict(last) == pytest.approx(G.vector_to_dict(alone), abs=1e-5)
    assert G.matrix_to_nodenodemap(G.matrix)["a"].keys() == {"b"}


def test_what_is_not_a_vector():
    G = ga.Graph.from_edges("ab", "bc")
    S = ga.node_similarity(G)
    for name in ["dict", "list", "nodemap", "nodeset", "set"]:
        convert = getattr(G, f"vector_to_{name}")
        with pytest.raises(TypeError, match=r"got Matrix. Take one row of it, as in `S\[i, :\]`"):
            convert(S)
        with pytest.raises(TypeError, match=r"Expected a Vector; got list$"):
            convert([1, 2, 3])
    assert G.vector_to_dict(S[0, :]) == {"c": 1.0}
