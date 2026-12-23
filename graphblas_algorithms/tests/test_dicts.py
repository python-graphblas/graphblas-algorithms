"""Dicts of nodes from vectors and matrices, and the results made of them."""

import json

import networkx as nx
import numpy as np
import pytest
from graphblas import Matrix, Vector

import graphblas_algorithms as ga
from graphblas_algorithms.classes.digraph import to_graph

NODES = ["a", "b", "c"]


def graph():
    return to_graph(nx.path_graph(NODES))


def vector():
    return Vector.from_coo([0, 2], [10, 30], size=3)


def matrix():
    return Matrix.from_coo([0, 0, 2], [1, 2, 0], [1, 2, 0], nrows=3, ncols=3)


def test_a_vector_as_a_dict():
    G, v = graph(), vector()
    assert G.vector_to_dict(v) == {"a": 10, "c": 30}
    assert G.vector_to_dict(v, fill_value=0.5) == {"a": 10, "b": 0.5, "c": 30}
    rows = Vector.from_coo([0, 1], [1, 2], size=3)
    assert G.vector_to_dict(rows, values_are_keys=True) == {"a": "b", "b": "c"}


def test_a_vector_as_a_dict_of_some_nodes():
    G, v = graph(), vector()
    result = G.vector_to_dict(v, nodes=["c", "b", "c", "a"], fill_value=0)
    assert list(result.items()) == [("c", 30), ("b", 0), ("a", 10)]
    assert G.vector_to_dict(v, nodes=["b", "c"]) == {"c": 30}
    assert G.vector_to_dict(v, nodes=G.list_to_vector(["c"])) == {"c": 30}
    assert G.vector_to_dict(v, nodes=[], fill_value=0) == {}
    rows = Vector.from_coo([0, 1], [1, 2], size=3)
    assert G.vector_to_dict(rows, nodes=["b"], values_are_keys=True) == {"b": "c"}
    with pytest.raises(KeyError):
        G.vector_to_dict(v, nodes=["a", "z"])


def test_a_matrix_as_dicts():
    G, A = graph(), matrix()
    assert G.matrix_to_dicts(A) == {"a": {"b": 1, "c": 2}, "c": {"a": 0}}
    assert G.matrix_to_dicts(A.T) == {"a": {"c": 0}, "b": {"a": 1}, "c": {"a": 2}}
    assert G.matrix_to_dicts(A, values_are_keys=True) == {
        "a": {"b": "b", "c": "c"},
        "c": {"a": "a"},
    }
    filled = G.matrix_to_dicts(A, fill_value=0.5)
    assert filled == {
        "a": {"a": 0.5, "b": 1, "c": 2},
        "b": {"a": 0.5, "b": 0.5, "c": 0.5},
        "c": {"a": 0, "b": 0.5, "c": 0.5},
    }
    filled["b"]["a"] = 7  # each row is a dict of its own
    assert filled["a"]["a"] == filled["b"]["b"] == 0.5


@pytest.mark.parametrize("nodes", [range(50), [f"node {i}" for i in range(50)]])
@pytest.mark.parametrize("found", [50, 20])
def test_nodes_come_in_the_order_of_the_graph(nodes, found):
    G = ga.Graph.from_edges([], [], nodes=nodes)
    ids = np.random.default_rng(1).permutation(50)[:found]
    v = Vector(int, 50)
    for i in ids.tolist():
        v[i] = i
    expected = {nodes[i]: i for i in sorted(ids.tolist())}
    assert list(G.vector_to_dict(v).items()) == list(expected.items())
    A = Matrix(int, 50, 50)
    A[3, :] = v
    assert list(G.matrix_to_dicts(A)[nodes[3]].items()) == list(expected.items())
    assert list(G.matrix_to_dicts(A, fill_value=0)) == list(nodes)


def test_results_hold_python_numbers():
    """`json.dumps` refuses a numpy scalar."""
    G = nx.karate_club_graph()
    ranks = json.loads(json.dumps(nx.pagerank(G, backend="graphblas")))
    assert ranks == pytest.approx({str(node): rank for node, rank in nx.pagerank(G).items()})
    for func in [nx.core_number, nx.floyd_warshall]:
        assert json.dumps(func(G, backend="graphblas"), sort_keys=True) == json.dumps(
            func(G), sort_keys=True
        )


def test_a_table_of_results_beside_each_other():
    pd = pytest.importorskip("pandas")
    G = nx.karate_club_graph()

    def table(**kwargs):
        columns = {"pagerank": nx.pagerank(G, **kwargs), "clustering": nx.clustering(G, **kwargs)}
        return pd.DataFrame({"degree": dict(G.degree()), **columns})

    pd.testing.assert_frame_equal(table(backend="graphblas"), table())
    got = pd.DataFrame(nx.floyd_warshall(G, backend="graphblas"))
    want = pd.DataFrame({u: dict(row) for u, row in nx.floyd_warshall(G).items()})
    pd.testing.assert_frame_equal(got.loc[want.index], want, check_dtype=False)


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("ancestors", ("c",)),
        ("descendants", ("a",)),
        ("descendants_at_distance", ("a", 1)),
        ("dominating_set", ()),
        ("maximal_independent_set", ()),
        ("node_boundary", (["a"],)),
        ("node_connected_component", ("a",)),
    ],
)
def test_nodes_come_in_a_set(name, args):
    """Callers check for one, or pass it on to code that does."""
    G = nx.path_graph(NODES)
    f = getattr(nx, name)
    assert type(f(G, *args, backend="graphblas")) is type(f(graph(), *args)) is set
    if name != "maximal_independent_set":  # a list before NetworkX 3.7
        assert type(f(G, *args, backend="networkx")) is set


def test_generalized_degree_counts_missing_as_zero():
    G = nx.complete_graph(4)
    G.add_edge(3, 4)
    got = nx.generalized_degree(G, backend="graphblas")
    assert got == nx.generalized_degree(G)
    assert got[4][17] == 0
    assert nx.generalized_degree(G, 0, backend="graphblas")[17] == 0
