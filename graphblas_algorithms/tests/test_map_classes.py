"""The dicts and sets the wrappers return are built when read, and then behave as NetworkX's do."""

import copy
import json
import pickle

import networkx as nx
import numpy as np
import pytest
from graphblas import Matrix, Vector

from graphblas_algorithms.classes.digraph import to_graph

NODES = ["a", "b", "c"]


def graph():
    return to_graph(nx.path_graph(NODES))


def vector():
    return Vector.from_coo([0, 2], [10, 30], size=3)


def matrix():
    return Matrix.from_coo([0, 0, 2], [1, 2, 0], [1, 2, 0], nrows=3, ncols=3)


# (what makes the map, the dict it stands for)
MAPS = {
    "vector": (lambda G: G.vector_to_nodemap(vector()), {"a": 10, "c": 30}),
    "vector, filled": (
        lambda G: G.vector_to_nodemap(vector(), fill_value=0.5),
        {"a": 10, "b": 0.5, "c": 30},
    ),
    "vector, filled at some": (
        lambda G: G.vector_to_nodemap(vector(), mask=G.list_to_mask(NODES), fill_value=0),
        {"a": 10, "b": 0, "c": 30},
    ),
    "matrix": (
        lambda G: G.matrix_to_nodenodemap(matrix()),
        {"a": {"b": 1, "c": 2}, "c": {"a": 0}},
    ),
    "matrix, filled": (
        lambda G: G.matrix_to_nodenodemap(matrix(), fill_value=0.5),
        {
            "a": {"a": 0.5, "b": 1, "c": 2},
            "b": {"a": 0.5, "b": 0.5, "c": 0.5},
            "c": {"a": 0, "b": 0.5, "c": 0.5},
        },
    ),
    "matrix of nodes": (
        lambda G: G.matrix_to_nodenodemap(matrix(), values_are_keys=True),
        {"a": {"b": "b", "c": "c"}, "c": {"a": "a"}},
    ),
}


@pytest.fixture(params=MAPS.values(), ids=MAPS)
def pair(request):
    make, expected = request.param
    return make(graph()), expected


def test_a_map_reads_as_its_dict(pair):
    m, expected = pair
    assert m == expected
    assert expected == m
    assert dict(m.items()) == expected
    assert len(m) == len(expected)
    assert list(m) == list(m.keys())
    assert set(m) == set(expected)
    assert "absent" not in m
    assert m.get("absent", 5) == 5
    with pytest.raises(KeyError):
        m["absent"]


def test_a_map_changes_as_a_dict_does(pair):
    m, expected = pair
    expected = dict(expected)
    assert m | {"a": 1} == expected | {"a": 1}
    assert {"a": 1} | m == m | m == expected
    for d in (m, expected):
        del d["a"]
        d["new"] = None
        assert d.setdefault("c") is not None
        assert d.pop("c") is not None
        with pytest.raises(KeyError):
            del d["a"]
    assert m == expected


def test_a_map_copies_and_pickles_as_a_dict(pair):
    m, expected = pair
    unpickled = pickle.loads(pickle.dumps(m))  # noqa: S301
    for made in (m.copy(), copy.copy(m), copy.deepcopy(m), unpickled):
        assert type(made) is dict
        assert made == expected


def test_a_map_is_not_an_array():
    # pandas made a column of the nodes, without an error
    pd = pytest.importorskip("pandas")
    H = nx.path_graph(["a", "b", "c"])
    expected = nx.pagerank(H)
    result = nx.pagerank(H, backend="graphblas")
    table = nx.floyd_warshall(H, backend="graphblas")
    for read in (
        lambda: pd.DataFrame({"pagerank": result}),
        lambda: pd.DataFrame(table),
        lambda: np.array(result),
        lambda: nx.to_pandas_adjacency(H, nodelist=result),
    ):
        with pytest.raises(TypeError, match="a mapping, not an array"):
            read()
    assert list(nx.to_pandas_adjacency(H, nodelist=list(result))) == list(H)
    rows = pd.DataFrame.from_dict(table, orient="index")
    assert rows.to_dict(orient="index") == nx.floyd_warshall(H)
    for column in (
        pd.Series(result),
        pd.DataFrame({"pagerank": pd.Series(result)})["pagerank"],
        pd.DataFrame({"node": list(H)}).set_index("node").assign(pagerank=result)["pagerank"],
        pd.DataFrame.from_dict(result, orient="index")[0],
    ):
        assert column.to_dict() == pytest.approx(expected)
    assert pd.Series(list(H)).map(result).tolist() == pytest.approx(list(expected.values()))
    assert np.array(list(result.values())) == pytest.approx(np.array(list(expected.values())))


def test_a_map_holds_python_numbers():
    """`json.dumps` refuses a numpy scalar."""
    G = nx.karate_club_graph()
    got = dict(nx.pagerank(G, backend="graphblas"))
    assert json.loads(json.dumps(got)) == {str(node): rank for node, rank in got.items()}


def test_a_map_is_built_once_and_leaves_the_vector_alone():
    v = vector()
    m = graph().vector_to_nodemap(v, fill_value=0)
    assert "data" not in vars(m)
    m["b"] = 7
    assert m["b"] == 7
    assert v.isequal(vector())


def test_a_set_behaves_as_a_set():
    nodes = graph().vector_to_nodeset(vector())
    assert nodes == {"a", "c"} == nodes
    assert nodes | {"z"} == nodes.union(["z"]) == {"a", "c", "z"}
    assert type(nodes & {"a"}) is type(copy.deepcopy(nodes)) is set
    assert nodes.issubset(NODES)
    assert "absent" not in nodes
    nodes.add("b")
    nodes.remove("a")
    assert sorted(nodes) == ["b", "c"]


def test_a_large_result_prints_its_first_entries():
    G = to_graph(nx.empty_graph(1001))
    ones = Vector.from_dense(np.ones(1001, int))
    assert repr(G.vector_to_nodemap(ones)) == "{0: 1, 1: 1, 2: 1, ...}"
    assert repr(G.vector_to_nodeset(ones)).endswith(", ...}")
    del ones[0]
    assert repr(G.vector_to_nodemap(ones)) == repr(dict.fromkeys(range(1, 1001), 1))


def test_generalized_degree_counts_missing_as_zero():
    G = nx.complete_graph(4)
    G.add_edge(3, 4)
    got = nx.generalized_degree(G, backend="graphblas")
    assert got == nx.generalized_degree(G)
    assert got[4][17] == 0
    assert nx.generalized_degree(G, 0, backend="graphblas")[17] == 0
