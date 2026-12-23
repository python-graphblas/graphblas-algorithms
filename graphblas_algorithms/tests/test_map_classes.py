"""The dicts the wrappers return are built when read, and then behave as NetworkX's do."""

import ast
import collections
import copy
import json
import pickle
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import networkx as nx
import numpy as np
import pytest
from graphblas import Matrix, Vector

from graphblas_algorithms import Graph, algorithms
from graphblas_algorithms.classes import nodemap
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.classes.nodemap import LazyDict, NodeMap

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


# How to call each method of a dict; None for what does not read the contents.
CALLS = {
    "__class_getitem__": None,
    "__contains__": lambda d: ("a" in d, "z" in d),
    "__delitem__": lambda d: (d.__delitem__("a"), dict(d)),
    "__eq__": lambda d: (d == {"a": 10}, d == {"a": 10}, d == 1),
    "__getitem__": lambda d: d["a"],
    "__ior__": lambda d: d.__ior__({"z": 1}),
    "__iter__": list,
    "__len__": len,
    "__ne__": lambda d: (d != {"a": 10}, d != {"a": 10}, d != 1),
    "__or__": lambda d: d | {"z": 1},
    "__repr__": lambda d: (repr(d), str(d), f"{d}"),
    "__reversed__": lambda d: list(reversed(d)),
    "__ror__": lambda d: {"z": 1} | d,
    "__setitem__": lambda d: (d.__setitem__("z", 1), dict(d)),
    "clear": lambda d: (d.clear(), dict(d)),
    "copy": lambda d: d.copy(),
    "fromkeys": lambda d: d.fromkeys(["x"], 1),
    "get": lambda d: (d.get("a"), d.get("z", 5)),
    "items": lambda d: list(d.items()),
    "keys": lambda d: (list(d.keys()), d.keys() & {"a"}),
    "pop": lambda d: (d.pop("a"), d.pop("z", 5), dict(d)),
    "popitem": lambda d: (d.popitem(), dict(d)),
    "setdefault": lambda d: (d.setdefault("a", 5), d.setdefault("z", 5), dict(d)),
    "update": lambda d: (d.update(z=1), dict(d)),
    "values": lambda d: list(d.values()),
}
# Ways to read a dict other than by its methods
READS = {
    "bool": bool,
    "dict": dict,
    "unpacked": lambda d: {**d},
    "keywords": lambda d: collections.OrderedDict(**d),
    "sorted": sorted,
    "set": set,
    "max": lambda d: max(d, key=lambda key: str(d.get(key))),
    "json": lambda d: (json.dumps(d), json.dumps([d], indent=1, sort_keys=True)),
    "Counter": collections.Counter,
    "OrderedDict": collections.OrderedDict,
    "ChainMap": lambda d: dict(collections.ChainMap({}, d)),
    "format": "{a}".format_map,
    "array": lambda d: np.array(d).item() == d,
}


def test_every_method_of_a_dict_is_tried():
    assert vars(dict).keys() - vars(object).keys() <= CALLS.keys()


@pytest.mark.parametrize("make", [make for make, _ in MAPS.values()], ids=MAPS)
@pytest.mark.parametrize("name", [name for name, call in {**CALLS, **READS}.items() if call])
def test_an_unread_map_answers_as_a_dict(name, make):
    call = {**CALLS, **READS}[name]
    m, read = make(graph()), make(graph())
    want = call(
        {key: value.copy() if isinstance(value, dict) else value for key, value in read.items()}
    )
    assert call(m) == want == call(read)
    assert isinstance(m, dict)
    assert type(m) is type(read)


def test_a_table_of_results_beside_each_other():
    pd = pytest.importorskip("pandas")
    G = nx.karate_club_graph()

    def table(**kwargs):
        columns = {"pagerank": nx.pagerank(G, **kwargs), "clustering": nx.clustering(G, **kwargs)}
        return pd.DataFrame({"degree": dict(G.degree()), **columns})

    pd.testing.assert_frame_equal(table(backend="graphblas"), table())
    expected = {u: dict(row) for u, row in nx.floyd_warshall(G).items()}
    for read in (
        pd.DataFrame,
        lambda x: pd.DataFrame.from_dict(x, orient="index"),
        lambda x: pd.DataFrame(list(x.values())),
        lambda x: pd.Series(x[0]).to_frame(),
        lambda x: pd.DataFrame(index=list(G)).assign(length=x[33]),
        lambda x: pd.Series(list(G)).map(x[33]).to_frame(),
    ):
        got = read(nx.floyd_warshall(G, backend="graphblas"))
        want = read(expected)
        pd.testing.assert_frame_equal(got.loc[want.index, want.columns], want, check_dtype=False)


def test_two_unread_maps_are_compared():
    make, _ = MAPS["matrix"]
    a, b, c = (make(graph()) for _ in range(3))
    assert a == b
    assert a["a"] == c["a"]  # `a` is read, and the row of `c` is not
    d = graph().matrix_to_nodenodemap(matrix(), fill_value=0)
    assert a != d
    assert (a != b) is False
    row = c["c"]  # another class, not read
    assert (graph().vector_to_nodemap(Vector.from_coo([0], [0], size=3)) != row) is False


def test_threads_that_read_a_map_first():
    n = 20_000
    G = to_graph(nx.empty_graph(n))
    v = Vector.from_dense(np.arange(n))
    start = threading.Barrier(4)

    def read(m):
        start.wait()
        return len(m), m[n - 1], sum(m.values())

    with ThreadPoolExecutor(4) as pool:
        for _ in range(20):
            m = G.vector_to_nodemap(v)
            assert set(pool.map(read, [m] * 4)) == {(n, n - 1, n * (n - 1) // 2)}


def test_a_map_holds_python_numbers():
    """`json.dumps` refuses a numpy scalar."""
    G = nx.karate_club_graph()
    got = dict(nx.pagerank(G, backend="graphblas"))
    assert json.loads(json.dumps(got)) == {str(node): rank for node, rank in got.items()}


def test_a_map_is_built_once_when_it_is_read():
    v = vector()
    m = graph().vector_to_nodemap(v, fill_value=0)
    built = []
    build, m._build = m._build, lambda: built.append(1) or build()
    assert m.vector is v
    assert isinstance(m, dict)
    assert not built
    m["b"] = 7
    assert m["b"] == 7
    assert built == [1]
    assert m._build is None  # so the graph can go
    assert v.isequal(vector())


# What a thread does with a map that is not read yet; `read` is an equal one that is.
RACES = {
    "a method": lambda m, read: list(m.items()),
    "len": lambda m, read: len(m),
    "dict": lambda m, read: dict(m),
    "json": lambda m, read: json.dumps(m),
    "repr": lambda m, read: repr(m),
    "left of ==": lambda m, read: m == read,
    "right of ==": lambda m, read: read == m,
    "right of !=": lambda m, read: read != m,
}


@pytest.mark.parametrize("call", RACES.values(), ids=RACES)
def test_another_thread_reads_a_map_at_any_moment(call):
    """Just before the k-th line of our code that this thread runs, for each k."""

    def trace(frame, event, arg):
        nonlocal lines_left
        if frame.f_code.co_filename != nodemap.__file__:
            return None
        if event == "line":
            lines_left -= 1
            if lines_left == 0:
                other.start()
                other.join(0.05)  # it goes on later if this thread has the lock
        return trace

    expected = {"a": 1}
    read = NodeMap(vector(), expected.copy)
    assert len(read) == 1
    k = lines_left = 0
    while lines_left <= 0:  # there was a k-th line
        k += 1
        lines_left = k
        m = LazyDict(expected.copy)
        seen = []
        other = threading.Thread(target=lambda m=m, seen=seen: seen.append(dict(m)))
        old = sys.gettrace()
        sys.settrace(trace)
        try:
            got = call(m, read)
        finally:
            sys.settrace(old)
        assert got == call(expected, expected)
        assert type(m) is LazyDict
        if lines_left <= 0:
            other.join()
            assert seen == [expected]
    assert k > 5


def test_a_map_never_looks_empty_while_it_is_built():
    """`json` in another thread would write `{}`: it looks at the size before it calls a method."""
    sizes = []

    def build():
        sizes.append(dict.__len__(m))
        yield "a", 1
        sizes.append(dict.__len__(m))

    m = LazyDict(build)
    assert m == {"a": 1}
    assert min(sizes) > 0


def test_what_looks_past_the_methods_of_an_unread_map_fails():
    """It would write the placeholder, as `ujson` does with any key that has a `str`."""
    pd = pytest.importorskip("pandas")
    G = to_graph(nx.path_graph(3))
    m = G.matrix_to_nodenodemap(algorithms.shortest_path_lengths(G))
    assert len(m) == 3  # its rows are not read
    for table in [pd.Series(m), pd.Series([m[0]]), pd.DataFrame({"row": [m[1]]})]:
        with pytest.raises(UnicodeDecodeError):
            table.to_json()
    assert pd.Series([dict(m[0])]).to_json() == '{"0":{"0":0,"1":1,"2":2}}'
    marshal = pytest.importorskip("marshal")
    with pytest.raises(ValueError, match="unmarshallable"):
        marshal.dumps(m[2])


def test_a_node_like_the_placeholder():
    G = Graph(Matrix.from_coo([0, 1], [1, 0], 1), id_to_key=[b"\xff", b"\x00"])
    m = G.vector_to_nodemap(Vector.from_coo([0, 1], [5, 6]))
    assert b"\xff" in m
    assert dict(m) == {b"\xff": 5, b"\x00": 6}
    [(key, value)] = nodemap._PLACEHOLDER.items()
    assert (key == b"\xff") is (hash(key) == hash(b"\xff")) is False
    assert repr(key) == repr(value) == "<not read yet: pass dict(result) instead>"


def test_a_map_that_could_not_be_built_can_be_read_again():
    m = LazyDict(iter([1, {"a": 1}]).__next__)
    with pytest.raises(TypeError):
        m.keys()
    assert m == {"a": 1}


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


def test_a_large_result_prints_its_first_entries():
    G = to_graph(nx.empty_graph(1001))
    ones = Vector.from_dense(np.ones(1001, int))
    assert repr(G.vector_to_nodemap(ones)) == "{0: 1, 1: 1, 2: 1, ...}"
    del ones[0]
    assert repr(G.vector_to_nodemap(ones)) == repr(dict.fromkeys(range(1, 1001), 1))


def test_a_notebook_shows_a_dict(pair):
    pretty = pytest.importorskip("IPython.lib.pretty").pretty
    m, _ = pair
    assert pretty(m, max_width=5) == pretty(ast.literal_eval(repr(m)), max_width=5)


def test_generalized_degree_counts_missing_as_zero():
    G = nx.complete_graph(4)
    G.add_edge(3, 4)
    got = nx.generalized_degree(G, backend="graphblas")
    assert got == nx.generalized_degree(G)
    assert got[4][17] == 0
    assert nx.generalized_degree(G, 0, backend="graphblas")[17] == 0
