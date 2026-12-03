"""Bool edge weights are left to NetworkX, which adds Python's as ints and returns them as bools.

NetworkX adds `True` as 1 and NumPy's `np.True_ + np.True_` as a logical or, and some of its
answers hold a weight as it was given: `floyd_warshall_predecessor_and_distance`'s distance
along one edge, `ego_graph`'s edges, `adjacency_matrix`. A matrix of bools has no plus, and
one of ints or floats has lost which values were bools, so the conversion refuses a bool
anywhere among the values it reads, and NetworkX answers.
"""

import math
import numbers

import networkx as nx
import numpy as np
import pytest
from networkx.utils.backends import _registered_algorithms

from graphblas_algorithms.interface import Dispatcher, _declared
from graphblas_algorithms.tests._dispatched import dispatcher_functions

pytestmark = pytest.mark.filterwarnings(
    "ignore:Note. conversions to backend graphs", "ignore::RuntimeWarning"
)

# Each kind of bool weight, by edge index: all bools, Python's or NumPy's, or bools beside ints
# or floats. Each has a twin: its values with each bool an int.
BOOLS = {
    "bool": lambda i: i % 3 != 2,
    "all True": lambda i: True,
    "all False": lambda i: False,
    "np.bool_": lambda i: np.bool_(i % 3 != 2),
    "bool+int": lambda i: True if i % 2 else i + 2,
    "np.bool_+int": lambda i: np.True_ if i % 2 else i + 2,
    "bool+float": lambda i: True if i % 2 else i + 0.5,
    "False+float": lambda i: False if i % 2 else i + 0.5,
    "np.bool_+float": lambda i: np.True_ if i % 2 else i + 0.5,
}
EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (3, 4)]


def twin(make):
    def made(i):
        value = make(i)
        return int(value) if isinstance(value, bool | np.bool_) else value

    return made


def graph(directed, loop, make, attr="weight"):
    G = nx.DiGraph() if directed else nx.Graph()
    for i, (u, v) in enumerate(EDGES + [(2, 2)] * loop):
        G.add_edge(u, v, **{attr: make(i)})
    return G


@pytest.mark.parametrize("loop", [False, True], ids=["", "self-loop"])
@pytest.mark.parametrize("directed", [False, True], ids=["undirected", "directed"])
@pytest.mark.parametrize("name", ["pagerank", "ego_graph"])
@pytest.mark.parametrize("kind", BOOLS)
def test_a_bool_weight_is_refused_at_conversion(kind, name, directed, loop):
    """Whatever the bools sit beside, and whatever dtype the matrix takes; their twins convert.

    `ego_graph` rebuilds its input from the matrix, so its conversion reads every value first.
    """
    make = BOOLS[kind]
    G = graph(directed, loop, make, attr="cost")
    if kind == "np.bool_" and loop and not directed:
        # NetworkX negates an undirected self-loop's value as it converts, which NumPy refuses
        # for a bool; that TypeError is refused before the values are read.
        reason = "cannot hold"
    else:
        reason = "Edge attribute 'cost' has bool values"
    with pytest.raises(NotImplementedError, match=reason):
        Dispatcher.convert_from_nx(G, edge_attrs={"cost": 1}, name=name)
    H = Dispatcher.convert_from_nx(
        graph(directed, loop, twin(make), "cost"), {"cost": 1}, name=name
    )
    assert H._A.dtype.np_type.kind in "if"


@pytest.mark.parametrize("where", ["edge", "self-loop"])
@pytest.mark.parametrize("beside", [5, 5.5])
@pytest.mark.parametrize("directed", [False, True], ids=["undirected", "directed"])
@pytest.mark.parametrize("value", [True, False, np.True_, np.False_], ids=repr)
def test_a_lone_bool_among_many_numbers_is_found(value, directed, beside, where):
    """A bool is held as 1 or 0; with few of those, each is looked up in the graph by itself."""
    G = nx.cycle_graph(20, create_using=nx.DiGraph if directed else nx.Graph)
    nx.set_edge_attributes(G, beside, "cost")
    u, v = (7, 8) if where == "edge" else (3, 3)
    G.add_edge(u, v, cost=value)
    if isinstance(value, np.bool_) and where == "self-loop" and not directed:
        reason = "cannot hold"  # NetworkX's conversion negates it, which NumPy refuses
    else:
        reason = "Edge attribute 'cost' has bool values"
    with pytest.raises(NotImplementedError, match=reason):
        Dispatcher.convert_from_nx(G, edge_attrs={"cost": 1}, name="pagerank")
    G.add_edge(u, v, cost=int(value))  # its twin: a lone 1 or 0
    A = Dispatcher.convert_from_nx(G, edge_attrs={"cost": 1}, name="pagerank")._A
    assert A[u, v].value == int(value)


def test_a_bool_in_an_attribute_not_read_is_no_matter():
    G = graph(True, True, lambda i: i + 1)
    nx.set_edge_attributes(G, True, "flag")
    A = Dispatcher.convert_from_nx(G, edge_attrs={"weight": 1}, name="pagerank")._A
    assert A.dtype.np_type.kind == "i"
    A = Dispatcher.convert_from_nx(G, edge_attrs=None, name="pagerank")._A
    assert A.nvals == len(EDGES) + 1
    # An attribute no edge has is no weight: the unweighted graph.
    A = Dispatcher.convert_from_nx(G, edge_attrs={"absent": 1}, name="pagerank")._A
    assert A.nvals == len(EDGES) + 1


# Names that rebuild their input from its matrix, each with its arguments after the graph.
REBUILDS = {"reverse": (), "k_truss": (2,), "k_core": (), "ego_graph": (0,)}


@pytest.mark.parametrize("kind", ["bool", "bool+int", "bool+float", "np.bool_+float"])
@pytest.mark.parametrize("name", REBUILDS)
def test_networkx_rebuilds_a_graph_with_bool_weights(name, kind, backend_priority):
    """NetworkX's graph, its bools as they were given."""
    directed = name == "reverse"
    func = _registered_algorithms[name]
    expected = outcome(
        func, (graph(directed, False, BOOLS[kind]), *REBUILDS[name]), {"backend": "networkx"}
    )
    assert expected[0] == "answer"
    with backend_priority("generators"):
        got = outcome(func, (graph(directed, False, BOOLS[kind]), *REBUILDS[name]), {})
    assert agree(got, expected)
    _graph, _directed, _nodes, edges = expected[1]
    kinds = {scalar[1] for _edge, (_map, items) in edges for _key, scalar in items}
    assert "bool" in kinds


def _kind(x):
    if isinstance(x, bool | np.bool_):
        return "bool"
    if isinstance(x, numbers.Integral):
        return "int"
    if isinstance(x, numbers.Real):
        return "float"
    if isinstance(x, numbers.Complex):
        return "complex"
    return None


def settle(value, depth=0):
    """`value` as plain data, each scalar with its kind: bool, int, float or complex."""
    if depth > 6:
        return ("repr", repr(value))
    value = Dispatcher.convert_to_nx(value)
    if isinstance(value, nx.Graph):
        edges = (
            (repr((u, v) if value.is_directed() else tuple(sorted((u, v)))), settle(d, depth + 1))
            for u, v, d in value.edges(data=True)
        )
        return ("graph", value.is_directed(), sorted(map(repr, value.nodes)), sorted(edges))
    if type(value).__module__.startswith("scipy.sparse"):
        return ("matrix", value.dtype.kind, settle(value.toarray().tolist(), depth + 1))
    if type(value).__module__.split(".")[0] == "graphblas":  # a Matrix or Vector
        dense = value.to_dense(fill_value=0)
        return ("matrix", dense.dtype.kind, settle(dense.tolist(), depth + 1))
    if isinstance(value, np.ndarray):
        return ("array", value.dtype.kind, settle(value.tolist(), depth + 1))
    if (kind := _kind(value)) is not None:
        return ("scalar", kind, complex(value) if kind == "complex" else float(value))
    if hasattr(value, "items") and not isinstance(value, str | bytes):
        return ("map", sorted((repr(k), settle(v, depth + 1)) for k, v in value.items()))
    if isinstance(value, str | bytes) or value is None:
        return ("plain", repr(value))
    if isinstance(value, set | frozenset):
        return ("set", sorted(map(repr, value)))
    if hasattr(value, "__iter__"):
        return ("list", [settle(v, depth + 1) for v in value])
    return ("repr", repr(value))


def same(a, b):
    """Whether settled `a` and `b` agree: floats within rel 1e-9, the rest and kinds exactly."""
    if type(a) is not type(b):
        return False
    if isinstance(a, tuple) and len(a) == 3 and a[0] == "scalar" == b[0]:
        if a[1] != b[1]:
            return False
        x, y = a[2], b[2]
        if isinstance(x, complex):
            return x == y
        if math.isnan(x) or math.isnan(y):
            return math.isnan(x) and math.isnan(y)
        return x == y or abs(x - y) <= max(1e-12, 1e-9 * max(abs(x), abs(y)))
    if isinstance(a, tuple | list):
        return len(a) == len(b) and all(map(same, a, b))
    return a == b


def outcome(func, args, kwargs):
    try:
        result = func(*args, **kwargs)
    except Exception as exc:
        return ("error", type(exc).__name__, str(exc))
    try:
        return ("answer", settle(result))
    except Exception as exc:
        return ("error as read", type(exc).__name__, str(exc))


def agree(got, expected):
    if got[0] == expected[0] == "answer":
        return same(got[1], expected[1])
    return got == expected


RECIPES = [(), (0,), (0, 3), ([0, 1],), ([0, 1], [2, 3]), ([{0, 1, 2}, {3, 4}],)]


def _weighted_names():
    functions = dispatcher_functions()
    return sorted(
        name
        for name in functions
        if name in _registered_algorithms and _declared(name).attribute_parameters
    )


WEIGHTED = _weighted_names()


def test_the_weighted_names_are_listed():
    """A guard on the listing: the names whose answers hold a weight as given are among them."""
    assert len(WEIGHTED) >= 40
    holders = {"floyd_warshall_predecessor_and_distance", "ego_graph", "adjacency_matrix"}
    assert holders | {"mutual_weight", "pagerank"} <= set(WEIGHTED)


@pytest.mark.parametrize("name", WEIGHTED)
def test_networkx_answers_every_weighted_name_with_bool_weights(name, backend_priority):
    """The answer, or error, NetworkX gives, with this backend first in NetworkX's priority."""
    func = _registered_algorithms[name]
    parameter = _declared(name).attribute_parameters[0]
    kwargs = {parameter: "weight"}
    wrong = []
    calls = 0
    for directed in (False, True):
        numeric = graph(directed, True, lambda i: i + 1)
        recipe = next(
            (
                args
                for args in RECIPES
                if outcome(func, (numeric, *args), {**kwargs, "backend": "networkx"})[0] == "answer"
            ),
            None,
        )
        if recipe is None:
            continue
        for kind, make in BOOLS.items():
            for loop in (False, True):
                expected = outcome(
                    func, (graph(directed, loop, make), *recipe), {**kwargs, "backend": "networkx"}
                )
                with backend_priority("algos"), backend_priority("generators"):
                    got = outcome(func, (graph(directed, loop, make), *recipe), kwargs)
                calls += 1
                if not agree(got, expected):
                    wrong.append(f"{kind} directed={directed} loop={loop}: {got} vs {expected}")
    assert not wrong, "\n".join(wrong)
    assert calls >= 2 * len(BOOLS)  # some names NetworkX takes in one direction only
