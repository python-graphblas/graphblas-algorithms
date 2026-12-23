import networkx as nx
import numpy as np
import pytest
from graphblas import Matrix

import graphblas_algorithms as ga
from graphblas_algorithms import nxapi
from graphblas_algorithms.interface import Dispatcher

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")


def _outcome(func, *args, **kwargs):
    """What a caller sees: a dict, the nodes and edges of a graph, or the type of an error."""
    try:
        rv = func(*args, **kwargs)
    except Exception as exc:
        return type(exc)
    if isinstance(rv, dict):
        return rv
    rv = Dispatcher.convert_to_nx(rv)
    # Each value with its type: 1 and 1.0 are equal.
    edges = [
        (
            tuple(sorted((u, v), key=repr)) if not rv.is_directed() else (u, v),
            sorted((key, type(value).__name__, value) for key, value in d.items()),
        )
        for u, v, d in rv.edges(data=True)
    ]
    return type(rv), set(rv), sorted(edges, key=repr), dict(rv.graph)


def _shape(edges, *nodes, cls=nx.Graph):
    def make():
        G = cls(edges)
        G.add_nodes_from(nodes)
        return G

    return make


def _power_law(n, seed):
    rng = np.random.default_rng(seed)
    weights = (rng.pareto(2.1, n) + 1) * 2
    return nx.expected_degree_graph(weights.tolist(), seed=seed, selfloops=False)


SHAPES = {
    "null": _shape([]),
    "one node": _shape([], 0),
    "isolated nodes": _shape([], 0, 1, 2),
    "one edge and isolated nodes": _shape([(0, 1)], 2, 3),
    "path": lambda: nx.path_graph(6),
    "star": lambda: nx.star_graph(5),
    "clique and a tail": lambda: nx.lollipop_graph(5, 3),
    "two cliques joined by a path": lambda: nx.barbell_graph(4, 2),
    "nested cores": lambda: nx.Graph(
        [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 5), (5, 3), (3, 6), (4, 6), (5, 6)]
    ),
    "clique after a ring with leaves": lambda: nx.disjoint_union(
        nx.Graph([(0, 1), (1, 2), (2, 0), *((i % 3, i) for i in range(3, 9))]), nx.complete_graph(5)
    ),
    "mixed keys": _shape([("a", 1), (1, (2, "b")), ((2, "b"), "a"), ("a", 3.5)], "c"),
    "shuffled keys": lambda: nx.relabel_nodes(
        nx.barbell_graph(5, 3), {i: 100 - 7 * i for i in range(13)}
    ),
    "gnm": lambda: nx.gnm_random_graph(60, 150, seed=19),
    "power law": lambda: _power_law(300, 19),
    "directed, reciprocal edges": _shape(
        [(1, 2), (2, 1), (2, 3), (2, 4), (3, 4), (4, 3)], cls=nx.DiGraph
    ),
    "directed cycle and a reciprocal pair": _shape(
        [(0, 1), (1, 2), (2, 0), (3, 4), (4, 3)], 5, cls=nx.DiGraph
    ),
    "directed gnm": lambda: nx.gnm_random_graph(60, 200, seed=19, directed=True),
    "self-loop": _shape([(0, 1), (1, 2), (2, 2)]),
    "directed self-loop": _shape([(0, 1), (1, 1)], cls=nx.DiGraph),
}

CALLS = {
    "core_number": [{}],
    "onion_layers": [{}],
    "k_core": [{}, {"k": 0}, {"k": 1}, {"k": 2}, {"k": 3}, {"k": 9}, {"k": -1}, {"k": 1.5}],
    "k_shell": [{}, {"k": 0}, {"k": 1}, {"k": 2}, {"k": 3}, {"k": 2.0}, {"k": 1.5}, {"k": -1}],
    "k_crust": [{}, {"k": 0}, {"k": 1}, {"k": 2}, {"k": 3}, {"k": 1.5}, {"k": -1}],
    "k_corona": [{"k": 0}, {"k": 1}, {"k": 2}, {"k": 3}, {"k": 1.5}, {"k": -1}],
    "k_truss": [{"k": 0}, {"k": 2}, {"k": 2.5}, {"k": 3}, {"k": 3.5}, {"k": 4}, {"k": np.inf}],
}
_CASES = [(name, kwargs) for name, calls in CALLS.items() for kwargs in calls]


@pytest.mark.parametrize(("name", "kwargs"), _CASES, ids=[f"{n}-{k}" for n, k in _CASES])
@pytest.mark.parametrize("shape", SHAPES)
def test_core_names_follow_networkx(shape, name, kwargs):
    func = getattr(nx, name)
    G = SHAPES[shape]()
    G.graph["name"] = shape
    expected = _outcome(func, G, **kwargs)
    G = SHAPES[shape]()
    G.graph["name"] = shape
    assert _outcome(func, G, **kwargs, backend="graphblas") == expected


def _weighted_barbell(weight):
    G = nx.barbell_graph(4, 2)
    for i, (u, v) in enumerate(G.edges):
        G.edges[u, v]["weight"] = weight(i)
    return G


# Each call keeps edges of both weights in a mixed barbell; the defaults are tested above.
_SUBGRAPH_CALLS = {
    "k_core": {},
    "k_shell": {},
    "k_crust": {"k": 3},
    "k_corona": {"k": 3},
    "k_truss": {"k": 4},
}


@pytest.mark.parametrize(
    "weight", [lambda i: i + 0.5, lambda i: i, lambda i: -i], ids=["float", "int", "negative int"]
)
@pytest.mark.parametrize("name", _SUBGRAPH_CALLS)
def test_a_subgraph_keeps_the_weights_and_their_type(name, weight):
    kwargs = _SUBGRAPH_CALLS[name]
    G = _weighted_barbell(weight)
    expected = _outcome(getattr(nx, name), G, **kwargs)
    G = _weighted_barbell(weight)
    assert _outcome(getattr(nx, name), G, **kwargs, backend="graphblas") == expected


def test_k_truss_keeps_weights_that_are_records():
    rows, cols = np.array(nx.barbell_graph(4, 2).to_directed().edges).T
    weights = np.zeros(rows.size, [("cost", np.int64), ("length", np.float64)])
    weights["cost"] = 100 * np.minimum(rows, cols) + np.maximum(rows, cols)
    A = Matrix.from_coo(rows, cols, weights)
    result = ga.k_truss(ga.Graph(A), 4)
    assert result.matrix.nvals == 24
    assert result.matrix.isequal(A[list(result), list(result)].new(mask=result.matrix.S))


def _int_or_float(i):
    return i if i % 2 else i + 0.5


@pytest.mark.parametrize("name", _SUBGRAPH_CALLS)
def test_weights_mixing_ints_and_floats_come_back_as_floats(name):
    """As the backend docs say: a matrix holds one type."""
    kwargs = _SUBGRAPH_CALLS[name]
    expected = getattr(nx, name)(_weighted_barbell(_int_or_float), **kwargs)
    result = Dispatcher.convert_to_nx(
        getattr(nx, name)(_weighted_barbell(_int_or_float), **kwargs, backend="graphblas")
    )
    theirs = {frozenset((u, v)): w for u, v, w in expected.edges(data="weight")}
    ours = {frozenset((u, v)): w for u, v, w in result.edges(data="weight")}
    assert ours == theirs
    assert {type(w) for w in theirs.values()} == {int, float}
    assert {type(w) for w in ours.values()} == {float}


def test_weights_do_not_change_core_numbers():
    G = nx.barbell_graph(4, 2)
    nx.set_edge_attributes(G, dict.fromkeys(G.edges, -3.5), "weight")
    assert nx.core_number(G, backend="graphblas") == nx.core_number(G)


@pytest.mark.parametrize("name", ["k_core", "k_shell", "k_crust", "k_corona"])
@pytest.mark.parametrize("shape", ["nested cores", "power law", "directed, reciprocal edges"])
@pytest.mark.parametrize("k", [None, 1, 1.5, 2])
def test_precomputed_core_numbers_are_read(name, shape, k):
    if name == "k_corona" and k is None:
        k = 3
    func = getattr(nx, name)
    G = SHAPES[shape]()
    H = (ga.DiGraph if G.is_directed() else ga.Graph).from_networkx(G)
    expected = _outcome(func, G, k)
    assert _outcome(func, G, k, core_number=nx.core_number(G), backend="graphblas") == expected
    assert _outcome(func, H, k, core_number=nx.core_number(H)) == expected
    # The caller's numbers are used as given, and a node without one is left out. But in `k_corona`
    # NetworkX looks up every neighbor. The largest may be of a node that is not in `G`.
    nodes = list(G)[name != "k_corona" :]
    other = {"elsewhere": 3.5} | {node: 1 + i % 4 / 2 for i, node in enumerate(nodes)}
    assert _outcome(func, H, k, core_number=other) == _outcome(func, G, k, core_number=other)


@pytest.mark.parametrize("number", ["1", None, 1j])
def test_core_numbers_that_are_not_real(number):
    G = nx.path_graph(2)
    for backend in ["networkx", "graphblas"]:
        with pytest.raises(TypeError):
            nx.k_core(G, 1, {0: 1, 1: number}, backend=backend)


def test_the_backend_graph_answers():
    G = nx.barbell_graph(4, 2)
    expected = nx.core_number(G)
    assert nxapi.core_number(ga.Graph.from_networkx(G)) == expected
    assert nxapi.core_number(ga.DiGraph.from_networkx(G.to_directed())) == {
        node: 2 * core for node, core in expected.items()
    }
