import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms import nxapi
from graphblas_algorithms.interface import Dispatcher

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")


def _outcome(func, *args, **kwargs):
    """What a caller sees: a dict, a graph as NetworkX would hold it, or an error.

    Neither a dict's order nor a graph's node order is compared: NetworkX's follows the order it
    happens to take nodes in, and the backend's follows node ids.
    """
    try:
        rv = func(*args, **kwargs)
    except Exception as exc:
        return type(exc), str(exc)
    if isinstance(rv, dict):
        return {key: (type(value).__name__, value) for key, value in rv.items()}
    rv = Dispatcher.convert_to_nx(rv)
    # Each value with its type: 1 and 1.0 are equal.
    edges = [
        (
            tuple(sorted((u, v), key=repr)) if not rv.is_directed() else (u, v),
            sorted((key, type(value).__name__, value) for key, value in d.items()),
        )
        for u, v, d in rv.edges(data=True)
    ]
    nodes = dict(rv.nodes(data=True))
    assert len(nodes) == len(rv)
    return type(rv), nodes, sorted(edges, key=repr), dict(rv.graph)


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
}
_CASES = [(name, kwargs) for name, calls in CALLS.items() for kwargs in calls]


@pytest.mark.parametrize(("name", "kwargs"), _CASES, ids=[f"{n}-{k}" for n, k in _CASES])
@pytest.mark.parametrize("shape", SHAPES)
def test_core_names_follow_networkx(shape, name, kwargs):
    """Values, a subgraph's nodes with their data and its edges, and every error."""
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
_SUBGRAPH_CALLS = {"k_core": {}, "k_shell": {}, "k_crust": {"k": 3}, "k_corona": {"k": 3}}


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


def _int_or_float(i):
    return i if i % 2 else i + 0.5


@pytest.mark.parametrize("name", _SUBGRAPH_CALLS)
def test_weights_mixing_ints_and_floats_come_back_as_floats(name):
    """Today's answer, as the backend docs say; a fix that keeps each type will fail this."""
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


@pytest.mark.parametrize("name", ["core_number", "onion_layers", "k_core", "k_corona"])
def test_multigraphs_are_refused(name):
    G = nx.MultiGraph([(0, 1), (0, 1), (1, 2)])
    args = (1,) if name == "k_corona" else ()
    with pytest.raises(nx.NetworkXNotImplemented, match="not implemented for multigraph type"):
        getattr(nxapi, name)(G, *args)


@pytest.mark.parametrize(
    ("args", "kwargs"),
    [((), {"core_number": {0: 1, 1: 1, 2: 1}}), ((None, {0: 1}), {}), ((1j,), {}), (("2",), {})],
)
@pytest.mark.parametrize("name", ["k_core", "k_shell", "k_crust", "k_corona"])
def test_a_precomputed_core_number_or_an_odd_k_is_left_to_networkx(name, args, kwargs):
    G = nx.path_graph(3)
    if name == "k_corona" and not args:
        args = (1,)
    assert "networkx serves it" in Dispatcher.can_run(name, (G, *args), kwargs)
    with pytest.raises(NotImplementedError, match="networkx serves it"):
        getattr(nxapi, name)(ga.Graph.from_networkx(G), *args, **kwargs)


@pytest.mark.parametrize("k", [None, 1, np.int64(2), 1.5, True])
def test_a_real_k_is_served(k):
    G = nx.path_graph(3)
    assert Dispatcher.can_run("k_core", (G, k), {}) is True


def test_the_backend_graph_answers():
    G = nx.barbell_graph(4, 2)
    expected = nx.core_number(G)
    assert nxapi.core_number(ga.Graph.from_networkx(G)) == expected
    assert nxapi.core_number(ga.DiGraph.from_networkx(G.to_directed())) == {
        node: 2 * core for node, core in expected.items()
    }
