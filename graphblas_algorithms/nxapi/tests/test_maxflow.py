"""The four names of NetworkX's for a maximum flow and a minimum cut."""

import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga

from ...algorithms.tests.test_flow import CAPACITIES, check_flow, random_graphs

FUNCTIONS = [nx.maximum_flow, nx.maximum_flow_value, nx.minimum_cut, nx.minimum_cut_value]
each_function = pytest.mark.parametrize("func", FUNCTIONS, ids=lambda func: func.name)


@pytest.fixture
def pipes():
    G = nx.DiGraph()
    G.add_edge("s", "a", capacity=3)
    G.add_edge("a", "t", capacity=2)
    G.add_edge("s", "t", capacity=1)
    return G


@pytest.mark.parametrize("kind", ["small", "unlimited", "odd"])
def test_against_networkx(kind):
    values = []
    for seed in range(40):
        G, H = random_graphs(seed, CAPACITIES[kind])
        source, target = list(G)[:2]
        try:
            value, flow = nx.maximum_flow(G, source, target)
        except nx.NetworkXUnbounded:
            for func in FUNCTIONS:
                with pytest.raises(nx.NetworkXUnbounded, match=r"^Infinite capacity path, .*\.$"):
                    func(H, source, target)
            continue
        values.append(value)
        ours = nx.maximum_flow(H, source, target)
        assert ours[0] == value
        assert {u: set(row) for u, row in ours[1].items()} == {u: set(G[u]) for u in G}
        positive = {u: {v: x for v, x in row.items() if x} for u, row in ours[1].items()}
        check_flow(G, source, target, value, positive)
        assert nx.minimum_cut(H, source, target) == nx.minimum_cut(G, source, target)
        assert nx.maximum_flow_value(H, source, target) == value
        assert nx.minimum_cut_value(H, source, target) == value
    assert np.count_nonzero(values) > 5


@each_function
def test_errors(func, pipes):
    H = ga.DiGraph.from_networkx(pipes, weight="capacity")
    for args, kwargs in [
        (("s", "s"), {}),
        (("s", "absent"), {}),
        (("absent", "s"), {}),
        (("s", "t"), {"cutoff": 1}),
        (("s", "t"), {"flow_func": "dinitz"}),
    ]:
        with pytest.raises(nx.NetworkXError) as theirs:
            func(pipes, *args, **kwargs)
        with pytest.raises(nx.NetworkXError) as ours:
            func(H, *args, **kwargs)
        assert str(ours.value) == str(theirs.value)


@each_function
def test_which_algorithm(func, pipes):
    """All of them find the same value. An option such as `cutoff` can change it."""
    from networkx.algorithms import flow

    H = ga.DiGraph.from_networkx(pipes, weight="capacity")
    expected = func(pipes, "s", "t")
    for flow_func in (
        flow.boykov_kolmogorov,
        flow.dinitz,
        flow.edmonds_karp,
        flow.preflow_push,
        flow.shortest_augmenting_path,
    ):
        assert func(H, "s", "t", flow_func=flow_func) == expected
        ours = getattr(ga.nxapi, func.name)
        with pytest.raises(NotImplementedError, match="`cutoff` is not supported"):
            ours(H, "s", "t", flow_func=flow_func, cutoff=1)
        with pytest.raises(NotImplementedError):
            func(H, "s", "t", flow_func=flow_func, cutoff=1)
    for kwargs in ({"flow_func": lambda *args, **kwargs: None}, {"capacity": lambda u, v, d: 1}):
        with pytest.raises(NotImplementedError):
            func(H, "s", "t", **kwargs)


@each_function
def test_edges_without_a_capacity(func, pipes):
    """They have no limit, so a graph with none of that name cannot stop a flow."""
    unlimited = "^Infinite capacity path, flow unbounded above. The edges have no attribute "
    H = ga.DiGraph.from_edges("sas", "att", [3, 2, 1])
    assert func(H, "s", "t", capacity="weight") == func(pipes, "s", "t")
    with pytest.raises(
        nx.NetworkXUnbounded, match=f"{unlimited}'capacity', .* 'weight': pass that as `capacity`"
    ):
        func(H, "s", "t")
    for G in (H, ga.DiGraph.from_edges("sas", "att")):
        with pytest.raises(nx.NetworkXUnbounded, match=f"{unlimited}None, which makes them inf"):
            func(G, "s", "t", capacity=None)
        assert func(G, "t", "s") == func(pipes, "t", "s")  # no path


@each_function
@pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")
def test_a_networkx_graph(func, pipes):
    """What one matrix or SciPy cannot hold is left to NetworkX, unless this backend is named."""
    expected = func(pipes, "s", "t", backend="networkx")
    assert func(pipes, "s", "t", backend="graphblas") == expected
    pipes["a"]["t"]["capacity"] = 2.5
    pipes.__networkx_cache__.clear()
    expected = func(pipes, "s", "t", backend="networkx")
    with nx.config.backend_priority(algos=["graphblas"]):
        assert func(pipes, "s", "t") == expected
    with pytest.raises(NotImplementedError):
        func(pipes, "s", "t", backend="graphblas")


@each_function
@pytest.mark.parametrize("label", [7, "x", [1, 2]], ids=repr)
def test_edges_with_other_attributes(func, label):
    """Only the capacity is read, and an edge without one has no limit."""
    G = nx.DiGraph()
    G.add_edge("s", "a", capacity=5, cost=1, label=label)
    G.add_edge("a", "t", capacity=2, cost=9)
    G.add_edge("a", "b", cost=4)
    G.add_edge("b", "t", capacity=1, cost=3, label=label)
    with pytest.raises(NotImplementedError):
        nx.to_edgelist(G, backend="graphblas")
    assert func(G, "s", "t", backend="graphblas") == func(G, "s", "t")
    # A call for another attribute must not get the capacities, nor the other way round
    assert nx.volume(G, ["a"], weight="cost", backend="graphblas") == 13
    with pytest.warns(UserWarning, match="cached graph is being used"):
        assert func(G, "s", "t", backend="graphblas") == func(G, "s", "t")
    assert func(G, "s", "t", "cost", backend="graphblas") == func(G, "s", "t", "cost")


def test_edges_on_which_nothing_flows():
    """A self-loop, and an edge with a negative capacity, are in the result with a 0."""
    A = np.array([[4, 3, 0], [0, 0, 2], [-1, 0, 0]])
    G = nx.from_numpy_array(A, create_using=nx.DiGraph, edge_attr="capacity")
    H = ga.DiGraph.from_networkx(G, weight="capacity")
    assert nx.maximum_flow(H, 0, 2) == (2, {0: {0: 0, 1: 2}, 1: {2: 2}, 2: {0: 0}})
    assert nx.maximum_flow(G, 0, 2) == nx.maximum_flow(H, 0, 2)


def test_types_beside_an_edge_without_a_limit():
    """The capacities are all floats then. NetworkX has integers, as the capacities it read."""
    G = nx.DiGraph()
    G.add_weighted_edges_from([("s", "a", 3), ("a", "t", float("inf")), ("t", "s", 2)], "capacity")
    H = ga.DiGraph.from_networkx(G, weight="capacity")
    for graph in [G, H]:
        value, flow = nx.maximum_flow(graph, "s", "t")
        assert (value, flow) == (3, {"s": {"a": 3}, "a": {"t": 3}, "t": {"s": 0}})
        assert {type(x) for x in [value, *(y for row in flow.values() for y in row.values())]} == {
            int
        }
        source_side, target_side = nx.minimum_cut(graph, "s", "t")[1]
        assert (type(source_side), type(target_side)) == (set, set)
