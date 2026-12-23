import networkx as nx
import pytest
from networkx.algorithms.node_classification import harmonic_function, local_and_global_consistency

import graphblas_algorithms as ga

FUNCTIONS = [harmonic_function, local_and_global_consistency]
each_function = pytest.mark.parametrize("func", FUNCTIONS, ids=lambda func: func.__name__)


def _graphs(labels, name="label", weight=None):
    """The same graph twice, with a third part that no label reaches."""
    G = nx.karate_club_graph()
    G.add_edges_from([(40, 41), (40, 40)], weight=1)
    if weight is None:
        G = nx.Graph(list(G.edges))
    nx.set_node_attributes(G, labels, name)
    return G, ga.Graph.from_networkx(G, weight=weight, node_attrs=[name])


@each_function
@pytest.mark.parametrize(
    "labels", [["b", "a"], [1, 0], [2.5, 1], [True, False], [1, "a"], [None, 0]]
)
def test_the_labels_are_networkx_ones(func, labels):
    first, second = labels
    for weight in (None, "weight"):
        G, H = _graphs({33: second, 0: first, 5: first}, weight=weight)
        expected = func(G, backend="networkx")
        assert func(H) == expected
        assert [type(label) for label in func(H)] == [type(label) for label in expected]
        assert len(set(expected)) == 2
        if weight is None:
            assert func(G, backend="graphblas") == expected


def test_the_arguments():
    G, H = _graphs({0: "x", 33: "y"}, name="club")
    for max_iter in (0, 1, 3):
        assert harmonic_function(H, max_iter, "club") == harmonic_function(
            G, max_iter, "club", backend="networkx"
        )
        for alpha in (0, 0.5, 1):
            assert local_and_global_consistency(H, alpha, max_iter, "club") == (
                local_and_global_consistency(G, alpha, max_iter, "club", backend="networkx")
            )


@each_function
def test_errors(func):
    G, H = _graphs({0: "x"})
    for graph in (G, H):
        with pytest.raises(nx.NetworkXError, match="No node on the input graph is labeled by 'no'"):
            func(graph, label_name="no", backend="graphblas")
    with pytest.raises(nx.NetworkXError, match="Graph has no nodes or edges"):
        func(ga.Graph.from_coo([], []))
    with pytest.raises(nx.NetworkXNotImplemented):
        func(ga.DiGraph.from_coo([0], [1]))
    H = ga.Graph.from_coo([0], [1], [-1])
    nx.set_node_attributes(H, {0: "x"}, "label")
    with pytest.raises(ValueError, match="Negative weights are not supported"):
        func(H)


@each_function
def test_weights_that_a_backend_is_not_given(func):
    G, H = _graphs({0: "x", 33: "y"}, weight="weight")
    with pytest.raises(NotImplementedError, match="for the given arguments"):
        func(G, backend="graphblas")
    with nx.config(backend_priority=["graphblas"], fallback_to_nx=True):
        assert func(G) == func(G, backend="networkx") == func(H)


@pytest.mark.parametrize("alpha", [-0.5, 1.5])
def test_an_alpha_that_is_no_share_is_left_to_networkx(alpha):
    G, H = _graphs({0: "x", 33: "y"})
    with pytest.raises(NotImplementedError, match="for the given arguments"):
        local_and_global_consistency(H, alpha, backend="graphblas")
    with nx.config(backend_priority=["graphblas"], fallback_to_nx=True):
        expected = local_and_global_consistency(G, alpha, backend="networkx")
        assert local_and_global_consistency(G, alpha) == expected
