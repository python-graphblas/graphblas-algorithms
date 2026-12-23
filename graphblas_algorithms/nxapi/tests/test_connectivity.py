"""NetworkX's names for connectivity, minimum cuts and disjoint paths."""

import math

import networkx as nx
import pytest
from networkx.algorithms import connectivity, flow

import graphblas_algorithms as ga

from ...algorithms.tests.test_connectivity import CLASSES, is_apart, random_graphs

WHOLE = [nx.edge_connectivity, nx.node_connectivity, nx.minimum_edge_cut, nx.minimum_node_cut]
PAIR = [
    connectivity.local_edge_connectivity,
    connectivity.local_node_connectivity,
    connectivity.minimum_st_edge_cut,
    connectivity.minimum_st_node_cut,
    nx.edge_disjoint_paths,
    nx.node_disjoint_paths,
]


def outcome(func, *args, **kwargs):
    """What can be compared: the number, or how many edges, nodes or paths, or the error."""
    try:
        result = func(*args, **kwargs)
        result = result if isinstance(result, int | set) else list(result)
    except nx.NetworkXException as e:
        return type(e), str(e)
    return result if type(result) is int else (type(result), len(result))


@pytest.mark.parametrize("func", WHOLE, ids=lambda func: func.name)
def test_the_whole_graph(func):
    for seed in range(80):
        G, H = random_graphs(seed, 9)
        if len(G) == 1:
            continue
        ours = outcome(func, H)
        if G.is_directed() and "node" in func.name:
            # NetworkX before 3.7 looked at paths in one direction only
            value = ga.node_connectivity(H)
            is_error = func is nx.minimum_node_cut and not nx.is_weakly_connected(G)
            assert is_error or ours in {value, (set, value)}
        else:
            assert ours == outcome(func, G), seed


@pytest.mark.parametrize("func", WHOLE + PAIR, ids=lambda func: func.name)
def test_a_pair(func):
    for seed in range(80):
        G, H = random_graphs(seed, 9)
        s, t, *_ = G
        ours = func(H, s, t)
        if G.has_edge(s, t) and func.name in {"minimum_node_cut", "minimum_st_node_cut"}:
            assert ours == set()
            continue
        # NetworkX before 3.7 took an edge from `t` to `s` for one that no nodes can cut
        if not (G.has_edge(t, s) and func.name in {"minimum_node_cut", "minimum_st_node_cut"}):
            assert outcome(func, H, s, t) == outcome(func, G, s, t), seed
        if "cut" in func.name:
            K = G.copy()
            (K.remove_edges_from if "edge" in func.name else K.remove_nodes_from)(ours)
            assert is_apart(K, s, t)
            if "edge" in func.name:
                assert ours <= set(G.to_directed().edges)


def test_errors():
    G = nx.path_graph(4)
    for K in [G, nx.empty_graph(3), nx.Graph(), nx.DiGraph(), nx.path_graph(3, nx.DiGraph)]:
        H = CLASSES[K.is_directed()].from_networkx(K)
        for func in [nx.edge_connectivity, nx.minimum_edge_cut]:
            assert outcome(func, H) == outcome(func, K)
        if not K.is_directed() or not K:
            for func in [nx.node_connectivity, nx.minimum_node_cut]:
                assert outcome(func, H) == outcome(func, K)
    H = ga.Graph.from_networkx(G)
    for func in WHOLE:
        assert outcome(func, H, 1) == outcome(func, G, 1)
        assert outcome(func, H, t=1) == outcome(func, G, t=1)
        assert outcome(func, H, 1, 9) == outcome(func, G, 1, 9)
    for func in WHOLE + PAIR:
        assert outcome(func, H, 1, 9) == (nx.NetworkXError, "node 9 not in graph")
        assert outcome(func, H, 1, 1) == (
            nx.NetworkXError,
            "source and sink are the same node",
        )
        assert outcome(func, H, 0, 1, flow_func=3) == (
            nx.NetworkXError,
            "flow_func has to be callable.",
        )
    for func in PAIR:  # NetworkX's functions for nodes raise a KeyError
        for s, t in [(None, None), (None, 1)]:
            assert outcome(func, H, s, t) == (nx.NetworkXError, "node None not in graph")


def test_flow_func_and_cutoff():
    G = nx.complete_graph(7)
    H = ga.Graph.from_networkx(G)
    for flow_func in [
        None,
        flow.boykov_kolmogorov,
        flow.dinitz,
        flow.edmonds_karp,
        flow.preflow_push,
        flow.shortest_augmenting_path,
    ]:
        for cutoff in [None, 1, 2.5, 3, 6, 9, float("inf")]:
            kwargs = {"flow_func": flow_func, "cutoff": cutoff}
            assert nx.edge_connectivity(H, **kwargs) == nx.edge_connectivity(G, **kwargs)
            for func in [
                nx.edge_connectivity,
                connectivity.local_edge_connectivity,
                connectivity.local_node_connectivity,
            ]:
                assert func(H, 0, 1, **kwargs) == func(G, 0, 1, **kwargs)
            for func in [nx.edge_disjoint_paths, nx.node_disjoint_paths]:
                assert len(list(func(H, 0, 1, **kwargs))) == min(6, math.ceil(min(cutoff or 6, 9)))
    assert nx.edge_connectivity(H, 0, 1, cutoff=-1) == nx.edge_connectivity(G, 0, 1, cutoff=-1) == 0
    assert nx.is_k_edge_connected(G, 6, backend="networkx")
    for func in [nx.edge_disjoint_paths, nx.node_disjoint_paths]:
        with pytest.raises(nx.NetworkXNoPath):
            next(func(H, 0, 1, cutoff=0))


@pytest.mark.parametrize("func", PAIR, ids=lambda func: func.name)
def test_what_is_reused_is_declined(func):
    G = nx.complete_graph(4)
    kind = "node" if "node" in func.name else "edge"
    build = getattr(connectivity, f"build_auxiliary_{kind}_connectivity")
    auxiliary = build(G)
    for H in [G, ga.Graph.from_networkx(G)]:
        for name in ["auxiliary", "residual"]:
            with pytest.raises(NotImplementedError):
                outcome(func, H, 0, 1, **{name: auxiliary}, backend="graphblas")
