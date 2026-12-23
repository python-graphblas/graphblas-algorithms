"""One rule for `weighted`: what is measured along paths reads the weights as lengths."""

import inspect

import numpy as np
import pytest
from graphblas import Matrix, Vector

import graphblas_algorithms as ga

SENTENCE = (
    "The weights are lengths; `weighted=False` counts edges. If a greater weight means a closer "
    "link, pass `G.with_matrix(1 / G.matrix)`, or `1 - G.matrix` for correlations."
)
# What each function that measures along paths takes after the graph
ALONG_PATHS = {
    "all_pairs_lengths_and_paths": (),
    "all_shortest_paths": (0, 5),
    "approximate_diameter": (),
    "average_shortest_path_length": (),
    "betweenness_centrality": (),
    "center": (),
    "closeness_centrality": (),
    "closeness_vitality": (),
    "diameter": (),
    "distance_from": ([0],),
    "distance_to": ([0],),
    "eccentricity": (),
    "edge_betweenness_centrality": (),
    "floyd_warshall_predecessor_and_distance": (),
    "global_efficiency": (),
    "group_closeness_centrality": ([0, 1],),
    "gutman_index": (),
    "harmonic_centrality": (),
    "approximate_harmonic_centrality": (),
    "harmonic_diameter": (),
    "hyper_wiener_index": (),
    "lengths_and_paths": ([0],),
    "nearest_source": ([0, 5],),
    "periphery": (),
    "predecessor_and_length": (0,),
    "radius": (),
    "schultz_index": (),
    "shortest_path": (0, 5),
    "shortest_path_length": (0, 5),
    "distances": (),
    "single_source_all_shortest_paths": (0,),
    "steiner_tree": ([0, 5],),
    "wiener_index": (),
}
# A resistance is a length too, but has its own argument for strengths, `conductance`.
RESISTANCES = {
    "all_pairs_effective_resistance": (),
    "current_flow_betweenness_centrality": (),
    "current_flow_closeness_centrality": (),
    "edge_current_flow_betweenness_centrality": (),
    "effective_resistance": (0, 5),
}
# These read weights that are not lengths.
OTHERS = {"modularity", "overlapping_modularity", *vars(ga.linalg)}


def _default(func):
    parameter = inspect.signature(func).parameters.get("weighted")
    return None if parameter is None else parameter.default


def test_every_function_along_paths_says_what_its_weights_are():
    functions = {name: func for name, func in vars(ga).items() if inspect.isfunction(func)}
    by_weight = {name for name, func in functions.items() if _default(func) is True}
    assert by_weight - OTHERS == ALONG_PATHS.keys() | RESISTANCES.keys()
    docs = {name: " ".join((func.__doc__ or "").split()) for name, func in functions.items()}
    says_so = {name for name, doc in docs.items() if SENTENCE in doc}
    assert says_so == ALONG_PATHS.keys()


def _plain(result):
    if isinstance(result, ga.Graph):  # which keeps weights that were not read
        return sorted(result.edges)
    if isinstance(result, (Matrix, Vector)):
        return [np.round(np.asarray(part, float), 9).tolist() for part in result.to_coo()]
    if isinstance(result, dict):
        return {key: _plain(value) for key, value in result.items()}
    if isinstance(result, (tuple, list)) or hasattr(result, "__next__"):
        return [_plain(part) for part in result]
    return round(float(result), 9)


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("name", [*ALONG_PATHS, *RESISTANCES])
def test_weights_are_read_unless_told_not_to(name, directed):
    # The way round by 2, 3 and 4 is longer in edges than the edge from 1 to 5, and shorter in all.
    source = [0, 1, 1, 2, 3, 4, 5]
    target = [1, 5, 2, 3, 4, 5, 0]
    weights = [0.5, 9.0, 0.5, 0.5, 0.5, 0.5, 7.5]
    G, edges = ga.Graph.from_coo(source, target, weights), ga.Graph.from_coo(source, target)
    if directed and name not in {
        *RESISTANCES,
        "gutman_index",
        "hyper_wiener_index",
        "schultz_index",
        "steiner_tree",
    }:
        G, edges = G.to_directed(), edges.to_directed()
    func = getattr(ga, name)
    args = ALONG_PATHS.get(name, RESISTANCES.get(name))
    seed = {"seed": 0} if "seed" in inspect.signature(func).parameters else {}
    by_edges = _plain(func(edges, *args, **seed))
    assert _plain(func(edges, *args, **seed, weighted=False)) == by_edges
    assert _plain(func(G, *args, **seed, weighted=False)) == by_edges
    by_weight = _plain(func(G, *args, **seed))
    assert by_weight != by_edges
    assert _plain(func(G, *args, **seed, weighted=True)) == by_weight


def test_strengths_to_lengths():
    # Of integers too, whose multiplicative inverse as integers is 0
    trade = ga.Graph.from_edges(["a", "b", "a"], ["b", "c", "c"], [100, 50, 1])
    lengths = trade.with_matrix(1 / trade.matrix)
    assert ga.shortest_path(trade, "a", "c") == ["a", "c"]
    assert ga.shortest_path(lengths, "a", "c") == ["a", "b", "c"]
    assert ga.shortest_path_length(lengths, "a", "c") == pytest.approx(0.03)


def test_a_graph_in_pieces():
    U = ga.Graph.from_coo([0, 2], [1, 3], [2.0, 3.0])
    D = ga.DiGraph.from_coo([0, 1, 2], [1, 2, 1], [2.0, 3.0, 4.0])
    for func in [
        ga.diameter,
        ga.radius,
        ga.center,
        ga.periphery,
        ga.eccentricity,
        ga.approximate_diameter,
        ga.average_shortest_path_length,
    ]:
        for G, name in [(U, "connected"), (D, "strongly_connected")]:
            for weighted in [False, True]:
                with pytest.raises(ga.exceptions.NoPath, match=f"ga.{name}_components"):
                    func(G, weighted=weighted)


def test_nan_keeps_a_graph_from_being_connected():
    U = ga.Graph.from_coo([0, 1], [1, 2], [2.0, np.nan])
    for G in [U, U.to_directed()]:
        for func in [ga.diameter, ga.eccentricity, ga.average_shortest_path_length]:
            with pytest.raises(ga.exceptions.NoPath, match="A weight is NaN"):
                func(G)
            func(G, weighted=False)


@pytest.mark.parametrize("weights", [[1.0, 0.0], [1e-300, 1e300]])
def test_betweenness_names_the_way_without_weights(weights):
    G = ga.Graph.from_coo([0, 1, 1], [1, 2, 3], [*weights, 1.0])
    for func in [ga.betweenness_centrality, ga.edge_betweenness_centrality]:
        with pytest.raises(NotImplementedError, match="`weighted=False` counts edges"):
            func(G)
        assert func(G, weighted=False).nvals
