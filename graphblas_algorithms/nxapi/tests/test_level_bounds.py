"""A bound on the levels of a breadth-first walk, read as NetworkX reads it.

NetworkX steps on while `cutoff > level` (`depth_limit > depth` for the bfs names), so a
float cutoff of 2.5 reaches nodes 3 edges out, and NaN, 0 or a negative cutoff only the
source. `descendants_at_distance` gives the layer whose index equals `distance`, so none for
2.5, NaN, inf or a negative distance. Each answer here is NetworkX's, through the backend.
"""

import math
import warnings
from decimal import Decimal
from fractions import Fraction

import networkx as nx
import numpy as np
import pytest

from graphblas_algorithms import nxapi

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")

BOUNDS = {
    "2.5": 2.5,
    "2.0": 2.0,
    "1.5": 1.5,
    "0.5": 0.5,
    "0.0": 0.0,
    "-0.5": -0.5,
    "-1.0": -1.0,
    "-1": -1,
    "2": 2,
    "inf": math.inf,
    "-inf": -math.inf,
    "nan": math.nan,
    "10**400": 10**400,
    "-10**400": -(10**400),
    "float32 1.5": np.float32(1.5),
    "float32 nan": np.float32(math.nan),
}


def branched(directed):
    """Nodes added first, so a breadth-first tree is NetworkX's; node 7 is isolated."""
    G = nx.DiGraph() if directed else nx.Graph()
    G.add_nodes_from(range(8))
    G.add_edges_from([(0, 1), (0, 5), (1, 2), (1, 5), (2, 3), (3, 4), (4, 6)])
    return G


CALLS = {
    "single_source_shortest_path_length": lambda G, b, **kw: dict(
        nx.single_source_shortest_path_length(G, 0, cutoff=b, **kw)
    ),
    "single_target_shortest_path_length": lambda G, b, **kw: dict(
        nx.single_target_shortest_path_length(G, 4, cutoff=b, **kw)
    ),
    "all_pairs_shortest_path_length": lambda G, b, **kw: {
        source: dict(row) for source, row in nx.all_pairs_shortest_path_length(G, cutoff=b, **kw)
    },
    "bfs_edges": lambda G, b, **kw: list(nx.bfs_edges(G, 0, depth_limit=b, **kw)),
    "bfs_edges reverse": lambda G, b, **kw: list(
        nx.bfs_edges(G, 6, reverse=True, depth_limit=b, **kw)
    ),
    "bfs_successors": lambda G, b, **kw: list(nx.bfs_successors(G, 0, depth_limit=b, **kw)),
    "descendants_at_distance": lambda G, b, **kw: set(nx.descendants_at_distance(G, 0, b, **kw)),
}


@pytest.mark.parametrize("bound", BOUNDS.values(), ids=BOUNDS.keys())
@pytest.mark.parametrize("name", sorted(CALLS))
@pytest.mark.parametrize("directed", [False, True], ids=["undirected", "directed"])
def test_a_bound_as_networkx_reads_it(name, bound, directed):
    expected = CALLS[name](branched(directed), bound)
    assert CALLS[name](branched(directed), bound, backend="graphblas") == expected


@pytest.mark.parametrize("bound", BOUNDS.values(), ids=BOUNDS.keys())
@pytest.mark.parametrize("chunksize", [1, 3, None])
def test_all_pairs_in_any_batch_width(bound, chunksize):
    G = branched(False)
    expected = CALLS["all_pairs_shortest_path_length"](G, bound)
    got = {
        s: dict(row)
        for s, row in nxapi.all_pairs_shortest_path_length(G, bound, chunksize=chunksize)
    }
    assert got == expected


@pytest.mark.parametrize(
    ("cutoff", "reached"), [(2.5, [0, 1, 2, 3, 5]), (2.0, [0, 1, 2, 5]), (math.nan, [0])]
)
def test_a_float_cutoff_written_out(cutoff, reached):
    got = nx.single_source_shortest_path_length(
        branched(False), 0, cutoff=cutoff, backend="graphblas"
    )
    assert sorted(got) == reached


@pytest.mark.parametrize(("distance", "layer"), [(2, {2}), (2.0, {2}), (2.5, set()), (-1, set())])
def test_descendants_at_a_distance_that_is_no_layer(distance, layer):
    G = nx.path_graph(5)
    assert nx.descendants_at_distance(G, 0, distance, backend="graphblas") == layer


def outcome(func, *args, **kwargs):
    try:
        return func(*args, **kwargs)
    except Exception as exc:
        return type(exc), str(exc)


# Types NetworkX compares by rules of their own: left to it, which answers or raises as it does.
OTHER_TYPES = {
    "str": "2",
    "Decimal 1.5": Decimal("1.5"),
    "Decimal NaN": Decimal("NaN"),
    "Fraction 3/2": Fraction(3, 2),
    "numpy bool": np.True_,
}
EGO = {
    f"ego_graph distance={distance}": lambda G, b, distance=distance, **kw: sorted(
        nx.ego_graph(G, 0, radius=b, **({} if distance is None else {"distance": distance}), **kw)
    )
    for distance in [None, "weight", "missing"]
}


def weighted(directed):
    G = branched(directed)
    for u, v in G.edges:
        G[u][v]["weight"] = 0.5 + (u + v) % 3
    return G


@pytest.mark.parametrize("bound", OTHER_TYPES.values(), ids=OTHER_TYPES.keys())
@pytest.mark.parametrize("name", sorted(CALLS | EGO))
def test_a_bound_of_another_type_is_left_to_networkx(name, bound):
    call = (CALLS | EGO)[name]
    expected = outcome(call, weighted(True), bound)
    if name != "descendants_at_distance":  # its `i == distance` is NetworkX's for any type
        with pytest.raises(NotImplementedError, match="not implemented by 'graphblas'"):
            call(weighted(True), bound, backend="graphblas")
    with nx.config.backend_priority(algos=["graphblas"]):
        assert outcome(call, weighted(True), bound) == expected


@pytest.mark.parametrize(
    ("func", "args", "kwargs"),
    [
        (nxapi.single_source_shortest_path_length, (0,), {"cutoff": "2"}),
        (nxapi.single_target_shortest_path_length, (0,), {"cutoff": Fraction(3, 2)}),
        (lambda *a, **k: list(nxapi.all_pairs_shortest_path_length(*a, **k)), (), {"cutoff": "2"}),
        (lambda *a, **k: list(nxapi.bfs_edges(*a, **k)), (0,), {"depth_limit": Decimal(2)}),
        (lambda *a, **k: list(nxapi.bfs_successors(*a, **k)), (0,), {"depth_limit": "2"}),
        (nxapi.ego_graph, (0,), {"radius": Decimal("NaN"), "distance": "weight"}),
    ],
)
def test_a_direct_call_refuses_another_type(func, args, kwargs):
    with pytest.raises(NotImplementedError, match="is left to networkx"):
        func(weighted(True), *args, **kwargs)


@pytest.mark.parametrize("bound", [np.float16(2.5), np.float32(2.5), np.float16(math.nan)])
@pytest.mark.parametrize("name", sorted(CALLS | EGO))
def test_a_narrow_numpy_float_casts_nothing(name, bound):
    """No comparison casts a large node count or the largest float to its type.

    numpy warns of such a cast, and NetworkX's comparisons with small levels make none.
    """
    call = (CALLS | EGO)[name]
    expected = call(weighted(True), bound)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert call(weighted(True), bound, backend="graphblas") == expected


def test_a_narrow_numpy_float_beside_many_nodes_casts_nothing():
    G = nx.path_graph(70_000)  # more nodes than float16 holds
    expected = nx.single_source_shortest_path_length(G, 0, cutoff=np.float16(2.5))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = nx.single_source_shortest_path_length(
            G, 0, cutoff=np.float16(2.5), backend="graphblas"
        )
    assert got == expected == {0: 0, 1: 1, 2: 2, 3: 3}
