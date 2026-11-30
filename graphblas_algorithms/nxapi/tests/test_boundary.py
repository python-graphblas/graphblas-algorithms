"""`edge_boundary` yields what its `data` argument asks for.

NetworkX dispatches it with `preserve_edge_attrs="data"`: `data=True` carries every edge
attribute, so the result's keys are the input's own attribute names.
"""

import warnings

import networkx as nx
import pytest


@pytest.fixture(autouse=True)
def _quiet_cache_warning():
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Note: conversions to backend graphs are saved to cache"
        )
        yield


def attributed(name):
    G = nx.Graph()
    G.add_edge(0, 1, **{name: 2.0})
    G.add_edge(1, 2, **{name: 3.0})
    G.add_edge(0, 2, **{name: 4.0})
    return G


def bare():
    return nx.Graph([(0, 1), (1, 2), (0, 2)])


def boundary(G, *args, **kwargs):
    """The yielded tuples, sorted by their repr whatever shape the third element is."""
    return sorted(map(repr, nx.edge_boundary(G, *args, **kwargs)))


@pytest.mark.parametrize(
    ("make", "data"),
    [
        (lambda: attributed("weight"), True),
        (lambda: attributed("cost"), True),
        (bare, True),
        (lambda: attributed("cost"), "cost"),
        (lambda: attributed("cost"), "weight"),
        (bare, False),
        (lambda: attributed("cost"), False),
    ],
    ids=["weight", "cost", "no attribute", "named", "named, absent", "pairs", "pairs, cost"],
)
def test_edge_boundary_yields_what_networkx_yields(make, data):
    expected = boundary(make(), [0], [1, 2], data)
    assert boundary(make(), [0], [1, 2], data, backend="graphblas") == expected


def test_data_true_after_a_conversion_that_kept_another_attribute():
    """The cache serves a `cost` conversion to this call; the keys must still say `cost`."""
    G = attributed("cost")
    nx.ego_graph(G, 0, backend="graphblas")
    assert boundary(G, [0], [1, 2], True, backend="graphblas") == boundary(
        attributed("cost"), [0], [1, 2], True
    )
