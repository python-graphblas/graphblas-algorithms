"""Properties read from what the cache already holds."""

from itertools import permutations

import networkx as nx
import pytest

from graphblas_algorithms.classes import DiGraph, Graph


def weighted(directed=False):
    G = nx.DiGraph() if directed else nx.Graph()
    G.add_weighted_edges_from([(0, 1, 1.0), (1, 2, 2.0), (0, 2, 3.0), (0, 0, 9.0)])
    return G


@pytest.mark.parametrize("key", ["max_element-", "min_element-"])
@pytest.mark.parametrize("cls", [Graph, DiGraph], ids=["Graph", "DiGraph"])
def test_a_reduction_over_the_off_diagonal_after_the_triangle_matrices(cls, key):
    G = cls.from_networkx(weighted(cls is DiGraph), weight="weight")
    G.get_properties("L- U-")  # what the clustering family leaves in the cache
    assert "L-" in G._cache
    assert "U-" in G._cache
    off_diagonal = G._A.select("offdiag").new()
    expected = off_diagonal.reduce_scalar("max" if key.startswith("max") else "min").new()
    assert G.get_property(key).value == expected.value


SIGN_FACTS = [
    "has_negative_diagonal",
    "has_negative_edges+",
    "has_negative_edges-",
    "has_self_edges",
]
READ_FIRST = [
    None,
    "min_element+",
    "max_element+",
    "min_element-",
    "max_element-",
    "min_diagonal",
    "is_iso",
    "offdiag",
]


@pytest.mark.parametrize("loop", [None, -2.0, 0.0, 2.0])
@pytest.mark.parametrize("edge", [-1.0, 1.0])
@pytest.mark.parametrize("cls", [Graph, DiGraph], ids=["Graph", "DiGraph"])
def test_the_sign_facts_do_not_depend_on_what_was_read_before(cls, edge, loop):
    """Each fact the cache infers from others is the same in whatever order they are read.

    A negative weight off the diagonal once made a cached `min_element+` or
    `has_negative_edges+` stand for a negative self-loop.
    """
    G = nx.DiGraph() if cls is DiGraph else nx.Graph()
    G.add_weighted_edges_from([(0, 1, 1.0), (1, 2, edge), (2, 3, 3.0)])
    if loop is not None:
        G.add_edge(0, 0, weight=loop)
    negative_loop = loop is not None and loop < 0
    expected = {
        "has_negative_diagonal": negative_loop,
        "has_negative_edges+": edge < 0 or negative_loop,
        "has_negative_edges-": edge < 0,
        "has_self_edges": loop is not None,
    }
    for first in READ_FIRST:
        for order in permutations(SIGN_FACTS):
            H = cls.from_networkx(G, weight="weight")
            if first is not None:
                H.get_property(first)
            got = {fact: H.get_property(fact) for fact in order}
            assert got == expected, (first, order)
