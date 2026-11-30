"""The node map and node set classes, and the conversions that build them.

Scalar types are asserted with `type()`: a numpy scalar compares equal to its Python
counterpart, so an equality assertion would pass on the defect.
"""

import pytest

from graphblas_algorithms.classes.digraph import to_graph

nx = pytest.importorskip("networkx")


@pytest.mark.parametrize("dtype", [int, float], ids=["int", "float"])
def test_vector_to_dict_returns_python_scalars(dtype):
    """`json.dumps` refuses a numpy scalar, and NetworkX rejects one in a result."""
    GB = to_graph(nx.path_graph(3))
    degrees = GB.get_property("degrees+").dup(dtype=dtype)
    assert {type(v) for v in GB.vector_to_dict(degrees).values()} == {dtype}


def test_vector_to_dict_keys_are_the_graph_s_own_node_objects():
    G = nx.Graph([("a", "b"), ("b", "c")])
    GB = to_graph(G)
    as_dict = GB.vector_to_dict(GB.get_property("degrees+"))
    assert set(as_dict) == set(G)
    assert {type(k) for k in as_dict} == {str}
