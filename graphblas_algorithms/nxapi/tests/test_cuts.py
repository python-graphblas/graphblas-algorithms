import networkx as nx
import pytest

SHAPES = {
    "a self-loop": lambda: nx.Graph([(0, 0), (0, 1), (1, 2), (2, 3)]),
    "directed": lambda: nx.path_graph(4, create_using=nx.DiGraph),
    "directed, a self-loop": lambda: nx.DiGraph([(0, 0), (0, 1), (1, 2), (2, 3)]),
}


@pytest.mark.parametrize(
    "name", ["volume", "normalized_cut_size", "conductance", "mixing_expansion"]
)
@pytest.mark.parametrize("make", SHAPES.values(), ids=SHAPES)
def test_cut_measures_count_edges_as_networkx_does(make, name):
    """A self-loop is in its node's degree twice; the edge count is not the stored count."""
    func = getattr(nx, name)
    args = ({0, 1},) if name == "volume" else ({0, 1}, {2, 3})
    assert func(make(), *args, backend="graphblas") == pytest.approx(func(make(), *args))
