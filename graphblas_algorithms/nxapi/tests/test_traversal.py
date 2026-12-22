"""The bfs names for a node the graph does not have: NetworkX's exception and message."""

import networkx as nx
import pytest

CALLS = {
    "bfs_layers": lambda G, **kw: list(nx.bfs_layers(G, [0, "absent"], **kw)),
    "descendants_at_distance": lambda G, **kw: nx.descendants_at_distance(G, "absent", 1, **kw),
}


@pytest.mark.parametrize("name", sorted(CALLS))
def test_an_absent_source_raises_networkx_s_error(name):
    G = nx.Graph([(0, 1), (1, 2)])
    with pytest.raises(nx.NetworkXError) as theirs:
        CALLS[name](G)
    with pytest.raises(nx.NetworkXError) as ours:
        CALLS[name](G, backend="graphblas")
    assert str(ours.value) == str(theirs.value)
