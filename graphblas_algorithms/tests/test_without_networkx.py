"""The library without NetworkX and numba, in one process, as starting one takes the longest."""

import subprocess
import sys

SCRIPT = """
import sys

sys.modules["numba"] = None  # as if it were not installed
from graphblas import Matrix

import graphblas_algorithms as ga

G = ga.DiGraph.from_coo([0, 1], [1, 2])
assert ga.pagerank(G).nvals == 3
assert "networkx" not in sys.modules  # it takes a while to import
sys.modules["networkx"] = None  # as if it were not installed

for cls in [ga.Graph, ga.DiGraph]:
    H = cls(Matrix.from_coo([0, 1, 1, 2], [1, 0, 2, 1], [1, 1, 2, 2]))
    assert dict(H[1]) == {0: {"weight": 1}, 2: {"weight": 2}} == H.adj[1]
    assert H.has_edge(0, 1) and not H.has_edge(0, 2) and 0 in H and list(H) == [0, 1, 2]
    assert H.size() == H.number_of_edges() == (4 if H.is_directed() else 2)
    assert len(H.subgraph([0, 1])) == 2 and str(H)
    roads = Matrix.from_coo([0, 1], [1, 0], ["A1", "A1"])
    assert cls(roads)[0][1] == {"weight": "A1"} and cls(roads, weight=None)[0][1] == {}

for call in [
    lambda: G.edges,
    lambda: G.in_degree,
    lambda: G.successors(0),
    lambda: G.size("weight"),
    lambda: G.to_networkx(),
    lambda: G.subgraph(5),
]:
    try:
        call()
    except Exception as exc:
        print(type(exc).__name__, exc)
"""


def test_what_reads_a_graph_and_what_needs_networkx():
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-c", SCRIPT], stdout=subprocess.PIPE, text=True, check=True
    )
    *views, subgraph = done.stdout.splitlines()
    names = ["edges", "in_degree", "successors", "size", "to_networkx"]
    for view, name in zip(views, names, strict=True):
        message = f"ModuleNotFoundError G.{name} needs NetworkX (pip install networkx)."
        assert view.startswith(message)
    assert subgraph == "TypeError 5 is neither a node nor a collection of nodes"
