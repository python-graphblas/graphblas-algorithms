import subprocess
import sys

import pytest

SCRIPT = """
import sys

sys.modules["networkx"] = None  # as if it were not installed
import graphblas_algorithms as ga

G = ga.DiGraph.from_coo([0, 1], [1, 2])
assert ga.pagerank(G).nvals == 3
assert (list(G), list(G[0]), G.matrix.nvals) == ([0, 1, 2], [1], 2)
try:
    {}
except (ModuleNotFoundError, TypeError) as exc:
    print(exc)
"""


def error_of(call):
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-c", SCRIPT.format(call)], capture_output=True, text=True, check=True
    )
    return done.stdout


@pytest.mark.parametrize(
    "call", ["G.edges", "G.in_degree", "G.successors(0)", "G.size('weight')", "G.to_networkx()"]
)
def test_a_view_says_that_it_needs_networkx(call):
    name = call.removeprefix("G.").partition("(")[0]
    assert error_of(call).startswith(f"G.{name} needs NetworkX (pip install networkx).")


def test_a_subgraph_needs_nodes():
    assert error_of("G.subgraph(5)") == "5 is neither a node nor a collection of nodes\n"
