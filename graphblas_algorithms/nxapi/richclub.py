from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from ._utils import can_run

__all__ = ["rich_club_coefficient"]


def _unnormalized(bound):
    return "`normalized=True` is not supported" if bound["normalized"] else None


@can_run(_unnormalized)
@not_implemented_for("directed")
@not_implemented_for("multigraph")
def rich_club_coefficient(G, normalized=True, Q=100, seed=None, *, n_samples=1):
    # `Q`, `seed` and `n_samples` are for the normalization
    if (reason := _unnormalized({"normalized": normalized})) is not None:
        raise NotImplementedError(reason)
    G = to_undirected_graph(G)
    if G.get_property("has_self_edges"):
        raise Exception(  # noqa: TRY002 (as NetworkX does)
            "rich_club_coefficient is not implemented for graphs with self loops."
        )
    return dict(enumerate(algorithms.rich_club_coefficient(G).to_dense().tolist()))
