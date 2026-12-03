from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from ._utils import can_run

__all__ = ["rich_club_coefficient"]


def _unnormalized_without_seed(bound):
    # NetworkX normalizes by graphs it rewires with random double-edge swaps.
    if bound["normalized"]:
        return (
            "rich_club_coefficient with normalized=True is not implemented here; networkx serves it"
        )
    # A seed changes nothing without normalization, but NetworkX 3.7 and later check it all
    # the same, raising ValueError for one that cannot seed a generator, and 3.6 does not:
    # each NetworkX checks its own.
    if bound.get("seed") is not None:
        return "rich_club_coefficient with a seed is left to networkx, which checks it"
    return None


@can_run(_unnormalized_without_seed)
@not_implemented_for("directed")
def rich_club_coefficient(G, normalized=True, Q=100, seed=None, *, n_samples=1):
    # `Q` and NetworkX 3.7's `n_samples` steer only the normalization.
    if (reason := _unnormalized_without_seed({"normalized": normalized, "seed": seed})) is not None:
        raise NotImplementedError(reason)
    G = to_undirected_graph(G)
    if G.get_property("has_self_edges"):
        # NetworkX's own exception, a plain Exception
        raise Exception(  # noqa: TRY002
            "rich_club_coefficient is not implemented for graphs with self loops."
        )
    return algorithms.rich_club_coefficient(G)
