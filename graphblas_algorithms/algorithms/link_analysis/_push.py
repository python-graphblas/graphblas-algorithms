"""The steps of `approximate_personalized_pagerank` and `local_cluster`."""

import numpy as np
from graphblas import Matrix, Vector, binary, monoid, select
from graphblas.core.matrix import TransposedMatrix
from graphblas.core.utils import output_type
from graphblas.semiring import any_second, any_times, plus_first, plus_times

from .._helpers import check_real


def nonzero_out_weight_sums(A):
    """Each node's out-weights summed in floats; a node whose sum is zero has no entry.

    NetworkX treats such a node as dangling, as it does a node with no out-edges.
    """
    # In floats: an integer sum can pass 2**63, and the out-weights are only divided.
    sums = A.reduce_rowwise(monoid.plus[float]).new()
    return sums.select("!=", 0).new(name="out_weight_sums")


def seed_columns(G, seeds):
    """A column for each seed, or each row of a `seeds` Matrix, that sums to 1."""
    if output_type(seeds) is Vector:
        raise TypeError(
            "seeds must be a list of nodes or a Matrix with a row for each set of seeds. "
            "For one set, pass the Vector to `pagerank` as `personalization`"
        )
    if isinstance(seeds, TransposedMatrix):
        seeds = seeds.new()
    if output_type(seeds) is Matrix:
        check_real(seeds, "seeds")
        if seeds.nvals and seeds.reduce_scalar(monoid.min).new().get(0) < 0:
            raise ValueError("The weights of the seeds must not be negative")
        sums = seeds.reduce_rowwise(monoid.plus[float]).new().select("!=", 0).new()
        if sums.nvals < seeds.nrows:
            raise ZeroDivisionError("a row of seeds sums to 0")
        scale = (1.0 / sums).new()
        _, factors = scale.to_coo(indices=False)
        if not ((factors > 0) & (factors < np.inf)).all():  # NaN fails both
            raise ValueError("Each row of seeds must have a finite sum, not below 1e-308")
        return plus_times[float](seeds.T @ scale.diag()).new(name="seeds")
    ids = G.list_to_ids(seeds)
    return Matrix.from_coo(
        ids, np.arange(len(ids)), 1.0, nrows=len(G), ncols=len(ids), name="seeds"
    )


def push_flow(G):
    """What `approximate_personalized_pagerank` reads of a graph, kept on it for the next call.

    `(share, unit, ends)`: a diagonal of one over each node's sum of out-weights, the mean weight,
    and the nodes that send nothing, or None. `share` counts those as having one mean edge.
    """
    if G.get_property("iso_value"):
        sums, unit = G.get_property("row_degrees+").dup(float), 1.0
    else:
        sums = G._cacheit("out_weight_sums", nonzero_out_weight_sums, G._A)
        unit = sums.reduce().get(0) / G._A.nvals if sums.nvals else 1.0
    ends = None
    if sums.nvals < sums.size:
        ends = Vector(bool, sums.size, name="ends")
        ends(~sums.S)[:] = True
        sums = sums.dup()
        sums(ends.S)[:] = unit
    share = (1.0 / sums).new()
    if not np.isfinite(unit) or not np.isfinite(share.reduce(monoid.max).get(0)):
        raise ValueError(
            "The weights and their sum must be finite, and those of a node must sum to 0 or to "
            "more than 1e-308"
        )
    return share.diag(name="share"), unit, ends


def _rows(A, which):
    """`A` with only the rows that `which` has an entry for."""
    return any_second[A.dtype](which.diag() @ A).new(name=A.name)


def check_push_weights(G):
    check_real(G._A, "The edge weights")
    if G.get_property("has_negative_edges+"):
        raise ValueError("The weights must not be negative")


def push(G, P, epsilon, alpha, start=None):
    """The ranks of `approximate_personalized_pagerank` over `1 - alpha` and a node's out-weights.

    `P` has a row for each set of seeds, which sums to 1, and is overwritten. `start` is a Vector of
    the rank that each row has to give away, instead of 1. More reaches further, as a smaller
    `epsilon` does.
    """
    k, n = P.shape
    share, unit, ends = G._cacheit("push_flow", push_flow, G)
    semiring = plus_first[float] if G.get_property("iso_value") else plus_times[float]
    threshold = epsilon / unit
    if threshold < np.finfo(float).tiny:
        # Rounding would keep what is left from ever falling below it
        raise ValueError(f"epsilon={epsilon} is too small for weights of about {unit}")

    # Ranks are held over the node's sum of out-weights, so that one threshold serves all nodes
    # and an edge carries its weight times what its node holds.
    P << any_times(P @ share)
    left = P.dup(name="left") if start is None else any_times(start.diag() @ P).new(name="left")
    done = Matrix(float, k, n)
    active = k
    A = G.get_property("A")
    while True:
        front = select.valuege(left, threshold).new(name="front")
        if front.nvals == 0:
            break
        busy = front.reduce_rowwise(monoid.any).new(name="busy")
        if 2 * busy.nvals < active:
            # Most seeds finish early; without their rows the later steps are cheap.
            idle = Vector(bool, k)
            idle(~busy.S)[:] = True
            done(binary.plus) << _rows(left, idle)
            left = _rows(left, busy)
            active = busy.nvals
        done(binary.plus) << front
        left << select.valuelt(left, threshold)
        front << alpha * front
        left(binary.plus) << any_times(semiring(front @ A).new() @ share)
        if ends is not None:
            back = plus_first[float](front @ ends).new()
            back << unit * back
            left(binary.plus) << any_times(back.diag() @ P)
    done(binary.plus) << left
    return done
