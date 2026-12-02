import numpy as np

__all__ = ["pearson_from_counts"]


def pearson_from_counts(values, C):
    """The Pearson correlation of degree pairs given as counts, or None where a side is constant.

    `values` and `C` are `degree_mixing_counts`'s: `C[i, j]` pairs have x-degree `values[i]` and
    y-degree `values[j]`. The moments are taken about the means, so that a large mean does not
    cancel away the variance, and the result is clipped to [-1, 1] as SciPy's `pearsonr` clips.
    """
    i, j, counts = C.to_coo()
    counts = counts.astype(np.float64)
    x = values[i].astype(np.float64)
    y = values[j].astype(np.float64)
    if x.size == 0 or (x == x[0]).all() or (y == y[0]).all():
        return None
    total = counts.sum()
    dx = _centered(x, counts, total)
    dy = _centered(y, counts, total)
    denominator = np.sqrt((counts * dx * dx).sum() * (counts * dy * dy).sum())
    if not denominator > 0:
        return None  # a side whose deviations round away
    r = (counts * dx * dy).sum() / denominator
    return float(np.clip(r, -1.0, 1.0))


def _centered(x, counts, total):
    """`x` less its count-weighted mean, scaled to at most 1 in absolute value.

    The coefficient does not change with the scale, and at that scale the squares of
    deviations do not underflow (weights near 2**-500). The degrees here are below 2**63 in
    absolute value, so the mean itself cannot overflow.
    """
    dx = x - (counts * x).sum() / total
    largest = np.abs(dx).max()
    return dx / largest if largest > 0 else dx
