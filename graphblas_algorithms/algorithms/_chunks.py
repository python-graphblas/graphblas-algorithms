import numpy as np


def split_by_cost(costs, most):
    """Yield `(start, stop)` for runs of items whose costs sum to `most` or less, or of one item."""
    totals = np.cumsum(costs)
    start = done = 0
    while start < len(costs):
        stop = max(start + 1, int(np.searchsorted(totals, done + most, side="right")))
        yield start, stop
        start = stop
        done = totals[stop - 1]
