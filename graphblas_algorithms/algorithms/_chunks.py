"""How much to do at once, for the memory that it takes."""

import ctypes
import os
from contextlib import suppress
from math import ceil
from numbers import Number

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


BYTES_UNITS = {
    "": 1,
    "b": 1,
    "kb": 1000,
    "mb": 1000**2,
    "gb": 1000**3,
    "tb": 1000**4,
    "pb": 1000**5,
    "eb": 1000**6,
    "zb": 1000**7,
    "kib": 1024,
    "mib": 1024**2,
    "gib": 1024**3,
    "tib": 1024**4,
    "pib": 1024**5,
    "eib": 1024**6,
    "zib": 1024**7,
}


def normalize_chunksize(chunksize, itemsize=1, N=None):
    if chunksize is None:
        return None
    if not itemsize or N == 0:
        # Nothing to split: callers pass `len(G) * itemsize`, zero for a graph with no nodes.
        return None
    if isinstance(chunksize, Number):
        rv = int(chunksize)
        if rv <= 0 or N is not None and rv >= N:
            return None
        return rv
    if not isinstance(chunksize, str):
        raise TypeError(f"chunksize must be a number or a string; got {type(chunksize)}")
    chunkstring = chunksize.replace(" ", "").replace("_", "").lower()
    if not chunkstring or chunkstring == "all":
        return None
    for i, c in enumerate(reversed(chunkstring)):
        if c.isdigit():
            index = len(chunkstring) - i
            break
    else:
        chunkstring = f"1{chunkstring}"
        index = 1

    prefix = chunkstring[:index]
    suffix = chunkstring[index:]

    try:
        number = float(prefix)
    except ValueError as exc:
        raise ValueError(
            f"Bad chunksize: {chunksize!r}. Could not interpret {prefix!r} as a number."
        ) from exc

    if suffix in {"chunk", "chunks"}:
        if number <= 1:
            return None
        if N is None:
            raise TypeError(
                f"N argument is required to determine chunksize to split into {int(number)} chunks"
            )
        rv = ceil(N / number)
    else:
        scale = BYTES_UNITS.get(suffix)
        if scale is None:
            raise ValueError(
                f"Bad chunksize: {chunksize!r}. Could not interpret {suffix!r} as a bytes unit."
            )
        number *= scale
        if chunkstring[-1] == "b":
            number = max(1, number / itemsize)
        rv = int(round(number))
    if rv <= 0 or N is not None and rv >= N:
        return None
    return rv


def split_by_memory(ids, n, chunksize, bytes_per_pair):
    """Yield runs of `ids` that fit in `chunksize`, if each takes `bytes_per_pair` for `n` nodes."""
    size = normalize_chunksize(chunksize, bytes_per_pair * n, n) or max(len(ids), 1)
    for start in range(0, len(ids), size):
        yield ids[start : start + size]


def _memory():
    """The bytes of memory in this machine, or 1 TiB if it does not say."""
    with suppress(AttributeError, ValueError, OSError):  # Windows has no `sysconf`
        if (pages := os.sysconf("SC_PHYS_PAGES")) > 0:  # -1 if unknown
            return pages * os.sysconf("SC_PAGE_SIZE")
    kib = ctypes.c_ulonglong(0)
    with suppress(AttributeError, OSError):
        ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(kib))
    return 1024 * kib.value or 2**40


def check_memory(name, nnodes, nvals, entry_bytes=4):
    """Refuse a graph that surely does not fit, before anything is allocated for it."""
    # The least that was measured, as what may fit is not to be refused: 170 bytes for a node's pair
    # of labels and its place in the dict of ids, and for an entry an index of 4 bytes. Often it
    # is 8, and up to 32 with weights.
    if (need := 150 * nnodes + entry_bytes * nvals) > _memory():
        raise MemoryError(
            f"{name} would have {nnodes} nodes and up to {nvals} entries, which needs at least "
            f"{need / 2**30:.0f} GiB"
        )
