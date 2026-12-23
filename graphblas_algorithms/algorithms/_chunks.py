"""How much to do at once, for the memory that it takes."""

import ctypes
import os
import re
from contextlib import suppress
from math import ceil
from numbers import Number
from string import ascii_lowercase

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


def normalize_chunksize(chunksize, itemsize=1, N=None):
    """How many of `N` items to take at a time, or None for all of them.

    `chunksize` is that number, the memory for them ("256 MiB") if each takes `itemsize` bytes, or
    into how many chunks to split them ("10 chunks").
    """
    if chunksize is None or not itemsize or N == 0:
        # Nothing to split: callers pass `len(G) * itemsize`, zero for a graph with no nodes.
        return None
    if isinstance(chunksize, str):
        size = _parse_chunksize(chunksize, itemsize, N)
    elif isinstance(chunksize, Number):
        size = int(chunksize)
    else:
        raise TypeError(f"chunksize must be a number or a string; got {type(chunksize)}")
    return size if size > 0 and (N is None or size < N) else None


def _parse_chunksize(chunksize, itemsize, N):
    """The number of items that the string `chunksize` stands for, or 0 for all of them."""
    text = chunksize.replace(" ", "").replace("_", "").lower()
    if text in {"", "all"}:
        return 0
    digits = text.rstrip(ascii_lowercase)
    unit = text[len(digits) :]
    try:
        number = float(digits or 1)
    except ValueError as exc:
        raise ValueError(
            f"Bad chunksize: {chunksize!r}. Could not interpret {digits!r} as a number."
        ) from exc
    if unit in {"chunk", "chunks"}:
        if number <= 1:
            return 0
        if N is None:
            raise TypeError(
                f"N argument is required to determine chunksize to split into {int(number)} chunks"
            )
        return ceil(N / number)
    if not unit:
        return round(number)
    if not re.fullmatch("([kmgtpez]i?)?b", unit):
        raise ValueError(
            f"Bad chunksize: {chunksize!r}. Could not interpret {unit!r} as a bytes unit."
        )
    scale = (1024 if "i" in unit else 1000) ** "bkmgtpez".index(unit[0])
    return round(max(1, number * scale / itemsize))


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


def check_memory(name, nnodes, nvals):
    """Refuse a graph that cannot be built, before anything is allocated for it."""
    # A node costs its pair of labels and an entry in the dict of ids; an edge an index and a value
    if (need := 200 * nnodes + 16 * nvals) > _memory():
        raise MemoryError(
            f"{name} would have {nnodes} nodes and up to {nvals} entries, which needs about "
            f"{need / 2**30:.0f} GiB"
        )
