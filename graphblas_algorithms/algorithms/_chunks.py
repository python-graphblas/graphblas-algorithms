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


def normalize_chunksize(chunksize, itemsize, N):
    """How many of `N` items to take at a time, or None for all of them.

    `chunksize` is that number, the memory for them ("256 MiB") if each takes `itemsize` bytes, or
    into how many chunks to split them ("10 chunks").
    """
    if chunksize is None or not itemsize:
        # Nothing to split: callers pass `len(G) * itemsize`, zero for a graph with no nodes.
        return None
    if isinstance(chunksize, str):
        size = _parse_chunksize(chunksize, itemsize, N)
    elif isinstance(chunksize, Number):
        size = int(chunksize)
    else:
        raise TypeError(f"chunksize must be a number or a string; got {type(chunksize)}")
    return size if 0 < size < N else None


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
        return ceil(N / number) if number > 1 else 0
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


def check_dense(n, m, itemsize=8):
    """Refuse a dense matrix that surely does not fit, before it is allocated."""
    if (need := itemsize * n * m) > _memory():
        raise MemoryError(
            f"A dense matrix of {n} by {m} needs {need / 2**30:.0f} GiB, and does not fit in memory"
        )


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
