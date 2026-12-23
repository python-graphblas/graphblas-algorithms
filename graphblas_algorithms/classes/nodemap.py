"""The dicts and sets returned for NetworkX's, built from GraphBLAS objects when first read."""

from collections import UserDict
from collections.abc import MutableSet
from functools import cached_property
from itertools import islice


def _short_repr(data):
    """`repr` of a dict or set, cut short past 1000 entries as numpy's is of an array."""
    if len(data) <= 1000:
        return repr(data)
    first = islice(data.items() if isinstance(data, dict) else data, 3)
    return f"{repr(type(data)(first))[:-1]}, ...}}"


class LazyDict(UserDict):
    """A dict that calls `build` for its contents the first time they are read.

    An algorithm's answer is a Vector or Matrix; a caller who passes it on to more GraphBLAS code
    never pays for a dict of Python objects.
    """

    def __init__(self, build):
        self._build = build

    @cached_property
    def data(self):
        return self._build()

    # The dict's own, for speed: UserDict's views look up each key in turn.
    def __getitem__(self, key):
        return self.data[key]

    def items(self):
        return self.data.items()

    def keys(self):
        return self.data.keys()

    def values(self):
        return self.data.values()

    def __eq__(self, other):
        return self.data == other

    # UserDict's would make another of this class, which needs more than the contents.
    def __or__(self, other):
        return self.data | other

    def __ror__(self, other):
        return other | self.data

    def __repr__(self):
        return _short_repr(self.data)

    def copy(self):
        return dict(self.data)

    __copy__ = copy

    def __reduce__(self):  # pickled and deep-copied as the dict it stands for
        return dict, (self.data,)

    def __array__(self, dtype=None, copy=None):
        # NumPy, and pandas for a column, would iterate and take the nodes for the values.
        raise TypeError(
            "This is a mapping, not an array. For pandas use `pd.Series(result)`, or "
            "`pd.DataFrame.from_dict(result, orient='index')` if its values are mappings too. "
            "`list(result.values())` gives the values, and `list(result)` the nodes"
        )


class NodeMap(LazyDict):
    """Node to value. `vector` holds the answer as computed, by node index."""

    def __init__(self, vector, build):
        super().__init__(build)
        vector.wait()  # threads that read the answer at once would otherwise finish it at once
        self.vector = vector


class NodeNodeMap(LazyDict):
    """Node to a dict for that row of `matrix`, which holds the answer as computed."""

    def __init__(self, matrix, build):
        super().__init__(build)
        matrix.wait()
        self.matrix = matrix


class NodeSet(MutableSet):
    """The nodes at the entries of `vector`, which holds the answer as computed."""

    def __init__(self, vector, build):
        self._build = build
        vector.wait()
        self.vector = vector

    @cached_property
    def data(self):
        return self._build()

    def __getattr__(self, name):  # the methods a set has and MutableSet lacks, such as `union`
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self.data, name)

    _from_iterable = set  # what `&`, `|`, `-` and `^` build

    def __contains__(self, node):
        return node in self.data

    def __iter__(self):
        return iter(self.data)

    def __len__(self):
        return len(self.data)

    def add(self, node):
        self.data.add(node)

    def discard(self, node):
        self.data.discard(node)

    def __repr__(self):
        return _short_repr(self.data)

    def __reduce__(self):
        return set, (self.data,)
