"""The dicts and sets returned for NetworkX's, built from GraphBLAS objects when first read."""

from collections.abc import MutableSet
from functools import cached_property
from itertools import islice
from threading import RLock

_LOCK = RLock()  # one for all results: whoever builds one holds the GIL most of the time


class _NotRead:
    """The one value of a dict that is not built yet, for C code that looks past its methods.

    It must not see an empty dict, or `json` would write `{}`. Nearly all that writes or converts a
    dict raises an error for this value or its key, which names what to do.
    """

    __slots__ = ()
    __hash__ = object.__hash__

    def __eq__(self, other):
        return self is other

    def __repr__(self):
        return "<not read yet: pass dict(result) instead>"


class _NotReadKey(_NotRead, bytes):
    """Its key: ujson and pandas write the `str` of any other kind of key. These bytes have none."""

    __slots__ = ()


_NOT_READ = _NotReadKey(b"\xff")
_PLACEHOLDER = {_NOT_READ: _NotRead()}


class _Unread:
    """What makes the class of a `LazyDict` until it is read: each method builds it first."""

    __slots__ = ()


def _build_now(d):
    """Build `d`, unless another thread has just done so. It may do that at any moment."""
    with _LOCK:
        if isinstance(d, _Unread):
            dict.update(d, d._build())
            dict.pop(d, _NOT_READ, None)  # now, so that it is never empty in between
            d.__class__ = d._read  # last, as other threads do not wait after this
            d._build = None  # which holds the graph


class _BuildFirst:
    """A dict's method, looked up on one that is not built yet."""

    def __init__(self, name):
        self.name = name

    def __get__(self, obj, cls=None):
        if obj is None:
            return getattr(dict, self.name)
        _build_now(obj)
        return getattr(obj, self.name)


# `object` has the others, such as `__repr__`, and those of `LazyDict` call one of these.
for _name in (vars(dict).keys() - vars(object).keys() - {"__class_getitem__"}) | {"__eq__"}:
    setattr(_Unread, _name, _BuildFirst(_name))


def _lazy(cls):
    """Give `cls` the subclass of its unread dicts."""
    cls._unread = type(cls.__name__, (_Unread, cls), {"__slots__": (), "_read": cls})
    return cls


@_lazy
class LazyDict(dict):
    """A dict that calls `build` for its contents the first time they are read.

    An algorithm's answer is a Vector or Matrix; a caller who passes it on to more GraphBLAS code
    never pays for a dict of Python objects. Once built, it is as fast as any other dict.
    """

    __slots__ = ("_build",)

    def __new__(cls, *args):
        return dict.__new__(cls._unread)

    def __init__(self, build):
        dict.update(self, _PLACEHOLDER)
        self._build = build

    def __eq__(self, other):
        if isinstance(other, _Unread):  # `dict.__eq__` looks past the methods
            _build_now(other)
        return dict.__eq__(self, other)

    __ne__ = object.__ne__  # the opposite of `__eq__`
    __hash__ = None

    def __repr__(self):
        """Cut short past 1000 entries, as numpy's is of an array."""
        if len(self) <= 1000:
            return dict.__repr__(self)
        return f"{repr(dict(islice(self.items(), 3)))[:-1]}, ...}}"

    def _repr_pretty_(self, p, cycle):
        """In IPython and Jupyter, with a line for each entry, as any other dict."""
        p.pretty(dict(self))

    def __reduce__(self):  # pickled and copied as a dict
        return dict, (dict(self),)

    fromkeys = dict.fromkeys  # which would call this class for a new one


@_lazy
class NodeMap(LazyDict):
    """Node to value. `vector` holds the answer as computed, by node index."""

    __slots__ = ("vector",)

    def __init__(self, vector, build):
        super().__init__(build)
        vector.wait()  # threads that read the answer at once would otherwise finish it at once
        self.vector = vector


@_lazy
class NodeNodeMap(LazyDict):
    """Node to a dict for that row of `matrix`, which holds the answer as computed."""

    __slots__ = ("matrix",)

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
        if len(self) <= 1000:
            return repr(self.data)
        return f"{repr(set(islice(self, 3)))[:-1]}, ...}}"

    def __reduce__(self):
        return set, (self.data,)
