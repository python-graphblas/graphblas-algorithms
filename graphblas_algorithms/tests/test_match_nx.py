"""Test that `graphblas.nxapi` structure matches that of networkx.

This currently checks the locations and names of all networkx-dispatchable functions
that are implemented by `graphblas_algorithms`.  It ignores names that begin with `_`.

The `test_dispatched_funcs_in_nxap` test below will say what to add and delete under `nxapi`.

We should consider removing any test here that becomes too much of a nuisance.
For now, though, let's try to match and stay up-to-date with NetworkX!

The tests at the end compare what a NetworkX caller sees: the signature it can call, the kind
of object it gets back, and what a graph-returning call carries over from its input. Each
expectation is NetworkX's own answer to the same call, not a value written down here.
"""

import inspect
import re
import sys
from collections import namedtuple
from collections.abc import Iterable, Iterator, Mapping
from numbers import Number
from pathlib import Path

import numpy as np
import pytest

from graphblas_algorithms.tests._dispatched import CALLS, call_args, dispatcher_functions

try:
    import networkx as nx
except ImportError:
    pytest.skip(
        "Matching networkx namespace requires networkx to be installed", allow_module_level=True
    )


def isdispatched(func):
    """Can this NetworkX function dispatch to other backends?"""
    return (
        callable(func)
        and hasattr(func, "preserve_edge_attrs")
        and func.__module__.startswith("networkx")
    )


def dispatchname(func):
    """The dispatched name of the dispatchable NetworkX function"""
    # Haha, there should be a better way to get this
    if not isdispatched(func):
        raise ValueError(f"Function is not dispatched in NetworkX: {func.__name__}")
    return func.name


def fullname(func):
    return f"{func.__module__}.{func.__name__}"


NameInfo = namedtuple("NameInfo", ["dispatchname", "fullname", "curpath"])


@pytest.fixture(scope="module")
def nx_info():
    rv = {}  # {modulepath: {dispatchname: NameInfo}}
    for modname, module in sys.modules.items():
        cur = {}
        if (not modname.startswith("networkx.") and modname != "networkx") or "tests" in modname:
            continue
        for key, val in vars(module).items():
            if not key.startswith("_") and isdispatched(val):
                dname = dispatchname(val)
                cur[dname] = NameInfo(dname, fullname(val), f"{modname}.{key}")
        if cur:
            rv[modname] = cur
    return rv


@pytest.fixture(scope="module")
def gb_info():
    """Where each name we implement lives, read from `nxapi` as `scripts/maketree.py` reads it.

    Reading the generated dispatch table instead would make it its own witness.
    """
    from networkx.utils.backends import _registered_algorithms

    from graphblas_algorithms import nxapi  # noqa: F401  (populates sys.modules)

    rv = {}  # {modulepath: {dispatchname: NameInfo}}
    for modname, module in sys.modules.items():
        cur = {}
        if not modname.startswith("graphblas_algorithms.nxapi") or "tests" in modname:
            continue
        for key, val in vars(module).items():
            if key.startswith("_") or key not in _registered_algorithms or not callable(val):
                continue
            if getattr(val, "__module__", "").startswith("graphblas_algorithms.nxapi."):
                cur[key] = NameInfo(key, fullname(val), f"{modname}.{key}")
        if cur:
            rv[modname] = cur
    return rv


@pytest.fixture(scope="module")
def nx_names_to_info(nx_info):
    rv = {}  # {dispatchname: {NameInfo}}
    for names in nx_info.values():
        for name, info in names.items():
            if name not in rv:
                rv[name] = set()
            rv[name].add(info)
    return rv


@pytest.fixture(scope="module")
def gb_names_to_info(gb_info):
    rv = {}  # {dispatchname: {NameInfo}}
    for names in gb_info.values():
        for name, info in names.items():
            if name not in rv:
                rv[name] = set()
            rv[name].add(info)
    return rv


def test_nonempty(nx_info, gb_info, nx_names_to_info, gb_names_to_info):
    assert len(nx_info) > 15
    assert len(gb_info) > 15
    assert len(nx_names_to_info) > 30
    assert len(gb_names_to_info) > 30


def nx_to_gb_info(info):
    gb = "graphblas_algorithms.nxapi"
    return NameInfo(
        info[0],
        info[1].replace("networkx.algorithms", gb).replace("networkx", gb),
        info[2].replace("networkx.algorithms", gb).replace("networkx", gb),
    )


def module_exists(info):
    return info[2].rsplit(".", 1)[0] in sys.modules


def test_dispatched_funcs_in_nxapi(nx_names_to_info, gb_names_to_info):
    """Are graphblas_algorithms functions in the correct locations in nxapi?"""
    failing = False
    for name in nx_names_to_info.keys() & gb_names_to_info.keys():
        nx_paths = {
            gbinfo
            for info in nx_names_to_info[name]
            if module_exists(gbinfo := nx_to_gb_info(info))
        }
        gb_paths = gb_names_to_info[name]
        if nx_paths != gb_paths:  # pragma: no cover
            failing = True
            if missing := (nx_paths - gb_paths):
                from_ = ":".join(next(iter(missing))[1].rsplit(".", 1))
                print(f"Add `{name}` from `{from_}` here:")
                for _, _, path in sorted(missing):
                    print("   ", ":".join(path.rsplit(".", 1)))
            if extra := (gb_paths - nx_paths):
                from_ = ":".join(next(iter(extra))[1].rsplit(".", 1))
                print(f"Remove `{name}` from `{from_}` here:")
                for _, _, path in sorted(extra):
                    print("   ", ":".join(path.rsplit(".", 1)))
    if failing:  # pragma: no cover
        raise AssertionError


def get_fullname(info):
    fullname = info.fullname
    if not fullname.endswith(f".{info.dispatchname}"):
        fullname += f" ({info.dispatchname})"
    return fullname


def test_print_dispatched_not_implemented(nx_names_to_info, gb_names_to_info):
    """It may be informative to see the results from this to identify functions to implement.

    $ pytest -s -k test_print_dispatched_not_implemented
    """
    not_implemented = nx_names_to_info.keys() - gb_names_to_info.keys()
    fullnames = {get_fullname(next(iter(nx_names_to_info[name]))) for name in not_implemented}
    print()
    print("=================================================================================")
    print("Functions dispatched in NetworkX that ARE NOT implemented in graphblas-algorithms")
    print("---------------------------------------------------------------------------------")
    for i, name in enumerate(sorted(fullnames)):
        print(i, name)
    print("=================================================================================")


def test_print_dispatched_implemented(nx_names_to_info, gb_names_to_info):
    """It may be informative to see the results from this to identify implemented functions.

    $ pytest -s -k test_print_dispatched_implemented
    """
    implemented = nx_names_to_info.keys() & gb_names_to_info.keys()
    fullnames = {get_fullname(next(iter(nx_names_to_info[name]))) for name in implemented}
    print()
    print("=============================================================================")
    print("Functions dispatched in NetworkX that ARE implemented in graphblas-algorithms")
    print("-----------------------------------------------------------------------------")
    for i, name in enumerate(sorted(fullnames)):
        print(i, name)
    print("=============================================================================")


def test_algorithms_in_readme(nx_names_to_info, gb_names_to_info):
    """Ensure all algorithms are mentioned in README.md, each as a whole word.

    A substring match would count `reciprocity` as documented by `overall_reciprocity`.
    """
    implemented = nx_names_to_info.keys() & gb_names_to_info.keys()
    path = Path(__file__).parent.parent.parent / "README.md"
    if not path.exists():
        pytest.skip("README.md is not shipped with the package")
    text = path.read_text()
    assert implemented, "no implemented names to check"
    missing = {name for name in implemented if not re.search(rf"\b{re.escape(name)}\b", text)}
    assert not missing, f"Algorithms missing in README.md: {', '.join(sorted(missing))}"


def _maketree_or_skip():
    """Import `scripts/maketree.py` by path; `scripts/` is not a package, nor shipped."""
    import importlib.util

    path = Path(__file__).parent.parent.parent / "scripts" / "maketree.py"
    if not path.exists():
        pytest.skip("generators are not shipped with the package")
    spec = importlib.util.spec_from_file_location("maketree", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_autogenerated_code_is_fresh(tmp_path):
    """The committed generated blocks are what the generators would write today.

    The generators write into copies, so a stale checkout fails here instead of being repaired,
    and all three files are compared before anything is asserted.
    """
    maketree = _maketree_or_skip()
    repo = Path(__file__).parent.parent.parent

    from _nx_graphblas.core import main as plugin_main

    plugin_file = repo / "_nx_graphblas" / "__init__.py"
    plugin_copy = tmp_path / "plugin_init.py"
    plugin_copy.write_text(plugin_file.read_text())
    plugin_fresh = plugin_main(plugin_copy) == plugin_file.read_text()

    readme = repo / "README.md"
    interface = repo / "graphblas_algorithms" / "interface.py"
    readme_copy = tmp_path / "README.md"
    interface_copy = tmp_path / "interface.py"
    readme_copy.write_text(readme.read_text(encoding="utf-8"), encoding="utf-8")
    interface_copy.write_text(interface.read_text(encoding="utf-8"), encoding="utf-8")
    maketree.main(print_to_console=False, readme_path=readme_copy, interface_path=interface_copy)

    stale = []
    if interface_copy.read_text(encoding="utf-8") != interface.read_text(encoding="utf-8"):
        stale.append("graphblas_algorithms/interface.py (run `make readme`)")
    if not plugin_fresh:
        stale.append("_nx_graphblas/__init__.py (run `make plugin-info`)")
    if readme_copy.read_text(encoding="utf-8") != readme.read_text(encoding="utf-8"):
        stale.append("README.md (run `make readme`)")
    assert not stale, "Generated code is out of date: " + "; ".join(stale)


class _FakeModule:
    """Stands in for an `nxapi` module the scan will walk."""

    def __init__(self, name, **names):
        self.__name__ = name
        for key, val in names.items():
            setattr(self, key, val)


def test_a_public_name_networkx_does_not_dispatch_stops_the_generator(monkeypatch):
    """A name in `__all__` that NetworkX does not dispatch is reported, not dropped."""
    maketree = _maketree_or_skip()
    module = _FakeModule("graphblas_algorithms.nxapi.invented", __all__=["not_a_networkx_name"])
    monkeypatch.setitem(sys.modules, "graphblas_algorithms.nxapi.invented", module)
    with pytest.raises(ValueError, match="not_a_networkx_name") as excinfo:
        maketree.get_names()
    assert "graphblas_algorithms.nxapi.invented" in str(excinfo.value)


def test_a_module_without_all_is_read_by_the_functions_it_defines(monkeypatch):
    """Without `__all__`, a function the module defines counts and one it imports does not."""
    maketree = _maketree_or_skip()

    def invented_name():  # pragma: no cover (never called)
        pass

    invented_name.__module__ = "graphblas_algorithms.nxapi.invented"
    module = _FakeModule(
        "graphblas_algorithms.nxapi.invented", invented_name=invented_name, borrowed=nx.pagerank
    )
    monkeypatch.setitem(sys.modules, "graphblas_algorithms.nxapi.invented", module)
    with pytest.raises(ValueError, match="invented_name") as excinfo:
        maketree.get_names()
    assert "borrowed" not in str(excinfo.value)


def test_todays_public_surface_passes_the_generator():
    """Every public `nxapi` name is dispatched today, and the generator finds each one."""
    from _nx_graphblas.core import get_functions

    maketree = _maketree_or_skip()
    assert len(maketree.get_names()) == len(get_functions())


def _version(text):
    return tuple(int(part) for part in re.match(r"\d+(\.\d+)*", text).group().split("."))


def test_the_names_this_networkx_lacks_are_the_ones_added_since():
    """`_ADDED_IN` says which dispatched names the running NetworkX has, and no other is missing."""
    from networkx.utils.backends import _registered_algorithms

    from _nx_graphblas.core import _ADDED_IN, get_functions

    assert _ADDED_IN.keys() <= get_functions().keys()
    lacking = get_functions().keys() - _registered_algorithms.keys()
    newer = {
        name for name, added in _ADDED_IN.items() if _version(nx.__version__) < _version(added)
    }
    assert lacking == newer


def test_a_name_networkx_adds_later_is_generated_where_nxapi_has_it(monkeypatch):
    """On a NetworkX that predates it, its place comes from `nxapi`, mirroring NetworkX's."""
    import _nx_graphblas.core

    maketree = _maketree_or_skip()

    def later_name():  # pragma: no cover (never called)
        pass

    later_name.__module__ = "graphblas_algorithms.nxapi.invented"
    module = _FakeModule(
        "graphblas_algorithms.nxapi.invented", __all__=["later_name"], later_name=later_name
    )
    monkeypatch.setitem(sys.modules, "graphblas_algorithms.nxapi.invented", module)
    monkeypatch.setitem(_nx_graphblas.core._ADDED_IN, "later_name", "99.0")
    assert "invented.later_name" in maketree.get_names()


def test_plugin_info_matches_dispatcher():
    """The committed `_nx_graphblas` advertises what the `Dispatcher` offers.

    Unlike the freshness test, this also runs on an installed package, which has no `scripts/`.
    """
    from _nx_graphblas import get_info
    from _nx_graphblas.core import get_additional_docs, get_extra_parameters, get_functions

    functions = get_functions()
    assert functions, "no dispatched functions to check"
    advertised = get_info()["functions"]
    assert set(advertised) == set(functions), (
        "Plugin info is out of sync (run `make plugin-info`). "
        f"Only in _nx_graphblas: {sorted(set(advertised) - set(functions))}; "
        f"only in Dispatcher: {sorted(set(functions) - set(advertised))}"
    )
    fresh, _undocumented, _unregistered = get_extra_parameters(functions)
    docs, undispatched = get_additional_docs(functions)
    assert not undispatched, f"additional docs for names not dispatched: {undispatched}"
    expected = {name: {} for name in functions}
    for name, params in fresh.items():
        expected[name]["extra_parameters"] = params
    for name, doc in docs.items():
        expected[name]["additional_docs"] = doc
    assert advertised == expected, "Plugin info is out of sync (run `make plugin-info`)"


def test_every_dispatched_name_resolves_to_a_wrapper():
    """Every dispatch table entry is an `nxapi` wrapper, never the kernel of the same name."""
    from _nx_graphblas.core import get_functions

    wrong = {}
    for name, func in sorted(get_functions().items()):
        module = getattr(func, "__module__", None)
        if module is None or not module.startswith("graphblas_algorithms.nxapi"):
            wrong[name] = module
    assert not wrong, f"dispatched names not resolving to a wrapper: {wrong}"


def test_nxapi_linalg_keeps_its_own_submodules():
    """`nxapi.linalg` keeps its own submodules, which share names with `linalg`'s.

    A star import from a submodule without `__all__` can put the kernel package's modules here.
    """
    from graphblas_algorithms import nxapi

    for name in ("graphmatrix", "laplacianmatrix", "modularitymatrix", "bethehessianmatrix"):
        module = getattr(nxapi.linalg, name)
        assert module.__name__ == f"graphblas_algorithms.nxapi.linalg.{name}", module.__name__


def test_every_dispatched_name_is_called_somewhere():
    """The tests below are only as wide as `CALLS`, so it has to cover the dispatcher exactly."""
    from _nx_graphblas.core import get_functions

    names = set(get_functions())
    assert set(CALLS) - names == set(), "calls for names that are not dispatched"
    assert names - set(CALLS) == set(), "dispatched names with no call in `CALLS`"


def _kinds(value, depth=0):
    """What a caller can do with `value`, as the abstract kinds it satisfies.

    A set, a list and a generator are one kind, `collection`: NetworkX returns whichever suits
    its implementation, and the callers it documents iterate the result. A mapping is its own
    kind, since a caller subscripts it. Nested one level.
    """
    kinds = set()
    if isinstance(value, nx.Graph):
        return {"graph"}
    if isinstance(value, np.ndarray):
        return {"array"}
    if type(value).__module__.startswith("scipy.sparse"):
        return {"sparse"}
    if isinstance(value, bool | np.bool_):
        kinds.add("bool")
    elif isinstance(value, Number):
        kinds.add("number")
    elif isinstance(value, str | bytes):
        kinds.add("string")
    elif isinstance(value, Mapping):
        kinds.add("mapping")
        children = value.values()
    elif isinstance(value, tuple):
        kinds.add("tuple")
        children = value
    elif isinstance(value, Iterable):
        kinds.add("collection")
        children = list(value)
    else:
        return {f"{type(value).__module__}.{type(value).__name__}"}
    if kinds <= {"bool", "number", "string"}:
        return kinds
    if depth < 1:
        for child in children:
            kinds |= {f"element {kind}" for kind in _kinds(child, depth + 1)}
    return kinds


def _foreign_objects(value, path="result", depth=0, out=None):
    """Every GraphBLAS object and numpy scalar reachable from `value`."""
    from graphblas import Matrix, Scalar, Vector

    if out is None:
        out = []
    if depth > 4:
        return out
    if isinstance(value, Matrix | Vector | Scalar):
        out.append(f"{path} is {type(value).__name__}")
        return out
    if isinstance(value, np.generic):
        out.append(f"{path} is numpy.{type(value).__name__}")
        return out
    if isinstance(value, str | bytes | np.ndarray | Number):
        return out
    if type(value).__module__.startswith("scipy.sparse"):  # an array, as NetworkX returns
        return out
    if isinstance(value, nx.Graph):
        _foreign_objects(value._node, f"{path}._node", depth + 1, out)
        _foreign_objects(value._adj, f"{path}._adj", depth + 1, out)
    elif isinstance(value, Mapping):
        for key, val in value.items():
            _foreign_objects(key, f"{path} key", depth + 1, out)
            _foreign_objects(val, f"{path}[{key!r}]", depth + 1, out)
    elif isinstance(value, Iterable):
        for i, item in enumerate(value):
            _foreign_objects(item, f"{path}[{i}]", depth + 1, out)
    return out


def _call(name, backend):
    from networkx.utils.backends import _registered_algorithms

    kind, args = CALLS[name]
    G, built = call_args(kind, args)
    rv = _registered_algorithms[name](G, *built, backend=backend)
    if isinstance(rv, Iterator):
        rv = list(rv)
    return rv


def _as_networkx(value):
    from graphblas_algorithms.interface import Dispatcher

    return Dispatcher.convert_to_nx(value)


@pytest.mark.parametrize("name", sorted(dispatcher_functions()))
def test_no_graphblas_object_or_numpy_scalar_escapes(name):
    """NetworkX hands the backend's answer to the caller as it is, converting only graphs."""
    result = _call(name, "graphblas")
    if type(result).__module__.startswith("graphblas_algorithms.classes"):
        result = _as_networkx(result)
    found = _foreign_objects(result)
    assert not found, f"{name} returned objects NetworkX would not: {found}"


@pytest.mark.parametrize("name", sorted(dispatcher_functions()))
def test_results_are_the_kind_networkx_returns(name):
    expected = _call(name, "networkx")
    result = _call(name, "graphblas")
    if type(result).__module__.startswith("graphblas_algorithms.classes"):
        result = _as_networkx(result)
    ours, theirs = _kinds(result), _kinds(expected)
    assert ours == theirs, f"{name} returns {sorted(ours)}, networkx returns {sorted(theirs)}"


def _declared_extra(name):
    """The parameter names the backend info advertises for `name`.

    Each advertised entry is a signature line, `"chunksize : int or str, optional"`.
    """
    from _nx_graphblas import get_info

    lines = get_info()["functions"].get(name, {}).get("extra_parameters", ())
    return {line.split(":")[0].strip() for line in lines}


# `s_metric(G, **kwargs)` warns about the `normalized` argument NetworkX dropped.
_TAKES_VARARGS = {"s_metric"}


def test_signatures_match_nx():
    """The wrappers take the arguments NetworkX documents, on the version that is installed.

    A parameter of ours on top has to be advertised in the backend info, where NetworkX tells
    a user what this backend accepts. `_NOT_EXTRA` names NetworkX's own parameters newer than
    the oldest supported version, allowed on either. Annotations are not compared.
    """
    from networkx.utils.backends import _registered_algorithms

    from _nx_graphblas.core import _NOT_EXTRA

    functions = dispatcher_functions()
    assert functions, "no dispatched functions to check"
    mismatches = []
    for name, func in sorted(functions.items()):
        nx_params = inspect.signature(_registered_algorithms[name].orig_func).parameters
        allowed = _declared_extra(name)
        ours = [
            (pname, param.kind, param.default)
            for pname, param in inspect.signature(func).parameters.items()
            if pname in nx_params
            or not (
                pname in allowed
                or (name, pname) in _NOT_EXTRA
                or (
                    name in _TAKES_VARARGS
                    and param.kind in (param.VAR_KEYWORD, param.VAR_POSITIONAL)
                )
            )
        ]
        theirs = [(pname, p.kind, p.default) for pname, p in nx_params.items()]
        if ours != theirs:
            mismatches.append(f"  {name}:\n    networkx: {theirs}\n    ours:     {ours}")
    assert not mismatches, "Signatures differ from NetworkX:\n" + "\n".join(mismatches)


# Every name whose answer is a graph, checked against NetworkX below.
_RETURNS_GRAPH = [
    "complement",
    "compose",
    "difference",
    "disjoint_union",
    "ego_graph",
    "full_join",
    "intersection",
    "k_core",
    "k_corona",
    "k_crust",
    "k_shell",
    "k_truss",
    "maximum_spanning_tree",
    "minimum_spanning_tree",
    "moral_graph",
    "reverse",
    "symmetric_difference",
    "union",
]


def test_the_graph_returning_names_are_the_ones_networkx_says():
    from networkx.utils.backends import _registered_algorithms

    returns_graph = {
        name
        for name in dispatcher_functions()
        if getattr(_registered_algorithms.get(name), "_returns_graph", False)
    }
    assert returns_graph == set(_RETURNS_GRAPH)


def _edges(G):
    """Edges with their data, an undirected edge in one orientation."""
    if G.is_directed():
        return sorted((u, v, tuple(sorted(d.items()))) for u, v, d in G.edges(data=True))
    return sorted(
        (min(u, v), max(u, v), tuple(sorted(d.items()))) for u, v, d in G.edges(data=True)
    )


def _messages(exc):
    """`exc` and everything it was raised from, as text."""
    out = []
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        out.append(str(exc))
        exc = exc.__cause__ or exc.__context__
    return out


# The call `CALLS` makes, with the weight put back or taken away.
_WEIGHTED = {"plain": "undirected", "plain directed": "directed"}
_UNWEIGHTED = {"undirected": "plain", "directed": "plain directed"}


def _graph_call_args(name, weighted):
    kind, args = CALLS[name]
    kind = (_WEIGHTED if weighted else _UNWEIGHTED).get(kind, kind)
    return call_args(kind, args)


def _graph_call(name, weighted, backend):
    from networkx.utils.backends import _registered_algorithms

    G, built = _graph_call_args(name, weighted)
    return _registered_algorithms[name](G, *built, backend=backend)


# Names whose graph is one of several valid ones where weights tie, as all do unweighted.
_TIES = {"maximum_spanning_tree", "minimum_spanning_tree"}


@pytest.mark.parametrize("name", _RETURNS_GRAPH)
def test_an_unweighted_graph_returning_call_keeps_what_networkx_keeps(name):
    """Graph attributes are NetworkX's to decide: some of these names carry them, some not."""
    expected = _graph_call(name, False, "networkx")
    result = _graph_call(name, False, "graphblas")
    if isinstance(result, nx.Graph):
        back = result  # built from the NetworkX graph itself (`_BUILT_FROM_SOURCE`)
    else:
        assert result._weight is None, f"{name} invented a weight for an unweighted graph"
        back = _as_networkx(result)
    assert dict(back.graph) == dict(expected.graph)
    if name in _TIES:
        # Another spanning forest of the same graph, its edges carrying the same data.
        G, _built = _graph_call_args(name, False)
        assert set(back) == set(expected)
        assert nx.is_forest(back)
        assert back.number_of_edges() == expected.number_of_edges()
        assert all(data == G.edges[u, v] for u, v, data in back.edges(data=True))
        return
    assert _edges(back) == _edges(expected)


@pytest.mark.parametrize("name", _RETURNS_GRAPH)
def test_a_weighted_graph_returning_call_carries_the_weight_or_says_it_cannot(name):
    """A weight is never dropped in silence, and never invented.

    NetworkX's answer to the same call says which applies. One matrix holds one value per node
    pair, so a name whose result keeps the input's data may still refuse; the refusal has to
    say the weight is why.
    """
    expected = _graph_call(name, True, "networkx")
    try:
        result = _graph_call(name, True, "graphblas")
    except NotImplementedError as exc:
        # A converter's refusal is one link down the chain; a `can_run` decline is not in it.
        from graphblas_algorithms.interface import Dispatcher

        G, built = _graph_call_args(name, True)
        declined = Dispatcher.can_run(name, (G, *built), {})
        said = " ".join([*_messages(exc), declined if isinstance(declined, str) else ""])
        assert "weight" in said, f"{name} refused without saying the weight was why: {said}"
        return
    # The set operators and `complement` build their results with none of the input's data,
    # so a weight there would be one this backend invented.
    belongs = "weight" if any(data for _u, _v, data in expected.edges(data=True)) else None
    if not isinstance(result, nx.Graph):  # a graph built from the NetworkX graph carries all
        assert (
            result._weight == belongs
        ), f"{name} carries {result._weight!r} where networkx carries {belongs!r}"
        result = _as_networkx(result)
    assert dict(result.graph) == dict(expected.graph)
    # Edge by edge: `full_join` adds edges that NetworkX leaves bare.
    assert _edges(result) == _edges(expected), f"{name} did not carry the weight networkx does"
