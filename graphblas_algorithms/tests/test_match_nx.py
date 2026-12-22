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
import random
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
    """Where each name we implement can be found in `nxapi`."""
    from networkx.utils.backends import _registered_algorithms

    from graphblas_algorithms import nxapi  # noqa: F401  (populates sys.modules)

    by_path = {fullname(func): name for name, func in _registered_algorithms.items()}
    rv = {}  # {modulepath: {dispatchname: NameInfo}}
    for modname, module in sys.modules.items():
        cur = {}
        if not modname.startswith("graphblas_algorithms.nxapi") or "tests" in modname:
            continue
        for key, val in vars(module).items():
            if key.startswith("_") or not callable(val):
                continue
            if getattr(val, "__module__", "").startswith("graphblas_algorithms.nxapi."):
                path = fullname(val).replace("graphblas_algorithms.nxapi", "networkx.algorithms", 1)
                # `load_centrality` is another name for `newman_betweenness_centrality`.
                name = by_path.get(path, key)
                if name in _registered_algorithms:
                    cur[name] = NameInfo(name, fullname(val), f"{modname}.{key}")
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
    and both files are compared before anything is asserted.
    """
    maketree = _maketree_or_skip()
    repo = Path(__file__).parent.parent.parent

    from _nx_graphblas.core import main as plugin_main

    plugin_file = repo / "_nx_graphblas" / "__init__.py"
    plugin_copy = tmp_path / "plugin_init.py"
    plugin_copy.write_text(plugin_file.read_text())
    plugin_fresh = plugin_main(plugin_copy) == plugin_file.read_text()

    readme = repo / "README.md"
    readme_copy = tmp_path / "README.md"
    readme_copy.write_text(readme.read_text(encoding="utf-8"), encoding="utf-8")
    maketree.main(print_to_console=False, readme_path=readme_copy)

    stale = []
    if not plugin_fresh:
        stale.append("_nx_graphblas/__init__.py (run `make plugin-info`)")
    if readme_copy.read_text(encoding="utf-8") != readme.read_text(encoding="utf-8"):
        stale.append("README.md (run `make readme`)")
    assert not stale, "Generated code is out of date: " + "; ".join(stale)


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


def test_notes_render_in_networkx():
    """NetworkX shows these as reStructuredText, under its own documentation of each function."""
    from _nx_graphblas import get_info

    info = get_info()
    notes = [info["short_summary"]]
    for function in info["functions"].values():
        notes.append(function.get("additional_docs", ""))
        notes.extend(function.get("extra_parameters", {}).values())
    for note in notes:
        assert note.isascii(), note
        assert not re.search(r"(?<!`)`(?!`)", note), f"use double backticks: {note}"
        assert len(note) <= 300, note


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
    func = _registered_algorithms[name]
    if func.mutates_input and backend == "graphblas":
        G = _native(G)  # a NetworkX graph is refused: only its conversion would be changed
    kwargs = {}
    if "seed" in inspect.signature(func.orig_func).parameters:
        kwargs["seed"] = random.Random(0)  # a decorator that this call goes round makes these
    rv = func(G, *built, **kwargs, backend=backend)
    if isinstance(rv, Iterator):
        rv = list(rv)
    return rv


def _native(G):
    from graphblas_algorithms.interface import Dispatcher

    return Dispatcher.convert_from_nx(G)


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
    "bfs_tree",
    "complement",
    "compose",
    "condensation",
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
    "transitive_closure",
    "transitive_closure_dag",
    "transitive_reduction",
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
_UNWEIGHTED = {"undirected": "plain", "directed": "plain directed", "dag": "plain dag"}
_WEIGHTED = {plain: weighted for weighted, plain in _UNWEIGHTED.items()}


def _graph_call_args(name, weighted):
    kind, args = CALLS[name]
    kind = (_WEIGHTED if weighted else _UNWEIGHTED).get(kind, kind)
    return call_args(kind, args)


def _graph_call(name, weighted, backend):
    from networkx.utils.backends import _registered_algorithms

    G, built = _graph_call_args(name, weighted)
    return _registered_algorithms[name](G, *built, backend=backend)


@pytest.mark.parametrize("name", _RETURNS_GRAPH)
def test_an_unweighted_graph_returning_call_keeps_what_networkx_keeps(name):
    """Graph attributes are NetworkX's to decide: some of these names carry them, some not."""
    expected = _graph_call(name, False, "networkx")
    result = _graph_call(name, False, "graphblas")
    assert result._weight is None, f"{name} invented a weight for an unweighted graph"
    back = _as_networkx(result)
    assert dict(back.graph) == dict(expected.graph)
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
    assert (
        result._weight == belongs
    ), f"{name} carries {result._weight!r} where networkx carries {belongs!r}"
    result = _as_networkx(result)
    assert dict(result.graph) == dict(expected.graph)
    if name in {"full_join", "transitive_closure", "transitive_closure_dag"}:
        # NetworkX leaves the edges these add bare; here they weigh 1, which is what it reads
        # from a bare edge.
        for *_, data in expected.edges(data=True):
            data.setdefault("weight", 1)
    # Edge by edge.
    assert _edges(result) == _edges(expected), f"{name} did not carry the weight networkx does"
