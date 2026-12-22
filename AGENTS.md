# AGENTS.md

Instructions for coding agents working in this repository. Before you prepare a pull request, also
read "Using coding agents" in [CONTRIBUTING.md](CONTRIBUTING.md).

graphblas-algorithms is a library of graph algorithms written with
[python-graphblas](https://python-graphblas.readthedocs.io), and the NetworkX backend named
`graphblas`.

## Commands

Run these from the repository root, on a branch, in a virtual environment. Python 3.11 or newer.

```bash
python -m pip install -e ".[test]" pre-commit

python -m pytest -n 4                                            # our tests, under a minute
python -m pytest graphblas_algorithms/nxapi/tests/test_core.py   # one file
./run_nx_tests.sh -k test_core                                   # some of NetworkX's own tests
./run_nx_tests.sh -n 4                                           # all of them, several minutes

make all                                          # regenerate code after adding a function
make docs docs-test                               # build docs/ and run its examples; needs ".[docs]"
git add <new files> && pre-commit run --all-files # lint and format
```

What goes wrong with them:

- `-k` matches the names of NetworkX's test files, classes and functions, not the function you
  changed. `-k average_neighbor_degree` selects nothing; its tests are under `-k neighbor_degree`.
  Read the number passed.
- A pass under `./run_nx_tests.sh` does not show that your code ran, because NetworkX answers the
  calls this backend declines. To see whether the backend serves a call, pass `backend="graphblas"`:
  it raises `NotImplementedError` if not.
- `pre-commit run --all-files` skips files git does not track, so add new files first. Most hooks
  fix what they find and then report failure: run it again. On `main`, "don't commit to
  branch" fails, as it should.
- With several checkouts or git worktrees, check which one you are testing:
  `python -c "import graphblas_algorithms as ga; print(ga.__file__)"`.

## Layout

- `graphblas_algorithms/algorithms/` holds the algorithms, which are the library and know nothing of
  NetworkX. They take a `Graph` or `DiGraph` of this package, and return GraphBLAS objects in row
  order or Python scalars. An argument that names a node, such as `source`, is usually a label.
- `graphblas_algorithms/nxapi/` holds one wrapper per NetworkX function, with NetworkX's signature
  and in NetworkX's module path: `networkx/algorithms/regular.py` maps to `nxapi/regular.py`, and
  `networkx/classes/function.py` to `nxapi/classes/function.py`. A wrapper converts arguments,
  results and exceptions.
- `graphblas_algorithms/classes/` holds `Graph` and `DiGraph`, and the properties they cache.

An algorithm NetworkX lacks lives in `algorithms/` alone. One it has goes in the matching file there,
or in any file with a clear name.

`import graphblas_algorithms` must not import `networkx`. Import it inside the function that needs it.

## Fixing a bug

Reproduce it, then write a test that fails before the fix and passes after it. Tests of functions are in
`nxapi/tests/`, tests of `classes/` and of the backend itself in `graphblas_algorithms/tests/`. If the
answer depends on what was called before, suspect the cached properties: compare with a fresh graph.

## Adding a NetworkX function

`is_regular` is a small example to copy: `algorithms/regular.py`, `nxapi/regular.py` and
`nxapi/tests/test_regular.py`. `clustering` in `cluster.py` also takes `nodes` and `weight`.

1. Read NetworkX's source for the function, not only its docstring: argument order, defaults,
   errors, and what it does with self-loops, directed graphs, isolated nodes and an empty graph.
   Multigraphs are declined for every function before your code is called.
2. Write the algorithm in `algorithms/` and the wrapper in `nxapi/`. List both in their module's
   `__all__` and star-import both modules in the packages' `__init__.py`. A new directory needs an
   `__init__.py`. Every public function in an `nxapi` module is offered to NetworkX by its name, so
   start a helper's name with `_`. If NetworkX registers the function under another name, set
   `_dispatch_name` on it, as `nxapi/bipartite/cluster.py` does.
3. Add a call to `CALLS` in `graphblas_algorithms/tests/_dispatched.py`. The tests that walk every
   function use it.
4. Run `make all` and commit what it changes with your code, such as the tree in `README.md` and
   `_nx_graphblas/__init__.py`. Never edit generated blocks by hand. The documentation site lists
   functions by itself; `REFERENCE` in `scripts/docs_macros.py` has the heading of each module.
5. Add tests in `nxapi/tests/` that compare with NetworkX, on the inputs from step 1, on weighted
   graphs, and on node labels that are not `0..n-1`.
6. NetworkX shows its users two texts from `_nx_graphblas/core.py`: `_PARAM_DOCS`, for a parameter
   NetworkX lacks, and `_ADDITIONAL_DOCS`, for what is not supported and results that visibly
   differ. Keep each to a sentence or two.

In a wrapper:

- Start with `to_graph(G)`, `to_directed_graph(G)` or `to_undirected_graph(G)`. Pass `weight=weight`
  if the function reads weights; without it every value in the matrix is 1.
- Refuse the wrong kind of graph yourself, as NetworkX does, usually with the same
  `@not_implemented_for("directed")`, from `graphblas_algorithms.utils`. The converters raise a
  `TypeError` at best: `to_undirected_graph` accepts one of our own `DiGraph`s without complaint.
- For a `nodes` argument, `nbunch_keys` in `nxapi/_utils.py` follows NetworkX's rules, and
  `G.list_to_mask(keys)` makes the mask.
- Finish with `G.vector_to_nodemap(v, fill_value=0)`, plus `mask=` for a subset, or a sibling. Return
  Python numbers, never NumPy scalars or GraphBLAS objects.
- An algorithm raises an exception from `algorithms/exceptions.py`, and the wrapper turns it into
  NetworkX's, imported from `nxapi/exception.py`. Add what is missing; the second file lists each
  name twice, once for when NetworkX is not installed.
- If NetworkX's function is a generator, so is the wrapper: its errors come when it is first read.

## What a correct answer is

- Integers, booleans, sets, partitions and the validity of paths match NetworkX exactly. If
  NetworkX's answer is wrong or overflows, return the true one and say so in the pull request.
- Raise the exception type NetworkX raises, wherever a caller could meet it. Do not imitate errors it
  raises by accident.
- Floats match within a tolerance: compare with `pytest.approx`. Do not slow the code down to
  reproduce NetworkX's rounding.
- Where several answers are valid (order, tie-breaks, which BFS tree), return any valid one, and
  test that it is valid. Do honor `nodelist=`, `seed=` and the like.
- One of NetworkX's own tests may expect a wrong value, or something a converted graph cannot show,
  such as a change made while iterating. Only then add it to `xfail` in `on_start_tests` in
  `interface.py`, with the reason, and point it out in the pull request.

## Backend graphs come first

The user to design for already holds one of our graphs and passes it to NetworkX. Test that call
too, with the class and the weight spelled out, because leaving out the weight raises no error:

```python
import graphblas_algorithms as ga

cls = ga.DiGraph if G.is_directed() else ga.Graph
nx.pagerank(cls.from_networkx(G, weight="weight"))
```

- By default NetworkX does not convert such a graph back, so a call we decline raises
  `NotImplementedError`. Decline only what the backend cannot compute, with the `@can_run(...)` hook
  from `nxapi/_utils.py` (`nxapi/cluster.py` has examples).
- A correct function that is slower than NetworkX on some graphs is still welcome. Say which graphs.
  Speed is never a reason for `can_run` to decline. If NetworkX usually has the answer before the
  graph could be converted, say so with `@should_run(...)`, which backend graphs skip.
- Leave conversion from NetworkX out of benchmarks. Results may be lazy, so time reading them too,
  for example with `dict(result)`.

## Graph properties

`G.get_property(name)` computes a property once and caches it in `G._cache`. A trailing `+` includes
self-loops and `-` leaves them out. A node with no edges has no entry.

| NetworkX             | `DiGraph`               | `Graph`                                           |
| -------------------- | ----------------------- | ------------------------------------------------- |
| `degree`             | `"total_degrees+"`      | `undirected_degrees(G)`, `algorithms/_helpers.py` |
| `out_degree`         | `"row_degrees+"`        |                                                   |
| `in_degree`          | `"column_degrees+"`     |                                                   |
| `degree(weight=...)` | the sum of the next two | `"plus_rowwise+"` plus `"diag"`                   |
| `out_degree(weight)` | `"plus_rowwise+"`       |                                                   |
| `in_degree(weight)`  | `"plus_columnwise+"`    |                                                   |

An undirected matrix stores an edge twice and a self-loop once, while NetworkX counts a self-loop
twice. So `"degrees+"` of a `Graph` is not quite NetworkX's `degree`. Also useful: `"AT"` (the
transpose), `"offdiag"`, `"diag"`, `"has_self_edges"`; `classes/_properties.py` lists them all.

Never modify a property, or `G._A`, in place: the first is cached, and the second may be the caller's
own matrix. Use `.dup()`.

## GraphBLAS mistakes that raise no error

- A missing entry is not zero. `v == 0` tests only the entries that exist.
- `v | w` is the union of the entries and `v & w` the intersection. In `binary.minus(v | w)` an entry
  only in `w` keeps its sign; `v - w` negates it.
- `w(mask) << expr` keeps what `w` had outside the mask; `w(mask, replace=True) << expr` drops it. A
  BFS frontier needs `replace`.
- Integers wrap silently, small types sooner. Do sums and products of weights or counts in floats, or
  use `checked_sum_type` and `float_type` from `algorithms/_helpers.py`.
- A Python loop over nodes is slow, since each GraphBLAS call has a fixed cost. Work on whole vectors,
  or on a matrix with one row per source, split with `normalize_chunksize` from `utils/chunks.py`.
- In a loop, update with an accumulator, `x(binary.minus) << delta`, whose cost follows `delta`. A
  masked `x(mask) << x - delta` costs the size of `x` every time. Where `x` has no entry, the
  accumulator stores `delta` as it is.

## Style, commits and pull requests

- Comments say why, in a few words, for a reader who has not seen the change being made. Add a guard
  only for an input someone will really pass. Shorter code is better code here.
- Plain ASCII punctuation. The linter refuses em-dashes and `--`.
- A commit subject is under 72 characters and names the change, like `Add number_of_selfloops`. The
  body says why in a few lines. Do not add yourself as a co-author.
- Open a pull request or issue, or post a comment, only when the person you work for has read the
  text and told you to post it.
- One topic per pull request, described with
  [our template](.github/PULL_REQUEST_TEMPLATE.md). Name the commands you ran, and do not claim a test
  or a speedup you did not run. For a speedup, give the graph, its size and the timings.
- Ask before adding a dependency, changing a public name, or reformatting code you did not change.
- Do not copy code from GPL or LGPL projects such as igraph and graph-tool. NetworkX and LAGraph have
  BSD licenses: port from them with credit.
