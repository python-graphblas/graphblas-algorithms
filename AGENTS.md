# AGENTS.md

Instructions for coding agents working in this repository. [CONTRIBUTING.md](CONTRIBUTING.md) is
for people, and says what we ask of agent-assisted pull requests.

graphblas-algorithms is a library of graph algorithms written with
[python-graphblas](https://python-graphblas.readthedocs.io), and the NetworkX backend named
`graphblas`.

## Commands

Run these from the repository root, on a branch. Python 3.11 or newer.

```bash
python -m pip install -e ".[test]" pre-commit

python -m pytest -n 4                                            # our tests, under a minute
python -m pytest graphblas_algorithms/nxapi/tests/test_core.py   # one file
./run_nx_tests.sh -k test_core                                   # some of NetworkX's own tests
./run_nx_tests.sh -n 4                                           # all of them, several minutes

make all                                          # regenerate code after adding a function
git add <new files> && pre-commit run --all-files # lint and format
```

What goes wrong with them:

- `-k` matches the names of NetworkX's test files, classes and functions, not the function you
  changed. `-k average_neighbor_degree` selects nothing, and its tests are under `-k neighbor_degree`.
  Look at the number passed, not only at the absence of failures.
- A pass under `./run_nx_tests.sh` does not show that your code ran, because NetworkX answers the
  calls this backend declines. `nx.core_number(G, backend="graphblas")` raises `NotImplementedError`
  instead. (`x` marks tests of functions we do not have.)
- `pre-commit run --all-files` skips files git does not track, so add new files first. Most hooks
  fix what they find and then report failure: run it again. The `no-commit-to-branch` hook always
  fails on `main`.
- In a git worktree, an editable install still points at the checkout it was made from. Check with
  `python -c "import graphblas_algorithms as ga; print(ga.__file__)"`.

## Two layers

- `graphblas_algorithms/algorithms/` holds the algorithms. They take a `Graph` or `DiGraph` of this
  package, use node ids `0..n-1`, return GraphBLAS objects or Python scalars, and raise the
  exceptions in `algorithms/exceptions.py` (add one if it is missing). They know nothing of NetworkX.
- `graphblas_algorithms/nxapi/` holds one wrapper per NetworkX function, with NetworkX's signature
  and in NetworkX's module path: `networkx/algorithms/regular.py` is `nxapi/regular.py`, and
  `networkx/classes/function.py` would be `nxapi/classes/function.py`. A wrapper converts arguments
  and results, and raises NetworkX's exceptions.
- A public name in `nxapi/` must be one NetworkX dispatches. An algorithm NetworkX lacks lives in
  `algorithms/` alone.

`import graphblas_algorithms` must not import `networkx`. Import it inside the function that needs
it, or take exceptions from `nxapi/exception.py`, which lists each one twice.

## Adding a NetworkX function

`is_regular` is a small example to copy: `algorithms/regular.py`, `nxapi/regular.py` and
`nxapi/tests/test_regular.py`. `clustering` in `cluster.py` also takes `nodes` and `weight`.

1. Read NetworkX's source for the function, not only its docstring: argument order, defaults,
   errors, and what it does with self-loops, directed graphs, isolated nodes and an empty graph.
   Multigraphs are declined for every function before your code is called.
2. Write the algorithm in `algorithms/` and the wrapper in `nxapi/`. List both in their module's
   `__all__` and star-import both modules in the packages' `__init__.py`. Add each new package
   directory to `packages` in `pyproject.toml`.
3. Add a call to `CALLS` in `graphblas_algorithms/tests/_dispatched.py`. The tests that walk every
   function use it.
4. Run `make all` and commit what it changes with your code: the tree in `README.md`, the table in
   `interface.py`, and `_nx_graphblas/__init__.py`. Never edit those blocks by hand.
5. Add tests in `nxapi/tests/` that compare with NetworkX, on the inputs from step 1, on weighted
   graphs, and on node labels that are not `0..n-1`.
6. If the function has a parameter NetworkX lacks, describe it in `_PARAM_DOCS` in
   `_nx_graphblas/core.py`. If it behaves in a way NetworkX's docstring does not say, describe that in
   `_ADDITIONAL_DOCS`. NetworkX shows this text to users.

Useful in a wrapper:

- Start with `to_graph(G)`, or with `to_directed_graph(G)` or `to_undirected_graph(G)` after refusing
  the other kind as NetworkX does. Pass `weight=weight` if the function reads weights; without it
  every value in the matrix is 1.
- If NetworkX's function is a generator, so is the wrapper: its errors come when it is first read.
- For a `nodes` argument, `nbunch_keys` in `nxapi/_utils.py` follows NetworkX's rules, and
  `G.list_to_mask(keys)` makes the mask.
- Finish with `G.vector_to_nodemap(v, fill_value=0)`, plus `mask=` for a subset, or a sibling. Return
  Python numbers, never NumPy scalars or GraphBLAS objects.

## What a correct answer is

- Integers, booleans, sets, partitions and the validity of paths match NetworkX exactly. So do the
  exceptions NetworkX raises on purpose; where it fails by accident, any clear error will do. If
  NetworkX's answer is wrong or overflows, return the true one and say so in the pull request.
- Floats match within a tolerance: compare with `pytest.approx`. Do not slow the code down to
  reproduce NetworkX's rounding.
- Where several answers are valid (order, tie-breaks, which BFS tree), return any valid one, and
  test that it is valid. Do not imitate NetworkX's order. Do honor `nodelist=`, `seed=` and the like.
- If one of NetworkX's own tests fails and our answer is right by these rules, do not bend the code to
  it. Add the test to `xfail` in `on_start_tests` in `interface.py` with the reason, and point it out
  in the pull request.

## Backend graphs come first

The user to design for already holds one of our graphs and passes it to NetworkX. Test that call
too, with the class and the weight spelled out, because neither mistake raises:

```python
import graphblas_algorithms as ga

cls = ga.DiGraph if G.is_directed() else ga.Graph
nx.pagerank(cls.from_networkx(G, weight="weight"))
```

- By default NetworkX does not convert such a graph back, so a call we decline raises
  `NotImplementedError`. Decline only what the backend cannot compute, with the `@can_run(...)` hook
  from `nxapi/_utils.py` (`nxapi/cluster.py` has examples). A function that is correct but slower than
  NetworkX on some graphs is still welcome; say which graphs in the pull request.
- Leave conversion from NetworkX out of benchmarks. Results may be lazy, so time reading them too,
  for example with `dict(result)`.

## Graph properties

`G.get_property(name)` computes a property once and caches it. A trailing `+` includes self-loops and
`-` leaves them out.

- Both classes: `"AT"` (the transpose), `"offdiag"`, `"diag"`, `"has_self_edges"`, `"row_degrees+"`,
  `"column_degrees+"`, and others in `classes/graph.py` and `classes/digraph.py`.
- `Graph` only: `"degrees+"`. `DiGraph` only: `"total_degrees+"`, which is NetworkX's `degree`; its row
  degrees are `out_degree` and its column degrees `in_degree`.
- An undirected matrix stores an edge twice and a self-loop once, while NetworkX counts a self-loop as
  degree 2. For NetworkX's degree of a `Graph`, use `undirected_degrees` from
  `algorithms/_helpers.py`. A sum of weights needs the diagonal added in the same way.

Never modify a property, or `G._A`, in place: the first is cached, and the second may be the caller's
own matrix. Use `.dup()`.

## GraphBLAS mistakes that raise no error

- A missing entry is not zero. `v == 0` tests only the entries that exist, and a node with no edges
  has no entry in a degree vector.
- `v | w` is the union of the entries and `v & w` the intersection; `v + w` is a union too, and
  `v * w` an intersection. In `binary.minus(v | w)` an entry only in `w` keeps its sign; `v - w`
  negates it.
- `w(mask) << expr` keeps what `w` had outside the mask; `w(mask, replace=True) << expr` drops it. A
  BFS frontier needs `replace`.
- Integers wrap silently, small types sooner. Do sums and products of weights or counts in floats, or
  use `checked_sum_type` and `float_type` from `algorithms/_helpers.py`.
- A Python loop over nodes is slow, since each GraphBLAS call has a fixed cost. Work on whole vectors,
  or on a matrix with one row per source, split with `normalize_chunksize`.
- In a loop, update with an accumulator, `x(binary.minus) << delta`, whose cost follows `delta`. A
  masked `x(mask) << x - delta` costs the size of `x` every time.

## Style

- Comments say why, in a few words, for a reader who has not seen the change being made. No comment
  that restates the code, no history, no banners.
- Add a guard only for an input someone will really pass. Shorter code is better code here.
- Plain ASCII punctuation. The linter refuses em-dashes and `--`.

## Commits and pull requests

- A commit subject is under 72 characters and names the change, like `Add number_of_selfloops`. The
  body says why in a few lines. Do not add yourself as a co-author.
- Open a pull request or issue, or post a comment, only when the person you work for has read the
  text and told you to post it.
- One topic per pull request, with [our template](.github/PULL_REQUEST_TEMPLATE.md). Say what changed
  and why, name the commands you ran, and say in one line which tool helped. Do not claim a test or a speedup you did not run. For a speedup, give the graph,
  its size and the timings.
- Ask before adding a dependency, changing a public name, or reformatting code you did not change.
- Do not copy code from GPL or LGPL projects such as igraph and graph-tool. NetworkX and LAGraph have
  BSD licenses: port from them with credit.
