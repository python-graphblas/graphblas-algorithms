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

python -m pytest -n 4                                            # our tests, a minute or two
python -m pytest graphblas_algorithms/nxapi/tests/test_core.py   # one file
./run_nx_tests.sh -k test_core                                   # some of NetworkX's own tests
./run_nx_tests.sh -n 4                                           # all of them, several minutes

make all                                          # regenerate code after adding a function
make docs docs-test                               # build docs/ and run its examples; needs ".[docs]"
git add <new files> && pre-commit run --all-files # lint and format
```

What goes wrong with them:

- `-k` matches the names of NetworkX's tests, not the function you changed: `average_neighbor_degree`
  is tested under `-k neighbor_degree`. Read the number passed.
- A pass under `./run_nx_tests.sh` does not show that your code ran, because NetworkX answers the
  calls this backend declines. To see whether the backend serves a call, pass `backend="graphblas"`:
  it raises `NotImplementedError` if not.
- `pre-commit run --all-files` skips files git does not track, so add new files first. Most hooks
  fix what they find and then report failure: run it again.
- Several checkouts or git worktrees can share one install, of any of them.
  `PYTHONPATH=<checkout> python script.py` uses that checkout. In the top folder of a checkout, `python -c`
  and `python -m` use that one, whatever `PYTHONPATH` says. Print `graphblas_algorithms.__file__` to be sure.

## Layout

- `graphblas_algorithms/algorithms/` holds the algorithms, which are the library and know nothing of
  NetworkX. They take a `Graph` or `DiGraph` of this package.
- `graphblas_algorithms/nxapi/` holds one wrapper per NetworkX function, with NetworkX's signature
  and in NetworkX's module path: `networkx/algorithms/regular.py` maps to `nxapi/regular.py`, and
  `networkx/classes/function.py` to `nxapi/classes/function.py`. A wrapper converts arguments,
  results and exceptions.
- `graphblas_algorithms/classes/` holds `Graph` and `DiGraph`, and the properties they cache. Labels,
  values, and making a graph of arrays, tables or a NetworkX graph have a file each.

`import graphblas_algorithms` must not import `networkx`. Import it inside the function that needs it.

## Fixing a bug

Reproduce it, then write a test that fails before the fix and passes after it. Tests of functions are in
`nxapi/tests/`, or in `algorithms/tests/` if NetworkX lacks them. Tests of `classes/` and of the backend
itself are in `graphblas_algorithms/tests/`. If the answer depends on what was called before, suspect the
cached properties: compare with a fresh graph.

## Adding a NetworkX function

`is_regular` is a small example to copy: `algorithms/regular.py`, `nxapi/regular.py` and
`nxapi/tests/test_regular.py`. `clustering` in `cluster.py` also takes `nodes` and `weight`.

1. Read NetworkX's source for the function, not only its docstring: argument order, defaults,
   errors, and what it does with self-loops, directed graphs, isolated nodes and an empty graph.
   Multigraphs are declined for every function before your code is called.
2. Write the algorithm in `algorithms/`, where it is public as `ga.<name>` and follows the rules in
   "Adding to the library" below, and the wrapper in `nxapi/`. List both in their module's `__all__` and
   star-import both modules in the packages' `__init__.py`. A new directory needs an `__init__.py`.
   Every public function in an `nxapi` module is offered to NetworkX by its name, so start a helper's
   name with `_`. If NetworkX registers the function under another name, set `_dispatch_name` on it, as
   `nxapi/bipartite/cluster.py` does.
3. Add a call to `CALLS` in `graphblas_algorithms/tests/_dispatched.py`, for the tests that walk every
   function: the kind of graph, as `make_graph` there names it, and the arguments after the graph.
4. Run `make all` and commit what it changes in `_nx_graphblas/__init__.py` with your code. Never edit
   generated blocks by hand.
5. Add tests in `nxapi/tests/` that compare with NetworkX, on the inputs from step 1, on weighted
   graphs, and on node labels that are not `0..n-1`.
6. NetworkX shows its users two texts from `_nx_graphblas/core.py`: `_PARAM_DOCS`, for a parameter
   NetworkX lacks, and `_ADDITIONAL_DOCS`, for what is not supported and results that visibly
   differ. Keep each to a sentence or two.

In a wrapper:

- Start with `to_graph(G)`, `to_directed_graph(G)` or `to_undirected_graph(G)`. Pass `weight=weight`
  if the function reads weights; without it every value in the matrix is 1.
- `to_directed_graph` and `to_undirected_graph` refuse the other kind of graph. Where NetworkX does so
  with `@not_implemented_for`, one of the two is all you need, as NetworkX checks before it calls you.
  If its function has no such decorator but calls one that has, as `minimum_spanning_tree` does, put
  the decorator on yours, so that a graph of ours gets the same error.
- For a `nodes` argument, `nbunch_keys` in `nxapi/_utils.py` follows NetworkX's rules, and
  `G.list_to_mask(keys)` makes the mask.
- Several nodes, edges or sets of nodes may come as an iterator, which can be read once. Make a list of
  them before you check them, and in a `should_run` rule leave an iterator alone.
- Finish with `G.vector_to_dict(v, fill_value=0)`, plus `nodes=keys` for a subset, or a sibling. Return
  Python numbers, never NumPy scalars or GraphBLAS objects.
- An algorithm raises an exception from `algorithms/exceptions.py`. `@networkx_errors()` on the wrapper turns
  it into NetworkX's; in a generator, write `with networkx_errors():` instead. Where NetworkX has another
  error or another text, catch the library's in the wrapper and raise that.
- If NetworkX's function is a generator, so is the wrapper: its errors come when it is first read.

## Adding to the library

Users call what is in `algorithms/` as `ga.<name>`, whether NetworkX has it or not. Put a function in the
module for its subject, or in a new one that `algorithms/__init__.py` star-imports. `component_labels` is a
small example to copy: `algorithms/components/labels.py` and `algorithms/tests/test_component_labels.py`.

- Build on what is there. `_bfs.py` has breadth-first search: `walk` starts from some nodes together,
  `walk_each` from each by itself. `components/_labels.py` has `weak_labels` and
  `strong_component_labels`: for each node, a number for its component. In `shortest_paths/`,
  `distance_batches` yields the distances from many nodes, some rows at a time, and `hop_counts` how
  many of them are 1, 2 or more edges from each node.
- Start with `G = as_graph(G)` from `algorithms/_helpers.py`, which also accepts a plain Matrix, as a
  directed graph. If a symmetric one gets another answer than `Graph(A)` does, the docstring says so, in
  the words that `test_every_function.py` looks for. If only undirected graphs have an answer, use
  `as_undirected_graph`. Where complex weights have no meaning, call `check_real`, and where a weight is
  a share of a sum or a chance, refuse negative ones with `@no_negative_weights`. Give a Vector or
  Matrix argument to `check_argument`, which says what is wrong with its type or size.
- What is about weights takes `weighted=True`, for `as_graph(G, weighted=weighted)`. Along paths they are
  lengths, and elsewhere mostly strengths; `algorithms/tests/test_weighted.py` has a sentence for the
  docstring of each kind, and a list to add the function to. What counts edges or triangles takes
  `weighted=False`. Calls in the package itself always say `weighted=`, so that a default can change.
- Arguments that name nodes take labels, or a set of nodes as a Vector: `G.list_to_ids(nodes)` gives the
  rows for both, so read the argument in no other way. A value per node is a Vector. Pass an argument
  that must be a set, such as `S`, through `as_set(G, S)` from `_helpers.py`, so that `False` in a BOOL
  Vector means not in the set.
- `source` and `target` are labels, except where NetworkX has them as kinds of degree, as in
  `average_neighbor_degree`. Pairs of nodes are `u` and `v`: `rows_of_pairs(G, u, v)` reads them, and the
  answer is a number for two labels and an array for lists. Which edges of a directed graph to follow is
  `direction`: "out", "in" or "both".
- Values come back in row order, without labels: a Vector with a value per node, a Matrix with a value
  per edge or a row per question, a Python number, or a `NamedTuple` of these. A set of edges is a Matrix
  with those entries. Nodes in an order, as in a path or a ranking, are a list of labels, and a new graph
  keeps the labels: `G.subgraph_of(A)` makes one.
- A result must fit the functions that take such a thing. `algorithms/tests/test_results_fit.py` gives
  every set, label and matching to each of them, and finds those by the names of their parameters.
- Name it after the answer, not after the algorithm's author. `seed` goes to
  `np.random.default_rng`. In a power iteration, `tol` bounds the change of a step as a share of
  the sum of the values (`step_change` in `_iteration.py`), and `max_iter` the steps.
- List it in its module's `__all__`. If NetworkX lacks it, test it in `algorithms/tests/` against the
  definition, written out in NumPy or Python, and add a row to the table in `docs/reference/index.md`.
- `algorithms/tests/test_every_function.py` calls it by itself, with a Matrix, complex weights, and no
  edges or nodes. If a required parameter has a new name, add a value for it to `ARGUMENTS` there. If
  an optional one takes a Vector or a Matrix, add its name to `OPTIONAL`.
- Give a new module a heading in `REFERENCE` in `scripts/docs_macros.py`, and run `make docs docs-test`.

## Docstrings of the library

The API reference is built from the docstrings in `algorithms/`. Two or three lines do for most functions;
`topological_generations` is a short example, `personalized_pagerank` a long one.

- The first line says what the answer means, in words about graphs: "The ..." for a value, "Whether ..."
  for a yes or no, "Yield ..." for a generator.
- Say what comes back: a Vector, a Matrix or a number, of which type, and what a missing entry means.
- Say what an argument is where its name does not: labels, or a Vector in row order. Use `Parameters`,
  `Returns` and `Raises` sections, in NumPy's style, once there are three or more to explain.
- Then what may surprise: direction, weights, self-loops, an empty graph, exceptions, slow or large cases.
- Names go in single backticks.
- An example is copied as it is. Give it its imports and data, with names for the nodes, and one or two calls.
  Show results by name, and what a reader may get wrong. The tests run it.

## What a correct answer is

- Integers, booleans, sets, partitions and the validity of paths match NetworkX exactly. If
  NetworkX's answer is wrong or overflows, return the true one and say so in the pull request.
- Raise the exception type NetworkX raises on purpose. Where it fails on a bad argument, or takes it,
  only by accident, raise what fits, such as a `KeyError` for a node that is not in the graph.
- Floats match within a tolerance: compare with `pytest.approx`. Do not slow the code down to
  reproduce NetworkX's rounding.
- Where several answers are valid (order, tie-breaks, which BFS tree), return any valid one, and
  test that it is valid. Do honor `nodelist=`, `seed=` and the like.
- One of NetworkX's own tests may expect a wrong value, or something a converted graph cannot show,
  such as a change made while iterating. Only then add it to `xfail` in `on_start_tests` in
  `interface.py`, with the reason, and point it out in the pull request.

## Backend graphs come first

The user to design for already holds one of our graphs and passes it to NetworkX. Test that call
too:

```python
import graphblas_algorithms as ga

cls = ga.DiGraph if G.is_directed() else ga.Graph
nx.pagerank(cls.from_networkx(G))
```

- By default NetworkX does not convert such a graph back, so a call we decline raises
  `NotImplementedError`. Decline only what the backend cannot compute, with the `@can_run(...)` hook
  from `nxapi/_utils.py` (`nxapi/cluster.py` has examples).
- A correct function that is slower than NetworkX on some graphs is still welcome. Say which graphs.
  Speed is never a reason for `can_run` to decline.
- If NetworkX never takes much longer than converting the graph, as when it reads only the edges of a few
  given nodes or searches a small graph once, leave the call to it with `@should_run(...)`, which backend
  graphs skip. The rules are in `nxapi/_utils.py`. If it depends on more than the number of nodes, serve
  the call.
- Leave conversion from NetworkX out of benchmarks. For the time of the algorithm alone, call the library's
  function: NetworkX's also fills a dict.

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
- Give every product with a mask that is not complemented `**axb_options(mask)`, from
  `algorithms/_helpers.py`. Without it SuiteSparse can loop forever on a graph with a hub.
- In a loop, or for many rows, multiply by `G.get_property("A")`, "offdiag" or "AT", not by `G._A`. The
  matrix of a dense graph, or of a small one, is a bitmap, and a product by a bitmap can take 50 times as
  long; the properties are sparse. For a dense matrix of your own there are `new_sparse` and `as_sparse`
  in `algorithms/_helpers.py`. Use `G._A` where no value is read, as in `any_pair` with a mask, for one
  product and for sums of rows: the sparse copy takes longer to make than these.
- `to_coo` gives the entries row by row only if the matrix is stored that way. A caller's may be stored by
  column, as one of a SciPy `csc_array` is, and `gb.ss.config["format"]` can make every new one so. Where
  their order matters, write `rowwise(A).to_coo()`, with `rowwise` from `algorithms/_helpers.py`. `to_csr`
  needs no such care.
- Integers wrap silently, small types sooner. Do sums and products of weights or counts in floats, or
  use `checked_sum_type` and `float_type` from `algorithms/_helpers.py`. `test_every_integer.py` compares
  every function's answer for large and for 8-bit weights with that for floats.
- A Python loop over nodes is slow, since each GraphBLAS call has a fixed cost. Work on whole vectors,
  or on a matrix with one row per source, split with `normalize_chunksize` from `algorithms/_chunks.py`.
- `Vector.from_coo` can put values at the wrong ids if there are many, in two or more sorted pieces. For
  ids that may not ascend, such as those of a list of nodes, use `vector_from_ids` from
  `classes/_labels.py`.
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
- Copy no code from GPL or LGPL projects such as igraph. Port from NetworkX and LAGraph with credit.
