# Contributing to graphblas-algorithms

Thank you for being here. Bug reports, questions, algorithm requests, documentation, benchmarks and
code are all welcome, and you do not need to know GraphBLAS to start. We are a small project, so a
reply can take a while. If a week or two goes by, please leave a comment to remind us.

Everyone taking part is asked to follow our [Code of Conduct](https://github.com/python-graphblas/graphblas-algorithms/blob/main/CODE_OF_CONDUCT.md).

## Questions, bugs and ideas

- Ask questions in [Discussions](https://github.com/python-graphblas/graphblas-algorithms/discussions)
  or on [Discord](https://discord.com/invite/vur45CbwMz).
- Report a bug in an [issue](https://github.com/python-graphblas/graphblas-algorithms/issues). A few
  lines of code that show it are worth more than a long description.
- Tell us which algorithm you are missing. It helps to know what kind of graph you have, and how big.

## Making a change

You need Python 3.11 or newer and git. GraphBLAS itself is installed for you. If you prefer conda,
[environment.yml](https://github.com/python-graphblas/graphblas-algorithms/blob/main/environment.yml) says how to use it.

```bash
git clone https://github.com/<your-username>/graphblas-algorithms.git   # your fork
cd graphblas-algorithms
python3 -m venv .venv && source .venv/bin/activate   # on Windows: .venv\Scripts\activate
python -m pip install -e ".[test]" pre-commit
pre-commit install
git switch -c my-change
python -m pytest -n 4
```

[AGENTS.md](https://github.com/python-graphblas/graphblas-algorithms/blob/main/AGENTS.md) is written for coding agents, but it is also our shortest developer guide: the
commands, how to add an algorithm step by step, and the GraphBLAS mistakes everyone makes once.

Small fixes can go straight to a pull request. For a new dependency, a function NetworkX lacks, a change
to public names, or a large piece of work, please open an issue first, so that nobody spends a weekend
on something we cannot merge.

Looking for something to do? This lists the NetworkX functions we do not have yet. Pick one you
understand or want to learn. The best ones look at many nodes or edges at once.

```python
from networkx.utils.backends import _registered_algorithms

for name, func in _registered_algorithms.items():
    if func.graphs and "graphblas" not in func.backends:
        print(func.orig_func.__module__, name)
```

### What we look for in a pull request

- It does one thing, and its description says what and why.
- It has tests. For a NetworkX function, they compare our answer with NetworkX's.
- `python -m pytest -n 4` and `pre-commit run --all-files` pass, and so do NetworkX's own tests of the
  functions you changed, such as `./run_nx_tests.sh -k regular`. CI runs all of NetworkX's tests. If
  something fails and you are stuck, open the pull request anyway, say so, and we will help. There is no
  need to tidy your commits.

## Using coding agents

**You are welcome to use AI coding agents here, and we encourage it.** GraphBLAS code is short but
unusual, and a good agent with a careful person can do real work in this repository. That is why
[AGENTS.md](https://github.com/python-graphblas/graphblas-algorithms/blob/main/AGENTS.md) exists: most agents read it on their own, and if yours does not, point it there.

What we ask in return is what makes review possible:

- **A person stands behind it.** Read the whole change, run it, and be ready to explain it. "The agent
  wrote it" cannot be the answer to a question in review. If part of it is unclear to you, saying so is
  fine, and helps us.
- **Tell us which tool you used**, in one line of the description. This is not held against you. Agents
  make different mistakes than people do, and knowing helps us look in the right places. You need not
  mention autocomplete, spelling or translation.
- **Write to us as yourself.** An agent may draft a description or an issue, but read it, cut it, and
  make sure you agree with it. Please answer review comments yourself, not by passing them to an agent
  and its answer back. Imperfect English is welcome, and so is help with translating.
- **Send what you would want to review.** One finished pull request is better than five drafts. Please
  do not send bulk changes, reports nobody has checked, or pull requests that an agent opens on its own.
  We may close those without a detailed review.
- **Be sure we may use the code.** Contributions are under this project's
  [Apache 2.0 license](https://github.com/python-graphblas/graphblas-algorithms/blob/main/LICENSE). Agents can reproduce code they have seen, so take care with
  well-known algorithms: do not copy from GPL or LGPL projects such as igraph and graph-tool. Code from
  BSD projects such as NetworkX and LAGraph is fine with credit.

None of this is a test you have to pass alone. If you are new to open source, to GraphBLAS or to working
with agents, say so in the pull request and we will be glad to help you finish it.
