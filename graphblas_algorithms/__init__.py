import importlib.metadata
from types import ModuleType as _ModuleType

from .classes import *
from .generators import *
from .linalg import *

from .algorithms import *  # isort:skip
from .algorithms import bipartite, exceptions  # isort:skip

# Without most modules: one is called `all`, and a star import would replace Python's function
__all__ = [
    name
    for name, value in list(globals().items())
    if name in {"bipartite", "exceptions"}
    or not (name.startswith("_") or isinstance(value, _ModuleType))
]

try:
    __version__ = importlib.metadata.version("graphblas-algorithms")
except Exception as exc:  # pragma: no cover (safety)
    raise AttributeError(
        "`graphblas_algorithms.__version__` not available. This may mean "
        "graphblas-algorithms was incorrectly installed or not installed at all. "
        "For local development, you may want to do an editable install via "
        "`python -m pip install -e path/to/graphblas-algorithms`"
    ) from exc
del importlib
