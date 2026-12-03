from . import cluster
from .cluster import *

# Only the functions: a bare star import would also hand `cluster`, this package's module, to
# `algorithms`, in place of `algorithms.cluster`.
__all__ = cluster.__all__
