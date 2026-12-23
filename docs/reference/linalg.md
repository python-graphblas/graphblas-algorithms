---
title: Laplacian and other graph matrices
description: The adjacency, Laplacian, normalized Laplacian, modularity and Bethe Hessian matrices of a graph, and their spectra.
render_macros: true
---

# Graph matrices

The matrices are GraphBLAS ones, where the NetworkX functions of the same name return SciPy's or NumPy's. The
spectra are NumPy arrays. These use the weights of the graph, if it has any, unless you say `weighted=False`.

`ga.fiedler_vector` and the functions that go with it cut a graph in two or put its nodes in an order. They
never make a dense matrix of a large graph. To them a larger weight is a stronger connection, and they use
weights only with `weighted=True`.

{{ reference("linalg") }}
