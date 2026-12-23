---
title: Laplacian and other graph matrices
description: The adjacency, Laplacian, normalized Laplacian, modularity and Bethe Hessian matrices of a graph, and their spectra.
render_macros: true
---

# Graph matrices

The matrices are GraphBLAS ones, where the NetworkX functions of the same name return SciPy's or NumPy's. The
spectra are NumPy arrays. All use the weights of the graph, if it has any, unless you say `weighted=False`.

{{ reference("linalg") }}
