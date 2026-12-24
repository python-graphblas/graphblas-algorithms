---
title: Supported NetworkX functions
description: Every NetworkX function that the GraphBLAS backend implements, with what each does not support and where its results can differ.
render_macros: true
---

# Algorithms

The NetworkX functions this backend implements, by topic. To find one, type its name into the search. The first column
links to NetworkX's documentation and the second to the library function that does the work, where there is one with the
same name.

The notes say what is not supported and which results look different. What you get when you ask for
something that is not supported depends on
[how you asked](networkx.md#when-something-is-not-supported).

{{ algorithms() }}
