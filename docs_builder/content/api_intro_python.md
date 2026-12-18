+++
title = "Python API"
description = "Python API reference for Quadriga-Lib: antenna arrays, channel generation and processing, the 3GPP stochastic model, network layouts and site-specific simulation tools."
lead = "The functions of the Python package `quadriga_lib`, version {{ version }}, by topic. Each section starts with an overview and its terms."
+++

- The [C++ usage notes](cpp_api.html#sec-general-usage-notes) apply (shapes, units, coordinates); the points below are specific to Python.
- Functions are in the submodules `arrayant`, `channel`, `tools`, `RTtools`, `sos`, `gbsm` and `layout`, without the prefix that repeats the submodule: C++ `get_channels_spherical` is `quadriga_lib.channel.spherical`.
- Arguments have the names and defaults of the C++ function. Optional ones follow the `*` of the Usage line, are passed by keyword and take `None` for the default.
- Phases: `phase` alone is the phase of a coefficient, path or ray; the random phases of the sinusoids of sum-of-sinusoids (SOS) generators are `sos_phase`, the rotation of their frequency set `sos_rotation`.
- Shapes are numpy shapes, e.g. `(n_rx, n_tx, n_path)`; `(n,)` is a 1D array.
- Array inputs take numpy arrays, lists or scalars of any dtype; outputs are float64 or complex128 arrays unless stated. Several outputs are returned as a tuple.
- `flags`: a `str` (one flag) or a list of `str`; `None` = the default list, `[]` = none.
- `use_kernel`: 0 = auto, 1 = GENERIC, 2 = AVX2, 3 = CUDA (only where the function names it); `ValueError` if the kernel is unavailable.
- Data structures (arrayants, channels, layouts, ...) are dicts. Unknown keys raise `ValueError`; a dict with `strict = False` keeps its own keys, which are ignored and not returned.
- Errors: `ValueError` for invalid inputs, `RuntimeError` for problems with a file, `TypeError` for a call that does not match the signature.
- `help(quadriga_lib.channel.tdl)` and Shift-Tab in Jupyter show the documentation of a function.
