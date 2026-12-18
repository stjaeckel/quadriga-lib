+++
title = "MATLAB / Octave API"
description = "MATLAB / Octave API reference for Quadriga-Lib: antenna arrays, channel generation and processing, the 3GPP stochastic model, network layouts and site-specific simulation tools."
lead = "The functions of the MATLAB / Octave interface, version {{ version }}, by topic. Each section starts with an overview and its terms."
+++

- The [C++ usage notes](cpp_api.html#sec-general-usage-notes) apply (shapes, units, coordinates); the points below are specific to MATLAB / Octave.
- Functions are called as `quadriga_lib.function_name(...)` and have the argument names, order and defaults of the C++ function unless they state otherwise.
- Indices are 1-based.
- Phases: `phase` alone is the phase of a coefficient, path or ray; the random phases of the sinusoids of sum-of-sinusoids (SOS) generators are `sos_phase`, the rotation of their frequency set `sos_rotation`.
- Numeric inputs of any class are converted. Inputs with a default can be omitted or passed as `[]`.
- Text inputs are char arrays or string scalars.
- `flags`: a char array (one flag) or a cell array of char arrays; omitted, `[]` or `''` = the default list, `{}` = none.
- `use_kernel`: 0 = auto, 1 = GENERIC, 2 = AVX2, 3 = CUDA (only where the function names it); an error if the kernel is unavailable.
- Complex data is one complex array; Octave returns a complex result without imaginary parts as a real array.
- Unknown fields in the structs of arrayants, channels, rays and layouts are an error. A struct with the field `strict = false` keeps its own fields; they are ignored and not returned.
- Errors have the identifier `quadriga_lib:CPPerror`.
- Octave 8.4 or later is required.
