+++
title = "C++ API"
description = "C++ API reference for Quadriga-Lib: antenna arrays, channel generation and processing, the 3GPP stochastic model, network layouts and site-specific simulation tools."
lead = "The functions and classes of the C++ library, version {{ version }}, by topic. Each section starts with an overview and its terms."
+++

- Include `quadriga_lib.hpp`; all functions and classes are in the namespace `quadriga_lib`.
- Shapes: `[rows, cols, slices]`, column-major (`arma::Cube`, `arma::Mat`, `arma::Col`); `[n]` is a vector.
- Units: SI, angles in rad, powers and gains linear; other units are named in a suffix, e.g. `threshold_dB`, `quantize_deg`.
- Phases: `phase` alone is the phase of a coefficient, path or ray; the random phases of the sinusoids of sum-of-sinusoids (SOS) generators are `sos_phase`, the rotation of their frequency set `sos_rotation`.
- Indices are 0-based unless the argument says 1-based.
- Coordinates: right-handed Cartesian in m. Azimuth in $[-\pi, \pi]$ is counted from +x toward +y, elevation in $[-\pi/2, \pi/2]$ from the x-y plane, with $\pi/2$ at the zenith. Positions are columns `[3, n]`, except in the SOS functions and the mesh, point and ray functions of the site-specific tools, which take rows `[n, 3]`. An orientation is (bank, tilt, heading) in rad, the angles (γ, β, α) of 3GPP TR 38.901; a positive tilt points down ([[calc_rotation_matrix]]).
- Speed of light = 299792458.0 m/s, speed of sound = 343.0 m/s.
- `dtype` is `float` or `double`, deduced from the data arguments, else `double`.
- Optional inputs default to empty (`{}` = not given); optional outputs are pointers (`nullptr` = not computed). Outputs are resized as needed and must not share memory with an input unless the function says so.
- Inputs typed by hand (lists, tuples, positions, flags) take a single value, a brace list or an Armadillo object ([Input types](cpp_api.html#input_types)).
- `flags`: names of options; omitted = the default list of the function, a given list replaces it, `{}` = none.
- NaN and Inf throw unless the input says otherwise.
- Invalid inputs throw `std::invalid_argument`, problems with a file `std::runtime_error`.
- `use_kernel`: 0 = auto, 1 = GENERIC, 2 = AVX2, 3 = CUDA (only where the function names it); throws if the kernel is unavailable.
- Large loops run in parallel with OpenMP; call such functions from serial code or an active parallel region, not from a region that runs on one thread.
