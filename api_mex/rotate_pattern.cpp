// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_mex_types.hpp"

/*!SECTION
Antennas, transducers and patterns
SECTION!*/

/*!MD
# ROTATE_PATTERN
Rotate the patterns of an antenna array using Euler rotations

- Turns the patterns, the polarization and the element positions of an array, e.g. for a mechanical downtilt. The
  rotated pattern equals, at the grid points, what [[interpolate_pattern]] returns for the unrotated pattern with the
  same `orientation`
- Port weights, `center_freq` and `name` are kept

## Usage:
```
arrayant_out = quadriga_lib.rotate_pattern(arrayant_in, orientation, flags, i_element);
```

## Inputs:
- **`arrayant_in`** — Antenna array ([[arrayant]]), or 1xN struct array for a multi-frequency antenna array
- **`orientation`** — Orientation (bank, tilt, heading) in rad; a positive tilt turns the main beam down, as in 3GPP TR
  38.901; 3 elements
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default: none, which turns the pattern, the polarization and
  the element positions and, for a single pattern, adjusts the sampling grid of non-uniformly sampled patterns (this
  needs all elements: a subset in `i_element` then gives an error)
  - `'pattern'`: turn the pattern and the element positions, not the polarization; for scalar acoustic fields
    (pressure in the real part of `e_theta` only), to avoid spurious polarization effects
  - `'pol'`: turn the polarization only; the pattern, the grid and the element positions are kept
  - `'nogrid'`: keep the sampling grid; a struct array never adjusts it, so that all entries keep the same grid
  - `'pattern'` and `'pol'` together are the default
- **`i_element`** — Element indices to rotate, 1-based, no duplicates; `[n]`; default: all elements

## Output:
- **`arrayant_out`** — Rotated arrayant, in the form of `arrayant_in`

## See also:
- [[interpolate_pattern]] (evaluates a pattern for an orientation without changing it)
- [[calc_rotation_matrix]] (rotation matrix of the orientation)
- [[generate_antenna]] (electrical tilt through the port weights)
- [[join_arrays]] (joins arrays that are then rotated together)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 2 || nrhs > 4)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 1)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");
    if (!mxIsStruct(prhs[0]) || mxGetNumberOfElements(prhs[0]) == 0)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Input 'arrayant_in' must be an arrayant struct or struct array.");

    const arma::vec orientation = qd_mex_get_Col<double>(prhs[1], false, "orientation"); // 3 elements, checked by C++
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 3) ? nullptr : prhs[2], {}, "flags");

    // Element indices: 1-based MATLAB -> 0-based C++ (empty = all elements)
    const arma::uvec i_element = (nrhs < 4) ? arma::uvec() : qd_mex_get_index_Col(prhs[3], "i_element");

    if (mxGetNumberOfElements(prhs[0]) > 1) // Multi-frequency
    {
        auto ant_multi = qd_mex_struct2arrayant_multi(prhs[0], false, true, "arrayant_in"); // Validated by the C++ function
        CALL_QD(quadriga_lib::rotate_pattern(ant_multi, orientation, flags, i_element));
        plhs[0] = qd_mex_arrayant2struct_multi(ant_multi);
        qd_mex_copy_dims(plhs[0], prhs[0]);
        return;
    }

    auto ant = qd_mex_struct2arrayant(prhs[0], true, true, "arrayant_in"); // Errors name 'arrayant_in'
    CALL_QD(quadriga_lib::rotate_pattern(ant, orientation, flags, i_element));
    plhs[0] = qd_mex_arrayant2struct(ant);
}
