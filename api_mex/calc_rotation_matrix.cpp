// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex_types.hpp"

/*!SECTION
Math functions
SECTION!*/

/*!MD
# CALC_ROTATION_MATRIX
Calculate rotation matrices from Euler angles

- Computes 3×3 rotation matrices from Euler angles (bank, tilt, heading) in column-major order (9 elements
  per orientation)
- R = Rz(heading)·Ry(tilt)·Rx(bank), right-handed; (bank, tilt, heading) are the angles (γ, β, α) of 3GPP TR 38.901
  (slant, downtilt, bearing there). A positive heading turns the x-axis (boresight) toward y, a positive tilt turns it
  down (the aviation pitch is -tilt), a positive bank turns the y-axis toward z
- Single-precision input is cast to double; output is always double

## Usage:
```
rotation = quadriga_lib.calc_rotation_matrix( orientation, flags );
```

## Inputs:
- **`orientation`** — Euler angles (bank, tilt, heading); `[3, n_row, n_col]` or `[3, n_mat]` or `[3]`
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'transpose'`: return the transpose of the rotation matrix

## Output:
- **`rotation`** — Rotation matrices in column-major order; `[9, n_row, n_col]` or `[9, n_mat]` or `[9, 1]`
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 1 || nrhs > 2)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 1)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    qd_mex_check_input(prhs[0], "orientation", 3); // A 4th dimension would be folded into the 3rd
    const arma::cube orientation = qd_mex_get_Cube<double>(prhs[0], false, "orientation");
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 2) ? nullptr : prhs[1], {}, "flags");

    arma::cube rotation;
    CALL_QD(quadriga_lib::calc_rotation_matrix<double>(orientation, rotation, flags));

    plhs[0] = qd_mex_copy2matlab(&rotation);
}