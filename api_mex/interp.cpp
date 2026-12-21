// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_math.hpp"
#include "qd_helpers_mex.hpp"

/*!SECTION
Math functions
SECTION!*/

/*!MD
# INTERP
Linear interpolation (1D or 2D) of several data sets

- Interpolates data given on a grid at other points: bilinear in 2D, linear in 1D. Several data sets on the same grid
  take one call.

## Usage:
```
output = quadriga_lib.interp( x, y, input, x_new, y_new );    % 2D case

output = quadriga_lib.interp( x, [], input, x_new );           % 1D case
```

## Inputs:
- **`x`** — Sample points of `input` along x; `[nx]`
- **`y`** — Sample points of `input` along y; `[ny]`; `[]` for 1D
- **`input`** — Data, one slice per data set; 2D: `[ny, nx, n_sets]`; 1D: `[1, nx, n_sets]`
- **`x_new`** — Output sample points along x; `[nx_new]`
- **`y_new`** — Output sample points along y, required in 2D; `[ny_new]`; empty or omitted in 1D

## Output:
- **`output`** — Interpolated data; class of `x` (single or double, the other inputs are cast to it);
  2D: `[ny_new, nx_new, n_sets]`; 1D: `[1, nx_new, n_sets]`

## Notes:
- **Outside the grid**, the nearest end value is used (constant extrapolation); NaN in the new sample points gives
  NaN.
- **Grids**: the sample points must be finite; they need not be sorted, and repeated values are allowed.
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 4 || nrhs > 5)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");

    if (nlhs > 1)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    bool twoD = mxGetNumberOfElements(prhs[1]) != 0;
    if (twoD && nrhs < 5)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Input 'y_new' is required when 'y' is given (2D case).");
    if (!twoD && nrhs > 4 && mxGetNumberOfElements(prhs[4]) != 0)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Input 'y_new' must be empty when 'y' is empty (1D case).");

    if (mxIsSingle(prhs[0]))
    {
        const arma::fvec x = qd_mex_get_Col<float>(prhs[0], false, "x");
        const arma::fvec y = twoD ? qd_mex_get_Col<float>(prhs[1], false, "y") : arma::fvec(1);
        const arma::fcube input = qd_mex_get_Cube<float>(prhs[2], false, "input");
        const arma::fvec x_new = qd_mex_get_Col<float>(prhs[3], false, "x_new");
        const arma::fvec y_new = (nrhs > 4 && twoD) ? qd_mex_get_Col<float>(prhs[4], false, "y_new") : arma::fvec(1);

        arma::fcube output;
        plhs[0] = qd_mex_init_output(&output, y_new.n_elem, x_new.n_elem, input.n_slices);

        CALL_QD(quadriga_lib::interp_2D(x, y, input, x_new, y_new, output));
    }
    else
    {
        const arma::vec x = qd_mex_get_Col<double>(prhs[0], false, "x");
        const arma::vec y = twoD ? qd_mex_get_Col<double>(prhs[1], false, "y") : arma::vec(1);
        const arma::cube input = qd_mex_get_Cube<double>(prhs[2], false, "input");
        const arma::vec x_new = qd_mex_get_Col<double>(prhs[3], false, "x_new");
        const arma::vec y_new = (nrhs > 4 && twoD) ? qd_mex_get_Col<double>(prhs[4], false, "y_new") : arma::vec(1);

        arma::cube output;
        plhs[0] = qd_mex_init_output(&output, y_new.n_elem, x_new.n_elem, input.n_slices);

        CALL_QD(quadriga_lib::interp_2D(x, y, input, x_new, y_new, output));
    }
}
