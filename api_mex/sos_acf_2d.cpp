// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex.hpp"

/*!SECTION
Sum-of-sinusoids random fields
SECTION!*/

/*!MD
# SOS_ACF_2D
Target ACF on a 2-D grid

- Evaluates a rotationally symmetric target ACF on a square grid by linear interpolation at the radial distance.
  Beyond the last distance $D_\mathrm{max}$ of the target ACF, the value is 0.
- The grid axis runs from $-2 D_\mathrm{max}$ to $2 D_\mathrm{max}$ with the spacing of `dist`. It has
  `n_grid = 4·n_acf - 3` points, and its center is element `2·n_acf - 1`.
- The result is the reference for [[sos_acf_approx]].

## Usage:
```
[ acf_2d, dist_2d ] = quadriga_lib.sos_acf_2d( acf, dist );
```

## Inputs:
- **`acf`** — Target ACF at the distances `dist` (e.g. from [[sos_preset]]); at least 2 elements; `[n_acf]`
- **`dist`** — Distances of the target ACF in m; must start at 0 and be equally spaced; `[n_acf]`

## Outputs:
- **`acf_2d`** — Target ACF on the grid; `[n_grid, n_grid]`
- **`dist_2d`** — Grid axis in m; `[n_grid, 1]`

## See also:
- [[sos_acf_approx]] (ACF of the sinusoids on the same grid)
- [[sos_calc_mse]] (mean squared error between the two)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs != 2)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 2)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const arma::vec acf = qd_mex_get_Col<double>(prhs[0], false, "acf");
    const arma::vec dist = qd_mex_get_Col<double>(prhs[1], false, "dist");

    // Output allocation of the optional output (a table with fewer than 2 samples is left to the library to reject)
    const arma::uword n_grid = (acf.n_elem < 2) ? 0 : 4 * acf.n_elem - 3;
    arma::mat acf_2d;
    arma::vec dist_2d;
    if (nlhs > 1 && n_grid != 0)
        plhs[1] = qd_mex_init_output(&dist_2d, n_grid);

    arma::vec *p_dist_2d = dist_2d.empty() ? nullptr : &dist_2d;

    CALL_QD(acf_2d = quadriga_lib::sos_acf_2d<double>(acf, dist, p_dist_2d));
    plhs[0] = qd_mex_copy2matlab(&acf_2d);
}
