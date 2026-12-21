// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex_types.hpp"

/*!SECTION
Site-specific simulation tools
SECTION!*/

/*!MD
# WRITE_PNG
Write a matrix as a color-coded PNG image

- Each element becomes one pixel, with row 1 at the top. The values between `min_val` and `max_val` are mapped
  linearly to the 256 colors of a colormap; values outside are clipped.

## Usage:
```
quadriga_lib.write_png( fn, data, flags, colormap, min_val, max_val );
```

## Inputs:
- **`fn`** — Path of the PNG file
- **`data`** — Values, one per pixel; `[height, width]`
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'log'`: maps `10·log10(data)`; values ≤ 0 get the first color, and `min_val` and `max_val` are in dB
- **`colormap`** — Name of the map: `'jet'`, `'parula'`, `'winter'`, `'hot'`, `'turbo'`, `'copper'`, `'spring'`,
  `'cool'`, `'gray'`, `'autumn'` or `'summer'`; default: `'jet'`
- **`min_val`** — Value of the first color; NaN: the smallest finite value; default: NaN
- **`max_val`** — Value of the last color; NaN: the largest finite value; default: NaN

## Notes:
- **NaN and Inf**: NaN gets the first color, +Inf the last and -Inf the first.
- **Empty range**: when the largest value is not above the smallest, e.g. for constant data, all pixels get the first
  color.
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    (void)plhs; // No outputs

    if (nrhs < 2 || nrhs > 6)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 0)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const std::string fn = qd_mex_get_string(prhs[0], "", "fn");
    const arma::mat data = qd_mex_get_Mat<double>(prhs[1], false, "data");
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 3) ? nullptr : prhs[2], {}, "flags");
    const std::string colormap = (nrhs < 4) ? std::string("jet") : qd_mex_get_string(prhs[3], "jet", "colormap");
    const double min_val = (nrhs < 5) ? NAN : qd_mex_get_scalar<double>(prhs[4], "min_val", NAN);
    const double max_val = (nrhs < 6) ? NAN : qd_mex_get_scalar<double>(prhs[5], "max_val", NAN);

    CALL_QD(quadriga_lib::write_png<double>(fn, data, flags, colormap, min_val, max_val));
}
