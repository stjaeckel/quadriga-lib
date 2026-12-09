// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex_types.hpp"

/*!SECTION
Site-specific simulation tools
SECTION!*/

/*!MD
# WRITE_PNG
Write a data matrix to a color-coded PNG file

- Values are clipped to `[min_val, max_val]` before colormap mapping; auto-detected from data if `NaN`
- The auto-detected range ignores `NaN` and `Inf`; `Inf` and `-Inf` values get the last and first colour
- `NaN` values get the first colour of the map
- A degenerate range (`max <= min` after auto-detection, e.g. constant or single-value data, all-`NaN` data, or log
  input without a positive value) maps every value to the first colour
- Raises an error for empty `data`, an infinite `min_val` or `max_val`, and for `min_val > max_val` (both given)
- Uses [LodePNG](https://github.com/lvandeve/lodepng) for PNG encoding

## Usage:
```
quadriga_lib.write_png( fn, data, colormap, min_val, max_val, flags );
```

## Inputs:
- **`fn`** — Output `.png` file path; string
- **`data`** — Input data matrix; `[n_rows, n_cols]`
- **`colormap`** — Colormap name; supported: jet, parula, winter, hot, turbo, copper, spring, cool, gray, autumn, summer; default: jet
- **`min_val`** — Lower clipping bound; NaN: data minimum; default: `NaN`
- **`max_val`** — Upper clipping bound; NaN: data maximum; default: `NaN`
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'log'`: apply `10*log10(data)` before mapping; non-positive values map to the minimum color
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
    const std::string colormap = (nrhs < 3) ? std::string("jet") : qd_mex_get_string(prhs[2], "jet", "colormap");
    const double min_val = (nrhs < 4) ? NAN : qd_mex_get_scalar<double>(prhs[3], "min_val", NAN);
    const double max_val = (nrhs < 5) ? NAN : qd_mex_get_scalar<double>(prhs[4], "max_val", NAN);
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 6) ? nullptr : prhs[5], {}, "flags");

    CALL_QD(quadriga_lib::write_png<double>(fn, data, colormap, min_val, max_val, flags));
}
