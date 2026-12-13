// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex_types.hpp"

/*!SECTION
Network layouts and mobility
SECTION!*/

/*!MD
# EVAL_ANTENNAS
Generate the antennas of a layout from their descriptions

- Generates the arrays `antenna` of a layout from its antenna descriptions `antenna_args`, for the entries that are
  not evaluated yet, e.g. after [[layout_csv_read]] or [[set_antenna]] with `'noeval'`.
- With `center_freq`, it sets new simulation frequencies and generates all antennas for them.

## Usage:
```
layout_out = quadriga_lib.eval_antennas( layout_in, center_freq );
```

## Inputs:
- **`layout_in`** — Layout, see [[layout]]
- **`center_freq`** — Simulation frequencies in [Hz], strictly ascending; replaces `layout_in.center_freq` and
  regenerates all antennas; `[]` = keep `layout_in.center_freq`; `[n_freq]`; default: `[]`

## Outputs:
- **`layout_out`** — The layout with evaluated `antenna`

## Notes:
- **Evaluation**: each antenna is generated at the frequency of each band; see Evaluation in [[layout]].
- This is the member function `eval_antennas` of the C++ layout class; its in/out argument `layout` is split into
  `layout_in` / `layout_out`.

## See also:
- [[layout_csv_read]] (reads a layout, optionally with evaluated antennas)
- [[set_antenna]] (sets the antennas of nodes)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 1 || nrhs > 2)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 1)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    quadriga_lib::layout layout = qd_mex_struct2layout(prhs[0], true, "layout_in");
    const arma::vec center_freq = (nrhs < 2) ? arma::vec() : qd_mex_get_Col<double>(prhs[1], false, "center_freq");

    CALL_QD(layout.eval_antennas(center_freq));

    plhs[0] = qd_mex_layout2struct(layout);
}
