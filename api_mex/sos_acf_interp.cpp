// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex.hpp"

/*!SECTION
Sum-of-sinusoids random fields
SECTION!*/

/*!MD
# SOS_ACF_INTERP
Target ACF at given distances

- Interpolates a target ACF linearly at the given distances. Beyond the last distance of the target ACF, the result is
  the last value of the table.

## Usage:
```
acf_out = quadriga_lib.sos_acf_interp( acf, dist, dist_out );
```

## Inputs:
- **`acf`** — Target ACF at the distances `dist` (e.g. from [[sos_preset]]); at least 2 elements; `[n_acf]`
- **`dist`** — Distances of the target ACF in [m]; must start at 0, increase strictly and be finite; `[n_acf]`
- **`dist_out`** — Distances in [m] at which the ACF is wanted; must be >= 0; `[n_out]`

## Output:
- **`acf_out`** — ACF at the distances `dist_out`; `[n_out, 1]`

## See also:
- [[sos_preset]] (target ACFs of the predefined models)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs != 3)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 1)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const arma::vec acf = qd_mex_get_Col<double>(prhs[0], false, "acf");
    const arma::vec dist = qd_mex_get_Col<double>(prhs[1], false, "dist");
    const arma::vec dist_out = qd_mex_get_Col<double>(prhs[2], false, "dist_out");

    arma::vec val;
    CALL_QD(val = quadriga_lib::sos_acf_interp<double>(acf, dist, dist_out));
    plhs[0] = qd_mex_copy2matlab(&val);
}
