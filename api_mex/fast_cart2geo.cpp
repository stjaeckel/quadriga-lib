// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex.hpp"

/*!SECTION
Math functions
SECTION!*/

/*!MD
# FAST_CART2GEO
Azimuth, elevation and length of Cartesian vectors

- Converts Cartesian vectors into azimuth, elevation and length: $\text{len} = \sqrt{x^2 + y^2 + z^2}$,
  $\text{az} = \operatorname{atan2}(y, x)$ and $\text{el} = \operatorname{asin}(z / \text{len})$. The vectors may have
  any length.
- It is meant for many vectors: the AVX2 kernel computes the angles in single precision.

## Usage:
```
[ az, el, len ] = quadriga_lib.fast_cart2geo( x, y, z, use_kernel );
```

## Inputs:
- **`x`** — X-coordinates; up to 4 dimensions
- **`y`** — Y-coordinates; size of `x`
- **`z`** — Z-coordinates; size of `x`
- **`use_kernel`** — Compute kernel ([usage notes](mex_api.html#sec-general-usage-notes)): 0 = auto, 1 = GENERIC,
  2 = AVX2; default: 0

## Outputs:
- **`az`** — Azimuth angles in [rad]; size of `x`
- **`el`** — Elevation angles in [rad]; size of `x`
- **`len`** — Vector lengths; size of `x`

## Notes:
- **Special values**: $z / \text{len}$ is clamped to [-1, 1] against rounding; a zero vector gives el = 0. Special
  values of az as in MATLAB `atan2` (e.g. `atan2(0, -0) = pi`); NaN gives NaN in the outputs that depend on it.
- **Precision**: the AVX2 kernel computes the angles in single precision, the length and $z / \text{len}$ in double
  precision for double input, so very short or very long vectors keep their direction. The GENERIC kernel computes in
  the precision of the inputs.

## See also:
- [[fast_geo2cart]] (inverse conversion)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 3 || nrhs > 4)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");

    if (nlhs > 3)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    // Read inputs as flat column vectors (column-major order)
    const arma::vec x = qd_mex_get_Col<double>(prhs[0], false, "x");
    const arma::vec y = qd_mex_get_Col<double>(prhs[1], false, "y");
    const arma::vec z = qd_mex_get_Col<double>(prhs[2], false, "z");
    const int use_kernel = (nrhs < 4) ? 0 : qd_mex_get_scalar<int>(prhs[3], "use_kernel", 0);

    if (!qd_mex_same_dims(prhs[1], prhs[0]))
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Input 'y' must have the same size as 'x'.");
    if (!qd_mex_same_dims(prhs[2], prhs[0]))
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Input 'z' must have the same size as 'x'.");

    // Outputs in the size of x
    arma::vec az, el, len;
    plhs[0] = qd_mex_init_output_like(&az, prhs[0]);
    if (nlhs > 1)
        plhs[1] = qd_mex_init_output_like(&el, prhs[0]);
    if (nlhs > 2)
        plhs[2] = qd_mex_init_output_like(&len, prhs[0]);

    // Call library function; it sizes el when it is not an output
    CALL_QD(quadriga_lib::fast_cart2geo(x, y, z, az, el, (nlhs > 2) ? &len : nullptr, use_kernel));
}
