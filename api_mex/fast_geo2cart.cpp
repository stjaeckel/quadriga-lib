// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_math.hpp"
#include "qd_helpers_mex.hpp"

/*!SECTION
Math functions
SECTION!*/

/*!MD
# FAST_GEO2CART
Cartesian vectors from azimuth, elevation and length

- Converts azimuth, elevation and length into Cartesian vectors:
  $x = \text{len} \cos(\text{el}) \cos(\text{az})$, $y = \text{len} \cos(\text{el}) \sin(\text{az})$ and
  $z = \text{len} \sin(\text{el})$. It can also return the sines and cosines of the angles; they
  are computed only when requested.
- It is meant for many vectors: the AVX2 kernel computes sine and cosine in single precision.

## Usage:
```
[ x, y, z, sin_az, cos_az, sin_el, cos_el ] = quadriga_lib.fast_geo2cart( az, el, len, use_kernel );
```

## Inputs:
- **`az`** — Azimuth angles in [rad]; up to 4 dimensions
- **`el`** — Elevation angles in [rad]; size of `az`
- **`len`** — Vector lengths; size of `az`; default: `[]` (unit vectors)
- **`use_kernel`** — Compute kernel ([usage notes](mex_api.html#sec-general-usage-notes)): 0 = auto, 1 = GENERIC,
  2 = AVX2; default: 0

## Outputs:
- **`x`** — X-coordinates; size of `az`
- **`y`** — Y-coordinates; size of `az`
- **`z`** — Z-coordinates; size of `az`
- **`sin_az`** — sin(az); size of `az`
- **`cos_az`** — cos(az); size of `az`
- **`sin_el`** — sin(el); size of `az`
- **`cos_el`** — cos(el); size of `az`

## Notes:
- **Precision**: the AVX2 kernel computes sine and cosine in single precision (max. error about 1.3e-7 for angles up
  to 1e10; angles are reduced in double precision first) and rounds the length to single precision (relative error
  below 1e-6 for about 1e-38 to 3e38). The GENERIC kernel computes in the precision of the inputs.

## See also:
- [[fast_cart2geo]] (inverse conversion)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 2 || nrhs > 4)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");

    if (nlhs > 7)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    // Read inputs as flat column vectors (column-major order); len empty = unit length
    const arma::vec az = qd_mex_get_Col<double>(prhs[0], false, "az");
    const arma::vec el = qd_mex_get_Col<double>(prhs[1], false, "el");
    const arma::vec len = (nrhs < 3) ? arma::vec() : qd_mex_get_Col<double>(prhs[2], false, "len");
    const int use_kernel = (nrhs < 4) ? 0 : qd_mex_get_scalar<int>(prhs[3], "use_kernel", 0);

    if (!qd_mex_same_dims(prhs[1], prhs[0]))
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Input 'el' must have the same size as 'az'.");
    if (!len.empty() && !qd_mex_same_dims(prhs[2], prhs[0]))
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Input 'len' must have the same size as 'az'.");

    // Outputs in the size of az; C++ sizes x, y, z when they are not requested, sin / cos are computed only on request
    arma::vec out[7];
    for (int i = 0; i < std::max(nlhs, 1); ++i)
        plhs[i] = qd_mex_init_output_like(&out[i], prhs[0]);

    CALL_QD(quadriga_lib::fast_geo2cart<double>(az, el, out[0], out[1], out[2],
                                                (nlhs > 3) ? &out[3] : nullptr, (nlhs > 4) ? &out[4] : nullptr,
                                                (nlhs > 5) ? &out[5] : nullptr, (nlhs > 6) ? &out[6] : nullptr,
                                                len, use_kernel));
}
