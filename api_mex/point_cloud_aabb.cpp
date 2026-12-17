// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex.hpp"

/*!SECTION
Site-specific simulation tools
SECTION!*/

/*!MD
# POINT_CLOUD_AABB
Calculate the axis-aligned bounding boxes of the sub-clouds of a point cloud

- Each box is one row [x_min, x_max, y_min, y_max, z_min, z_max] in [m]. The row count can be padded with rows of
  zeros to a multiple of `vec_size`.

## Usage:
```
aabb = quadriga_lib.point_cloud_aabb( points, sub_cloud_ind, vec_size );
```

## Inputs:
- **`points`** — Points in [m]; `[n_points, 3]`
- **`sub_cloud_ind`** — First row of each sub-cloud, 1-based (from [[point_cloud_segmentation]]); `[n_sub]`;
  default: `[]`, the whole cloud is one box
- **`vec_size`** — Rows are padded to a multiple of this; default: 1, no padding

## Outputs:
- **`aabb`** — Bounding boxes; `[n_sub, 6]` before padding

## See also:
- [[point_cloud_segmentation]] (makes the sub-clouds)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 1 || nrhs > 3)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 1)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const arma::mat points = qd_mex_get_Mat<double>(prhs[0], false, "points");
    const arma::u32_vec sub_cloud_ind = (nrhs < 2) ? arma::u32_vec() : qd_mex_get_index_Col<unsigned>(prhs[1], "sub_cloud_ind"); // 1-based -> 0-based
    const arma::uword vec_size = (nrhs < 3) ? 1 : qd_mex_get_scalar<arma::uword>(prhs[2], "vec_size", 1);

    arma::mat aabb;

    CALL_QD(aabb = quadriga_lib::point_cloud_aabb<double>(points, sub_cloud_ind, vec_size));

    plhs[0] = qd_mex_copy2matlab(&aabb);
}
