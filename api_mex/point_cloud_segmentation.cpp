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
# POINT_CLOUD_SEGMENTATION
Sort a point cloud into spatial clusters (sub-clouds) for fast intersection tests

- The cloud is split at the middle of its bounding box, along the longest side where possible, again and again, until
  no sub-cloud has more than `target_size` points. A sub-cloud that cannot be split with at least 10 % of its points
  on each side stays larger.
- [[ray_point_intersect]] tests the bounding box of a sub-cloud first and skips all its points when a ray tube misses
  it.
- Each sub-cloud can be padded to a multiple of `vec_size` points; the padding points lie at the center of the
  sub-cloud. Padding only makes [[ray_point_intersect]] faster.

## Usage:
```
[ points_out, sub_cloud_ind, forward_ind, reverse_ind ] = ...
    quadriga_lib.point_cloud_segmentation( points, target_size, vec_size );
```

## Inputs:
- **`points`** — Points in [m]; `[n_points, 3]`
- **`target_size`** — Largest number of points per sub-cloud before padding; default: 1024
- **`vec_size`** — Points per sub-cloud are padded to a multiple of this (e.g. 8 for AVX2); default: 1, no padding

## Outputs:
- **`points_out`** — Points sorted by sub-cloud, with padding; `[n_points_out, 3]`
- **`sub_cloud_ind`** — First row of each sub-cloud in `points_out`, 1-based; uint32; `[n_sub, 1]`
- **`forward_ind`** — Row in `points` of each row of `points_out`, 1-based, 0 for padding; uint32;
  `[n_points_out, 1]`
- **`reverse_ind`** — Row in `points_out` of each row of `points`, 1-based; uint32; `[n_points, 1]`

## See also:
- [[point_cloud_aabb]] (bounding boxes of the sub-clouds)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 1 || nrhs > 3)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 4)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const arma::mat points = qd_mex_get_Mat<double>(prhs[0], false, "points");
    const arma::uword target_size = (nrhs < 2) ? 1024 : qd_mex_get_scalar<arma::uword>(prhs[1], "target_size", 1024);
    const arma::uword vec_size = (nrhs < 3) ? 1 : qd_mex_get_scalar<arma::uword>(prhs[2], "vec_size", 1);

    arma::mat points_out;
    arma::u32_vec sub_cloud_ind, forward_ind, reverse_ind;

    // nlhs guard, not .empty(): C++ sizes these outputs
    arma::u32_vec *p_forward_index = (nlhs > 2) ? &forward_ind : nullptr;
    arma::u32_vec *p_reverse_index = (nlhs > 3) ? &reverse_ind : nullptr;

    CALL_QD(quadriga_lib::point_cloud_segmentation<double>(points, points_out, sub_cloud_ind,
                                                           target_size, vec_size,
                                                           p_forward_index, p_reverse_index));

    // forward_ind is 1-based in C++ (0 = padding): no shift
    sub_cloud_ind += 1;
    if (p_reverse_index != nullptr)
        reverse_ind += 1;

    plhs[0] = qd_mex_copy2matlab(&points_out);
    if (nlhs > 1)
        plhs[1] = qd_mex_copy2matlab(&sub_cloud_ind);
    if (nlhs > 2)
        plhs[2] = qd_mex_copy2matlab(&forward_ind);
    if (nlhs > 3)
        plhs[3] = qd_mex_copy2matlab(&reverse_ind);
}
