// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex.hpp"

/*!SECTION
Site-specific simulation tools
SECTION!*/

/*!MD
# RAY_POINT_INTERSECT
Find the points that lie inside ray tubes

- Each ray tube starts at its origin with the triangle `trivec` and widens along the three corner rays `tridir`. For
  each point, the function returns the tubes that contain it, e.g. to find which receivers a ray tube reaches.
- With sub-clouds, a tube skips all points of a sub-cloud whose bounding box it misses.

## Usage:
```
[ hit_count, ray_ind ] = quadriga_lib.ray_point_intersect( points, orig, trivec, tridir, ...
    sub_cloud_ind, use_kernel, gpu_id );
```

## Inputs:
- **`points`** — Points in m; `[n_points, 3]`
- **`orig`** — Ray origins in m; `[n_ray, 3]`
- **`trivec`** — Corners of the wavefront relative to the origin, [x1, y1, z1, ..., z3] in m; `[n_ray, 9]`
- **`tridir`** — Directions of the three corner rays, Cartesian, need not be normalized; `[n_ray, 9]`
- **`sub_cloud_ind`** — First row of each sub-cloud, 1-based (from [[point_cloud_segmentation]]); `[n_sub]`;
  default: `[]`, no sub-clouds
- **`use_kernel`** — Kernel ([usage notes](mex_api.html#sec-general-usage-notes)); 0 selects CUDA for large problems
  (`n_points` ≥ 1e4 and `n_points·n_ray` ≥ 1e8) if available, else AVX2, else the generic code; CUDA takes at most 65535
  sub-clouds; default: 0
- **`gpu_id`** — CUDA device; default: 0

## Outputs:
- **`hit_count`** — Number of rays that contain each point; uint32; `[n_points, 1]`
- **`ray_ind`** — Rays that contain each point, 1-based, one column per point, filled up with 0; uint32;
  `[max_hits, n_points]` with `max_hits` the largest `hit_count`

## Notes:
- **Precision**: the computation is in single precision. With `double` input, coordinates are taken relative to the
  median of the points first, so the accuracy depends on the size of the scene, not on its distance from the
  coordinate origin.

## See also:
- [[icosphere]] (makes ray tubes)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 4 || nrhs > 7)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 2)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const arma::mat orig = qd_mex_get_Mat<double>(prhs[1], false, "orig");
    const arma::mat trivec = qd_mex_get_Mat<double>(prhs[2], false, "trivec");
    const arma::mat tridir = qd_mex_get_Mat<double>(prhs[3], false, "tridir");
    const arma::mat points = qd_mex_get_Mat<double>(prhs[0], false, "points");
    const arma::u32_vec sub_cloud_ind = (nrhs < 5) ? arma::u32_vec() : qd_mex_get_index_Col<unsigned>(prhs[4], "sub_cloud_ind"); // 1-based -> 0-based
    const int use_kernel = (nrhs < 6) ? 0 : qd_mex_get_scalar<int>(prhs[5], "use_kernel", 0);
    const int gpu_id = (nrhs < 7) ? 0 : qd_mex_get_scalar<int>(prhs[6], "gpu_id", 0);

    // hit_count output: size known (n_points), MATLAB-owned memory
    arma::u32_vec hit_count;
    plhs[0] = qd_mex_init_output(&hit_count, points.n_rows);

    arma::u32_vec *p_hit_count = hit_count.empty() ? nullptr : &hit_count;

    // ray_ind is assembled from the flat CSR list returned by the library: 'hit_ind'
    // holds the ray indices grouped by point, 'hit_offset' marks the start of each
    // point's block. Both are sized by the C++ call, so the (nlhs > 1) guard is used.
    std::vector<unsigned> hit_ind;
    arma::u32_vec hit_offset;
    std::vector<unsigned> *p_hit_index = (nlhs > 1) ? &hit_ind : nullptr;
    arma::u32_vec *p_hit_offset = (nlhs > 1) ? &hit_offset : nullptr;

    CALL_QD(quadriga_lib::ray_point_intersect<double>(points, orig, trivec, tridir,
                                                      p_hit_index, p_hit_offset, p_hit_count, nullptr,
                                                      sub_cloud_ind, use_kernel, gpu_id));

    // Transpose the CSR list into the [max_hits, n_points] MATLAB array; mxCreateNumericMatrix zero-fills it, so 0 marks
    // "no ray", and the 1-based shift is folded into the write
    if (nlhs > 1)
    {
        const arma::uword n_points = points.n_rows;
        const unsigned *p_off = hit_offset.memptr();

        // The longest per-point list determines the number of rows
        arma::uword max_hits = 0;
        for (arma::uword i_point = 0; i_point < n_points; ++i_point)
        {
            arma::uword n_local = (arma::uword)(p_off[i_point + 1] - p_off[i_point]);
            max_hits = (n_local > max_hits) ? n_local : max_hits;
        }

        arma::u32_mat ray_ind;
        plhs[1] = qd_mex_init_output(&ray_ind, max_hits, n_points);

        if (max_hits != 0)
        {
            const unsigned *p_idx = hit_ind.data();
            unsigned *p_ray_ind = ray_ind.memptr();

            for (arma::uword i_point = 0; i_point < n_points; ++i_point)
            {
                const unsigned first = p_off[i_point], last = p_off[i_point + 1];
                unsigned *p_col = p_ray_ind + i_point * max_hits;

                for (unsigned k = first; k < last; ++k)
                    p_col[k - first] = p_idx[k] + 1u;
            }
        }
    }
}
