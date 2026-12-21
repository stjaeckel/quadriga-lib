// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_tools.hpp"
#include "qd_helpers_mex.hpp"

/*!SECTION
Site-specific simulation tools
SECTION!*/

/*!MD
# RAY_TRIANGLE_INTERSECT
Find where rays hit a triangle mesh

- For each ray from `orig` to `dest`, returns the number of faces it crosses and the first two hits (FBS and SBS)
  with their face indices. The hit test is the Möller–Trumbore algorithm; edges and corners count as hits.
- With sub-meshes, a ray skips all faces of a sub-mesh whose bounding box it misses.

## Usage:
```
[ fbs, sbs, n_interact, fbs_ind, sbs_ind ] = quadriga_lib.ray_triangle_intersect( ...
    orig, dest, mesh, sub_mesh_ind, aabb, use_kernel, gpu_id );
```

## Inputs:
- **`orig`** — Ray origins in m; `[n_ray, 3]`
- **`dest`** — Ray destinations in m; `[n_ray, 3]`
- **`mesh`** — Triangle mesh; further columns are ignored; `[n_mesh, 9]`
- **`sub_mesh_ind`** — First row of each sub-mesh, 1-based (from [[triangle_mesh_segmentation]]); `[n_sub]`;
  default: `[]`, no sub-meshes
- **`aabb`** — Bounding boxes of the sub-meshes (from [[triangle_mesh_aabb]]); `[n_sub, 6]`; default: `[]`, computed
  here
- **`use_kernel`** — Kernel ([usage notes](mex_api.html#sec-general-usage-notes)); 0 selects CUDA for large problems
  (`n_mesh` ≥ 1e4 and `n_ray·n_mesh` ≥ 2e9) if available, else AVX2, else the generic code; CUDA takes at most 65535
  sub-meshes; default: 0
- **`gpu_id`** — CUDA device; default: 0

## Outputs:
- **`fbs`** — First hit in m; `[n_ray, 3]`
- **`sbs`** — Second hit in m; `[n_ray, 3]`
- **`n_interact`** — Number of faces between `orig` and `dest`; uint32; `[n_ray, 1]`
- **`fbs_ind`** — Face of the first hit, 1-based, 0 = no hit (used by [[ray_mesh_interact]]); uint32; `[n_ray, 1]`
- **`sbs_ind`** — Face of the second hit, 1-based, 0 = none (used by [[ray_mesh_interact]]); uint32; `[n_ray, 1]`

## Notes:
- **Precision**: the AVX2 and CUDA kernels compute in single precision, the generic code in the precision of the
  input. With `double` input, the AVX2 kernel forms the vectors between ray origins, corners and boxes in `double`
  first, so its accuracy depends on the size of the scene, not on its distance from the coordinate origin (e.g. UTM
  coordinates); the CUDA kernel rounds the coordinates themselves.
- **Equal distances**: hits at the same distance, e.g. on a shared edge, come in the order of the face index.

## See also:
- [[ray_point_intersect]] (hits of ray tubes with points)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 3 || nrhs > 7)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");

    if (nlhs > 5)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    arma::mat orig = qd_mex_get_Mat<double>(prhs[0], false, "orig");
    arma::mat dest = qd_mex_get_Mat<double>(prhs[1], false, "dest");
    arma::mat mesh = qd_mex_get_Mat<double>(prhs[2], false, "mesh");

    arma::u32_vec sub_mesh_ind = (nrhs < 4) ? arma::u32_vec() : qd_mex_get_index_Col<unsigned>(prhs[3], "sub_mesh_ind"); // 1-based -> 0-based
    arma::mat aabb = (nrhs < 5) ? arma::mat() : qd_mex_get_Mat<double>(prhs[4], false, "aabb");
    int use_kernel = (nrhs < 6) ? 0 : qd_mex_get_scalar<int>(prhs[5], "use_kernel", 0);
    int gpu_id = (nrhs < 7) ? 0 : qd_mex_get_scalar<int>(prhs[6], "gpu_id", 0);

    arma::uword n_rays = orig.n_rows;

    arma::mat fbs, sbs;
    arma::u32_vec n_interact, fbs_ind, sbs_ind;

    plhs[0] = qd_mex_init_output(&fbs, n_rays, 3);

    if (nlhs > 1)
        plhs[1] = qd_mex_init_output(&sbs, n_rays, 3);

    if (nlhs > 2)
        plhs[2] = qd_mex_init_output(&n_interact, n_rays);

    if (nlhs > 3)
        plhs[3] = qd_mex_init_output(&fbs_ind, n_rays);

    if (nlhs > 4)
        plhs[4] = qd_mex_init_output(&sbs_ind, n_rays);

    arma::mat *p_fbs = fbs.empty() ? nullptr : &fbs;
    arma::mat *p_sbs = sbs.empty() ? nullptr : &sbs;
    arma::u32_vec *p_no_interact = n_interact.empty() ? nullptr : &n_interact;
    arma::u32_vec *p_fbs_ind = fbs_ind.empty() ? nullptr : &fbs_ind;
    arma::u32_vec *p_sbs_ind = sbs_ind.empty() ? nullptr : &sbs_ind;

    CALL_QD(quadriga_lib::ray_triangle_intersect<double>(orig, dest, mesh, p_fbs, p_sbs,
                                                         p_no_interact, p_fbs_ind, p_sbs_ind,
                                                         sub_mesh_ind, aabb, use_kernel, gpu_id));
}
