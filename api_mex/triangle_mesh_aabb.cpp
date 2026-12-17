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
# TRIANGLE_MESH_AABB
Calculate the axis-aligned bounding boxes of the sub-meshes of a mesh

- Each box is one row [x_min, x_max, y_min, y_max, z_min, z_max] in [m]. The row count can be padded to a multiple
  of `vec_size` for the AVX2 and CUDA kernels.

## Usage:
```
aabb = quadriga_lib.triangle_mesh_aabb( mesh, sub_mesh_ind, vec_size );
```

## Inputs:
- **`mesh`** — Triangle mesh; further columns are ignored; `[n_mesh, 9]`
- **`sub_mesh_ind`** — First row of each sub-mesh, 1-based (from [[triangle_mesh_segmentation]]); `[n_sub]`;
  default: `[]`, the whole mesh is one box
- **`vec_size`** — Rows are padded to a multiple of this (e.g. 8 for AVX2, 32 for CUDA); default: 1, no padding

## Outputs:
- **`aabb`** — Bounding boxes; `[n_sub, 6]` before padding

## See also:
- [[ray_triangle_intersect]] (takes the boxes as `aabb`)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 1 || nrhs > 3)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 1)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const arma::mat mesh = qd_mex_get_Mat<double>(prhs[0], false, "mesh");
    const arma::u32_vec sub_mesh_ind = (nrhs < 2) ? arma::u32_vec() : qd_mex_get_index_Col<unsigned>(prhs[1], "sub_mesh_ind"); // 1-based -> 0-based
    const arma::uword vec_size = (nrhs < 3) ? 1 : qd_mex_get_scalar<arma::uword>(prhs[2], "vec_size", 1);

    arma::mat aabb;

    CALL_QD(aabb = quadriga_lib::triangle_mesh_aabb<double>(mesh, sub_mesh_ind, vec_size));

    plhs[0] = qd_mex_copy2matlab(&aabb);
}
