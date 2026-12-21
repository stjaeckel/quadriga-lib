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
# TRIANGLE_MESH_SEGMENTATION
Sort the faces of a mesh into spatial clusters (sub-meshes) for fast intersection tests

- The mesh is split at the middle of its bounding box, along the longest side where possible, again and again, until
  no sub-mesh has more than `target_size` faces. A sub-mesh that cannot be split with at least 10 % of its faces on
  each side stays larger.
- The intersection functions test the bounding box of a sub-mesh first and skip all its faces when a ray misses it.
- Each sub-mesh can be padded to a multiple of `vec_size` faces for the AVX2 and CUDA kernels; the padding faces have
  zero size, lie at the center of the sub-mesh and have material index 0.

## Usage:
```
[ mesh_out, sub_mesh_ind, mesh_ind, mtl_ind_out ] = ...
    quadriga_lib.triangle_mesh_segmentation( mesh, target_size, vec_size, mtl_ind );
```

## Inputs:
- **`mesh`** — Triangle mesh; `[n_mesh, 9]`
- **`target_size`** — Largest number of faces per sub-mesh; about `sqrt(n_mesh)` is usually fastest; default: 1024
- **`vec_size`** — Faces per sub-mesh are padded to a multiple of this (e.g. 8 for AVX2, 32 for CUDA); default: 1, no
  padding
- **`mtl_ind`** — Material index of each face (e.g. the `csv_ind` output of [[obj_read]]); `[n_mesh]`;
  default: `[]`

## Outputs:
- **`mesh_out`** — Faces sorted by sub-mesh, with padding; `[n_mesh_out, 9]`
- **`sub_mesh_ind`** — First row of each sub-mesh in `mesh_out`, 1-based; uint32; `[n_sub, 1]`
- **`mesh_ind`** — Row in `mesh` of each row of `mesh_out`, 1-based, 0 for padding; uint32; `[n_mesh_out, 1]`
- **`mtl_ind_out`** — Material index of each row of `mesh_out`; empty when `mtl_ind` is empty; uint64;
  `[n_mesh_out, 1]`

## See also:
- [[triangle_mesh_aabb]] (bounding boxes of the sub-meshes)
- [[ray_triangle_intersect]], [[calc_diffraction_gain]] (take `mesh_out` and `sub_mesh_ind`)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 1 || nrhs > 4)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 4)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const arma::mat mesh = qd_mex_get_Mat<double>(prhs[0], false, "mesh");
    const arma::uword target_size = (nrhs < 2) ? 1024 : qd_mex_get_scalar<arma::uword>(prhs[1], "target_size", 1024);
    const arma::uword vec_size = (nrhs < 3) ? 1 : qd_mex_get_scalar<arma::uword>(prhs[2], "vec_size", 1);

    // Material index: 1-based in C++ as well (0 = no material), no shift intended
    const arma::uvec mtl_ind = (nrhs < 4) ? arma::uvec() : qd_mex_get_Col<arma::uword>(prhs[3], false, "mtl_ind");

    arma::mat mesh_out;
    arma::u32_vec sub_mesh_ind;
    arma::uvec mtl_indR;
    arma::u32_vec mesh_ind;

    arma::uvec *p_mtl_indR = (nlhs > 3) ? &mtl_indR : nullptr;
    arma::u32_vec *p_mesh_index = (nlhs > 2) ? &mesh_ind : nullptr;

    CALL_QD(quadriga_lib::triangle_mesh_segmentation<double>(mesh, mesh_out, sub_mesh_ind,
                                                             target_size, vec_size, mtl_ind, p_mtl_indR, p_mesh_index));

    // mesh_ind (0 = padding) and mtl_indR (0 = no material) are 1-based in C++: no shift
    sub_mesh_ind += 1;

    plhs[0] = qd_mex_copy2matlab(&mesh_out);
    if (nlhs > 1)
        plhs[1] = qd_mex_copy2matlab(&sub_mesh_ind);
    if (nlhs > 2)
        plhs[2] = qd_mex_copy2matlab(&mesh_ind);
    if (nlhs > 3)
        plhs[3] = qd_mex_copy2matlab(&mtl_indR);
}
