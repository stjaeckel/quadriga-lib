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
# SUBDIVIDE_TRIANGLES
Split each triangle of a mesh into smaller triangles

- Each triangle is split into `n_div²` triangles of equal size, which keep its material index.

## Usage:
```
[ mesh_out, mtl_ind_out ] = quadriga_lib.subdivide_triangles( mesh, n_div, mtl_ind );
```

## Inputs:
- **`mesh`** — Triangle mesh; `[n_mesh, 9]`
- **`n_div`** — Subdivisions per edge
- **`mtl_ind`** — Material index of each face (e.g. the `csv_ind` output of [[obj_read]]); `[n_mesh]`;
  default: `[]`

## Outputs:
- **`mesh_out`** — Subdivided mesh; `[n_mesh·n_div², 9]`
- **`mtl_ind_out`** — Material index of each new face; empty when `mtl_ind` is empty; uint64; `[n_mesh·n_div², 1]`

## See also:
- [[cube]], [[plane]] (build meshes with subdivision)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 2 || nrhs > 3)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 2)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const arma::mat mesh = qd_mex_get_Mat<double>(prhs[0], false, "mesh");
    const arma::uword n_div = qd_mex_get_scalar<arma::uword>(prhs[1], "n_div", 0);

    // Material index: 1-based in C++ as well (0 = no material), no shift intended
    const arma::uvec mtl_ind = (nrhs < 3) ? arma::uvec() : qd_mex_get_Col<arma::uword>(prhs[2], false, "mtl_ind");

    // Compute output sizes; the output (n_triangles_in * n_div^2 rows, 9 values each) must fit into 64 bits,
    // checked before the outputs are allocated (same check and message as in C++)
    arma::uword n_triangles_in = mesh.n_rows;
    const arma::uword uword_max = std::numeric_limits<arma::uword>::max();
    if (n_div != 0 && (n_div > uword_max / n_div || n_triangles_in > uword_max / 9 / (n_div * n_div)))
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Input 'n_div' is too large.");
    arma::uword n_triangles_out = n_triangles_in * n_div * n_div;

    arma::mat mesh_out;
    arma::uvec mtl_ind_out;

    if (nlhs > 1)
    {
        if (!mtl_ind.is_empty())
            plhs[1] = qd_mex_init_output(&mtl_ind_out, n_triangles_out);
        else
            plhs[1] = mxCreateDoubleMatrix(0, 0, mxREAL);
    }

    arma::uvec *p_mtl_ind_out = mtl_ind_out.is_empty() ? nullptr : &mtl_ind_out;

    CALL_QD(mesh_out = quadriga_lib::subdivide_triangles<double>(mesh, n_div, mtl_ind, p_mtl_ind_out));

    plhs[0] = qd_mex_copy2matlab(&mesh_out);
}
