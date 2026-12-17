// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex_types.hpp"

/*!SECTION
Site-specific simulation tools
SECTION!*/

/*!MD
# ICOSPHERE
Build a triangle mesh of a sphere from a subdivided icosahedron

- The icosphere has `20·n_div²` faces of nearly equal size, with all corners on the sphere, so its faces sample all
  directions almost uniformly.
- Its faces can also serve as ray tubes that cover all directions. The further outputs give the face centers as ray
  origins, the corners of the wavefront and the directions of the corner rays.

## Usage:
```
[ mesh, center, length, trivec, tridir ] = quadriga_lib.icosphere( n_div, radius, flags );
```

## Inputs:
- **`n_div`** — Subdivisions per edge of the icosahedron; default: 1
- **`radius`** — Radius in [m], > 0; default: 1
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'xyz'`: `tridir` as Cartesian vectors; without it, as azimuth and elevation

## Outputs:
- **`mesh`** — Triangle mesh with outward normals; `[n_face, 9]` with `n_face = 20·n_div²`
- **`center`** — Face centers in [m]; `[n_face, 3]`
- **`length`** — Distance of each face center from the sphere center in [m]; `[n_face, 1]`
- **`trivec`** — Corners of each face relative to its center in [m]; `[n_face, 9]`
- **`tridir`** — Directions of the three corner rays, [az, el] in [rad] per corner, or [x, y, z] with `'xyz'`;
  `[n_face, 6]` or `[n_face, 9]`

## See also:
- [[cube]], [[plane]] (other bodies)
- [[ray_point_intersect]] (takes the ray tubes)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs > 3)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 5)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const arma::uword n_div = (nrhs < 1) ? 1 : qd_mex_get_scalar<arma::uword>(prhs[0], "n_div", 1);
    const double radius = (nrhs < 2) ? 1.0 : qd_mex_get_scalar<double>(prhs[1], "radius", 1.0);
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 3) ? nullptr : prhs[2], {}, "flags");

    // Output sizes are known up front; the largest output (20 * n_div^2 faces, 9 values each) must fit into 64 bits,
    // checked before the outputs are allocated (same check and message as in C++)
    const arma::uword uword_max = std::numeric_limits<arma::uword>::max();
    if (n_div != 0 && (n_div > uword_max / n_div || n_div * n_div > uword_max / 180))
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Input 'n_div' is too large.");
    const arma::uword n_faces = 20 * n_div * n_div;
    const arma::uword n_dir_cols = flags.has("xyz") ? 9 : 6;

    arma::mat mesh, center, trivec, tridir;
    arma::vec length;

    if (nlhs > 1)
        plhs[1] = qd_mex_init_output(&center, n_faces, 3);
    if (nlhs > 2)
        plhs[2] = qd_mex_init_output(&length, n_faces);
    if (nlhs > 3)
        plhs[3] = qd_mex_init_output(&trivec, n_faces, 9);
    if (nlhs > 4)
        plhs[4] = qd_mex_init_output(&tridir, n_faces, n_dir_cols);

    arma::mat *p_center = (nlhs > 1) ? &center : nullptr;
    arma::vec *p_length = (nlhs > 2) ? &length : nullptr;
    arma::mat *p_trivec = (nlhs > 3) ? &trivec : nullptr;
    arma::mat *p_tridir = (nlhs > 4) ? &tridir : nullptr;

    CALL_QD(mesh = quadriga_lib::icosphere<double>(n_div, radius, flags, p_center, p_length, p_trivec, p_tridir));

    plhs[0] = qd_mex_copy2matlab(&mesh);
}
