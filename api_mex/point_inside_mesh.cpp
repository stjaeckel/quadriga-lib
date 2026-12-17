// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_tools.hpp"
#include "qd_helpers_mex.hpp"

/*!SECTION
Site-specific simulation tools
SECTION!*/

/*!MD
# POINT_INSIDE_MESH
Test whether points lie inside the objects of a mesh

- Four rays are cast from each point. A point is inside when one of its rays first hits a face from the back side. With
  `obj_ind`, the function returns the object that contains each point.
- The objects must be closed and have outward normals. Remove open faces from the mesh before the call,
  also the sheets of the ray tracer (`thk` > 0): points behind them count as inside.
- With `distance` > 0, points close to a face also count as inside. This test casts more rays, in the directions of an
  [[icosphere]], takes longer, and can miss points near thin or small objects.

## Usage:
```
result = quadriga_lib.point_inside_mesh( points, mesh, obj_ind, distance );
```

## Inputs:
- **`points`** — Points in [m]; `[n_points, 3]`
- **`mesh`** — Triangle mesh; `[n_mesh, 9]`
- **`obj_ind`** — Object of each face, 1-based (e.g. from [[obj_read]]); `[n_mesh]`; default: `[]`
- **`distance`** — Distance to a face in [m] below which a point counts as inside, 0 to 20; default: 0

## Outputs:
- **`result`** — 0 for a point outside; for a point inside 1, or with `obj_ind` the object index; uint64;
  `[n_points, 1]`
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 2 || nrhs > 4)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");

    if (nlhs > 1)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const auto points_arma = qd_mex_get_Mat<double>(prhs[0], false, "points");
    const auto mesh_arma = qd_mex_get_Mat<double>(prhs[1], false, "mesh");
    double distance = (nrhs < 4) ? 0.0 : qd_mex_get_scalar<double>(prhs[3], "distance", 0.0);

    // Object index: MATLAB 1-based -> C++ 0-based
    const arma::uvec obj_ind_arma = (nrhs < 3) ? arma::uvec() : qd_mex_get_index_Col(prhs[2], "obj_ind");

    arma::uvec res; // C++ returns 1-based object indices (0 = outside); no shift intended
    CALL_QD(res = quadriga_lib::point_inside_mesh(points_arma, mesh_arma, obj_ind_arma, distance));

    plhs[0] = qd_mex_copy2matlab(&res);
}
