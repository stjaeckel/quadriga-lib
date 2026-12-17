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
# PLANE
Build a triangle mesh of a plane

- The plane is the Blender default plane, a 2 × 2 square in the x-y plane centered at the origin. It consists of 2
  triangles, or of `2·n_div²` triangles with subdivision.
- The plane is scaled, rotated and moved, in this order. Before the rotation the normals point in +z direction, also
  after a mirroring scale.

## Usage:
```
mesh = quadriga_lib.plane( scale, rotation, location, n_div );
```

## Inputs:
- **`scale`** — Scale factors [x, y], or one factor for both axes; a third value is ignored, so that the arguments
  of [[cube]] fit; default: `[]`, 1
- **`rotation`** — Euler angles [x, y, z] in [rad], applied as `R = Rz·Ry·Rx` (Blender XYZ); default: `[]`, none
- **`location`** — Position of the center [x, y, z] in [m]; default: `[]`, origin
- **`n_div`** — Subdivisions per edge; default: 1

## Outputs:
- **`mesh`** — Triangle mesh; `[2·n_div², 9]`

## See also:
- [[cube]], [[icosphere]] (other bodies)
- [[obj_write]] (writes the mesh to a file)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs > 4)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 1)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    // Read inputs (empty = use C++ defaults)
    const arma::vec scale = (nrhs < 1) ? arma::vec() : qd_mex_get_Col<double>(prhs[0], false, "scale");
    const arma::vec rotation = (nrhs < 2) ? arma::vec() : qd_mex_get_Col<double>(prhs[1], false, "rotation");
    const arma::vec location = (nrhs < 3) ? arma::vec() : qd_mex_get_Col<double>(prhs[2], false, "location");
    const arma::uword n_div = (nrhs < 4) ? 1 : qd_mex_get_scalar<arma::uword>(prhs[3], "n_div", 1);

    arma::mat mesh;
    CALL_QD(mesh = quadriga_lib::plane<double>(scale, rotation, location, n_div));

    plhs[0] = qd_mex_copy2matlab(&mesh);
}
