// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python.hpp"
#include "quadriga_lib.hpp"

/*!SECTION
Site-specific simulation tools
SECTION!*/

/*!MD
# point_inside_mesh
Test whether points lie inside the objects of a mesh

- Four rays are cast from each point. A point is inside when one of its rays first hits a face from the back side. With
  `obj_ind`, the function returns the object that contains each point.
- The objects must be closed and have outward normals; [[mesh_check]] finds objects that are not. Remove open faces from
  the mesh before the call, also the sheets of the ray tracer (`thk` > 0): points behind them count as inside.
- With `distance` > 0, points close to a face also count as inside. This test casts more rays, in the directions of an
  [[icosphere]], takes longer, and can miss points near thin or small objects.

## Usage:
```
result = quadriga_lib.RTtools.point_inside_mesh( points, mesh, obj_ind, *, distance )
```

## Inputs:
- **`points`** — Points in [m]; `(n_points, 3)`
- **`mesh`** — Triangle mesh; `(n_mesh, 9)`
- **`obj_ind`** — Object of each face, 0-based (e.g. from [[obj_read]]); `(n_mesh,)`; default: `None`
- **`distance`** — Distance to a face in [m] below which a point counts as inside, 0 to 20; default: 0.0

## Outputs:
- **`result`** — 0 for a point outside; for a point inside 1, or with `obj_ind` the object index plus 1; int64;
  `(n_points,)`
MD!*/

py::array_t<py::ssize_t> point_inside_mesh(const py::array_t<double> &points,
                                           const py::array_t<double> &mesh,
                                           const py::handle &obj_ind,
                                           double distance)
{
    const auto points_arma = qd_python_numpy2arma_Mat<double>(points, true);
    const auto mesh_arma = qd_python_numpy2arma_Mat<double>(mesh, true);
    const auto obj_ind_arma = qd_python_numpy2arma_Col<arma::uword>(obj_ind, true, false, "obj_ind");


    const arma::uvec res = quadriga_lib::point_inside_mesh(points_arma, mesh_arma, obj_ind_arma, distance);

    return qd_python_copy2numpy<arma::uword, py::ssize_t>(&res);
}
