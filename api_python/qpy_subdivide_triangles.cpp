// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python.hpp"
#include "quadriga_lib.hpp"

/*!SECTION
Site-specific simulation tools
SECTION!*/

/*!MD
# subdivide_triangles
Split each triangle of a mesh into smaller triangles

- Each triangle is split into `n_div²` triangles of equal size, which keep its material index.

## Usage:
```
mesh_out, mtl_ind_out = quadriga_lib.RTtools.subdivide_triangles( mesh, n_div, *, mtl_ind )
```

## Inputs:
- **`mesh`** — Triangle mesh; `(n_mesh, 9)`
- **`n_div`** — Subdivisions per edge
- **`mtl_ind`** — Material index of each face (e.g. the `csv_ind` output of [[obj_read]]); `(n_mesh,)`;
  default: `None`

## Outputs:
- **`mesh_out`** — Subdivided mesh; `(n_mesh·n_div², 9)`
- **`mtl_ind_out`** — Material index of each new face; empty when `mtl_ind` is `None` or empty; int64;
  `(n_mesh·n_div²,)`

## See also:
- [[cube]], [[plane]] (build meshes with subdivision)
MD!*/

py::tuple subdivide_triangles(const py::array_t<double> &mesh,
                              arma::uword n_div,
                              py::handle mtl_ind)
{
    const auto mesh_a = qd_python_numpy2arma_Mat(mesh, true);
    const auto mtl_ind_a = qd_python_numpy2arma_Col<arma::uword>(mtl_ind, true, false, "mtl_ind");

    arma::uvec mtl_ind_out;
    arma::mat mesh_out = quadriga_lib::subdivide_triangles<double>(mesh_a, n_div, mtl_ind_a, &mtl_ind_out);

    // Copied to int64, the dtype of the material indices from obj_read
    return py::make_tuple(qd_python_copy2numpy(&mesh_out), qd_python_copy2numpy<arma::uword, py::ssize_t>(&mtl_ind_out));
}
