// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python.hpp"
#include "quadriga_lib.hpp"

/*!SECTION
Site-specific simulation tools
SECTION!*/

/*!MD
# cube
Build a triangle mesh of a cube

- The cube is the Blender default cube, a 2 × 2 × 2 box centered at the origin. Each of its 6 sides consists of 2
  triangles, or of `2·n_div²` triangles with subdivision.
- The cube is scaled, rotated and moved, in this order. The normals point outward, also after a mirroring scale (as
  with "Apply Scale" in Blender).

## Usage:
```
mesh = quadriga_lib.RTtools.cube( scale, rotation, location, *, n_div )
```

## Inputs:
- **`scale`** — Scale factors [x, y, z], or one factor for all axes; default: `None`, 1
- **`rotation`** — Euler angles [x, y, z] in [rad], applied as `R = Rz·Ry·Rx` (Blender XYZ); default: `None`, none
- **`location`** — Position of the center [x, y, z] in [m]; default: `None`, origin
- **`n_div`** — Subdivisions per edge; default: 1

## Outputs:
- **`mesh`** — Triangle mesh; `(12·n_div², 9)`

## See also:
- [[plane]], [[icosphere]] (other bodies)
- [[obj_write]] (writes the mesh to a file)
MD!*/

py::array_t<double> cube(py::handle scale,
                         py::handle rotation,
                         py::handle location,
                         arma::uword n_div)
{
    // Read optional inputs (None or empty -> empty arma vec -> C++ defaults)
    const auto scale_a = qd_python_numpy2arma_Col<double>(scale, true);
    const auto rotation_a = qd_python_numpy2arma_Col<double>(rotation, true);
    const auto location_a = qd_python_numpy2arma_Col<double>(location, true);

    arma::mat mesh = quadriga_lib::cube<double>(scale_a, rotation_a, location_a, n_div);

    return qd_python_copy2numpy(&mesh);
}

/*!MD
# plane
Build a triangle mesh of a plane

- The plane is the Blender default plane, a 2 × 2 square in the x-y plane centered at the origin. It consists of 2
  triangles, or of `2·n_div²` triangles with subdivision.
- The plane is scaled, rotated and moved, in this order. Before the rotation the normals point in +z direction, also
  after a mirroring scale.

## Usage:
```
mesh = quadriga_lib.RTtools.plane( scale, rotation, location, *, n_div )
```

## Inputs:
- **`scale`** — Scale factors [x, y], or one factor for both axes; a third value is ignored, so that the arguments
  of [[cube]] fit; default: `None`, 1
- **`rotation`** — Euler angles [x, y, z] in [rad], applied as `R = Rz·Ry·Rx` (Blender XYZ); default: `None`, none
- **`location`** — Position of the center [x, y, z] in [m]; default: `None`, origin
- **`n_div`** — Subdivisions per edge; default: 1

## Outputs:
- **`mesh`** — Triangle mesh; `(2·n_div², 9)`

## See also:
- [[cube]], [[icosphere]] (other bodies)
- [[obj_write]] (writes the mesh to a file)
MD!*/

py::array_t<double> plane(py::handle scale,
                          py::handle rotation,
                          py::handle location,
                          arma::uword n_div)
{
    // Read optional inputs (None or empty -> empty arma vec -> C++ defaults)
    const auto scale_a = qd_python_numpy2arma_Col<double>(scale, true);
    const auto rotation_a = qd_python_numpy2arma_Col<double>(rotation, true);
    const auto location_a = qd_python_numpy2arma_Col<double>(location, true);

    arma::mat mesh = quadriga_lib::plane<double>(scale_a, rotation_a, location_a, n_div);

    return qd_python_copy2numpy(&mesh);
}
