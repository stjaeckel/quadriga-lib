// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python_types.hpp"

/*!SECTION
Site-specific simulation tools
SECTION!*/

/*!MD
# icosphere
Build a triangle mesh of a sphere from a subdivided icosahedron

- The icosphere has `20·n_div²` faces of nearly equal size, with all corners on the sphere, so its faces sample all
  directions almost uniformly.
- Its faces can also serve as ray tubes that cover all directions. The further outputs give the face centers as ray
  origins, the corners of the wavefront and the directions of the corner rays.

## Usage:
```
# Output as tuple
data = quadriga_lib.RTtools.icosphere( n_div, radius, *, flags )

# Unpacked outputs
mesh, center, length, trivec, tridir = quadriga_lib.RTtools.icosphere( n_div, radius, *, flags )
```

## Inputs:
- **`n_div`** — Subdivisions per edge of the icosahedron; default: 1
- **`radius`** — Radius in [m], > 0; default: 1.0
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = none
  - `"xyz"`: `tridir` as Cartesian vectors; without it, as azimuth and elevation

## Outputs:
- **`mesh`** — Triangle mesh with outward normals; `(n_face, 9)` with `n_face = 20·n_div²`
- **`center`** — Face centers in [m]; `(n_face, 3)`
- **`length`** — Distance of each face center from the sphere center in [m]; `(n_face,)`
- **`trivec`** — Corners of each face relative to its center in [m]; `(n_face, 9)`
- **`tridir`** — Directions of the three corner rays, [az, el] in [rad] per corner, or [x, y, z] with `"xyz"`;
  `(n_face, 6)` or `(n_face, 9)`

## See also:
- [[cube]], [[plane]] (other bodies)
- [[ray_point_intersect]] (takes the ray tubes)
MD!*/

py::tuple icosphere(arma::uword n_div, double radius, py::handle flags)
{
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");

    // The largest output (20 * n_div^2 faces, 9 values each) must fit into 64 bits, checked before the outputs are
    // allocated (same check and message as in C++)
    const arma::uword uword_max = std::numeric_limits<arma::uword>::max();
    if (n_div != 0 && (n_div > uword_max / n_div || n_div * n_div > uword_max / 180))
        throw std::invalid_argument("Input 'n_div' is too large.");
    const arma::uword n_faces = 20 * n_div * n_div;
    const arma::uword n_dir_cols = flags_l.has("xyz") ? 9 : 6;

    arma::mat center, trivec, tridir;
    arma::vec length;

    auto center_p = qd_python_init_output(n_faces, 3, &center);
    auto length_p = qd_python_init_output(n_faces, &length);
    auto trivec_p = qd_python_init_output(n_faces, 9, &trivec);
    auto tridir_p = qd_python_init_output(n_faces, n_dir_cols, &tridir);

    arma::mat mesh = quadriga_lib::icosphere<double>(n_div, radius, flags_l, &center, &length, &trivec, &tridir);

    return py::make_tuple(qd_python_copy2numpy(&mesh), center_p, length_p, trivec_p, tridir_p);
}