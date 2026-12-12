// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python_types.hpp"

/*!SECTION
Math functions
SECTION!*/

/*!MD
# calc_rotation_matrix
Rotation matrices from orientations (bank, tilt, heading)

- Computes the rotation matrix $R = R_z(\text{heading})\, R_y(\text{tilt})\, R_x(\text{bank})$ of each orientation
  (bank, tilt, heading), the right-handed rotation of 3GPP TR 38.901 with the angles (γ, β, α) (slant, downtilt,
  bearing there).
- $R$ maps local (object) coordinates to global ones, its transpose global to local. The library uses it for the
  orientation of antennas.

## Usage:
```
rotation = quadriga_lib.tools.calc_rotation_matrix( orientation, *, flags )
```

## Inputs:
- **`orientation`** — Orientations (bank, tilt, heading) in [rad]; `(3,)`, `(3, n)` or `(3, n_row, n_col)`
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = none
  - `"transpose"`: return the transpose of the rotation matrix

## Output:
- **`rotation`** — Rotation matrices in column-major order; same rank as `orientation`: `(9,)`, `(9, n)` or
  `(9, n_row, n_col)`

## Notes:
- **Signs**: a positive heading turns the x-axis (boresight) toward y, a positive tilt turns it down (the aviation
  pitch is -tilt), a positive bank turns the y-axis toward z.
- **Storage**: each matrix is stored as 9 values in column-major order: `rotation[:, i].reshape(3, 3, order="F")`
  gives it back.
MD!*/

py::array_t<double> calc_rotation_matrix(const py::array_t<double> &orientation,
                                         py::handle flags)
{
    const auto orientation_a = qd_python_numpy2arma_Cube(orientation, true);
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");

    // Output [9, n_row, n_col] in numpy memory; for a 1D or 2D input the trailing axes of size 1 are dropped (a view)
    arma::cube rotation;
    auto rotation_py = qd_python_init_output((arma::uword)9, orientation_a.n_cols, orientation_a.n_slices, &rotation);
    quadriga_lib::calc_rotation_matrix<double>(orientation_a, rotation, flags_l);

    if (orientation.ndim() == 1)
        return py::array_t<double>(rotation_py.reshape({(py::ssize_t)9}));
    if (orientation.ndim() == 2)
        return py::array_t<double>(rotation_py.reshape({(py::ssize_t)9, (py::ssize_t)orientation_a.n_cols}));
    return rotation_py;
}
