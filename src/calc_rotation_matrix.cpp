// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_math.hpp"
#include "qd_helpers_shared.hpp"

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

## Declaration:
```
void quadriga_lib::calc_rotation_matrix(
    const arma::Cube<dtype> &orientation,
    arma::Cube<dtype> &rotation,
    const flag_list &flags = {});
```

## Inputs:
- **`orientation`** — Orientations (bank, tilt, heading) in [rad]; `[3, n_row, n_col]`
- **`flags`** *(optional)* — Options ([usage notes](cpp_api.html#sec-general-usage-notes)); default: none
  - `"transpose"`: return the transpose of the rotation matrix

## Output:
- **`rotation`** — Rotation matrices in column-major order; `[9, n_row, n_col]`

## Notes:
- **Signs**: a positive heading turns the x-axis (boresight) toward y, a positive tilt turns it down (the aviation
  pitch is -tilt), a positive bank turns the y-axis toward z.
- **Storage**: each matrix is stored as 9 values in column-major order; it is computed in double precision for
  both `dtype`.
- **Matrix of orientations**: `[3, n]` is the cube `[3, n, 1]`; wrap it without a copy:
  `arma::Cube<dtype>(const_cast<dtype *>(mat.memptr()), 3, n, 1, false, true)`
MD!*/

template <typename dtype>
void quadriga_lib::calc_rotation_matrix(const arma::Cube<dtype> &orientation, arma::Cube<dtype> &rotation, const flag_list &flags)
{
    flags.check({"transpose"});
    const bool transposed = flags.has("transpose");
    if (orientation.n_elem == 0)
        throw std::invalid_argument("Input 'orientation' cannot be empty.");
    if (orientation.n_rows != 3)
        throw std::invalid_argument("Input 'orientation' must have 3 rows.");
    qd_check_alias(&rotation, "rotation", &orientation);

    arma::uword n_row = orientation.n_cols, n_col = orientation.n_slices;
    rotation.set_size(9, n_row, n_col);
    qd_rotation_matrix(orientation.memptr(), rotation.memptr(), n_row * n_col, transposed);
}

template void quadriga_lib::calc_rotation_matrix(const arma::Cube<float> &orientation, arma::Cube<float> &rotation, const flag_list &flags);

template void quadriga_lib::calc_rotation_matrix(const arma::Cube<double> &orientation, arma::Cube<double> &rotation, const flag_list &flags);
