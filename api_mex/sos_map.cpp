// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex_types.hpp"

/*!SECTION
Sum-of-sinusoids random fields
SECTION!*/

/*!MD
# SOS_MAP
Spatially correlated random values on a regular grid

- Evaluates generators for one device at all combinations of the grid vectors. The values are those of [[sos_val]] at
  the grid points.
- The result is in meshgrid order: element `(iy, ix, iz, g)` belongs to the position `{x(ix), y(iy), z(iz)}` and to
  generator `g`.

## Usage:
```
map = quadriga_lib.sos_map( spatial_freq, sos_phase, x, sos_rotation, flags, y, z, use_kernel );
```

## Inputs:
- **`spatial_freq`** — Spatial frequencies in [1/m], one row per sinusoid (from [[sos_preset]] or [[sos_generate]]);
  `n_dim` = 1, 2 or 3; `[n_sin, n_dim]`
- **`sos_phase`** — SOS phases in [rad], one column per generator (from [[sos_init]]); `[n_sin, n_gen]`
- **`x`** — Grid points on the x-axis in [m]; `[nx]`
- **`sos_rotation`** *(optional)* — Random rotation of the spatial frequencies (from [[sos_init]]); applied as
  `spatial_freq * sos_rotation.'`; omitted or empty means the spatial frequencies are used as given; requires 3
  columns of `spatial_freq`; `[3, 3]`
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'uniform'`: values Uniform between 0 and 1 instead of Normal(0,1), as in [[sos_val]]
- **`y`** *(optional)* — Grid points on the y-axis in [m]; requires `n_dim >= 2`; omitted or empty means one sample at
  0; `[ny]`
- **`z`** *(optional)* — Grid points on the z-axis in [m]; requires `n_dim = 3`, also without `y`; omitted or empty
  means one sample at 0; `[nz]`
- **`use_kernel`** — Compute kernel ([usage notes](mex_api.html#sec-general-usage-notes)): 0 = auto, 1 = GENERIC, 2 =
  AVX2; default: 0

## Output:
- **`map`** — Values; element `(iy, ix, iz, g)` belongs to the grid position as described above and to generator `g`;
  `[ny, nx, nz, n_gen]`

## See also:
- [[sos_val]] (evaluation at given positions and for two devices)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 3 || nrhs > 8)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 1)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const arma::mat spatial_freq = qd_mex_get_Mat<double>(prhs[0], false, "spatial_freq");
    const arma::mat phase = qd_mex_get_Mat<double>(prhs[1], false, "sos_phase");
    const arma::vec x = qd_mex_get_Col<double>(prhs[2], false, "x");
    const arma::mat sos_rotation = (nrhs < 4) ? arma::mat() : qd_mex_get_Mat<double>(prhs[3], false, "sos_rotation");
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 5) ? nullptr : prhs[4], {}, "flags");
    const arma::vec y = (nrhs < 6) ? arma::vec() : qd_mex_get_Col<double>(prhs[5], false, "y");
    const arma::vec z = (nrhs < 7) ? arma::vec() : qd_mex_get_Col<double>(prhs[6], false, "z");
    const int use_kernel = (nrhs < 8) ? 0 : qd_mex_get_scalar<int>(prhs[7], "use_kernel", 0);

    const arma::uword nx = x.n_elem, ny = y.empty() ? 1 : y.n_elem, nz = z.empty() ? 1 : z.n_elem, n_gen = phase.n_cols;

    // Output allocation (a zero size is left to the library to reject)
    std::vector<arma::cube> map;
    if (nx != 0 && n_gen != 0)
        plhs[0] = qd_mex_init_output(&map, ny, nx, nz, n_gen);

    CALL_QD(quadriga_lib::sos_map<double>(spatial_freq, phase, x, map, sos_rotation, flags, y, z, use_kernel));
}
