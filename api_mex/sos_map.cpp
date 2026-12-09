// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex_types.hpp"

/*!SECTION
Sum-of-sinusoids random number generator
SECTION!*/

/*!MD
# SOS_MAP
Spatially correlated random values on a regular grid

- Evaluates the generators of [[sos_val]] for one device at all combinations of the grid vectors
- Output in meshgrid order: element `(iy, ix, iz, g)` belongs to the position
  `{x(ix), y(iy), z(iz)}` and to generator `g`, i.e. column `g` of `sos_phase`
- The number of grid vectors given must not exceed the number of columns of `spatial_freq`; an omitted or
  empty `y` or `z` means a single sample at 0 on that axis
- `z` can be given without `y` if `spatial_freq` has 3 columns
- The values are those of [[sos_val]] at the grid points, bit for bit; kernels, accuracy and the
  Uniform mapping are described there

## Usage:
```
map = quadriga_lib.sos_map( spatial_freq, sos_phase, x, y, z, flags, use_kernel );
```

## Inputs:
- **`spatial_freq`** — Spatial frequencies; `n_dim` = 1, 2 or 3; `[n_coeff, n_dim]`
- **`sos_phase`** — Phases; one column per generator; `[n_coeff, n_gen]`
- **`x`** — Grid points on the x-axis; `[nx]`
- **`y`** *(optional)* — Grid points on the y-axis; requires `n_dim >= 2`; omitted or empty = one
  sample at 0, `ny = 1`; `[ny]`
- **`z`** *(optional)* — Grid points on the z-axis; requires `n_dim = 3`; omitted or empty = one
  sample at 0, `nz = 1`; `[nz]`
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'uniform'`: values Uniform between 0 and 1; without it, Normal(0,1)
- **`use_kernel`** — Compute kernel: 0 = auto (AVX2 if available), 1 = GENERIC, 2 = AVX2;
  default: 0

## Output:
- **`map`** — Values; `[ny, nx, nz, n_gen]`

## See also:
- [[sos_val]] (evaluation at arbitrary positions, two devices)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 3 || nrhs > 7)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 1)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const arma::mat spatial_freq = qd_mex_get_Mat<double>(prhs[0], false, "spatial_freq");
    const arma::mat phase = qd_mex_get_Mat<double>(prhs[1], false, "sos_phase");
    const arma::vec x = qd_mex_get_Col<double>(prhs[2], false, "x");
    const arma::vec y = (nrhs < 4) ? arma::vec() : qd_mex_get_Col<double>(prhs[3], false, "y");
    const arma::vec z = (nrhs < 5) ? arma::vec() : qd_mex_get_Col<double>(prhs[4], false, "z");
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 6) ? nullptr : prhs[5], {}, "flags");
    const int use_kernel = (nrhs < 7) ? 0 : qd_mex_get_scalar<int>(prhs[6], "use_kernel", 0);

    const arma::uword nx = x.n_elem, ny = y.empty() ? 1 : y.n_elem, nz = z.empty() ? 1 : z.n_elem, n_gen = phase.n_cols;

    // Output allocation (a zero size is left to the library to reject)
    std::vector<arma::cube> map;
    if (nx != 0 && n_gen != 0)
        plhs[0] = qd_mex_init_output(&map, ny, nx, nz, n_gen);

    CALL_QD(quadriga_lib::sos_map<double>(spatial_freq, phase, x, map, y, z, flags, use_kernel));
}
