// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex.hpp"

#include <string>

/*!SECTION
Sum-of-sinusoids random fields
SECTION!*/

/*!MD
# SOS_RANDI
Spatially correlated integer random numbers

- Sets up one generator per entry of `dist_decorr` from a preset, with the SOS phases and the rotation of [[sos_init]]
  for `seed`, and evaluates it at the positions with [[sos_val]]
  ([section intro](mex_api.html#sec-sum-of-sinusoids-random-fields)).
- The generators of one call are independent and may have different decorrelation distances. Generator `g` uses column
  `g` of the SOS phases, so its values do not depend on the number of generators.
- With two devices (`pos_b` given), the result is the reciprocal value if both devices have the same decorrelation
  distance. Otherwise it is the directed value with `decorr_ratio = dist_decorr / dist_decorr_b`.
- Each Uniform value $u$ of [[sos_rand]] is mapped to `ceil( u · imax )` and limited to 1 ... `imax`.

## Usage:
```
val = quadriga_lib.sos_randi( dist_decorr, pos, imax, pos_b, dist_decorr_b, preset, seed );
```

## Inputs:
- **`dist_decorr`** — Decorrelation distances in m, one generator per entry; must be >= 0, and 0 is replaced by 0.1
  m; `[n_gen]`
- **`pos`** — Positions of the first device in m, one row per position; `[n_pos, 1]`, `[n_pos, 2]` or `[n_pos, 3]`
- **`imax`** — Largest value; must be > 0
- **`pos_b`** *(optional)* — Positions of the second device in m, one row per position; omitted or empty means one
  device; the number of columns may differ from `pos`; `[n_pos, 1]`, `[n_pos, 2]` or `[n_pos, 3]`
- **`dist_decorr_b`** *(optional)* — Decorrelation distances of the second device in m; requires `pos_b`; must be >=
  0; omitted or empty means the same as `dist_decorr`; `[n_gen]`
- **`preset`** — Name of the preset, see [[sos_preset]]; string; default: 'Comb256'
- **`seed`** — Seed of the SOS phases and the rotation, >= 0 (at most 2^63-1); -1: drawn from the system random device,
  a new realization on each call; default: -1

## Output:
- **`val`** — Integer values from 1 to `imax`, each with approximately the same probability; returned as double; one
  row per position, one column per generator; `[n_pos, n_gen]`

## Notes:
- **Reproducibility**: with a seed >= 0, the same positions give the same values and nearby positions similar values,
  also in separate calls. The kernel is chosen automatically, so values from machines with and without AVX2 differ by
  the tolerance stated in [[sos_val]], and an integer can then differ by 1 where the Uniform value lies at a step.
- **Same seed, other decorrelation distance**: the fields are related, not independent
  ([section intro](mex_api.html#sec-sum-of-sinusoids-random-fields)).

## See also:
- [[sos_randn]], [[sos_rand]] (Normal and Uniform values)
- [[sos_val]] (evaluation of a kept generator)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 3 || nrhs > 7)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 1)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const arma::vec dist_decorr = qd_mex_get_Col<double>(prhs[0], false, "dist_decorr");
    const arma::mat pos = qd_mex_get_Mat<double>(prhs[1], false, "pos");
    const arma::uword imax = qd_mex_get_count(prhs[2], "imax", 0.0);
    const arma::mat pos_b = (nrhs < 4) ? arma::mat() : qd_mex_get_Mat<double>(prhs[3], false, "pos_b");
    const arma::vec dist_decorr_b = (nrhs < 5) ? arma::vec() : qd_mex_get_Col<double>(prhs[4], false, "dist_decorr_b");
    const std::string preset = (nrhs < 6) ? std::string("Comb256") : qd_mex_get_string(prhs[5], "Comb256", "preset");
    const arma::sword seed = (nrhs < 7) ? -1 : qd_mex_get_seed(prhs[6]);

    arma::mat val;
    plhs[0] = qd_mex_init_output(&val, pos.n_rows, dist_decorr.n_elem);

    CALL_QD(quadriga_lib::sos_randi<double>(dist_decorr, pos, imax, val, pos_b, dist_decorr_b, preset, seed));
}
