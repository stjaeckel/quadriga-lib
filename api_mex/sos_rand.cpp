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
# SOS_RAND
Spatially correlated Uniform distributed random numbers

- Sets up one generator per entry of `dist_decorr` from a preset, with the SOS phases and the rotation of [[sos_init]]
  for `seed`, and evaluates it at the positions with [[sos_val]]
  ([section intro](mex_api.html#sec-sum-of-sinusoids-random-fields)).
- The generators of one call are independent and may have different decorrelation distances. Generator `g` uses column
  `g` of the SOS phases, so its values do not depend on the number of generators.
- With two devices (`pos_b` given), the result is the reciprocal value if both devices have the same decorrelation
  distance. Otherwise it is the directed value with `decorr_ratio = dist_decorr / dist_decorr_b`.
- Each Normal distributed value $s$ is mapped to $\frac{1}{2} \operatorname{erfc}( -s / \sqrt{2} )$.

## Usage:
```
val = quadriga_lib.sos_rand( dist_decorr, pos, pos_b, dist_decorr_b, preset, seed );
```

## Inputs:
- **`dist_decorr`** — Decorrelation distances in m, one generator per entry; must be >= 0, and 0 is replaced by 0.1
  m; `[n_gen]`
- **`pos`** — Positions of the first device in m, one row per position; `[n_pos, 1]`, `[n_pos, 2]` or `[n_pos, 3]`
- **`pos_b`** *(optional)* — Positions of the second device in m, one row per position; omitted or empty means one
  device; the number of columns may differ from `pos`; `[n_pos, 1]`, `[n_pos, 2]` or `[n_pos, 3]`
- **`dist_decorr_b`** *(optional)* — Decorrelation distances of the second device in m; requires `pos_b`; must be >=
  0; omitted or empty means the same as `dist_decorr`; `[n_gen]`
- **`preset`** — Name of the preset, see [[sos_preset]]; string; default: 'Comb256'
- **`seed`** — Seed of the SOS phases and the rotation, >= 0 (at most 2^63-1); -1: drawn from the system random device,
  a new realization on each call; default: -1

## Output:
- **`val`** — Values, approximately Uniform distributed between 0 and 1; one row per position, one column per
  generator; `[n_pos, n_gen]`

## Notes:
- **Reproducibility**: with a seed >= 0, the same positions give the same values and nearby positions similar values,
  also in separate calls. The kernel is chosen automatically, so values from machines with and without AVX2 differ by
  the tolerance stated in [[sos_val]].
- **Same seed, other decorrelation distance**: the fields are related, not independent
  ([section intro](mex_api.html#sec-sum-of-sinusoids-random-fields)).

## See also:
- [[sos_randn]], [[sos_randi]] (Normal and integer values)
- [[sos_val]] (evaluation of a kept generator)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 2 || nrhs > 6)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 1)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const arma::vec dist_decorr = qd_mex_get_Col<double>(prhs[0], false, "dist_decorr");
    const arma::mat pos = qd_mex_get_Mat<double>(prhs[1], false, "pos");
    const arma::mat pos_b = (nrhs < 3) ? arma::mat() : qd_mex_get_Mat<double>(prhs[2], false, "pos_b");
    const arma::vec dist_decorr_b = (nrhs < 4) ? arma::vec() : qd_mex_get_Col<double>(prhs[3], false, "dist_decorr_b");
    const std::string preset = (nrhs < 5) ? std::string("Comb256") : qd_mex_get_string(prhs[4], "Comb256", "preset");
    const arma::sword seed = (nrhs < 6) ? -1 : qd_mex_get_seed(prhs[5]);

    arma::mat val;
    plhs[0] = qd_mex_init_output(&val, pos.n_rows, dist_decorr.n_elem);

    CALL_QD(quadriga_lib::sos_rand<double>(dist_decorr, pos, val, pos_b, dist_decorr_b, preset, seed));
}
