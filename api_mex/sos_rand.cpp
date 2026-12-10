// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex.hpp"

#include <string>

/*!SECTION
Sum-of-sinusoids random number generator
SECTION!*/

/*!MD
# SOS_RAND
Spatially correlated Uniform distributed random numbers

- Convenience function: sets up one sum-of-sinusoids generator per entry of `dist_decorr` from a
  preset, draws its phases and evaluates it at the given positions; see [[sos_val]] for the model
- The generators are independent of each other and may have different decorrelation distances
- Phases: generator `g` uses column `g` of `sos_init( n_sin, n_gen, seed )`, with or without a
  second device; the phases of a generator therefore do not depend on the number of generators
- Spatial frequencies: the preset rotated by the second output of `sos_init`, one rotation per seed for all generators
  of the call. The presets are isotropic, so the direction-averaged ACF does not change; beyond the fitted range, one
  realization keeps a residual of rms `1/sqrt(2·n_sin)`, which averages out over seeds
- A decorrelation distance of 0 is replaced by 0.1 m
- One device (`pos_b` omitted): values of the generator at `pos`
- Two devices (`pos_b` given): the two-device generator of [[sos_val]]; with the same decorrelation distance
  (`dist_decorr_b` omitted, or equal to `dist_decorr` for that generator) with `'reciprocal'`, the value does
  not change when the devices swap positions; with different ones without `'reciprocal'` and
  `spatial_freq_scale_b = dist_decorr / dist_decorr_b`
- The Normal distributed value `s` of the generator is mapped to `0.5 · erfc( -s / sqrt(2) )`
- Each call with `seed = -1` gives a new realization. With a seed >= 0 the phases are the same on
  all platforms: the same positions give the same values and nearby positions similar values,
  also in separate calls. The kernel is chosen automatically, so values from machines with and
  without AVX2 differ by the tolerance stated in [[sos_val]]. MATLAB's own random stream is not used
- A seed selects the phases, not the field: calls with the same seed but other decorrelation
  distances or another preset return related fields, equal at the coordinate origin and
  correlated around it. Use different seeds, or several entries of `dist_decorr` in one call, for
  quantities that must be independent

## Usage:
```
val = quadriga_lib.sos_rand( dist_decorr, pos, pos_b, dist_decorr_b, preset, seed );
```

## Inputs:
- **`dist_decorr`** — Decorrelation distances; one generator per entry; must be >= 0; `[n_gen]`
- **`pos`** — Positions of the first device; one row per position; the number of columns sets the
  number of dimensions: `[n_pos, 1]` = `{x}`, `[n_pos, 2]` = `{x, y}` or `[n_pos, 3]` = `{x, y, z}`;
  coordinates that are not given are 0
- **`pos_b`** *(optional)* — Positions of the second device; omitted or empty = one device;
  `[n_pos, 1]`, `[n_pos, 2]` or `[n_pos, 3]` as for `pos`; the number of columns may differ from
  `pos`
- **`dist_decorr_b`** *(optional)* — Decorrelation distances of the second device; requires
  `pos_b`; must be >= 0; omitted or empty = same as `dist_decorr`; `[n_gen]`
- **`preset`** — Name of the preset, see [[sos_preset]]; string; default: 'Comb256'
- **`seed`** — Seed of the phases; integer from -1 to 2^63-1; -1 seeds from the system random
  device; default: -1

## Output:
- **`val`** — Values, approximately Uniform distributed between 0 and 1; one row per position, one
  column per generator; `[n_pos, n_gen]`

## See also:
- [[sos_val]] (evaluation with given spatial frequencies and phases)
- [[sos_preset]], [[sos_init]] (the two steps this function combines)
- [[sos_randn]], [[sos_randi]] (Normal and integer values)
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
