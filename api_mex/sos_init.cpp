// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex.hpp"

/*!SECTION
Sum-of-sinusoids random number generator
SECTION!*/

/*!MD
# SOS_INIT
Draw random phases and a random rotation for a set of sum-of-sinusoids generators

- Each column of `sos_phase` is one realization of the random field of a generator; see [[sos_val]]
- Phases are uniform in the interval from -pi (included) to pi (excluded)
- Random stream: 64-bit Mersenne Twister (`std::mt19937_64`) seeded with `seed`; each value is `2·pi · ( u - 0.5 )`,
  where `u` is the upper 53 bits of one generator output divided by 2^53. A seed >= 0 gives the same phases on all
  platforms; MATLAB's own random stream is not used
- The matrix is filled column by column from one stream: for the same seed, column `g` does not depend on `n_gen`
- `sos_rotation` (second output): a random rotation, uniformly distributed over all rotations, for the spatial-frequency
  table of the generators (`spatial_freq * sos_rotation.'` for [[sos_val]]); drawn from a stream of its own, so the
  phases do not depend on it. With fixed spatial frequencies the ACF of one realization keeps a residual of rms
  `1/sqrt(2·n_sin)` beyond the fitted range, the same in every realization; with a new rotation per realization it
  averages out
- A seed stands for a set of phases and a rotation. Generators that use them with different spatial frequencies (another
  decorrelation distance or preset) produce related fields, which are equal at the coordinate origin and correlated
  around it; draw independent quantities as columns of one call or with different seeds

## Usage:
```
[ sos_phase, sos_rotation ] = quadriga_lib.sos_init( n_sin, n_gen, seed );
```

## Inputs:
- **`n_sin`** — Number of sinusoids; must be > 0
- **`n_gen`** — Number of generators; must be > 0
- **`seed`** — Seed of the random streams; integer from -1 to 2^63-1; -1 seeds from the system random device and gives
  different values on each call; default: -1

## Outputs:
- **`sos_phase`** — Phases; `[n_sin, n_gen]`
- **`sos_rotation`** — Rotation matrix of the spatial frequencies; `[3, 3]`

## See also:
- [[sos_val]] (evaluates the generators)
- [[sos_preset]] (spatial frequencies that belong to the phases)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 2 || nrhs > 3)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 2)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const arma::uword n_sin = qd_mex_get_count(prhs[0], "n_sin", 0.0);
    const arma::uword n_gen = qd_mex_get_count(prhs[1], "n_gen", 0.0);
    const arma::sword seed = (nrhs < 3) ? -1 : qd_mex_get_seed(prhs[2]);

    arma::mat phase, rotation;
    CALL_QD(phase = quadriga_lib::sos_init<double>(n_sin, n_gen, seed, nlhs > 1 ? &rotation : nullptr));
    plhs[0] = qd_mex_copy2matlab(&phase);
    if (nlhs > 1)
        plhs[1] = qd_mex_copy2matlab(&rotation);
}
