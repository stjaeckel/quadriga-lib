// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex.hpp"

/*!SECTION
Sum-of-sinusoids random fields
SECTION!*/

/*!MD
# SOS_INIT
Draw random phases and a random rotation for a set of sum-of-sinusoids generators

- Draws the SOS phases of `n_gen` generators and, as second output, the random rotation of their spatial frequencies
  ([section intro](mex_api.html#sec-sum-of-sinusoids-random-fields)).
- The phases are uniform in $[-\pi, \pi)$. The matrix is filled column by column from one random stream, so for the
  same seed, column `g` does not depend on `n_gen`.
- The rotation is uniformly distributed over all rotations. It comes from a stream of its own, so the phases do not
  depend on whether it is requested. Pass it to [[sos_val]], [[sos_map]] and [[sos_remove_bias]], which apply it as
  `spatial_freq * sos_rotation.'`.

## Usage:
```
[ sos_phase, sos_rotation ] = quadriga_lib.sos_init( n_sin, n_gen, seed );
```

## Inputs:
- **`n_sin`** — Number of sinusoids per generator (the rows of the spatial frequencies); must be > 0
- **`n_gen`** — Number of generators; must be > 0
- **`seed`** — Seed of the SOS phases and the rotation; integer from -1 to 2^63-1; -1 seeds from the system random
  device and gives new values on each call; default: -1

## Outputs:
- **`sos_phase`** — SOS phases in [rad] (used by [[sos_val]], [[sos_map]], [[sos_remove_bias]]); `[n_sin, n_gen]`
- **`sos_rotation`** — Rotation matrix of the spatial frequencies (used by [[sos_val]], [[sos_map]],
  [[sos_remove_bias]]); `[3, 3]`

## Notes:
- **Reproducibility**: a seed >= 0 gives the same phases on all platforms (no distribution class of the standard
  library is used) and the same rotation within rounding. MATLAB's own random stream is not used.

## See also:
- [[sos_preset]] (spatial frequencies the phases belong to)
- [[sos_val]] (evaluation)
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
