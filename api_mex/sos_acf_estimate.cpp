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
# SOS_ACF_ESTIMATE
Monte-Carlo estimate of the ACF of one generator

- Estimates the ACF of one realization of a generator from its values at `2·n_pos` random positions in a cube with the
  half edge `0.4 · max(bins)` around the origin. For each distance bin, the estimate is the mean of the product of the
  two values of all position pairs in the bin. This uses the zero mean and unit variance of the generator, so the
  estimate is not limited to [-1, 1].
- Bin `i` reaches from the midpoint between `bins(i-1)` and `bins(i)` (excluded) to the midpoint between `bins(i)` and
  `bins(i+1)` (included). The first bin starts at 1e-5 m, and the last ends half a mean bin spacing above the last bin
  center.
- `acf_est_dual` is the same estimate for the reciprocal value of two devices ([[sos_val]]). The first `n_pos`
  positions belong to the first device and the others to the second, and two links form a pair if the distances
  between their first devices and between their second devices fall into the same bin. This estimate approximates the
  square of the ACF.
- The estimate scatters around the ACF of the sinusoids, by about 0.25 at one decorrelation distance when `max(bins)`
  is 5 decorrelation distances. The mean over many realizations approaches that ACF.

## Usage:
```
[ acf_est, dist_est, acf_est_dual ] = ...
    quadriga_lib.sos_acf_estimate( spatial_freq, sos_phase, bins, n_pos, seed );
```

## Inputs:
- **`spatial_freq`** — Spatial frequencies in [1/m], one row per sinusoid (from [[sos_preset]] or [[sos_generate]]);
  `[n_sin, 3]`
- **`sos_phase`** — SOS phases of one generator in [rad] (from [[sos_init]]); `[n_sin]`
- **`bins`** — Bin centers in [m]; must be >= 0, increase strictly and be finite; at least 2 elements; `[n_bin]`
- **`n_pos`** — Number of random positions per device; must be > 1
- **`seed`** — Seed of the positions; integer from -1 to 2^63-1; -1 seeds from the system random device; default: -1

## Outputs:
- **`acf_est`** — Estimated ACF; `[n_bin, 1]`
- **`dist_est`** — Mean distance of the pairs in each bin in [m]; `[n_bin, 1]`
- **`acf_est_dual`** — Estimated ACF for two devices; `[n_bin, 1]`

## Notes:
- **Empty bins**: bins with fewer than 6 pairs give NaN in `acf_est` and `dist_est`. `acf_est_dual` counts its own
  pairs.
- **Cost**: one device has `2·n_pos^2` pairs. The GENERIC kernel is used, so the result does not depend on the CPU.

## See also:
- [[sos_acf_approx]] (ACF of the sinusoids in closed form)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 4 || nrhs > 5)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 3)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const arma::mat spatial_freq = qd_mex_get_Mat<double>(prhs[0], false, "spatial_freq");
    const arma::vec phase = qd_mex_get_Col<double>(prhs[1], false, "sos_phase");
    const arma::vec bins = qd_mex_get_Col<double>(prhs[2], false, "bins");
    // n_pos is checked here with the condition of the C++ function (> 1), before the conversion to an integer type
    const double n_pos_d = qd_mex_get_scalar<double>(prhs[3], "n_pos", 0.0);
    if (!(n_pos_d >= 2.0) || !(n_pos_d < 9.0e18) || n_pos_d != std::floor(n_pos_d))
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Input 'n_pos' must be an integer > 1.");
    const arma::uword n_pos = (arma::uword)n_pos_d;
    const arma::sword seed = (nrhs < 5) ? -1 : qd_mex_get_seed(prhs[4]);

    arma::vec acf_est, dist_est, acf_est_dual;
    if (nlhs > 1)
        plhs[1] = qd_mex_init_output(&dist_est, bins.n_elem);
    if (nlhs > 2)
        plhs[2] = qd_mex_init_output(&acf_est_dual, bins.n_elem);

    arma::vec *p_dist_est = dist_est.empty() ? nullptr : &dist_est;
    arma::vec *p_acf_est_dual = acf_est_dual.empty() ? nullptr : &acf_est_dual;

    CALL_QD(acf_est = quadriga_lib::sos_acf_estimate<double>(spatial_freq, phase, bins, n_pos, seed, p_dist_est, p_acf_est_dual));
    plhs[0] = qd_mex_copy2matlab(&acf_est);
}
