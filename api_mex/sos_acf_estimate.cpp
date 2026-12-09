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
# SOS_ACF_ESTIMATE
Monte-Carlo estimate of the ACF of one generator

- Estimates the autocorrelation function (ACF) of one realization of a generator from its values at
  random positions
- Draws `2·n_pos` positions, uniformly in a cube with half edge `0.4·max(bins)` around the origin,
  evaluates the generator there, and for each distance bin computes the mean of the product of the
  two values of all position pairs whose distance falls into the bin. This uses the zero mean and
  unit variance of the generator, so the estimate is not limited to [-1, 1]
- Positions: a matrix `[2·n_pos, 3]` is filled column by column (all x, then all y, then all z)
  with `( 2·u - 1 ) · 0.4·max(bins)`, where `u` comes from the random stream described in
  [[sos_init]]
- Bin `n` covers the distances from the midpoint between `bins(n-1)` and `bins(n)` (excluded) to
  the midpoint between `bins(n)` and `bins(n+1)` (included). The first bin starts at 1e-5 m, the
  last bin ends half a mean bin spacing above `bins(end)`
- Bins with fewer than 6 pairs return NaN in `acf_est` and `dist_est`; `acf_est_dual` applies the limit to its own pairs
- `acf_est_dual`: the same for two devices, reciprocal as in [[sos_val]]. The first `n_pos` positions are the
  first device, the second `n_pos` positions the second device, and the value of a link is [[sos_val]] with both
  positions. Two links form a pair if the distances between their first devices and between their second devices
  fall into the same bin; for the two-device generator of [[sos_val]] the estimate approximates the square of
  the ACF
- The estimate describes one realization and scatters around the ACF of the sinusoids, by about 0.25
  at one decorrelation distance when `max(bins)` is 5 decorrelation distances; the mean over many
  realizations (phases) approaches that ACF
- Run time grows with `n_pos^2`; the result does not depend on the number of threads

## Usage:
```
[ acf_est, dist_est, acf_est_dual ] = ...
    quadriga_lib.sos_acf_estimate( spatial_freq, sos_phase, bins, n_pos, seed );
```

## Inputs:
- **`spatial_freq`** — Spatial frequencies; `[n_coeff, 3]`
- **`sos_phase`** — Phases of the generator; `[n_coeff]`
- **`bins`** — Bin centers; must be >= 0, increase strictly and be finite; at least 2
  elements; `[n_bin]`
- **`n_pos`** — Number of random positions per device; must be > 1
- **`seed`** — Seed for the positions; integer from -1 to 2^63-1; -1 seeds from the system random
  device; default: -1

## Outputs:
- **`acf_est`** — Estimated ACF; `[n_bin, 1]`
- **`dist_est`** — Mean distance of the pairs in each bin; `[n_bin, 1]`
- **`acf_est_dual`** — Estimated ACF for two devices; `[n_bin, 1]`

## See also:
- [[sos_acf_approx]] (ACF of the sinusoids in closed form)
- [[sos_val]] (evaluation of the generator)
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

    CALL_QD(acf_est = quadriga_lib::sos_acf_estimate<double>(spatial_freq, phase, bins, n_pos, p_dist_est, p_acf_est_dual, seed));
    plhs[0] = qd_mex_copy2matlab(&acf_est);
}
