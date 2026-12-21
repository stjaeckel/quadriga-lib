// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex.hpp"

/*!SECTION
Sum-of-sinusoids random fields
SECTION!*/

/*!MD
# SOS_CALC_MSE
Mean squared error of the ACF of a set of sinusoids

- Compares the ACF $R$ of the sinusoids ([section intro](mex_api.html#sec-sum-of-sinusoids-random-fields)) with the
  target ACF $R_t$ at $K$ test points $\Delta\mathbf{x}_k$. The result is the mean squared error (MSE), given in dB:

  $$ \mathrm{MSE} = \frac{1}{K} \sum_{k=1}^{K} \left( R(\Delta\mathbf{x}_k) - R_t(\lvert \Delta\mathbf{x}_k \rvert) \right)^2, \qquad \mathrm{MSE}_\mathrm{dB} = 10 \log_{10} \mathrm{MSE} $$

- $\mathrm{MSE}_\mathrm{dB}$ is negative for an MSE below 1; smaller values mean a better approximation, and an exact
  match gives -Inf. The three MSE results differ only in their test points.
- Test directions: for `n_dim = 1` the only direction is the axis. For `n_dim = 2` there are `n_dir` directions on the
  half circle with the azimuth $\pi i / n_\mathrm{dir}$. For `n_dim = 3` there are `n_dir` directions on a spiral
  (Fibonacci) lattice on the upper hemisphere, with $\sin(\theta_i) = (i + 0.5) / n_\mathrm{dir}$ and the azimuth
  $i \pi (3 - \sqrt{5})$ wrapped to $(-\pi, \pi]$, where $\theta$ is the elevation and $i$ = 0 ... `n_dir - 1`.

## Usage:
```
[ mse_dB, mse_core_dB, mse_all_dB, acf_tail, test_dir ] = quadriga_lib.sos_calc_mse( spatial_freq, acf, dist, ...
    n_dir );
```

## Inputs:
- **`spatial_freq`** — Spatial frequencies in 1/m, one row per sinusoid (from [[sos_preset]] or [[sos_generate]]);
  `n_dim` = 1, 2 or 3; `[n_sin, n_dim]`
- **`acf`** — Target ACF at the distances `dist` (e.g. from [[sos_preset]]); at least 2 elements; `[n_acf]`
- **`dist`** — Distances of the target ACF in m; must start at 0 and be equally spaced; `[n_acf]`
- **`n_dir`** — Number of test directions; must be > 0; not used for `n_dim = 1`; default: 10

## Outputs:
- **`mse_dB`** — $\mathrm{MSE}_\mathrm{dB}$ at the distances `dist` along the test directions; scalar
- **`mse_core_dB`** — $\mathrm{MSE}_\mathrm{dB}$ on the grid of [[sos_acf_approx]] against [[sos_acf_2d]], within a
  radius of `n_acf` grid steps around the center; for `n_dim = 3` averaged over the three planes; for `n_dim = 1` at the
  distances `dist`, where it equals the result along the test directions; scalar
- **`mse_all_dB`** — $\mathrm{MSE}_\mathrm{dB}$ on the complete grid, which reaches to twice the last distance
  `max(dist)` and has a target of 0 beyond it; for `n_dim = 1` on the whole axis; scalar
- **`acf_tail`** — ACF of the sinusoids, averaged over the test directions, at 2, 4, 10 and 20 times `max(dist)`,
  where the target is 0; `n_low` sinusoids near zero spatial frequency show up as a plateau of height `n_low / n_sin`;
  `[4, 1]`
- **`test_dir`** — Test directions in rad; `[n_dir, 2]` with the columns {azimuth, elevation} for `n_dim = 3`,
  `[n_dir, 1]` with the azimuth for `n_dim = 2`, and empty for `n_dim = 1`

## See also:
- [[sos_generate]] (minimizes this MSE, in 1-D plus a tail term)
- [[sos_acf_approx]], [[sos_acf_2d]] (the two grids that are compared)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 3 || nrhs > 4)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 5)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const arma::mat spatial_freq = qd_mex_get_Mat<double>(prhs[0], false, "spatial_freq");
    const arma::vec acf = qd_mex_get_Col<double>(prhs[1], false, "acf");
    const arma::vec dist = qd_mex_get_Col<double>(prhs[2], false, "dist");
    const arma::uword n_dir = (nrhs < 4) ? 10 : qd_mex_get_count(prhs[3], "n_dir", 10.0);

    double mse_dB = 0.0, mse_core_dB = 0.0, mse_all_dB = 0.0;
    arma::vec acf_tail;
    arma::mat test_dir;
    double *p_mse_core = (nlhs > 1) ? &mse_core_dB : nullptr;
    double *p_mse_all = (nlhs > 2) ? &mse_all_dB : nullptr;
    arma::vec *p_acf_tail = (nlhs > 3) ? &acf_tail : nullptr;
    arma::mat *p_test_dir = (nlhs > 4) ? &test_dir : nullptr;

    CALL_QD(mse_dB = quadriga_lib::sos_calc_mse<double>(spatial_freq, acf, dist, n_dir, p_mse_core, p_mse_all, p_acf_tail, p_test_dir));

    plhs[0] = qd_mex_copy2matlab(&mse_dB);
    if (nlhs > 1)
        plhs[1] = qd_mex_copy2matlab(&mse_core_dB);
    if (nlhs > 2)
        plhs[2] = qd_mex_copy2matlab(&mse_all_dB);
    if (nlhs > 3)
        plhs[3] = qd_mex_copy2matlab(&acf_tail);
    if (nlhs > 4)
        plhs[4] = qd_mex_copy2matlab(&test_dir);
}
