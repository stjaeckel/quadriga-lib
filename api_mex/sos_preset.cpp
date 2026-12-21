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
# SOS_PRESET
Spatial frequencies and ACF of a predefined sum-of-sinusoids generator

- Returns precomputed spatial frequencies for the decorrelation distance $d_c$, together with the target ACF they were
  fitted to.
- A preset name is the ACF type `Exp`, `Gauss` or `Comb` followed by the number of sinusoids `n_sin` (128, 256, 512 or
  1024), e.g. `'Comb256'`. Upper and lower case must match.
- At the distance $D$, the target ACF is $e^{-D/d_c}$ for `Exp` and $e^{-(D/d_c)^2}$ for `Gauss`. `Comb` follows
  `Gauss` up to $D = d_c$ and `Exp` beyond. All three are $e^{-1}$ at $D = d_c$.
- Each doubling of `n_sin` doubles the computing time and lowers the mean squared error of the ACF by 3 to 5 dB.
  [[sos_calc_mse]] reports an $\mathrm{MSE}_\mathrm{dB}$ of -27, -31, -34 and -38 dB for `Exp128` to `Exp1024`, and -31,
  -36, -40 and -42 dB for `Comb128` to `Comb1024`. `Comb256` is a good default; take a larger table if the shape of the
  ACF matters, and a smaller one if speed does.

## Usage:
```
[ spatial_freq, acf, dist ] = quadriga_lib.sos_preset( name, dist_decorr );
```

## Inputs:
- **`name`** — Name of the preset, e.g. `'Comb256'`; string
- **`dist_decorr`** — Decorrelation distance $d_c$ in m; must be > 0; default: 10

## Outputs:
- **`spatial_freq`** — Spatial frequencies in 1/m (used by [[sos_val]] and [[sos_map]] after the rotation of
  [[sos_init]]); `[n_sin, 3]`
- **`acf`** — Target ACF at the distances `dist` (used by [[sos_calc_mse]], [[sos_acf_interp]]); `[200, 1]`
- **`dist`** — Distances of the target ACF in m, from 0 to $4.975\, d_c$ in steps of $0.025\, d_c$; `[200, 1]`

## Notes:
- **Dimensions**: the tables are 3-dimensional and work with positions of 1, 2 or 3 columns.
- **Fit at the decorrelation distance**: at $D = d_c$, the direction-averaged ACF of the sinusoids is 0.39 to 0.41
  instead of $e^{-1} \approx 0.37$ for the `Comb` tables and `Exp128`, so it falls to $e^{-1}$ 5 to 8 % beyond $d_c$.
  For the other tables it does so within 2.5 % of $d_c$.
- **Beyond the largest distance of the target ACF**: no sinusoid has a wavelength above 20 decorrelation distances.
  The direction-averaged ACF therefore stays near 0 (its magnitude is below 0.015 at 10, 20, 50 and 100 decorrelation
  distances), and the mean over a large area is not offset. One realization keeps a residual
  ([section intro](mex_api.html#sec-sum-of-sinusoids-random-fields)).
- **How the tables were made**: [[sos_generate]] with the 200-sample target ACF for $d_c$ = 10 m,
  `sizes = [n_sin, 3, 300]`, `fit = [0.005, 15 / 49.75]`, no flags, and the seeds 39, 3, 2, 5 (`Exp`), 13, 32, 6, 21
  (`Gauss`) and 13, 25, 37, 47 (`Comb`) for 128 to 1024 sinusoids. Sinusoid $n$ points in direction $n$ of the spiral
  lattice of [[sos_calc_mse]]. The tables are stored for 10 m and scaled by $10 / d_c$.

## See also:
- [[sos_init]] (SOS phases and rotation for the generators)
- [[sos_generate]] (spatial frequencies for other target ACFs)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 1 || nrhs > 2)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 3)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const std::string name = qd_mex_get_string(prhs[0], "", "name");
    const double dist_decorr = (nrhs < 2) ? 10.0 : qd_mex_get_scalar<double>(prhs[1], "dist_decorr", 10.0);

    // Output allocation; the number of sinusoids is known only after the call
    arma::mat spatial_freq;
    arma::vec acf, dist;
    if (nlhs > 1)
        plhs[1] = qd_mex_init_output(&acf, 200);
    if (nlhs > 2)
        plhs[2] = qd_mex_init_output(&dist, 200);

    arma::vec *p_acf = acf.empty() ? nullptr : &acf;
    arma::vec *p_dist = dist.empty() ? nullptr : &dist;

    CALL_QD(spatial_freq = quadriga_lib::sos_preset<double>(name, dist_decorr, p_acf, p_dist));

    plhs[0] = qd_mex_copy2matlab(&spatial_freq);
}
