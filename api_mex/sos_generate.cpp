// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex_types.hpp"

#include <cmath>

/*!SECTION
Sum-of-sinusoids random fields
SECTION!*/

/*!MD
# SOS_GENERATE
Find the spatial frequencies of a sum-of-sinusoids generator for a given ACF

- Fits `n_sin` spatial frequencies so that the ACF of the sinusoids
  ([section intro](mex_api.html#sec-sum-of-sinusoids-random-fields)) approximates the target ACF in all directions.
  The target ACF should reach to about 5 decorrelation distances.
- Each sinusoid has a fixed direction and a signed spatial frequency along it. By default, the directions lie on the
  half circle (`n_dim = 2`) or on a spiral lattice on the upper hemisphere (`n_dim = 3`), built like the test
  directions of [[sos_calc_mse]] with `n_sin` points. With the flag `'randdir'` they are random.
- The fit runs in passes. In each pass, each sinusoid gets the spatial frequency that best fits the residual between
  the target and the other sinusoids along its direction: a grid search with a spacing of `0.1 / max(dist)`, then a
  refinement. The new spatial frequency is kept if the cost decreases. The cost is the mean squared error of the ACF
  over the test directions ([[sos_calc_mse]]) plus the tail term. The fit stops after a pass that lowers the cost by
  less than a factor of 1e-6 (1e-3 with the tail term), or after 1000 passes.
- The result is used like a preset: SOS phases from [[sos_init]], values from [[sos_val]].

## Usage:
```
[ spatial_freq, mse_pass, test_dir ] = quadriga_lib.sos_generate( acf, dist, sizes, fit, flags, seed );
```

## Inputs:
- **`acf`** — Target ACF at the distances `dist` (e.g. from [[sos_preset]]); at least 2 elements; `[n_acf]`
- **`dist`** — Distances of the target ACF in [m]; must start at 0, increase strictly and be finite; `[n_acf]`
- **`sizes`** — Sizes `[n_sin, n_dim, n_dir]`; 1 to 3 entries, and missing entries take their defaults
  - `n_sin`: number of sinusoids; must be > 0
  - `n_dim`: number of dimensions; 1, 2 or 3; default 3
  - `n_dir`: number of test directions; must be > 0; default 10; not used for `n_dim = 1`
- **`fit`** *(optional)* — Fit settings `[spatial_freq_min, spatial_freq_max, tail_weight]`; at most 3 entries, and
  missing entries take their defaults
  - `spatial_freq_min`: lower limit of the magnitude of the spatial frequencies in [1/m]; must be >= 0; default 0,
    which means no limit
  - `spatial_freq_max`: upper limit of the magnitude in [1/m]; must be finite or NaN; NaN or a value <= 0 selects
    `15 / max(dist)`; the resulting limit must be larger than `spatial_freq_min`; default NaN
  - `tail_weight`: weight of the tail term; must be finite and >= 0; 0 turns the tail term off; default 0.1; used only
    for `n_dim = 1`
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'randdir'`: random directions of the sinusoids instead of regular ones
  - `'incremental'`: the first pass builds up the set sinusoid by sinusoid, instead of starting from random spatial
    frequencies
- **`seed`** — Seed of the random directions, start values and signs; integer from -1 to 2^63-1; -1 seeds from the
  system random device; default: -1

## Outputs:
- **`spatial_freq`** — Spatial frequencies in [1/m] (used by [[sos_val]], [[sos_map]], [[sos_calc_mse]]);
  `[n_sin, n_dim]`
- **`mse_pass`** — Mean squared error of the ACF over the test directions after each pass, on a linear scale and
  without the tail term, so it may rise between passes when the tail term is used; `[n_pass, 1]`
- **`test_dir`** — Test directions in [rad], the same as in [[sos_calc_mse]] for the same `n_dir`; `[n_dir, 2]` with
  the columns {azimuth, elevation} for `n_dim = 3`, `[n_dir, 1]` with the azimuth for `n_dim = 2`, and empty for
  `n_dim = 1`

## Notes:
- **Low spatial frequencies**: sinusoids with nearly the same spatial frequency look alike within `dist` but add up
  beyond it, and so do sinusoids near zero spatial frequency. The values then stay correlated beyond the largest
  distance of the target ACF (`acf_tail` of [[sos_calc_mse]]). In 2-D and 3-D, set `spatial_freq_min`; the presets use
  0.05 divided by the decorrelation distance.
- **Tail term** (1-D only): `tail_weight` times the mean of $R^2$ from `max(dist)` to `50 · max(dist)`. It lets the
  ACF fall to an rms of about $1/\sqrt{2N}$ beyond the range, but raises the error within the range, most for smooth
  targets such as Gaussian or Bessel (Jakes) ACFs. A smaller weight raises it less but leaves more correlation beyond
  the range. Set `tail_weight = 0` for targets that stay correlated beyond the range (periodic ones, or ones with a
  constant part). `spatial_freq_min` does not help in 1-D, since sinusoids then collect at this limit.
- **Test directions**: with few of them (e.g. 10), the result fits those directions and is worse in others. The
  presets were made with 300.
- **Search grid**: it has `( spatial_freq_max - spatial_freq_min ) · max(dist) / 0.1 + 1` points (151 by default),
  whose cosines are stored for all distances of the target ACF. It may have at most 100000 points.
- **Repeatability**: the function runs on one thread. A seed >= 0 makes the result repeatable on one platform. Since
  the search takes accept/reject decisions, a difference in the last bit of the input or of the math library can give
  another table of the same quality.

## See also:
- [[sos_calc_mse]] (mean squared error of the result)
- [[sos_preset]] (precomputed tables)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 3 || nrhs > 6)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 3)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const arma::vec acf = qd_mex_get_Col<double>(prhs[0], false, "acf");
    const arma::vec dist = qd_mex_get_Col<double>(prhs[1], false, "dist");
    const arma::uvec sizes = qd_mex_get_Col<arma::uword>(prhs[2], false, "sizes");
    const arma::vec fit = (nrhs < 4) ? arma::vec() : qd_mex_get_Col<double>(prhs[3], false, "fit");
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 5) ? nullptr : prhs[4], {}, "flags");
    const arma::sword seed = (nrhs < 6) ? -1 : qd_mex_get_seed(prhs[5]);

    // Wrap optional pointers; the number of passes is known only after the call
    arma::mat spatial_freq, test_dir;
    arma::vec mse_pass;
    arma::vec *p_mse_pass = (nlhs > 1) ? &mse_pass : nullptr;
    arma::mat *p_test_dir = (nlhs > 2) ? &test_dir : nullptr;

    CALL_QD(spatial_freq = quadriga_lib::sos_generate<double>(acf, dist, sizes, fit, flags, seed, p_mse_pass, p_test_dir));

    plhs[0] = qd_mex_copy2matlab(&spatial_freq);
    if (nlhs > 1)
        plhs[1] = qd_mex_copy2matlab(&mse_pass);
    if (nlhs > 2)
        plhs[2] = qd_mex_copy2matlab(&test_dir);
}
