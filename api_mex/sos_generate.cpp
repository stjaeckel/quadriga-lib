// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex_types.hpp"

#include <cmath>

/*!SECTION
Sum-of-sinusoids random number generator
SECTION!*/

/*!MD
# SOS_GENERATE
Find the spatial frequencies of a sum-of-sinusoids generator for a given ACF

- Searches `n_sin` spatial frequencies such that the autocorrelation function (ACF) of the sinusoids,
  `R(dx) = (1/n_sin) · sum_n cos( 2·pi · f_n·dx )`, approximates the target ACF in all directions
- Each sinusoid has a fixed direction and a signed spatial frequency along it. `n_dim = 1`: no direction;
  `n_dim = 2`: directions on the half circle; `n_dim = 3`: directions on the upper hemisphere.
  The flag `'regular'` places them regularly (equally spaced azimuth, spiral lattice, as the test
  directions of [[sos_calc_mse]]); without it, they are drawn at random
- Iteration: in each pass every sinusoid is re-fitted once. Its spatial frequency is chosen to fit the
  residual between the target and the contribution of all other sinusoids along its own direction:
  coarse search over a grid with a spacing of `0.1 / max(dist)`, then a step refinement; with the
  tail term (see below), a second refinement starts at the current spatial frequency. The new spatial frequency is
  kept only if the cost decreases, i.e. the mean squared error over the test directions plus the
  tail term. The iteration stops after a pass that changes nothing or lowers the cost by less than
  a factor of 1e-6 (1e-3 with the tail term), or after 1000 passes
- The flag `'random'` starts from uniformly random spatial frequencies; without it, the set is built up
  sinusoid by sinusoid in the first pass
- Sinusoids with nearly the same spatial frequency look alike inside the range of `dist`, but add up beyond
  it, and the values stay correlated there (see `acf_tail` of [[sos_calc_mse]])
- `n_dim = 1`: the tail term `tail_weight · mean( R(dx)^2 )`, with `dx` from `max(dist)` to
  `50·max(dist)`, lets the ACF fall to an rms of about `1/sqrt( 2·n_sin )`. Set
  `tail_weight = 0` for targets that stay correlated beyond the range, e.g. periodic ones or ones
  with a constant part. `spatial_freq_min` does not help here: sinusoids can collect at
  this limit
- The tail term increases the error inside the range, with the largest relative increase for smooth
  targets such as Gaussian or Bessel (Jakes) ACFs. A smaller `tail_weight` usually reduces this
  increase, but leaves more correlation beyond the range
- `n_dim = 2, 3`: sinusoids with a spatial frequency near zero keep the ACF above zero at all larger
  distances. To prevent this, set `spatial_freq_min`; the tables of [[sos_preset]] use `0.05 / d`
  with the decorrelation distance `d`
- `spatial_freq_min` and `spatial_freq_max` limit the magnitude of the spatial frequency along the direction of each
  sinusoid; by default there is no lower limit, and the upper limit is `15 / max(dist)`
- The search grid has `( spatial_freq_max - spatial_freq_min ) · max(dist) / 0.1 + 1` points, and its cosines are
  stored for all sample points. It must not have more than 100000 points (the default has 151),
  which limits `spatial_freq_max - spatial_freq_min` to less than `10000 / max(dist)`
- The function runs on one thread
- Use enough test directions: with few (e.g. 10) the result fits those directions and is worse
  in others; the predefined tables of [[sos_preset]] were made with 300
- A seed >= 0 makes the result repeatable on one platform. The search takes accept/reject
  decisions, so a difference in the last bit of the input or of the math library can lead to
  another table of equivalent quality

## Usage:
```
[ spatial_freq, ase, test_dir ] = quadriga_lib.sos_generate( acf, dist, n_sin, n_dim, n_dir, ...
    spatial_freq_min, spatial_freq_max, tail_weight, seed, flags );
```

## Inputs:
- **`acf`** — Target ACF; at least 2 elements; `[n_acf]`
- **`dist`** — Sample points of the ACF; must start at 0, increase strictly and be finite; `[n_acf]`
- **`n_sin`** — Number of sinusoids; must be > 0
- **`n_dim`** — Number of dimensions; 1, 2 or 3; default: 3
- **`n_dir`** — Number of test directions; must be > 0; ignored for `n_dim = 1`; default: 10
- **`spatial_freq_min`** — Lower limit of the spatial frequency magnitude; must be >= 0; 0 = none;
  default: 0
- **`spatial_freq_max`** — Upper limit of the spatial frequency magnitude; NaN or <= 0: default `15 / max(dist)`;
  must be larger than `spatial_freq_min`; limited by the size of the search grid, see above;
  default: NaN
- **`tail_weight`** — Weight of the tail term; must be finite and >= 0; 0 = off; only used for
  `n_dim = 1`; default: 0.1
- **`seed`** — Seed; integer from -1 to 2^63-1; -1 seeds from the system random device; default: -1
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default (omitted or `[]`): `{'regular', 'random'}`; `{}` =
  none; a given list replaces the default list
  - `'regular'`: regular directions of the sinusoids; without it, random directions
  - `'random'`: start from random spatial frequencies; without it, build up the set sinusoid by sinusoid

## Outputs:
- **`spatial_freq`** — Spatial frequencies; `[n_sin, n_dim]`
- **`ase`** — Mean squared error over the test directions after each pass, linear scale; does not
  include the tail term and may rise between passes when that is used; `[n_pass, 1]`
- **`test_dir`** — Test directions; `[n_dir, 2]` with columns `{azimuth, elevation}` for
  `n_dim = 3`; `[n_dir, 1]` with the azimuth for `n_dim = 2`; empty for `n_dim = 1`

## See also:
- [[sos_calc_mse]] (error of a spatial-frequency table)
- [[sos_preset]] (precomputed tables)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 3 || nrhs > 10)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 3)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const arma::vec acf = qd_mex_get_Col<double>(prhs[0], false, "acf");
    const arma::vec dist = qd_mex_get_Col<double>(prhs[1], false, "dist");
    const arma::uword n_sin = qd_mex_get_count(prhs[2], "n_sin", 0.0);
    const arma::uword n_dim = (nrhs < 4) ? 3 : qd_mex_get_count(prhs[3], "n_dim", 3.0);
    const arma::uword n_dir = (nrhs < 5) ? 10 : qd_mex_get_count(prhs[4], "n_dir", 10.0);
    const double spatial_freq_min = (nrhs < 6) ? 0.0 : qd_mex_get_scalar<double>(prhs[5], "spatial_freq_min", 0.0);
    const double spatial_freq_max = (nrhs < 7) ? NAN : qd_mex_get_scalar<double>(prhs[6], "spatial_freq_max", NAN);
    const double tail_weight = (nrhs < 8) ? 0.1 : qd_mex_get_scalar<double>(prhs[7], "tail_weight", 0.1);
    const arma::sword seed = (nrhs < 9) ? -1 : qd_mex_get_seed(prhs[8]);
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 10) ? nullptr : prhs[9], {"regular", "random"}, "flags");

    // Wrap optional pointers; the number of passes is known only after the call
    arma::mat spatial_freq, test_dir;
    arma::vec ase;
    arma::vec *p_ase = (nlhs > 1) ? &ase : nullptr;
    arma::mat *p_test_dir = (nlhs > 2) ? &test_dir : nullptr;

    CALL_QD(spatial_freq = quadriga_lib::sos_generate<double>(acf, dist, n_sin, p_ase, p_test_dir, n_dim, n_dir, spatial_freq_min, spatial_freq_max, tail_weight, seed, flags));

    plhs[0] = qd_mex_copy2matlab(&spatial_freq);
    if (nlhs > 1)
        plhs[1] = qd_mex_copy2matlab(&ase);
    if (nlhs > 2)
        plhs[2] = qd_mex_copy2matlab(&test_dir);
}
