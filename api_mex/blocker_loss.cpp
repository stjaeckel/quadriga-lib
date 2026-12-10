// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex.hpp"

/*!SECTION
Geometry-based stochastic model
SECTION!*/

/*!MD
# BLOCKER_LOSS
Loss of arrival directions by blockers around the receiver

- People and vehicles near a terminal, and the user's own body, block some directions of arrival. This function computes
  the loss of each direction with blockage model A (TR 38.901 clause 7.6.4.1): the knife-edge loss of eqs. (7.6-22) to
  (7.6-27) for rectangular angular regions around the receiver, and 30 dB inside a self-blocking region
- The regions are inputs of the caller; in a layout, [[init_link_states]] with the flags `'blockage'` and `'selfblock'`
  draws them
- Pass the result as `ray_loss_dB` to [[gbsm_channel]], one column per snapshot

## Usage:
```
loss_dB = quadriga_lib.blocker_loss( center_freq, aoa, eoa, blockers, self_region, heading, src_dist );
```

## Inputs:
- **`center_freq`** — Carrier frequencies in [Hz], finite and > 0; `[n_freq]`
- **`aoa`**, **`eoa`** — Azimuth and elevation of arrival in [rad], GCS; `[n_dir]`
- **`blockers`** — Blocker regions in the GCS, one column per blocker; `[5, n_blocker]`, `n_blocker = 0` allowed; one blocker also `[1, 5]`;
  `[azimuth, elevation, width, height, distance]`:
  - `azimuth`: of the center in [rad]
  - `elevation`: of the center in [rad]
  - `width`: azimuth span in [rad], > 0 and < 60°
  - `height`: elevation span in [rad], > 0 and < 60°
  - `distance`: from the receiver in [m], > 0
- **`self_region`** — Self-blocking region in the user frame (TR 38.901 Table 7.6.4.1-1); default: `[]` = none;
  `[azimuth, elevation, width, height]`:
  - `azimuth`: of the center in [rad], relative to `heading`; portrait 260°, landscape 40°
  - `elevation`: of the center in [rad]; portrait -10°, landscape -20°
  - `width`: azimuth span in [rad], in (0, 360°]; portrait 120°, landscape 160°
  - `height`: elevation span in [rad], in (0, 180°]; portrait 80°, landscape 75°
- **`heading`** — Heading of the receiver in [rad]; turns the self-blocking region; default: 0
- **`src_dist`** — Distance from the receiver to the source of each direction in [m] (e.g. the last-bounce
  scatterer), > 0, Inf allowed; `[n_dir]`; default: `[]` = the plane wave of the TR

## Outputs:
- **`loss_dB`** — Loss in [dB], >= 0 (used by [[gbsm_channel]] as `ray_loss_dB`); `[n_dir, n_freq]`

## Example:
```
% One blocker 10 m away at 30° azimuth, 10° wide and 5° high; arrivals across it at 28 GHz
d = pi / 180;
blk = [ 30 * d; 0; 10 * d; 5 * d; 10 ];
loss = quadriga_lib.blocker_loss( 28e9, ( 15 : 45 )' * d, zeros( 31, 1 ), blk );
```

## Notes:
- **Blockers**: a direction within the full span around the center (`|Δazimuth| < width`, `|Δelevation| < height`)
  gets the loss of eq. (7.6-22) with the signs of Table 7.6.4.1-3; elsewhere 0 dB. Azimuth differences wrap at ±180°
- **Source distance**: the TR assumes a plane wave, i.e. the path difference `r (1/cos A - 1)` of an edge at angle `A`.
  With `src_dist` = `D`, the path difference is that of the edge at distance `r` and a source at `D`; a blocker
  at or beyond the source (`D <= r`) gives no loss; `D` = Inf gives the TR value
- **Self-blocking**: 30 dB inside the region; the region turns with the heading only, not with tilt or bank, since
  the body stays upright when the device is tilted (library choice; the TR defines the region in the UT LCS)
- **Sum**: the losses of all regions add in dB (library choice; the TR states this for model B only)
- **Errors**: raises an error for invalid input

## See also:
- [[screen_loss]] (blockage model B)
- [[gbsm_channel]] (applies the loss per ray and snapshot)
- [[init_link_states]] (blockage in a layout)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 4 || nrhs > 7)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 1)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const arma::vec center_freq = qd_mex_get_Col<double>(prhs[0], false, "center_freq");
    const arma::vec aoa = qd_mex_get_Col<double>(prhs[1], false, "aoa");
    const arma::vec eoa = qd_mex_get_Col<double>(prhs[2], false, "eoa");
    const arma::mat blockers = qd_mex_get_Mat<double>(prhs[3], false, "blockers");
    const arma::vec self_region = (nrhs < 5) ? arma::vec() : qd_mex_get_Col<double>(prhs[4], false, "self_region");
    const double heading = (nrhs < 6) ? 0.0 : qd_mex_get_scalar<double>(prhs[5], "heading", 0.0);
    const arma::vec src_dist = (nrhs < 7) ? arma::vec() : qd_mex_get_Col<double>(prhs[6], false, "src_dist");

    arma::mat loss_dB;
    CALL_QD(loss_dB = quadriga_lib::blocker_loss(center_freq, aoa, eoa, blockers, self_region, heading, src_dist));
    plhs[0] = qd_mex_copy2matlab(&loss_dB);
}
