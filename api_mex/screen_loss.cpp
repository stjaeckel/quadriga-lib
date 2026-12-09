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
# SCREEN_LOSS
Loss of rays by rectangular screens near the receiver

- People, vehicles and other objects near a terminal block some of its rays. This function computes the loss of each ray
  by rectangular screens with the knife-edge model of blockage model B (TR 38.901 clause 7.6.4.2, eqs. (7.6-29) and
  (7.6-30)), per screen and frequency, and sums the losses of all screens in dB
- The screens model the blockers (Table 7.6.4.2-5); their positions, sizes and motion are inputs of the caller
- Pass the result as `ray_loss_dB` to [[gbsm_channel]], one column per snapshot (Notes)

## Usage:
```
loss_dB = quadriga_lib.screen_loss( center_freq, tx_pos, rx_pos, aoa, eoa, screen_pos, ...
    screen_size, path_type, lbs_pos );
```

## Inputs:
- **`center_freq`** — Carrier frequencies in [Hz], finite and > 0; `[n_freq]`
- **`tx_pos`** — Tx position in [m]; used by LOS rays; `[3, 1]`
- **`rx_pos`** — Rx position in [m]; `[3, 1]`
- **`aoa`**, **`eoa`** — Azimuth and elevation of arrival in [rad], GCS; not used by LOS rays; `[n_ray]`
- **`screen_pos`** — Screen centers in [m]; `[3, n_screen]`, `n_screen = 0` allowed; one screen also `[1, 3]`
- **`screen_size`** — Width and height of each screen in [m], finite and > 0; `[2, n_screen]`; one screen also `[1, 2]`
- **`path_type`** — Path type, 0 = LOS, 1 = GR, 2 = NLOS; `[n_ray]`; default: all NLOS
- **`lbs_pos`** — Last-bounce scatterer positions in [m], one column per ray as the path data of [[ssf_paths]] and
  [[channel]]; columns of LOS rays are not used; `[3, n_ray]`; default: the plane-wave form of the TR

## Outputs:
- **`loss_dB`** — Loss in [dB], >= 0 (used by [[gbsm_channel]] as `ray_loss_dB`); `[n_ray, n_freq]`

## Notes:
- **Geometry**: each screen is turned about its center to face the ray, with horizontal top and bottom edges. The edge
  distances are those of the screen center in ray coordinates: along the direction from the Rx toward the source of the
  ray (`aoa`, `eoa`), horizontal across it (along `(-sin(aoa), cos(aoa), 0)`, also for a vertical ray), and
  perpendicular to both
- **Path types**: LOS rays (`path_type` 0) arrive from the Tx, whatever `aoa` and `eoa` say (e.g. angles of ray data at
  other positions), and use the path difference over both ends with the Tx as the source.
  NLOS and GR rays use, as in the TR, the distance to the receiver only (a plane wave: screens beyond the last scatterer
  also attenuate), or with `lbs_pos` the path difference over both ends with their last-bounce scatterer as the source
  (GR: the specular point). GR rays are not covered by the TR. A screen behind the receiver, and in the two-end forms
  one beyond the source, gives no loss
- **Use with [[gbsm_channel]]**: per snapshot, `center_freq` = `rays.center_freq(i_freq)`, the snapshot
  positions as `tx_pos`, `rx_pos`, and as angles `rays.aoa`, `rays.eoa` (`'phase'`) or the angles of [[ssf_paths]] at
  the snapshot (`'drift'`; its rows are the kept rays, placed with `ray_ind`); `lbs_pos` from `rays.lbs_pos` after
  [[ssf_scatterers]] or from `ssf_paths` (`'drift'` only; empty: plane wave), in the order of the angles; the column is
  one snapshot of `ray_loss_dB`
- **Screens near the transmitter**: exchange the ends (departure angles, positions, `fbs_pos` for `lbs_pos`)
- **Errors**: raises an error for invalid input

## See also:
- [[gbsm_channel]] (applies the loss per ray and snapshot)
- [[ssf_paths]] (arrival angles at moved positions)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 7 || nrhs > 9)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 1)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const arma::vec center_freq = qd_mex_get_Col<double>(prhs[0], false, "center_freq");
    const arma::mat tx_pos = qd_mex_get_Mat<double>(prhs[1], false, "tx_pos");
    const arma::mat rx_pos = qd_mex_get_Mat<double>(prhs[2], false, "rx_pos");
    const arma::vec aoa = qd_mex_get_Col<double>(prhs[3], false, "aoa");
    const arma::vec eoa = qd_mex_get_Col<double>(prhs[4], false, "eoa");
    const arma::mat screen_pos = qd_mex_get_Mat<double>(prhs[5], false, "screen_pos");
    const arma::mat screen_size = qd_mex_get_Mat<double>(prhs[6], false, "screen_size");
    const arma::u32_vec path_type =
        (nrhs < 8) ? arma::u32_vec() : qd_mex_get_Col<unsigned>(prhs[7], false, "path_type");
    const arma::mat lbs_pos = (nrhs < 9) ? arma::mat() : qd_mex_get_Mat<double>(prhs[8], false, "lbs_pos");

    arma::mat loss_dB;
    CALL_QD(loss_dB = quadriga_lib::screen_loss(center_freq, tx_pos, rx_pos, aoa, eoa, screen_pos, screen_size,
                                                path_type, lbs_pos));
    plhs[0] = qd_mex_copy2matlab(&loss_dB);
}
