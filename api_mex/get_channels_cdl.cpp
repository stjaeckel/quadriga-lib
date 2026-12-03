// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex_types.hpp"

/*!SECTION
Channel generators
SECTION!*/

/*!MD
# GET_CHANNELS_CDL
Generate the channels of a CDL model of TR 38.901 or TR 38.811 with real antenna arrays

- The clustered delay line (CDL) models of 3GPP TR 38.901 clause 7.7.1 for link-level simulations: fixed clusters with
  delays, powers and angles, seen by the given Tx and Rx arrays. Each row of the model table is one path; the LOS path
  is the first one of CDL-D and CDL-E
- Also the NTN-CDL models of TR 38.811 clause 6.9.1 for satellite links, at the satellite elevation of the tables
  (50 degrees) or another one set by `mean_deg` (Notes); the LOS path is the first one of NTN-CDL-C and NTN-CDL-D
- The table is scaled first: K-factor (eq. 7.7.6-1), delays to the RMS delay spread (7.7.3, LOS included), angle
  translation and scaling (7.7.5.1), delay window, power normalisation; rows without power are removed. Then each
  cluster gets 20 rays with a random coupling of their angles and random polarisation phases, drawn anew for each of
  the `n_drop` realisations; the ends can move
- Clause, equation and table numbers without a document are those of TR 38.901

## Usage:
```
[ chan, corr ] = quadriga_lib.get_channels_cdl( tx_array, rx_array, model, center_freq, n_drop, seed, ds_kf, ...
    time_grid, tx_velocity, rx_velocity, tx_orientation, rx_orientation, spread_deg, mean_deg, window, ...
    uplink, normalize, keep_los, scale_rays );
```

## Inputs:
- **`tx_array`** — Tx antenna array, the BS (the departure side of the tables), struct, fields in [[arrayant]],
  `n_tx` ports
- **`rx_array`** — Rx antenna array, the UT (the arrival side), struct, `n_rx` ports
- **`model`** — `'CDL-A'` to `'CDL-E'` of TR 38.901 (D and E have a LOS path), `'NTN-CDL-A'` to `'NTN-CDL-D'` of
  TR 38.811 (C and D have a LOS path)
- **`center_freq`** — Carrier frequency in Hz, > 0; the TR models are meant for 0.5 to 100 GHz (not checked) with a
  bandwidth of up to 2 GHz; default: 3.5e9
- **`n_drop`** — Number of independent realisations, >= 1; default: 1
- **`seed`** — Seed of the random numbers, >= 0; realisation i does not depend on `n_drop`; -1 = system random device;
  default: -1
- **`ds_kf`** — `[ds, kf_dB]`: RMS delay spread in s, > 0 and at most 1e-4 (100 µs), default 100 ns; K-factor in dB, the
  LOS power over the sum of all fading powers (eq. 7.7.6-2), models with a LOS path only, default the model value (CDL-D
  8.98, CDL-E 9.27, NTN-CDL-C 10.0, NTN-CDL-D 7.0 dB); -Inf removes the LOS path (not with `normalize` = false), Inf
  leaves only the LOS path; NaN or missing: default; default: `[]`
- **`time_grid`** — `[T, dt]` in s: snapshots at 0, dt, 2 dt, … up to T; `dt` defaults to 1 ms; `[]` = one snapshot;
  default: `[]`
- **`tx_velocity`**, **`rx_velocity`** — Cartesian velocity `[v_x, v_y, v_z]` of each end in m/s in the GCS (speed and
  direction, not angles), 3 values; the Doppler shift of a ray is positive when the end moves along its departure (Tx)
  or arrival (Rx) direction; default: `[]` (0)
- **`tx_orientation`**, **`rx_orientation`** — Euler angles (bank, tilt, heading) of the arrays in rad, 3 values;
  default: `[]` (0)
- **`spread_deg`** — Cluster angular spreads `[ASD, ASA, ESD, ESA]` in degrees, >= 0 (TR 38.901 Annex A.5): the angles
  are scaled around their mean to reach them; a spread the model cannot reach throws; NaN or missing: not scaled;
  default: `[]`
- **`mean_deg`** — Cluster mean angles `[AOD, AOA, EOD, EOA]` in degrees (eq. 7.7-5); a mean without a spread shifts the
  angles; NaN or missing: the model mean; NTN models: the EOD entry is minus the satellite elevation (Notes); default:
  `[]`
- **`window`** — Delay window `[start, end]` in s, 0 <= start <= end: rows with a scaled delay outside lose their power,
  both limits included (our reading of the brick-wall window of 7.7.1); default: `[]` (none)
- **`uplink`** — Return the uplink (Notes); all inputs still describe the downlink; default: false
- **`normalize`** — true: the path powers sum to 1, LOS included; false: the table powers after the K-factor, also
  after the window; default: true
- **`keep_los`** — Keep the LOS direction while scaling the angles (eq. 7.7-6); models with a LOS path, not with
  `mean_deg` (NTN models: except its EOD entry); default: false
- **`scale_rays`** — Scale the cluster widths (c_ASD, c_ASA, c_ZSD, c_ZSA) by the same factors as the angles; false:
  the widths of the table, as in eq. 7.7-5; default: false

## Outputs:
- **`chan`** — One channel per realisation, struct array `[1, n_drop]`, fields in [[channel]], named
  `'CDL-A_0'`, `'CDL-A_1'`, …:
  - `coeff` and `delay` `[n_rx, n_tx, n_path, n_snap]` (uplink `[n_tx, n_rx, n_path, n_snap]`, with `n_tx` and
    `n_rx` still the ports of `tx_array` and `rx_array`); the TR has one delay per cluster, here the delay of a path
    is the mean over its rays for each port pair and includes the travel time across the arrays, so it can be
    slightly negative
  - `path_gain` `[n_path, n_snap]`: the path powers of the scaled table; `path_angles` `[n_path, 4, n_snap]`: its
    cluster angles in rad, in the channel order `[AOD, EOD, AOA, EOA]`; elevations are not folded and can exceed
    ±90 degrees
  - `tx_pos`, `rx_pos` `[3, n_snap]`: virtual positions that start at the origin and move with the velocities; the
    orientations `[3, n_snap]` and `center_freq`
- **`corr`** — Spatial correlation of each path between the arrays (Notes), complex `[n_pair, n_pair, n_path]`,
  `n_pair = n_rx · n_tx`: R(a, b) = E[h_a · conj(h_b)] over the path power, for the port pairs
  a = `i_rx + n_rx · (i_tx - 1)` (1-based) of the downlink, also with `uplink`; the input `corr` of
  [[get_channels_tdl]]; computed only when requested

## Example:
```
bs = quadriga_lib.generate_antenna( '3gpp', 10, 3.5e9, [], [4, 4], [], [3, 1] );
ut = quadriga_lib.generate_antenna( 'xpol' );

% CDL-C, 300 ns, 100 realisations over 10 ms, UT at 10 m/s
chan = quadriga_lib.get_channels_cdl( bs, ut, 'CDL-C', 3.5e9, 100, 1, 300e-9, [10e-3, 1e-3], [], ...
    [10, 0, 0] );

% CDL-D with K = 12 dB and an ASD of 5 degrees, LOS direction kept
chan = quadriga_lib.get_channels_cdl( bs, ut, 'CDL-D', 3.5e9, 1, 1, [100e-9, 12], [], [], [], [], [], ...
    5, [], [], false, true, true );

% NTN-CDL-C seen at a satellite elevation of 70 degrees instead of the 50 degrees of the table
chan = quadriga_lib.get_channels_cdl( bs, ut, 'NTN-CDL-C', 3.5e9, 1, 1, 50e-9, [], [], [], [], [], ...
    [], [NaN, NaN, -70] );

% TDL-C with the spatial correlation of CDL-C between these arrays (32 x 2 ports)
[ ~, R ] = quadriga_lib.get_channels_cdl( bs, ut, 'CDL-C', 3.5e9, 1, 1, 300e-9 );
chan = quadriga_lib.get_channels_tdl( 'TDL-C', 32, 2, 3.5e9, 1, 1, 300e-9, [1, 1e-3], 10, 0, R );
```

## Notes:
- **Rays** (7.7.1 steps 1 to 4): a fading row has 20 rays of equal power at the offsets of Table 7.5-3 times the
  cluster widths, without sub-clusters. The LOS path is one ray without a random phase, so it is the same in all
  realisations. Rays continue over the poles: an elevation beyond 90 degrees is the same direction on the other side
- **K-factor**: a large K stretches the delays, e.g. at 60 dB and 100 ns the last CDL-D delay is 416 µs.
  [[calc_rician_k_factor]] counts all power at the LOS delay as LOS, also the fading row at delay 0 of CDL-D and CDL-E,
  and needs the distance of the ends, which the virtual positions do not have
- **Uplink**: the transposed downlink (the same realisation with the same seed, the same Doppler shift), with the ends
  swapped in all members. Keep the BS as `tx_array` and set `uplink`; swapping the arrays instead also swaps the angles
  of the model, which is not the reciprocal channel
- **NTN** (TR 38.811 clause 6.9.1): the NTN-CDL tables hold a satellite elevation α = 50 degrees; the EOD entry of
  `mean_deg` sets another as -α (0 < α <= 90 degrees):
  - Departures: all at AOD 0 and EOD -α (TR 38.811 eq. 6.9-1), without a departure spread, so an ASD or ESD in
    `spread_deg` other than 0 throws
  - Arrivals: all elevations, the LOS included, move by α - 50 degrees after the other steps (TR 38.811 eq. 6.9-2),
    e.g. 20 degrees higher at α = 70 degrees, where the LOS arrives at 70 degrees without a ZSA request or with
    `keep_los`. A given EOA mean is the final mean, without the shift (read literally, the equation would also
    subtract α - 50 degrees from it)
  - Poles: TR 38.811 mirrors a ZOA beyond 180 degrees (360 degrees - ZOA); here the rays continue over the pole as for
    TR 38.901, e.g. above a satellite elevation of about 73 degrees the cluster-2 arrivals of NTN-CDL-A pass the zenith
    (ZOA < 0), which the TR 38.811 rule does not cover, and below a satellite elevation of about 44 degrees, cluster 4
    of NTN-CDL-B passes the nadir, where the mirror rule of TR 38.811 gives another direction
  - DS, ASA, ZSA and K for a band, scenario and elevation come from TR 38.811 clause 6.7.2
  - A moving satellite gives its Doppler shift through `tx_velocity`, e.g. [v_sat · R / (R + h), 0, 0] for the value
    of TR 38.811 clause 6.9.2 (Notes of [[get_channels_tdl]])
- **Spatial correlation** `corr`: the exact mean of h · h^H / P over the random coupling and phases of the rays
  - Fading paths: for each pair of polarisations, the Kronecker product of the Tx and the Rx port covariances over the
    ray directions of the cluster, the cross-polar pairs weighted by 1 / XPR. The diagonal holds the array gains, so it
    is not 1 in general
  - LOS path: vec(l) · vec(l)^H, with l the LOS coefficients of the first snapshot over the square root of the LOS power
  - `corr` does not depend on `n_drop`, `seed`, `time_grid` or the velocities and needs n_pair² · n_path · 16 bytes,
    e.g. 25 MB for 64 x 4 ports and CDL-C
- **CDL to TDL**: [[get_channels_tdl]] with the TDL of the same letter and the same `ds_kf` and `window` takes
  `corr` as it is (Example). Its paths then have the spatial covariance of the CDL model with these arrays, but the
  classical Doppler spectrum instead of that of the cluster directions, and one delay per path
  - Models with a LOS path: also pass l of a downlink call as `los_matrix`,
    `l = chan(1).coeff(:,:,1,1) / sqrt( chan(1).path_gain(1,1) )`; without it, the LOS path lacks the array gains and
    the K-factor of the port pairs is wrong
  - Fixed profile, such as TDLA30 from CDL-A: pass the mean of the fading slices weighted by their path powers,
    `p = chan(1).path_gain(:,1); R1 = sum( corr .* reshape( p, 1, 1, [] ), 3 ) / sum( p );` (from a model with a
    LOS path: without its first slice)

## See also:
- [[channel]] (the fields of the channels)
- [[freq_response]] (frequency response of the channels at given subcarriers)
- [[get_channels_tdl]] (the TDL models without antenna arrays)
- [[get_channels_tr38901]] (channels of the TR 38.901 scenarios with a network layout)
- [[channel_reverse]] (the uplink)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 3 || nrhs > 19)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 2)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const auto tx_array = qd_mex_struct2arrayant(prhs[0], false, false, "tx_array");
    const auto rx_array = qd_mex_struct2arrayant(prhs[1], false, false, "rx_array");
    const std::string model = qd_mex_get_string(prhs[2], "", "model");
    const double center_freq = (nrhs < 4) ? 3.5e9 : qd_mex_get_scalar<double>(prhs[3], "center_freq", 3.5e9);
    const arma::uword n_drop = (nrhs < 5) ? 1 : qd_mex_get_scalar<arma::uword>(prhs[4], "n_drop", 1);
    const arma::sword seed = (nrhs < 6) ? -1 : (arma::sword)qd_mex_get_seed(prhs[5], "seed");
    const arma::vec ds_kf = qd_mex_layout_vec(nrhs, prhs, 6, "ds_kf");
    const arma::vec time_grid = qd_mex_layout_vec(nrhs, prhs, 7, "time_grid");
    const arma::vec tx_velocity = qd_mex_layout_vec(nrhs, prhs, 8, "tx_velocity");
    const arma::vec rx_velocity = qd_mex_layout_vec(nrhs, prhs, 9, "rx_velocity");
    const arma::vec tx_orientation = qd_mex_layout_vec(nrhs, prhs, 10, "tx_orientation");
    const arma::vec rx_orientation = qd_mex_layout_vec(nrhs, prhs, 11, "rx_orientation");
    const arma::vec spread_deg = qd_mex_layout_vec(nrhs, prhs, 12, "spread_deg");
    const arma::vec mean_deg = qd_mex_layout_vec(nrhs, prhs, 13, "mean_deg");
    const arma::vec window = qd_mex_layout_vec(nrhs, prhs, 14, "window");
    const bool uplink = (nrhs < 16) ? false : qd_mex_get_scalar<bool>(prhs[15], "uplink", false);
    const bool normalize = (nrhs < 17) ? true : qd_mex_get_scalar<bool>(prhs[16], "normalize", true);
    const bool keep_los = (nrhs < 18) ? false : qd_mex_get_scalar<bool>(prhs[17], "keep_los", false);
    const bool scale_rays = (nrhs < 19) ? false : qd_mex_get_scalar<bool>(prhs[18], "scale_rays", false);

    std::vector<quadriga_lib::channel<double>> chan;
    arma::cx_cube corr;
    CALL_QD(chan = quadriga_lib::get_channels_cdl(tx_array, rx_array, model, center_freq, n_drop, seed, ds_kf, time_grid,
                                                  tx_velocity, rx_velocity, tx_orientation, rx_orientation, spread_deg,
                                                  mean_deg, window, uplink, normalize, keep_los, scale_rays,
                                                  (nlhs > 1) ? &corr : nullptr));
    plhs[0] = qd_mex_channel2struct(chan);
    if (nlhs > 1)
        plhs[1] = qd_mex_copy2matlab(&corr);
}
