// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_generators.hpp"
#include "qd_helpers_channel.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

/*!SECTION
Channel generators
SECTION!*/

/*!MD
# get_channels_cdl
Generate the channels of a CDL model of TR 38.901 or TR 38.811 with real antenna arrays

- The clustered delay line (CDL) models of 3GPP TR 38.901 clause 7.7.1 for link-level simulations: fixed clusters with
  delays, powers and angles, seen by the given Tx and Rx arrays. Each row of the model table is one path; the LOS path
  is the first one of CDL-D and CDL-E
- Also the NTN-CDL models of TR 38.811 clause 6.9.1 for satellite links, at the satellite elevation of the tables
  (50 degrees) or another one set by `mean_deg` (Notes); the LOS path is the first one of NTN-CDL-C and NTN-CDL-D
- The table is scaled first: K-factor (eq. 7.7.6-1), delays to the RMS delay spread (7.7.3, LOS included), angle
  translation and scaling (7.7.5.1), delay window, power normalization; rows without power are removed. Then each
  cluster gets 20 rays with a random coupling of their angles and random polarization phases, drawn anew for each of
  the `n_drop` realizations; the ends can move
- Clause, equation and table numbers without a document are those of TR 38.901

## Declaration:
```
std::vector<channel<double>> quadriga_lib::get_channels_cdl(
    const arrayant<double> &tx_array,
    const arrayant<double> &rx_array,
    const std::string &model,
    double center_freq = 3.5e9,
    arma::uword n_drop = 1,
    arma::sword seed = -1,
    const flag_list &flags = {},
    const double_list &ds_kf = {},
    const double_list &time_grid = {},
    const double_mat &tx_velocity = {},
    const double_mat &rx_velocity = {},
    const double_mat &tx_orientation = {},
    const double_mat &rx_orientation = {},
    const double_list &spread_deg = {},
    const double_list &mean_deg = {},
    const double_list &window = {},
    arma::cx_cube *corr = nullptr);
```

## Inputs:
- **`tx_array`** — Tx antenna array ([[arrayant]]) with `n_tx` ports: the BS, the departure side of the tables
- **`rx_array`** — Rx antenna array ([[arrayant]]) with `n_rx` ports: the UT, the arrival side
- **`model`** — `"CDL-A"` to `"CDL-E"` of TR 38.901 (D and E have a LOS path), `"NTN-CDL-A"` to `"NTN-CDL-D"` of
  TR 38.811 (C and D have a LOS path)
- **`center_freq`** *(optional)* — Center frequency in Hz, > 0; the TR models are meant for 0.5 to 100 GHz (not checked)
  with a bandwidth of up to 2 GHz
- **`n_drop`** *(optional)* — Number of independent realizations, >= 1
- **`seed`** *(optional)* — Seed of the random numbers, >= 0; -1: drawn from the system random device; realization i
  does not depend on `n_drop`, the arrays, their orientations or the velocities, so other antennas see the same rays
- **`flags`** *(optional)* — Options ([usage notes](cpp_api.html#sec-general-usage-notes)); default: none
  - `"uplink"`: return the uplink (Notes); all inputs still describe the downlink
  - `"raw"`: the table powers after the K-factor, also after the window; without it, the path powers sum to 1, LOS
    included
  - `"keeplos"`: keep the LOS direction while scaling the angles (eq. 7.7-6); models with a LOS path, not with
    `mean_deg` (NTN models: except its EOD entry)
  - `"scale"`: scale the cluster widths (c_ASD, c_ASA, c_ZSD, c_ZSA) by the same factors as the angles; without it,
    the widths of the table, as in eq. 7.7-5
- **`ds_kf`** *(optional)* — `{ds, kf_dB}`: RMS delay spread in s, > 0 and at most 1e-4 (100 µs), default 100 ns;
  K-factor in dB, the LOS power over the sum of all fading powers (eq. 7.7.6-2), models with a LOS path only, default
  the model value (CDL-D 8.98, CDL-E 9.27, NTN-CDL-C 10.0, NTN-CDL-D 7.0 dB); -Inf removes the LOS path (not
  with `"raw"`), Inf leaves only the LOS path; NaN or missing: default
- **`time_grid`** *(optional)* — Time steps; omitted = one snapshot; `{observation_time, update_interval}`:
  - `observation_time`: duration in s, >= 0; snapshots every `update_interval` from 0 to at most this time
  - `update_interval`: time between snapshots in s, > 0; default: 1 ms
- **`tx_velocity`**, **`rx_velocity`** *(optional)* — Cartesian velocity `[v_x, v_y, v_z]` of each end in m/s in the
  GCS (speed and direction, not angles), `[3, 1]`; the Doppler shift of a ray is positive when the end moves along its
  departure (Tx) or arrival (Rx) direction; omitted = 0
- **`tx_orientation`**, **`rx_orientation`** *(optional)* — Tx and Rx orientation (bank, tilt, heading) in rad; omitted:
  (0, 0, 0); `[3, 1]`
- **`spread_deg`** *(optional)* — Cluster angular spreads `{ASD, ASA, ESD, ESA}` in degrees, >= 0 (TR 38.901 Annex A.5;
  definition `"38.901"` of [[calc_angular_spread]]): the angles are scaled around their mean to reach them;
  a spread the model cannot reach throws; NaN or missing: not scaled
- **`mean_deg`** *(optional)* — Cluster mean angles `{AOD, AOA, EOD, EOA}` in degrees (eq. 7.7-5); a mean without a
  spread shifts the angles; NaN or missing: the model mean; NTN models: the EOD entry is minus the satellite elevation
  (Notes)
- **`window`** *(optional)* — Delay window `{start, end}` in s, 0 <= start <= end: rows with a scaled delay outside
  lose their power, both limits included (our reading of the brick-wall window of 7.7.1); omitted = none

## Output:
- **`corr`** *(optional)* — Spatial correlation of each path between the antenna arrays (Notes),
  `[n_pair, n_pair, n_path]`, `n_pair = n_rx · n_tx`: $R(a, b) = \mathrm{E}[h_a h_b^*]$ over the path power, for the
  port pairs a = `i_rx + n_rx · i_tx` (0-based) of the downlink, also with `"uplink"`; the input `corr` of
  [[get_channels_tdl]]; omitted = not computed

## Returns:
- One [[channel]] per realization, `[n_drop]`, named `"CDL-A_0"`, `"CDL-A_1"`, …:
  - `coeff` and `delay` per snapshot `[n_rx, n_tx, n_path]` (uplink `[n_tx, n_rx, n_path]`, with `n_tx` and `n_rx`
    still the ports of `tx_array` and `rx_array`); the TR has one delay per cluster, here the delay of a path is the
    mean over its rays for each port pair and includes the travel time across the arrays, so it can be slightly
    negative
  - `path_gain` `[n_path]`: the path powers of the scaled table; `path_angles` `[n_path, 4]`: its cluster angles in
    rad, in the channel order `{AOD, EOD, AOA, EOA}`; elevations are not folded and can exceed ±90 degrees
  - `tx_pos`, `rx_pos` `[3, n_snap]`: virtual positions that start at the origin and move with the velocities; the
    orientations `[3, n_snap]` and `center_freq`

## Example:
```
const auto bs = quadriga_lib::generate_antenna<double>("3gpp", 10.0, 3.5e9, {}, {4, 4}, {}, {3, 1});
const auto ut = quadriga_lib::generate_antenna<double>("xpol");

// CDL-C, 300 ns, 100 realizations over 10 ms, UT at 10 m/s
auto chan = quadriga_lib::get_channels_cdl(bs, ut, "CDL-C", 3.5e9, 100, 1, {}, {300e-9}, {10e-3, 1e-3},
                                           {}, {10.0, 0.0, 0.0});

// CDL-D with K = 12 dB and an ASD of 5 degrees, LOS direction kept
auto c2 = quadriga_lib::get_channels_cdl(bs, ut, "CDL-D", 3.5e9, 1, 1, "keeplos", {100e-9, 12.0}, {}, {},
                                         {}, {}, {}, {5.0});

// NTN-CDL-C seen at a satellite elevation of 70 degrees instead of the 50 degrees of the table
auto c3 = quadriga_lib::get_channels_cdl(bs, ut, "NTN-CDL-C", 3.5e9, 1, 1, {}, {50e-9}, {}, {}, {}, {},
                                         {}, {}, {arma::datum::nan, arma::datum::nan, -70.0});

// TDL-C with the spatial correlation of CDL-C between these arrays (32 x 2 ports)
arma::cx_cube R;
quadriga_lib::get_channels_cdl(bs, ut, "CDL-C", 3.5e9, 1, 1, {}, {300e-9}, {}, {}, {}, {}, {}, {}, {},
                               {}, &R);
auto c4 = quadriga_lib::get_channels_tdl("TDL-C", 32, 2, 3.5e9, 1, 1, {}, {300e-9},
                                         {1.0, 1e-3}, {10.0}, R);
```

## Notes:
- **Rays** (7.7.1 steps 1 to 4): a fading row has 20 rays of equal power at the offsets of Table 7.5-3 times the
  cluster widths, without sub-clusters. The LOS path is one ray without a random phase, so it is the same in all
  realizations. Rays continue over the poles: an elevation beyond 90 degrees is the same direction on the other side
- **K-factor**: a large K stretches the delays, e.g. at 60 dB and 100 ns the last CDL-D delay is 416 µs.
  [[calc_k_factor]] counts all power at the LOS delay as LOS, also the fading row at delay 0 of CDL-D and CDL-E,
  unless only the LOS ray is LOS (flag `"first"`); it needs the distance of the ends, which the virtual positions do not
  have
- **Uplink**: the transposed downlink (the same realization with the same seed, the same Doppler shift), with the ends
  swapped in all members. Keep the BS as `tx_array` and set `"uplink"`; swapping the arrays instead also swaps the
  angles of the model, which is not the reciprocal channel
- **NTN** (TR 38.811 clause 6.9.1): the NTN-CDL tables hold a satellite elevation α = 50 degrees; the EOD entry of
  `mean_deg` sets another as -α (0 < α <= 90 degrees):
  - Departures: all at AOD 0 and EOD -α (TR 38.811 eq. 6.9-1), without a departure spread, so an ASD or ESD in
    `spread_deg` other than 0 throws
  - Arrivals: all elevations, the LOS included, move by α - 50 degrees after the other steps (TR 38.811 eq. 6.9-2),
    e.g. 20 degrees higher at α = 70 degrees, where the LOS arrives at 70 degrees without a ZSA request or with
    `"keeplos"`. A given EOA mean is the final mean, without the shift (read literally, the equation would also
    subtract α - 50 degrees from it)
  - Poles: TR 38.811 mirrors a ZOA beyond 180 degrees (360 degrees - ZOA); here the rays continue over the pole as for
    TR 38.901, e.g. above a satellite elevation of about 73 degrees the cluster-2 arrivals of NTN-CDL-A pass the zenith
    (ZOA < 0), which the TR 38.811 rule does not cover, and below a satellite elevation of about 44 degrees, cluster 4
    of NTN-CDL-B passes the nadir, where the mirror rule of TR 38.811 gives another direction
  - DS, ASA, ZSA and K for a band, scenario and elevation come from TR 38.811 clause 6.7.2
  - A moving satellite gives its Doppler shift through `tx_velocity`, e.g. [v_sat · R / (R + h), 0, 0] for the value
    of TR 38.811 clause 6.9.2 (Notes of [[get_channels_tdl]])
- **Spatial correlation** `corr`: the exact mean of h · h^H / P over the random coupling and phases of the rays
  - Fading paths: for each pair of polarizations, the Kronecker product of the Tx and the Rx port covariances over the
    ray directions of the cluster, the cross-polar pairs weighted by 1 / XPR. The diagonal holds the array gains, so it
    is not 1 in general
  - LOS path: vec(l) · vec(l)^H, with l the LOS coefficients of the first snapshot over the square root of the LOS power
  - `corr` does not depend on `n_drop`, `seed`, `time_grid` or the velocities and needs n_pair² · n_path · 16 bytes,
    e.g. 25 MB for 64 x 4 ports and CDL-C
- **CDL to TDL**: [[get_channels_tdl]] with the TDL of the same letter and the same `ds_kf` and `window` takes
  `corr` as it is (Example). Its paths then have the spatial covariance of the CDL model with these arrays, but the
  classical Doppler spectrum instead of that of the cluster directions, and one delay per path
  - Models with a LOS path: also pass l of a downlink call as `los_matrix`,
    `chan[0].coeff[0].slice(0) / std::sqrt(chan[0].path_gain[0][0])`; without it, the LOS path lacks the array gains
    and the K-factor of the port pairs is wrong
  - Fixed profile, such as TDLA30 from CDL-A: pass one slice `[n_pair, n_pair, 1]`, the mean of the slices of the
    fading paths weighted by their `path_gain`

## See also:
- [[channel]] (the returned objects)
- [[freq_response]] (frequency response of the channels at given subcarriers)
- [[get_channels_tdl]] (the TDL models without antenna arrays)
- [[get_channels_tr38901]] (channels of the TR 38.901 scenarios with a network layout)
- [[channel_reverse]] (the uplink)
MD!*/

std::vector<quadriga_lib::channel<double>> quadriga_lib::get_channels_cdl(const arrayant<double> &tx_array, const arrayant<double> &rx_array,
                                                                         const std::string &model, double center_freq, arma::uword n_drop,
                                                                         arma::sword seed, const flag_list &flags, const double_list &ds_kf,
                                                                         const double_list &time_grid,
                                                                         const double_mat &tx_velocity, const double_mat &rx_velocity,
                                                                         const double_mat &tx_orientation, const double_mat &rx_orientation,
                                                                         const double_list &spread_deg, const double_list &mean_deg,
                                                                         const double_list &window, arma::cx_cube *corr)
{
    flags.check({"uplink", "raw", "keeplos", "scale"});
    const bool uplink = flags.has("uplink"), normalize = !flags.has("raw"), keep_los = flags.has("keeplos"),
               scale_rays = flags.has("scale");
    qd_arrayant_check_tx_rx(tx_array, rx_array);
    if (!std::isfinite(center_freq) || center_freq <= 0.0)
        throw std::invalid_argument("Input 'center_freq' must be finite and > 0.");
    if (n_drop == 0)
        throw std::invalid_argument("Input 'n_drop' must be at least 1.");
    if (seed < -1)
        throw std::invalid_argument("Input 'seed' must be >= 0, or -1 for the system random device.");
    const arma::vec times = qd_time_grid(time_grid.vec());
    auto xyz = [](const double_mat &x, const char *name) // Empty or 3 finite values
    {
        const arma::mat m = x.view<double>();
        if (m.n_elem != 0 && (m.n_elem != 3 || (m.n_rows != 1 && m.n_cols != 1) || !m.is_finite()))
            throw std::invalid_argument("Input '" + std::string(name) + "' must be empty or hold 3 finite values, [3, 1] or [1, 3].");
        return m.n_elem == 0 ? arma::vec() : arma::vec(m.memptr(), 3);
    };
    const arma::vec tx_v = xyz(tx_velocity, "tx_velocity"), rx_v = xyz(rx_velocity, "rx_velocity");
    const arma::vec tx_o = xyz(tx_orientation, "tx_orientation"), rx_o = xyz(rx_orientation, "rx_orientation");

    const qd_link_level_table t = qd_link_level_get_table(model, false, ds_kf.vec(), {}, {}, {}, spread_deg.vec(), mean_deg.vec(),
                                                          window.vec(), normalize, keep_los, scale_rays);
    std::vector<channel<double>> out = qd_link_level_cdl(tx_array, rx_array, t, center_freq, n_drop, seed, times, tx_v, rx_v, tx_o, rx_o, corr);
    for (arma::uword i = 0; i < n_drop; ++i)
    {
        if (uplink)
            channel_reverse(out[i]);
        out[i].name = model + "_" + std::to_string(i); // After the reversal, which swaps the two parts of a name
    }
    return out;
}
