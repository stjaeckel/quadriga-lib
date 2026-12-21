// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python_types.hpp"

/*!SECTION
Channel generators
SECTION!*/

/*!MD
# channel.cdl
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

## Usage:
```
chan = quadriga_lib.channel.cdl( tx_array, rx_array, model, center_freq, *, n_drop, seed, flags, ds_kf, \
    time_grid, tx_velocity, rx_velocity, tx_orientation, rx_orientation, spread_deg, mean_deg, window, \
    return_corr, stack, strict )

# With the spatial correlation
chan, corr = quadriga_lib.channel.cdl( ..., return_corr=True )
```

## Inputs:
- **`tx_array`** — Tx antenna array ([[arrayant]]) with `n_tx` ports: the BS, the departure side of the tables
- **`rx_array`** — Rx antenna array ([[arrayant]]) with `n_rx` ports: the UT, the arrival side
- **`model`** — `"CDL-A"` to `"CDL-E"` of TR 38.901 (D and E have a LOS path), `"NTN-CDL-A"` to `"NTN-CDL-D"` of
  TR 38.811 (C and D have a LOS path)
- **`center_freq`** — Center frequency in Hz, > 0; the TR models are meant for 0.5 to 100 GHz (not checked) with a
  bandwidth of up to 2 GHz; default: 3.5e9
- **`n_drop`** — Number of independent realizations, >= 1; default: 1
- **`seed`** — Seed of the random numbers, >= 0; -1: drawn from the system random device; realization i does not depend
  on `n_drop`, the arrays, their orientations or the velocities, so other antennas see the same rays; default: -1
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  none
  - `"uplink"`: return the uplink (Notes); all inputs still describe the downlink
  - `"raw"`: the table powers after the K-factor, also after the window; without it, the path powers sum to 1, LOS
    included
  - `"keeplos"`: keep the LOS direction while scaling the angles (eq. 7.7-6); models with a LOS path, not with
    `mean_deg` (NTN models: except its EOD entry)
  - `"scale"`: scale the cluster widths (c_ASD, c_ASA, c_ZSD, c_ZSA) by the same factors as the angles; without it,
    the widths of the table, as in eq. 7.7-5
- **`ds_kf`** — `[ds, kf_dB]` or `ds`: RMS delay spread in s, > 0 and at most 1e-4 (100 µs), default 100 ns; K-factor in
  dB, the LOS power over the sum of all fading powers (eq. 7.7.6-2), models with a LOS path only, default the model
  value (CDL-D 8.98, CDL-E 9.27, NTN-CDL-C 10.0, NTN-CDL-D 7.0 dB); -inf removes the LOS path (not with
  `"raw"`), inf leaves only the LOS path; nan or missing: default; default: None
- **`time_grid`** — Time steps; `None` = one snapshot; `[observation_time, update_interval]`; default: None:
  - `observation_time`: duration in s, >= 0; snapshots every `update_interval` from 0 to at most this time
  - `update_interval`: time between snapshots in s, > 0; default: 1 ms
- **`tx_velocity`**, **`rx_velocity`** — Cartesian velocity `[v_x, v_y, v_z]` of each end in m/s in the GCS (speed and
  direction, not angles), 3 values; the Doppler shift of a ray is positive when the end moves along its departure (Tx)
  or arrival (Rx) direction; default: None (0)
- **`tx_orientation`**, **`rx_orientation`** — Tx and Rx orientation (bank, tilt, heading) in rad; `(3,)`; default: None
  (0, 0, 0)
- **`spread_deg`** — Cluster angular spreads `[ASD, ASA, ESD, ESA]` in degrees, >= 0 (TR 38.901 Annex A.5; definition
  `"38.901"` of [[calc_angular_spread]]): the angles are scaled around their mean to reach them;
  a spread the model cannot reach raises; nan or missing: not scaled; default: None
- **`mean_deg`** — Cluster mean angles `[AOD, AOA, EOD, EOA]` in degrees (eq. 7.7-5); a mean without a spread shifts the
  angles; nan or missing: the model mean; NTN models: the EOD entry is minus the satellite elevation (Notes); default:
  None
- **`window`** — Delay window `[start, end]` in s, 0 <= start <= end: rows with a scaled delay outside lose their power,
  both limits included (our reading of the brick-wall window of 7.7.1); default: None (none)
- **`return_corr`** — Also compute and return `corr` (Notes); default: `False`
- **`stack`** — Snapshot layout of the channels as in [[channel]]; default: `False`
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

## Outputs:
- **`chan`** — One channel dict per realization, a list of `n_drop`, see [[channel]], named `"CDL-A_0"`,
  `"CDL-A_1"`, …:
  - `coeff` and `delay` lists of `n_snap` arrays `(n_rx, n_tx, n_path)` (one array with `stack`; uplink
    `(n_tx, n_rx, n_path)`, with `n_tx` and `n_rx` still the ports of `tx_array` and `rx_array`); the TR has one
    delay per cluster, here the delay of a path is the mean over its rays for each port pair and includes the travel
    time across the arrays, so it can be slightly negative
  - `path_gain` `(n_path,)` per snapshot: the path powers of the scaled table; `path_angles` `(n_path, 4)` per
    snapshot: its cluster angles in rad, in the channel order `[AOD, EOD, AOA, EOA]`; elevations are not folded and
    can exceed ±90 degrees
  - `tx_pos`, `rx_pos` `(3, n_snap)`: virtual positions that start at the origin and move with the velocities; the
    orientations `(3, n_snap)` and `center_freq`
- **`corr`** — With `return_corr`: the spatial correlation of each path between the antenna arrays (Notes), complex
  `(n_pair, n_pair, n_path)`, `n_pair = n_rx · n_tx`: $R(a, b) = \mathrm{E}[h_a h_b^*]$ over the path power, for the
  port pairs a = `i_rx + n_rx · i_tx` (0-based, column-major: `coeff[0][:, :, n].reshape(-1, order="F")`) of the
  downlink, also with `"uplink"`; the input `corr` of [[channel.tdl]]

## Example:
```
import numpy as np
import quadriga_lib as qd
bs = qd.arrayant.generate_antenna( "3gpp", 10.0, center_freq=3.5e9, panel=[4, 4], pol=[3, 1] )
ut = qd.arrayant.generate_antenna( "xpol" )

# CDL-C, 300 ns, 100 realizations over 10 ms, UT at 10 m/s
chan = qd.channel.cdl( bs, ut, "CDL-C", 3.5e9, n_drop=100, seed=1, ds_kf=300e-9, time_grid=[10e-3, 1e-3],
                       rx_velocity=[10, 0, 0] )

# CDL-D with K = 12 dB and an ASD of 5 degrees, LOS direction kept
chan = qd.channel.cdl( bs, ut, "CDL-D", 3.5e9, ds_kf=[100e-9, 12], spread_deg=[5],
                      flags="keeplos" )
angles = chan[0]["path_angles"][0]                     # (n_path, 4), [AOD, EOD, AOA, EOA] in rad

# NTN-CDL-C seen at a satellite elevation of 70 degrees instead of the 50 degrees of the table
chan = qd.channel.cdl( bs, ut, "NTN-CDL-C", 3.5e9, ds_kf=50e-9, mean_deg=[np.nan, np.nan, -70] )

# TDL-C with the spatial correlation of CDL-C between these arrays (32 x 2 ports)
_, R = qd.channel.cdl( bs, ut, "CDL-C", 3.5e9, ds_kf=300e-9, return_corr=True )
chan = qd.channel.tdl( "TDL-C", 32, 2, ds_kf=300e-9, time_grid=[1, 1e-3], doppler=10, corr=R )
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
    of TR 38.811 clause 6.9.2 (Notes of [[channel.tdl]])
- **Spatial correlation** `corr`: the exact mean of h · h^H / P over the random coupling and phases of the rays
  - Fading paths: for each pair of polarizations, the Kronecker product of the Tx and the Rx port covariances over the
    ray directions of the cluster, the cross-polar pairs weighted by 1 / XPR. The diagonal holds the array gains, so it
    is not 1 in general
  - LOS path: vec(l) · vec(l)^H, with l the LOS coefficients of the first snapshot over the square root of the LOS power
  - `corr` does not depend on `n_drop`, `seed`, `time_grid` or the velocities and needs n_pair² · n_path · 16 bytes,
    e.g. 25 MB for 64 x 4 ports and CDL-C
- **CDL to TDL**: [[channel.tdl]] with the TDL of the same letter and the same `ds_kf` and `window` takes `corr` as
  it is (Example). Its paths then have the spatial covariance of the CDL model with these arrays, but the classical
  Doppler spectrum instead of that of the cluster directions, and one delay per path
  - Models with a LOS path: also pass l of a downlink call as `los_matrix`,
    `l = chan[0]["coeff"][0][:, :, 0] / np.sqrt(chan[0]["path_gain"][0][0])`; without it, the LOS path lacks the array
    gains and the K-factor of the port pairs is wrong
  - Fixed profile, such as TDLA30 from CDL-A: pass the mean of the fading slices weighted by their path powers,
    `p = chan[0]["path_gain"][0]; R1 = (corr * p).sum(axis=2) / p.sum()` (from a model with a LOS path: without its
    first slice)

## See also:
- [[channel]] (the keys of the channels)
- [[freq_response]] (frequency response of the channels at given subcarriers)
- [[channel.tdl]] (the TDL models without antenna arrays)
- [[channel.tr38901]] (channels of the TR 38.901 scenarios with a network layout)
- [[channel.reverse]] (the uplink)
MD!*/
py::object get_channels_cdl(const py::dict &tx_array,
                            const py::dict &rx_array,
                            const std::string &model,
                            const double center_freq,
                            const arma::uword n_drop,
                            const long long seed,
                            const py::handle &flags,
                            const py::handle &ds_kf,
                            const py::handle &time_grid,
                            const py::handle &tx_velocity,
                            const py::handle &rx_velocity,
                            const py::handle &tx_orientation,
                            const py::handle &rx_orientation,
                            const py::handle &spread_deg,
                            const py::handle &mean_deg,
                            const py::handle &window,
                            const py::handle &return_corr,
                            const py::handle &stack,
                            const py::handle &strict)
{
    // None gives an empty container, which selects the C++ default
    const auto tx = qd_python_dict2arrayant(tx_array, "tx_array", strict, true);
    const auto rx = qd_python_dict2arrayant(rx_array, "rx_array", strict, true);
    const auto vec = [](const py::handle &h) { return qd_python_numpy2arma_Col<double>(h, true); };
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");
    const bool return_corr_b = qd_python_flag(return_corr, false, "return_corr");
    const bool stack_b = qd_python_flag(stack, false, "stack");

    arma::cx_cube corr;
    const auto chan = quadriga_lib::get_channels_cdl(tx, rx, model, center_freq, n_drop, (arma::sword)seed, flags_l, vec(ds_kf),
                                                     vec(time_grid), vec(tx_velocity), vec(rx_velocity), vec(tx_orientation), vec(rx_orientation),
                                                     vec(spread_deg), vec(mean_deg), vec(window),
                                                     return_corr_b ? &corr : nullptr);
    py::list chan_py = qd_python_channel2list(chan, false, stack_b);
    if (!return_corr_b)
        return std::move(chan_py);
    return py::make_tuple(chan_py, qd_python_copy2numpy(&corr));
}

/*!MD
# channel.tdl
Generate the channels of a TDL model of TR 38.901 or TR 38.811, or a 3GPP test profile

- The tapped delay line (TDL) models of 3GPP TR 38.901 clause 7.7.2 for link-level simulations: fixed taps with
  delays and powers, without antenna arrays. Each tap is one path with its own fading for every pair of Tx and Rx
  ports; the LOS path of TDL-D and TDL-E is the first one, if it is not removed
- The table is scaled first: K-factor (eq. 7.7.6-1), delays to the RMS delay spread (7.7.3, LOS included), beams
  (spatial filter of 7.7.4), delay window, power normalization; rows without power are removed. Then the fading of
  each path, port pair and realization is a sum of waves with the classical Doppler spectrum, optionally correlated
  between the port pairs (7.7.5.2)
- Also the NTN-TDL models of TR 38.811 clause 6.9.2 for satellite links, and the fixed test profiles of TS 38.101-4,
  TS 36.101 and TS 38.101-5 (e.g. TDLA30, EPA, NTN-TDLA100) with their delays and powers as printed
- Clause, equation and table numbers without a document are those of TR 38.901

## Usage:
```
chan = quadriga_lib.channel.tdl( model, n_tx, n_rx, *, center_freq, n_drop, seed, flags, ds_kf, \
    time_grid, doppler, corr, los_matrix, tx_beam_deg, rx_beam_deg, beam_dir_deg, window, n_sin, stack )
```

## Inputs:
- **`model`** — `"TDL-A"` to `"TDL-E"` of TR 38.901 (D and E have a LOS path), `"NTN-TDL-A"` to `"NTN-TDL-D"` of
  TR 38.811 (C and D have a LOS path), or a fixed profile (Notes): `"TDLA30"`, `"TDLB100"`, `"TDLC300"`, `"TDLC60"`,
  `"TDLD30"`, `"TDLA10"`, `"TDLD10"` of TS 38.101-4 (TDLD30 and TDLD10 have a LOS path), `"EPA"`, `"EVA"`, `"ETU"` of
  TS 36.101, `"NTN-TDLA100"`, `"NTN-TDLC5"` of TS 38.101-5 (NTN-TDLC5 has a LOS path)
- **`n_tx`**, **`n_rx`** — Number of Tx (BS) and Rx (UT) ports, >= 1; default: 1
- **`center_freq`** — Center frequency in Hz, > 0, only stored in the channels; the TR models are meant for 0.5 to 100
  GHz (not checked) with a bandwidth of up to 2 GHz; default: 3.5e9
- **`n_drop`** — Number of independent realizations, >= 1; default: 1
- **`seed`** — Seed of the random numbers, >= 0; -1: drawn from the system random device; realization i does not depend
  on `n_drop`; default: -1
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  none
  - `"uplink"`: return the uplink (Notes); all inputs, also `n_tx`, `n_rx`, `corr` and `los_matrix`, still describe
    the downlink
  - `"raw"`: the table powers after the K-factor, also after the beams and the window; without it, the path powers
    sum to 1, LOS included
- **`ds_kf`** — `[ds, kf_dB]` or `ds`: RMS delay spread in s, > 0 and at most 1e-4 (100 µs), default 100 ns; K-factor in
  dB, the LOS power over the sum of all fading powers (eq. 7.7.6-2), models with a LOS path only, default the model
  value (TDL-D 8.98, TDL-E 9.27, NTN-TDL-C 10.0, NTN-TDL-D 7.0 dB; the K-factors in the notes of the TR tables, e.g.
  13.3 dB for TDL-D, describe the first tap only); -inf removes the LOS path (not with `"raw"`), inf leaves
  only the LOS path; nan or missing: default; not for the fixed profiles; default: None
- **`time_grid`** — Time steps; `None` = one snapshot; `[observation_time, update_interval]`; default: None:
  - `observation_time`: duration in s, >= 0; snapshots every `update_interval` from 0 to at most this time
  - `update_interval`: time between snapshots in s, > 0; default: 1 ms
- **`doppler`** — Doppler shifts in Hz; `[max_doppler, doppler_shift]` or `max_doppler`; default: None:
  - `max_doppler`: maximum Doppler shift $f_\mathrm{D} = v f_c / c$ of a UT moving at $v$, >= 0: the fading paths have
    the classical spectrum within $\pm f_\mathrm{D}$, the LOS path the shift $0.7 f_\mathrm{D}$; default: 0 (static
    fading)
  - `doppler_shift`: shift $f_\mathrm{s}$ of all paths, the LOS included, e.g. of a satellite (Notes) or a frequency
    offset; a negative value lowers the frequency; default: 0
- **`corr`** — Spatial correlation of the fading part (Notes), `(n_pair, n_pair)` for all paths or
  `(n_pair, n_pair, n_path)` per path of the returned channel, `n_pair = n_rx · n_tx`, n_tx = BS ports, as `bs_ports` of
  [[channel.spatial_correlation]], real or complex: $R(a, b) = \mathrm{E}[h_a h_b^*]$ of the port pairs a =
  `i_rx + n_rx · i_tx` (0-based, column-major: `coeff[0][:, :, n].reshape(-1, order="F")`); Hermitian and
  positive semidefinite, e.g. from [[channel.spatial_correlation]] or the output `corr` of [[channel.cdl]]; the slice of
  the LOS path is not used and may be zero; default: None (independent)
- **`los_matrix`** — LOS coefficients of the port pairs, `(n_rx, n_tx)`, real or complex, models with a LOS
  path only; a magnitude other than 1 changes the K-factor of that pair; default: None (all ones, rank 1)
- **`tx_beam_deg`** — Tx beam (spatial filter of eq. 7.7-3): full widths `[azimuth, elevation]` in degrees, > 0, one
  value for both; at least 360 and 180 degrees set no limit. Rows of the CDL model of the same letter whose cluster
  direction is outside lose their power, edges included; TR models only; default: None (isotropic)
- **`rx_beam_deg`** — Rx beam, as `tx_beam_deg`; default: None
- **`beam_dir_deg`** — Beam directions `[AOD, AOA, EOD, EOA]` in degrees; per end both angles (AOD and EOD, AOA and
  EOA) or neither, only for an end with a beam; nan or missing: the direction of the strongest row; TR models only;
  default: None
- **`window`** — Delay window `[start, end]` in s, 0 <= start <= end: rows with a scaled delay outside lose their
  power, both limits included; default: None (none)
- **`n_sin`** — Number of waves per fading process, >= 1; default: 32
- **`stack`** — Snapshot layout of the channels as in [[channel]]; default: `False`

## Output:
- **`chan`** — One channel dict per realization, a list of `n_drop`, see [[channel]], named `"TDL-A_0"`,
  `"TDL-A_1"`, … (`"TDLA30_0"`, … for TDLA30):
  - `coeff` lists of `n_snap` arrays `(n_rx, n_tx, n_path)` (one array with `stack`; uplink `(n_tx, n_rx, n_path)`)
    and `delay` arrays `(1, 1, n_path)`
  - `path_gain` `(n_path,)` per snapshot: the path powers of the scaled table
  - `tx_pos`, `rx_pos` `(3, 1)` (zeros) and `center_freq`; no angles, polarization or orientations

## Example:
```
import numpy as np
import quadriga_lib as qd

# TDL-B, 300 ns, 2 x 2 ports, 10 realizations, f_D = 100 Hz over 100 ms
chan = qd.channel.tdl( "TDL-B", 2, 2, n_drop=10, seed=1, ds_kf=300e-9, time_grid=[0.1, 1e-3],
                       doppler=100 )

# TDL-D with K = 12 dB and a 60 x 30 degree Tx beam pointing at the strongest row
chan = qd.channel.tdl( "TDL-D", 1, 2, ds_kf=[100e-9, 12], tx_beam_deg=[60, 30] )

# TDLD30 of TS 38.101-4 with its 2 x 2 LOS matrix, f_D = 75 Hz over 100 ms
chan = qd.channel.tdl( "TDLD30", 2, 2, center_freq=28e9, time_grid=[0.1, 1e-3], doppler=75,
                       los_matrix=np.array([[1, 1j], [1, -1j]]) )

# NTN-TDL-A at 2 GHz: LEO satellite at 600 km seen at 50 degrees (Notes), UT at 3 km/h (f_D = 5.56 Hz)
chan = qd.channel.tdl( "NTN-TDL-A", 1, 2, center_freq=2e9, ds_kf=50e-9, time_grid=[1e-3, 1e-5],
                       doppler=[5.56, 29.6e3] )
```

## Notes:
- **Fading** (7.7.2), with $N$ = `n_sin` and the path power $P$:
  - A fading path of a port pair is
    $\sqrt{P / N} \sum_k \exp(j (2\pi f_\mathrm{D} t \cos(2\pi (k + u) / N) + \varphi_k))$, with $u$ in [0, 1) and the
    phases $\varphi_k$ drawn anew for each path, port pair and realization, so they are uncorrelated without `corr`;
    averaged over realizations, the autocorrelation is $J_0(2\pi f_\mathrm{D} \tau)$
  - The LOS path is $\sqrt{P}$ times `los_matrix` times $\exp(j (2\pi \cdot 0.7 f_\mathrm{D} t + \varphi))$, with one
    random phase $\varphi$ per realization for all port pairs
  - Every coefficient is then multiplied by $\exp(j 2\pi f_\mathrm{s} t)$
- **Spatial correlation**: with `corr`, the vector of the port pairs of each fading path is multiplied by the
  Hermitian root $L$ of $R$ ($L L^H = R$); the LOS path is not changed
  - A diagonal other than 1 also sets the power of the port pairs, e.g. the array gains of a `corr` from
    [[channel.cdl]]
  - R must be Hermitian within 1e-6 times its largest diagonal value; eigenvalues down to -1e-3 times that value,
    e.g. of the TS matrices printed with 4 digits, are set to 0
- **K-factor and beams**: a large K stretches the delays, e.g. at 60 dB and 100 ns the last TDL-D delay is 416 µs.
  Beams act after the K-factor and keep the delays, so K and the delay spread can change. With a low K, the strongest
  row and so the default beam direction can be a fading one (TDL-D below about -4.4 dB, TDL-E below about -6.5 dB).
  Beams together with a `corr` from [[channel.cdl]] count the arrays twice
- **NTN** (TR 38.811 clause 6.9.2): the NTN-TDL tables hold a satellite elevation of 50 degrees
  - `ds_kf` for a band, scenario and elevation comes from TR 38.811 clause 6.7.2
  - The beams act on the NTN-CDL rows at this elevation; all their departures are equal, so a Tx beam keeps all rows
    or none
  - The motion of the satellite shifts all paths by `doppler_shift` = (v_sat / c) · (R / (R + h)) · cos α · f_c, with
    the satellite speed v_sat, the speed of light c, the earth radius R, the altitude h, the satellite elevation α and
    the carrier frequency f_c. The formula gives the magnitude, positive for an approaching and negative for a
    receding satellite, e.g. 29.6 kHz for a LEO satellite at h = 600 km (v_sat = 7.5622 km/s, R = 6371 km) at
    50 degrees and 2 GHz (Example)
- **Fixed profiles**: the tables of TS 38.101-4 Annex B.2.1, TS 36.101 Tables B.2.1-2 to B.2.1-4 and TS 38.101-5
  Annex B.2.1, with the delays and powers as printed (without the flag `"raw"`, the powers are scaled to sum 1); `ds_kf` and
  the beams are errors, all other inputs work
  - A test case such as TDLA30-10, EVA70 or NTN-TDLA100-200 adds `max_doppler` in Hz: 10, 70 or 200
  - TS 38.101-4 derived its profiles from TDL-A to TDL-D (delays rounded to 5 ns, 2 ns for TDLA10 and TDLD10; taps
    merged; powers rounded to 0.1 dB), so TDLA30 has 12 taps, where `"TDL-A"` with `ds_kf=30e-9` has 23 at other delays
  - TS 38.101-5 derived NTN-TDLA100 and NTN-TDLC5 from NTN-TDL-A and NTN-TDL-C in the same way (delays rounded to
    5 ns); NTN-TDLC5 corresponds to NTN-TDL-C with K = 8.07 dB (8.05 dB in TS 38.101-5), not its default 10 dB
  - The first tap of TDLD30, TDLD10 and NTN-TDLC5 (Ricean in the TS) is a LOS path and a fading path at delay 0; the
    TS give no LOS Doppler shift, so the $0.7 f_\mathrm{D}$ of TR 38.901 is used
  - TS 38.101-4 and TS 38.101-5 take the LOS matrix from their static channel, in TS 38.101-4 [1 j; 1 −j] for 2 x 2
    ports (Example); for more ports, reorder the TS matrix to the port order of `corr` (polarization fastest, see
    [[channel.spatial_correlation]])
- **Uplink**: the transposed downlink (the same realization with the same seed, the same Doppler shift)

## See also:
- [[channel]] (the keys of the channels)
- [[freq_response]] (frequency response of the channels at given subcarriers)
- [[channel.cdl]] (the CDL models with antenna arrays)
- [[channel.spatial_correlation]] (the correlation matrices of TS 36.101 and TS 38.101-4 for `corr`)
- [[channel.reverse]] (the uplink)
MD!*/
py::list get_channels_tdl(const std::string &model,
                          const arma::uword n_tx,
                          const arma::uword n_rx,
                          const double center_freq,
                          const arma::uword n_drop,
                          const long long seed,
                          const py::handle &flags,
                          const py::handle &ds_kf,
                          const py::handle &time_grid,
                          const py::handle &doppler,
                          const py::handle &corr,
                          const py::handle &los_matrix,
                          const py::handle &tx_beam_deg,
                          const py::handle &rx_beam_deg,
                          const py::handle &beam_dir_deg,
                          const py::handle &window,
                          const arma::uword n_sin,
                          const py::handle &stack)
{
    // None gives an empty container, which selects the C++ default; real arrays are converted to complex
    const auto vec = [](const py::handle &h) { return qd_python_numpy2arma_Col<double>(h, true); };
    const arma::cx_cube corr_c = qd_python_numpy2arma_Cube<std::complex<double>>(corr);
    const arma::cx_mat los_c = qd_python_numpy2arma_Mat<std::complex<double>>(los_matrix);
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");
    const bool stack_b = qd_python_flag(stack, false, "stack");

    const auto chan = quadriga_lib::get_channels_tdl(model, n_tx, n_rx, center_freq, n_drop, (arma::sword)seed, flags_l, vec(ds_kf), vec(time_grid),
                                                     vec(doppler), corr_c, los_c, vec(tx_beam_deg), vec(rx_beam_deg),
                                                     vec(beam_dir_deg), vec(window), n_sin);
    return qd_python_channel2list(chan, false, stack_b);
}
