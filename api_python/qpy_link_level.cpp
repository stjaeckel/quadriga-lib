// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python_types.hpp"

/*!SECTION
Channel generators
SECTION!*/

/*!MD
# channel.cdl
Generate the channels of a CDL model of TR 38.901 with real antenna arrays

- The clustered delay line (CDL) models of 3GPP TR 38.901 clause 7.7.1 for link-level simulations: fixed clusters with
  delays, powers and angles, seen by the given Tx and Rx arrays. Each row of the model table is one path; the LOS path
  is the first one of CDL-D and CDL-E
- The table is scaled first: K-factor (eq. 7.7.6-1), delays to the RMS delay spread (7.7.3, LOS included), angle
  translation and scaling (7.7.5.1), delay window, power normalisation; rows without power are removed. Then each
  cluster gets 20 rays with a random coupling of their angles and random polarisation phases, drawn anew for each of
  the `n_drop` realisations; the ends can move

## Usage:
```
chan = quadriga_lib.channel.cdl( tx_array, rx_array, model, center_freq, *, n_drop, seed, ds_kf, time_grid, \
    tx_velocity, rx_velocity, tx_orientation, rx_orientation, spread_deg, mean_deg, window, uplink, normalize, \
    keep_los, scale_rays, stack, strict )
```

## Inputs:
- **`tx_array`** — Tx antenna array, the BS (the departure side of the tables), arrayant dict, keys in
  [[generate_antenna]], `n_tx` ports
- **`rx_array`** — Rx antenna array, the UT (the arrival side), arrayant dict, `n_rx` ports
- **`model`** — `"CDL-A"` to `"CDL-E"`; D and E have a LOS path
- **`center_freq`** — Carrier frequency in Hz, > 0; the TR models are meant for 0.5 to 100 GHz (not checked) with a
  bandwidth of up to 2 GHz; default: 3.5e9
- **`n_drop`** — Number of independent realisations, >= 1; default: 1
- **`seed`** — Seed of the random numbers, >= 0; realisation i does not depend on `n_drop`; -1 = system random device;
  default: -1
- **`ds_kf`** — `[ds, kf_dB]` or `ds`: RMS delay spread in s, > 0, default 100 ns; K-factor in dB, the LOS power over
  the sum of all fading powers (eq. 7.7.6-2), CDL-D and CDL-E only, default the model value (8.98 and 9.27 dB); -inf
  removes the LOS path (not with `normalize=False`), inf leaves only the LOS path; nan or missing: default; default:
  None
- **`time_grid`** — `[T, dt]` in s: snapshots at 0, dt, 2 dt, … up to T; `dt` defaults to 1 ms; `None` = one snapshot;
  default: None
- **`tx_velocity`**, **`rx_velocity`** — Velocity of each end in m/s, 3 values; the Doppler shift of a ray is positive
  when the end moves along its departure (Tx) or arrival (Rx) direction; default: None (0)
- **`tx_orientation`**, **`rx_orientation`** — Euler angles (bank, tilt, heading) of the arrays in rad, 3 values;
  default: None (0)
- **`spread_deg`** — Cluster angular spreads `[ASD, ASA, ESD, ESA]` in degrees, >= 0 (Annex A.5): the angles are
  scaled around their mean to reach them; a spread the model cannot reach raises; nan or missing: not scaled;
  default: None
- **`mean_deg`** — Cluster mean angles `[AOD, AOA, EOD, EOA]` in degrees (eq. 7.7-5); a mean without a spread shifts
  the angles; nan or missing: the model mean; default: None
- **`window`** — Delay window `[start, end]` in s, 0 <= start <= end: rows with a scaled delay outside lose their power,
  both limits included (our reading of the brick-wall window of 7.7.1); default: None (none)
- **`uplink`** — Return the uplink (Notes); all inputs still describe the downlink; default: `False`
- **`normalize`** — `True`: the path powers sum to 1, LOS included; `False`: the table powers after the K-factor, also
  after the window; default: `True`
- **`keep_los`** — Keep the LOS direction while scaling the angles (eq. 7.7-6); CDL-D and CDL-E, not with
  `mean_deg`; default: `False`
- **`scale_rays`** — Scale the cluster widths (c_ASD, c_ASA, c_ZSD, c_ZSA) by the same factors as the angles;
  `False`: the widths of the table, as in eq. 7.7-5; default: `False`
- **`stack`** — Snapshot layout of the channels as in [[hdf5_read_channel]]; default: `False`
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

## Output:
- **`chan`** — One channel dict per realisation, a list of `n_drop`, keys in [[hdf5_read_channel]], named `"CDL-A_0"`,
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

## Example:
```
import quadriga_lib as qd
bs = qd.arrayant.generate_antenna( "3gpp", 10.0, center_freq=3.5e9, panel=[4, 4], pol=[3, 1] )
ut = qd.arrayant.generate_antenna( "xpol" )
# CDL-C, 300 ns, 100 realisations over 10 ms, UT at 10 m/s
chan = qd.channel.cdl( bs, ut, "CDL-C", 3.5e9, n_drop=100, seed=1, ds_kf=300e-9, time_grid=[10e-3, 1e-3],
                       rx_velocity=[10, 0, 0] )
# CDL-D with K = 12 dB and an ASD of 5 degrees, LOS direction kept
chan = qd.channel.cdl( bs, ut, "CDL-D", 3.5e9, ds_kf=[100e-9, 12], spread_deg=[5], keep_los=True )
angles = chan[0]["path_angles"][0]                     # (n_path, 4), [AOD, EOD, AOA, EOA] in rad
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

## See also:
- [[hdf5_read_channel]] (the keys of the channels)
- [[freq_response]] (frequency response of the channels at given subcarriers)
- [[channel.tdl]] (the TDL models without antenna arrays)
- [[channel.tr38901]] (channels of the TR 38.901 scenarios with a network layout)
- [[channel.reverse]] (the uplink)
MD!*/
py::list get_channels_cdl(const py::dict &tx_array,
                          const py::dict &rx_array,
                          const std::string &model,
                          const double center_freq,
                          const arma::uword n_drop,
                          const long long seed,
                          const py::handle &ds_kf,
                          const py::handle &time_grid,
                          const py::handle &tx_velocity,
                          const py::handle &rx_velocity,
                          const py::handle &tx_orientation,
                          const py::handle &rx_orientation,
                          const py::handle &spread_deg,
                          const py::handle &mean_deg,
                          const py::handle &window,
                          const py::handle &uplink,
                          const py::handle &normalize,
                          const py::handle &keep_los,
                          const py::handle &scale_rays,
                          const py::handle &stack,
                          const py::handle &strict)
{
    // None gives an empty container, which selects the C++ default
    const auto tx = qd_python_dict2arrayant(tx_array, "tx_array", strict, true);
    const auto rx = qd_python_dict2arrayant(rx_array, "rx_array", strict, true);
    const auto vec = [](const py::handle &h) { return qd_python_numpy2arma_Col<double>(h, true); };
    const bool uplink_b = qd_python_flag(uplink, false, "uplink");
    const bool normalize_b = qd_python_flag(normalize, true, "normalize");
    const bool keep_los_b = qd_python_flag(keep_los, false, "keep_los");
    const bool scale_rays_b = qd_python_flag(scale_rays, false, "scale_rays");
    const bool stack_b = qd_python_flag(stack, false, "stack");

    const auto chan = quadriga_lib::get_channels_cdl(tx, rx, model, center_freq, n_drop, (arma::sword)seed, vec(ds_kf), vec(time_grid),
                                                     vec(tx_velocity), vec(rx_velocity), vec(tx_orientation), vec(rx_orientation),
                                                     vec(spread_deg), vec(mean_deg), vec(window), uplink_b, normalize_b, keep_los_b,
                                                     scale_rays_b);
    return qd_python_channel2list(chan, false, stack_b);
}

/*!MD
# channel.tdl
Generate the channels of a TDL model of TR 38.901

- The tapped delay line (TDL) models of 3GPP TR 38.901 clause 7.7.2 for link-level simulations: fixed taps with
  delays and powers, without antenna arrays. Each tap is one path with its own fading for every pair of Tx and Rx
  ports; the LOS path of TDL-D and TDL-E is the first one, if it is not removed
- The table is scaled first: K-factor (eq. 7.7.6-1), delays to the RMS delay spread (7.7.3, LOS included), beams
  (spatial filter of 7.7.4), delay window, power normalisation; rows without power are removed. Then the fading of
  each path, port pair and realisation is a sum of waves with the classical Doppler spectrum

## Usage:
```
chan = quadriga_lib.channel.tdl( model, n_tx, n_rx, *, center_freq, n_drop, seed, ds_kf, time_grid, max_doppler, \
    doppler_shift, corr, los_matrix, tx_beam_deg, rx_beam_deg, beam_dir_deg, window, n_sin, uplink, normalize, stack )
```

## Inputs:
- **`model`** — `"TDL-A"` to `"TDL-E"`; D and E have a LOS path
- **`n_tx`**, **`n_rx`** — Number of Tx (BS) and Rx (UT) ports, >= 1; default: 1
- **`center_freq`** — Carrier frequency in Hz, > 0, only stored in the channels; the TR models are meant for 0.5 to
  100 GHz (not checked) with a bandwidth of up to 2 GHz; default: 3.5e9
- **`n_drop`** — Number of independent realisations, >= 1; default: 1
- **`seed`** — Seed of the random numbers, >= 0; realisation i does not depend on `n_drop`; -1 = system random device;
  default: -1
- **`ds_kf`** — `[ds, kf_dB]` or `ds`: RMS delay spread in s, > 0, default 100 ns; K-factor in dB, the LOS power over
  the sum of all fading powers (eq. 7.7.6-2), TDL-D and TDL-E only, default the model value (8.98 and 9.27 dB; the
  13.3 and 22 dB of the TR tables describe the first tap only); -inf removes the LOS path (not with
  `normalize=False`), inf leaves only the LOS path; nan or missing: default; default: None
- **`time_grid`** — `[T, dt]` in s: snapshots at 0, dt, 2 dt, … up to T; `dt` defaults to 1 ms; `None` = one snapshot;
  default: None
- **`max_doppler`** — Maximum Doppler shift f_D = v f_c / c in Hz of a UT moving at v, >= 0: the fading paths have
  the classical spectrum within ±f_D, the LOS path the shift 0.7 f_D; 0 = static fading; default: 0
- **`doppler_shift`** — Doppler shift f_s in Hz of all paths, the LOS included, e.g. of a satellite or a frequency
  offset; a negative value lowers the frequency; default: 0
- **`corr`** — Spatial correlation of the fading part; must be None or empty in this version; default: None
- **`los_matrix`** — LOS coefficients of the port pairs, `(n_rx, n_tx)`, real or complex, finite, TDL-D and TDL-E
  only; a magnitude other than 1 changes the K-factor of that pair; default: None (all ones, rank 1)
- **`tx_beam_deg`** — Tx beam (spatial filter of eq. 7.7-3): full widths `[azimuth, elevation]` in degrees, > 0, one
  value for both; at least 360 and 180 degrees set no limit. Rows of the CDL model of the same letter whose cluster
  direction is outside lose their power, edges included; default: None (isotropic)
- **`rx_beam_deg`** — Rx beam, as `tx_beam_deg`; default: None
- **`beam_dir_deg`** — Beam directions `[AOD, AOA, EOD, EOA]` in degrees; per end both angles (AOD and EOD, AOA and
  EOA) or neither, only for an end with a beam; nan or missing: the direction of the strongest row; default: None
- **`window`** — Delay window `[start, end]` in s, 0 <= start <= end: rows with a scaled delay outside lose their
  power, both limits included; default: None (none)
- **`n_sin`** — Number of waves per fading process, >= 1; default: 32
- **`uplink`** — Return the uplink (Notes); all inputs, also `n_tx`, `n_rx` and `los_matrix`, still describe the
  downlink; default: `False`
- **`normalize`** — `True`: the path powers sum to 1, LOS included; `False`: the table powers after the K-factor,
  also after the beams and the window; default: `True`
- **`stack`** — Snapshot layout of the channels as in [[hdf5_read_channel]]; default: `False`

## Output:
- **`chan`** — One channel dict per realisation, a list of `n_drop`, keys in [[hdf5_read_channel]], named `"TDL-A_0"`,
  `"TDL-A_1"`, …:
  - `coeff` lists of `n_snap` arrays `(n_rx, n_tx, n_path)` (one array with `stack`; uplink `(n_tx, n_rx, n_path)`)
    and `delay` arrays `(1, 1, n_path)`
  - `path_gain` `(n_path,)` per snapshot: the path powers of the scaled table
  - `tx_pos`, `rx_pos` `(3, 1)` (zeros) and `center_freq`; no angles, polarisation or orientations

## Example:
```
import quadriga_lib as qd
# TDL-B, 300 ns, 2 x 2 ports, 10 realisations, f_D = 100 Hz over 100 ms
chan = qd.channel.tdl( "TDL-B", 2, 2, n_drop=10, seed=1, ds_kf=300e-9, time_grid=[0.1, 1e-3], max_doppler=100 )
# TDL-D with K = 12 dB and a 60 x 30 degree Tx beam pointing at the strongest row
chan = qd.channel.tdl( "TDL-D", 1, 2, ds_kf=[100e-9, 12], tx_beam_deg=[60, 30] )
```

## Notes:
- **Fading** (7.7.2): with N = `n_sin` and the path power P, a fading path of a port pair is
  `sqrt(P / N) · sum_k exp(j (2π f_D t cos(2π (k + u) / N) + φ_k))`, with u in [0, 1) and the phases φ_k
  drawn anew for each path, port pair and realisation, so they are uncorrelated; averaged over realisations,
  the autocorrelation is J0(2π f_D τ). The LOS path is `sqrt(P) · los_matrix · exp(j (2π 0.7 f_D t + φ))`, with one random phase φ per
  realisation for all port pairs. Every coefficient is then multiplied by `exp(j 2π f_s t)`
- **K-factor and beams**: a large K stretches the delays, e.g. at 60 dB and 100 ns the last TDL-D delay is 416 µs.
  Beams act after the K-factor and keep the delays, so K and the delay spread can change. With a low K, the strongest
  row and so the default beam direction can be a fading one (TDL-D below about -4.4 dB, TDL-E below about -6.5 dB)
- **Uplink**: the transposed downlink (the same realisation with the same seed, the same Doppler shift)

## See also:
- [[hdf5_read_channel]] (the keys of the channels)
- [[freq_response]] (frequency response of the channels at given subcarriers)
- [[channel.cdl]] (the CDL models with antenna arrays)
- [[channel.reverse]] (the uplink)
MD!*/
py::list get_channels_tdl(const std::string &model,
                          const arma::uword n_tx,
                          const arma::uword n_rx,
                          const double center_freq,
                          const arma::uword n_drop,
                          const long long seed,
                          const py::handle &ds_kf,
                          const py::handle &time_grid,
                          const double max_doppler,
                          const double doppler_shift,
                          const py::handle &corr,
                          const py::handle &los_matrix,
                          const py::handle &tx_beam_deg,
                          const py::handle &rx_beam_deg,
                          const py::handle &beam_dir_deg,
                          const py::handle &window,
                          const arma::uword n_sin,
                          const py::handle &uplink,
                          const py::handle &normalize,
                          const py::handle &stack)
{
    // None gives an empty container, which selects the C++ default; real arrays are converted to complex
    const auto vec = [](const py::handle &h) { return qd_python_numpy2arma_Col<double>(h, true); };
    const arma::cx_cube corr_c = qd_python_numpy2arma_Cube<std::complex<double>>(corr);
    const arma::cx_mat los_c = qd_python_numpy2arma_Mat<std::complex<double>>(los_matrix);
    const bool uplink_b = qd_python_flag(uplink, false, "uplink");
    const bool normalize_b = qd_python_flag(normalize, true, "normalize");
    const bool stack_b = qd_python_flag(stack, false, "stack");

    const auto chan = quadriga_lib::get_channels_tdl(model, n_tx, n_rx, center_freq, n_drop, (arma::sword)seed, vec(ds_kf), vec(time_grid),
                                                     max_doppler, doppler_shift, corr_c, los_c, vec(tx_beam_deg), vec(rx_beam_deg),
                                                     vec(beam_dir_deg), vec(window), n_sin, uplink_b, normalize_b);
    return qd_python_channel2list(chan, false, stack_b);
}
