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
# GET_CHANNELS_TDL
Generate the channels of a TDL model of TR 38.901 or a 3GPP test profile

- The tapped delay line (TDL) models of 3GPP TR 38.901 clause 7.7.2 for link-level simulations: fixed taps with
  delays and powers, without antenna arrays. Each tap is one path with its own fading for every pair of Tx and Rx
  ports; the LOS path of TDL-D and TDL-E is the first one, if it is not removed
- The table is scaled first: K-factor (eq. 7.7.6-1), delays to the RMS delay spread (7.7.3, LOS included), beams
  (spatial filter of 7.7.4), delay window, power normalisation; rows without power are removed. Then the fading of
  each path, port pair and realisation is a sum of waves with the classical Doppler spectrum, optionally correlated
  between the port pairs (7.7.5.2)
- Also the fixed test profiles of TS 38.101-4 and TS 36.101 (e.g. TDLA30, EPA), with delays and powers as printed

## Usage:
```
chan = quadriga_lib.get_channels_tdl( model, n_tx, n_rx, center_freq, n_drop, seed, ds_kf, time_grid, ...
    max_doppler, doppler_shift, corr, los_matrix, tx_beam_deg, rx_beam_deg, beam_dir_deg, window, n_sin, ...
    uplink, normalize );
```

## Inputs:
- **`model`** — `'TDL-A'` to `'TDL-E'` (D and E have a LOS path), or a fixed profile (Notes): `'TDLA30'`, `'TDLB100'`,
  `'TDLC300'`, `'TDLC60'`, `'TDLD30'`, `'TDLA10'`, `'TDLD10'` of TS 38.101-4 (TDLD30 and TDLD10 have a LOS path),
  `'EPA'`, `'EVA'`, `'ETU'` of TS 36.101
- **`n_tx`**, **`n_rx`** — Number of Tx (BS) and Rx (UT) ports, >= 1; default: 1
- **`center_freq`** — Carrier frequency in Hz, > 0, only stored in the channels; the TR models are meant for 0.5 to
  100 GHz (not checked) with a bandwidth of up to 2 GHz; default: 3.5e9
- **`n_drop`** — Number of independent realisations, >= 1; default: 1
- **`seed`** — Seed of the random numbers, >= 0; realisation i does not depend on `n_drop`; -1 = system random device;
  default: -1
- **`ds_kf`** — `[ds, kf_dB]`: RMS delay spread in s, > 0, default 100 ns; K-factor in dB, the LOS power over the sum of
  all fading powers (eq. 7.7.6-2), TDL-D and TDL-E only, default the model value (8.98 and 9.27 dB; the 13.3 and 22 dB
  of the TR tables describe the first tap only); -Inf removes the LOS path (not with `normalize` = false), Inf leaves
  only the LOS path; NaN or missing: default; not for the fixed profiles; default: `[]`
- **`time_grid`** — `[T, dt]` in s: snapshots at 0, dt, 2 dt, … up to T; `dt` defaults to 1 ms; `[]` = one snapshot;
  default: `[]`
- **`max_doppler`** — Maximum Doppler shift f_D = v f_c / c in Hz of a UT moving at v, >= 0: the fading paths have
  the classical spectrum within ±f_D, the LOS path the shift 0.7 f_D; 0 = static fading; default: 0
- **`doppler_shift`** — Doppler shift f_s in Hz of all paths, the LOS included, e.g. of a satellite or a frequency
  offset; a negative value lowers the frequency; default: 0
- **`corr`** — Spatial correlation of the fading part (Notes), `[n_pair, n_pair]` for all paths or
  `[n_pair, n_pair, n_path]` per path of the returned channel, `n_pair = n_rx · n_tx`, real or complex:
  R(a, b) = E[h_a · conj(h_b)] of the port pairs a = `i_rx + n_rx · (i_tx - 1)` (1-based); finite, Hermitian and
  positive semidefinite, e.g. from [[spatial_correlation]]; the slice of the LOS path is not used and may be zero;
  default: `[]` (independent)
- **`los_matrix`** — LOS coefficients of the port pairs, `[n_rx, n_tx]`, real or complex, finite, models with a LOS
  path only; a magnitude other than 1 changes the K-factor of that pair; default: `[]` (all ones, rank 1)
- **`tx_beam_deg`** — Tx beam (spatial filter of eq. 7.7-3): full widths `[azimuth, elevation]` in degrees, > 0, one
  value for both; at least 360 and 180 degrees set no limit. Rows of the CDL model of the same letter whose cluster
  direction is outside lose their power, edges included; TR models only; default: `[]` (isotropic)
- **`rx_beam_deg`** — Rx beam, as `tx_beam_deg`; default: `[]`
- **`beam_dir_deg`** — Beam directions `[AOD, AOA, EOD, EOA]` in degrees; per end both angles (AOD and EOD, AOA and
  EOA) or neither, only for an end with a beam; NaN or missing: the direction of the strongest row; TR models only;
  default: `[]`
- **`window`** — Delay window `[start, end]` in s, 0 <= start <= end: rows with a scaled delay outside lose their
  power, both limits included; default: `[]` (none)
- **`n_sin`** — Number of waves per fading process, >= 1; default: 32
- **`uplink`** — Return the uplink (Notes); all inputs, also `n_tx`, `n_rx`, `corr` and `los_matrix`, still describe
  the downlink; default: false
- **`normalize`** — true: the path powers sum to 1, LOS included; false: the table powers after the K-factor, also
  after the beams and the window; default: true

## Output:
- **`chan`** — One channel per realisation, struct array `[1, n_drop]`, fields in [[hdf5_read_channel]], named
  `'TDL-A_0'`, `'TDL-A_1'`, … (`'TDLA30_0'`, … for TDLA30):
  - `coeff` `[n_rx, n_tx, n_path, n_snap]` (uplink `[n_tx, n_rx, n_path, n_snap]`) and `delay` `[1, 1, n_path, n_snap]`
  - `path_gain` `[n_path, n_snap]`: the path powers of the scaled table
  - `tx_pos`, `rx_pos` `[3, 1]` (zeros) and `center_freq`; no angles, polarisation or orientations

## Example:
```
% TDL-B, 300 ns, 2 x 2 ports, 10 realisations, f_D = 100 Hz over 100 ms
chan = quadriga_lib.get_channels_tdl( 'TDL-B', 2, 2, 3.5e9, 10, 1, 300e-9, [0.1, 1e-3], 100 );
% TDL-D with K = 12 dB and a 60 x 30 degree Tx beam pointing at the strongest row
chan = quadriga_lib.get_channels_tdl( 'TDL-D', 1, 2, 3.5e9, 1, 1, [100e-9, 12], [], 0, 0, [], [], [60, 30] );
% TDLD30 of TS 38.101-4 with its 2 x 2 LOS matrix, f_D = 75 Hz over 100 ms
chan = quadriga_lib.get_channels_tdl( 'TDLD30', 2, 2, 28e9, 1, 1, [], [0.1, 1e-3], 75, 0, [], [1, 1j; 1, -1j] );
```

## Notes:
- **Fading** (7.7.2): with N = `n_sin` and the path power P, a fading path of a port pair is
  `sqrt(P / N) · sum_k exp(j (2π f_D t cos(2π (k + u) / N) + φ_k))`, with u in [0, 1) and the phases φ_k
  drawn anew for each path, port pair and realisation, so they are uncorrelated without `corr`; averaged over
  realisations, the autocorrelation is J0(2π f_D τ). The LOS path is `sqrt(P) · los_matrix · exp(j (2π 0.7 f_D t + φ))`, with one random phase φ per
  realisation for all port pairs. Every coefficient is then multiplied by `exp(j 2π f_s t)`
- **Spatial correlation**: with `corr`, the vector of the port pairs of each fading path is multiplied by the
  Hermitian root L of R (L · L^H = R); the LOS path is not changed. A diagonal other than 1 also sets the relative power
  of the port pairs. R must be Hermitian within 1e-6 times its largest diagonal value; eigenvalues down to -1e-3 times
  that value, e.g. of the TS matrices printed with 4 digits, are set to 0
- **K-factor and beams**: a large K stretches the delays, e.g. at 60 dB and 100 ns the last TDL-D delay is 416 µs.
  Beams act after the K-factor and keep the delays, so K and the delay spread can change. With a low K, the strongest
  row and so the default beam direction can be a fading one (TDL-D below about -4.4 dB, TDL-E below about -6.5 dB)
- **Fixed profiles**: the tables of TS 38.101-4 Annex B.2.1 and TS 36.101 Tables B.2.1-2 to B.2.1-4, with the delays
  and powers as printed (`normalize` scales the powers to sum 1); `ds_kf` and the beams are errors, all other inputs
  work. A test case such as TDLA30-10 or EVA70 adds the maximum Doppler shift in Hz: `max_doppler` = 10 or 70. TS 38.101-4 derived
  its profiles from TDL-A to TDL-D with delays rounded to 5 ns (2 ns for TDLA10 and TDLD10), merged taps and powers
  rounded to 0.1 dB, so TDLA30 has 12 taps, where `'TDL-A'` with `ds_kf` = 30 ns has 23 at other delays. The first
  tap of TDLD30 and TDLD10 (Ricean, one of 10 taps in the TS) is a LOS path and a fading path at delay 0; the TS give
  no LOS Doppler shift, so the 0.7 f_D of TR 38.901 is used. TS 38.101-4 takes the LOS matrix from its static channel,
  [1 j; 1 −j] for 2 x 2 ports (Example); for more ports, reorder the TS matrix to the port order of `corr`
  (polarisation fastest, see [[spatial_correlation]])
- **Uplink**: the transposed downlink (the same realisation with the same seed, the same Doppler shift)

## See also:
- [[hdf5_read_channel]] (the fields of the channels)
- [[freq_response]] (frequency response of the channels at given subcarriers)
- [[get_channels_cdl]] (the CDL models with antenna arrays)
- [[spatial_correlation]] (the correlation matrices of TS 36.101 and TS 38.101-4 for `corr`)
- [[channel_reverse]] (the uplink)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 1 || nrhs > 19)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 1)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const std::string model = qd_mex_get_string(prhs[0], "", "model");
    const arma::uword n_tx = (nrhs < 2) ? 1 : qd_mex_get_scalar<arma::uword>(prhs[1], "n_tx", 1);
    const arma::uword n_rx = (nrhs < 3) ? 1 : qd_mex_get_scalar<arma::uword>(prhs[2], "n_rx", 1);
    const double center_freq = (nrhs < 4) ? 3.5e9 : qd_mex_get_scalar<double>(prhs[3], "center_freq", 3.5e9);
    const arma::uword n_drop = (nrhs < 5) ? 1 : qd_mex_get_scalar<arma::uword>(prhs[4], "n_drop", 1);
    const arma::sword seed = (nrhs < 6) ? -1 : (arma::sword)qd_mex_get_seed(prhs[5], "seed");
    const arma::vec ds_kf = qd_mex_layout_vec(nrhs, prhs, 6, "ds_kf");
    const arma::vec time_grid = qd_mex_layout_vec(nrhs, prhs, 7, "time_grid");
    const double max_doppler = (nrhs < 9) ? 0.0 : qd_mex_get_scalar<double>(prhs[8], "max_doppler", 0.0);
    const double doppler_shift = (nrhs < 10) ? 0.0 : qd_mex_get_scalar<double>(prhs[9], "doppler_shift", 0.0);
    arma::cx_cube corr;
    if (nrhs > 10)
        qd_mex_get_complex_Cube<double>(prhs[10], "corr", corr, false);
    arma::cx_mat los_matrix;
    if (nrhs > 11)
        qd_mex_get_complex_Mat<double>(prhs[11], "los_matrix", los_matrix, false);
    const arma::vec tx_beam_deg = qd_mex_layout_vec(nrhs, prhs, 12, "tx_beam_deg");
    const arma::vec rx_beam_deg = qd_mex_layout_vec(nrhs, prhs, 13, "rx_beam_deg");
    const arma::vec beam_dir_deg = qd_mex_layout_vec(nrhs, prhs, 14, "beam_dir_deg");
    const arma::vec window = qd_mex_layout_vec(nrhs, prhs, 15, "window");
    const arma::uword n_sin = (nrhs < 17) ? 32 : qd_mex_get_scalar<arma::uword>(prhs[16], "n_sin", 32);
    const bool uplink = (nrhs < 18) ? false : qd_mex_get_scalar<bool>(prhs[17], "uplink", false);
    const bool normalize = (nrhs < 19) ? true : qd_mex_get_scalar<bool>(prhs[18], "normalize", true);

    std::vector<quadriga_lib::channel<double>> chan;
    CALL_QD(chan = quadriga_lib::get_channels_tdl(model, n_tx, n_rx, center_freq, n_drop, seed, ds_kf, time_grid, max_doppler,
                                                  doppler_shift, corr, los_matrix, tx_beam_deg, rx_beam_deg, beam_dir_deg,
                                                  window, n_sin, uplink, normalize));
    plhs[0] = qd_mex_channel2struct(chan);
}
