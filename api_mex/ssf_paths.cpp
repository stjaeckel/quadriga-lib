// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex_types.hpp"

/*!SECTION
Geometry-based stochastic model
SECTION!*/

/*!MD
# SSF_PATHS
Antenna-free paths of one link at one position

- Turns the rays of one link ([[gbsm_rays]]) into propagation paths at new Tx and Rx positions near the ray-data
  positions: path gains with the link gain, lengths, polarization matrices, angles and scatterers
- How the paths follow the moved ends is set by the path-model flags `'phase'` and `'drift'`, described with their
  validity limits in [[ssf_models]]; beyond the limits, draw new rays
- `'phase'`: use the outputs with [[get_channels_planar]] and the arrays at the positions of `rays`. `'drift'`: use them
  at the new positions with [[get_channels_spherical]] or [[get_channels_multifreq]]. [[gbsm_channel]] does
  this for one link with its antennas

## Usage:
```
[ path_gain, path_length, polmat, aod, eod, aoa, eoa, fbs_pos, lbs_pos, path_type, ray_ind ] = ...
    quadriga_lib.ssf_paths( rays, flags, link_gain_dB, tx_pos, rx_pos, kf_ratio );
```

## Inputs:
- **`rays`** — Ray data of the link (from [[ssf_rays]], [[ssf_scatterers]], [[gbsm_paths2rays]] or [[generate_rays]]),
  see [[gbsm_rays]]; `[1, 1]` struct
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'phase'`: path model with plane waves; the default for the TR methods
  - `'drift'`: path model with spherical waves, needs rays with scatterers ([[ssf_scatterers]]); the default for
    `'quadriga'`; not together with `'phase'`
  - `'oxygen'`: oxygen absorption of each path over its length, TR 38.901 clause 7.6.1 (see [[ssf_models]])
- **`link_gain_dB`** — Link gain $G$ in [dB] at the position, per frequency, finite: the link gain of [[lsf_models]]
  (from [[path_loss]], [[o2i_loss]] and [[lsp_generate]]); `[n_freq]`; default: 0 dB, which suits rays from path data
- **`tx_pos`**, **`rx_pos`** — Tx and Rx position in [m]; `[3]`; default: the positions of `rays`
- **`kf_ratio`** — KF(position) / KF(drop), >= 0, per frequency (from [[lsp_generate]], slice 2 of `lsp`, at the
  position); `[n_freq]`; default: 1, the K-factor of the rays

## Outputs:
- **`path_gain`** — Path gains (linear); `[n_path, n_freq]`
- **`path_length`** — Path lengths in [m]; `[n_path, 1]`
- **`polmat`** — Polarization transfer matrices, layout as in [[gbsm_rays]]; `[8, n_path, n_freq]`
- **`aod`**, **`eod`** — Azimuth and elevation of departure in [rad], GCS; `[n_path, 1]`
- **`aoa`**, **`eoa`** — Azimuth and elevation of arrival in [rad], GCS (used by [[screen_loss]]); `[n_path, 1]`
- **`fbs_pos`**, **`lbs_pos`** — Scatterer positions in [m], `lbs_pos` used by [[screen_loss]]; `[3, n_path]`, `[3, 0]`
  in `'phase'`
- **`path_type`** — Path type, 0 = LOS, 1 = GR, 2 = NLOS; uint32; `[n_path, 1]`
- **`ray_ind`** — Index of the ray in `rays`, 1-based, e.g. for `rays.tap(ray_ind)` or to place the rows of
  [[screen_loss]]; uint64; `[n_path, 1]`

## Notes:
- **Kept rays** ([[ssf_models]]): one path per kept ray, in ray order
- **Path quantities** per path model:

| Quantity | `'phase'` | `'drift'` |
| --- | --- | --- |
| Path length | Tx-Rx distance of `rays` + c·delay | Polyline Tx, FBS, LBS, Rx; LOS direct line; GR via the specular point |
| Angles | Ray data | Geometry: toward FBS and LBS, LOS direct line, GR toward the image points |
| `polmat` | Ray `polmat` times the displacement phase | Ray `polmat`; GR recomputed when an end moved |
| `fbs_pos`, `lbs_pos` | `[3, 0]` | Scatterers of the rays; LOS midpoint of the direct line; GR specular point |

- **Arrays in `'phase'`**: with the arrays at the new positions instead of those of `rays`, the LOS path is no longer
  identified and the displacement phase counts twice, without an error
- **Path gain** per frequency: the coefficient power $P$ of the ray; rescaled with $r$ = `kf_ratio` so that the K-factor
  changes by $r$ and LOS + NLOS keep their sum: LOS and GR by $a_L = r (S_L + S_N) / (r S_L + S_N)$, NLOS by
  $a_N = (S_L + S_N) / (r S_L + S_N)$, with $S_L$ the LOS and $S_N$ the NLOS power of the rays at that frequency (GR not
  counted); times $10^{G/10}$ with the link gain $G$ (`link_gain_dB`)
- **Ground reflection and oxygen absorption**: see [[ssf_models]]; fallback rays keep their longer polyline, also at the
  positions of `rays`
- **Validity**: in `'drift'` each path length changes by at most the displacement; [[gbsm_channel]] reports the
  displacement relative to the limit of [[ssf_models]]
- **Errors**: raises an error for invalid input; in `'drift'` also without scatterers, and for a GR ray at moved ends
  without permittivity in `rays` or with an end below z = 0

## See also:
- [[ssf_models]] (path model and validity limits)
- [[ssf_scatterers]] (scatterers for `'drift'`, validity scales `b_eff` and `b_med`)
- [[gbsm_channel]] (channel coefficients of one link over a segment)
- [[gbsm_paths2rays]] (ray data from path data, e.g. of a QRT file)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 1 || nrhs > 6)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 11)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const auto rays = qd_mex_struct2gbsm_rays(prhs[0], "rays");
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 2) ? nullptr : prhs[1], {}, "flags");
    const arma::vec link_gain_dB = (nrhs < 3) ? arma::vec() : qd_mex_get_Col<double>(prhs[2], false, "link_gain_dB");
    const arma::vec tx_pos = (nrhs < 4) ? arma::vec() : qd_mex_get_Col<double>(prhs[3], false, "tx_pos");
    const arma::vec rx_pos = (nrhs < 5) ? arma::vec() : qd_mex_get_Col<double>(prhs[4], false, "rx_pos");
    const arma::vec kf_ratio = (nrhs < 6) ? arma::vec() : qd_mex_get_Col<double>(prhs[5], false, "kf_ratio");

    // Outputs of unknown size (n_path), copied after the call; optional outputs only when requested
    arma::mat path_gain, fbs_pos, lbs_pos;
    arma::vec path_length, aod, eod, aoa, eoa;
    arma::cube polmat;
    arma::u32_vec path_type;
    arma::uvec ray_ind;
    CALL_QD(quadriga_lib::ssf_paths(rays, path_gain, path_length, polmat, flags, link_gain_dB, tx_pos, rx_pos,
                                    kf_ratio, (nlhs > 3) ? &aod : nullptr,
                                    (nlhs > 4) ? &eod : nullptr, (nlhs > 5) ? &aoa : nullptr,
                                    (nlhs > 6) ? &eoa : nullptr, (nlhs > 7) ? &fbs_pos : nullptr,
                                    (nlhs > 8) ? &lbs_pos : nullptr, (nlhs > 9) ? &path_type : nullptr,
                                    (nlhs > 10) ? &ray_ind : nullptr));

    // Empty outputs keep their size: matrices as returned (e.g. 'fbs_pos' [3, 0] in "phase"), vectors [0, 1], 'polmat'
    // [8, 0, n_freq]
    plhs[0] = qd_mex_copy2matlab(&path_gain);
    if (nlhs > 1)
        plhs[1] = qd_mex_copy2matlab(&path_length);
    if (nlhs > 2)
        plhs[2] = qd_mex_copy2matlab(&polmat);
    arma::vec *ang[4] = {&aod, &eod, &aoa, &eoa};
    for (int k = 3; k < 7 && k < nlhs; ++k)
        plhs[k] = qd_mex_copy2matlab(ang[k - 3]);
    if (nlhs > 7)
        plhs[7] = qd_mex_copy2matlab(&fbs_pos);
    if (nlhs > 8)
        plhs[8] = qd_mex_copy2matlab(&lbs_pos);
    if (nlhs > 9)
        plhs[9] = qd_mex_copy2matlab(&path_type); // Codes, not shifted
    if (nlhs > 10)
    {
        ray_ind += 1; // 0-based (C++) -> 1-based (MATLAB)
        plhs[10] = qd_mex_copy2matlab(&ray_ind);
    }
}
