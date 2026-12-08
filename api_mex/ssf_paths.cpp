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
  positions: path gains with the link gain, lengths, polarization matrices, angles and scatterers. Pass them to a
  channel function with your own antennas
- Mobility, how the paths follow the moved ends: `'phase'` (plane waves; lengths and angles stay those of the rays, the
  phase of each path turns with the displacement, TR 38.901 eq. (7.5-22)) or `'drift'` (spherical waves; the scatterers
  of [[ssf_scatterers]] stay fixed, lengths and angles follow the ends). `'auto'`: `'phase'` for the TR methods,
  `'drift'` for `'quadriga'`
- `'phase'`: use the outputs with [[get_channels_planar]] and the arrays at the positions of `rays`. `'drift'`: use them
  at the new positions with [[get_channels_spherical]] or [[get_channels_multifreq]]. [[gbsm_single_link_channel]] does
  this for one link with its antennas
- Each end may move only a limited distance from the ray-data position: about 0.1 to 1 m in `'phase'` and 1.5 to 12 m in
  `'drift'` (Notes); beyond it, draw new rays

## Usage:
```
[ path_gain, path_length, polmat, aod, eod, aoa, eoa, fbs_pos, lbs_pos, path_type, ray_ind ] = ...
    quadriga_lib.ssf_paths( rays, link_gain_dB, mobility, tx_pos, rx_pos, kf_ratio, flags );
```

## Inputs:
- **`rays`** — Ray struct of the link, see [[gbsm_rays]]; `[1, 1]` struct
- **`link_gain_dB`** — Link gain (see Terms) at the position in [dB], per frequency; 0 for data from paths; `[n_freq]`
- **`mobility`** — `'phase'`, `'drift'` or `'auto'`, see above; `'drift'` needs [[ssf_scatterers]]; default: `'auto'`
- **`tx_pos`**, **`rx_pos`** — Tx and Rx position in [m]; `[3]`; default: the positions of `rays`
- **`kf_ratio`** — K-factor at the position over the K-factor of the rays, KF(position) / KF(drop), >= 0, per
  frequency; `[n_freq]`; default: 1
- **`flags`** — Options, a char array or a cell array of char arrays ([usage
  notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'oxygen'`: oxygen absorption of TR 38.901 clause 7.6.1

## Outputs:
- **`path_gain`** — Path gains (linear); `[n_path, n_freq]`
- **`path_length`** — Path lengths in [m]; `[n_path, 1]`
- **`polmat`** — Polarization transfer matrices, layout as in [[gbsm_rays]]; `[8, n_path, n_freq]`
- **`aod`**, **`eod`**, **`aoa`**, **`eoa`** — Departure and arrival angles in [rad], GCS; `[n_path, 1]`
- **`fbs_pos`**, **`lbs_pos`** — Scatterer positions in [m]; `[3, n_path]`, `[3, 0]` in `'phase'`
- **`path_type`** — Path type, 0 = LOS, 1 = GR, 2 = NLOS; uint32; `[n_path, 1]`
- **`ray_ind`** — Index of the ray in `rays`, 1-based, e.g. for `rays.tap(ray_ind)`; uint64; `[n_path, 1]`

## Notes:
- **Kept rays**: LOS and GR rays always (also at zero power) and NLOS rays with power > 0 at some frequency; paths in
  ray order
- **Path quantities** per mobility:

| Quantity | `'phase'` | `'drift'` |
| --- | --- | --- |
| Path length | Tx-Rx distance of `rays` + c·delay | Polyline Tx, FBS, LBS, Rx; LOS direct line; GR via the specular point |
| Angles | Ray data | Geometry: towards FBS and LBS, LOS direct line, GR towards the image points |
| `polmat` | Ray `polmat` times the displacement phase | Ray `polmat`; GR recomputed when an end moved |
| `fbs_pos`, `lbs_pos` | `[3, 0]` | Scatterers of the rays; LOS midpoint of the direct line; GR specular point |

- **Arrays in `'phase'`**: with the arrays at the new positions instead of those of `rays`, the LOS path is no longer
  identified and the displacement phase counts twice, without an error
- **GR in `'drift'`** with an end moved (any coordinate differs from `rays`): GR power by the power law of `rays.method`
  (`(d3D / d_GR)²` for the TR methods, 1 for `'quadriga'`), GR `polmat` the scalar multiple of `diag(R_par, -R_perp)`
  (TR 38.901 eqs. (7.6-38), (7.6-39)) that best fits the stored matrix, which replaces a matrix of another form (e.g. a
  conjugated one). Fallback rays have their longer polyline, also at the positions of `rays`
- **Path gain** per frequency: the coefficient power; with `kf_ratio` LOS and GR are rescaled against NLOS so that the
  K-factor of the coefficient powers changes by `kf_ratio`, LOS + NLOS keep their sum; times `10^(link_gain_dB / 10)`;
  with the flag `'oxygen'` times the absorption of TR 38.901 clause 7.6.1 (Table 7.6.1-1 at each frequency) over each
  path's own length, at the carrier only (no in-band variation of eq. (7.6-2))
- **Oxygen delay offset**: the offset τ_Δ of eq. (7.6-1) is not added: NLOS delays with the absolute time of arrival
  (`abs_toa` of [[ssf_clusters]]; [[generate_rays]] always passes it, and all shipped v19 NLOS and O2I files define it)
  already contain it as Δτ. TR 38.901 clause 7.6.3.2 sets τ_Δ = Δτ with clause 7.6.9; its use in clause 7.6.1 is an
  interpretation. In NLOS, the loss is too low only for `'38.901'` without this delay (no `abs_toa`, or a scenario file
  without `absTOA_mu`)
- **Validity** per moving end, with `b_eff` and `b_med` of [[ssf_scatterers]]: `'phase'` up to about
  `sqrt(λ · b_eff / 8)`, typically 0.1 to 1 m at the carrier, about 0.15 to 0.35 m at the edges of a 400 MHz band;
  `'drift'` up to about `0.2 · b_med`, typically 1.5 to 12 m, new segment from `0.5 · b_med`; in `'drift'` each path
  length changes by at most the displacement. [[gbsm_single_link_channel]] reports the displacement relative to the
  limit
- **Errors**: raises an error for invalid input; in `'drift'` also without scatterers, and for a GR ray at moved ends
  without permittivity in `rays` or with an end below z = 0

## See also:
- [[ssf_scatterers]] (scatterers for `'drift'`, validity scales `b_eff` and `b_med`)
- [[gbsm_single_link_channel]] (channel coefficients of one link over a segment)
- [[gbsm_rays_from_paths]] (ray data from path data, e.g. of a QRT file)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 2 || nrhs > 7)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 11)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const auto rays = qd_mex_struct2gbsm_rays(prhs[0], "rays");
    const arma::vec link_gain_dB = qd_mex_get_Col<double>(prhs[1], false, "link_gain_dB");
    const std::string mobility = (nrhs < 3) ? std::string("auto") : qd_mex_get_string(prhs[2], "auto", "mobility");
    const arma::vec tx_pos = (nrhs < 4) ? arma::vec() : qd_mex_get_Col<double>(prhs[3], false, "tx_pos");
    const arma::vec rx_pos = (nrhs < 5) ? arma::vec() : qd_mex_get_Col<double>(prhs[4], false, "rx_pos");
    const arma::vec kf_ratio = (nrhs < 6) ? arma::vec() : qd_mex_get_Col<double>(prhs[5], false, "kf_ratio");
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 7) ? nullptr : prhs[6], {}, "flags");

    // Outputs of unknown size (n_path), copied after the call; optional outputs only when requested
    arma::mat path_gain, fbs_pos, lbs_pos;
    arma::vec path_length, aod, eod, aoa, eoa;
    arma::cube polmat;
    arma::u32_vec path_type;
    arma::uvec ray_ind;
    CALL_QD(quadriga_lib::ssf_paths(rays, link_gain_dB, path_gain, path_length, polmat, mobility,
                                    tx_pos, rx_pos,
                                    kf_ratio, flags, (nlhs > 3) ? &aod : nullptr,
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
