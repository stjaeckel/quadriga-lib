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
# GBSM_CHANNEL
Channel coefficients of one link at one frequency over one segment

- Computes the channel of one link between two antenna arrays from its rays ([[gbsm_rays]]) at one frequency, over the
  snapshots of one segment: Tx and Rx positions and orientations along a short track on which the rays stay valid. Each
  snapshot gets the link gain and K-factor ratio of its position
- Output form: taps, the rays summed per tap index as in TR 38.901, or with the flag `'rays'` one path per ray, which is
  exact at any bandwidth
- Mobility, how the paths follow moving ends: `'phase'` (plane waves; delays and angles stay fixed, the phases turn) or
  `'drift'` (spherical waves; the scatterers stay fixed, delays and angles follow the ends). Without either flag, the
  method of `rays` decides: `'phase'` for the TR methods, `'drift'` for `'quadriga'`
- The output `par` also reports how far the ends moved relative to the validity limit of the mobility (fields `limit`,
  `ratio` and `ratio_total`); a new segment, i.e. new rays, is needed beyond it

## Usage:
```
[ chan, par ] = quadriga_lib.gbsm_channel( tx_array, rx_array, rays, flags, i_freq, link_gain_dB, ...
    tx_pos, rx_pos, tx_orientation, rx_orientation, kf_ratio, ray_loss_dB );
```

## Inputs:
- **`tx_array`**, **`rx_array`** — Structs containing the arrayant data with `n_tx` and `n_rx` ports; fields in
  [[arrayant]]
- **`rays`** — Ray struct of the link, see [[gbsm_rays]]; `[1, 1]` struct
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'rays'`: one path per kept ray (Notes); without it, the rays summed per tap
  - `'phase'`: mobility with plane waves; the default for the TR methods
  - `'drift'`: mobility with spherical waves, needs rays with scatterers ([[ssf_scatterers]]); the default for
    `'quadriga'`; not together with `'phase'`
  - `'oxygen'`: oxygen absorption of TR 38.901 clause 7.6.1, see [[ssf_paths]]
  - `'absolute'`: include the LOS delay in all delays (`'phase'`: of the ray-data positions)
- **`i_freq`** — Frequency index in `rays.center_freq`, 1-based; default: 1 (ray data of the TR methods hold one
  frequency)
- **`link_gain_dB`** — Link gain in [dB] at `rays.center_freq(i_freq)`, finite, the gain the ray powers get:
  `-pl_dB - loss_dB + 10·lg(SF)` with `pl_dB` of [[path_loss]], `loss_dB` of [[o2i_loss]] (0 outdoors) and SF the linear
  shadow fading of [[lsp_generate]] (`lsp(:, :, 3)`); `[n_snap]` or `[1]`; default: 0 dB, which suits rays from path
  data ([[gbsm_paths2rays]]), whose powers include the path loss
- **`tx_pos`**, **`rx_pos`** — Tx and Rx positions in [m]; `[3, n_snap]` or `[3, 1]`; default: the positions of `rays`
- **`tx_orientation`**, **`rx_orientation`** — Orientation of the Tx and Rx array as Euler angles (bank, tilt, heading)
  in [rad], e.g. the sector heading of a BS; `[3, n_snap]` or `[3, 1]`; default: `[0; 0; 0]`, the array as it is defined
- **`kf_ratio`** — KF(snapshot) / KF(drop) at `i_freq`, >= 0, from [[lsp_generate]] (`lsp(:, :, 2)`) at the snapshot
  positions; `[n_snap]` or `[1]`; default: 1, the K-factor of the rays
- **`ray_loss_dB`** — Extra loss per ray in [dB] at `i_freq`, e.g. of [[screen_loss]]; positive values attenuate, Inf
  gives zero power, NaN and -Inf raise an error. Applied to the kept rays (Notes) after the K-factor rescale; one row
  per ray of the ray struct, where the rows of the other rays have no effect; `[n_ray, n_snap]` or `[n_ray, 1]`;
  default: no extra loss

## Outputs:
- **`chan`** — Channel struct, fields in [[channel]]: per snapshot the taps, `[n_rx, n_tx, n_tap]`, or with `'rays'` the
  paths, `[n_rx, n_tx, n_path]`
- **`par`** — Struct with the fields below

## Fields of par:

| Name | Size | Content |
| --- | --- | --- |
| `tap` | `[n_tap, 1]` or `[n_path, 1]` | Tap index per output tap or per path; uint32 |
| `path_type` | `[n_tap, 1]` or `[n_path, 1]` | 0 = LOS, 1 = GR, 2 = NLOS per path; per tap the type of its rays, 2 if they differ; uint32 |
| `cluster` | `[n_tap, 1]` or `[n_path, 1]` | Cluster per tap or path: tap index / 3, the slot of [[ssf_rays]] (0 = LOS, 1 = GR if enabled, then the NLOS clusters); uint32 |
| `n_ray_tap` | `[n_tap, 1]` | Number of kept rays per tap; uint32; taps only |
| `fbs_pos`, `lbs_pos` | `[3, n_kept]` | Scatterers of the kept rays at the ray-data positions; `'drift'` with taps only; single, the precision of path data in HDF5 files |
| `gr_pos` | `[3, n_snap]` | GR point per snapshot; `'drift'` with taps and a GR ray only; single |
| `link_gain_dB` | `[n_snap, 1]` | Link gain per snapshot |
| `b_med`, `b_eff` | `[2, 1]` | Validity scales in [m] of [[ssf_scatterers]] at `i_freq`, row 1 Tx, row 2 Rx; without scatterers from a solved copy (`d_min` = 2 m) |
| `limit` | `[2, 1]` | Validity limit per end in [m] (see [[ssf_paths]]): `sqrt(λ·b_eff/8)` in `'phase'`, `0.2·b_med` in `'drift'`; Inf where `b_eff` or `b_med` is NaN |
| `ratio` | `[2, 1]` | Largest distance of the end from its ray-data position over the snapshots, divided by `limit` |
| `ratio_total` | scalar | `sqrt(ratio(1)² + ratio(2)²)`; valid up to 1 |

## Notes:
- **Kept rays**: the rays with power > 0 at `i_freq`, plus LOS and GR. Only they enter the channel: per snapshot their
  paths of [[ssf_paths]] at the snapshot positions. `ray_loss_dB` is applied to them afterwards and does not change
  which rays are kept, the taps or the delay weights
- **Taps** (without `'rays'`): one tap per distinct tap index of the kept rays (see [[gbsm_rays]]), in ascending index
  and fixed per call; LOS and GR taps are present whenever `rays` holds them, also at zero power. The delay of a tap per
  element pair is the mean of the rays' delays weighted by `rays.power` at `i_freq` (equal weights where they sum to 0)
- **Rays** (`'rays'`): one path per kept ray, in ray order. Taps are exact for `'38.901'` and `'38.901_MF'`, whose rays
  in a tap share one delay; for `'quadriga'` and the `_LB` methods, a tap sums rays of different delays and is exact
  only at the carrier, so use `'rays'` for wide bands
- **Mobility**: `'phase'` uses [[get_channels_planar]] with the arrays at the positions of `rays` and the orientations
  of the snapshot; delays, path lengths and angles stay those of the ray-data positions. `'drift'` uses
  [[get_channels_spherical]] with the arrays at the positions and orientations of the snapshot
- **Snapshots**: `n_snap` is the largest column count of the positions and orientations (1 if all are omitted); each has
  1 or `n_snap` columns, `link_gain_dB` and `kf_ratio` 1 or `n_snap` entries, `ray_loss_dB` 1 or `n_snap` columns; one
  column or entry applies to all snapshots. A static link with a gain per snapshot repeats its position
- **Visibility regions** of the rays (`vis_region`) weight the Tx elements, see [[gbsm_rays]]
- **Power**: the path powers are the ray powers with the link gain, the K-factor rescale and `ray_loss_dB`; they are not
  scaled to a total of 1. `chan` has no `initial_position`
- **Errors**: raises an error for an invalid `tx_array` or `rx_array`, an invalid `rays` struct, `'drift'` without
  scatterers or with a GR ray at moved ends without permittivity or below z = 0, and a column or entry count other than
  1 or `n_snap`

## See also:
- [[gbsm_rays]] (the ray struct)
- [[ssf_paths]] (paths of one link at one position, validity limits)
- [[ssf_scatterers]] (scatterers for `'drift'`, `b_med` and `b_eff`)
- [[gbsm_paths2rays]] (ray data from path data)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 3 || nrhs > 12)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 2)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    // Read inputs; the library validates the arrays
    const auto tx_array = qd_mex_struct2arrayant(prhs[0], false, false, "tx_array");
    const auto rx_array = qd_mex_struct2arrayant(prhs[1], false, false, "rx_array");
    const auto rays = qd_mex_struct2gbsm_rays(prhs[2], "rays");
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 4) ? nullptr : prhs[3], {}, "flags");
    const arma::uword i_freq = (nrhs < 5) ? 0 : qd_mex_get_index(prhs[4], "i_freq"); // 1-based -> 0-based
    const arma::vec link_gain_dB = (nrhs < 6) ? arma::vec() : qd_mex_get_Col<double>(prhs[5], false, "link_gain_dB");
    const arma::mat tx_pos = (nrhs < 7) ? arma::mat() : qd_mex_get_Mat<double>(prhs[6], false, "tx_pos");
    const arma::mat rx_pos = (nrhs < 8) ? arma::mat() : qd_mex_get_Mat<double>(prhs[7], false, "rx_pos");
    const arma::mat tx_ori = (nrhs < 9) ? arma::mat() : qd_mex_get_Mat<double>(prhs[8], false, "tx_orientation");
    const arma::mat rx_ori = (nrhs < 10) ? arma::mat() : qd_mex_get_Mat<double>(prhs[9], false, "rx_orientation");
    const arma::vec kf_ratio = (nrhs < 11) ? arma::vec() : qd_mex_get_Col<double>(prhs[10], false, "kf_ratio");
    const arma::mat ray_loss_dB = (nrhs < 12) ? arma::mat() : qd_mex_get_Mat<double>(prhs[11], false, "ray_loss_dB");

    // The result is returned by value and copied
    quadriga_lib::channel<double> chan;
    CALL_QD(chan = quadriga_lib::gbsm_channel(tx_array, rx_array, rays, flags, i_freq, link_gain_dB, tx_pos, rx_pos,
                                              tx_ori, rx_ori, kf_ratio, ray_loss_dB));

    plhs[0] = qd_mex_channel2struct({chan});
    if (nlhs > 1)
    {
        plhs[1] = qd_mex_make_struct(chan.par_names, 1);
        for (size_t n = 0; n < chan.par_names.size(); ++n)
            qd_mex_set_field(plhs[1], chan.par_names[n], qd_mex_any2matlab(chan.par_data[n])); // 'tap': codes, not shifted
    }
}

