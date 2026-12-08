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
# GBSM_SINGLE_LINK_CHANNEL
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
[ chan, par ] = quadriga_lib.gbsm_single_link_channel( tx_array, rx_array, rays, link_gain_dB, ...
    flags, i_freq, tx_pos, rx_pos, tx_orientation, rx_orientation, kf_ratio, ray_loss_dB );
```

## Inputs:
- **`tx_array`**, **`rx_array`** — Structs containing the arrayant data with `n_tx` and `n_rx` ports; fields in
  [[arrayant]]
- **`rays`** — Ray struct of the link, see [[gbsm_rays]]; `[1, 1]` struct
- **`link_gain_dB`** — Link gain (see Terms) at `rays.center_freq(i_freq)` in [dB]; `[n_snap]` or `[1]`
- **`flags`** — Options, a char array or a cell array of char arrays ([usage
  notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'rays'`: one path per kept ray; without it, the rays summed per tap
  - `'phase'`: mobility with plane waves (see Terms); the default for the TR methods
  - `'drift'`: mobility with spherical waves (see Terms), needs rays with scatterers ([[ssf_scatterers]]); the default
    for `'quadriga'`; not together with `'phase'`
  - `'oxygen'`: oxygen absorption of TR 38.901 clause 7.6.1, see [[ssf_paths]]
  - `'absolute'`: include the LOS delay in all delays (`'phase'`: of the ray-data positions)
- **`i_freq`** — Frequency index in `rays.center_freq`, 1-based; ray data of the TR methods hold one frequency: 1;
  default: 1
- **`tx_pos`**, **`rx_pos`** — Tx and Rx positions in [m]; `[3, n_snap]` or `[3, 1]`; default: the positions of `rays`
- **`tx_orientation`**, **`rx_orientation`** — Euler angles (bank, tilt, heading) in [rad]; `[3, n_snap]` or `[3, 1]`;
  default: 0
- **`kf_ratio`** — KF(snapshot) / KF(drop) at `i_freq`, >= 0; `[n_snap]` or `[1]`; default: 1
- **`ray_loss_dB`** — Extra loss per ray at `i_freq` in [dB], applied after the K-factor rescale, e.g. of
  [[screen_loss]]; positive values attenuate (a loss, unlike `link_gain_dB`), a negative value is a gain, Inf gives zero
  power, NaN and -Inf raise an error; one row per ray of the ray struct, also for rays that are not kept (no effect);
  `[n_ray, n_snap]` or `[n_ray, 1]`; default: 0

## Outputs:
- **`chan`** — Channel struct, fields in [[channel]]: `center_freq` scalar; `tx_pos`, `rx_pos` (the snapshot
  positions), `tx_orientation`, `rx_orientation` `[3, n_snap]`; `coeff`, `delay` `[n_rx, n_tx, n_tap, n_snap]` (taps)
  or `[n_rx, n_tx, n_path, n_snap]` (`'rays'`); `'rays'` also `path_gain`, `path_length`, `polmat`, `path_angles` and
  in `'drift'` `fbs_pos`, `lbs_pos`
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
- **Kept rays**: the rays with power > 0 at `i_freq`, plus LOS and GR; per snapshot the paths of [[ssf_paths]] at the
  snapshot positions for these rays. `ray_loss_dB` then attenuates single rays without changing the kept rays, the taps
  or their delay weights
- **Mobility**: `'phase'` uses [[get_channels_planar]] with the arrays at the positions of `rays` and the orientations
  of the snapshot; delays, path lengths and angles stay those of the ray-data positions. `'drift'` uses
  [[get_channels_spherical]] with the arrays at the positions and orientations of the snapshot
- **Taps** (without `'rays'`): taps in ascending index, one per distinct index of the kept rays (fixed per call); LOS
  and GR taps are present whenever `rays` holds them, also at zero power. The delay of a tap per element pair is the
  mean of the rays' delays weighted by `rays.power` at `i_freq` (equal weights where they sum to 0). Taps are exact at
  the phase center for `'38.901'` and `'38.901_MF'` (the rays of a tap share one delay); for `'quadriga'` and the `_LB`
  methods only at the carrier: a tap sums rays of different delays and is frequency-selective within the band, so use
  `'rays'` for wide bands. With `'rays'`, one path per kept ray in ray order
- **Snapshots**: `n_snap` is the largest column count of the positions and orientations (1 if all are omitted); each has
  1 or `n_snap` columns, `link_gain_dB` and `kf_ratio` 1 or `n_snap` entries (per snapshot at `i_freq`, while
  [[ssf_paths]] takes one per frequency), `ray_loss_dB` 1 or `n_snap` columns; one column or entry applies to all
  snapshots. A static link with a gain per snapshot repeats its position
- **Visibility regions** (`vis_region` of the rays, flag `'sns'` of [[ssf_rays]], TR 38.901 clause 7.6.14.1.3): each ray
  reaches Tx element `e` with the amplitude factor $\sqrt{\alpha_e}$, $\alpha_e = \exp(-C d_e / D)$, C = 13 (eq.
  (7.6-58)), per element and ray before the port weights (input `tx_element_gain` of [[get_channels_planar]] or
  [[get_channels_spherical]]), computed per distinct Tx orientation; d_e is the distance of the element from the visible
  rectangle a × b, D the distance from the inner corner of the rectangle to the opposite corner of the array
  - Each Tx array maps the region to its own axes: horizontal, the direction of largest spread of its element positions
    in the local x-y plane, vertical, the local z-axis, with W and H the spans of [[calc_aperture]]; the visible side is
    the end of the horizontal axis that points to the azimuth of the region (in the GCS, with `tx_orientation`) and the
    upper or lower end of the vertical axis, so co-sited sectors share the region but see it from their own orientation;
    a single element or a point array gives α = 1
- **Powers** are not renormalized, and `chan` has no `initial_position`
- **Errors**: raises an error for an invalid `tx_array` or `rx_array`, an invalid `rays` struct, `'drift'` without
  scatterers or with a GR ray at moved ends without permittivity or below z = 0, and a column or entry count other than
  1 or `n_snap`

## See also:
- [[gbsm_rays]] (the ray struct)
- [[ssf_paths]] (paths of one link at one position, validity limits)
- [[ssf_scatterers]] (scatterers for `'drift'`, `b_med` and `b_eff`)
- [[gbsm_rays_from_paths]] (ray data from path data)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 4 || nrhs > 12)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 2)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    // Read inputs; the library validates the arrays
    const auto tx_array = qd_mex_struct2arrayant(prhs[0], false, false, "tx_array");
    const auto rx_array = qd_mex_struct2arrayant(prhs[1], false, false, "rx_array");
    const auto rays = qd_mex_struct2gbsm_rays(prhs[2], "rays");
    const arma::vec link_gain_dB = qd_mex_get_Col<double>(prhs[3], false, "link_gain_dB");
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 5) ? nullptr : prhs[4], {}, "flags");
    const arma::uword i_freq = (nrhs < 6) ? 0 : qd_mex_get_index(prhs[5], "i_freq"); // 1-based -> 0-based
    const arma::mat tx_pos = (nrhs < 7) ? arma::mat() : qd_mex_get_Mat<double>(prhs[6], false, "tx_pos");
    const arma::mat rx_pos = (nrhs < 8) ? arma::mat() : qd_mex_get_Mat<double>(prhs[7], false, "rx_pos");
    const arma::mat tx_ori = (nrhs < 9) ? arma::mat() : qd_mex_get_Mat<double>(prhs[8], false, "tx_orientation");
    const arma::mat rx_ori = (nrhs < 10) ? arma::mat() : qd_mex_get_Mat<double>(prhs[9], false, "rx_orientation");
    const arma::vec kf_ratio = (nrhs < 11) ? arma::vec() : qd_mex_get_Col<double>(prhs[10], false, "kf_ratio");
    const arma::mat ray_loss_dB = (nrhs < 12) ? arma::mat() : qd_mex_get_Mat<double>(prhs[11], false, "ray_loss_dB");

    // The result is returned by value and copied
    quadriga_lib::channel<double> chan;
    CALL_QD(chan = quadriga_lib::gbsm_single_link_channel(tx_array, rx_array, rays, link_gain_dB, flags, i_freq,
                                                          tx_pos, rx_pos, tx_ori, rx_ori, kf_ratio, ray_loss_dB));

    plhs[0] = qd_mex_channel2struct({chan});
    if (nlhs > 1)
    {
        plhs[1] = qd_mex_make_struct(chan.par_names, 1);
        for (size_t n = 0; n < chan.par_names.size(); ++n)
            qd_mex_set_field(plhs[1], chan.par_names[n], qd_mex_any2matlab(chan.par_data[n])); // 'tap': codes, not shifted
    }
}

