// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python_types.hpp"

/*!SECTION
Geometry-based stochastic model
SECTION!*/

/*!MD
# gbsm.paths2rays
Ray data of one link from path data, e.g. of a ray tracer

- Turns the paths of one link, e.g. read from a QRT file with [[qrt_file_read]], into a ray dict ([[gbsm_rays]]), so
  that the functions of this section can use them: [[ssf_paths]] and [[gbsm.channel]] move the ends and add the
  antennas, [[screen_loss]] adds blockage
- Each path becomes one ray: `delay` from the path length, `power` = path gain, the angles from the positions of the
  ends and the scatterers. The scatterers are kept, so the mobility `"drift"` works without [[ssf_scatterers]]
- QRT files store no path types: pass `path_type` to mark the ground reflection

## Usage:
```
rays = quadriga_lib.gbsm.paths2rays( center_freq, tx_pos, rx_pos, fbs_pos, lbs_pos, path_gain, \
    path_length, polmat, *, method, path_type, tap, gr_eps )
```

## Inputs:
- **`center_freq`** — Frequencies in Hz; `(n_freq,)`
- **`tx_pos`**, **`rx_pos`** — Tx and Rx position in m; `(3,)`
- **`fbs_pos`**, **`lbs_pos`** — First- and last-bounce scatterer positions in m; `(3, n_path)`
- **`path_gain`** — Path gains (linear); `(n_path, n_freq)`
- **`path_length`** — Path lengths in m; `(n_path,)`
- **`polmat`** — Polarization transfer matrices, real, layout as in [[gbsm_rays]]; `(8, n_path, n_freq)`
- **`method`** — Value of `method` in the result; sets the GR power law and the default mobility; default: `"quadriga"`
- **`path_type`** — Path type, 0 = LOS, 1 = GR, 2 = NLOS, at most one LOS and one GR; `None`: Notes; `(n_path,)`;
  default: None
- **`tap`** — Tap index, see [[gbsm_rays]]; `None`: one tap per path, numbered as by [[ssf_rays]] with the ground
  reflection enabled: LOS 0, GR 3, the other paths 6, 9, … in path order; `(n_path,)`; default: None
- **`gr_eps`** — Complex relative permittivity of the ground, imaginary part >= 0, e.g. `[5.0 + 0.3j]`; needed only
  where a GR ray is recomputed, i.e. in the mobility `"drift"` at moved ends; `(n_freq,)`; default: None (also if empty)

## Output:
- **`rays`** — Ray dict with `n_ray = n_path`, see [[gbsm_rays]]; the path gains include the path loss, so use it with
  [[gbsm.channel]] without `link_gain_dB` and `kf_ratio`

## Notes:
- **Path data** in the names and order of [[qrt_file_read]], read without the flag `"raw"` (with `"uplink"`, the reverse
  link; with `"raw"`, `power` holds only the free-space gain)
- **Delays and angles**: `delay` = (path length - Tx-Rx distance) / c. Angles point from the Tx to the first of
  `fbs_pos`, `lbs_pos`, `rx_pos` that differs from it, and from the Rx to the first of `lbs_pos`, `fbs_pos`, `tx_pos`;
  GR angles to the image of the other end (z mirrored); 0 if `tx_pos` = `rx_pos`
- **Path types**: without `path_type`, LOS where FBS = LBS on the direct line (within 0.1 mm), else NLOS. For QRT files
  whose paths were built from GBSM scatterers pass the `n_interact` of [[qrt_file_read]] (interaction count = path
  type); for ray-traced files set it yourself (values > 2 raise `ValueError`). The GR point (`lbs_pos`) must be within 1
  mm of z = 0

## See also:
- [[qrt_file_read]] (source of the path data)
- [[ssf_paths]] (paths at moved positions)
- [[gbsm.channel]] (channel of the link)
MD!*/

py::dict gbsm_paths2rays(const py::array_t<double> &center_freq,
                         const py::array_t<double> &tx_pos,
                         const py::array_t<double> &rx_pos,
                         const py::array_t<double> &fbs_pos,
                         const py::array_t<double> &lbs_pos,
                         const py::array_t<double> &path_gain,
                         const py::array_t<double> &path_length,
                         const py::array_t<double> &polmat,
                         const std::string &method,
                         py::handle path_type,
                         py::handle tap,
                         py::handle gr_eps)
{
    // Read inputs; codes 'path_type' and 'tap' as they are
    const auto center_freq_a = qd_python_numpy2arma_Col<double>(center_freq, true);
    const auto tx_pos_a = qd_python_numpy2arma_Col<double>(tx_pos, true);
    const auto rx_pos_a = qd_python_numpy2arma_Col<double>(rx_pos, true);
    const auto fbs_pos_a = qd_python_numpy2arma_Mat<double>(fbs_pos, true);
    const auto lbs_pos_a = qd_python_numpy2arma_Mat<double>(lbs_pos, true);
    const auto path_gain_a = qd_python_numpy2arma_Mat<double>(path_gain, true);
    const auto path_length_a = qd_python_numpy2arma_Col<double>(path_length, true);
    const auto polmat_a = qd_python_numpy2arma_Cube<double>(polmat, true);
    const auto path_type_a = qd_python_u32_entries(path_type, "path_type");
    const auto tap_a = qd_python_u32_entries(tap, "tap");

    const arma::cx_vec gr_eps_a = qd_python_numpy2arma_Col<std::complex<double>>(gr_eps, true); // None = empty

    const auto rays = quadriga_lib::gbsm_paths2rays(center_freq_a, tx_pos_a, rx_pos_a, fbs_pos_a, lbs_pos_a, path_gain_a,
                                                    path_length_a, polmat_a, method, path_type_a, tap_a, gr_eps_a);
    return qd_pl_rays2dict(rays);
}

/*!MD
# gbsm.channel
Channel coefficients of one link at one frequency over one segment

- Computes the channel of one link between two antenna arrays from its ray dict ([[gbsm_rays]]) at one frequency, over
  the snapshots of one segment: Tx and Rx positions and orientations along a short track on which the rays stay valid.
  Each snapshot gets the link gain and K-factor ratio of its position
- Output form: taps, the rays summed per tap index as in TR 38.901, or with the flag `"rays"` one path per ray, which is
  exact at any bandwidth
- Mobility, how the paths follow moving ends: `"phase"` (plane waves; delays and angles stay fixed, the phases turn) or
  `"drift"` (spherical waves; the scatterers stay fixed, delays and angles follow the ends). Without either flag, the
  method of `rays` decides: `"phase"` for the TR methods, `"drift"` for `"quadriga"`
- `par` also reports how far the ends moved relative to the validity limit of the mobility (keys `limit`, `ratio` and
  `ratio_total`); a new segment, i.e. new rays, is needed beyond it

## Usage:
```
chan, par = quadriga_lib.gbsm.channel( tx_array, rx_array, rays, *, flags, i_freq, link_gain_dB, \
    tx_pos, rx_pos, tx_orientation, rx_orientation, kf_ratio, ray_loss_dB, stack, strict )
```

## Inputs:
- **`tx_array`**, **`rx_array`** — Dicts containing the arrayant data with `n_tx` and `n_rx` ports; keys in [[arrayant]]
- **`rays`** — Ray dict of the link, see [[gbsm_rays]]
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = none
  - `"rays"`: one path per kept ray (Notes); without it, the rays summed per tap
  - `"phase"`: mobility with plane waves; the default for the TR methods
  - `"drift"`: mobility with spherical waves, needs rays with scatterers ([[ssf_scatterers]]); the default for
    `"quadriga"`; not together with `"phase"`
  - `"oxygen"`: oxygen absorption of TR 38.901 clause 7.6.1, see [[ssf_paths]]
  - `"absolute"`: include the LOS delay in all delays (`"phase"`: of the ray-data positions)
- **`i_freq`** — Frequency index in `rays["center_freq"]`, 0-based; default: 0 (ray data of the TR methods hold one
  frequency)
- **`link_gain_dB`** — Link gain in dB at frequency `i_freq` of `rays`, finite, the gain the ray powers get:
  `-pl_dB - loss_dB + 10·lg(SF)` with `pl_dB` of [[path_loss]], `loss_dB` of [[o2i_loss]] (0 outdoors) and SF the linear
  shadow fading of [[lsp_generate]] (`lsp[:, :, 2]`); `None`: 0 dB, which suits rays from path data
  ([[gbsm.paths2rays]]), whose powers include the path loss; float, `(1,)` or `(n_snap,)`; default: None
- **`tx_pos`**, **`rx_pos`** — Tx and Rx positions in m; `None`: the positions of `rays`; `(3, n_snap)` or `(3,)`;
  default: None
- **`tx_orientation`**, **`rx_orientation`** — Orientation of the Tx and Rx array as Euler angles (bank, tilt, heading)
  in rad, e.g. the sector heading of a BS; `None`: (0, 0, 0), the array as it is defined; `(3, n_snap)` or `(3,)`;
  default: None
- **`kf_ratio`** — KF(snapshot) / KF(drop) at `i_freq`, >= 0, from [[lsp_generate]] (`lsp[:, :, 1]`) at the snapshot
  positions; `None`: 1, the K-factor of the rays; `(n_snap,)` or `(1,)`; default: None
- **`ray_loss_dB`** — Extra loss per ray in dB at `i_freq`, e.g. of [[screen_loss]]; positive values attenuate, Inf
  gives zero power, NaN and -Inf raise. Applied to the kept rays (Notes) after the K-factor rescale; one row per ray of
  the ray dict, where the rows of the other rays have no effect; `None`: no extra loss; `(n_ray, n_snap)` or `(n_ray,)`;
  default: None
- **`stack`** — Snapshot layout of `chan` as in [[channel]]; default: `False`
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

## Outputs:
- **`chan`** — Channel dict, keys in [[channel]]: per snapshot the taps, shape `(n_rx, n_tx, n_tap)`, or with `"rays"`
  the paths, shape `(n_rx, n_tx, n_path)`
- **`par`** — Dict with the keys below

## Keys of par:

| Name | Size | Content |
| --- | --- | --- |
| `tap` | `(n_tap,)` or `(n_path,)` | Tap index per output tap or per path; uint32 |
| `path_type` | `(n_tap,)` or `(n_path,)` | 0 = LOS, 1 = GR, 2 = NLOS per path; per tap the type of its rays, 2 if they differ; uint32 |
| `cluster` | `(n_tap,)` or `(n_path,)` | Cluster per tap or path: tap index / 3, the slot of [[ssf_rays]] (0 = LOS, 1 = GR if enabled, then the NLOS clusters); uint32 |
| `n_ray_tap` | `(n_tap,)` | Number of kept rays per tap; uint32; taps only |
| `fbs_pos`, `lbs_pos` | `(3, n_kept)` | Scatterers of the kept rays at the ray-data positions; `"drift"` with taps only; float32, the precision of path data in HDF5 files |
| `gr_pos` | `(3, n_snap)` | GR point per snapshot; `"drift"` with taps and a GR ray only; float32 |
| `link_gain_dB` | `(n_snap,)` | Link gain per snapshot |
| `b_med`, `b_eff` | `(2,)` | Validity scales in m of [[ssf_scatterers]] at `i_freq`, Tx and Rx; without scatterers from a solved copy (`d_min` = 2 m) |
| `limit` | `(2,)` | Validity limit per end in m (see [[ssf_paths]]): `sqrt(λ·b_eff/8)` in `"phase"`, `0.2·b_med` in `"drift"`; Inf where `b_eff` or `b_med` is NaN |
| `ratio` | `(2,)` | Largest distance of the end from its ray-data position over the snapshots, divided by `limit` |
| `ratio_total` | scalar | `sqrt(ratio[0]² + ratio[1]²)`; valid up to 1 |

## Notes:
- **Kept rays**: the rays with power > 0 at `i_freq`, plus LOS and GR. Only they enter the channel: per snapshot their
  paths of [[ssf_paths]] at the snapshot positions. `ray_loss_dB` is applied to them afterwards and does not change
  which rays are kept, the taps or the delay weights
- **Taps** (without `"rays"`): one tap per distinct tap index of the kept rays (see [[gbsm_rays]]), in ascending index
  and fixed per call; LOS and GR taps are present whenever `rays` holds them, also at zero power. The delay of a tap per
  element pair is the mean of the rays' delays weighted by `rays["power"]` at `i_freq` (equal weights where they sum to
  0)
- **Rays** (`"rays"`): one path per kept ray, in ray order. Taps are exact for `"38.901"` and `"38.901_MF"`, whose rays
  in a tap share one delay; for `"quadriga"` and the `_LB` methods, a tap sums rays of different delays and is exact
  only at the carrier, so use `"rays"` for wide bands
- **Mobility**: `"phase"` uses [[channel.planar]] with the arrays at the positions of `rays` and the orientations of the
  snapshot; delays, path lengths and angles stay those of the ray-data positions. `"drift"` uses [[channel.spherical]]
  with the arrays at the positions and orientations of the snapshot
- **Snapshots**: `n_snap` is the largest column count of the positions and orientations (1 if all are `None`); each has
  1 or `n_snap` columns, `link_gain_dB` and `kf_ratio` 1 or `n_snap` entries, `ray_loss_dB` 1 or `n_snap` columns; one
  column or entry applies to all snapshots. A static link with a gain per snapshot repeats its position
- **Visibility regions** of the rays (`vis_region`) weight the Tx elements, see [[gbsm_rays]]
- **Power**: the path powers are the ray powers with the link gain, the K-factor rescale and `ray_loss_dB`; they are not
  scaled to a total of 1. `initial_position` of `chan` stays 0
- **Errors**: raises `ValueError` for an invalid `tx_array` or `rx_array`, an invalid ray dict, `"drift"` without
  scatterers or with a GR ray at moved ends without permittivity or below z = 0, and a column or entry count other than
  1 or `n_snap`

## See also:
- [[gbsm_rays]] (the ray dict)
- [[ssf_paths]] (paths of one link at one position, validity limits)
- [[ssf_scatterers]] (scatterers for `"drift"`, `b_med` and `b_eff`)
- [[gbsm.paths2rays]] (ray data from path data)
- [[channel]] (the returned channel dict)
MD!*/

py::tuple gbsm_channel(const py::dict &tx_array,
                       const py::dict &rx_array,
                       const py::dict &rays,
                       py::handle flags,
                       arma::uword i_freq,
                       py::handle link_gain_dB,
                       py::handle tx_pos,
                       py::handle rx_pos,
                       py::handle tx_orientation,
                       py::handle rx_orientation,
                       py::handle kf_ratio,
                       py::handle ray_loss_dB,
                       py::handle stack,
                       const py::handle &strict)
{
    // Read inputs; the library validates the arrays
    const auto tx_array_a = qd_python_dict2arrayant(tx_array, "tx_array", strict, true);
    const auto rx_array_a = qd_python_dict2arrayant(rx_array, "rx_array", strict, true);
    const auto rays_a = qd_python_dict2gbsm_rays(rays, "rays", strict);
    const auto link_gain_dB_a = qd_python_numpy2arma_Col<double>(link_gain_dB, true);
    const auto tx_pos_a = qd_python_numpy2arma_Mat<double>(tx_pos, true);
    const auto rx_pos_a = qd_python_numpy2arma_Mat<double>(rx_pos, true);
    const auto tx_orientation_a = qd_python_numpy2arma_Mat<double>(tx_orientation, true);
    const auto rx_orientation_a = qd_python_numpy2arma_Mat<double>(rx_orientation, true);
    const auto kf_ratio_a = qd_python_numpy2arma_Col<double>(kf_ratio, true);
    const auto ray_loss_dB_a = qd_python_numpy2arma_Mat<double>(ray_loss_dB, true);
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");
    const bool stack_b = qd_python_flag(stack, false, "stack");

    // The result is returned by value and copied
    const auto chan = quadriga_lib::gbsm_channel(
        tx_array_a, rx_array_a, rays_a, flags_l, i_freq, link_gain_dB_a,
        tx_pos_a, rx_pos_a, tx_orientation_a, rx_orientation_a, // None or empty = omitted
        kf_ratio_a, ray_loss_dB_a);

    py::dict par;
    for (size_t k = 0; k < chan.par_names.size(); ++k)
        par[chan.par_names[k].c_str()] = qd_python_any2numpy(chan.par_data[k]);
    return py::make_tuple(qd_python_channel2dict(chan, arma::uvec(), false, stack_b), par);
}

/*!MD
# screen_loss
Loss of rays by rectangular screens near the receiver

- People, vehicles and other objects near a terminal block some of its rays. This function computes the loss of each ray
  by rectangular screens with the knife-edge model of blockage model B (TR 38.901 clause 7.6.4.2, eqs. (7.6-29) and
  (7.6-30)), per screen and frequency, and sums the losses of all screens in dB
- The screens model the blockers (Table 7.6.4.2-5); their positions, sizes and motion are inputs of the caller
- Pass the result as `ray_loss_dB` to [[gbsm.channel]], one column per snapshot (Notes)

## Usage:
```
loss_dB = quadriga_lib.gbsm.screen_loss( center_freq, tx_pos, rx_pos, aoa, eoa, screen_pos, \
    screen_size, *, path_type, lbs_pos )
```

## Inputs:
- **`center_freq`** — Carrier frequencies in Hz, finite and > 0; `(n_freq,)`
- **`tx_pos`** — Tx position in m, used by LOS rays; `(3,)`
- **`rx_pos`** — Rx position in m; `(3,)`
- **`aoa`**, **`eoa`** — Azimuth and elevation of arrival in rad, GCS; `(n_ray,)`
- **`screen_pos`** — Screen centres in m; `(3, n_screen)`, `n_screen = 0` allowed; one screen also `(3,)` or `(1, 3)`
- **`screen_size`** — Width and height of each screen in m, finite and > 0; `(2, n_screen)`; one screen also `(2,)` or
  `(1, 2)`
- **`path_type`** — Path type, 0 = LOS, 1 = GR, 2 = NLOS; `None`: all NLOS; `(n_ray,)`; default: None
- **`lbs_pos`** — Last-bounce scatterer positions in m, one column per ray as the path data of [[ssf_paths]] and
  [[channel]]; columns of LOS rays are not used; `None`: the plane-wave form of the TR; `(3, n_ray)`; default: None

## Outputs:
- **`loss_dB`** — Loss in dB, >= 0; `(n_ray, n_freq)`

## Notes:
- **Geometry**: each screen is turned about its centre to face the ray, with horizontal top and bottom edges. The edge
  distances are those of the screen centre in ray coordinates: along the direction from the Rx towards the source of the
  ray (`aoa`, `eoa`), horizontal across it (along `(-sin(aoa), cos(aoa), 0)`, also for a vertical ray), and
  perpendicular to both
- **Path types**: LOS rays (`path_type` 0) use the path difference over both ends, with the Tx as the source on the ray.
  NLOS and GR rays use, as in the TR, the distance to the receiver only (a plane wave: screens beyond the last scatterer
  also attenuate), or with `lbs_pos` the path difference over both ends with their last-bounce scatterer as the source
  (GR: the specular point). GR rays are not covered by the TR. A screen behind the receiver, and in the two-end forms
  one beyond the source, gives no loss
- **Use with [[gbsm.channel]]**: per snapshot, `center_freq` = `rays["center_freq"][i_freq]`, the snapshot
  positions as `tx_pos`, `rx_pos`, and as angles `rays["aoa"]`, `rays["eoa"]` (`"phase"`) or the angles of [[ssf_paths]]
  at the snapshot (`"drift"`; its rows are the kept rays, placed with `ray_ind`); `lbs_pos` from `rays["lbs_pos"]` after
  [[ssf_scatterers]] or from [[ssf_paths]] (`"drift"` only; empty: plane wave), in the order of the angles; the column
  is one snapshot of `ray_loss_dB`
- **Screens near the transmitter**: exchange the ends (departure angles, positions, `fbs_pos` for `lbs_pos`)
- **Errors**: raises `ValueError` for invalid input

## See also:
- [[gbsm.channel]] (applies the loss per ray and snapshot)
- [[ssf_paths]] (arrival angles at moved positions)
MD!*/

py::array_t<double> screen_loss(const py::array_t<double> &center_freq,
                                const py::array_t<double> &tx_pos,
                                const py::array_t<double> &rx_pos,
                                const py::array_t<double> &aoa,
                                const py::array_t<double> &eoa,
                                const py::array_t<double> &screen_pos,
                                const py::array_t<double> &screen_size,
                                py::handle path_type,
                                py::handle lbs_pos)
{
    const auto center_freq_a = qd_python_numpy2arma_Col<double>(center_freq, true);
    const auto tx_pos_a = qd_python_numpy2arma_Mat<double>(tx_pos, true);
    const auto rx_pos_a = qd_python_numpy2arma_Mat<double>(rx_pos, true);
    const auto aoa_a = qd_python_numpy2arma_Col<double>(aoa, true);
    const auto eoa_a = qd_python_numpy2arma_Col<double>(eoa, true);
    const auto screen_pos_a = qd_python_numpy2arma_Mat<double>(screen_pos, true);
    const auto screen_size_a = qd_python_numpy2arma_Mat<double>(screen_size, true);
    const auto path_type_a = qd_python_u32_entries(path_type, "path_type");
    const auto lbs_pos_a = qd_python_numpy2arma_Mat<double>(lbs_pos, true);

    const arma::mat loss_dB = quadriga_lib::screen_loss(center_freq_a, tx_pos_a, rx_pos_a, aoa_a, eoa_a, screen_pos_a,
                                                        screen_size_a, path_type_a, lbs_pos_a);
    return qd_python_copy2numpy(&loss_dB);
}

