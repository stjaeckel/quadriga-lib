// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python_types.hpp"
#include "qd_helpers_gbsm.hpp"

/*!SECTION
Geometry-based stochastic model
SECTION!*/

// Permittivity 'gr_eps' (n_link, n_freq): a complex128 ndarray is used in place, other input (e.g. real) is converted
static arma::cx_mat qd_python_ssf_gr_eps(const py::handle &gr_eps)
{
    const py::array a = gr_eps.is_none() ? py::array() : py::array::ensure(gr_eps);
    if (a && a.ndim() > 2)
        throw std::invalid_argument("Input 'gr_eps' must have size (n_link, n_freq).");
    return qd_python_numpy2arma_Mat<std::complex<double>>(gr_eps, true);
}

/*!MD
# ssf_clusters
Cluster delays, powers and angles of a set of links

- The multipath of a link arrives in clusters: groups of echoes with a common delay and direction. This function turns
  the LSPs and the cluster random values of each link into its clusters (TR 38.901 clause 7.5 steps 5 to 7): the LOS
  slot, the ground reflection if enabled and the NLOS clusters, each with delay, power and angles
- The methods, the slot layout, the powers and delays and the ground reflection are described in [[ssf_models]].
  [[ssf_rays]] then splits the clusters into rays

## Usage:
```
delay, power, aod, eod, aoa, eoa, n_active = quadriga_lib.gbsm.ssf_clusters( scenpar, tx_pos, rx_pos, \
    lsp, rnd, *, method, rnd_freq, lsp_anchor, eod_offset_deg, abs_toa, gr_eps, o2i, n_cluster )
```

## Inputs:
- **`scenpar`** — Scenario parameters (from [[conf_file_read]]); used: `NumClusters`, `NumClusters_min`, `KF_mu`,
  `absTOA_mu`, `r_DS`, `LNS_ksi`, `GR_enabled`
- **`tx_pos`** — Tx positions in m; z >= 0 with ground reflection; `(3, n_link)`, or `(3,)`, `(3, 1)` or `(1, 3)` for
  all links
- **`rx_pos`** — Rx positions in m; z >= 0 with ground reflection; `(3, n_link)`
- **`lsp`** — LSPs (from [[lsp_generate]]); DS, ASD, ASA, ESD, ESA (slices 0, 3 to 6) > 0, KF (slice 1) >= 0;
  `"38.901"`: one frequency, call once per frequency; `(n_link, n_freq, 8)`
- **`rnd`** — The `"cluster"` set (from [[gbsm.draw]]), `(n_link, 14·N + 5)`. Only its first 9·N columns are used
  here, so a matrix of just these columns, `(n_link, 9·N)`, is accepted as well; the first N columns (cluster
  delays) must be in [0, 1]
- **`method`** — `"38.901"`, `"38.901_MF"`, `"38.901_LB"`, `"38.901_MF_LB"` or `"quadriga"`, see [[ssf_models]]; the
  `_LB` methods give the clusters of `"38.901"` and `"38.901_MF"`; default: `"38.901"`
- **`rnd_freq`** — One `"clsf"` set per frequency (from [[gbsm.draw]]), stacked as slices: slice `k` is the set with
  `set_type="clsf"` and `i_freq=k`; `"38.901"` takes one slice, the set of the frequency in `lsp`, also as
  `(n_link, N)`; required by the TR methods; `(n_link, N, n_freq)`; default: None
- **`lsp_anchor`** — LSPs at the anchor frequency, e.g. 2 GHz (from [[lsp_generate]]); required by `"38.901_MF"`
  and `"38.901_MF_LB"`; `(n_link, 1, 8)`; default: None
- **`eod_offset_deg`** — EoD offset in deg (from [[lsp_generate]]); used by `"38.901"`, `"38.901_LB"` and
  `"quadriga"` in NLOS scenarios; `None` = 0; `(n_link, n_freq)`; default: None
- **`abs_toa`** — Absolute TOA offset in s, >= 0 (from [[lsp_generate]]); required by `"quadriga"` in NLOS scenarios
  with `absTOA_mu > -30`; `None` = no offset; `(n_link,)`; default: None
- **`gr_eps`** — Complex relative permittivity of the ground, real part >= 1, imaginary part <= 0 (from
  [[lsp_generate]]); a real array = imaginary part 0; required if `GR_enabled > 0`; `(n_link, n_freq)`; default: None
- **`o2i`** — O2I flag per link (mean arrival elevation 0), bool or numeric array (nonzero = O2I); used by `"38.901"`
  and `"38.901_LB"` in NLOS scenarios; `None` = none; `(n_link,)`; default: None
- **`n_cluster`** — Active NLOS clusters per link in `[min(max(1, NumClusters_min - 1), N), N]`, int or float
  array of non-negative integers; `None` = N; `(n_link,)`; default: None

## Outputs:
- **`delay`** — Delays in s (used by [[ssf_rays]]); `(n_link, n_slot, n_freq)` for `"38.901_MF"` and
  `"38.901_MF_LB"`, else `(n_link, n_slot, 1)`
- **`power`** — Coefficient powers, linear (used by [[ssf_rays]]); `(n_link, n_slot, n_freq)`
- **`aod`**, **`eod`** — Azimuth in $[-\pi, \pi)$ and elevation in $[-\pi/2, \pi/2]$ of departure in rad (used by
  [[ssf_rays]]); shapes as `delay`
- **`aoa`**, **`eoa`** — Azimuth in $[-\pi, \pi)$ and elevation in $[-\pi/2, \pi/2]$ of arrival in rad (used by
  [[ssf_rays]]); shapes as `delay`
- **`n_active`** — Number of NLOS clusters with power > 0; uint32; `(n_link,)`

## Notes:
- **Slots**: slot $1 + g_\mathrm{GR} + n$ ($g_\mathrm{GR}$ = 1 with ground reflection, else 0) belongs to column `n` of
  each block of `rnd`; the slot layout and the clusters beyond `n_cluster` are in [[ssf_models]]
- **Spatial consistency**: which blocks of `rnd` to keep for moved positions: see [[ssf_models]] (Spatial consistency)
- **NLOS file names**: files named NLOS but with `KF_mu > -30` run as LOS (see [[ssf_models]])
- **`NumClusters = 1`**: `rnd` must be empty or `(n_link, 5)` (the `"cluster"` set); `rnd_freq` and
  `lsp_anchor` are not used
- **Consistent inputs**: `scenpar`, `lsp`, `rnd` and `rnd_freq` must come from the same scenario; only their sizes are
  checked

## See also:
- [[ssf_models]] (methods, slots, powers and delays)
- [[gbsm.draw]] (the random values `rnd` and `rnd_freq`)
- [[lsp_generate]] (the LSPs, EoD offset, absolute TOA and ground permittivity)
- [[ssf_rays]] (the rays of the clusters)
- [[calc_delay_spread]], [[calc_angular_spread]] (spreads of the output)
MD!*/

py::tuple ssf_clusters(py::handle scenpar,
                       const py::array_t<double> &tx_pos,
                       const py::array_t<double> &rx_pos,
                       const py::array_t<double> &lsp,
                       const py::array_t<double> &rnd,
                       const std::string &method,
                       py::handle rnd_freq,
                       py::handle lsp_anchor,
                       py::handle eod_offset_deg,
                       py::handle abs_toa,
                       py::handle gr_eps,
                       py::handle o2i,
                       py::handle n_cluster)
{
    const auto scenpar_a = qd_python_dict2scenpar(scenpar, "scenpar");
    const auto tx_pos_a = qd_python_numpy2arma_Mat<double>(tx_pos, true);
    const auto rx_pos_a = qd_python_numpy2arma_Mat<double>(rx_pos, true);
    const auto lsp_a = qd_python_numpy2arma_Cube<double>(lsp, true);
    const auto rnd_a = qd_python_numpy2arma_Mat<double>(rnd, true);
    const auto rnd_freq_a = qd_python_numpy2arma_Cube<double>(rnd_freq, true);
    const auto lsp_anchor_a = qd_python_numpy2arma_Cube<double>(lsp_anchor, true);
    const auto eod_offset_deg_a = qd_python_numpy2arma_Mat<double>(eod_offset_deg, true);
    const auto abs_toa_a = qd_python_numpy2arma_Col<double>(abs_toa, true);
    const auto o2i_in = qd_python_numpy2arma_Col<double>(o2i, true);
    const arma::u32_vec n_cluster_a = qd_python_u32_entries(n_cluster, "n_cluster");

    const arma::cx_mat gr_eps_a = qd_python_ssf_gr_eps(gr_eps);

    // O2I flags: nonzero = true
    std::vector<bool> o2i_a(o2i_in.n_elem);
    for (arma::uword i = 0; i < o2i_in.n_elem; ++i)
        o2i_a[i] = o2i_in[i] != 0.0;

    // Output allocation in numpy memory, sizes from a completed copy of 'scenpar'; with an invalid 'scenpar' the call
    // throws before any output is needed
    arma::cube delay, power, aod, eod, aoa, eoa;
    arma::u32_vec n_active;
    py::array_t<double> delay_py, power_py, aod_py, eod_py, aoa_py, eoa_py;
    py::array_t<unsigned> n_active_py;
    auto sp = scenpar_a;
    bool known = true;
    try
    {
        quadriga_lib::scenpar_validate(sp);
    }
    catch (const std::exception &)
    {
        known = false;
    }
    if (known)
    {
        const arma::uword n_link = qd_gbsm_n_link(rx_pos_a), n_freq = lsp_a.n_cols;
        const arma::uword n_slot = (arma::uword)sp.at("NumClusters") + (sp.at("GR_enabled") > 0.0 ? 1 : 0);
        const arma::uword n_fd = (method == "38.901_MF" || method == "38.901_MF_LB") ? n_freq : 1;
        delay_py = qd_python_init_output(n_link, n_slot, n_fd, &delay);
        power_py = qd_python_init_output(n_link, n_slot, n_freq, &power);
        aod_py = qd_python_init_output(n_link, n_slot, n_fd, &aod);
        eod_py = qd_python_init_output(n_link, n_slot, n_fd, &eod);
        aoa_py = qd_python_init_output(n_link, n_slot, n_fd, &aoa);
        eoa_py = qd_python_init_output(n_link, n_slot, n_fd, &eoa);
        n_active_py = qd_python_init_output(n_link, &n_active);
    }

    quadriga_lib::ssf_clusters(scenpar_a, tx_pos_a, rx_pos_a, lsp_a, rnd_a, delay, power, aod, eod, aoa, eoa, method,
                               rnd_freq_a, lsp_anchor_a, eod_offset_deg_a, abs_toa_a, gr_eps_a, o2i_a,
                               n_cluster_a, &n_active);

    return py::make_tuple(delay_py, power_py, aod_py, eod_py, aoa_py, eoa_py, n_active_py);
}

/*!MD
# ssf_rays
Rays of a set of links from their clusters

- Splits the clusters of each link into rays (TR 38.901 clause 7.5 steps 7 to 10) and returns the ray data of each link
  ([[gbsm_rays]]): per ray the delay, power, angles, polarization with its initial phase, path type and tap index
- The ray models of the methods, the ray layout and the visibility regions are described in [[ssf_models]].
  [[gbsm.channel]] turns the rays into channel coefficients with the antennas
- A pure function of the clusters, the LSPs and the random values, without a seed: a link does not depend on the other
  links of the call. `fbs_pos`, `lbs_pos` and `fallback` stay empty (see [[ssf_scatterers]])

## Usage:
```
rays = quadriga_lib.gbsm.ssf_rays( scenpar, tx_pos, rx_pos, center_freq, lsp, lsp_mu, lsp_sigma, \
    delay, power, aod, eod, aoa, eoa, rnd_ray, *, flags, method, i_freq, gr_eps, rnd_cluster )
```

## Inputs:
- **`scenpar`** — Scenario parameters (from [[conf_file_read]]); used: `NumClusters`, `NumSubPaths`, the
  `PerCluster*` keys, `GR_enabled`, `PolVar_sigma`, the `SNS_*` keys with `"sns"`, the `NF_*` keys with `"nearfield"`
- **`tx_pos`** — Tx positions in m; `(3, n_link)`, or `(3,)`, `(3, 1)` or `(1, 3)` for all links
- **`rx_pos`** — Rx positions in m; `(3, n_link)`
- **`center_freq`** — Center frequencies in Hz, > 0; `(n_freq,)`
- **`lsp`** — LSPs (from [[lsp_generate]]); only the XPR LSP is used, by `"quadriga"`; `(n_link, n_freq, 8)`
- **`lsp_mu`** — Log-domain means of the LSPs (from [[lsp_generate]]); the ESD and XPR means are used;
  `(n_link, n_freq, 8)`
- **`lsp_sigma`** — Log-domain standard deviations of the LSPs (from [[lsp_generate]]); the XPR value is used;
  `(n_link, n_freq, 8)`
- **`delay`** — Cluster delays in s (from [[ssf_clusters]]; `delay` to `eoa` are its first six outputs in this order);
  `(n_link, n_slot, n_freq)` for `"38.901_MF"` and `"38.901_MF_LB"`, else `(n_link, n_slot, 1)`
- **`power`** — Cluster powers (from [[ssf_clusters]]); `(n_link, n_slot, n_freq)`
- **`aod`**, **`eod`** — Cluster azimuth and elevation of departure in rad (from [[ssf_clusters]]); sizes as `delay`
- **`aoa`**, **`eoa`** — Cluster azimuth and elevation of arrival in rad (from [[ssf_clusters]]); sizes as `delay`
- **`rnd_ray`** — `"ray"` sets (from [[gbsm.draw]]) with `n_gen` columns; TR methods: slice `k` is the set with
  `i_freq=k`, `(n_link, n_gen, n_freq)`, or only the set of `i_freq`, `(n_link, n_gen)` or `(n_link, n_gen, 1)`;
  `"quadriga"`: the set with `i_freq=-1`, `(n_link, n_gen)` or `(n_link, n_gen, 1)`
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = none
  - `"nophase"`: all initial phases 0; without it, random initial phases from the ray set
  - `"polvar"`: TR methods: polarization power variability of TR 38.901 clause 7.6.16 on the NLOS rays, with std
    `PolVar_sigma` (key default 0: no effect)
  - `"sns"`: visibility regions at the Tx arrays (spatial non-stationarity, TR 38.901 clause 7.6.14.1.3, see
    [[ssf_models]]); writes the visibility region of each ray to the key `vis_region` ([[gbsm_rays]]); needs
    `rnd_cluster`
  - `"nearfield"`: curved wavefronts at the Tx arrays (near field, TR 38.901 clause 7.6.13, see [[ssf_models]]); writes
    the near-field scale of each ray to the key `nf_scale` ([[gbsm_rays]]); needs `rnd_cluster`
- **`method`** — Method of [[ssf_clusters]]: `"38.901"`, `"38.901_MF"`, `"38.901_LB"`, `"38.901_MF_LB"` or `"quadriga"`,
  see [[ssf_models]]; default: `"38.901"`
- **`i_freq`** — TR methods: index into `center_freq`, 0-based; `"quadriga"`: must be 0; default: 0
- **`gr_eps`** — Complex relative permittivity of the ground, imaginary part <= 0 (from [[lsp_generate]]); required
  if `GR_enabled`, else ignored; `(n_link, n_freq)`; default: None
- **`rnd_cluster`** — The `"cluster"` set (from [[gbsm.draw]]); required by the flags `"sns"` and `"nearfield"`, else
  ignored; `(n_link, 14·N + 5)`; default: None

## Output:
- **`rays`** — Ray dicts, one per link, TR methods at frequency `i_freq` only (used by [[ssf_scatterers]],
  [[ssf_paths]], [[gbsm.channel]]); `list` of `n_link` dicts

## Notes:
- **LOS and GR rays**: delay, angles and power of their slot; Jones matrix diag(1, -1) for LOS, the GR matrix of
  [[ssf_models]]
- **Frequencies**: the TR methods compute frequency `i_freq` with slice `i_freq` of `rnd_ray` (`"38.901"` takes one
  frequency); `"quadriga"` computes all frequencies with one geometry and per-frequency powers, XPR and Jones matrices

## See also:
- [[ssf_models]] (ray models, ray layout, visibility regions)
- [[ssf_clusters]] (the clusters)
- [[ssf_scatterers]] (scatterer positions and validity scales of one link)
- [[ssf_paths]] (paths of one link)
- [[gbsm.channel]] (channel coefficients from a ray dict)
- [[gbsm.paths2rays]] (ray dict from path data)
MD!*/

py::list ssf_rays(py::handle scenpar,
                  const py::array_t<double> &tx_pos,
                  const py::array_t<double> &rx_pos,
                  const py::array_t<double> &center_freq,
                  const py::array_t<double> &lsp,
                  const py::array_t<double> &lsp_mu,
                  const py::array_t<double> &lsp_sigma,
                  const py::array_t<double> &delay,
                  const py::array_t<double> &power,
                  const py::array_t<double> &aod,
                  const py::array_t<double> &eod,
                  const py::array_t<double> &aoa,
                  const py::array_t<double> &eoa,
                  const py::array_t<double> &rnd_ray,
                  py::handle flags,
                  const std::string &method,
                  arma::uword i_freq,
                  py::handle gr_eps,
                  py::handle rnd_cluster)
{
    const auto scenpar_a = qd_python_dict2scenpar(scenpar, "scenpar");
    const auto tx_pos_a = qd_python_numpy2arma_Mat<double>(tx_pos, true);
    const auto rx_pos_a = qd_python_numpy2arma_Mat<double>(rx_pos, true);
    const auto center_freq_a = qd_python_numpy2arma_Col<double>(center_freq, true);
    const auto lsp_a = qd_python_numpy2arma_Cube<double>(lsp, true);
    const auto lsp_mu_a = qd_python_numpy2arma_Cube<double>(lsp_mu, true);
    const auto lsp_sigma_a = qd_python_numpy2arma_Cube<double>(lsp_sigma, true);
    const auto delay_a = qd_python_numpy2arma_Cube<double>(delay, true);
    const auto power_a = qd_python_numpy2arma_Cube<double>(power, true);
    const auto aod_a = qd_python_numpy2arma_Cube<double>(aod, true);
    const auto eod_a = qd_python_numpy2arma_Cube<double>(eod, true);
    const auto aoa_a = qd_python_numpy2arma_Cube<double>(aoa, true);
    const auto eoa_a = qd_python_numpy2arma_Cube<double>(eoa, true);
    const auto rnd_ray_a = qd_python_numpy2arma_Cube<double>(rnd_ray, true);
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");

    const arma::cx_mat gr_eps_a = qd_python_ssf_gr_eps(gr_eps);
    const arma::mat rnd_cluster_a = rnd_cluster.is_none() ? arma::mat() : qd_python_numpy2arma_Mat<double>(rnd_cluster, true);

    const std::vector<quadriga_lib::gbsm_rays> rays =
        quadriga_lib::ssf_rays(scenpar_a, tx_pos_a, rx_pos_a, center_freq_a, lsp_a, lsp_mu_a, lsp_sigma_a, delay_a,
                               power_a, aod_a, eod_a, aoa_a, eoa_a, rnd_ray_a, flags_l, method, i_freq, gr_eps_a,
                               rnd_cluster_a);
    py::list rays_py;
    for (const auto &r : rays)
        rays_py.append(qd_pl_rays2dict(r));
    return rays_py;
}

/*!MD
# ssf_paths
Antenna-free paths of one link at one position

- Turns the rays of one link ([[gbsm_rays]]) into propagation paths at new Tx and Rx positions near the ray-data
  positions: path gains with the link gain, lengths, polarization matrices, angles and scatterers
- How the paths follow the moved ends is set by the path-model flags `"phase"` and `"drift"`, described with their
  validity limits in [[ssf_models]]; beyond the limits, draw new rays
- `"phase"`: use the outputs with [[channel.planar]] and the arrays at the positions of `rays`. `"drift"`: use them at
  the new positions with [[channel.spherical]] or [[channel.multifreq]]. [[gbsm.channel]] does this for one
  link with its antennas

## Usage:
```
path_gain, path_length, polmat, aod, eod, aoa, eoa, fbs_pos, lbs_pos, path_type, ray_ind = \
    quadriga_lib.gbsm.ssf_paths( rays, *, flags, link_gain_dB, tx_pos, rx_pos, kf_ratio, strict )
```

## Inputs:
- **`rays`** — Ray data of the link (from [[ssf_rays]], [[ssf_scatterers]], [[gbsm.paths2rays]] or [[generate_rays]]),
  see [[gbsm_rays]]; dict
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = none
  - `"phase"`: path model with plane waves; the default for the TR methods
  - `"drift"`: path model with spherical waves, needs rays with scatterers ([[ssf_scatterers]]); the default for
    `"quadriga"`; not together with `"phase"`
  - `"oxygen"`: oxygen absorption of each path over its length, TR 38.901 clause 7.6.1 (see [[ssf_models]])
- **`link_gain_dB`** — Link gain $G$ in dB at the position, per frequency: the link gain of [[lsf_models]] (from
  [[path_loss]], [[o2i_loss]] and [[lsp_generate]]); `None`: 0 dB, which suits rays from path data; `(n_freq,)`;
  default: None
- **`tx_pos`**, **`rx_pos`** — Tx and Rx position in m; `None`: the positions of `rays`; `(3,)`; default: None
- **`kf_ratio`** — KF(position) / KF(drop), >= 0, per frequency (from [[lsp_generate]], slice 1 of `lsp`, at the
  position); `None`: 1, the K-factor of the rays; `(n_freq,)`; default: None
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

## Outputs:
- **`path_gain`** — Path gains (linear); `(n_path, n_freq)`
- **`path_length`** — Path lengths in m; `(n_path,)`
- **`polmat`** — Polarization transfer matrices, real, rows as in [[channel.planar]]; `(8, n_path, n_freq)`
- **`aod`**, **`eod`** — Azimuth and elevation of departure in rad, GCS; `(n_path,)`
- **`aoa`**, **`eoa`** — Azimuth and elevation of arrival in rad, GCS (used by [[screen_loss]]); `(n_path,)`
- **`fbs_pos`**, **`lbs_pos`** — Scatterer positions in m, `lbs_pos` used by [[screen_loss]]; `(3, n_path)`, `(3, 0)` in
  `"phase"`
- **`path_type`** — Path type, 0 = LOS, 1 = GR, 2 = NLOS; int64; `(n_path,)`
- **`ray_ind`** — Index of the ray in `rays`, 0-based, e.g. to place the rows of [[screen_loss]]; int64; `(n_path,)`

## Notes:
- **Kept rays** ([[ssf_models]]): one path per kept ray, in ray order, `ray_ind` maps them to the rays (e.g.
  `rays["tap"][ray_ind]`)
- **Path quantities** per path model:

| Quantity | `"phase"` | `"drift"` |
| --- | --- | --- |
| Path length | Tx-Rx distance of `rays` + c·delay | Polyline Tx, FBS, LBS, Rx; LOS direct line; GR via the specular point |
| Angles | Ray data | Geometry: toward FBS and LBS, LOS direct line, GR toward the image points |
| `polmat` | Ray `polmat` times the displacement phase | Ray `polmat`; GR recomputed when an end moved |
| `fbs_pos`, `lbs_pos` | `(3, 0)` | Scatterers of the rays; LOS midpoint of the direct line; GR specular point |

- **Arrays in `"phase"`**: with the arrays at the new positions instead of those of `rays`, the LOS path is no longer
  identified and the displacement phase counts twice, without an error
- **Path gain** per frequency: the coefficient power $P$ of the ray; rescaled with $r$ = `kf_ratio` so that the K-factor
  changes by $r$ and LOS + NLOS keep their sum: LOS and GR by $a_L = r (S_L + S_N) / (r S_L + S_N)$, NLOS by
  $a_N = (S_L + S_N) / (r S_L + S_N)$, with $S_L$ the LOS and $S_N$ the NLOS power of the rays at that frequency (GR not
  counted); times $10^{G/10}$ with the link gain $G$ (`link_gain_dB`)
- **Ground reflection and oxygen absorption**: see [[ssf_models]]; fallback rays keep their longer polyline, also at
  the positions of `rays`
- **Validity**: in `"drift"` each path length changes by at most the displacement; [[gbsm.channel]] reports the
  displacement relative to the limit of [[ssf_models]]
- **Errors**: raises `ValueError` for invalid input; in `"drift"` also without scatterers, and for a GR ray at moved
  ends without permittivity in `rays` or with an end below z = 0

## See also:
- [[ssf_models]] (path model and validity limits)
- [[ssf_scatterers]] (scatterers for `"drift"`, validity scales `b_eff` and `b_med`)
- [[gbsm.channel]] (channel coefficients of one link over a segment)
- [[gbsm.paths2rays]] (ray data from path data, e.g. of a QRT file)
MD!*/

py::tuple ssf_paths(const py::dict &rays,
                    py::handle flags,
                    py::handle link_gain_dB,
                    py::handle tx_pos,
                    py::handle rx_pos,
                    py::handle kf_ratio,
                    const py::handle &strict)
{
    const auto rays_a = qd_python_dict2gbsm_rays(rays, "rays", strict);
    const auto link_gain_dB_a = qd_python_numpy2arma_Col<double>(link_gain_dB, true);
    const auto tx_pos_a = qd_python_numpy2arma_Col<double>(tx_pos, true);
    const auto rx_pos_a = qd_python_numpy2arma_Col<double>(rx_pos, true);
    const auto kf_ratio_a = qd_python_numpy2arma_Col<double>(kf_ratio, true);
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");

    // Outputs of unknown size (n_path), copied after the call
    arma::mat path_gain, fbs_pos, lbs_pos;
    arma::vec path_length, aod, eod, aoa, eoa;
    arma::cube polmat;
    arma::u32_vec path_type;
    arma::uvec ray_ind;
    quadriga_lib::ssf_paths(rays_a, path_gain, path_length, polmat, flags_l, link_gain_dB_a, tx_pos_a, rx_pos_a,
                            kf_ratio_a, &aod, &eod, &aoa, &eoa, &fbs_pos, &lbs_pos,
                            &path_type, &ray_ind);

    return py::make_tuple(qd_python_copy2numpy(&path_gain), qd_python_copy2numpy(&path_length),
                          qd_python_copy2numpy(&polmat), qd_python_copy2numpy(&aod), qd_python_copy2numpy(&eod),
                          qd_python_copy2numpy(&aoa), qd_python_copy2numpy(&eoa), qd_python_copy2numpy(&fbs_pos),
                          qd_python_copy2numpy(&lbs_pos), qd_python_copy2numpy<unsigned, py::ssize_t>(&path_type),
                          qd_python_copy2numpy<arma::uword, py::ssize_t>(&ray_ind));
}

/*!MD
# ssf_scatterers
Place the first- and last-bounce scatterers of the rays of one link

- The path model `"drift"` ([[ssf_models]]) keeps the scatterers of a link fixed while the Tx or Rx moves, and
  recomputes the length and angles of each path from the geometry. This function places these scatterers in a ray dict
  ([[gbsm_rays]]): for each NLOS ray a first-bounce scatterer (FBS) in the departure direction and a last-bounce
  scatterer (LBS) in the arrival direction, at equal distances from their ends, so that the path Tx, FBS, LBS, Rx has
  the length of the ray's delay
- Call it once per link after [[ssf_rays]] and before [[ssf_paths]] or [[gbsm.channel]] with `"drift"`. It
  returns a new dict with `fbs_pos`, `lbs_pos` and `fallback` of all rays; given scatterers are replaced
- It also returns the validity scales `b_med` and `b_eff`, which give how far an end can move before the path model gets
  inaccurate (Notes)

## Usage:
```
rays_out, b_med, b_eff = quadriga_lib.gbsm.ssf_scatterers( rays, *, d_min, strict )
```

## Inputs:
- **`rays`** — Ray data of one link (from [[ssf_rays]] or [[generate_rays]]), see [[gbsm_rays]]; dict
- **`d_min`** — Minimum distance of the scatterers to both ends in m, > 0; default: 2.0
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

## Outputs:
- **`rays_out`** — Ray dict with `fbs_pos`, `lbs_pos` `(3, n_ray)` and `fallback` `(n_ray,)` (uint32) (used by
  [[ssf_paths]] and [[gbsm.channel]] with `"drift"`)
- **`b_med`**, **`b_eff`** — Validity scales in m, rows Tx and Rx, column `k` for frequency `k`; `(2, n_freq)`

## Notes:
- **How far an end can move**: `b_med` and `b_eff` per frequency give the distance an end can move from the ray-data
  position before the path model gets inaccurate: about `0.2 · b_med` in `"drift"` and about
  $\sqrt{\lambda\, b_\mathrm{eff} / 8}$ in `"phase"` (see [[ssf_models]]). `b_med` is the lower power-weighted median of
  the distances Tx to FBS and Rx to LBS over the NLOS rays with power > 0, fallback rays included; NaN without NLOS
  power. `b_eff` is $\sqrt{\sum P / \sum (P / b^2)}$ over the rays with power `P > 0`, with `b` the distance to the
  scatterer (NLOS), to the other end (LOS) or the length of the GR path
- **No exact solution**: where no scatterer pair at least `d_min` from both ends fits the delay, both scatterers are
  placed at `d_min` in the ray's own directions and `fallback` is 1: the path is longer than the ray, `delay` keeps its
  value. With `d_min` = 2 m this applies to up to about 23 % of the rays (most in the TR methods without absolute TOA)
  and lengthens them by up to 25 ns (median below 5 ns), the DS of a link by up to 3 ns; `b_med` can then equal `d_min`
- **LOS, GR and rays without power**: the LOS ray and NLOS rays with zero power at all frequencies get the midpoint of
  the direct line; the GR ray gets the specular point on z = 0, which requires both ends at z >= 0
- **Shared arrays**: `rays_out` is a new dict with all keys; it shares the unchanged entries with `rays` as they are (no
  copy and no conversion: a list stays a list, and an in-place edit of `rays_out["delay"]` changes `rays["delay"]`) and
  has new arrays `fbs_pos`, `lbs_pos` and `fallback`; `rays` and its arrays are not changed, also when it already
  holds scatterers
- **Errors**: raises `ValueError` for an invalid ray dict
- **Several links**: one link per call, e.g. `rays[l], b_med, b_eff = quadriga_lib.gbsm.ssf_scatterers(rays[l])`

## See also:
- [[ssf_rays]] (ray data of a set of links)
- [[ssf_paths]] (paths at moved positions with `"drift"`)
- [[gbsm.channel]] (reports `b_med`, `b_eff` and the displacement ratios)
MD!*/

py::tuple ssf_scatterers(const py::dict &rays, double d_min, const py::handle &strict)
{
    // The input is viewed (read-only); the solver writes into three new arrays
    auto rays_a = qd_python_dict2gbsm_rays(rays, "rays", strict);
    const arma::uword n_ray = rays_a.n_ray(), n_freq = rays_a.n_freq(), n3 = 3, n2 = 2;
    auto fbs_pos_py = qd_python_init_output(n3, n_ray, &rays_a.fbs_pos);
    auto lbs_pos_py = qd_python_init_output(n3, n_ray, &rays_a.lbs_pos);
    auto fallback_py = qd_python_init_output(n_ray, &rays_a.fallback);
    rays_a.fbs_pos.zeros(), rays_a.lbs_pos.zeros(), rays_a.fallback.zeros(); // numpy memory is not initialized

    quadriga_lib::ssf_scatterers(rays_a, d_min);

    // Validity scales per frequency
    arma::mat b_med, b_eff;
    auto b_med_py = qd_python_init_output(n2, n_freq, &b_med);
    auto b_eff_py = qd_python_init_output(n2, n_freq, &b_eff);
    for (arma::uword k = 0; k < n_freq; ++k)
        b_med.col(k) = rays_a.b_med(k), b_eff.col(k) = rays_a.b_eff(k);

    // New dict with all keys: the input's objects for the unchanged keys (empty where missing), the new solver arrays
    py::dict rays_out;
    for (const char *k : qd_python_gbsm_rays_keys)
    {
        const std::string key = k;
        if (key == "fbs_pos")
            rays_out[k] = fbs_pos_py;
        else if (key == "lbs_pos")
            rays_out[k] = lbs_pos_py;
        else if (key == "fallback")
            rays_out[k] = fallback_py;
        else if (rays.contains(k) && !py::object(rays[k]).is_none())
            rays_out[k] = rays[k];
        else if (key == "gr_eps") // the only other optional key
            rays_out[k] = py::array_t<std::complex<double>>(0);
        else // a key given as None, valid for n_ray = 0: empty with the dtype of the key
            rays_out[k] = (key == "path_type" || key == "tap") ? py::array(py::array_t<unsigned>(0))
                                                               : py::array(py::array_t<double>(0));
    }
    return py::make_tuple(rays_out, b_med_py, b_eff_py);
}
