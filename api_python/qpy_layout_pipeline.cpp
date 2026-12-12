// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python_types.hpp"

/*!SECTION
Network layouts and mobility
SECTION!*/

/*!MD
# get_channels_layout
Channel coefficients of a layout in one call

- Computes the channels in one call from the layout: one channel per Tx node, Rx node and frequency, for the pairs in
  `layout["pairing"]` (empty: all pairs); `i_tx_node` selects one Tx node per terminal or, with `"all"`, only marks
  it in `chan_ind`; [[get_channels_from_rays]] is the third stage alone, from given rays
- Supports tracks (with times or speeds), point drops that move with their speed, tracks of several segments, joined by
  the cross-fade of [[crossfade_segments]], and both output forms, taps and rays (flag `"rays"`)
- Runs the stages [[init_link_states]], [[generate_rays]] and [[get_channels_from_rays]] with their default settings;
  the results are those of the stages called one by one
- Without link states in `layout["links"]`, draws them for this call only and leaves the layout unchanged; with link
  states, uses them, also when they were edited

## Usage:
```
channels, chan_ind = quadriga_lib.layout.get_channels_layout( layout, *, flags, i_tx_node, times, \
    overlap, method, seed, config_dirs, stack, strict )
```

## Inputs:
- **`layout`** — Layout with `center_freq`, see [[layout]]; antennas as evaluated in `layout["antenna"]`, nodes without
  one use the generic antenna (see [[get_channels_from_rays]])
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes));
  default: none
  - `"rays"`: one path per ray; without it, the rays summed per tap, see [[gbsm.channel]]
  - `"phase"`: path model with plane waves ([[ssf_models]]), as in [[get_channels_from_rays]]; the default for the TR
    methods
  - `"drift"`: path model with spherical waves ([[ssf_models]]), as in [[get_channels_from_rays]]; the default for
    `"quadriga"`; not together with `"phase"`
  - `"oxygen"`: oxygen absorption of each path over its length, TR 38.901 clause 7.6.1 (see [[ssf_models]]); applied on
    top of the link gain, so also with `"nolinkgain"`
  - `"nolinkgain"`: the link gain left out of the coefficients, as in [[get_channels_from_rays]]
  - `"all"`: with `i_tx_node`, the channels to all Tx nodes of the pairs, as in [[get_channels_from_rays]]
- **`i_tx_node`** — Tx node of each Rx terminal, 0-based, e.g. from [[attach_terminals]]; `None` = all Tx nodes;
  default: None; `(n_rx_terminal,)`
- **`times`** — Times in [s] at which all nodes are sampled along their tracks, see [[sample_track]]; one time grid for
  all nodes; `None` = each row of a node's positions is one snapshot; default: None; `(n_snap,)`
- **`overlap`** — Length of the cross-fade ramp between consecutive segments as a part of the shorter one, in [0, 1],
  centered on the first row of the new segment; 0 = a switch at that row, see [[crossfade_segments]]; default: 0.5
- **`method`** — `"38.901"`, `"38.901_MF"`, `"38.901_LB"`, `"38.901_MF_LB"` or `"quadriga"`; `""` = the method of filled
  links, else `"38.901"`; another method than that of filled links raises an error; default: `""`
- **`seed`** — Master seed for empty links, as in [[init_link_states]]; with filled links only -1; default: -1
- **`config_dirs`** — Folders of user conf files for empty links, searched before the shipped folder; str or list of
  str; default: None
- **`stack`** — Snapshot layout of the channels as in [[channel]]; default: `False`
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

## Outputs:
- **`channels`** — Channels, Tx node fastest, then Rx node, then frequency; list of channel dicts, see
  [[channel]]
- **`chan_ind`** — Indices of each channel, 0-based; int64; `(5, n_channel)`:
  - row 0: Tx node, the entry of `layout["tx"]`
  - row 1: Rx node, the entry of `layout["rx"]`
  - row 2: frequency, the entry of `layout["center_freq"]`
  - row 3: propagation link of the first segment that holds a snapshot, the entry of `layout["links"]`
  - row 4: serving Tx node of the terminal of the Rx node, from `i_tx_node`; the number of Tx nodes without it

## Example:
```
import quadriga_lib as qd
layout = qd.layout.generate_layout( "UMa", 1, [3.5e9] )
channels, chan_ind = qd.layout.get_channels_layout( layout )
```

## Notes:
- **Memory**: the links are processed in batches of at most 256 propagation links (the segments of a track in one
  batch), so that the rays of one batch bound the memory; the results do not depend on the batches
- **Link states**: `layout["links"]` holds none when `layout["links"]["method"]` is empty, e.g. after
  `layout["links"] = {}`. With link states, `seed` and `config_dirs` are not used. A layout without linked pairs gives
  an empty result
- **Scatterers**: the path model `"drift"` (also without a path-model flag with `"quadriga"`) solves the scatterers
- **Selected Tx nodes**: `i_tx_node` selects the channels as in [[get_channels_from_rays]]; rays are generated only for
  the links of each terminal to the site of its Tx node (with `"all"`: of all pairs). With `i_tx_node` from
  [[attach_terminals]], pass the same layout with its link states; link states drawn in this call can differ, e.g. with
  another seed
- **Link row** of `chan_ind`: as in [[get_channels_from_rays]]; for links drawn in this call, row 3 is the index that
  [[init_link_states]] gives the same link of the layout; the link states are those of this call

## See also:
- [[init_link_states]], [[generate_rays]], [[get_channels_from_rays]] (the three stages)
- [[generate_layout]] (layouts of the TR scenario families)
- [[get_link_lsp]] (large-scale parameters of the links; it needs the link states, so call [[init_link_states]] first
  and pass that layout to both functions)
MD!*/
py::tuple get_channels_layout(const py::dict &layout,
                              py::handle flags,
                              py::handle i_tx_node,
                              py::handle times,
                              double overlap,
                              const std::string &method,
                              long long seed,
                              py::handle config_dirs,
                              py::handle stack,
                              const py::handle &strict)
{
    const auto lay = qd_python_dict2layout(layout, true, "layout", strict);
    const auto i_tx_node_a = qd_python_numpy2arma_Col<arma::uword>(i_tx_node, true, false, "i_tx_node");
    const auto times_a = qd_python_numpy2arma_Col<double>(times, true);
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");
    const auto config_dirs_v = qd_pl_config_dirs(config_dirs);
    const bool stack_b = qd_python_flag(stack, false, "stack");

    arma::umat chan_ind;
    const auto chan = quadriga_lib::get_channels_layout(lay, flags_l, i_tx_node_a, times_a, overlap, method, (arma::sword)seed,
                                                        config_dirs_v, &chan_ind);
    return py::make_tuple(qd_python_channel2list(chan, false, stack_b), qd_python_copy2numpy<arma::uword, py::ssize_t>(&chan_ind));
}

/*!MD
# init_link_states
Draw the discrete state of the propagation links of a layout (stage 1 of the channel pipeline)

- Draws for each propagation link (one site, one terminal, one segment) the state that the later stages need: the wrap
  image, the scenario (conf file), the LOS and indoor state and the seeds, stored in `layout["links"]` ([[layout]])
- The states follow from the seeds and the positions, so adding a terminal does not change the states of the others
- `layout["pairing"]` does not limit the links; it selects at the output of the channel functions

## Usage:
```
layout_out = quadriga_lib.layout.init_link_states( layout_in, *, method, flags, anchor, o2i_low, \
    blockage, sos_preset, seed, config_dirs, strict )
```

## Inputs:
- **`layout_in`** — Layout, valid, with `center_freq`, see [[layout]]
- **`method`** — `"38.901"`, `"38.901_MF"` (TR 38.901 clause 7.6.5.1), `"38.901_LB"`, `"38.901_MF_LB"` (clause 7.6.2.2)
  or `"quadriga"`, see [[ssf_models]] and [[generate_rays]]; default: `"38.901"`
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = none
  - `"polvar"`: polarization power variability of TR 38.901 clause 7.6.16; TR methods only
  - `"sns"`: visibility regions at the Tx arrays (spatial non-stationarity, TR 38.901 clause 7.6.14.1.3, see
    [[ssf_models]]); stored in the links as `sns`; [[generate_rays]] draws them, and the channels and the `"rsrp"` rule
    of [[attach_terminals]] apply them
  - `"nearfield"`: curved wavefronts at the Tx arrays (near field, TR 38.901 clause 7.6.13, see [[ssf_models]]); stored
    in the links as `nearfield`; [[generate_rays]] draws them, and the channels and the `"rsrp"` rule of
    [[attach_terminals]] apply them
  - `"blockage"`: blockers around each terminal (TR 38.901 clause 7.6.4.1, blockage model A; [[ssf_models]]), stored in the
    links as `blockage`
  - `"selfblock"`: the self-blocking region of each terminal ([[ssf_models]]); the mode comes from the grip of its antenna, so
    call [[set_grip]] before [[attach_terminals]] and the channels; a terminal without a grip gets landscape
- **`anchor`** — Ray models of the `_MF` and `_LB` methods; `[anchor_freq, bandwidth, n_ray_max]`; default: None:
  - `anchor_freq`: anchor frequency of `"38.901_MF"` and `"38.901_MF_LB"` in Hz; default: 2 GHz
  - `bandwidth`: in Hz, for the number of rays per cluster of the `_LB` methods (Notes); default: 0, only the array
    size counts
  - `n_ray_max`: upper limit of the rays per cluster of the `_LB` methods (M_max of TR 38.901 eq. (7.6-8)), 1 to
    1000; default: 100, the only value of the other methods
- **`o2i_low`** — Share of the low-loss model among the building UTs of UMa and UMi, in [0, 1], `(1,)`; the other
  families have one building model; `None` = the share of TR 38.901 Table 7.8-1 (0.5); default: None
- **`blockage`** — The blockers of `"blockage"` (see [[ssf_models]]); the span of each blocker is uniform
  between its minimum and maximum; NaN or a missing entry: the default; default: None (all defaults);
  `[n_blocker, width_min, width_max, height_min, height_max, distance, d_corr, speed]`:
  - `n_blocker`: number of blockers per terminal, 0 to 100; default: 4
  - `width_min`: smallest azimuth span in degrees, > 0; default: UMi, UMa, SMa, RMa: 5°; InH, InF: 15°
  - `width_max`: largest azimuth span in degrees, at least `width_min` and < 60°; default: UMi, UMa, SMa, RMa: 15°;
    InH, InF: 45°
  - `height_min`: smallest elevation span in degrees, > 0; default: 5°
  - `height_max`: largest elevation span in degrees, at least `height_min` and < 60°; default: UMi, UMa, SMa, RMa: 5°;
    InH, InF: 15°
  - `distance`: of the blockers from the terminal in m; default: UMi, UMa, SMa, RMa: 10 m; InH, InF: 2 m
  - `d_corr`: correlation distance of the blocker centers in m; default: UMi, UMa, SMa, RMa: 10 m outdoors and in cars,
    5 m in buildings; InH, InF: 5 m
  - `speed`: of the blockers in m/s, for the correlation time `d_corr / speed`; default: 0, static
- **`sos_preset`** — SOS preset of the GBSM random sets, see [[sos.preset]]; `""` = `Exp256` (TR methods), `Comb256`
  (`"quadriga"`); default: `""`
- **`seed`** — Master seed, >= -1; -1 = `layout_in["seed"]`, if that is -1 one draw of the system random device. The
  seed used is written to `layout_out["seed"]`; default: -1
- **`config_dirs`** — Folders of user conf files, searched before the shipped folder; str or list of str; default: None
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

## Outputs:
- **`layout_out`** — The layout with `links` and `seed` set; the rest is unchanged

## Notes:
- **Links**: one per site, terminal and segment, for pairs farther apart than 1e-4 m at the first row, terminal-major
  (all sites of terminal 0 first). Co-located pairs have no link; a later segment that starts at the site raises an
  error. A layout without any pair farther apart gives links without entries, and the later stages return empty results
- **Scenario** of a link: the `scenario` value of the terminal, else that of the site. A scenario family (e.g. `UMa`)
  draws the LOS and indoor state, a conf name of the family table (e.g. `UMa_NLOS_O2I`, also with the prefix
  `3GPP_38.901_v19_`) fixes them, and any other name is a user conf file, used in either state without O2I loss. A conf
  that several families list (`InH_LOS`, `InF_LOS`) belongs to the family of the site if that lists it, else to the
  first. Conf files are found by name as in [[conf_file_read]], the folders of `config_dirs` first, so a file
  `UMa_NLOS.conf` there replaces the shipped file of that conf, as does a copy under the full name of the shipped file
  (e.g. `3GPP_38.901_v19_UMa_NLOS.conf`)
- **Wrap image** (`layout["links"]["image"]`): the lattice image $m a_1 + n a_2$ of the site (`layout["wrap"]`; one
  vector: $m a_1$) nearest in 2D to the first position of the terminal; all distances of the link use this virtual site
  position, the `tx_pos` of its rays and channels
  - Ties go to the lower index
  - Indices 0-6: 0, $+a_1$, $-a_1$, $+a_2$, $-a_2$, $+(a_1 - a_2)$, $-(a_1 - a_2)$
  - Then ring by ring: ring $k = \max(|m|, |n|, |m + n|)$ starts at index $1 + 3k(k - 1)$ and lists the points
    $(m, n) = (k - j, j)$ for $j = 0 \ldots k - 1$, $(-j, k)$ for $j = 0 \ldots k - 1$ and $(k, -j)$ for
    $j = 1 \ldots k$, each followed by its negative
  - One vector: $2k - 1$ is $+k a_1$, $2k$ is $-k a_1$
- **O2I state** per terminal ([[lsf_models]]), from spatially correlated fields at its first position (TR 38.901 clause
  7.6.3.3): building UTs with the share of TR 38.901 Table 7.2-1 (0.8 in UMa and UMi), Table 7.2-3 (0.5 in RMa) and
  Table 7.8-1A (0.8 in SMa), the other UTs outdoors or, in RMa and SMa, in cars; residential or commercial building in
  SMa (0.9); the O2I model and `d2d_in` as in [[o2i_loss]]. The values `indoor`, `floor` and `d2d_in` of the Rx nodes
  fix them; an exact conf name that contradicts a fixed `indoor` raises an error
- **One O2I state per terminal** (TR 38.901: all the links from a UT have the same indoor/outdoor state): a terminal
  linked to sites of several families has the state of the first family with O2I in site order, and an exact name on a
  site fixes it for the links to all sites; InH and InF have none
- **LOS state** per link ([[lsf_models]]): a uniform field per site, image and family at the first position of the
  segment, at the `LOS_state_lambda` of the NLOS conf (InF with `d_clutter`: `d_clutter / 2`), below [[los_probability]]
  at $d_\mathrm{2D,out} = \max(d_\mathrm{2D} - d_\mathrm{2D,in}, 0)$; InF-HH is always LOS
- **Segments**: on the Rx nodes, a row whose `scenario` or `indoor` differs from the row before it starts a segment (an
  empty `scenario` differs from an explicit one). A segment has its own propagation links (order: terminal, site,
  segment), LOS state, indoor state, conf and seed, drawn at its first row, with the distances to a moving site at the
  time of the segment start. The wrap image and the O2I random values (`o2i_rnd`, `o2i_model`, a drawn indoor state) are
  those of the first row of the track; a fixed `d2d_in` must be equal at all segment starts. A segment keeps its LOS
  state and its ray data along its length; the ray data are valid only up to the validity limit of the path model
  ([[ssf_models]]), which the layout functions do not check, so long tracks must be split into explicit segments by the
  user
- **Random values**: [[sos.rand]] with the preset `Exp256`; each field has its own seed, hashed from the site seed (else
  the layout seed) and a key of its purpose, site, image and family or conf. `gbsm_seed` is the seed of
  [[gbsm.init]]
- **Rays per cluster** of the `_LB` methods follow TR 38.901 eq. (7.6-8), per site, scenario and
  frequency:
  $$ M = \min\left(\max\left(M_t M_\mathrm{AOD}, M_\mathrm{min}\right), M_\mathrm{max}\right), \quad
  M_t = \lceil 2 c_\mathrm{DS} B \rceil, \quad M_\mathrm{AOD} = \lceil 2 c_\mathrm{ASD} D_h / \lambda \rceil $$
  - $c_\mathrm{DS}$ in s and $c_\mathrm{ASD}$ in rad from the scenario (Table 7.5-6), $B$ = `bandwidth` in Hz,
    sparseness 0.5; each factor at least 1
  - $D_h$: the largest horizontal size ([[calc_aperture]]) of the arrays of the site's nodes; an antenna spaced in
    wavelengths must be evaluated first (`eval_antennas`), nodes without an array count as 0
  - $M_\mathrm{min}$ = `NumSubPaths`, $M_\mathrm{max}$ = `n_ray_max`
  - $M_\mathrm{ZOD}$ is taken as 1: it depends on the link (its ZSD), and in the TR calibration setups it was 1 or did
    not change $M$; so the count does not depend on the other terminals
- **Memory** of the ray generation grows with the links per group, $M$ and the number of frequencies: one UMi site with
  450 links at three frequencies took about 0.7 GB on one thread at $M$ = 100 and 2.2 GB at $M$ = 400
- **Frequencies**: the TR methods draw the cluster and ray sets of frequency `k` with the index `k` into
  `layout["center_freq"]`, so a frequency inserted below another changes the rays of the higher bands
- **Layout hash**: covers the positions, names, sectors, frequencies, site seeds, `scenario` values, the O2I columns,
  clutter, scenario overrides, wrap vectors and whether a site moves. The later stages raise an error when it no longer
  matches the layout; `layout["links"] = {}` discards the links. Orientations, antennas and `pairing` may change without
  new links
- **Forced states**: editing `los` or `indoor` of `layout["links"]` before [[generate_rays]] forces that state; the conf
  and its seed follow from it. `floor_id` and `d2d_in` stay those of the drawn state; the later stages derive the values
  of the forced state from `indoor`
- **Restoring**: the links hold the master seed they were drawn with, so a copy of `layout["links"]` can be restored
  after another realization
- **`layout_in` / `layout_out`**: the C++ in/out argument `layout` is split, so that the input stays unchanged

## See also:
- [[generate_rays]], [[get_channels_from_rays]] (stages 2 and 3)
- [[get_channels_layout]] (all stages in one call)
- [[layout]] (the keys of `layout["links"]`)
MD!*/
py::dict init_link_states(const py::dict &layout_in,
                          const std::string &method,
                          py::handle flags,
                          py::handle anchor,
                          py::handle o2i_low,
                          py::handle blockage,
                          const std::string &sos_preset,
                          long long seed,
                          py::handle config_dirs,
                          const py::handle &strict)
{
    auto lay = qd_python_dict2layout(layout_in, false, "layout_in", strict);
    const auto o2i_low_a = qd_python_numpy2arma_Col<double>(o2i_low, true);
    const auto anchor_a = qd_python_numpy2arma_Col<double>(anchor, true);
    const auto blockage_a = qd_python_numpy2arma_Col<double>(blockage, true);
    const auto config_dirs_v = qd_pl_config_dirs(config_dirs);

    quadriga_lib::init_link_states(lay, method, qd_python_flags(flags, {}, "flags"), anchor_a, o2i_low_a, blockage_a,
                                   sos_preset, (arma::sword)seed, config_dirs_v);
    return qd_python_layout2dict(lay);
}

/*!MD
# generate_rays
Rays of the propagation links of a layout (stage 2 of the channel pipeline)

- Runs the chain of the section [Geometry-based stochastic model](python_api.html#sec-geometry-based-stochastic-model)
  for the chosen links, from the link states of [[init_link_states]]: large-scale parameters, clusters, rays and, on
  request, the scatterers
- The rays have no antennas; [[get_channels_from_rays]] applies them. Edit the rays in between to study a change of the
  propagation, or pass them to [[attach_terminals]] and [[export_rays_qrt]]
- The rays of a link do not depend on the other requested links

## Usage:
```
rays = quadriga_lib.layout.generate_rays( layout, *, i_link, flags, strict )
```

## Inputs:
- **`layout`** — Layout with links from [[init_link_states]], see [[layout]]; raises an error if a key that determines
  the links changed since then, or if the sizes of its keys do not match
- **`i_link`** — Propagation links, 0-based, without repetition; `None` = all (none for links without entries); default:
  None; `(n_out,)`
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = none
  - `"scatterers"`: solve the first- and last-bounce scatterers, needed for the path model `"drift"`
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

## Outputs:
- **`rays`** — Rays per link and frequency, a list of `n_out` lists of `N` dicts (see [[gbsm_rays]]), `N = n_freq` with
  one frequency each for the TR methods, `N = 1` with all frequencies for `"quadriga"` (used by
  [[get_channels_from_rays]], [[attach_terminals]], [[export_rays_qrt]])

## Notes:
- **Chain**: [[gbsm.init]] and [[gbsm.draw]] of the random sets, [[path_loss]] (for `rnd_he` and the SF standard
  deviation), [[lsp_generate]], [[ssf_clusters]], [[ssf_rays]] and, with the flag `"scatterers"`, [[ssf_scatterers]],
  once for the links of one site, image, conf and seed
- **Visibility regions and near field**: with the flags `"sns"` and `"nearfield"` of [[init_link_states]] (stored in
  the links of the layout), generate_rays draws both for each link, from the `"cluster"` set of [[random_sets]] and with the same flags
  of [[ssf_rays]]; the rays then hold `vis_region` and `nf_scale`
- **Position**: the first row of the segment of the terminal and the site (moved by its wrap image) at the same time; a
  moving site is sampled at the time of the row, without times on the Rx track at the row of the same index. A site with
  more than one row or a speed moves with both ends of its links (flag `"dual"` of [[gbsm.draw]]); the other sites are
  not affected
- **TR methods**: the sum-of-sinusoids (SOS) preset of the links (default `Exp256`), no bias removal, path loss at the
  geometric distance, one set of clusters and rays per frequency (`"38.901_MF"`, `"38.901_MF_LB"`: clusters at the
  anchor frequency, rays per frequency)
- **`"quadriga"`**: bias removal over the positions of all links of the group, the outdoor part of the distances in the
  path loss (the `d2d_in` of the links passed to [[path_loss]], see its Notes; the TR methods use the geometric
  distances), the angle and polarization models of the method `"quadriga"` ([[ssf_models]]), one ray set for all
  frequencies, always with scatterers
- **Edited link states**: the conf and the seed of a link follow from its `scenario` value and the `los` and `indoor` of
  `layout["links"]`; a changed conf uses its hashed seed, an edited `gbsm_seed` is used while the conf is unchanged.
  Building UTs are on the floor of the Rx nodes (else from z) at the distance of the stored O2I inputs, the others on
  floor 0 at 0 m

## See also:
- [[init_link_states]] (stage 1), [[get_channels_from_rays]] (stage 3)
- [[ssf_rays]] (the ray data)
- [[get_link_lsp]] (the large-scale parameters the rays are drawn from)
MD!*/
py::list generate_rays(const py::dict &layout,
                       py::handle i_link,
                       py::handle flags,
                       const py::handle &strict)
{
    const auto lay = qd_python_dict2layout(layout, true, "layout", strict);
    const auto i_link_a = qd_python_numpy2arma_Col<arma::uword>(i_link, true, false, "i_link");

    return qd_pl_rays2list(quadriga_lib::generate_rays(lay, i_link_a, qd_python_flags(flags, {}, "flags")));
}

/*!MD
# get_link_lsp
Large-scale parameters of the propagation links of a layout, as drawn for their rays

- The delay spread, K-factor, shadow fading, angular spreads and cross-polarization ratio that [[generate_rays]] draws
  for each link from its conf file before it draws the clusters and rays, without drawing the rays: the output of
  [[lsp_generate]] for the random values ([[gbsm.draw]], `"lsf"`) and the SF standard deviation ([[path_loss]]) of each
  link
- The values at the segment start: the first row of the segment of the terminal and the site at its wrap image, as in
  [[generate_rays]]; the values of a link do not depend on the other requested links

## Usage:
```
lsp = quadriga_lib.layout.get_link_lsp( layout, *, i_link, strict )
```

## Inputs:
- **`layout`** — Layout with links from [[init_link_states]], see [[layout]]; raises an error if a key that determines
  the links changed since then, or if the sizes of its keys do not match
- **`i_link`** — Propagation links, 0-based, without repetition; `None` = all; default: None; `(n_out,)`
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

## Outputs:
- **`lsp`** — LSPs per link (in the order of `i_link`) and frequency, the last axis as in [[lsp_generate]]: delay spread
  DS in [s], K-factor KF and shadow fading SF as power ratios, azimuth spreads of departure and arrival ASD, ASA and
  elevation spreads ESD, ESA in [deg], cross-polarization ratio XPR (power ratio); `(n_out, n_freq, 8)`

## Example:
```
import quadriga_lib as qd
bs = qd.arrayant.generate_antenna( "3gpp", 10.0, center_freq=3.5e9 )
ut = qd.arrayant.generate_antenna( "xpol" )
chan, gain_dB, layout, chan_ind = qd.channel.tr38901( bs, ut, "UMa", 3.5e9, n_ut=10, seed=1 )
lsp = qd.layout.get_link_lsp( layout )[chan_ind[3], chan_ind[2]]     # one row of 8 per channel
los = layout["links"]["los"][chan_ind[3]]                       # LOS state per channel, 1 = LOS
```

## Notes:
- **KF**: the power of the LOS ray over that of the other rays; 1e-10 for links whose conf file has no LOS ray
  (`KF_mu` = -100 dB: NLOS and O2I). **SF**: the shadow fading of the link gain at the segment start,
  $10 \log_{10} \mathrm{SF}$ in dB
- **Drawn and measured**: how the rays reproduce these values
  - `"quadriga"`: the drawn KF and DS, at one frequency (several frequencies share the delays)
  - TR methods: random cluster delays and powers; the DS is 0.75 to 1.2 times the drawn value for 80 % of the UMa NLOS
    links, their KF slightly higher where clusters 25 dB below the strongest are dropped; the `_MF` methods shape the
    clusters with the LSPs at the anchor frequency
  - The angular spreads agree only statistically

## See also:
- [[generate_rays]] (the rays drawn from these values)
- [[channel.tr38901]] (`chan_ind` names the link of each channel)
- [[lsp_generate]] (the model of the values)
MD!*/
py::array_t<double> get_link_lsp(const py::dict &layout,
                             py::handle i_link,
                             const py::handle &strict)
{
    const auto lay = qd_python_dict2layout(layout, true, "layout", strict);
    const auto i_link_a = qd_python_numpy2arma_Col<arma::uword>(i_link, true, false, "i_link");
    const arma::cube lsp = quadriga_lib::get_link_lsp(lay, i_link_a);
    return qd_python_copy2numpy(&lsp);
}

/*!MD
# get_channels_from_rays
Channel coefficients of a layout from given rays (stage 3 of the channel pipeline)

- The channels of a layout are computed in three stages: [[init_link_states]] draws the state of each propagation link
  (LOS, indoor state, seeds), [[generate_rays]] draws its rays, and this function turns the rays into channel
  coefficients with the antennas and the motion of the nodes and the link gain; one channel per Tx node, Rx node and
  frequency
- [[get_channels_layout]] runs all three stages in one call. Use the stages one by one to inspect or edit rays, to
  generate rays in batches, or to compute several Tx-node selections from the same rays. Blockage screens of the
  layout (`layout["screens"]`, see [[layout]]) act on each ray in stage 3
- Only the channel links of the given propagation links and of the pairs in `layout["pairing"]` (empty: all) are
  computed; the sectors of a site share the rays of their propagation link; `i_tx_node` selects one Tx node per terminal
  or, with `"all"`, only marks it in `chan_ind`
- Tracks with several segments are joined by the cross-fade of [[crossfade_segments]], over a ramp centered on the
  first row of each new segment

## Usage:
```
channels, chan_ind = quadriga_lib.layout.get_channels_from_rays( layout, rays, *, flags, i_link, \
    i_tx_node, times, overlap, stack, strict )
```

## Inputs:
- **`layout`** — Layout with links from [[init_link_states]], see [[layout]]; raises an error if a key that determines
  the links changed since then
- **`rays`** — Rays of the links from [[generate_rays]], possibly edited, with the frequencies of the layout; list of
  `n_out` lists of `N` ray dicts (a ray dict alone for a link with one), `N = 1` or `n_freq`
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes));
  default: none
  - `"rays"`: one path per ray; without it, the rays summed per tap, see [[gbsm.channel]]
  - `"phase"`: path model with plane waves ([[ssf_models]]), delays and angles fixed over a segment; the default for the
    TR methods
  - `"drift"`: path model with spherical waves ([[ssf_models]]), delays and angles follow the node, needs rays with
    scatterers; the default for `"quadriga"`; not together with `"phase"`
  - `"oxygen"`: oxygen absorption of each path over its length, TR 38.901 clause 7.6.1 (see [[ssf_models]])
  - `"absolute"`: include the LOS delay in all delays
  - `"nolinkgain"`: the link gain is left out of the coefficients (0 dB), so they have no path loss, O2I loss and
    shadow fading; the K-factor ratio stays
  - `"all"`: with `i_tx_node`, the channels to all Tx nodes of the pairs, see Notes
- **`i_link`** — Propagation links (each one site, one terminal and one segment) in `layout["links"]` that `rays`
  belongs to, as passed to [[generate_rays]], 0-based: `rays[k]` is link `i_link[k]`; `None` = `rays` holds all
  links; default: None; `(n_out,)`
- **`i_tx_node`** — Tx node of each Rx terminal, 0-based, e.g. from [[attach_terminals]]; `None` = all Tx nodes;
  default: None; `(n_rx_terminal,)`
- **`times`** — Times in [s] at which all nodes are sampled along their tracks, see [[sample_track]]; one time grid for
  all nodes; `None` = each row of a node's positions is one snapshot; default: None; `(n_snap,)`
- **`overlap`** — Length of the cross-fade ramp between consecutive segments as a part of the shorter one, in [0, 1],
  centered on the first row of the new segment; 0 = a switch at that row, see [[crossfade_segments]]; default: 0.5
- **`stack`** — Snapshot layout of the channels as in [[channel]]; default: `False`
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

## Outputs:
- **`channels`** — Channels, a list (see [[channel]]), each one made by [[gbsm.channel]], which describes the taps or
  paths it holds
- **`chan_ind`** — Indices of each channel, 0-based; int64; `(5, n_channel)`:
  - row 0: Tx node, the entry of `layout["tx"]`
  - row 1: Rx node, the entry of `layout["rx"]`
  - row 2: frequency, the entry of `layout["center_freq"]`
  - row 3: propagation link of the first segment that holds a snapshot, the entry of `layout["links"]`
  - row 4: serving Tx node of the terminal of the Rx node, from `i_tx_node`; the number of Tx nodes without it

## Notes:
- **Order and names**: Tx node fastest, then Rx node, then frequency; name `<tx>:<sector>_<rx>:<sector>`, without the
  sector where all Tx nodes (or all Rx nodes) have sector 0
- **Link row** of `chan_ind`: a terminal on a track has one propagation link per segment; row 3 names the first one
  with a snapshot, the others of its site and terminal are in `layout["links"]`
- **Snapshots** of both ends from [[sample_track]] over `times`; a node with one snapshot is repeated to the count of
  the other; two tracks without `times` need equal row counts
- **Link gain** $G$ of [[lsf_models]] per snapshot: the path loss PL of [[path_loss]] with the random environment height
  `rnd_he` held at the start of the segment, the shadow fading SF and the K-factor ratio of [[lsp_generate]] from
  [[gbsm.draw]] of the `"lsf"` set at the snapshot, and the O2I loss of [[o2i_loss]] for building and car UTs with the
  model of the link state (the deviation of a building UT at the snapshot, that of a car UT at the first row of the
  terminal for its whole track, TR 38.901 eq. (7.4-4)). A link whose ends do not move is evaluated once
- **Antennas**: [[gbsm.channel]] with the node antennas at the frequency (entry `i_freq` of the list of bands of the
  antenna in `layout["antenna"]`, or entry 0 for all bands) and the Tx positions moved by the wrap image of the link.
  Nodes without an antenna use the generic antenna, as do antennas that are not evaluated, except the antennas listed
  under **Evaluation** in [[eval_antennas]]. Rays with `vis_region` apply the visibility regions at the Tx array of each
  node in its own orientation, so the sectors of a site share the regions of their link; rays with `nf_scale` the near
  field ([[ssf_models]])
- **Screens** (`layout["screens"]`, see [[layout]]): each path loses the loss of [[screen_loss]] at its snapshot, with
  the screens at the snapshot time, also in the cross-fade ramps
- **Blockers** (flags `"blockage"` and `"selfblock"` of [[init_link_states]]): the loss of [[blocker_loss]] attenuates each
  path at its snapshot, also in the cross-fade ramps
- **Frequencies**: rays with `n_freq` entries are used as entry `i_freq` (TR methods), rays with one entry at frequency
  `i_freq` (`"quadriga"`)
- **Segments**: the snapshots of a segment are those whose row (see [[sample_track]]) is in it; each segment is also
  evaluated over the cross-fade ramps into its neighbors, with its own rays, link gain and K-factor ratio, referred to
  its first row. The selected segments of a channel link must be consecutive (segments without snapshots are skipped),
  with increasing `times`
- **Segment length**: the ray data of a segment are valid only up to the validity limit of the path model
  ([[ssf_models]]: about 0.1 to 1 m with `"phase"`, 1.5 to 12 m with `"drift"`). The layout functions start a new
  segment only where the `scenario` value or the indoor state changes ([[init_link_states]]) and do not check the limit,
  so long tracks must be split into segments by the user. The channels do not hold the output `par` of [[gbsm.channel]]
  with `limit`, `ratio` and `ratio_total`; to check a segment, call [[gbsm.channel]] with its rays
- **Relative delays**: in `"phase"` the paths of each segment relative to its own LOS, in `"drift"` relative to the LOS
  at the snapshot
- **Selected Tx nodes**: `i_tx_node` keeps only the channels between the Tx node of each terminal and all its Rx nodes,
  for the whole track (no handover), and combines with `i_link` and `layout["pairing"]`. A terminal without pairs in a
  non-empty `layout["pairing"]`, or without a given propagation link to the site of its Tx node, has no channel; a
  terminal with pairs, but none with that site, raises an error. For several Tx nodes per terminal, call the function
  once for each with the same rays
  - with `"all"`, the channels to all Tx nodes of the pairs are kept, with the same checks of `i_tx_node`, which then
    only fills row 4 of `chan_ind`; a terminal without a given propagation link to the site of its Tx node keeps its
    other channels, so row 4 can name a Tx node without a channel

## See also:
- [[generate_rays]] (stage 2)
- [[get_channels_layout]] (all stages in one call)
MD!*/
py::tuple get_channels_from_rays(const py::dict &layout,
                            const py::handle &rays,
                            py::handle flags,
                            py::handle i_link,
                            py::handle i_tx_node,
                            py::handle times,
                            double overlap,
                            py::handle stack,
                            const py::handle &strict)
{
    const auto lay = qd_python_dict2layout(layout, true, "layout", strict);
    const auto rays_v = qd_pl_list2rays(rays, "rays", strict);
    const auto i_link_a = qd_python_numpy2arma_Col<arma::uword>(i_link, true, false, "i_link");
    const auto i_tx_node_a = qd_python_numpy2arma_Col<arma::uword>(i_tx_node, true, false, "i_tx_node");
    const auto times_a = qd_python_numpy2arma_Col<double>(times, true);
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");
    const bool stack_b = qd_python_flag(stack, false, "stack");

    arma::umat chan_ind;
    const auto chan = quadriga_lib::get_channels_from_rays(lay, rays_v, flags_l, i_link_a, i_tx_node_a, times_a, overlap, &chan_ind);
    return py::make_tuple(qd_python_channel2list(chan, false, stack_b), qd_python_copy2numpy<arma::uword, py::ssize_t>(&chan_ind));
}

/*!MD
# attach_terminals
Serving Tx node of each terminal of a layout by the coupling gain or by RSRP

- Evaluates every Tx node for each terminal and returns the one with the highest coupling gain or, with the flag
  `"rsrp"`, the highest RSRP, with its site and the gains of all nodes
- Pass the result as `i_tx_node` to [[get_channels_layout]] or [[get_channels_from_rays]] to compute only the channels
  of the serving Tx nodes, or all channels with the flag `"all"` of those functions and the serving node in row 4 of
  `chan_ind`; or link each terminal to its serving site in `layout["pairing"]` (see Example) for all its sectors
- One call attaches at one frequency, the band of `i_port_freq`, the first band by default; this suits networks in which
  one band decides the serving cell for all, e.g. a 3.5 GHz layer whose cells also serve the 28 GHz carriers of the same
  sites. The result is one serving Tx node per terminal

## Usage:
```
i_tx_node, i_site, gain_dB = quadriga_lib.layout.attach_terminals( layout, *, flags, i_port_freq, \
    rays, strict )
```

## Inputs:
- **`layout`** — Layout with links from [[init_link_states]], Tx nodes required if there are terminals, see [[layout]]
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes));
  default: none
  - `"rsrp"`: the RSRP of the rays decides (Notes); without it, the coupling gain
  - `"oxygen"`: oxygen absorption of each path over its length, TR 38.901 clause 7.6.1 (see [[ssf_models]]); also in the
    gains and the choice of the node (Notes)
- **`i_port_freq`** — `(i_tx_port, i_freq)`: port of the Tx antennas and frequency index into `layout["center_freq"]`,
  both 0-based; default: None (`(0, 0)`)
- **`rays`** — `"rsrp"`: rays of all links from [[generate_rays]], possibly edited; `None` or `[]` = generated (Notes);
  list of `n_link` lists of `N` ray dicts (a ray dict alone for a link with one), `N = 1` or `n_freq`; default: None
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

## Outputs:
- **`i_tx_node`** — Serving Tx node per terminal, 0-based (used by [[get_channels_layout]], [[get_channels_from_rays]]);
  int64; `(n_rx_terminal,)`
- **`i_site`** — Serving site per terminal, 0-based; int64; `(n_rx_terminal,)`
- **`gain_dB`** — Received power over transmitted power in dB, of each terminal from each Tx node;
  `(n_rx_terminal, n_tx_node)`
  - without `"rsrp"`: the coupling gain: path loss, shadow fading, O2I loss and the antenna gains, without small-scale
    fading
  - with `"rsrp"`: the RSRP for a transmit power of 1, i.e. the same with the small-scale fading of the rays
  - for the Tx port of `i_port_freq`, averaged over the Rx ports
  - the serving Tx node of a terminal is the column with the highest value; the SIR and SINR follow from the row of
    the terminal (Notes)

## Example:
```
import numpy as np
import quadriga_lib as qd
layout = qd.layout.generate_layout( "UMa", 1, [3.5e9] )
layout = qd.layout.init_link_states( layout )
i_tx_node, i_site, gain_dB = qd.layout.attach_terminals( layout )
chan, chan_ind = qd.layout.get_channels_layout( layout, i_tx_node=i_tx_node )   # serving sectors
layout["pairing"] = np.vstack( (i_site, np.arange( len( i_site ) )) )
chan_site, chan_ind_site = qd.layout.get_channels_layout( layout )   # all sectors of the serving sites
```

## Notes:
- **Evaluation**: at the first rows of both nodes and the frequency of `i_port_freq`, with the link states of the first
  segment, the wrap image and the antennas as in [[get_channels_from_rays]]; `layout["pairing"]` is ignored
- **Coupling gain** (default, TR 38.901 Table 7.8-1): the link gain of [[get_channels_from_rays]] plus the gain of one
  unit-gain LOS path through both antennas (port weights, element positions, orientations), as [[channel.planar]] gives
  it; no rays
- **`"rsrp"`** (TR 36.873 eq. (8.1-1)): per Rx port the sum of $\lvert h \rvert^2$ over the rays of
  [[gbsm.channel]] (flags `"rays"` and `"phase"`), link gain included, transmit power 1
- **Screens** (`layout["screens"]`, see [[layout]]): `"rsrp"` includes their loss, with the screens at the time of
  the first row of the Rx node; the coupling gain has no rays and ignores them
- **Blockers** (flags `"blockage"` and `"selfblock"` of [[init_link_states]]): `"rsrp"` includes their loss at the first
  row of the terminal; the coupling gain ignores them
- **Visibility regions and near field** (flags `"sns"` and `"nearfield"` of [[init_link_states]]): `"rsrp"` applies them
  as the channels do; the coupling gain ignores them
- **Rays**: without `rays`, `"rsrp"` generates the rays of the first segment of each link, at all frequencies of the
  layout and at the cost of one [[generate_rays]] call, from the current `layout["links"]` (also when edited), in
  batches of up to 4096 links that it discards after use. Edited rays must be passed. Passing the rays avoids generating
  them twice when the channels need them anyway
- **Oxygen** (flag `"oxygen"`, see [[ssf_models]]): `"rsrp"` attenuates each ray over its path length, as the channel
  functions do; rays that are already attenuated get the loss twice. The coupling gain subtracts
  $\alpha(f)\, d_\mathrm{3D} / 1000$ dB, with $\alpha(f)$ in dB/km of TR 38.901 Table 7.6.1-1 at the frequency $f$ of
  `i_port_freq` and the LOS distance $d_\mathrm{3D}$ in m to the wrap image of the site; the TR does not define the loss
  for this rule, so this extends it, and in NLOS $d_\mathrm{3D}$ is a lower bound of the path length. Set the flag
  `"oxygen"` the same in the channel functions
- **Ports**: both take $\lvert h \rvert^2$ of the Tx port of `i_port_freq` only (default: the first polarization,
  sub-array and beam) and average it over the Rx ports, so a dual-polarized UT (such as the generic antenna) reads 3 dB
  below one co-polarized element; a calibration sets the UT antenna of the TR. A Tx port with zero weights (a disabled
  beam) has the gain -Inf; if that port has zero weights at all Tx nodes, the call raises an error
- **Choice**: a terminal takes the highest value of its nodes; ties go to the lowest index. A Tx node without a
  propagation link (co-located) has -Inf; a terminal without any link gets node 0
- **SIR and SINR** of a terminal with one Rx node (metric 2 of TR 38.901 Tables 7.8-1 and 7.8-2; with several Rx nodes,
  `gain_dB` holds the best one for each Tx node): with $g_n = 10^{0.1 G_n}$ for the values $G_n$ of the terminal in
  `gain_dB` (-Inf gives $g_n = 0$), its serving node $s$ and all nodes transmitting with power $P$ on that port,
  $\mathrm{SIR} = g_s / \sum_{n \neq s} g_n$ and $\mathrm{SINR} = g_s / (\sum_{n \neq s} g_n + N/P)$. The noise power
  $N$ in dBm is $-174 + 10 \log_{10} B + F_\mathrm{N}$ with the bandwidth $B$ in Hz and the noise figure $F_\mathrm{N}$
  in dB; $P$ and $N$ are linear in the same unit. Without links, the SIR is NaN. For unequal powers, use $P_n g_n$ for
  $g_n$, also to choose $s$, and $N$ for $N/P$
- **Pairing**: `layout["pairing"]` holds pairs of site and terminal, so the Example links all sectors of the serving
  site, while `i_tx_node` of the channel functions selects the serving sector; given together, the pairs of a terminal
  must include the site of its Tx node. For multi-connectivity, `layout["pairing"]` may list several sites per terminal,
  e.g. all sites within a margin of the best value in `gain_dB`, and without `i_tx_node` the channel functions compute
  the links to all of them

## See also:
- [[init_link_states]], [[generate_rays]] (link states and rays)
- [[get_channels_from_rays]] (channels of the linked pairs)
MD!*/
py::tuple attach_terminals(const py::dict &layout,
                           py::handle flags,
                           py::handle i_port_freq,
                           py::handle rays,
                           const py::handle &strict)
{
    const auto lay = qd_python_dict2layout(layout, true, "layout", strict);
    const auto rays_v = qd_pl_list2rays(rays, "rays", strict);
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");
    const auto i_port_freq_a = qd_python_numpy2arma_Col<arma::uword>(i_port_freq, true, false, "i_port_freq");

    arma::uvec i_site;
    arma::mat gain_dB;
    const arma::uvec i_tx_node = quadriga_lib::attach_terminals(lay, flags_l, i_port_freq_a, rays_v, &i_site, &gain_dB);
    return py::make_tuple(qd_python_copy2numpy<arma::uword, py::ssize_t>(&i_tx_node),
                          qd_python_copy2numpy<arma::uword, py::ssize_t>(&i_site), qd_python_copy2numpy(&gain_dB));
}

/*!MD
# export_rays_qrt
Write the rays of a layout with their link gain to a QRT file

- Stores the rays of the linked pairs with their link gain as channel impulse responses (CIRs): one origin per site, one
  destination per terminal and one CIR per row of the terminal
- Separates the ray generation from the antennas: [[qrt_file_read]], [[gbsm.paths2rays]] and
  [[gbsm.channel]] turn a CIR into channels for any arrays, orientations and positions, without the GBSM
  chain
- Positions in the file are local (see [QRT file format: precision](formats.html#qrt-precision)); add the returned shift
  to the positions read back

## Usage:
```
shift = quadriga_lib.layout.export_rays_qrt( fn, layout, *, rays, strict )
```

## Inputs:
- **`fn`** — QRT file, str or path-like, replaced if it exists
- **`layout`** — Layout with links from [[init_link_states]]: one frequency for the TR methods (`"quadriga"`: 1 to 127),
  Tx nodes with one row and no speed, no wrap-around, each terminal paired with a site and no row of a terminal at a
  site position, see [[layout]]
- **`rays`** — Rays of all links from [[generate_rays]], possibly edited, one object with all frequencies per link;
  `None` = generated for batches of sites with up to 256 links, which bounds the memory; list of `n_link` lists of one
  ray dict (or the ray dicts alone); default: None
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

## Outputs:
- **`shift`** — Shift of the local coordinates in x and y in [m]; `(2,)`

## Notes:
- **Origins and destinations**: an origin at each site, with the orientation of sector 0 (else of the first node of the
  site) and the site name; a destination per terminal with its name and one CIR per row, with the orientation of the
  first node of the terminal (its nodes share their positions)
- **Content of a CIR**: the rays of the link and of the segment that holds the row (scatterers added where missing), the
  link gain and the K-factor ratio of [[get_channels_from_rays]] at the row, [[ssf_paths]] with `"drift"`. A CIR read
  back gives the channel of [[get_channels_from_rays]] (flags `"rays"` and `"drift"`) at the row within float32
  accuracy, outside the cross-fade ramps between segments
- **Screens**: the loss of `layout["screens"]` at the time of each row is in the path gains
- **Blockers**: the loss of the blockers of the links ([[init_link_states]]) at the time of each row is in the path gains
- **Reading back**: [[gbsm.paths2rays]] with the method of the links and the `n_interact` of the file as
  `path_type`, then [[gbsm.channel]] with link gain 0 and path model `"drift"`
- **Point drops with speed**: one CIR; the motion is applied at the evaluation, at the link gain of the segment start
- **Pairs**: only the pairs of `layout["pairing"]` (empty: all) are written; the other CIRs of an origin hold no paths
- **Shift**: the centroid of the site and CIR positions in x and y is subtracted; z is unchanged
- **Limits of the [QRT file format](formats.html#qrt)**: no tap index and no ground permittivity, so a CIR gives rays,
  not the taps of the TR, and moving a ground-reflection ray from a file raises an error; no visibility regions and no near
  field, so links drawn with the flags `"sns"` or `"nearfield"` of [[init_link_states]] and rays with `vis_region` or
  `nf_scale` raise an error
- The file is written to `fn + ".part"` and renamed at the end; a failed call leaves an existing file unchanged

## See also:
- [[generate_rays]], [[get_channels_from_rays]] (the rays and the link gain)
- [[qrt_file_read]], [[gbsm.paths2rays]], [[gbsm.channel]] (evaluation of the file)
MD!*/
py::array_t<double> export_rays_qrt(const py::handle &fn,
                                    const py::dict &layout,
                                    py::handle rays,
                                    const py::handle &strict)
{
    const std::string fn_s = qd_python_path(fn, "fn");
    const auto lay = qd_python_dict2layout(layout, true, "layout", strict);
    const auto rays_v = qd_pl_list2rays(rays, "rays", strict);

    const arma::vec shift = quadriga_lib::export_rays_qrt(fn_s, lay, rays_v);
    return qd_python_copy2numpy(&shift);
}

