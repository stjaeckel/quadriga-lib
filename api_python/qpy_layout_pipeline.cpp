// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python_types.hpp"

/*!SECTION
Network layouts and mobility
SECTION!*/

/*!MD
# get_channels_layout
Compute the channels of a layout in one call

- Runs the three stages that compute the channels of a layout (see the
  [section description](python_api.html#sec-network-layouts-and-mobility)) with their default settings and returns
  one channel per Tx node, Rx node and frequency. The results equal those of the stages called one by one.
- Link states in the layout are used as they are, also when they were edited. A layout without link states gets them
  for this call only; the layout itself does not change.

## Usage:
```
channels, chan_ind = quadriga_lib.layout.get_channels_layout( layout, *, flags, i_tx_node, times, \
    overlap, method, seed, config_dirs, stack, strict )
```

## Inputs:
- **`layout`** — Layout with `center_freq`, see [[layout]]
- **`flags`** — Options as in [[get_channels_from_rays]]: `"rays"`, `"phase"`, `"drift"`, `"oxygen"`,
  `"nolinkgain"`, `"all"`; a `str` or a list of `str`; default: none
- **`i_tx_node`** — Serving Tx node of each Rx terminal, as in [[get_channels_from_rays]]; `None` = all Tx nodes;
  default: `None`; `(n_rx_terminal,)`
- **`times`** — Times in s at which all nodes are sampled, see [[sample_track]]; `None` = each row of a node is one
  snapshot; default: None; `(n_snap,)`
- **`overlap`** — Length of the cross-fade between consecutive segments, as in [[get_channels_from_rays]]; default: 0.5
- **`method`** — Method for links drawn in this call, as in [[init_link_states]]; `""` = the method of the link states
  in the layout, else `"38.901"`; another method than that of existing link states throws; default: `""`
- **`seed`** — Master seed for links drawn in this call, as in [[init_link_states]]; must be -1 if the layout has link
  states; default: -1
- **`config_dirs`** — Folders of user conf files for links drawn in this call, searched before the shipped folder; str
  or list of str; default: None
- **`stack`** — Snapshot layout of the channels as in [[channel]]; default: `False`
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

## Outputs:
- **`channels`** — Channels, a list, see [[channel]], ordered by Tx node, then Rx node, then frequency
- **`chan_ind`** — Index of each channel, as in [[get_channels_from_rays]]; for links drawn in this call, row 3 is the
  index that [[init_link_states]] would give; int64; `(5, n_channel)`

## Example:
```
import quadriga_lib as qd
layout = qd.layout.generate_layout( "UMa", [3.5e9], n_ut=1 )
channels, chan_ind = qd.layout.get_channels_layout( layout )
```

## Notes:
- With `i_tx_node` from [[attach_terminals]], pass the same layout with its link states; link states drawn in this
  call can differ.

## See also:
- [[init_link_states]], [[generate_rays]], [[get_channels_from_rays]] (the three stages)
- [[generate_layout]] (layouts of the TR scenario families)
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
Draw the link states of a layout: LOS and indoor state, scenario and seeds

- This is the first of the three stages that compute the channels of a layout (see the
  [section description](python_api.html#sec-network-layouts-and-mobility)). It draws the state of each propagation
  link (one site, one terminal, one segment) and stores it in the layout (`layout["links"]`, see [[layout]]).
- The states depend only on the seeds and the positions, so adding a terminal does not change the states of the
  others.

## Usage:
```
layout_out = quadriga_lib.layout.init_link_states( layout_in, *, method, flags, anchor, o2i_low, \
    blockage, sos_preset, seed, config_dirs, strict )
```

## Inputs:
- **`layout_in`** — Layout with `center_freq`, see [[layout]]
- **`method`** — `"38.901"`, `"38.901_MF"`, `"38.901_LB"`, `"38.901_MF_LB"` or `"quadriga"`, see [[ssf_models]];
  default: `"38.901"`
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  none
  - `"polvar"`: random power of each polarization component of the rays (polarization power variability, TR 38.901
    clause 7.6.16); TR methods only
  - `"sns"`: each cluster is seen by only a part of a large Tx antenna array (visibility regions, spatial
    non-stationarity, see [[ssf_models]])
  - `"nearfield"`: curved instead of plane wavefronts at the Tx arrays, for large arrays at short distances (near
    field, see [[ssf_models]])
  - `"blockage"`: random blockers around each terminal, e.g. people, that attenuate the rays from some directions
    (blockage model A, see [[ssf_models]]); set by `blockage`
  - `"selfblock"`: the region that the user's own body blocks, from the grip of the terminal ([[set_grip]]); a
    terminal without a grip is held in landscape mode
- **`anchor`** — Settings of the `_MF` and `_LB` methods; `[anchor_freq, bandwidth, n_ray_max]`; default: None:
  - `anchor_freq`: anchor frequency of the `_MF` methods in Hz; default: 2 GHz
  - `bandwidth`: bandwidth in Hz for the number of rays per cluster of the `_LB` methods (see Notes); default: 0,
    only the array size counts
  - `n_ray_max`: largest number of rays per cluster of the `_LB` methods, 1 to 1000; default: 100
- **`o2i_low`** — Share of the low-loss O2I model among the building UTs of UMa and UMi, in [0, 1]; `None` = 0.5
  (TR 38.901 Table 7.8-1); default: None
- **`blockage`** — Blockers of the flag `"blockage"`; NaN or a missing entry takes the default;
  `[n_blocker, width_min, width_max, height_min, height_max, distance, d_corr, speed]`; default: None:
  - `n_blocker`: blockers per terminal, 0 to 100; default: 4
  - `width_min`, `width_max`: range of the azimuth span in degrees, in (0, 60); default: 5° to 15° (UMi, UMa, SMa,
    RMa), 15° to 45° (InH, InF)
  - `height_min`, `height_max`: range of the elevation span in degrees, in (0, 60); default: 5° (UMi, UMa, SMa, RMa),
    5° to 15° (InH, InF)
  - `distance`: distance of the blockers from the terminal in m; default: 10 m (UMi, UMa, SMa, RMa), 2 m (InH, InF)
  - `d_corr`: correlation distance of the blockers in m; default: 10 m for terminals outdoors and in cars, 5 m in
    buildings and in InH and InF
  - `speed`: speed of the blockers in m/s; default: 0, static
- **`sos_preset`** — SOS preset of the random sets, see [[sos.preset]]; `""` = `Exp256` (TR methods), `Comb256`
  (`"quadriga"`); default: `""`
- **`seed`** — Master seed, >= 0; -1: `layout_in["seed"]` if it is set, else drawn from the system random device. The
  seed in use is written to `layout_out["seed"]`; default: -1
- **`config_dirs`** — Folders of user conf files, searched before the shipped folder; str or list of str; default: None
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

## Outputs:
- **`layout_out`** — The layout with `links` and `seed` set; the rest is unchanged

## Notes:
- **Links**: there is one link per site, terminal and segment, terminal by terminal. A site and a terminal at the same
  position have no link. `layout["pairing"]` does not limit the links; it only selects the channels.
- **Scenario**: the `scenario` value of the terminal, else that of the site, selects the conf. A scenario family (e.g.
  `UMa`) draws the LOS and indoor state, a conf name of the family (e.g. `UMa_NLOS_O2I`) fixes them, and any other
  name is a user conf file, used in every state without O2I loss. A conf file in `config_dirs` replaces the shipped
  conf of the same name (see [[conf_file_read]]).
- **Wrap image**: with `layout["wrap"]`, each link uses the image of its site nearest to the first position of the
  terminal, for the whole track. The rays and channels have the position of that image as `tx_pos`;
  `layout["links"]["image"]` stores its index (0 = the real site).
- **Indoor state**: each terminal has one indoor state for all its links, drawn with the indoor shares of the TR (e.g.
  80 % in UMa and UMi). The `indoor`, `floor` and `d2d_in` values of the Rx nodes fix it.
- **LOS state**: each link draws its LOS state from a spatially correlated field, with the probability of
  [[los_probability]].
- **Segments**: a row of an Rx node whose `scenario` or `indoor` differs from the row before starts a new segment with
  its own links. The LOS state and the rays of a segment are drawn at its first row and kept along it. The ray data of
  a segment are valid only up to the validity limit of the path model ([[ssf_models]]); the layout functions do not
  check it, so split long tracks into segments.
- **Rays per cluster** of the `_LB` methods (TR 38.901 eq. (7.6-8)), per site, scenario and frequency:
  $$ M = \min\left(\max\left(M_t M_\mathrm{AOD}, M_\mathrm{min}\right), M_\mathrm{max}\right) $$
  - $M_t = \lceil 2 c_\mathrm{DS} B \rceil$ and $M_\mathrm{AOD} = \lceil 2 c_\mathrm{ASD} D_h / \lambda \rceil$;
    $c_\mathrm{DS}$ and $c_\mathrm{ASD}$ come from the scenario, $B$ is `bandwidth`, $D_h$ the largest horizontal size
    of the site's arrays ([[calc_aperture]]; arrays not yet evaluated count as 0), $M_\mathrm{min}$ the `NumSubPaths`
    of the conf and $M_\mathrm{max}$ = `n_ray_max`.
- **Frequencies**: the TR methods draw the rays of each frequency with its index in `layout["center_freq"]`, so
  inserting a lower frequency changes the rays of the higher ones.
- **`layout_in` / `layout_out`**: the C++ in/out argument `layout` is split, so that the input stays unchanged.

## See also:
- [[layout]] (the keys of `layout["links"]`)
- [[generate_rays]], [[get_channels_from_rays]] (stages 2 and 3)
- [[get_channels_layout]] (all stages in one call)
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
Generate the rays of the propagation links of a layout

- This is the second of the three stages that compute the channels of a layout (see the
  [section description](python_api.html#sec-network-layouts-and-mobility)). For each requested link, it runs the
  [geometry-based stochastic model](python_api.html#sec-geometry-based-stochastic-model) with the link states of
  [[init_link_states]].
- The rays have no antennas, so they can be edited before [[get_channels_from_rays]] applies the antennas. The rays of
  a link do not depend on the other requested links.

## Usage:
```
rays = quadriga_lib.layout.generate_rays( layout, *, i_link, flags, strict )
```

## Inputs:
- **`layout`** — Layout with links from [[init_link_states]], see [[layout]]
- **`i_link`** — Propagation links, 0-based, without repetition; `None` = all; default: None; `(n_out,)`
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  none
  - `"scatterers"`: compute the first- and last-bounce scatterers, needed for the path model `"drift"`
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

## Outputs:
- **`rays`** — Rays per link and frequency, a list of `n_out` lists of dicts (see [[gbsm_rays]]), one per frequency for
  the TR methods, one with all frequencies for `"quadriga"` (used by [[get_channels_from_rays]], [[attach_terminals]],
  [[export_rays_qrt]])

## Notes:
- **Position**: the rays are drawn at the first row of the segment, with the site at its wrap image.
- **Methods**: the TR methods draw one set of clusters and rays per frequency (`_MF`: the clusters at the anchor
  frequency). `"quadriga"` draws one set for all frequencies, always with scatterers, and uses the outdoor part of the
  distance in the path loss.
- **Memory** grows with the rays per cluster of the `_LB` methods: one UMi site with 450 links at three frequencies
  needs about 2 GB at 400 rays per cluster.
- **Edited link states**: an edited `los` or `indoor` in `layout["links"]` selects the matching conf and its seed; an
  edited `gbsm_seed` is used while the conf is unchanged.

## See also:
- [[init_link_states]] (stage 1), [[get_channels_from_rays]] (stage 3)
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
Return the large-scale parameters that generate_rays draws for the links of a layout

- Returns the delay spread, K-factor, shadow fading, angular spreads and cross-polarization ratio that
  [[generate_rays]] draws for each link, without drawing the rays. The values hold at the first row of each segment.
- Use it to relate channels to their large-scale parameters, e.g. through the link row of the channel index (see
  Example).

## Usage:
```
lsp = quadriga_lib.layout.get_link_lsp( layout, *, i_link, strict )
```

## Inputs:
- **`layout`** — Layout with links from [[init_link_states]], see [[layout]]
- **`i_link`** — Propagation links, 0-based, without repetition; `None` = all; default: None; `(n_out,)`
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

## Outputs:
- **`lsp`** — Large-scale parameters per link and frequency, in the order of [[lsp_generate]]. Last dimension: 0 = delay
  spread DS in s; 1 = K-factor KF and 2 = shadow fading SF as power ratios; 3 to 6 = the spreads ASD, ASA, ESD
  and ESA in deg; 7 = cross-polarization ratio XPR as a power ratio; `(n_out, n_freq, 8)`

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
- **KF** is 1e-10 for links without a LOS ray (NLOS and O2I).
- **Agreement with the rays**: the rays reproduce these values only statistically. With the TR methods, the delay
  spread of the rays lies between 0.75 and 1.2 times the drawn value for 80 % of the UMa NLOS links; `"quadriga"`
  reproduces the drawn DS and KF.

## See also:
- [[generate_rays]] (the rays drawn from these values)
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
Compute the channels of a layout from given rays

- This is the last of the three stages that compute the channels of a layout (see the
  [section description](python_api.html#sec-network-layouts-and-mobility)). It applies the antennas, the motion of the
  nodes and the link gain to the rays and returns one channel per Tx node, Rx node and frequency.
- Running the stages one by one lets you edit the rays, generate them in batches, or compute several selections of Tx
  nodes from the same rays; [[get_channels_layout]] runs all three in one call.

## Usage:
```
channels, chan_ind = quadriga_lib.layout.get_channels_from_rays( layout, rays, *, flags, i_link, \
    i_tx_node, times, overlap, stack, strict )
```

## Inputs:
- **`layout`** — Layout with links from [[init_link_states]], see [[layout]]
- **`rays`** — Rays of the links from [[generate_rays]], possibly edited; list of `n_out` lists of 1 or `n_freq` ray
  dicts (a ray dict alone for a link with one)
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  none
  - `"rays"`: one path per ray; without it, the rays are summed per tap, see [[gbsm.channel]]
  - `"phase"`: path model with plane waves, see [[ssf_models]]; the default for the TR methods
  - `"drift"`: path model with spherical waves, see [[ssf_models]]; needs rays with scatterers; the default for
    `"quadriga"`
  - `"oxygen"`: oxygen absorption of each path, see [[ssf_models]]
  - `"absolute"`: include the LOS delay in all delays
  - `"nolinkgain"`: leave the link gain (path loss, shadow fading, O2I loss) out of the coefficients; the K-factor
    ratio and the oxygen absorption stay
  - `"all"`: compute the channels to all Tx nodes of the pairs also when `i_tx_node` is given; it then only fills row
    4 of `chan_ind`
- **`i_link`** — Propagation links that `rays` belongs to, as passed to [[generate_rays]], 0-based; `None` = all
  links; default: None; `(n_out,)`
- **`i_tx_node`** — Serving Tx node of each Rx terminal, 0-based, e.g. from [[attach_terminals]]; only the channels to
  it are computed (see `"all"`); `None` = all Tx nodes; default: None; `(n_rx_terminal,)`
- **`times`** — Times in s at which all nodes are sampled, see [[sample_track]]; `None` = each row of a node is one
  snapshot; default: None; `(n_snap,)`
- **`overlap`** — Length of the cross-fade between consecutive segments, as a part of the shorter one, in [0, 1], see
  [[crossfade_segments]]; default: 0.5
- **`stack`** — Snapshot layout of the channels as in [[channel]]; default: `False`
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

## Outputs:
- **`channels`** — Channels, a list, see [[channel]] and [[gbsm.channel]]
- **`chan_ind`** — Index of each channel, 0-based; int64; `(5, n_channel)`:
  - row 0: Tx node, the entry of `layout["tx"]`
  - row 1: Rx node, the entry of `layout["rx"]`
  - row 2: frequency, the entry of `layout["center_freq"]`
  - row 3: propagation link, the entry of `layout["links"]`; on a track of several segments, the first segment that
    the channel covers
  - row 4: serving Tx node from `i_tx_node`; the number of Tx nodes if `i_tx_node` is None

## Notes:
- **Order and names**: the channels are ordered by Tx node, then Rx node, then frequency, and named
  `<tx>:<sector>_<rx>:<sector>`.
- **Selection**: only the channels of the given links and of the pairs in `layout["pairing"]` (empty: all pairs) are
  computed. With `i_tx_node`, each terminal keeps the channels to its Tx node for the whole track (no handover); a
  terminal without a given link to the site of that node gets no channel, or with `"all"` only its other channels.
- **Link gain**: the path loss, shadow fading and O2I loss of [[lsf_models]] are evaluated at each snapshot. Screens
  (`screens` in [[layout]]) and the blockers of [[init_link_states]] attenuate each path at its snapshot.
- **Antennas**: each node uses its antenna at the frequency of the channel; a node without an antenna uses the generic
  antenna (see [[layout]]). With wrap-around, `tx_pos` of the channels is the position of the site's image.
- **Segments**: each segment uses its own rays, and consecutive segments are joined by the cross-fade of
  [[crossfade_segments]]. The ray data of a segment are valid only up to the validity limit of the path model, about
  0.1 to 1 m with `"phase"` and 1.5 to 12 m with `"drift"` ([[gbsm.channel]]); the layout functions do not check it,
  so split long tracks into segments.
- **Delays**: with `"phase"`, the delays of each segment are relative to its own LOS delay; with `"drift"`, relative
  to the LOS delay at each snapshot.

## See also:
- [[init_link_states]], [[generate_rays]] (stages 1 and 2)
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
Select the serving Tx node of each terminal by coupling gain or RSRP

- Evaluates every Tx node for each terminal and returns the one with the highest coupling gain or the highest RSRP.
- The result selects the channels of the serving nodes in [[get_channels_layout]] and [[get_channels_from_rays]], or
  links each terminal to its serving site in the pairing of the layout (see Example).
- One call attaches at one frequency. This suits networks in which one band decides the serving cell for all bands.

## Usage:
```
i_tx_node, i_site, gain_dB = quadriga_lib.layout.attach_terminals( layout, *, flags, i_port_freq, \
    rays, strict )
```

## Inputs:
- **`layout`** — Layout with links from [[init_link_states]], see [[layout]]
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  none
  - `"rsrp"`: choose by the RSRP of the rays instead of the coupling gain
  - `"oxygen"`: include the oxygen absorption, see [[ssf_models]] and Notes
- **`i_port_freq`** — `(i_tx_port, i_freq)`: port of the Tx antennas and index of the frequency in
  `layout["center_freq"]`, 0-based; default: None (`(0, 0)`)
- **`rays`** — Rays of all links from [[generate_rays]], for `"rsrp"`; `None` = generated; list of `n_link` lists of 1
  or `n_freq` ray dicts (a ray dict alone for a link with one); default: None
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

## Outputs:
- **`i_tx_node`** — Serving Tx node of each terminal, 0-based (`i_tx_node` of [[get_channels_layout]] and
  [[get_channels_from_rays]]); int64; `(n_rx_terminal,)`
- **`i_site`** — Serving site of each terminal, 0-based; int64; `(n_rx_terminal,)`
- **`gain_dB`** — Coupling gain or RSRP in dB of each terminal from each Tx node, for the Tx port of `i_port_freq`,
  averaged over the Rx ports; for a terminal with several Rx nodes, the best one for each Tx node; -Inf for a Tx node
  without a link; `(n_rx_terminal, n_tx_node)`

## Example:
```
import numpy as np
import quadriga_lib as qd
layout = qd.layout.generate_layout( "UMa", [3.5e9], n_ut=1 )
layout = qd.layout.init_link_states( layout )
i_tx_node, i_site, gain_dB = qd.layout.attach_terminals( layout )
chan, chan_ind = qd.layout.get_channels_layout( layout, i_tx_node=i_tx_node )   # serving sectors
layout["pairing"] = np.vstack( (i_site, np.arange( len( i_site ) )) )
chan_site, chan_ind_site = qd.layout.get_channels_layout( layout )   # all sectors of the serving sites
```

## Notes:
- **Coupling gain** (default, TR 38.901 Table 7.8-1): the link gain plus the gain of a LOS path through both antennas,
  without small-scale fading. It ignores screens, blockers, visibility regions and the near field.
- **RSRP** (TR 36.873 eq. (8.1-1)): the received power of the rays of the channel for a transmit power of 1, including
  all effects that the channels include. Without `rays`, the function generates the rays of the first segment of each
  link; pass the rays if the channels need them anyway.
- **Evaluation**: at the first row of both nodes, with the link states of the first segment; `layout["pairing"]` is
  ignored.
- **Oxygen**: with `"rsrp"`, each ray is attenuated over its length, as in the channels. The coupling gain subtracts
  the loss over the LOS distance, an extension of the TR. Set the flag the same way in the channel functions.
- **Ports**: a dual-polarized UT, such as the generic antenna, reads 3 dB below one co-polarized element, because the
  gain is averaged over the Rx ports.
- **Choice**: ties go to the lower index. A terminal without any link gets node 0.
- **SIR and SINR** of a terminal follow from its row in `gain_dB`: with the linear gains $g_n$, the serving node $s$
  and all nodes transmitting with power $P$, $\mathrm{SIR} = g_s / \sum_{n \neq s} g_n$ and
  $\mathrm{SINR} = g_s / (\sum_{n \neq s} g_n + N/P)$, where the noise power is
  $N = -174 + 10 \log_{10} B + F_\mathrm{N}$ dBm for the bandwidth $B$ in Hz and the noise figure $F_\mathrm{N}$ in
  dB. For unequal powers, use $P_n g_n$ in place of $g_n$.
- **Pairing**: `layout["pairing"]` links sites, so the Example computes all sectors of the serving site, while
  `i_tx_node` selects the serving sector. For multi-connectivity, `layout["pairing"]` may list several sites per
  terminal.

## See also:
- [[init_link_states]], [[generate_rays]] (link states and rays)
- [[calc_capacity]] (rates with the serving node in the channel index)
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

- Stores the rays of the linked pairs with their link gain as channel impulse responses (CIRs): one origin per site,
  one destination per terminal and one CIR per row of the terminal.
- This separates the ray generation from the antennas: [[qrt_read]], [[gbsm.paths2rays]] and [[gbsm.channel]]
  turn a CIR into channels for any arrays, orientations and positions.

## Usage:
```
shift = quadriga_lib.layout.export_rays_qrt( fn, layout, *, rays, strict )
```

## Inputs:
- **`fn`** — QRT file, str or path-like, replaced if it exists
- **`layout`** — Layout with links from [[init_link_states]]; one frequency for the TR methods (`"quadriga"`: up to
  127), Tx nodes with one row and no speed, no wrap-around; see [[layout]]
- **`rays`** — Rays of all links from [[generate_rays]], possibly edited, with all frequencies per link; `None` =
  generated; list of `n_link` lists of one ray dict (or the ray dicts alone); default: None
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

## Outputs:
- **`shift`** — Shift of the local coordinates in x and y in m; add it to the positions read back; `(2,)`

## Notes:
- **Content**: the paths of each CIR hold the rays of the segment at that row, the link gain, and the loss of screens
  and blockers. A CIR read back gives the channel of [[get_channels_from_rays]] (flags `"rays"` and `"drift"`) at that
  row within float32 accuracy, outside the cross-fades between segments.
- **Reading back**: use [[gbsm.paths2rays]] with the method of the links, then [[gbsm.channel]] with link gain 0 and
  the path model `"drift"`.
- **Pairs**: only the pairs of `layout["pairing"]` (empty: all) hold paths.
- **Point drops with speed** get one CIR; their motion is applied when the CIR is evaluated.
- **Limits of the [QRT file format](formats.html#qrt)**: a CIR gives rays, not the taps of the TR. Links with
  visibility regions or near field cannot be written.

## See also:
- [[qrt_read]], [[gbsm.paths2rays]], [[gbsm.channel]] (evaluation of the file)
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

