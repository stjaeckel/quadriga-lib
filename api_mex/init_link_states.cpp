// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex_types.hpp"

/*!SECTION
Network layouts and mobility
SECTION!*/

/*!MD
# INIT_LINK_STATES
Draw the discrete state of the propagation links of a layout (stage 1 of the channel pipeline)

- Draws for each propagation link (one site, one terminal, one segment) the state that the later stages need: the wrap
  image, the scenario (conf file), the LOS and indoor state and the seeds, stored in `layout_out.links` (see
  [[layout]])
- The states follow from the seeds and the positions, so adding a terminal does not change the states of the others
- `layout.pairing` does not limit the links; it selects at the output of the channel functions

## Usage:
```
layout_out = quadriga_lib.init_link_states( layout_in, method, flags, anchor, o2i_low, ...
    blockage, sos_preset, seed, config_dirs );
```

## Inputs:
- **`layout_in`** — Layout, valid, with `center_freq`, see [[layout]]
- **`method`** — `'38.901'`, `'38.901_MF'` (TR 38.901 clause 7.6.5.1), `'38.901_LB'`, `'38.901_MF_LB'` (clause 7.6.2.2)
  or `'quadriga'`, see [[ssf_models]] and [[generate_rays]]; default: `'38.901'`
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'polvar'`: polarization power variability of TR 38.901 clause 7.6.16; TR methods only
  - `'sns'`: visibility regions at the Tx arrays (spatial non-stationarity, TR 38.901 clause 7.6.14.1.3, see
    [[ssf_models]]); stored in the links as `sns`; [[generate_rays]] draws them, and the channels and the `'rsrp'` rule
    of [[attach_terminals]] apply them
  - `'nearfield'`: curved wavefronts at the Tx arrays (near field, TR 38.901 clause 7.6.13, see [[ssf_models]]); stored
    in the links as `nearfield`; [[generate_rays]] draws them, and the channels and the `'rsrp'` rule of
    [[attach_terminals]] apply them
  - `'blockage'`: blockers around each terminal (TR 38.901 clause 7.6.4.1, blockage model A; [[ssf_models]]), stored in the
    links as `blockage`
  - `'selfblock'`: the self-blocking region of each terminal ([[ssf_models]]); the mode comes from the grip of its antenna, so
    call [[set_grip]] before [[attach_terminals]] and the channels; a terminal without a grip gets landscape
- **`anchor`** — Ray models of the `_MF` and `_LB` methods; `[anchor_freq, bandwidth, n_ray_max]`; default: `[]`:
  - `anchor_freq`: anchor frequency of `'38.901_MF'` and `'38.901_MF_LB'` in Hz; default: 2 GHz
  - `bandwidth`: in Hz, for the number of rays per cluster of the `_LB` methods (Notes); default: 0, only the array
    size counts
  - `n_ray_max`: upper limit of the rays per cluster of the `_LB` methods (M_max of TR 38.901 eq. (7.6-8)), 1 to
    1000; default: 100, the only value of the other methods
- **`o2i_low`** — Share of the low-loss model among the building UTs of UMa and UMi, in [0, 1]; the other families have
  one building model; `[]` = the share of TR 38.901 Table 7.8-1 (0.5); default: `[]`
- **`blockage`** — The blockers of `'blockage'` (see [[ssf_models]]); the span of each blocker is uniform
  between its minimum and maximum; NaN or a missing entry: the default; default: `[]` (all defaults);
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
- **`sos_preset`** — SOS preset of the GBSM random sets, see [[sos_preset]]; `''` = `Exp256` (TR methods), `Comb256`
  (`'quadriga'`); default: `''`
- **`seed`** — Master seed, >= -1; -1 = `layout_in.seed`, if that is -1 one draw of the system random device; default:
  -1
- **`config_dirs`** — Folders of user conf files, searched before the shipped folder; string or cell array of strings;
  default: `{}`

## Outputs:
- **`layout_out`** — The layout with `links` and `seed` (the seed used) set; the rest is unchanged

## Notes:
- **Links**: one per site, terminal and segment, for pairs farther apart than 1e-4 m at the first row, terminal-major
  (all sites of terminal 1 first). Co-located pairs have no link; a later segment that starts at the site raises an
  error. A layout without any pair farther apart gives links without entries, and the later stages return empty results
- **Scenario** of a link: the `scenario` value of the terminal, else that of the site. A scenario family (e.g. `UMa`)
  draws the LOS and indoor state, a conf name of the family table (e.g. `UMa_NLOS_O2I`, also with the prefix
  `3GPP_38.901_v19_`) fixes them, and any other name is a user conf file, used in either state without O2I loss. A conf
  that several families list (`InH_LOS`, `InF_LOS`) belongs to the family of the site if that lists it, else to the
  first. Conf files are found by name as in [[conf_file_read]], the folders of `config_dirs` first, so a file
  `UMa_NLOS.conf` there replaces the shipped file of that conf, as does a copy under the full name of the shipped file
  (e.g. `3GPP_38.901_v19_UMa_NLOS.conf`)
- **Wrap image** (`layout.links.image`): the lattice image $m a_1 + n a_2$ of the site (`layout.wrap`; one
  vector: $m a_1$) nearest in 2D to the first position of the terminal; all distances of the link use this virtual site
  position, the `tx_pos` of its rays and channels
  - Ties go to the lower index
  - Indices 0-6: 0, $+a_1$, $-a_1$, $+a_2$, $-a_2$, $+(a_1 - a_2)$, $-(a_1 - a_2)$
  - Then ring by ring: ring $k = \max(|m|, |n|, |m + n|)$ starts at index $1 + 3k(k - 1)$ and lists the points
    $(m, n) = (k - j, j)$ for $j = 0 \ldots k - 1$, $(-j, k)$ for $j = 0 \ldots k - 1$ and $(k, -j)$ for $j = 1 \ldots k$,
    each followed by its negative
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
- **Random values**: [[sos_rand]] with the preset `Exp256`; each field has its own seed, hashed from the site seed (else
  the layout seed) and a key of its purpose, site, image and family or conf. `gbsm_seed` is the seed of
  [[gbsm_init]]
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
  `layout.center_freq`, so a frequency inserted below another changes the rays of the higher bands
- **Layout hash**: `links.layout_hash` covers the positions, names, sectors, frequencies, site seeds, `scenario` values,
  the O2I columns, clutter, scenario overrides, wrap vectors and whether a site moves. The later stages raise an error
  when it no longer matches the layout; `layout.links = []` discards the links. Orientations, antennas and `pairing` may
  change without new links
- **Forced states**: editing `los` or `indoor` of `layout.links` before [[generate_rays]] forces that state; the conf
  and its seed follow from it. `floor_id` and `d2d_in` stay those of the drawn state; the later stages derive the values
  of the forced state from `indoor`
- **Restoring**: the links hold the master seed they were drawn with, so a copy of `layout.links` can be restored after
  another realization
- The C++ in/out argument `layout` is split into `layout_in` / `layout_out`, so that the input stays unchanged; the
  wrapper adds the folder of the shipped conf files to `config_dirs`

## See also:
- [[generate_rays]], [[get_channels_from_rays]] (stages 2 and 3)
- [[get_channels_layout]] (all stages in one call)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 1 || nrhs > 9)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 1)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    quadriga_lib::layout layout = qd_mex_struct2layout(prhs[0], true, "layout_in");
    const std::string method = (nrhs < 2) ? std::string("38.901") : qd_mex_get_string(prhs[1], "38.901", "method");
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 3) ? nullptr : prhs[2], {}, "flags");
    const arma::vec anchor = (nrhs < 4) ? arma::vec() : qd_mex_get_Col<double>(prhs[3], false, "anchor");
    const arma::vec o2i_low = (nrhs < 5) ? arma::vec() : qd_mex_get_Col<double>(prhs[4], false, "o2i_low");
    const arma::vec blockage = (nrhs < 6) ? arma::vec() : qd_mex_get_Col<double>(prhs[5], false, "blockage");
    const std::string sos_preset = (nrhs < 7) ? std::string() : qd_mex_get_string(prhs[6], "", "sos_preset");
    const arma::sword seed = (nrhs < 8) ? -1 : (arma::sword)qd_mex_get_seed(prhs[7], "seed");
    const std::vector<std::string> config_dirs = qd_mex_layout_config_dirs((nrhs < 9) ? nullptr : prhs[8]);

    CALL_QD(quadriga_lib::init_link_states(layout, method, flags, anchor, o2i_low, blockage, sos_preset, seed, config_dirs));

    plhs[0] = qd_mex_layout2struct(layout);
}
