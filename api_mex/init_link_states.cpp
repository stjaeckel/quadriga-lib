// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex_types.hpp"

/*!SECTION
Network layouts and mobility
SECTION!*/

/*!MD
# INIT_LINK_STATES
Draw the link states of a layout: LOS and indoor state, scenario and seeds

- This is the first of the three stages that compute the channels of a layout (see the
  [section description](mex_api.html#sec-network-layouts-and-mobility)). It draws the state of each propagation link
  (one site, one terminal, one segment) and stores it in the layout (`links` in [[layout]]).
- The states depend only on the seeds and the positions, so adding a terminal does not change the states of the
  others.

## Usage:
```
layout_out = quadriga_lib.init_link_states( layout_in, method, flags, anchor, o2i_low, ...
    blockage, sos_preset, seed, config_dirs );
```

## Inputs:
- **`layout_in`** — Layout with `center_freq`, see [[layout]]
- **`method`** — `'38.901'`, `'38.901_MF'`, `'38.901_LB'`, `'38.901_MF_LB'` or `'quadriga'`, see [[ssf_models]];
  default: `'38.901'`
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'polvar'`: random power of each polarization component of the rays (polarization power variability, TR 38.901
    clause 7.6.16); TR methods only
  - `'sns'`: each cluster is seen by only a part of a large Tx antenna array (visibility regions, spatial
    non-stationarity, see [[ssf_models]])
  - `'nearfield'`: curved instead of plane wavefronts at the Tx arrays, for large arrays at short distances (near
    field, see [[ssf_models]])
  - `'blockage'`: random blockers around each terminal, e.g. people, that attenuate the rays from some directions
    (blockage model A, see [[ssf_models]]); set by `blockage`
  - `'selfblock'`: the region that the user's own body blocks, from the grip of the terminal ([[set_grip]]); a
    terminal without a grip is held in landscape mode
- **`anchor`** — Settings of the `_MF` and `_LB` methods; `[anchor_freq, bandwidth, n_ray_max]`; default: `[]`:
  - `anchor_freq`: anchor frequency of the `_MF` methods in Hz; default: 2 GHz
  - `bandwidth`: bandwidth in Hz for the number of rays per cluster of the `_LB` methods (see Notes); default: 0,
    only the array size counts
  - `n_ray_max`: largest number of rays per cluster of the `_LB` methods, 1 to 1000; default: 100
- **`o2i_low`** — Share of the low-loss O2I model among the building UTs of UMa and UMi, in [0, 1]; `[]` = 0.5
  (TR 38.901 Table 7.8-1); default: `[]`
- **`blockage`** — Blockers of the flag `'blockage'`; NaN or a missing entry takes the default; default: `[]`;
  `[n_blocker, width_min, width_max, height_min, height_max, distance, d_corr, speed]`:
  - `n_blocker`: blockers per terminal, 0 to 100; default: 4
  - `width_min`, `width_max`: range of the azimuth span in degrees, in (0, 60); default: 5° to 15° (UMi, UMa, SMa,
    RMa), 15° to 45° (InH, InF)
  - `height_min`, `height_max`: range of the elevation span in degrees, in (0, 60); default: 5° (UMi, UMa, SMa,
    RMa), 5° to 15° (InH, InF)
  - `distance`: distance of the blockers from the terminal in m; default: 10 m (UMi, UMa, SMa, RMa), 2 m (InH,
    InF)
  - `d_corr`: correlation distance of the blockers in m; default: 10 m for terminals outdoors and in cars, 5 m in
    buildings and in InH and InF
  - `speed`: speed of the blockers in m/s; default: 0, static
- **`sos_preset`** — SOS preset of the random sets, see [[sos_preset]]; `''` = `Exp256` (TR methods), `Comb256`
  (`'quadriga'`); default: `''`
- **`seed`** — Master seed, >= 0; -1: `layout_in.seed` if it is set, else drawn from the system random device; default:
  -1
- **`config_dirs`** — Folders of user conf files, searched before the shipped folder; string or cell array of
  strings; default: `{}`

## Outputs:
- **`layout_out`** — The layout with `links` and `seed` (the seed in use) set; the rest is unchanged

## Notes:
- **Links**: there is one link per site, terminal and segment, terminal by terminal. A site and a terminal at the
  same position have no link. `layout.pairing` does not limit the links; it only selects the channels.
- **Scenario**: the `scenario` value of the terminal, else that of the site, selects the conf. A scenario family
  (e.g. `UMa`) draws the LOS and indoor state, a conf name of the family (e.g. `UMa_NLOS_O2I`) fixes them, and any
  other name is a user conf file, used in every state without O2I loss. A conf file in `config_dirs` replaces the
  shipped conf of the same name (see [[conf_file_read]]).
- **Wrap image**: with `layout.wrap`, each link uses the image of its site nearest to the first position of the
  terminal, for the whole track. The rays and channels have the position of that image as `tx_pos`;
  `layout.links.image` stores its index (0 = the real site).
- **Indoor state**: each terminal has one indoor state for all its links, drawn with the indoor shares of the TR
  (e.g. 80 % in UMa and UMi). The `indoor`, `floor` and `d2d_in` values of the Rx nodes fix it.
- **LOS state**: each link draws its LOS state from a spatially correlated field, with the probability of
  [[los_probability]].
- **Segments**: a row of an Rx node whose `scenario` or `indoor` differs from the row before starts a new segment
  with its own links. The LOS state and the rays of a segment are drawn at its first row and kept along it. The ray
  data of a segment are valid only up to the validity limit of the path model ([[ssf_models]]); the layout functions
  do not check it, so split long tracks into segments.
- **Rays per cluster** of the `_LB` methods (TR 38.901 eq. (7.6-8)), per site, scenario and frequency:
  $$ M = \min\left(\max\left(M_t M_\mathrm{AOD}, M_\mathrm{min}\right), M_\mathrm{max}\right) $$
  - $M_t = \lceil 2 c_\mathrm{DS} B \rceil$ and $M_\mathrm{AOD} = \lceil 2 c_\mathrm{ASD} D_h / \lambda \rceil$;
    $c_\mathrm{DS}$ and $c_\mathrm{ASD}$ come from the scenario, $B$ is `bandwidth`, $D_h$ the largest horizontal
    size of the site's arrays ([[calc_aperture]]; arrays not yet evaluated count as 0), $M_\mathrm{min}$ the
    `NumSubPaths` of the conf and $M_\mathrm{max}$ = `n_ray_max`.
- **Frequencies**: the TR methods draw the rays of each frequency with its index in `layout.center_freq`, so
  inserting a lower frequency changes the rays of the higher ones.
- The C++ in/out argument `layout` is split into `layout_in` / `layout_out`, so that the input stays unchanged.

## See also:
- [[generate_rays]], [[get_channels_from_rays]] (stages 2 and 3)
- [[get_channels_layout]] (all stages in one call)
- [[layout]] (the fields of `layout.links`)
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
