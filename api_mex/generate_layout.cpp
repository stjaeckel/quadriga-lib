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
# GENERATE_LAYOUT
Generate a network layout from a preset: BS sites and a drop of UTs

- Creates one of the standard network layouts that 3GPP and ITU-R use to evaluate radio systems: the hexagonal cell
  grids and indoor halls of TR 38.901, the test environments of ITU-R M.2412, or the roads of TR 37.885.
- The layout has the sites `BS1`, `BS2`, ... with one Tx node per sector and the UTs `UT1`, `UT2`, ... as point drops.
  All nodes use the generic antenna until [[set_antenna]] sets their antennas.
- The optional inputs change single values of the preset. An entry that is NaN or omitted keeps the value of the
  preset; an entry that the preset does not use raises an error.

## Usage:
```
layout = quadriga_lib.generate_layout( type, n_ut, center_freq, spacing, grid, area, bs, ut, indoor, ...
    ut_pos, bs_pos, flags, options, scenpar, seed );
```

## Inputs:
- **`type`** — Preset name, not case sensitive:
  | `type` | Layout |
  | ------ | ------ |
  | `UMi`, `UMa`, `RMa`, `SMa` | Hexagonal, 19 sites of 3 sectors, ISD 200, 500, 1732, 1299 m, BS height 10, 25, 35, 35 m |
  | `InH_Open`, `InH_Mixed` | Hall of 120 × 50 m, 6 × 2 BSs at 20 m spacing, BS height 3 m |
  | `InF_SL`, `InF_DH` | Hall of 120 × 60 × 10 m, 6 × 3 BSs at 20 m spacing, BS height 1.5 m (SL), 8 m (DH) |
  | `InF_DL`, `InF_SH`, `InF_HH` | Hall of 300 × 150 × 10 m, 6 × 3 BSs at 50 m spacing, BS height 1.5 m (DL), 8 m (SH, HH) |
  | `M.2412_InH`, `M.2412_DenseUrban`, `M.2412_Rural`, `M.2412_UrbanMacro` | Test environments of Report ITU-R M.2412-0 (see Notes) |
  | `37.885_Urban`, `37.885_Highway` | Roads and vehicles of TR 37.885, no BSs (see Notes) |
- **`n_ut`** — UTs per cell, or in total with the flag `'global'`, at most 1e7 in total; 0 = no UTs; default: 0
- **`center_freq`** — Simulation frequencies in [Hz], ascending; `[]` = not set; default: `[]`
- **`spacing`** — Distances between the BSs in [m]; `[d_x, d_y]`; default: `[]`:
  - `d_x`: ISD of a hexagonal preset, BS spacing along x of an indoor preset, road spacing along x of `37.885_Urban`
  - `d_y`: spacing along y; indoor presets and `37.885_Urban` only
- **`grid`** — Size of the BS layout; `[n_x, n_y, n_sector]`; default: `[]`:
  - `n_x`: hexagonal presets: rings of sites around the center site, 0 to 50; indoor presets: BSs along x
  - `n_y`: BSs along y; indoor presets only
  - `n_sector`: sectors per site, 1 to 12, evenly spaced in azimuth
- **`area`** — Size of the hall or road area in [m], centered at the origin; indoor and road presets, or the drop area
  of the UTs with `bs_pos` (outdoors: `length`, `width`); `[length, width, height]`; default: `[]`
- **`bs`** — The BSs; `[height, tilt, azimuth_offset]`: height in [m], mechanical downtilt in degrees (positive
  down), offset in degrees added to all sector headings; default: `[]`
- **`ut`** — The UTs; a given value replaces the rule of the preset for all UTs;
  `[height, min_distance, speed, bank, tilt, heading, direction]`; default: `[]`:
  - `height`: in [m]; UTs in buildings are put on the floor at that height
  - `min_distance`: smallest 2D distance to the nearest site in [m]; not for roads
  - `speed`: in [m/s]
  - `bank`, `tilt`, `heading`: orientation of the UTs in degrees; default: 0°, 0°, random (roads: along the lane)
  - `direction`: azimuth of the movement in degrees; default: random; not for roads
- **`indoor`** — The UTs in buildings; `[indoor_ratio, min_floors, max_floors, floor_height]`; default: `[]`:
  - `indoor_ratio`: share of the UTs in buildings, 0 to 1
  - `min_floors`, `max_floors`: range of the number of floors of a building; UMi, UMa and Dense Urban only
  - `floor_height`: in [m]; UMi, UMa, SMa and Dense Urban only
- **`ut_pos`** — UTs at given positions in [m], placed before the random UTs as in [[drop_terminals]];
  `[3, n_pos]`; default: `[]`
- **`bs_pos`** — BS sites at given positions in [m], instead of the grid of the preset (Notes); a NaN z gets the BS
  height; `[3, n_site]`; default: `[]`
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'global'`: `n_ut` UTs in total, uniform over all cells; without it, `n_ut` UTs in each cell
  - `'urllc'`: the URLLC configuration of `M.2412_UrbanMacro`; without it, mMTC
- **`options`** — Struct of settings of single presets, one number per field; default: `[]`:
  - `p_residential` (SMa): share of residential buildings; default 0.9
  - `config` (M.2412 presets): configuration 1, 2 or 3 (A, B, C of the Report); default 1
  - `h_micro` (`M.2412_DenseUrban` config 3): height of the micro sites in [m]; default 10
  - `lane_width`, `n_lane`, `p_truck` (TR 37.885): lane width in [m], lanes per direction, share of trucks; default:
    the values of the preset, no trucks
- **`scenpar`** — Struct of overrides of scenario parameters (fields of [[conf_file_read]]) for all links, e.g.
  `struct('GR_enabled', 1)`; stored in `layout.tx.scenpar_override`; default: `[]`
- **`seed`** — Seed >= 0; -1 = a random seed; default: -1

## Outputs:
- **`layout`** — The layout, see [[layout]]

## Example:
```
layout = quadriga_lib.generate_layout( 'UMa', 10, 3.5e9, [], [], [], [], [NaN NaN NaN 0 90], ...
    [], [], [], [], [], [], 42 );
layout = quadriga_lib.set_antenna( layout, '3GPP', struct( 'panel', [4 4 1 2] ) );
```

## Notes:
- **Hexagonal presets** have 2 rings of sites (19 sites), 3 sectors and wrap-around (TR 38.901 Table 7.8-1). The
  sites are ordered by ring and then by azimuth.
- **SMa** has a mechanical tilt of 5° at ISD 1299 m and 2° at 1732 m.
- **Indoor presets** are centered at the origin, with one sector per BS and no wrap-around. `InF_HH` uses the layout
  of SH, since the TR has no calibration layout for it.
- **BS sites at given positions** (`bs_pos`): `BS1`, `BS2`, ... in column order, without wrap-around; `spacing` and
  the `grid` entries `n_x`, `n_y` raise an error. The random UTs are dropped in `area`, centered at the origin: by
  default the hall, outdoors the box around the sites widened by half the ISD of the preset. A site outside the area
  gets its UTs in the part of its sector cells inside it; a sector cell without such a part raises an error unless
  `'global'` is set.
- **Scenario family**: the TR 38.901 presets write their name as the scenario family of the Tx nodes; the other
  presets set none.
- **ITU-R M.2412 presets** (Report M.2412-0, section 8.3 and Table 5) set the geometry and the drop only, with
  mechanical tilt 0. The option `config` selects the configurations A, B, C. The indoor distance is the minimum of
  two uniform draws, as in TR 38.901; the Report uses one draw at or below 6 GHz. The building-loss shares of Table 5
  are set with `o2i_low` of [[init_link_states]]: 0.8 for Dense Urban and Urban Macro mMTC, 1.0 for Urban Macro URLLC
  and Rural.
  - `M.2412_InH`: as `InH_Open`, UT height 1.5 m.
  - `M.2412_DenseUrban`: as `UMa` with ISD 200 m; 80 % of the UTs in buildings, 20 % in cars at 30 km/h. Config 3
    adds 3 micro sites per macro cell (height `h_micro`), which form no cells of their own; each macro cell receives
    `n_ut` UTs for itself and for each of its micro sites.
  - `M.2412_Rural`: as `RMa`, UT height 1.5 m; configs 1 and 2: 50 % in buildings, 50 % in cars at 120 km/h;
    config 3: ISD 6000 m, 40 % in buildings, 40 % outdoors, 20 % in cars at 30 km/h.
  - `M.2412_UrbanMacro`: BS height 25 m, UT height 1.5 m; mMTC (default): ISD 500 m (config 1) or 1732 m
    (config 2), 80 % in buildings at 3 km/h; URLLC (flag `'urllc'`): ISD 500 m, 20 % in buildings, outdoors at
    30 km/h.
- **TR 37.885 presets** (Table A-1, option A) have roads and vehicles but no BSs; `n_ut` must be 0. The vehicles
  drive on the right-hand lanes, with gaps that follow from their speed (at least 2 m).
  - `37.885_Urban`: a road grid of 433 × 250 m in an area of 1299 × 750 m, 2 lanes of 3.5 m per direction, 60 km/h.
  - `37.885_Highway`: 2000 m of road along x, 3 lanes of 4 m per direction, 140 km/h, wrap-around along the road.
- **UT drop**: the UTs are uniform over the cells, with the rules of TR 38.901 for each preset:
  - minimum 2D distance to the nearest site: UMi 10 m, UMa, RMa and SMa 35 m, InH 0, InF 1 m;
  - height 1.5 m (InH 1 m, InF-HH 3 m); UTs in buildings of UMi and UMa are on floor
    $n_\mathrm{fl} \sim U(1, N_\mathrm{fl})$ with $N_\mathrm{fl} \sim U(4, 8)$;
  - speed 3 km/h, in cars 40 km/h; heading and direction of movement uniform in azimuth;
  - indoor shares: UMi and UMa 80 % in buildings, RMa 50 % in buildings and 50 % in cars, SMa 80 % in buildings
    and 20 % in cars.
- **Angles** count from the x-axis towards the y-axis. The UT orientations of the TR calibrations are set with `ut`:
  Table 7.8-2 uses tilt 90°, Table 7.8-2A configs B and C tilt 45°, config D tilt 0° and heading 0°.
- **Reproducibility**: the layout depends only on the seed, not on the thread count. Seed -1 draws a seed, which is
  stored in `layout.seed`.

## See also:
- [[drop_terminals]] (the same drop for any set of Tx nodes)
- [[generate_track]] (tracks for the UTs)
- [[set_antenna]] (antennas of the nodes)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 1 || nrhs > 15)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 1)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const std::string type = qd_mex_get_string(prhs[0], "", "type");
    const arma::uword n_ut = (nrhs < 2) ? 0 : qd_mex_get_scalar<arma::uword>(prhs[1], "n_ut", 0);
    const arma::vec center_freq = qd_mex_layout_vec(nrhs, prhs, 2, "center_freq");
    const arma::vec spacing = qd_mex_layout_vec(nrhs, prhs, 3, "spacing"), grid = qd_mex_layout_vec(nrhs, prhs, 4, "grid");
    const arma::vec area = qd_mex_layout_vec(nrhs, prhs, 5, "area"), bs = qd_mex_layout_vec(nrhs, prhs, 6, "bs");
    const arma::vec ut = qd_mex_layout_vec(nrhs, prhs, 7, "ut"), indoor = qd_mex_layout_vec(nrhs, prhs, 8, "indoor");
    const arma::mat ut_pos = (nrhs < 10) ? arma::mat() : qd_mex_get_Mat<double>(prhs[9], false, "ut_pos");
    const arma::mat bs_pos = (nrhs < 11) ? arma::mat() : qd_mex_get_Mat<double>(prhs[10], false, "bs_pos");
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 12) ? nullptr : prhs[11], {}, "flags");
    const auto options = (nrhs < 13) ? std::unordered_map<std::string, double>() : qd_mex_layout_options(prhs[12], "options");
    const auto scenpar = (nrhs < 14) ? std::unordered_map<std::string, double>() : qd_mex_struct2scenpar(prhs[13], "scenpar");
    const arma::sword seed = (nrhs < 15) ? -1 : (arma::sword)qd_mex_get_seed(prhs[14], "seed");

    quadriga_lib::layout layout;
    CALL_QD(layout = quadriga_lib::generate_layout(type, n_ut, center_freq, spacing, grid, area, bs, ut, indoor, ut_pos, bs_pos, flags, options, scenpar, seed));

    plhs[0] = qd_mex_layout2struct(layout);
}
