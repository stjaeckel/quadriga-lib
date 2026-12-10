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
Network layout from a preset: BS sites and a drop of UTs

- Creates a standard evaluation layout with the values of its tables: the hexagonal and indoor layouts of 3GPP TR
  38.901, the test environments of ITU-R M.2412 and the road layouts of 3GPP TR 37.885
- The result has the sites `BS1`, `BS2`, ... with one Tx node per sector and the UTs `UT1`, `UT2`, ... as point drops;
  set the antennas next ([[set_antenna]]), until then the nodes use the generic antenna
- The other inputs change single values of the preset: an entry of a tuple that is NaN or omitted keeps the value of the
  preset; an entry or option that the preset does not use raises an error

## Usage:
```
layout = quadriga_lib.generate_layout( type, n_ut, center_freq, spacing, grid, area, bs, ut, indoor, ...
    ut_pos, flags, options, scenpar, seed );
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
- **`center_freq`** — Simulation frequencies (bands) in [Hz], finite, positive and strictly ascending, stored as
  `layout.center_freq`; default: `[]` (not set)
- **`spacing`** — Distances between the BSs in m, > 0; `[d_x, d_y]`; default: `[]`:
  - `d_x`: ISD of a hexagonal preset, BS spacing along x of an indoor preset, road spacing along x of `37.885_Urban`
  - `d_y`: spacing along y; indoor presets and `37.885_Urban` only
- **`grid`** — Size of the BS layout, whole numbers; `[n_x, n_y, n_sector]`; default: `[]`:
  - `n_x`: hexagonal presets: rings of sites around the center site, 0 to 50 (0: 1 site, 1: 7 sites, 2: 19 sites);
    indoor presets: BSs along x, 1 to 100
  - `n_y`: BSs along y, indoor presets only, 1 to 100
  - `n_sector`: sectors per site, 1 to 12, boresights at 30° + k · 360° / `n_sector` (indoor: 0° + …)
- **`area`** — Size of the hall or road area in m, > 0, indoor and road presets only; the BS grid must fit
  into it; `[length, width, height]`; default: `[]`:
  - `length`: along x
  - `width`: along y; not for the highway
  - `height`: InF presets only
- **`bs`** — The BSs; `[height, tilt, azimuth_offset]`; default: `[]`:
  - `height`: in m
  - `tilt`: mechanical downtilt in degrees, positive down; SMa: Notes; others: 0°
  - `azimuth_offset`: in degrees, added to all sector headings; default: 0°
- **`ut`** — The UTs; a value replaces the rule of the preset (Notes, UT drop) for all UTs, also for those
  of `ut_pos`; `[height, min_distance, speed, bank, tilt, heading, direction]`; default: `[]`:
  - `height`: in m; puts all UTs in buildings on the floor at that height, which must be floor 1000 or lower
  - `min_distance`: smallest 2D distance of the random UTs to the nearest site in m, >= 0; not for roads
  - `speed`: in m/s, >= 0; on roads, it also sets the gaps between the vehicles
  - `bank`: in degrees; default: 0°
  - `tilt`: in degrees; default: 0°
  - `heading`: in degrees, where the UT faces; default: random, uniform (roads: along the lane)
  - `direction`: in degrees, the azimuth of the movement; default: random, uniform, independent of the heading; not for
    roads, where the vehicles move along their lane
- **`indoor`** — The UTs in buildings, presets with O2I states only;
  `[indoor_ratio, min_floors, max_floors, floor_height]`; default: `[]`:
  - `indoor_ratio`: share of the UTs in buildings, 0 to 1
  - `min_floors`, `max_floors`: range of the number of floors N_fl of a building, whole numbers from 1 to 1000; UMi,
    UMa and Dense Urban only
  - `floor_height`: in m, > 0; UMi, UMa, SMa and Dense Urban only
- **`ut_pos`** — UTs at given positions in [m], placed before the random UTs as `ut_pos` of [[drop_terminals]]
  describes; not for the road presets; `[3, n_pos]`; default: `[]`
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'global'`: `n_ut` UTs in total, uniform over all cells; without it, `n_ut` UTs in each cell; no effect for the TR
    37.885 presets
  - `'urllc'`: the URLLC configuration of `M.2412_UrbanMacro` (Notes); without it, mMTC; other presets raise an error
- **`options`** — Struct of settings of single presets, by field name, one number each; a field the preset does not
  use raises an error; default: `[]`:
  - `p_residential` (SMa): share of residential buildings, 0 to 1; default 0.9
  - `config` (all M.2412 presets): configuration 1, 2 or 3 = A, B, C of the Report; default 1
  - `h_micro` (`M.2412_DenseUrban` config 3): height of the micro sites in m; default 10
  - `lane_width`, `n_lane`, `p_truck` (TR 37.885): lane width in m, lanes per direction (1 to 100), share of trucks
    (0 to 1); default: the values of the preset, 0 trucks
- **`scenpar`** — Struct of overrides of scenario parameters (fields of [[conf_file_read]]), one finite value per field,
  e.g. `struct('GR_enabled', 1)`; stored in `layout.tx.scenpar_override` of all BS nodes, they apply to all link
  states (LOS, NLOS, O2I). `NumClusters` may be set below the `NumClusters_min` of a conf.
  Fields that the layout functions do not read (`IO_state_lambda`, `O2I_d2D_in_max`) raise an error; not for the
  road presets; default: `[]`
- **`seed`** — Seed >= 0; -1 = system random device; default: -1
## Outputs:
- **`layout`** — Layout, see [[layout]]

## Example:
```
layout = quadriga_lib.generate_layout( 'UMa', 10, 3.5e9, [], [], [], [], [NaN NaN NaN 0 90], ...
    [], [], [], [], [], 42 );
layout = quadriga_lib.set_antenna( layout, '3GPP', struct( 'panel', [4 4 1 2] ) );
```

## Notes:
- **Hexagonal presets** (2 rings, 3 sectors, wrap-around): site $(q, r)$ with
  $\max(\lvert q \rvert, \lvert r \rvert, \lvert q + r \rvert) \le n$ for $n$ rings is at $x = \sqrt{3}\, q d / 2$,
  $y = (q / 2 + r)\, d$ with the ISD $d$, ordered by ring and then by azimuth in (-30°, 330°]. The wrap vectors
  $a_1 = (\sqrt{3}\, n d / 2, \ (3 n / 2 + 1)\, d)$ and $a_2$, $a_1$ turned by 60°, make the cluster tile the plane.
  With the wrap-around, the cells at the edge get the interference of a large network (TR 38.901 Table 7.8-1; image rule
  in the Notes of [[layout]])
- **`SMa`**: mechanical tilt 5° at ISD 1299 m and 2° at 1732 m (other ISDs: that of the nearer one); option
  `p_residential` (0.9)
- **Indoor presets**: centered at the origin, one sector, no wrap-around; the BSs form a lattice centered in the hall,
  ordered by y and then by x. The InF presets set the scenario parameters `DS_VS` (V/S of the hall) and `absTOA_Lmax`
  (its largest dimension) on the Tx rows, the TR 38.901 InH presets `absTOA_Lmax` (the largest of length, width and the
  office height 3 m). `InF_HH` has the layout of SH, since the TR has no calibration layout for it
- **Scenario family**: the Tx rows of the TR 38.901 presets get their name as scenario family; the other presets set no
  `scenario` value
- **ITU-R M.2412 presets** (Report M.2412-0, section 8.3 and Table 5): geometry and drop only, mechanical tilt 0; option
  `config` 1, 2, 3 for the configurations A, B, C (default 1); the minimum distance and O2I fields of the TR 38.901
  model that the Report maps the environment to. `d2d_in` is the TR 38.901 minimum of two uniforms (a library choice;
  the Report's model A at or below 6 GHz uses one uniform). The building-loss shares of Table 5 are set with `o2i_low`
  of [[init_link_states]], not by the preset: 0.8 (20 % high, 80 % low loss) for Dense Urban and Urban Macro mMTC, 1.0
  (100 % low loss) for Urban Macro URLLC and Rural (no effect there: RMa has only the low-loss model)
  - `M.2412_InH`: as `InH_Open` with UT height 1.5 m, without scenario family and scenario parameters
  - `M.2412_DenseUrban`: as `UMa` with ISD 200 m; 80 % in buildings with floors, 20 % in cars at 30 km/h. Config 3 adds
    3 micro sites per macro transmission reception point (TRP), uniform in its cell, one TRP each, `h_micro` high
    (option, 10 m), at least 35 m from the macro sites and 20 m from each other; they form no cells (`cell` = 0): a
    macro TRP cell receives `n_ut` UTs for itself and for each of its micro TRPs, at least 10 m from the micro sites,
    over the whole macro layer (Table 5 b: within a cluster)
  - `M.2412_Rural`: as `RMa` with UT height 1.5 m; configs 1 and 2: 50 % in buildings, 50 % in cars at 120 km/h;
    config 3: ISD 6000 m, 40 % in buildings, 40 % outdoors, 20 % in cars at 30 km/h. With a given indoor ratio, config 3
    keeps one third of the other UTs in cars
  - `M.2412_UrbanMacro`: BS height 25 m, UT height 1.5 m; mMTC (default): ISD 500 m (config 1) or 1732 m (config 2),
    80 % in buildings, 3 km/h; URLLC (flag `'urllc'`, configs 1 and 2): ISD 500 m, 20 % in buildings, outdoors 30 km/h
  - The M.2412 layouts carry no scenario family, so a new drop with [[drop_terminals]] reproduces the distances of the
    preset only with `ut` entry 1 (e.g. 35 m) or with the family `UMa` on the macro rows and `UMi` on the micro rows
- **TR 37.885 presets** (Table A-1, clause 6.1.2, option A): roads and vehicles, no BSs; `n_ut` must be 0, the vehicles
  follow from the gaps
  - `37.885_Urban`: road grid of `spacing` 433 × 250 m in an `area` of 1299 × 750 m, centered, 2 lanes per direction of
    3.5 m, sidewalks 3 m, 60 km/h
  - `37.885_Highway`: `area` length 2000 m along x, 3 lanes per direction of 4 m, 140 km/h, wrap-around along the road
  - Lanes on the right side of their direction; options `lane_width`, `n_lane` (per direction) and `p_truck` (0);
    passenger vehicles 5 m long with the antenna at 1.6 m, trucks 13 m and 3 m. Along a lane, the gap from the front of
    a vehicle to the rear of the next one is max(2 m, Exp(mean = speed · 2 s)); vehicles head along their lane
- **UT drop**: point drops, `n_ut` per cell or in total, uniform over the cells (the sector part of a site hexagon, the
  hexagon without sectors, the lattice cell around an indoor BS):
  - Minimum 2D distance to the nearest image of the nearest site: UMi 10 m, UMa 35 m (indoor UTs: to
    $d_\mathrm{2D,out}$, TR 36.873 Table 6-1), RMa and SMa 35 m, InH 0, InF 1 m. A rejected UT is drawn again with its
    O2I state, so the $d_\mathrm{2D,out}$ rule lowers the building share slightly below its nominal value; a building UT
    of UMi and UMa needs $d_\mathrm{2D} \ge d_\mathrm{2D,in}$ also at `ut` entry `min_distance` 0
  - Height 1.5 m (InH 1 m, InF-HH 3 m); in UMi and UMa buildings $3 (n_\mathrm{fl} - 1) + 1.5$ m with
    $n_\mathrm{fl} \sim U(1, N_\mathrm{fl})$, $N_\mathrm{fl} \sim U(4, 8)$; SMa residential buildings 1 or 2 floors,
    commercial 1 to 5
  - Speed 3 km/h, in cars (RMa, SMa) 40 km/h; heading uniform in [0°, 360°), bank and tilt 0; direction of movement
    uniform in azimuth, independent of the heading, elevation 0. Angles count from the x-axis towards the y-axis (90° =
    along y). Calibration orientations by `ut`: TR Table 7.8-2 is tilt 90°, Table 7.8-2A configs B and C tilt 45°,
    config D tilt 0° and heading 0°
  - O2I states (`indoor`, `floor`, `d2d_in`) for UMi, UMa (80 % in buildings, the others outdoors), RMa (50 % in
    buildings, 50 % in cars) and SMa (80 % in buildings, 90 % of them residential, 20 % in cars), from spatially
    correlated fields at the UT positions (TR 38.901 clause 7.6.3.3); `d2d_in` up to 25 m (UMi, UMa, SMa commercial) or
    10 m (RMa, SMa residential)
- **UTs at given positions** (`ut_pos`) get the drop rules of the site with the nearest wrap image, as in the Notes of
  [[drop_terminals]]
- **Reproducibility**: the layout is a function of the seed and does not depend on the thread count; seed -1 draws a
  seed, which is stored in `layout.seed`

## See also:
- [[drop_terminals]] (the same drop for any set of Tx nodes)
- [[generate_track]] (tracks for the UTs)
- [[set_antenna]] (antennas of the nodes)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 1 || nrhs > 14)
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
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 11) ? nullptr : prhs[10], {}, "flags");
    const auto options = (nrhs < 12) ? std::unordered_map<std::string, double>() : qd_mex_layout_options(prhs[11], "options");
    const auto scenpar = (nrhs < 13) ? std::unordered_map<std::string, double>() : qd_mex_struct2scenpar(prhs[12], "scenpar");
    const arma::sword seed = (nrhs < 14) ? -1 : (arma::sword)qd_mex_get_seed(prhs[13], "seed");

    quadriga_lib::layout layout;
    CALL_QD(layout = quadriga_lib::generate_layout(type, n_ut, center_freq, spacing, grid, area, bs, ut, indoor, ut_pos, flags, options, scenpar, seed));

    plhs[0] = qd_mex_layout2struct(layout);
}
