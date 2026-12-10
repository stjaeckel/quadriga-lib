// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python_types.hpp"

/*!SECTION
Network layouts and mobility
SECTION!*/

/*!MD
# generate_layout
Network layout from a preset: BS sites and a drop of UTs

- Creates a standard evaluation layout with the values of its tables: the hexagonal and indoor layouts of 3GPP TR
  38.901, the test environments of ITU-R M.2412 and the road layouts of 3GPP TR 37.885
- The result has the sites `BS1`, `BS2`, ... with one Tx node per sector and the UTs `UT1`, `UT2`, ... as point drops;
  set the antennas next ([[set_antenna]]), until then the nodes use the generic antenna
- The other inputs change single values of the preset: an entry of a tuple that is NaN or omitted keeps the value of the
  preset; an entry or option that the preset does not use raises an error

## Usage:
```
layout = quadriga_lib.layout.generate_layout( type, n_ut, center_freq, *, spacing, grid, area, bs, ut, \
    indoor, ut_pos, flags, options, scenpar, seed )
```

## Inputs:
- **`type`** — Preset name, str, not case sensitive:<br><br>
  | `type` | Layout |
  | ------ | ------ |
  | `UMi`, `UMa`, `RMa`, `SMa` | Hexagonal, 19 sites of 3 sectors, ISD 200, 500, 1732, 1299 m, BS height 10, 25, 35, 35 m |
  | `InH_Open`, `InH_Mixed` | Hall of 120 × 50 m, 6 × 2 BSs at 20 m spacing, BS height 3 m |
  | `InF_SL`, `InF_DH` | Hall of 120 × 60 × 10 m, 6 × 3 BSs at 20 m spacing, BS height 1.5 m (SL), 8 m (DH) |
  | `InF_DL`, `InF_SH`, `InF_HH` | Hall of 300 × 150 × 10 m, 6 × 3 BSs at 50 m spacing, BS height 1.5 m (DL), 8 m (SH, HH) |
  | `M.2412_InH`, `M.2412_DenseUrban`, `M.2412_Rural`, `M.2412_UrbanMacro` | Test environments of Report ITU-R M.2412-0 (see Notes) |
  | `37.885_Urban`, `37.885_Highway` | Roads and vehicles of TR 37.885, no BSs (see Notes) |
- **`n_ut`** — UTs per cell, or in total with the flag `"global"`, at most 1e7 in total; 0 = no UTs; int; default: 0
- **`center_freq`** — Simulation frequencies (bands) in [Hz], finite, positive and strictly ascending, stored as
  `layout["center_freq"]`; `(n_freq,)`; default: None (not set)
- **`spacing`** — Distances between the BSs in m, > 0; `[d_x, d_y]`; default: `None`:
  - `d_x`: ISD of a hexagonal preset, BS spacing along x of an indoor preset, road spacing along x of `37.885_Urban`
  - `d_y`: spacing along y; indoor presets and `37.885_Urban` only
- **`grid`** — Size of the BS layout, whole numbers; `[n_x, n_y, n_sector]`; default: `None`:
  - `n_x`: hexagonal presets: rings of sites around the center site, 0 to 50 (0: 1 site, 1: 7 sites, 2: 19 sites);
    indoor presets: BSs along x, 1 to 100
  - `n_y`: BSs along y, indoor presets only, 1 to 100
  - `n_sector`: sectors per site, 1 to 12, boresights at 30° + k · 360° / `n_sector` (indoor: 0° + …)
- **`area`** — Size of the hall or road area in m, > 0, indoor and road presets only; the BS grid must fit
  into it; `[length, width, height]`; default: `None`:
  - `length`: along x
  - `width`: along y; not for the highway
  - `height`: InF presets only
- **`bs`** — The BSs; `[height, tilt, azimuth_offset]`; default: `None`:
  - `height`: in m
  - `tilt`: mechanical downtilt in degrees, positive down; SMa: Notes; others: 0°
  - `azimuth_offset`: in degrees, added to all sector headings; default: 0°
- **`ut`** — The UTs; a value replaces the rule of the preset (Notes, UT drop) for all UTs, also for those
  of `ut_pos`; `[height, min_distance, speed, bank, tilt, heading, direction]`; default: `None`:
  - `height`: in m; puts all UTs in buildings on the floor at that height, which must be floor 1000 or lower
  - `min_distance`: smallest 2D distance of the random UTs to the nearest site in m, >= 0; not for roads
  - `speed`: in m/s, >= 0; on roads, it also sets the gaps between the vehicles
  - `bank`: in degrees; default: 0°
  - `tilt`: in degrees; default: 0°
  - `heading`: in degrees, where the UT faces; default: random, uniform (roads: along the lane)
  - `direction`: in degrees, the azimuth of the movement; default: random, uniform, independent of the heading; not for
    roads, where the vehicles move along their lane
- **`indoor`** — The UTs in buildings, presets with O2I states only;
  `[indoor_ratio, min_floors, max_floors, floor_height]`; default: `None`:
  - `indoor_ratio`: share of the UTs in buildings, 0 to 1
  - `min_floors`, `max_floors`: range of the number of floors N_fl of a building, whole numbers from 1 to 1000; UMi,
    UMa and Dense Urban only
  - `floor_height`: in m, > 0; UMi, UMa, SMa and Dense Urban only
- **`ut_pos`** — UTs at given positions in [m], placed before the random UTs as `ut_pos` of [[drop_terminals]]
  describes; not for the road presets; `(3, n_pos)`; default: `None`
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes));
  default: none
  - `"global"`: `n_ut` UTs in total, uniform over all cells; without it, `n_ut` UTs in each cell; no effect for the TR
    37.885 presets
  - `"urllc"`: the URLLC configuration of `M.2412_UrbanMacro` (Notes); without it, mMTC; other presets raise an error
- **`options`** — Dict of settings of single presets, by name, one number each; a name the preset does not use raises an
  error; default: `None`:
  - `p_residential` (SMa): share of residential buildings, 0 to 1; default 0.9
  - `config` (all M.2412 presets): configuration 1, 2 or 3 = A, B, C of the Report; default 1
  - `h_micro` (`M.2412_DenseUrban` config 3): height of the micro sites in m; default 10
  - `lane_width`, `n_lane`, `p_truck` (TR 37.885): lane width in m, lanes per direction (1 to 100), share of trucks
    (0 to 1); default: the values of the preset, 0 trucks
- **`scenpar`** — Dict of overrides of scenario parameters (keys of [[conf_file_read]]), one finite value per key, e.g.
  `{"GR_enabled": 1}`; stored in `layout["tx"]["scenpar_override"]` of all BS nodes, they apply to all link states
  (LOS, NLOS, O2I). `NumClusters` may be set below the `NumClusters_min` of a conf. Keys that
  the layout functions do not read (`IO_state_lambda`, `O2I_d2D_in_max`) raise an error; not for the road presets;
  default: `None`
- **`seed`** — Seed >= 0; -1 = system random device; default: -1
## Outputs:
- **`layout`** — Layout, see [[layout]]

## Example:
```
import quadriga_lib as qd
layout = qd.layout.generate_layout( "UMa", 10, [3.5e9], ut=[float("nan")] * 3 + [0, 90], seed=42 )
layout = qd.layout.set_antenna( layout, "3GPP", {"panel": [4, 4, 1, 2]} )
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
    80 % in buildings, 3 km/h; URLLC (flag `"urllc"`, configs 1 and 2): ISD 500 m, 20 % in buildings, outdoors 30 km/h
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
  seed, which is stored in `layout["seed"]`

## See also:
- [[drop_terminals]] (the same drop for any set of Tx nodes)
- [[generate_track]] (tracks for the UTs)
- [[set_antenna]] (antennas of the nodes)
- [[layout]] (the keys of the layout)
MD!*/
py::dict generate_layout(const std::string &type,
                         arma::uword n_ut,
                         py::handle center_freq,
                         py::handle spacing,
                         py::handle grid,
                         py::handle area,
                         py::handle bs,
                         py::handle ut,
                         py::handle indoor,
                         py::handle ut_pos,
                         py::handle flags,
                         py::handle options,
                         py::handle scenpar,
                         long long seed)
{
    const auto center_freq_a = qd_python_numpy2arma_Col<double>(center_freq, true);
    const auto spacing_a = qd_python_numpy2arma_Col<double>(spacing, true);
    const auto grid_a = qd_python_numpy2arma_Col<double>(grid, true);
    const auto area_a = qd_python_numpy2arma_Col<double>(area, true);
    const auto bs_a = qd_python_numpy2arma_Col<double>(bs, true);
    const auto ut_a = qd_python_numpy2arma_Col<double>(ut, true);
    const auto indoor_a = qd_python_numpy2arma_Col<double>(indoor, true);
    const auto options_m = qd_pl_options(options, "options");
    const auto scenpar_m = qd_python_dict2scenpar(scenpar, "scenpar");
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");
    const auto ut_pos_a = qd_python_numpy2arma_Mat<double>(ut_pos, true);

    const auto lay = quadriga_lib::generate_layout(type, n_ut, center_freq_a, spacing_a, grid_a, area_a, bs_a, ut_a, indoor_a,
                                                   ut_pos_a, flags_l, options_m, scenpar_m, (arma::sword)seed);
    return qd_python_layout2dict(lay);
}

/*!MD
# drop_terminals
Drop UTs into the cells of the Tx nodes of a layout

- Replaces the Rx nodes by new UTs `UT1`, `UT2`, ..., dropped uniformly into the cells of the sites with the rules of
  the scenario family of each site (minimum distance, height, speed, indoor state), as [[generate_layout]] drops them
- Use it to drop UTs for any set of Tx nodes, e.g. sites read from a CSV file or edited after [[generate_layout]]
- `ut_pos` places UTs at given positions with the same rules, before the dropped ones
- The Tx nodes, the antenna lists and `layout["seed"]` stay; `pairing` and `links` are emptied. The new UTs get the
  antenna that all old Rx nodes shared (`i_antenna`, with its bands), else the generic antenna

## Usage:
```
layout_out = quadriga_lib.layout.drop_terminals( layout_in, n_ut, *, bounds, ut, indoor, ut_pos, \
    flags, options, seed, strict )
```

## Inputs:
- **`layout_in`** — Valid layout, see [[layout]]; the sectors of one site need different headings
- **`n_ut`** — UTs per cell, or in total with the flag `"global"`, at most 1e7 in total; 0 = no random UTs; int
- **`bounds`** — `(x_min, x_max, y_min, y_max)` in [m], finite, `x_min < x_max`, `y_min < y_max`; required unless
  `layout_in["wrap"]` has two vectors or `n_ut` is 0; default: `None`
- **`ut`** — `[height, min_distance, speed, bank, tilt, heading, direction]` of the UTs, as in [[generate_layout]];
  NaN or omitted = the rule of the scenario family of each site; default: `None`
- **`indoor`** — `[indoor_ratio, min_floors, max_floors, floor_height]`, as in [[generate_layout]]; an entry that no
  scenario family of the sites uses raises an error; default: `None`
- **`ut_pos`** — UTs at given positions in [m], in the coordinates of the Tx nodes, e.g. a line of positions from a
  site. They come first (`UT1`, `UT2`, … in column order), followed by the `n_ut` random UTs; with `n_ut` = 0 there are
  only these. A NaN z gets the usual UT height (Notes); a UT within 1e-4 m of a site or of its wrap images has no link
  and raises an error; `(3, n_pos)` or `(3,)`; default: None
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes));
  default: none
  - `"global"`: `n_ut` UTs in total, uniform over all cells; without it, `n_ut` UTs in each cell
- **`options`** — Dict: `p_residential` (family SMa), share of residential buildings, 0 to 1, as in [[generate_layout]];
  other names raise an error (the other options of [[generate_layout]] set the preset layout, not the drop); default:
  `None`
- **`seed`** — Seed >= 0; -1 = `layout_in["seed"]` if it is set, else the system random device; default: -1
- **`strict`** — `True` / `False`: reject / ignore unknown keys of `layout_in`; `None`: the key `strict` of each dict
  decides (missing: reject); default: `None`

## Outputs:
- **`layout_out`** — The layout with the Rx nodes replaced by the dropped UTs

## Notes:
- **Cells**: the Voronoi regions of the sites (the Tx nodes of one name, at the position of their first row), with the
  wrap images when `layout["wrap"]` is set. A site with several sectors is split into wedges by the nearest sector
  heading (±60° around each boresight for three sectors at equal spacing)
- **Drop area**: with two wrap vectors, the wrapped cluster, i.e. the points nearest to image 0 of a site among the
  images 0, $\pm a_1$, $\pm a_2$ and $\pm(a_1 - a_2)$; else `bounds`, which is then required. Given bounds limit the
  drop in both cases
- **Sites without a scenario family** (no `scenario` value, or a conf name): height 1.5 m, no minimum distance unless
  `ut` entry 1 gives one, speed 0, no O2I state; their UTs get `indoor` -1, `floor` -1 and `d2d_in` NaN when other UTs
  have states
- **Sites with `cell` = 0**, e.g. the micro sites of `M.2412_DenseUrban` config 3, form no cells: without `"global"`,
  each of their Tx nodes adds `n_ut` UTs to the cell that holds its position, and the UTs keep the minimum distance of
  the site's own family (`ut` entry 1 if given) from them. A site closer than twice the minimum distance to another one
  can leave a cell too little room; such a cell raises an error
- **UTs at given positions** get the drop rules of the site with the nearest wrap image:
  - indoor or car state from the O2I fields at their position with the `indoor` share, floor, `d2d_in`, heading, speed
    and direction
  - height: a finite z is used as given (in a building: its floor, which must be at most 1000); NaN = the `ut` height if
    given, else that of the scenario family (in a building: a drawn floor)
  - no minimum distance and no drop area
- **Order and reproducibility**: the UTs of `ut_pos` first, then the dropped ones, ordered by cell without `"global"`.
  The drop is a function of the seed and does not depend on the thread count; each UT draws its heading, direction and
  floor from its own random stream, keyed by its name: a placed UT depends only on its position and column, and placing
  UTs renames the random ones after them
- **`layout_in` / `layout_out`**: the C++ in/out argument `layout` is split, so that the input stays unchanged

## See also:
- [[generate_layout]] (layouts from presets, with this drop)
- [[generate_track]] (tracks for the UTs)
MD!*/
py::dict drop_terminals(const py::dict &layout_in,
                        arma::uword n_ut,
                        py::handle bounds,
                        py::handle ut,
                        py::handle indoor,
                        py::handle ut_pos,
                        py::handle flags,
                        py::handle options,
                        long long seed,
                        const py::handle &strict)
{
    auto lay = qd_python_dict2layout(layout_in, false, "layout_in", strict);
    const auto bounds_a = qd_python_numpy2arma_Col<double>(bounds, true);
    const auto ut_a = qd_python_numpy2arma_Col<double>(ut, true);
    const auto indoor_a = qd_python_numpy2arma_Col<double>(indoor, true);
    const auto options_m = qd_pl_options(options, "options");
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");

    const auto ut_pos_a = qd_python_numpy2arma_Mat<double>(ut_pos, true);

    quadriga_lib::drop_terminals(lay, n_ut, bounds_a, ut_a, indoor_a, ut_pos_a, flags_l, options_m, (arma::sword)seed);
    return qd_python_layout2dict(lay);
}
