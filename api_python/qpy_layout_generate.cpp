// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python_types.hpp"

/*!SECTION
Network layouts and mobility
SECTION!*/

/*!MD
# generate_layout
Generate a network layout from a preset: BS sites and a drop of UTs

- Creates one of the standard network layouts that 3GPP and ITU-R use to evaluate radio systems: the hexagonal cell
  grids and indoor halls of TR 38.901, the test environments of ITU-R M.2412, or the roads of TR 37.885.
- The layout has the sites `BS1`, `BS2`, ... with one Tx node per sector and the UTs `UT1`, `UT2`, ... as point drops.
  All nodes use the generic antenna until [[set_antenna]] sets their antennas.
- The optional inputs change single values of the preset. An entry that is NaN or omitted keeps the value of the
  preset; an entry that the preset does not use raises an error.

## Usage:
```
layout = quadriga_lib.layout.generate_layout( type, center_freq, *, n_ut, seed, flags, spacing, \
    grid, area, bs, ut, indoor, ut_pos, bs_pos, options, scenpar )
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
- **`center_freq`** — Center frequencies in Hz, ascending; `(n_freq,)`; default: None (not set)
- **`n_ut`** — UTs per cell, or in total with the flag `"global"`, at most 1e7 in total; 0 = no UTs; int; default: 0
- **`seed`** — Seed of the random numbers, >= 0; -1: drawn from the system random device; default: -1
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  none
  - `"global"`: `n_ut` UTs in total, uniform over all cells; without it, `n_ut` UTs in each cell
  - `"urllc"`: the URLLC configuration of `M.2412_UrbanMacro`; without it, mMTC
- **`spacing`** — Distances between the BSs in m; `[d_x, d_y]`; default: `None`:
  - `d_x`: ISD of a hexagonal preset, BS spacing along x of an indoor preset, road spacing along x of `37.885_Urban`
  - `d_y`: spacing along y; indoor presets and `37.885_Urban` only
- **`grid`** — Size of the BS layout; `[n_x, n_y, n_sector]`; default: `None`:
  - `n_x`: hexagonal presets: rings of sites around the center site, 0 to 50; indoor presets: BSs along x
  - `n_y`: BSs along y; indoor presets only
  - `n_sector`: sectors per site, 1 to 12, evenly spaced in azimuth
- **`area`** — Size of the hall or road area in m, centered at the origin; indoor and road presets, or the drop area
  of the UTs with `bs_pos` (outdoors: `length`, `width`); `[length, width, height]`; default: `None`
- **`bs`** — The BSs; `[height, tilt, azimuth_offset]`: height in m, mechanical downtilt in degrees (positive down),
  offset in degrees added to all sector headings; default: `None`
- **`ut`** — The UTs; a given value replaces the rule of the preset for all UTs;
  `[height, min_distance, speed, bank, tilt, heading, direction]`; default: `None`:
  - `height`: in m; UTs in buildings are put on the floor at that height
  - `min_distance`: smallest 2D distance to the nearest site in m; not for roads
  - `speed`: in m/s
  - `bank`, `tilt`, `heading`: orientation of the UTs in degrees; default: 0°, 0°, random (roads: along the lane)
  - `direction`: azimuth of the movement in degrees; default: random; not for roads
- **`indoor`** — The UTs in buildings; `[indoor_ratio, min_floors, max_floors, floor_height]`; default: `None`:
  - `indoor_ratio`: share of the UTs in buildings, 0 to 1
  - `min_floors`, `max_floors`: range of the number of floors of a building; UMi, UMa and Dense Urban only
  - `floor_height`: in m; UMi, UMa, SMa and Dense Urban only
- **`ut_pos`** — UTs at given positions in m, placed before the random UTs as in [[drop_terminals]]; `(3, n_pos)`;
  default: `None`
- **`bs_pos`** — BS sites at given positions in m, instead of the grid of the preset (Notes); a NaN z gets the BS
  height; `(3, n_site)` or `(3,)`; default: `None`
- **`options`** — Dict of settings of single presets, one number each; default: `None`:
  - `p_residential` (SMa): share of residential buildings; default 0.9
  - `config` (M.2412 presets): configuration 1, 2 or 3 (A, B, C of the Report); default 1
  - `h_micro` (`M.2412_DenseUrban` config 3): height of the micro sites in m; default 10
  - `lane_width`, `n_lane`, `p_truck` (TR 37.885): lane width in m, lanes per direction, share of trucks; default:
    the values of the preset, no trucks
- **`scenpar`** — Dict of overrides of scenario parameters (keys of [[conf_file_read]]) for all links, e.g.
  `{"GR_enabled": 1}`; stored in `layout["tx"]["scenpar_override"]`; default: `None`

## Outputs:
- **`layout`** — Layout, see [[layout]]

## Example:
```
import quadriga_lib as qd
layout = qd.layout.generate_layout( "UMa", [3.5e9], n_ut=10, ut=[float("nan")] * 3 + [0, 90], seed=42 )
layout = qd.layout.set_antenna( layout, "3GPP", {"panel": [4, 4, 1, 2]} )
```

## Notes:
- **Hexagonal presets** have 2 rings of sites (19 sites), 3 sectors and wrap-around (TR 38.901 Table 7.8-1). The sites
  are ordered by ring and then by azimuth.
- **SMa** has a mechanical tilt of 5° at ISD 1299 m and 2° at 1732 m.
- **Indoor presets** are centered at the origin, with one sector per BS and no wrap-around. `InF_HH` uses the layout
  of SH, since the TR has no calibration layout for it.
- **BS sites at given positions** (`bs_pos`): `BS1`, `BS2`, ... in column order, without wrap-around; `spacing` and
  the `grid` entries `n_x`, `n_y` raise an error. The random UTs are dropped in `area`, centered at the origin: by
  default the hall, outdoors the box around the sites widened by half the ISD of the preset. A site outside the area
  gets its UTs in the part of its sector cells inside it; a sector cell without such a part raises an error unless
  `"global"` is set.
- **Scenario family**: the TR 38.901 presets write their name as the scenario family of the Tx nodes; the other
  presets set none.
- **ITU-R M.2412 presets** (Report M.2412-0, section 8.3 and Table 5) set the geometry and the drop only, with
  mechanical tilt 0. The option `config` selects the configurations A, B, C. The indoor distance is the minimum of two
  uniform draws, as in TR 38.901; the Report uses one draw at or below 6 GHz. The building-loss shares of Table 5 are
  set with `o2i_low` of [[init_link_states]]: 0.8 for Dense Urban and Urban Macro mMTC, 1.0 for Urban Macro URLLC and
  Rural.
  - `M.2412_InH`: as `InH_Open`, UT height 1.5 m.
  - `M.2412_DenseUrban`: as `UMa` with ISD 200 m; 80 % of the UTs in buildings, 20 % in cars at 30 km/h. Config 3 adds
    3 micro sites per macro cell (height `h_micro`), which form no cells of their own; each macro cell receives `n_ut`
    UTs for itself and for each of its micro sites.
  - `M.2412_Rural`: as `RMa`, UT height 1.5 m; configs 1 and 2: 50 % in buildings, 50 % in cars at 120 km/h; config 3:
    ISD 6000 m, 40 % in buildings, 40 % outdoors, 20 % in cars at 30 km/h.
  - `M.2412_UrbanMacro`: BS height 25 m, UT height 1.5 m; mMTC (default): ISD 500 m (config 1) or 1732 m (config 2),
    80 % in buildings at 3 km/h; URLLC (flag `"urllc"`): ISD 500 m, 20 % in buildings, outdoors at 30 km/h.
- **TR 37.885 presets** (Table A-1, option A) have roads and vehicles but no BSs; `n_ut` must be 0. The vehicles drive
  on the right-hand lanes, with gaps that follow from their speed (at least 2 m).
  - `37.885_Urban`: a road grid of 433 × 250 m in an area of 1299 × 750 m, 2 lanes of 3.5 m per direction, 60 km/h.
  - `37.885_Highway`: 2000 m of road along x, 3 lanes of 4 m per direction, 140 km/h, wrap-around along the road.
- **UT drop**: the UTs are uniform over the cells, with the rules of TR 38.901 for each preset:
  - minimum 2D distance to the nearest site: UMi 10 m, UMa, RMa and SMa 35 m, InH 0, InF 1 m;
  - height 1.5 m (InH 1 m, InF-HH 3 m); UTs in buildings of UMi and UMa are on floor
    $n_\mathrm{fl} \sim U(1, N_\mathrm{fl})$ with $N_\mathrm{fl} \sim U(4, 8)$;
  - speed 3 km/h, in cars 40 km/h; heading and direction of movement uniform in azimuth;
  - indoor shares: UMi and UMa 80 % in buildings, RMa 50 % in buildings and 50 % in cars, SMa 80 % in buildings and 20
    % in cars.
- **Angles** count from the x-axis towards the y-axis. The UT orientations of the TR calibrations are set with `ut`:
  Table 7.8-2 uses tilt 90°, Table 7.8-2A configs B and C tilt 45°, config D tilt 0° and heading 0°.
- **Reproducibility**: the layout depends only on the seed, not on the thread count. Seed -1 draws a seed, which is
  stored in `layout["seed"]`.

## See also:
- [[drop_terminals]] (the same drop for any set of Tx nodes)
- [[generate_track]] (tracks for the UTs)
- [[set_antenna]] (antennas of the nodes)
MD!*/
py::dict generate_layout(const std::string &type,
                         py::handle center_freq,
                         arma::uword n_ut,
                         long long seed,
                         py::handle flags,
                         py::handle spacing,
                         py::handle grid,
                         py::handle area,
                         py::handle bs,
                         py::handle ut,
                         py::handle indoor,
                         py::handle ut_pos,
                         py::handle bs_pos,
                         py::handle options,
                         py::handle scenpar)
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
    const auto bs_pos_a = qd_python_numpy2arma_Mat<double>(bs_pos, true);

    const auto lay = quadriga_lib::generate_layout(type, center_freq_a, n_ut, (arma::sword)seed, flags_l, spacing_a, grid_a, area_a, bs_a,
                                                   ut_a, indoor_a, ut_pos_a, bs_pos_a, options_m, scenpar_m);
    return qd_python_layout2dict(lay);
}

/*!MD
# drop_terminals
Drop new UTs into the cells of the Tx nodes of a layout

- Replaces the Rx nodes by new UTs `UT1`, `UT2`, ..., dropped uniformly into the cells of the sites with the rules of
  each site's scenario family, as [[generate_layout]] drops them.
- Use it for any set of Tx nodes, e.g. sites read from a CSV file or edited after [[generate_layout]]. UTs can also be
  placed at given positions with the same rules.
- The Tx nodes and antennas stay; the pairing and the link states are emptied. The new UTs get the antenna that all
  old Rx nodes shared, else the generic antenna.

## Usage:
```
layout_out = quadriga_lib.layout.drop_terminals( layout_in, n_ut, *, seed, flags, bounds, ut, indoor, \
    ut_pos, options, strict )
```

## Inputs:
- **`layout_in`** — Layout, see [[layout]]
- **`n_ut`** — UTs per cell, or in total with the flag `"global"`, at most 1e7 in total; 0 = no random UTs; int
- **`seed`** — Seed of the random numbers, >= 0; -1: `layout_in["seed"]` if it is set, else drawn from the system random
  device; default: -1
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  none
  - `"global"`: `n_ut` UTs in total, uniform over all cells; without it, `n_ut` UTs in each cell
- **`bounds`** — Drop area `[x_min, x_max, y_min, y_max]` in m; required unless `layout_in["wrap"]` has two
  vectors or `n_ut` is 0; default: `None`
- **`ut`** — `[height, min_distance, speed, bank, tilt, heading, direction]` of the UTs, as in [[generate_layout]];
  NaN or omitted = the rule of the scenario family of each site; default: `None`
- **`indoor`** — `[indoor_ratio, min_floors, max_floors, floor_height]`, as in [[generate_layout]]; default: `None`
- **`ut_pos`** — UTs at given positions in m, placed before the random UTs; a NaN z gets the usual UT height;
  `(3, n_pos)` or `(3,)`; default: None
- **`options`** — Dict: `p_residential` (SMa), share of residential buildings, 0 to 1, as in [[generate_layout]];
  default: `None`
- **`strict`** — `True` / `False`: reject / ignore unknown keys of `layout_in`; `None`: the key `strict` of each dict
  decides (missing: reject); default: `None`

## Outputs:
- **`layout_out`** — The layout with the Rx nodes replaced by the dropped UTs

## Notes:
- **Cells** are the regions nearest to each site, with its wrap images when `layout_in["wrap"]` is set; a site with
  several sectors is split by the nearest sector heading. With two wrap vectors, the UTs are dropped into the wrapped
  cluster, else into `bounds`; given `bounds` limit the drop in both cases.
- **Sites without a scenario family** (no `scenario` value, or a conf name) give their UTs height 1.5 m, speed 0, no
  minimum distance and no indoor state.
- **Sites with `cell` = 0**, e.g. the micro sites of `M.2412_DenseUrban` config 3, form no cells; without `"global"`,
  each of them adds `n_ut` UTs to the cell that holds it.
- **UTs at given positions** get the indoor state, floor, heading and speed of the site with the nearest wrap image,
  but no minimum distance and no drop area.
- **Order**: the UTs of `ut_pos` come first, in column order, then the dropped ones, ordered by cell without
  `"global"`.
- **Reproducibility**: the drop depends only on the seed, not on the thread count.
- **`layout_in` / `layout_out`**: the C++ in/out argument `layout` is split, so that the input stays unchanged.

## See also:
- [[generate_layout]] (layouts from presets, with this drop)
- [[generate_track]] (tracks for the UTs)
MD!*/
py::dict drop_terminals(const py::dict &layout_in,
                        arma::uword n_ut,
                        long long seed,
                        py::handle flags,
                        py::handle bounds,
                        py::handle ut,
                        py::handle indoor,
                        py::handle ut_pos,
                        py::handle options,
                        const py::handle &strict)
{
    auto lay = qd_python_dict2layout(layout_in, false, "layout_in", strict);
    const auto bounds_a = qd_python_numpy2arma_Col<double>(bounds, true);
    const auto ut_a = qd_python_numpy2arma_Col<double>(ut, true);
    const auto indoor_a = qd_python_numpy2arma_Col<double>(indoor, true);
    const auto options_m = qd_pl_options(options, "options");
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");

    const auto ut_pos_a = qd_python_numpy2arma_Mat<double>(ut_pos, true);

    quadriga_lib::drop_terminals(lay, n_ut, (arma::sword)seed, flags_l, bounds_a, ut_a, indoor_a, ut_pos_a, options_m);
    return qd_python_layout2dict(lay);
}
