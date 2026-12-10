// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex_types.hpp"

/*!SECTION
Network layouts and mobility
SECTION!*/

/*!SECTION_DESC
A **layout** describes a radio network for channel simulation: the transmitters (Tx) and receivers (Rx), where they are
and how they move, which antenna each one has and which scenario family or scenario applies. The functions of this
section create layouts, store them in files, move the nodes along tracks and compute the channels of all Tx-Rx pairs.

**What a layout holds** ([[layout]]):

- The **Tx nodes** in `layout.tx` (base stations, access points) and the **Rx nodes** in `layout.rx` (user terminals,
  stations), each a struct of flat arrays. A node has a name, a sector number, an antenna and one or more rows:
  positions with orientation, scenario family or scenario, and indoor state
- The **antennas** of the nodes and the simulation frequencies `layout.center_freq`
- The **link states** `layout.links` of one realization: LOS and indoor state, scenario and seeds of each Tx-Rx pair
  ([[init_link_states]])

**Typical workflow** (for the channels of a TR 38.901 scenario family in one call, see [[get_channels_tr38901]]):

1. Create a layout: [[generate_layout]] from a preset of 3GPP TR 38.901, ITU-R M.2412 or 3GPP TR 37.885, or
   [[layout_csv_read]] from two CSV files; [[drop_terminals]] drops new UTs into the cells of the Tx nodes
2. Set the frequencies `layout.center_freq` (or give them to [[generate_layout]]) and the antennas ([[set_antenna]],
   [[set_antenna_array]]); [[eval_antennas]] generates the antennas for new frequencies
3. Optionally, move the nodes: [[generate_track]] creates tracks, [[set_orientation]] turns the antennas along the
   motion, [[sample_track]] gives the positions at given times; [[set_grip]] gives handheld UTs the grips of TR 38.901
   (antenna and orientation) and comes after the first two, which reset tilt and bank
4. Compute the channels with [[get_channels_layout]]
5. Store the layout with [[layout_csv_write]]

For more control, step 4 runs in three stages: [[init_link_states]] draws the link states, [[generate_rays]] the rays of
the [geometry-based stochastic model](mex_api.html#sec-geometry-based-stochastic-model) (GBSM), and
[[get_channels_from_rays]] applies the antennas, the motion and the link gain. Between the stages, link states and rays
can be inspected or edited, [[attach_terminals]] selects the serving cell of each terminal, [[export_rays_qrt]] stores
the rays in a [QRT path file](formats.html#qrt), and [[get_link_lsp]] gives the large-scale parameters of the links.

**Antennas.** Each node has one antenna. [[set_antenna]] sets it from the arguments of [[generate_antenna]], from an
entry of a QDANT file or by the index of an antenna that the layout already has, [[set_antenna_array]] from an array; in
the CSV files, antenna columns describe it. [[eval_antennas]] generates the arrays from these descriptions. A node has
one antenna for all bands or one per band. A node without an antenna uses the generic antenna: two co-located isotropic
elements with vertical and horizontal polarization.

**Terms**:

| Term | Meaning |
| --- | --- |
| Node | one transmitter (Tx node, `layout.tx`) or receiver (Rx node, `layout.rx`), identified by `name` and `sector`, with one antenna and one track |
| Site | the Tx nodes of one name, e.g. the three sectors of a base station; they share position and `scenario` value |
| Terminal | the Rx nodes of one name, e.g. the antenna panels of one device; they share their positions |
| Row | one position and orientation of a node, with the values that apply from there on (speed, `scenario`, indoor state) |
| Point drop, track | a node with one row (it stays, or moves along its direction with its speed) or with several rows (it moves along them) |
| Snapshot | one sample of the channel in time; without snapshot times, each row is one snapshot |
| Segment | the part of a track with one `scenario` value and indoor state; its ray data are valid only up to the limit of the path model ([[ssf_models]]), which the layout functions do not check (Notes of [[get_channels_from_rays]]) |
| Propagation link | one site, one terminal and one segment, with its own LOS and indoor state, LSPs and rays |
| Channel link | one Tx node and one Rx node; it applies their antennas to the rays of its propagation link, which the sectors of a site share |
| Scenario, family | a scenario is one conf file (e.g. `UMa_NLOS`), as in [Geometry-based stochastic model](mex_api.html#sec-geometry-based-stochastic-model); a scenario family (e.g. `UMa`) holds the scenarios of one environment for the LOS and indoor states. The `scenario` value of a row is a family, which draws the states of each link, or a scenario, which fixes them |
| Wrap-around | copies (images) of the sites, displaced by `layout.wrap`, so that a cluster of cells tiles the plane; each link uses one image, see the Notes of [[layout]] |
| Screen | a rectangle on the map that stands for a blocker (a person, a vehicle) and attenuates the rays of nearby terminals (TR 38.901 blockage model B), see `screens` in [[layout]] |

**Conventions.** Angles are in radians in the structs and in degrees in the CSV files. Indices are 1-based: the index
arguments, the returned indices and the index fields `offset`, `pairing` and, in `layout.links`, `i_tx`, `i_rx`,
`i_segment`, `i_conf` and `o2i_model`. `i_antenna`, the antenna of a node, is 0 for the generic antenna and 1 for the
first antenna of the layout; `sector`, `image`, `floor_id`, `indoor`, `floor` and the seeds are values, not indices.
Random values follow from the seeds and the positions, not from the order of evaluation, the batches or the number of
threads. The file format is described in [Layout CSV files](formats.html#layout_csv).
SECTION_DESC!*/

/*!SECTION_DESC
# layout
Layout struct

- A network layout: the Tx nodes `layout.tx` and the Rx nodes `layout.rx`, the antennas they use, the simulation
  frequencies and the link states `layout.links` of one realization (see **What a layout holds** above)
- Created by [[generate_layout]] or [[layout_csv_read]], stored by [[layout_csv_write]]; the other functions of this
  section take it or its node structs `tx`, `rx`, and those that change it return it
- A 1x1 struct. `tx` and `rx` are structs of flat arrays, one table of nodes each: per-node fields have one entry per
  node, per-row fields one per row; the fields are the columns of the
  [Layout CSV files](formats.html#layout-csv-columns)
- `links` is written by [[init_link_states]] and read by the later stages, one entry per propagation link (one site,
  one terminal, one segment); it is not stored in the CSV files; [[get_link_lsp]] gives the large-scale parameters of the
  links

**Fields of `layout`:**

| Field | Size | Description |
| --- | --- | --- |
| `name` | char | Name of the layout; not stored in the CSV files |
| `tx`, `rx` | struct | Tx nodes (BS, AP) and Rx nodes (UT, STA), fields below |
| `links` | struct | Link states of the current realization, fields below; `[]` = none |
| `seed` | int64 scalar | Seed of the layout, -1 = not set |
| `center_freq` | `[n_freq, 1]` | Simulation frequencies (bands) in [Hz], strictly ascending |
| `antenna` | cell `[n_antenna, 1]` of 1xN struct arrays | Evaluated arrays ([[arrayant]]), N = 0 (not evaluated), 1 (all bands) or `n_freq` |
| `antenna_cols` | cell `[n_col, 1]` of char | Names of the antenna columns of the lines in `antenna_args` |
| `antenna_args` | cell `[n_antenna, 1]` of cells of char | Antenna descriptions, one line for all bands or one per band (see [[eval_antennas]]) |
| `wrap` | `[2, 1]` or `[2, 2]` | Lattice vectors of the wrap-around in [m], one per column (see below); empty = none |
| `pairing` | uint64, `[2, n_pair]` | Site index and terminal index of the linked pairs, 1-based; empty = all pairs |
| `screens` | struct | Blockage screens near the terminals, fields below; `[]` = none |

- **Inputs**: a field that is missing or empty counts as empty. Unknown fields are an error unless the field `strict` is
  `false` (see [General usage notes](mex_api.html#sec-general-usage-notes)); each nested struct has its own `strict`
- **Wrap vectors**: two vectors form a reduced basis,
  $0 \le a_1 \cdot a_2 \le \min(\lvert a_1 \rvert^2, \lvert a_2 \rvert^2) / 2$, so that $\pm a_1$, $\pm a_2$ and
  $\pm(a_1 - a_2)$ are the shortest lattice vectors
- **Wrap-around**: a cluster of a few rings of sites is finite, so the cells at its edge lack the interferers that
  surround them in a large network. With `wrap`, the cluster is repeated periodically by the lattice vectors, and each
  link uses the copy (image) of its site nearest to the first position of the terminal, kept for the whole track, which
  the channel generation treats as a site of its own (TR 38.901 Table 7.8-1: geographical distance based wrapping;
  clause 7.5, step 1). Every terminal then has neighbors on all sides, as in the middle of a network. One vector
  repeats the cluster along one direction, e.g. along a road
- **Validity**: a valid layout, which the functions of this section check, has node structs with fitting sizes, a
  fitting `offset`, finite positions and orientations, valid names and values in range, and follows the rules of the
  [Layout CSV files](formats.html#layout-csv-columns) for `time`, `speed`, `direction`, `floor` and `d2d_in` and for the
  values that the nodes of one site or terminal share ([Nodes and rows](formats.html#layout-csv-rows)); the antenna
  lists (a node with a band that is not set is reported), the frequencies, `wrap`, `pairing`, `screens` and `links` are
  checked too

**Fields of the node structs `layout.tx` and `layout.rx`:**

| Field | Size | Description |
| --- | --- | --- |
| `name` | cell `[n_node, 1]` of char | Site or terminal name, 1 to 255 bytes, without comma, semicolon, quote and line break, and without leading or trailing blank |
| `sector` | uint32, `[n_node, 1]` | Sector number; (`name`, `sector`) is unique |
| `i_antenna` | uint32, `[n_node, 1]` | Antenna: 1-based index into the antenna lists of the layout, 0 = generic antenna |
| `offset` | uint64, `[n_node, 1]` | First row of each node, 1-based |
| `pos` | `[3, n_row]` | Positions in [m] |
| `orientation` | `[3, n_row]` | Bank, tilt, heading in [rad] |
| `direction` | `[2, n_row]` | Azimuth, elevation of travel in [rad]; NaN azimuth = along the orientation; NaN on all rows of a track; empty = all NaN |
| `speed` | `[n_row, 1]` | Speed in [m/s] from this row on; empty = 0 |
| `time` | `[n_row, 1]` | Time in [s]; NaN on all rows of a node = not given; empty = none |
| `scenario` | cell `[n_row, 1]` of char | Scenario family or conf name, `''` = none; empty = none |
| `indoor` | int32, `[n_row, 1]` | -1 = draw, 0 outdoor, 1 building, 2 car, 3 residential building; empty = all -1 |
| `floor` | int32, `[n_row, 1]` | Floor number from 1, -1 = from z in m: round((z - 1.5) / 3) + 1 (3 m floor height), at least 1; a floor above 1000 is an error in a building; empty = all -1 |
| `d2d_in` | `[n_row, 1]` | Indoor 2D distance in [m], NaN = draw; empty = all NaN |
| `clutter` | `[3, n_node]` | `d_clutter`, `r_clutter` and `h_clutter`, NaN = model default; empty = all NaN |
| `scenpar_override` | struct, each field `[n_node, 1]` | Overrides of scenario parameters, one field per key, NaN = none; `NumClusters` may be below the `NumClusters_min` of the conf |
| `seed` | int64, `[n_node, 1]` | Seed of the site, -1 = derived from the seed of the layout; empty = all -1 |
| `relative` | uint32, `[n_node, 1]` | 1 = orientation relative to the direction of motion; empty = all 0 |
| `cell` | uint32, `[n_node, 1]` | Tx nodes only: 0 = the site has no drop cells of its own ([[drop_terminals]]); empty = all 1 |
| `extra_names` | cell `[n_extra, 1]` of char | Names of unknown CSV columns |
| `extra` | cell `[n_extra, 1]` of cells `[n_row, 1]` | Their cells as text |

- **Rows of a node**: the rows of node `i` are `offset(i)` to `offset(i+1) - 1` (the last node to the end), so each
  node has at least one row

**Fields of `layout.links`:**

| Field | Size | Description |
| --- | --- | --- |
| `i_tx`, `i_rx`, `i_segment` | uint32, `[n_link, 1]` | Site, terminal and segment of each link, 1-based |
| `image` | uint32, `[n_link, 1]` | Wrap image of the site, the nearest image of the lattice: 0 = the real site, 1-6 and the rings as in [[init_link_states]] |
| `i_conf` | uint32, `[n_link, 1]` | Index into `conf_names`, 1-based, from the `scenario` value, LOS and indoor state |
| `conf_names` | cell `[n_conf, 1]` of char | Resolved conf names |
| `los` | uint32, `[n_link, 1]` | 1 = line of sight; a terminal in a building uses the `*_LOS_O2I` conf, which has no LOS ray |
| `indoor` | int32, `[n_link, 1]` | Indoor state at the start of the segment, as in the node structs |
| `floor_id` | uint32, `[n_link, 1]` | Floor - 1 of the Rx node (0 = ground floor and outdoors), as `floor_id` of [[gbsm_draw]], of the drawn state |
| `d2d_in` | `[n_link, 1]` | Indoor 2D distance in [m] of the drawn state |
| `o2i_rnd` | `[n_terminal, 4]` | Random inputs of [[o2i_loss]] |
| `o2i_model` | uint32, `[n_terminal, 1]` | Building O2I model, 1-based index into the list of the family; for every terminal of a family with O2I, also outdoors |
| `gbsm_seed` | int64, `[n_link, 1]` | Seed of the random phases; equal for one site, image and conf |
| `seed` | int64 scalar | Master seed, the base of the random values of all stages; -1 = not set |
| `method`, `sos_preset` | char | Method and SOS preset as used; an empty `method` means not filled |
| `anchor_freq` | scalar | Anchor frequency of the multi-frequency model in [Hz], default 2e9 |
| `polvar` | logical | Polarization power variability, default `false` |
| `sns` | logical | Visibility regions at the Tx arrays (TR 38.901 clause 7.6.14.1.3), flag `'sns'` of [[init_link_states]], default `false` |
| `nearfield` | logical | Curved wavefronts at the Tx arrays (near field, TR 38.901 clause 7.6.13), flag `'nearfield'` of [[init_link_states]], default `false` |
| `bandwidth` | double | Bandwidth in [Hz] for the rays per cluster of the `_LB` methods, default 0 (only the array size counts) |
| `n_ray_max` | uint64 | Upper limit of the rays per cluster of the `_LB` methods, default 100 |
| `blockage` | double `[8, 1]` or empty | Blockers of blockage model A, input `blockage` of [[init_link_states]] (NaN = family value); empty = none |
| `selfblock` | logical | Self-blocking region of each terminal, flag `'selfblock'` of [[init_link_states]], default `false` |
| `conf_files` | cell `[n_conf, 1]` of char | Resolved paths of the conf files; empty = not resolved |
| `layout_hash` | uint64 | Hash of the layout fields that determine the links (see [[init_link_states]]) |

**Fields of `layout.screens`:**

| Field | Size | Description |
| --- | --- | --- |
| `pos` | `[3, n_screen]` | Centers at time 0 in [m] |
| `size` | `[2, n_screen]` | Width, height in [m], > 0 |
| `speed` | `[n_screen, 1]` | Speed in [m/s], >= 0; empty = 0 |
| `direction` | `[n_screen, 1]` | Azimuth of travel in [rad]; empty = 0 |
| `range` | `[n_screen, 1]` | Range in [m], > 0 (see below); empty = Inf |

- **Screens**: rectangular screens on the map that block rays at the terminals (TR 38.901 clause 7.6.4.2, blockage
  model B); recommended sizes are in Table 7.6.4.2-5, e.g. 0.3 × 1.7 m for a person or 4.8 × 1.4 m for a vehicle
  - **Applied by**: the channels of the layout ([[get_channels_layout]], [[get_channels_from_rays]]),
    [[attach_terminals]] with `'rsrp'` and [[export_rays_qrt]], to each ray with [[screen_loss]]; the coupling-gain
    attachment ignores them
  - **Motion**: each screen moves on a straight horizontal line: from `pos` at time 0 by `speed` · t toward the azimuth
    `direction`
  - **Time**: a snapshot has the screens at its time: `times`, else the row time of the terminal (from `time`, or from
    the arc length and `speed`; 0 without); `'rsrp'` takes the time of the first row
  - **Rays**: the screens act at the Rx end of each link (the terminals). LOS rays arrive from the Tx; NLOS and GR rays
    use their last-bounce scatterer as source where the rays have scatterers (`'drift'`, or rays from [[generate_rays]]
    with `'scatterers'`), else the plane wave of the TR
  - **Range**: the largest distance from the terminal at which a screen acts. The loss falls slowly with the distance,
    e.g. 6 dB at 100 m for a vehicle on the ray at 30 GHz; a finite value leaves out distant screens to save time (about
    45 ns per ray, screen and snapshot), at the cost of their loss
  - **Uplink**: the layout channels are downlink channels; their reverse ([[channel_reverse]]) has the screens at the
    terminal as well
  - **Storage**: [[layout_csv_write]] writes them to a CSV file of their own
    ([Layout CSV files](formats.html#layout-csv-screens))
SECTION_DESC!*/

/*!MD
# LAYOUT_CSV_READ
Read the Tx, Rx and screens CSV files of a layout

- Reads the Tx file, the Rx file and optionally the screens file of a layout in the
  [Layout CSV format](formats.html#layout_csv) and returns the layout struct, with angles in rad
- Generates the antennas of the nodes from their antenna columns, unless the flag `'noeval'` is given
- Keeps unknown columns of the node files and returns their names, so that a typo in a column name is visible; the
  screens file has fixed columns and rejects others

## Usage:
```
[ layout, extra_tx, extra_rx ] = quadriga_lib.layout_csv_read( fn_tx, fn_rx, fn_screens, center_freq, flags );
```

## Inputs:
- **`fn_tx`**, **`fn_rx`** — Tx and Rx CSV files; `''` = no Tx nodes or no Rx nodes
- **`fn_screens`** — Screens CSV file (`screens` in [[layout]]); `''` = no screens; default: `''`
- **`center_freq`** — Simulation frequencies in [Hz], strictly ascending and positive; `[]` = from the files; default:
  `[]`; `[n_freq]`
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'noeval'`: do not generate the antennas: `antenna` stays empty, `antenna_args` and `i_antenna` are kept, and the
    nodes use the generic antenna until [[eval_antennas]] is called, except the antennas listed under **Evaluation** in
    [[eval_antennas]]

## Outputs:
- **`layout`** — The layout, see [[layout]]; `name` and `links` are empty
- **`extra_tx`**, **`extra_rx`** — Names of the unknown columns of the Tx and Rx file, in file order; cell array of
  strings; `[n_extra, 1]`

## Notes:
- **Errors**: a violation of the format and a layout that is not valid raise an error with the file name, the line and
  the column (see [Reading](formats.html#layout-csv-reading)); without `'noeval'`, so do a line that
  [[generate_antenna]] rejects, a QDANT file that cannot be read, and an array spaced in wavelengths or an antenna
  with a `grip` in a layout without frequencies
- **Antennas**: equal descriptions share one entry of the antenna lists, Tx nodes first; a relative `qdant_file` is
  stored as a normalized absolute path
- **Memory**: large arrays on the default 1° grid need much memory ([Antennas](formats.html#layout-csv-antennas)); give
  a `res` column or read with `'noeval'`

## See also:
- [[layout_csv_write]] (stores a layout)
- [[generate_antenna]] (the antenna types and arguments of the antenna columns)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 2 || nrhs > 5)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 3)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const std::string fn_tx = qd_mex_get_string(prhs[0], "", "fn_tx");
    const std::string fn_rx = qd_mex_get_string(prhs[1], "", "fn_rx");
    const std::string fn_screens = (nrhs < 3) ? std::string() : qd_mex_get_string(prhs[2], "", "fn_screens");
    const arma::vec center_freq = (nrhs < 4) ? arma::vec() : qd_mex_get_Col<double>(prhs[3], false, "center_freq");
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 5) ? nullptr : prhs[4], {}, "flags");

    std::vector<std::string> extra_tx, extra_rx;
    std::vector<std::string> *p_extra_tx = (nlhs > 1) ? &extra_tx : nullptr;
    std::vector<std::string> *p_extra_rx = (nlhs > 2) ? &extra_rx : nullptr;

    quadriga_lib::layout layout;
    CALL_QD(layout = quadriga_lib::layout_csv_read(fn_tx, fn_rx, fn_screens, center_freq, flags, p_extra_tx, p_extra_rx));

    plhs[0] = qd_mex_layout2struct(layout);
    if (nlhs > 1)
        plhs[1] = qd_mex_copy2matlab(&extra_tx);
    if (nlhs > 2)
        plhs[2] = qd_mex_copy2matlab(&extra_rx);
}
