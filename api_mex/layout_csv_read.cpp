// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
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

A layout ([[layout]]) contains:

- The **Tx nodes** in `layout.tx` (base stations, access points) and the **Rx nodes** in `layout.rx` (user terminals,
  stations), each a struct of flat arrays. A node has a name, a sector number, an antenna and one or more rows:
  positions with orientation, scenario family or scenario, and indoor state
- The **antennas** of the nodes and the center frequencies `layout.center_freq`
- The **link states** `layout.links` of one realization: LOS and indoor state, scenario and seeds of each Tx-Rx pair
  ([[init_link_states]])

**Terms**:

| Term | Meaning |
| --- | --- |
| Node | One transmitter (Tx node, `layout.tx`) or receiver (Rx node, `layout.rx`), identified by `name` and `sector`, with one antenna and one track. |
| Site | The Tx nodes of one name, e.g. the three sectors of a base station. They share their position and `scenario` value. |
| Terminal | The Rx nodes of one name, e.g. the antenna panels of one device. They share their positions. |
| Row | One position and orientation of a node, with the values that apply from there on (speed, `scenario`, indoor state). |
| Point drop, track | A point drop is a node with one row: it stays, or moves along its direction with its speed. A track is a node with several rows: it moves along them. |
| Snapshot | One sample of the channel in time ([Channel data and processing](mex_api.html#sec-channel-data-and-processing)). Without snapshot times, each row is one snapshot. |
| Segment | A segment of the ray data as in [Geometry-based stochastic model](mex_api.html#sec-geometry-based-stochastic-model). In a layout, a new segment starts at each row whose `scenario` value or indoor state differs from the row before. Longer segments must be split by the user (see [[get_channels_from_rays]]). |
| Propagation link | One site, one terminal and one segment, with its own LOS and indoor state, LSPs and rays. |
| Channel link | One Tx node and one Rx node. It applies their antennas to the rays of its propagation link, which the sectors of a site share. |
| Scenario, family | A scenario is one conf file (e.g. `UMa_NLOS`), as in [Geometry-based stochastic model](mex_api.html#sec-geometry-based-stochastic-model). A scenario family (e.g. `UMa`) holds the scenarios of one environment for the LOS and indoor states. The `scenario` value of a row is a family, which draws the states of each link, or a scenario, which fixes them. |
| Wrap-around | Copies (images) of the sites, displaced by `layout.wrap`, so that a cluster of cells tiles the plane, see [[layout]]. |
| Screen | A rectangle on the map that stands for a blocker, such as a person or a vehicle, and attenuates the rays of nearby terminals (TR 38.901 blockage model B), see `screens` in [[layout]]. |

**Workflow** (for the channels of a TR 38.901 scenario family in one call, see [[get_channels_tr38901]]):

1. Create a layout: [[generate_layout]] from a preset of 3GPP TR 38.901, ITU-R M.2412 or 3GPP TR 37.885, or
   [[layout_csv_read]] from two CSV files; [[drop_terminals]] drops new UTs into the cells of the Tx nodes
2. Set the frequencies `layout.center_freq` (or give them to [[generate_layout]]) and the antennas ([[set_antenna]],
   [[set_antenna_array]]); [[eval_antennas]] generates the antennas for new frequencies
3. Optionally, move the nodes: [[generate_track]] creates tracks, [[set_orientation]] turns the antennas along the
   motion, [[sample_track]] gives the positions at given times; [[set_grip]] gives handheld UTs the grips of TR 38.901
   (antenna and orientation) and comes after the first two, which reset tilt and bank
4. Compute the channels with [[get_channels_layout]]
5. Store the layout with [[layout_csv_write]]

For more control, step 4 runs in **three stages**, which the functions of this section refer to:

1. **Stage 1**, [[init_link_states]]: draws the link states (LOS and indoor state, scenario, seeds).
2. **Stage 2**, [[generate_rays]]: draws the rays of the
   [geometry-based stochastic model](mex_api.html#sec-geometry-based-stochastic-model) (GBSM).
3. **Stage 3**, [[get_channels_from_rays]]: applies the antennas, the motion and the link gain to the rays.

Between the stages, link states and rays can be inspected or edited. [[attach_terminals]] selects the serving cell
of each terminal, [[export_rays_qrt]] stores the rays in a [QRT path file](formats.html#qrt), and [[get_link_lsp]]
gives the large-scale parameters of the links.

**Antennas**: Each node has one antenna. [[set_antenna]] sets it from the arguments of [[generate_antenna]], from an
entry of a QDANT file or by the index of an antenna that the layout already has, [[set_antenna_array]] from an array; in
the CSV files, antenna columns describe it. [[eval_antennas]] generates the antenna arrays from these descriptions. A
node has one antenna for all bands or one per band. A node without an antenna uses the generic antenna: two co-located
isotropic elements with vertical and horizontal polarization.

**Conventions**:

- **Angles**: Radians in the structs, degrees in the CSV files.
- **Indices**: 1-based: the index arguments, the returned indices and the index fields `offset`, `pairing` and, in
  `layout.links`, `i_tx`, `i_rx`, `i_segment`, `i_conf` and `o2i_model`. `i_antenna`, the antenna of a node, is 0 for
  the generic antenna and 1 for the first antenna of the layout; `sector`, `image`, `floor_id`, `indoor`, `floor` and
  the seeds are values, not indices.
- **Random values**: They follow from the seeds and the positions, not from the order of evaluation, the batches or the
  number of threads.
- **File format**: Described in [Layout CSV files](formats.html#layout_csv).
SECTION_DESC!*/

/*!SECTION_DESC
# layout
Layout struct

- A layout holds the Tx nodes and the Rx nodes (each a table of nodes, fields below), the antennas they use, the
  center frequencies and the link states of one realization. The
  [section description](mex_api.html#sec-network-layouts-and-mobility) describes the model.
- [[generate_layout]] and [[layout_csv_read]] create layouts, [[layout_csv_write]] stores them.
- A 1x1 struct. `tx` and `rx` are structs of flat arrays: per-node fields have one entry per node, per-row fields one
  per row. The fields are the columns of the [Layout CSV files](formats.html#layout-csv-columns), with angles in rad.
- A field that is missing or empty counts as empty. Unknown fields are an error unless the field `strict` is `false`
  (see [General usage notes](mex_api.html#sec-general-usage-notes)); each nested struct has its own `strict`.

**Fields of `layout`:**

| Field | Size | Description |
| --- | --- | --- |
| `name` | char | Name of the layout; not stored in the CSV files |
| `tx`, `rx` | struct | Tx nodes (BS, AP) and Rx nodes (UT, STA), fields below |
| `links` | struct | Link states of the current realization, fields below; `[]` = none |
| `seed` | int64 scalar | Seed of the layout, -1 = not set |
| `center_freq` | `[n_freq, 1]` | Center frequencies (bands) in Hz, strictly ascending |
| `antenna` | cell `[n_antenna, 1]` of 1xN struct arrays | Evaluated arrays ([[arrayant]]), N = 0 (not evaluated), 1 (all bands) or `n_freq` |
| `antenna_cols` | cell `[n_col, 1]` of char | Names of the antenna columns of the lines in `antenna_args` |
| `antenna_args` | cell `[n_antenna, 1]` of cells of char | Antenna descriptions, one line for all bands or one per band (see below) |
| `wrap` | `[2, 1]` or `[2, 2]` | Lattice vectors of the wrap-around in m, one per column (see below); empty = none |
| `pairing` | uint64, `[2, n_pair]` | Site index and terminal index of the linked pairs, 1-based; empty = all pairs |
| `screens` | struct | Blockage screens near the terminals, fields below; `[]` = none |

- **Antenna descriptions**: a line of `antenna_args` holds the antenna columns of the
  [Layout CSV files](formats.html#layout-csv-antennas). Nodes with equal lines share one antenna; an empty line is an
  array without description ([[set_antenna_array]]).
- **Evaluation**: [[eval_antennas]] generates each antenna at the frequency of each band. Until then, its nodes use
  the generic antenna; `ula` and `3GPP` arrays and antennas with a `grip` must be evaluated before the channels are
  computed.
- **Wrap-around**: a cluster of a few rings of sites lacks the interferers at its edge that a large network has. With
  `wrap`, the cluster repeats along the lattice vectors, and each link uses the copy (image) of its site nearest to
  the first position of the terminal, for the whole track (TR 38.901 Table 7.8-1). Two vectors must form a reduced
  basis, $0 \le a_1 \cdot a_2 \le \min(\lvert a_1 \rvert^2, \lvert a_2 \rvert^2) / 2$; one vector repeats the cluster
  along one direction, e.g. along a road.

**Fields of the node structs `layout.tx` and `layout.rx`** (optional fields may be empty, with the meaning given):

| Field | Size | Description |
| --- | --- | --- |
| `name` | cell `[n_node, 1]` of char | Site or terminal name, without comma, semicolon, quote and line break, no blank at the start or end |
| `sector` | uint32, `[n_node, 1]` | Sector number; (`name`, `sector`) is unique |
| `i_antenna` | uint32, `[n_node, 1]` | Antenna: 1-based index into the antenna lists of the layout, 0 = generic antenna |
| `offset` | uint64, `[n_node, 1]` | First row of each node, 1-based |
| `pos` | `[3, n_row]` | Positions in m |
| `orientation` | `[3, n_row]` | Bank, tilt, heading in rad |
| `direction` | `[2, n_row]` | Azimuth, elevation of travel in rad; NaN azimuth = along the orientation; NaN on all rows of a track; empty = all NaN |
| `speed` | `[n_row, 1]` | Speed in m/s from this row on; empty = 0 |
| `time` | `[n_row, 1]` | Time in s; NaN on all rows of a node = not given; empty = none |
| `scenario` | cell `[n_row, 1]` of char | Scenario family or conf name, `''` = none; empty = none |
| `indoor` | int32, `[n_row, 1]` | -1 = draw, 0 outdoor, 1 building, 2 car, 3 residential building; empty = all -1 |
| `floor` | int32, `[n_row, 1]` | Floor number from 1, -1 = from the height z (3 m per floor); empty = all -1 |
| `d2d_in` | `[n_row, 1]` | Indoor 2D distance in m, NaN = draw; empty = all NaN |
| `clutter` | `[3, n_node]` | `d_clutter`, `r_clutter` and `h_clutter`, NaN = model default; empty = all NaN |
| `scenpar_override` | struct, each field `[n_node, 1]` | Overrides of scenario parameters, one field per key, NaN = none; `NumClusters` may be below the `NumClusters_min` of the conf |
| `seed` | int64, `[n_node, 1]` | Seed of the site, -1 = derived from the seed of the layout; empty = all -1 |
| `relative` | uint32, `[n_node, 1]` | 1 = orientation relative to the direction of motion; empty = all 0 |
| `cell` | uint32, `[n_node, 1]` | Tx nodes only: 0 = the site has no drop cells of its own ([[drop_terminals]]); empty = all 1 |
| `extra_names` | cell `[n_extra, 1]` of char | Names of unknown CSV columns |
| `extra` | cell `[n_extra, 1]` of cells `[n_row, 1]` | Their cells as text |

**Fields of `layout.links`** (written by [[init_link_states]], one entry per propagation link; not stored in the CSV
files):

| Field | Size | Description |
| --- | --- | --- |
| `i_tx`, `i_rx`, `i_segment` | uint32, `[n_link, 1]` | Site, terminal and segment of each link, 1-based |
| `image` | uint32, `[n_link, 1]` | Index of the wrap image of the site; 0 = the real site |
| `i_conf` | uint32, `[n_link, 1]` | Index into `conf_names`, 1-based |
| `conf_names` | cell `[n_conf, 1]` of char | Names of the conf files in use |
| `los` | uint32, `[n_link, 1]` | 1 = line of sight; a terminal in a building uses the `*_LOS_O2I` conf, which has no LOS ray |
| `indoor` | int32, `[n_link, 1]` | Indoor state at the start of the segment, as in the node structs |
| `floor_id` | uint32, `[n_link, 1]` | Floor of the Rx node minus 1 (0 = ground floor and outdoors), as in [[gbsm_draw]] |
| `d2d_in` | `[n_link, 1]` | Indoor 2D distance in m |
| `o2i_rnd` | `[n_terminal, 4]` | Random inputs of [[o2i_loss]] |
| `o2i_model` | uint32, `[n_terminal, 1]` | Building O2I model, 1-based index into the list of the family |
| `gbsm_seed` | int64, `[n_link, 1]` | Seed of the random phases ([[gbsm_init]]) |
| `seed` | int64 scalar | Master seed of all random values; -1 = not set |
| `method`, `sos_preset` | char | Method and SOS preset in use; an empty `method` means that the links are not filled |
| `anchor_freq`, `bandwidth` | double | Input `anchor` of [[init_link_states]], in Hz |
| `n_ray_max` | uint64 | Input `anchor` of [[init_link_states]] |
| `polvar`, `sns`, `nearfield`, `selfblock` | logical | Flags of [[init_link_states]] |
| `blockage` | double `[8, 1]` or empty | Input `blockage` of [[init_link_states]]; empty = no blockers |
| `conf_files` | cell `[n_conf, 1]` of char | Paths of the conf files; empty = not resolved |
| `layout_hash` | uint64 | Hash of the layout fields that determine the links (see below) |

- **Layout hash**: the later stages raise an error when the positions, names, frequencies, scenarios, indoor values or
  wrap vectors of the layout no longer match the links; `layout.links = []` discards the links. Orientations,
  antennas and `pairing` may change without new links.
- **Forced states**: editing `los` or `indoor` before [[generate_rays]] forces that state; the conf and its seed
  follow from it, while `floor_id` and `d2d_in` keep the drawn values.
- **Restoring**: the links keep the master seed they were drawn with, so a saved copy of `layout.links` restores a
  realization.

**Fields of `layout.screens`** (rectangular screens on the map that block rays at the terminals):

| Field | Size | Description |
| --- | --- | --- |
| `pos` | `[3, n_screen]` | Centers at time 0 in m |
| `size` | `[2, n_screen]` | Width, height in m, > 0 |
| `speed` | `[n_screen, 1]` | Speed in m/s, >= 0; empty = 0 |
| `direction` | `[n_screen, 1]` | Azimuth of travel in rad; empty = 0 |
| `range` | `[n_screen, 1]` | Range in m, > 0 (see below); empty = Inf |

- **Screens**: people, vehicles and other objects near a terminal block some of its rays. `layout.screens` places
  them as rectangular screens (TR 38.901 clause 7.6.4.2, blockage model B), e.g. 0.3 × 1.7 m for a person or
  4.8 × 1.4 m for a vehicle (TR Table 7.6.4.2-5). The channel functions of the layout, [[attach_terminals]] with RSRP
  and [[export_rays_qrt]] apply them to each ray with [[screen_loss]].
  - **Motion**: each screen moves in a straight horizontal line from `pos` at time 0 with `speed` toward
    `direction`. A snapshot sees the screens at its time.
  - **Rays**: the screens act at the terminal end of each link, on the last segment of each ray.
  - **Range**: a screen acts only up to this distance from the terminal. A finite range saves time, at the cost of
    the loss of distant screens.
SECTION_DESC!*/

/*!MD
# LAYOUT_CSV_READ
Read a layout from its Tx, Rx and screens CSV files

- Reads the Tx file, the Rx file and optionally the screens file of a layout in the
  [Layout CSV format](formats.html#layout_csv) and generates the antennas of the nodes from their antenna columns.
- Unknown columns of the node files are kept and their names returned, so that a typo in a column name shows.

## Usage:
```
[ layout, extra_tx, extra_rx ] = quadriga_lib.layout_csv_read( fn_tx, fn_rx, fn_screens, ...
    center_freq, flags );
```

## Inputs:
- **`fn_tx`**, **`fn_rx`** — Tx and Rx CSV files; `''` = no Tx nodes or no Rx nodes
- **`fn_screens`** — Screens CSV file (`screens` in [[layout]]); `''` = no screens; default: `''`
- **`center_freq`** — Center frequencies in Hz, ascending; `[]` = from the files; default: `[]`; `[n_freq]`
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'noeval'`: do not generate the antennas; the nodes use the generic antenna until [[eval_antennas]] is called
    (see Evaluation in [[layout]])

## Outputs:
- **`layout`** — The layout, with angles in rad, see [[layout]]
- **`extra_tx`**, **`extra_rx`** — Names of the unknown columns of the Tx and Rx file; cell array of strings;
  `[n_extra, 1]`

## Notes:
- **Errors** name the file, the line and the column (see [Reading](formats.html#layout-csv-reading)).
- **Memory**: large arrays on the default 1° grid need much memory; give a `res` column or read with `'noeval'` (see
  [Antennas](formats.html#layout-csv-antennas)).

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
