// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python_types.hpp"

/*!SECTION
Network layouts and mobility
SECTION!*/

/*!SECTION_DESC
A **layout** describes a radio network for channel simulation: the transmitters (Tx) and receivers (Rx), where they are
and how they move, which antenna each one has and which scenario family or scenario applies. The functions of this
section create layouts, store them in files, move the nodes along tracks and compute the channels of all Tx-Rx pairs.

A layout ([[layout]]) contains:

- The **Tx nodes** in `layout["tx"]` (base stations, access points) and the **Rx nodes** in `layout["rx"]` (user
  terminals, stations), each a dict of flat arrays. A node has a name, a sector number, an antenna and one or more
  rows: positions with orientation, scenario family or scenario, and indoor state
- The **antennas** of the nodes and the center frequencies `layout["center_freq"]`
- The **link states** `layout["links"]` of one realization ([[init_link_states]]): LOS and indoor state, scenario and seeds of each Tx-Rx
  pair

**In Python:**

- The functions are in the submodule `quadriga_lib.layout`, e.g. `quadriga_lib.layout.generate_layout`;
  `layout_csv_read` and `layout_csv_write` are `layout.csv_read` and `layout.csv_write`. [[crossfade_segments]] is in
  `quadriga_lib.channel`

**Terms**:

| Term | Meaning |
| --- | --- |
| Node | One transmitter (Tx node, `layout["tx"]`) or receiver (Rx node, `layout["rx"]`), identified by `name` and `sector`, with one antenna and one track. |
| Site | The Tx nodes of one name, e.g. the three sectors of a base station. They share their position and `scenario` value. |
| Terminal | The Rx nodes of one name, e.g. the antenna panels of one device. They share their positions. |
| Row | One position and orientation of a node, with the values that apply from there on (speed, `scenario`, indoor state). |
| Point drop, track | A point drop is a node with one row: it stays, or moves along its direction with its speed. A track is a node with several rows: it moves along them. |
| Snapshot | One sample of the channel in time ([Channel data and processing](python_api.html#sec-channel-data-and-processing)). Without snapshot times, each row is one snapshot. |
| Segment | A segment of the ray data as in [Geometry-based stochastic model](python_api.html#sec-geometry-based-stochastic-model). In a layout, a new segment starts at each row whose `scenario` value or indoor state differs from the row before. Longer segments must be split by the user (see [[get_channels_from_rays]]). |
| Propagation link | One site, one terminal and one segment, with its own LOS and indoor state, LSPs and rays. |
| Channel link | One Tx node and one Rx node. It applies their antennas to the rays of its propagation link, which the sectors of a site share. |
| Scenario, family | A scenario is one conf file (e.g. `UMa_NLOS`), as in [Geometry-based stochastic model](python_api.html#sec-geometry-based-stochastic-model). A scenario family (e.g. `UMa`) holds the scenarios of one environment for the LOS and indoor states. The `scenario` value of a row is a family, which draws the states of each link, or a scenario, which fixes them. |
| Wrap-around | Copies (images) of the sites, displaced by `layout["wrap"]`, so that a cluster of cells tiles the plane, see [[layout]]. |
| Screen | A rectangle on the map that stands for a blocker, such as a person or a vehicle, and attenuates the rays of nearby terminals (TR 38.901 blockage model B), see `screens` in [[layout]]. |

**Workflow** (for the channels of a TR 38.901 scenario family in one call, see [[channel.tr38901]]):

1. Create a layout: [[generate_layout]] from a preset of 3GPP TR 38.901, ITU-R M.2412 or 3GPP TR 37.885, or
   [[layout.csv_read]] from two CSV files; [[drop_terminals]] drops new UTs into the cells of the Tx nodes
2. Set the frequencies `layout["center_freq"]` (or give them to [[generate_layout]]) and the antennas
   ([[set_antenna]], [[set_antenna_array]]); [[eval_antennas]] generates the antennas for new frequencies
3. Optionally, move the nodes: [[generate_track]] creates tracks, [[set_orientation]] turns the antennas along the
   motion, [[sample_track]] gives the positions at given times; [[set_grip]] gives handheld UTs the grips of TR 38.901
   (antenna and orientation) and comes after the first two, which reset tilt and bank
4. Compute the channels with [[get_channels_layout]]
5. Store the layout with [[layout.csv_write]]

For more control, step 4 runs in **three stages**, which the functions of this section refer to:

1. **Stage 1**, [[init_link_states]]: draws the link states (LOS and indoor state, scenario, seeds).
2. **Stage 2**, [[generate_rays]]: draws the rays of the
   [geometry-based stochastic model](python_api.html#sec-geometry-based-stochastic-model) (GBSM).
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

- **Angles**: Radians in the dicts, degrees in the CSV files.
- **Indices**: 0-based, except `i_antenna`, the antenna of a node, where 0 is the generic antenna and 1 the first
  antenna of the layout.
- **Random values**: They follow from the seeds and the positions, not from the order of evaluation, the batches or the
  number of threads.
- **File format**: Described in [Layout CSV files](formats.html#layout_csv).
SECTION_DESC!*/

/*!SECTION_DESC
# layout
Layout dict

- A layout holds the Tx nodes `layout["tx"]` and the Rx nodes `layout["rx"]`, the antennas they use, the simulation
  frequencies and the link states `layout["links"]` of one realization. The
  [section description](python_api.html#sec-network-layouts-and-mobility) describes the model.
- [[generate_layout]] and [[layout.csv_read]] create layouts, [[layout.csv_write]] stores them.
- A dict with the member names of the C++ class `layout`; `tx`, `rx`, `links` and `screens` are dicts. `antenna` is a
  list with one entry per antenna, each a list of arrayant dicts, one per band (the 4D multi-frequency form of
  [[arrayant]] cannot hold per-band geometry).

**Keys of `layout`:**

| Key | Shape | Description |
| --- | --- | --- |
| `name` | str | Name of the layout; not stored in the CSV files |
| `tx`, `rx` | dict | Tx nodes (BS, AP) and Rx nodes (UT, STA), keys below |
| `links` | dict | Link states of the current realization, keys below; `{}` = none |
| `seed` | int | Seed of the layout, -1 = not set |
| `center_freq` | `(n_freq,)` | Center frequencies (bands) in Hz, strictly ascending |
| `antenna` | list `[n_antenna]` of lists | Evaluated arrays ([[arrayant]]), one for all bands or one per band; empty = not evaluated |
| `antenna_cols` | list of str | Names of the antenna columns of the lines in `antenna_args` |
| `antenna_args` | list `[n_antenna]` of lists of str | Antenna descriptions, one line for all bands or one per band (see below) |
| `wrap` | `(2, 1)` or `(2, 2)` | Lattice vectors of the wrap-around in m, one per column (see below); empty = none |
| `pairing` | int64, `(2, n_pair)` | Site index and terminal index of the linked pairs, 0-based; empty = all pairs |
| `screens` | dict | Blockage screens near the terminals, keys below; `{}` = none |

- **Inputs**: a key that is missing or None counts as empty. Unknown keys raise `ValueError` unless `strict` is `False`
  (argument of the call or key of the dict; see [General usage notes](python_api.html#sec-general-usage-notes)); each
  nested dict has its own `strict`.
- **Antenna descriptions**: a line of `antenna_args` holds the antenna columns of the
  [Layout CSV files](formats.html#layout-csv-antennas). Nodes with equal lines share one antenna; an empty line is an
  array without description ([[set_antenna_array]]).
- **Evaluation**: [[eval_antennas]] generates each antenna at the frequency of each band. Until then, its nodes use the
  generic antenna; `ula` and `3GPP` arrays and antennas with a `grip` must be evaluated before the channels are
  computed.
- **Wrap-around**: a cluster of a few rings of sites lacks the interferers at its edge that a large network has. With
  `wrap`, the cluster repeats along the lattice vectors, and each link uses the copy (image) of its site nearest to
  the first position of the terminal, for the whole track (TR 38.901 Table 7.8-1). Two vectors must form a reduced
  basis, $0 \le a_1 \cdot a_2 \le \min(\lvert a_1 \rvert^2, \lvert a_2 \rvert^2) / 2$; one vector repeats the cluster
  along one direction, e.g. along a road.

**Keys of the node dicts `layout["tx"]` and `layout["rx"]`:**

Per-node keys have one entry per node, per-row keys one per row. The keys are the columns of the
[Layout CSV files](formats.html#layout-csv-columns), with angles in rad. Optional keys may be empty, with the meaning
given below.

| Key | Shape | Description |
| --- | --- | --- |
| `name` | list of str `[n_node]` | Site or terminal name, without comma, semicolon, quote and line break, no blank at the start or end |
| `sector` | uint32, `(n_node,)` | Sector number; (`name`, `sector`) is unique |
| `i_antenna` | uint32, `(n_node,)` | Antenna: 1-based index into the antenna lists of the layout, 0 = generic antenna |
| `offset` | int64, `(n_node,)` | First row of each node, 0-based |
| `pos` | `(3, n_row)` | Positions in m |
| `orientation` | `(3, n_row)` | Bank, tilt, heading in rad |
| `direction` | `(2, n_row)` | Azimuth, elevation of travel in rad; NaN azimuth = along the orientation; NaN on all rows of a track; empty = all NaN |
| `speed` | `(n_row,)` | Speed in m/s from this row on; empty = 0 |
| `time` | `(n_row,)` | Time in s; NaN on all rows of a node = not given; empty = none |
| `scenario` | list of str `[n_row]` | Scenario family or conf name, `""` = none; empty = none |
| `indoor` | int32, `(n_row,)` | -1 = draw, 0 outdoor, 1 building, 2 car, 3 residential building; empty = all -1 |
| `floor` | int32, `(n_row,)` | Floor number from 1, -1 = from the height z (3 m per floor); empty = all -1 |
| `d2d_in` | `(n_row,)` | Indoor 2D distance in m, NaN = draw; empty = all NaN |
| `clutter` | `(3, n_node)` | `d_clutter`, `r_clutter` and `h_clutter`, NaN = model default; empty = all NaN |
| `scenpar_override` | dict of `(n_node,)` | Overrides of scenario parameters by key, NaN = none; `NumClusters` may be below the `NumClusters_min` of the conf |
| `seed` | int64, `(n_node,)` | Seed of the site, -1 = derived from the seed of the layout; empty = all -1 |
| `relative` | uint32, `(n_node,)` | 1 = orientation relative to the direction of motion; empty = all 0 |
| `cell` | uint32, `(n_node,)` | Tx nodes only: 0 = the site has no drop cells of its own ([[drop_terminals]]); empty = all 1 |
| `extra_names` | list of str `[n_extra]` | Names of unknown CSV columns |
| `extra` | list `[n_extra]` of lists `[n_row]` of str | Their cells as text |

**Keys of `layout["links"]`:**

The link states hold, for each propagation link (one site, one terminal, one segment), the LOS and indoor state, the
scenario and the seeds. [[init_link_states]] writes them, and the later stages regenerate the large-scale parameters
and rays from them. They are part of the layout but are not stored in the CSV files.

| Key | Shape | Description |
| --- | --- | --- |
| `i_tx`, `i_rx`, `i_segment` | uint32, `(n_link,)` | Site, terminal and segment of each link, 0-based |
| `image` | uint32, `(n_link,)` | Index of the wrap image of the site; 0 = the real site |
| `i_conf` | uint32, `(n_link,)` | Index into `conf_names`, 0-based |
| `conf_names` | list of str | Names of the conf files in use |
| `los` | uint32, `(n_link,)` | 1 = line of sight; a terminal in a building uses the `*_LOS_O2I` conf, which has no LOS ray |
| `indoor` | int32, `(n_link,)` | Indoor state at the start of the segment, as in the node dicts |
| `floor_id` | uint32, `(n_link,)` | Floor of the Rx node minus 1 (0 = ground floor and outdoors), as in [[gbsm.draw]] |
| `d2d_in` | `(n_link,)` | Indoor 2D distance in m |
| `o2i_rnd` | `(n_terminal, 4)` | Random inputs of [[o2i_loss]] |
| `o2i_model` | uint32, `(n_terminal,)` | Building O2I model, 0-based index into the list of the family |
| `gbsm_seed` | int64, `(n_link,)` | Seed of the random phases ([[gbsm.init]]) |
| `seed` | int | Master seed of all random values; -1 = not set |
| `method`, `sos_preset` | str | Method and SOS preset in use; an empty `method` means that the links are not filled |
| `anchor_freq`, `bandwidth` | float | Input `anchor` of [[init_link_states]], in Hz |
| `n_ray_max` | int | Input `anchor` of [[init_link_states]] |
| `polvar`, `sns`, `nearfield`, `selfblock` | bool | Flags of [[init_link_states]] |
| `blockage` | `(8,)` or empty | Input `blockage` of [[init_link_states]]; empty = no blockers |
| `conf_files` | list of str | Paths of the conf files; empty = not resolved |
| `layout_hash` | int | Hash of the layout keys that determine the links (see below) |

- **Layout hash**: the later stages raise an error when the positions, names, frequencies, scenarios, indoor values or
  wrap vectors of the layout no longer match the links; `layout["links"] = {}` discards the links. Orientations,
  antennas and `pairing` may change without new links.
- **Forced states**: editing `los` or `indoor` before [[generate_rays]] forces that state; the conf and its seed
  follow from it, while `floor_id` and `d2d_in` keep the drawn values.
- **Restoring**: the links keep the master seed they were drawn with, so a saved copy of `layout["links"]` restores a
  realization.

**Keys of `layout["screens"]`:**

People, vehicles and other objects near a terminal block some of its rays. `layout["screens"]` places them as
rectangular screens (TR 38.901 clause 7.6.4.2, blockage model B), e.g. 0.3 × 1.7 m for a person or 4.8 × 1.4 m for a
vehicle (TR Table 7.6.4.2-5). The channel functions of the layout, [[attach_terminals]] with RSRP and
[[export_rays_qrt]] apply them to each ray with [[screen_loss]].

| Key | Shape | Description |
| --- | --- | --- |
| `pos` | `(3, n_screen)` | Centers at time 0 in m |
| `size` | `(2, n_screen)` | Width, height in m, > 0 |
| `speed` | `(n_screen,)` | Speed in m/s, >= 0; empty = 0 |
| `direction` | `(n_screen,)` | Azimuth of travel in rad; empty = 0 |
| `range` | `(n_screen,)` | Range in m, > 0 (see below); empty = Inf |

- **Motion**: each screen moves in a straight horizontal line from `pos` at time 0 with `speed` toward `direction`. A
  snapshot sees the screens at its time.
- **Rays**: the screens act at the terminal end of each link, on the last segment of each ray.
- **Range**: a screen acts only up to this distance from the terminal. A finite range saves time, at the cost of the
  loss of distant screens.
SECTION_DESC!*/

/*!MD
# layout.csv_read
Read a layout from its Tx, Rx and screens CSV files

- Reads the Tx file, the Rx file and optionally the screens file of a layout in the
  [Layout CSV format](formats.html#layout_csv) and generates the antennas of the nodes from their antenna columns.
- Unknown columns of the node files are kept and their names returned, so that a typo in a column name shows.

## Usage:
```
layout, extra_tx, extra_rx = quadriga_lib.layout.csv_read( fn_tx, fn_rx, fn_screens, *, center_freq, flags )
```

## Inputs:
- **`fn_tx`**, **`fn_rx`** — Tx and Rx CSV files, str or path-like; `""` = no Tx nodes or no Rx nodes
- **`fn_screens`** — Screens CSV file (`screens` in [[layout]]), str or path-like; `""` = no screens; default: `""`
- **`center_freq`** — Center frequencies in Hz, ascending; `None` = from the files; `(n_freq,)`; default: None
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  none
  - `"noeval"`: do not generate the antennas; the nodes use the generic antenna until [[eval_antennas]] is called
    (see Evaluation in [[layout]])

## Outputs:
- **`layout`** — The layout, with angles in rad, see [[layout]]
- **`extra_tx`**, **`extra_rx`** — Names of the unknown columns of the Tx and Rx file; list of str

## Notes:
- **Errors** name the file, the line and the column (see [Reading](formats.html#layout-csv-reading)).
- **Memory**: large arrays on the default 1° grid need much memory; give a `res` column or read with `"noeval"` (see
  [Antennas](formats.html#layout-csv-antennas)).

## See also:
- [[layout.csv_write]] (stores a layout)
- [[generate_antenna]] (the antenna types and arguments of the antenna columns)
MD!*/
py::tuple layout_csv_read(const py::handle &fn_tx,
                          const py::handle &fn_rx,
                          const py::handle &fn_screens,
                          py::handle center_freq,
                          py::handle flags)
{
    const std::string fn_tx_s = qd_python_path(fn_tx, "fn_tx");
    const std::string fn_rx_s = qd_python_path(fn_rx, "fn_rx");
    const std::string fn_screens_s = qd_python_path(fn_screens, "fn_screens");
    const auto center_freq_a = qd_python_numpy2arma_Col<double>(center_freq, true);
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");

    std::vector<std::string> extra_tx, extra_rx;
    const auto lay = quadriga_lib::layout_csv_read(fn_tx_s, fn_rx_s, fn_screens_s, center_freq_a, flags_l, &extra_tx, &extra_rx);
    return py::make_tuple(qd_python_layout2dict(lay), qd_python_copy2list(extra_tx), qd_python_copy2list(extra_rx));
}

/*!MD
# layout.csv_write
Write a layout to its Tx, Rx and screens CSV files

- Writes the Tx nodes, the Rx nodes and the screens of a layout to CSV files in the
  [Layout CSV format](formats.html#layout_csv). Antennas without a description, e.g. measured arrays, go to QDANT
  files next to the CSV file.
- Reading the files back with [[layout.csv_read]] gives the same layout, except for the name and the link states,
  which are not stored, and for numbers, which are stored in single precision.
- All files are replaced together; a failed call leaves the existing files unchanged.

## Usage:
```
quadriga_lib.layout.csv_write( layout, fn_tx, fn_rx, fn_screens, *, flags, strict )
```

## Inputs:
- **`layout`** — Layout, see [[layout]]
- **`fn_tx`**, **`fn_rx`** — Tx and Rx CSV files, str or path-like; `""` = not written
- **`fn_screens`** — Screens CSV file (`screens` in [[layout]]), str or path-like; `""` = not written; default: `""`
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  none
  - `"full"`: write every cell; without it, cells that the reader fills in are left empty
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

## Notes:
- **QDANT files** are named `<stem>_<k>.qdant`; old files of this pattern next to the CSV file that the new files do
  not use are deleted. An antenna set from a QDANT file is written as a reference to that file. The rules of the
  writer are in [Writing](formats.html#layout-csv-writing).

## See also:
- [[layout.csv_read]] (reads a layout)
MD!*/
void layout_csv_write(const py::dict &layout,
                      const py::handle &fn_tx,
                      const py::handle &fn_rx,
                      const py::handle &fn_screens,
                      py::handle flags,
                      const py::handle &strict)
{
    const std::string fn_tx_s = qd_python_path(fn_tx, "fn_tx");
    const std::string fn_rx_s = qd_python_path(fn_rx, "fn_rx");
    const std::string fn_screens_s = qd_python_path(fn_screens, "fn_screens");
    const auto lay = qd_python_dict2layout(layout, true, "layout", strict);
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");
    quadriga_lib::layout_csv_write(lay, fn_tx_s, fn_rx_s, fn_screens_s, flags_l);
}
