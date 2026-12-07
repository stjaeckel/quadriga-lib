// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python_types.hpp"

/*!SECTION
Network layouts and mobility
SECTION!*/

/*!SECTION_DESC
A **layout** describes a radio network for channel simulation: the transmitters (Tx) and receivers (Rx), where they are
and how they move, which antenna each one has and which scenario applies. The functions of this section create layouts,
store them in files, move the nodes along tracks and compute the channels of all Tx-Rx pairs.

**What a layout holds** (keys in [[layout]]):

- The **Tx nodes** in `layout["tx"]` (base stations, access points) and the **Rx nodes** in `layout["rx"]` (user
  terminals, stations), each a dict of flat arrays. A node has a name, a sector number, an antenna and one or more rows:
  positions with orientation, scenario and indoor state
- The **antennas** of the nodes and the simulation frequencies `layout["center_freq"]`
- The **link states** `layout["links"]` of one realisation: LOS and indoor state, scenario and seeds of each Tx-Rx pair
  ([[init_link_states]])

**In Python:**

- The functions are in the submodule `quadriga_lib.layout`, e.g. `quadriga_lib.layout.generate_layout`;
  `layout_csv_read` and `layout_csv_write` are `layout.csv_read` and `layout.csv_write`. [[crossfade_segments]] is in
  `quadriga_lib.channel`

**Typical workflow** (for the channels of a TR 38.901 scenario in one call, see [[channel.tr38901]]):

1. Create a layout: [[generate_layout]] from a preset of 3GPP TR 38.901, ITU-R M.2412 or 3GPP TR 37.885, or
   [[layout.csv_read]] from two CSV files; [[drop_terminals]] drops new UTs into the cells of the Tx nodes
2. Set the frequencies `layout["center_freq"]` (or give them to [[generate_layout]]) and the antennas ([[set_antenna]],
   [[set_antenna_array]]); [[eval_antennas]] generates the antennas that are not evaluated yet, or all of them for new
   frequencies
3. Optionally, move the nodes: [[generate_track]] creates tracks, [[set_orientation]] turns the antennas along the
   motion, [[sample_track]] gives the positions at given times; [[set_grip]] gives handheld UTs the grips of TR 38.901
   (antenna and orientation) and comes after the first two, which reset tilt and bank
4. Compute the channels with [[get_channels_layout]]
5. Store the layout with [[layout.csv_write]]

For more control, step 4 runs in three stages: [[init_link_states]] draws the link states, [[generate_rays]] the rays of
the geometry-based stochastic model (GBSM), and [[get_channels_from_rays]] applies the antennas, the motion and the link
gain. Between the stages, link states and rays can be inspected or edited, [[attach_terminals]] selects the serving cell
of each terminal, [[export_rays_qrt]] stores the rays in a QRT file, and [[get_link_lsp]] gives the large-scale parameters
of the links.

**Antennas.** Each node has one antenna. [[set_antenna]] sets it from the arguments of [[generate_antenna]], from an
entry of a QDANT file or by the index of an antenna that the layout already has, [[set_antenna_array]] from an array; in
the CSV files, antenna columns describe it. [[eval_antennas]] generates the arrays from the descriptions. A node has one
antenna for all bands or one per band. A node without an antenna uses the generic antenna: two co-located isotropic
elements with vertical and horizontal polarization.

**Terms**:

- **Tx nodes**, **Rx nodes**: the two node tables of a layout, `layout["tx"]` and `layout["rx"]`. A function that works
  on one of them takes the node dict itself or the flag `"rx"` (set: Rx nodes; else Tx nodes)
- **Node**: one transmitter or receiver, identified by its `name` and `sector`, with one antenna and one track
- **Site**: all Tx nodes of one name, e.g. the three sectors of a base station; they share position and scenario
- **Terminal**: all Rx nodes of one name, e.g. the antenna panels of one device; they share their positions
- **Row**: one position and orientation of a node, with the values that apply from there on (speed, scenario, indoor
  state)
- **Point drop**: a node with one row; it stays where it is or, with a speed, moves along its direction
- **Track**: a node with several rows; it moves along its positions
- **Snapshot**: one sample of the channel in time; without snapshot times, each row is one snapshot
- **Segment**: a part of a track with one scenario and indoor state; a new segment starts where one of them changes
- **Propagation link**: one site, one terminal and one segment, with its own LOS and indoor state, large-scale
  parameters and rays
- **Channel link**: one Tx node and one Rx node; it applies their antennas to the rays of its propagation link, which
  the sectors of a site share
- **Band**: one of the simulation frequencies `layout["center_freq"]`
- **Scenario**: a family (e.g. `UMa`), which draws the LOS and indoor state of each link, or a conf name (e.g.
  `UMa_NLOS`), which fixes them
- **Wrap-around**: copies of the sites, displaced by the lattice vectors `layout["wrap"]`, so that a cluster of cells
  tiles the plane; each link uses the copy (*image*) nearest to the first position of the terminal, kept for the whole
  track
- **Orientation**: bank, tilt and heading of the antenna; a positive tilt points down. **Direction**: azimuth and
  elevation of the motion of a point drop

**Conventions.** Angles are in radians in the dicts and in degrees in the CSV files. Indices are 0-based, as in C++,
except `i_antenna`, the antenna of a node, where 0 is the generic antenna and 1 the first antenna of the layout. Random
values follow from the seeds and the positions, not from the order of evaluation, the batches or the number of threads.
The file format is described in [Layout CSV files](formats.html#layout_csv).
SECTION_DESC!*/

/*!SECTION_DESC
# layout
Layout dict

- A network layout: the Tx nodes `layout["tx"]` and the Rx nodes `layout["rx"]`, the antennas they use, the simulation
  frequencies and the link states `layout["links"]` of one realisation (see **What a layout holds** above)
- Created by [[generate_layout]] or [[layout.csv_read]], stored by [[layout.csv_write]]; the other functions of this
  section take it or its node dicts `tx`, `rx`, and those that change it return it
- A dict with the member names of the C++ class `layout`. `tx` and `rx` are dicts of flat arrays, one table of nodes
  each: per-node keys have one entry per node, per-row keys one per row; the keys are the columns of the
  [Layout CSV files](formats.html#layout-csv-columns)
- `links` is written by [[init_link_states]] and read by the later stages, one entry per propagation link (one site,
  one terminal, one segment); it is not stored in the CSV files; [[get_link_lsp]] gives the large-scale parameters of the
  links
- `antenna` is a list with one entry per antenna, each a list of arrayant dicts, one per band (the 4D multi-frequency
  dict of [[arrayant]] cannot hold per-band geometry)

**Keys of `layout`:**

| Key | Shape | Description |
| --- | --- | --- |
| `name` | str | Name of the layout; not stored in the CSV files |
| `tx`, `rx` | dict | Tx nodes (BS, AP) and Rx nodes (UT, STA), keys below |
| `links` | dict | Link states of the current realisation, keys below; `{}` = none |
| `seed` | int | Seed of the layout, -1 = not set |
| `center_freq` | `(n_freq,)` | Simulation frequencies (bands) in [Hz], strictly ascending |
| `antenna` | list `[n_antenna]` of lists | Evaluated arrays ([[arrayant]]), one for all bands or one per band; empty = not evaluated |
| `antenna_cols` | list of str | Names of the antenna columns of the lines in `antenna_args` |
| `antenna_args` | list `[n_antenna]` of lists of str | Antenna descriptions, one line for all bands or one per band (see [[eval_antennas]]) |
| `wrap` | `(2, 1)` or `(2, 2)` | Lattice vectors of the wrap-around in [m], one per column (see Notes); empty = none |
| `pairing` | int64, `(2, n_pair)` | Site index and terminal index of the linked pairs, 0-based; empty = all pairs |

**Keys of the node dicts `layout["tx"]` and `layout["rx"]`:**

| Key | Shape | Description |
| --- | --- | --- |
| `name` | list of str `[n_node]` | Site or terminal name, 1 to 255 bytes, without comma, semicolon, quote and line break, and without leading or trailing blank |
| `sector` | uint32, `(n_node,)` | Sector number; (`name`, `sector`) is unique |
| `i_antenna` | uint32, `(n_node,)` | Antenna: 1-based index into the antenna lists of the layout, 0 = generic antenna |
| `offset` | int64, `(n_node,)` | First row of each node, 0-based |
| `pos` | `(3, n_row)` | Positions in [m] |
| `orientation` | `(3, n_row)` | Bank, tilt, heading in [rad] |
| `direction` | `(2, n_row)` | Azimuth, elevation of travel in [rad]; NaN azimuth = along the orientation; NaN on all rows of a track; empty = all NaN |
| `speed` | `(n_row,)` | Speed in [m/s] from this row on; empty = 0 |
| `time` | `(n_row,)` | Time in [s]; NaN on all rows of a node = not given; empty = none |
| `scenario` | list of str `[n_row]` | Scenario family or conf name, `""` = none; empty = none |
| `indoor` | int32, `(n_row,)` | -1 = draw, 0 outdoor, 1 building, 2 car, 3 residential building; empty = all -1 |
| `floor` | int32, `(n_row,)` | Floor number from 1, -1 = from z in m: round((z - 1.5) / 3) + 1 (3 m floor height), at least 1; a floor above 1000 is an error in a building; empty = all -1 |
| `d2d_in` | `(n_row,)` | Indoor 2D distance in [m], NaN = draw; empty = all NaN |
| `clutter` | `(3, n_node)` | `d_clutter`, `r_clutter` and `h_clutter`, NaN = model default; empty = all NaN |
| `scenpar_override` | dict of `(n_node,)` | Overrides of scenario parameters by key, NaN = none; `NumClusters` may be below the `NumClusters_min` of the conf |
| `seed` | int64, `(n_node,)` | Seed of the site, -1 = derived from the seed of the layout; empty = all -1 |
| `relative` | uint32, `(n_node,)` | 1 = orientation relative to the direction of motion; empty = all 0 |
| `cell` | uint32, `(n_node,)` | Tx nodes only: 0 = the site has no drop cells of its own ([[drop_terminals]]); empty = all 1 |
| `extra_names` | list of str `[n_extra]` | Names of unknown CSV columns |
| `extra` | list `[n_extra]` of lists `[n_row]` of str | Their cells as text |

**Keys of `layout["links"]`:**

| Key | Shape | Description |
| --- | --- | --- |
| `i_tx`, `i_rx`, `i_segment` | uint32, `(n_link,)` | Site, terminal and segment of each link, 0-based |
| `image` | uint32, `(n_link,)` | Wrap image of the site, the nearest image of the lattice: 0 = the real site, 1-6 and the rings as in [[init_link_states]] |
| `i_conf` | uint32, `(n_link,)` | Index into `conf_names`, 0-based, from scenario, LOS and indoor state |
| `conf_names` | list of str | Resolved conf names |
| `los` | uint32, `(n_link,)` | 1 = line of sight; a terminal in a building uses the `*_LOS_O2I` conf, which has no LOS ray |
| `indoor` | int32, `(n_link,)` | Indoor state at the start of the segment, as in the node dicts |
| `floor_id` | uint32, `(n_link,)` | Floor number - 1, 0 outdoors, of the drawn state |
| `d2d_in` | `(n_link,)` | Indoor 2D distance in [m] of the drawn state |
| `o2i_rnd` | `(n_terminal, 4)` | Random inputs of [[o2i_loss]] |
| `o2i_model` | uint32, `(n_terminal,)` | Building O2I model, 0-based index into the list of the family; for every terminal of a family with O2I, also outdoors |
| `gbsm_seed` | int64, `(n_link,)` | Seed of the random phases; equal for one site, image and conf |
| `seed` | int | Master seed, the base of the random values of all stages; -1 = not set |
| `method`, `sos_preset` | str | Method and SOS preset as used; an empty `method` means not filled |
| `anchor_freq` | float | Anchor frequency of the multi-frequency model in [Hz], default 2e9 |
| `polvar` | bool | Polarization power variability, default `False` |
| `sns` | bool | Visibility regions at the Tx arrays (TR 38.901 clause 7.6.14.1.3), flag `"sns"` of [[init_link_states]], default `False` |
| `bandwidth` | float | Bandwidth in Hz for the rays per cluster of the `_LB` methods, default 0 (only the array size counts) |
| `n_ray_max` | int | Upper limit of the rays per cluster of the `_LB` methods, default 100 |
| `conf_files` | list of str | Resolved paths of the conf files; empty = not resolved |
| `layout_hash` | int | Hash of the layout members that determine the links (see [[init_link_states]]) |

- **Rows of a node**: the rows of node `i` are `offset[i]` to `offset[i + 1] - 1` (the last node to the end), so each
  node has at least one row
- **Inputs**: a key that is missing or None takes the value of an empty member. Unknown keys raise `ValueError` unless
  `strict` is `False` (argument of the call or key of the dict; see [General usage
  notes](python_api.html#sec-general-usage-notes)); each nested dict has its own `strict`
- **Wrap vectors**: two vectors form a reduced basis,
  $0 \le a_1 \cdot a_2 \le \min(\lvert a_1 \rvert^2, \lvert a_2 \rvert^2) / 2$, so that $\pm a_1$, $\pm a_2$ and
  $\pm(a_1 - a_2)$ are the shortest lattice vectors
- **Wrap-around**: a cluster of a few rings of sites is finite, so the cells at its edge lack the interferers that
  surround them in a large network. With `wrap`, the cluster is repeated periodically by the lattice vectors, and each
  link uses the copy (image) of its site nearest to the first position of the terminal, kept for the whole track, which
  the channel generation treats as a site of its own (TR 38.901 Table 7.8-1: geographical distance based wrapping;
  clause 7.5, step 1). Every terminal then has neighbours on all sides, as in the middle of a network. One vector
  repeats the cluster along one direction, e.g. along a road
- **Validity**: the functions that need a valid layout check both node dicts (sizes, `offset`, finite positions and
  orientations, names, ranges and the rules of the [columns](formats.html#layout-csv-columns)) and `links`, the values
  that the nodes of one site or terminal share ([Nodes and rows](formats.html#layout-csv-rows)), the antenna lists (a
  node with a band that is not set is reported), the frequencies, `wrap` and `pairing`
SECTION_DESC!*/

/*!MD
# layout.csv_read
Read the Tx and Rx CSV files of a layout

- Reads the Tx file and the Rx file of a layout in the [Layout CSV format](formats.html#layout_csv) and returns the
  layout, with angles in rad
- Generates the antennas of the nodes from their antenna columns with the flag `"evaluate"`, which is set by default
- Keeps unknown columns and returns their names, so that a typo in a column name is visible

## Usage:
```
layout, extra_tx, extra_rx = quadriga_lib.layout.csv_read( fn_tx, fn_rx, *, center_freq, flags )
```

## Inputs:
- **`fn_tx`**, **`fn_rx`** — Tx and Rx CSV files, str or path-like; `""` = no Tx nodes or no Rx nodes
- **`center_freq`** — Simulation frequencies in [Hz], strictly ascending and positive; `None` = from the files;
  `(n_freq,)`; default: None
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = `["evaluate"]`; a given list replaces the default list
  - `"evaluate"`: generate the antennas; without it, `antenna` stays empty, `antenna_args` and `i_antenna` are kept,
    and the nodes use the generic antenna until [[eval_antennas]] is called, except `ula` and `3GPP` arrays and
    antennas with a `grip`, which the channel functions and [[attach_terminals]] reject

## Outputs:
- **`layout`** — The layout dict, keys in [[layout]]; `name` and `links` are empty
- **`extra_tx`**, **`extra_rx`** — Names of the unknown columns of the Tx and Rx file, in file order; list of str

## Notes:
- **Errors**: a violation of the format and a layout that is not valid raise a `RuntimeError` with the file name, the
  line and the column (see [Reading](formats.html#layout-csv-reading)); with `"evaluate"`, so do a line that
  [[generate_antenna]] rejects, a QDANT file that cannot be read, and an array spaced in wavelengths or an antenna
  with a `grip` in a layout without frequencies
- **Antennas**: equal descriptions share one entry of the antenna lists, Tx nodes first; a relative `qdant_file` is
  stored as a normalised absolute path
- **Memory**: large arrays on the default 1° grid need much memory ([Antennas](formats.html#layout-csv-antennas)); give
  a `res` column or read without `"evaluate"`

## See also:
- [[layout.csv_write]] (stores a layout)
- [[eval_antennas]] (generates the antennas later)
- [[generate_antenna]] (the antenna types and arguments of the antenna columns)
MD!*/
py::tuple layout_csv_read(const py::handle &fn_tx,
                          const py::handle &fn_rx,
                          py::handle center_freq,
                          py::handle flags)
{
    const std::string fn_tx_s = qd_python_path(fn_tx, "fn_tx");
    const std::string fn_rx_s = qd_python_path(fn_rx, "fn_rx");
    const auto center_freq_a = qd_python_numpy2arma_Col<double>(center_freq, true);
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {"evaluate"}, "flags");

    std::vector<std::string> extra_tx, extra_rx;
    const auto lay = quadriga_lib::layout_csv_read(fn_tx_s, fn_rx_s, center_freq_a, flags_l, &extra_tx, &extra_rx);
    return py::make_tuple(qd_python_layout2dict(lay), qd_python_copy2list(extra_tx), qd_python_copy2list(extra_rx));
}

/*!MD
# layout.csv_write
Write a layout to the Tx and Rx CSV files

- Writes the Tx nodes to the Tx file and the Rx nodes to the Rx file in the
  [Layout CSV format](formats.html#layout_csv); reading the files back gives the same layout within the written digits
  (single precision), except for `name` and `links`, which are not stored
- Antennas without a description, e.g. a measured array set with [[set_antenna_array]], are written to QDANT files next
  to the CSV file
- A failed call leaves the existing files unchanged

## Usage:
```
quadriga_lib.layout.csv_write( fn_tx, fn_rx, layout, *, flags, strict )
```

## Inputs:
- **`fn_tx`**, **`fn_rx`** — Tx and Rx CSV files, str or path-like; `""` = not written; different files (also if the
  paths are spelled differently)
- **`layout`** — Layout dict, must be valid; keys in [[layout]]
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = `["compact"]`; a given list replaces the default list
  - `"compact"`: cells that the reader fills in are left empty; without it, every cell is written
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

## Notes:
- **Rules of the writer**: the columns written, the number format, the compact form, the names of the QDANT files and
  what cannot be written are described in [Writing](formats.html#layout-csv-writing)
- **QDANT files**: one file `<stem>_<k>.qdant` per antenna without description, with one entry per band. Files of this
  name pattern next to a written CSV file that the new files do not refer to are deleted. The arrays must be evaluated:
  a layout whose `antenna` does not hold them raises an error. An antenna set from a QDANT file ([[set_antenna]]) is
  written as a reference to its file, not exported

## See also:
- [[layout.csv_read]] (reads a layout)
MD!*/
void layout_csv_write(const py::handle &fn_tx,
                      const py::handle &fn_rx,
                      const py::dict &layout,
                      py::handle flags,
                      const py::handle &strict)
{
    const std::string fn_tx_s = qd_python_path(fn_tx, "fn_tx");
    const std::string fn_rx_s = qd_python_path(fn_rx, "fn_rx");
    const auto lay = qd_python_dict2layout(layout, true, "layout", strict);
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {"compact"}, "flags");
    quadriga_lib::layout_csv_write(fn_tx_s, fn_rx_s, lay, flags_l);
}
