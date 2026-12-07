// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python_types.hpp"

/*!SECTION
Network layouts and mobility
SECTION!*/

/*!MD
# set_antenna
Set the antenna of layout nodes from the arguments of generate_antenna, a QDANT file, or by index

- Sets the antenna of Tx nodes or Rx nodes from the arguments of [[generate_antenna]] or from an entry of a QDANT file,
  or, with a numeric `type`, to antennas that the layout already has, by their index; [[set_antenna_array]] sets it from
  an array, e.g. a measured pattern read with [[qdant_read]]
- Without `center_freq`, the antenna applies to all bands; with `center_freq`, it is the antenna of that band
- Stores an antenna description, which [[layout.csv_write]] writes as antenna columns (a QDANT file as a reference,
  without a copy)

## Usage:
```
layout_out = quadriga_lib.layout.set_antenna( layout_in, type, args, *, flags, i_node, center_freq, \
    strict )
```

## Inputs:
- **`layout_in`** — Layout dict, keys in [[layout]]; its antenna lists must fit its nodes and frequencies
- **`type`** — Antenna type of [[generate_antenna]], str, e.g. `"3GPP"`, `"dipole"`; a QDANT file, str or path-like,
  i.e. a name ending in `.qdant` (any case), absolute or relative to the current folder; `"none"` (no antenna, for all
  bands, without `args`); or antenna entries of the layout, int or `(n,)`, 1-based as `i_antenna` of the nodes, 0 =
  generic antenna, one value for all chosen nodes or one per node in the order of `i_node`, an empty list = 0 (then
  `args` must be None)
- **`args`** — Dict with the arguments of [[generate_antenna]] as keys, with the meaning given there: `res`,
  `center_freq`, `element`, `panel`, `spacing`, `pol`, `ports`, `steer`, `device_size`, `locations`, `grip` as
  numbers, vectors or matrices in the shapes given there (`steer`: one matrix for all panels), `apply_weights` as
  bool or 0 or 1; a key that the type does not use raises an error; `pattern` is not available (an array built with it
  is set with [[set_antenna_array]]); the key `center_freq` is the same as the argument; e.g.
  `{"panel": [4, 4, 1, 2], "pol": 3}`. For a QDANT file only `id`, the 1-based entry of the file (default 1). Default:
  None (none)
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = `["evaluate"]` with an antenna type or a QDANT file, none with antenna entries; a given list replaces the
  default list
  - `"rx"`: set the antenna of Rx nodes (`layout_in["rx"]`); without it, of Tx nodes (`layout_in["tx"]`)
  - `"evaluate"` (not with antenna entries): generate all antennas of the layout that are not evaluated yet; without it,
    the nodes of new antennas use the generic antenna until [[eval_antennas]] is called, except `ula` and `3GPP` arrays
    and antennas with a `grip`, which the channel functions and [[attach_terminals]] reject
- **`i_node`** — Indices of the Tx nodes or Rx nodes chosen by the flag `"rx"`, 0-based; int or `(n,)`; `None`: all of
  them; default: `None`
- **`center_freq`** — Band in [Hz], positive; NaN: one antenna for all bands; with antenna entries, a band of the
  layout, which the nodes take from the given entries; default: NaN
- **`strict`** — `True` / `False`: reject / ignore unknown keys of `layout_in`; `None`: the key `strict` of each dict
  decides (missing: reject); default: `None`

## Outputs:
- **`layout_out`** — The layout with the new antenna lists and `i_antenna`

## Example:
```
import quadriga_lib as qd
layout, _, _ = qd.layout.csv_read( "tx.csv", "rx.csv" )
layout = qd.layout.set_antenna( layout, "3GPP", {"panel": [4, 4, 1, 2], "pol": 3}, center_freq=3.5e9 )
layout = qd.layout.set_antenna( layout, "measured/handset.qdant", {"id": 2}, flags=["rx", "evaluate"] )
layout = qd.layout.set_antenna( layout, 2, flags="rx", i_node=[0, 1] )
```

## Notes:
- **Bands**: with `center_freq`, only that band of the antenna of the nodes is set. A frequency that is not in
  `layout["center_freq"]` is added; the other bands of the nodes keep their antenna (nodes on the generic antenna keep
  it as an `xpol` line), and nodes that shared the old entry keep it. Until all bands of a node are set, the layout is
  not valid, and the functions that check it name the node
- **Bands set one by one**: such a node keeps one line per band, also when the lines are equal, so a band added later is
  reported as not set for it. In a layout with one band, the line of a node set for that band also covers bands added
  later
- **Antenna lists**: after the call, equal descriptions share one entry, entries are numbered in order of first use (Tx
  nodes first), and entries that no node uses are removed, so `i_antenna` of other nodes can change
- **Deferred evaluation**: an array spaced in wavelengths (`ula`, `3GPP` with several element positions) or an antenna
  with a `grip` in a layout without frequencies is generated only when a frequency is set; until then, the channel
  functions and [[attach_terminals]] reject its nodes. An antenna with a `grip` has one array per band, also when its
  elements are co-located
- **QDANT file**: stored as a normalised absolute path; [[layout.csv_write]] writes it relative to the CSV file. The
  array is used as stored, not rescaled to the frequency of a band. A missing or unreadable file raises a
  `RuntimeError`; without evaluation, an entry that the file does not have raises an error when the antennas are
  evaluated
- **Index form**: with `center_freq`, that band of the antenna of each node becomes the band of its entry, copied as in
  the other forms; the generic antenna (0) applies to all bands only. A node listed twice in `i_node` with different
  entries raises an error. The C++ index form is an overload of `set_antenna`; here the type of `type` selects it
- **`layout_in` / `layout_out`**: the C++ in/out argument `layout` is split, so that the input stays unchanged
- **Grips** (TR 38.901 clause 7.6.14.2): [[set_grip]] draws them for the terminals of a layout and sets their
  orientations; `grip` in `args` gives the chosen nodes one grip

## See also:
- [[generate_antenna]] (the meaning of the arguments)
- [[set_grip]] (draws UT grips)
- [[qdant_read]] (reads the entries of a QDANT file)
- [[eval_antennas]] (generates antennas that are not evaluated yet)
- [[layout.csv_write]] (writes the lines and exports the arrays)
- [[set_antenna_array]] (sets an evaluated array)
MD!*/
py::dict set_antenna(const py::dict &layout_in,
                     py::handle type,
                     py::handle args,
                     py::handle flags,
                     py::handle i_node,
                     double center_freq,
                     const py::handle &strict)
{
    auto lay = qd_python_dict2layout(layout_in, false, "layout_in", strict);
    const auto i_node_a = qd_python_numpy2arma_Col<arma::uword>(i_node, true, false, "i_node");

    std::string type_s; // An antenna type or a QDANT file; anything else: the index form
    if (qd_python_try_path(type, type_s))
        quadriga_lib::set_antenna(lay, type_s, qd_pl_args(args, "args"), qd_python_flags(flags, {"evaluate"}, "flags"), i_node_a,
                                  center_freq);
    else
    {
        if (!args.is_none())
            throw std::invalid_argument("Input 'args' must be None for antenna entries.");
        const py::array arr = py::array::ensure(type);
        if (py::isinstance<py::bool_>(type) || (arr && arr.dtype().kind() == 'b'))
            throw std::invalid_argument("Input 'type' must be an antenna type, a QDANT file or antenna entries, not bool.");
        const auto i_antenna = qd_python_numpy2arma_Col<arma::uword>(type, true, false, "type"); // 1-based, 0 = generic antenna
        quadriga_lib::set_antenna(lay, quadriga_lib::uint_list(i_antenna), qd_python_flags(flags, {}, "flags"), i_node_a, center_freq);
    }
    return qd_python_layout2dict(lay);
}

/*!MD
# set_grip
Draw a grip for each terminal of a layout and set its 3GPP-UT antenna and orientation

- Draws one of the grips of TR 38.901 clause 7.6.14.2 for each terminal (the Rx nodes of one name): none, one hand,
  dual hand, or head and one hand. The antenna of its nodes becomes a `3GPP-UT` handheld with the loss of that grip
  ([[generate_antenna]]), and optionally its tilt and bank become those that the TR assumes for the grip
- One antenna line for all bands: all bands of a terminal have the same grip, each band the losses of its frequency

## Usage:
```
layout_out, grip = quadriga_lib.layout.set_grip( layout_in, args, *, i_node, share, flags, seed, strict )
```

## Inputs:
- **`layout_in`** — Layout dict, keys in [[layout]]
- **`args`** — Dict with the arguments of the `3GPP-UT` antenna, as in [[set_antenna]], e.g.
  `{"locations": [1, 7, 3, 5]}`; without `grip` and `center_freq`; default: `None`
- **`i_node`** — Rx node indices, 0-based, int or `(n,)`; all nodes with the name of a given node are set;
  `None`: all; default: `None`
- **`share`** — Weights of no grip, one hand, dual hand, and head and one hand, `(4,)`, >= 0 with a positive sum,
  normalised; `None`: 0.1, 0.522, 0.261, 0.117 (Table 7.6.14.2-1: 90 % with a grip, of these 58 %, 29 %, 13 %);
  e.g. `[0, 0, 1, 0]` gives all terminals the dual-hand grip; default: `None`
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = `["orientation"]`; a given list replaces the default list
  - `"orientation"`: tilt and bank of the grip on all rows of the nodes, heading kept; without it, the orientations
    stay unchanged
- **`seed`** — Seed >= 0; -1 = `layout_in["seed"]` if it is set, else the system random device; default: -1
- **`strict`** — `True` / `False`: reject / ignore unknown keys of `layout_in`; `None`: the key `strict` of each dict
  decides (missing: reject); default: `None`

## Outputs:
- **`layout_out`** — The layout with the new antennas and orientations
- **`grip`** — Grip of each Rx node, 0 = none, 1 = one hand, 2 = dual hand, 3 = head and one hand, `(n_rx_node,)`; nodes
  that the call does not set report the grip of their antenna line (of the first band), 0 if it has none

## Example:
```
import quadriga_lib as qd
layout = qd.layout.generate_layout( "38.901_UMi", 10, [7e9], seed=1 )   # UT side non-stationarity, Table 7.8-6C
layout, grip = qd.layout.set_grip( layout, {"locations": [1, 7, 3, 5]} )
```

## Notes:
- **Orientation**: tilt (β) and bank (γ) of TR 38.901 clause 7.3 and Table 7.8-6C, which assume them for the
  calibration; the heading stays, e.g. the uniform heading of [[generate_layout]]. On a node with `relative = 1`, they
  are relative to the direction of motion

| Grip | Tilt | Bank |
| ---- | ---- | ---- |
| 0, none | 45° | 0° |
| 1, one hand | 45° | 0° |
| 2, dual hand | 0° | 45° |
| 3, head and one hand | 90° | 0° |

- **Draws**: one uniform draw per terminal from a stream of its own, seeded with the seed and the terminal name, so a
  terminal keeps its grip when others are added or left out. The grip stays the same along a track
- **Bands**: grips 1 to 3 need frequencies in the bands of TR Table 7.6.14.2-2 ([[generate_antenna]]); other bands
  raise an error (the message names the input `grip` of generate_antenna); grip 0 has no loss and works at any frequency. In a layout
  without frequencies, the antennas are generated when a frequency is set
- **Device**: the losses belong to the handheld of clause 7.3 (15 cm × 7 cm); another `device_size` keeps the losses of
  each location
- Replaces the antennas of the chosen terminals. Antennas and orientations are not part of the link states: call it
  before [[attach_terminals]] with rule `"rsrp"` and before the channel stage; existing links stay valid
- **Order**: [[generate_track]] and [[set_orientation]] reset tilt and bank, so call set_grip after them; like
  [[set_antenna]], it also generates the other antennas of the layout that are not evaluated yet
- **`layout_in` / `layout_out`**: the C++ in/out argument `layout` is split, so that the input stays unchanged

## See also:
- [[generate_antenna]] (the grip losses)
- [[set_antenna]] (sets one antenna, also with a fixed grip)
- [[set_orientation]] (orientation from the motion)
MD!*/
py::tuple set_grip(const py::dict &layout_in,
                   py::handle args,
                   py::handle i_node,
                   py::handle share,
                   py::handle flags,
                   long long seed,
                   const py::handle &strict)
{
    auto lay = qd_python_dict2layout(layout_in, false, "layout_in", strict);
    const auto i_node_a = qd_python_numpy2arma_Col<arma::uword>(i_node, true, false, "i_node");
    const auto share_a = qd_python_numpy2arma_Col<double>(share, true, false, "share");
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {"orientation"}, "flags");
    const arma::uvec grip = quadriga_lib::set_grip(lay, qd_pl_args(args, "args"), i_node_a, share_a, flags_l, (arma::sword)seed);
    return py::make_tuple(qd_python_layout2dict(lay), qd_python_copy2numpy<arma::uword, py::ssize_t>(&grip));
}

/*!MD
# set_antenna_array
Set the antenna of layout nodes from an evaluated array

- Sets the antenna of Tx nodes or Rx nodes to an array, e.g. a measured pattern read with [[qdant_read]]
- Without `center_freq`, the array applies to all bands; with `center_freq`, it is the antenna of that band
- Stores the array without description, which [[layout.csv_write]] exports to a QDANT file

## Usage:
```
layout_out = quadriga_lib.layout.set_antenna_array( layout_in, array, *, flags, i_node, center_freq, \
    strict )
```

## Inputs:
- **`layout_in`** — Layout dict, keys in [[layout]]; its antenna lists must fit its nodes and frequencies
- **`array`** — Valid single-frequency array, dict, keys in [[arrayant]]
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = none
  - `"rx"`: set the antenna of Rx nodes (`layout_in["rx"]`); without it, of Tx nodes (`layout_in["tx"]`)
- **`i_node`** — Indices of the Tx nodes or Rx nodes chosen by the flag `"rx"`, 0-based; int or `(n,)`; `None`: all of
  them; default: `None`
- **`center_freq`** — Band in [Hz], positive; NaN: one antenna for all bands; default: NaN
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

## Outputs:
- **`layout_out`** — The layout with the new antenna lists and `i_antenna`

## Example:
```
import quadriga_lib as qd
layout, _, _ = qd.layout.csv_read( "tx.csv", "rx.csv" )
array, _ = qd.arrayant.qdant_read( "handset.qdant" )
layout = qd.layout.set_antenna_array( layout, array, flags="rx" )
```

## Notes:
- **Bands and antenna lists**: the rules of [[set_antenna]] apply
- **Name**: this is the second form of the C++ function `set_antenna`, which takes an array; it has a name of its own
  because Python does not overload by type
- **`layout_in` / `layout_out`**: the C++ in/out argument `layout` is split, so that the input stays unchanged

## See also:
- [[set_antenna]] (sets the antenna from the arguments of generate_antenna)
- [[qdant_read]] (reads an array from a QDANT file)
- [[layout.csv_write]] (exports the array to a QDANT file)
MD!*/
py::dict set_antenna_array(const py::dict &layout_in,
                           const py::dict &array,
                           py::handle flags,
                           py::handle i_node,
                           double center_freq,
                           const py::handle &strict)
{
    auto lay = qd_python_dict2layout(layout_in, false, "layout_in", strict);
    const auto array_a = qd_pl_dict2arrayant(array, true, "array", strict); // The library validates the array
    const auto i_node_a = qd_python_numpy2arma_Col<arma::uword>(i_node, true, false, "i_node");

    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");

    quadriga_lib::set_antenna(lay, array_a, flags_l, i_node_a, center_freq);
    return qd_python_layout2dict(lay);
}

/*!MD
# eval_antennas
Generate the antenna arrays of a layout from the antenna lines

- Generates the arrays of `antenna` that are not evaluated yet from the antenna descriptions `antenna_args`, e.g. after
  [[layout.csv_read]] or [[set_antenna]] without evaluation
- A frequency list `center_freq` replaces `layout_in["center_freq"]` and regenerates all arrays. Arrays without
  description are kept; the new list must fit them: the same number of bands and, for a band that holds such an
  array, the same frequency
- This is the member function `eval_antennas` of the C++ layout class

## Usage:
```
layout_out = quadriga_lib.layout.eval_antennas( layout_in, *, center_freq, strict )
```

## Inputs:
- **`layout_in`** — Layout dict, keys in [[layout]]
- **`center_freq`** — Simulation frequencies in [Hz], strictly ascending and positive; `None` = keep
  `layout_in["center_freq"]`; `(n_freq,)`; default: None
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

## Outputs:
- **`layout_out`** — The layout with evaluated `antenna`

## Notes:
- **Antenna descriptions**: a line of `antenna_args` holds the cells of the antenna columns `antenna_cols` as in the
  [Layout CSV files](formats.html#layout-csv-antennas). Nodes with equal lines share one antenna; `i_antenna` of a node
  is its 1-based index, 0 the generic antenna. No line or an empty line is an array without description (set with
  [[set_antenna_array]]); a line without antenna type is a band that is not set yet
- **Evaluation**: a line for all bands is generated once per band at its frequency, so that an array spaced in
  wavelengths keeps its spacing (an array of co-located elements is stored once for all bands, unless it has a `grip`,
  whose loss depends on the band); a line of a band at the frequency of that band; a `qdant` line is read as stored.
  Until an antenna is evaluated (its entry of `antenna` holds no arrays, or an array without elements), its nodes use
  the generic antenna, except `ula` and `3GPP` arrays and antennas with a `grip`, which the channel functions and
  [[attach_terminals]] reject
- **Errors**: a band without description, and an array spaced in wavelengths or an antenna with a `grip` in a layout
  without frequencies raise an error; the message names the node
- **`layout_in` / `layout_out`**: the C++ in/out argument `layout` is split, so that the input stays unchanged

## See also:
- [[layout.csv_read]] (reads a layout, optionally with evaluated antennas)
- [[set_antenna]] (sets the antennas of nodes)
MD!*/
py::dict eval_antennas(const py::dict &layout_in,
                       py::handle center_freq,
                       const py::handle &strict)
{
    auto lay = qd_python_dict2layout(layout_in, false, "layout_in", strict);
    const auto center_freq_a = qd_python_numpy2arma_Col<double>(center_freq, true);

    lay.eval_antennas(center_freq_a);
    return qd_python_layout2dict(lay);
}
