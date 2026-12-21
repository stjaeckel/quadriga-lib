// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python_types.hpp"

/*!SECTION
Network layouts and mobility
SECTION!*/

/*!MD
# set_antenna
Set the antenna of layout nodes

- Sets the antenna of Tx nodes or Rx nodes from the arguments of [[generate_antenna]] or an entry of a QDANT file, or
  by the index of an antenna that the layout already has; [[set_antenna_array]] sets it from an array (e.g. a measured
  pattern from [[qdant_read]]).
- An antenna can apply to all bands of the layout or to one band.
- The function stores a description, which [[layout.csv_write]] writes as antenna columns.

## Usage:
```
layout_out = quadriga_lib.layout.set_antenna( layout_in, type, args, *, flags, i_node, center_freq, \
    strict )
```

## Inputs:
- **`layout_in`** — Layout, see [[layout]]
- **`type`** — Antenna type of [[generate_antenna]], e.g. `"3GPP"` or `"dipole"`; a QDANT file (a name ending in
  `.qdant`); `"none"` for the generic antenna; or antenna entries of the layout, int or `(n,)`, 1-based, 0 = generic
  antenna, one value for all nodes or one per node
- **`args`** — Dict with the arguments of [[generate_antenna]] by name, e.g. `panel`, `spacing`, `pol`, `grip`
  (`steer`: one matrix for all panels); for a QDANT file only `id`, the 1-based entry of the file (default 1); not
  with antenna entries; e.g. `{"panel": [4, 4, 1, 2], "pol": 3}`; default: None
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  none
  - `"rx"`: set the antenna of Rx nodes; without it, of Tx nodes
  - `"noeval"`: do not generate the antenna now; until [[eval_antennas]] is called, its nodes use the generic antenna
    (see Evaluation in [[layout]])
- **`i_node`** — Indices of the nodes, 0-based; int or `(n,)`; `None` = all; default: `None`
- **`center_freq`** — Center frequency in Hz of the band that the antenna is set for; a new frequency is added to the
  layout, but throws with antenna entries; NaN = all bands; default: NaN
- **`strict`** — `True` / `False`: reject / ignore unknown keys of `layout_in`; `None`: the key `strict` of each dict
  decides (missing: reject); default: `None`

## Outputs:
- **`layout_out`** — The layout with the new antenna lists and `i_antenna`

## Example:
```
import quadriga_lib as qd
layout, _, _ = qd.layout.csv_read( "tx.csv", "rx.csv" )
layout = qd.layout.set_antenna( layout, "3GPP", {"panel": [4, 4, 1, 2], "pol": 3}, center_freq=3.5e9 )
layout = qd.layout.set_antenna( layout, "measured/handset.qdant", {"id": 2}, flags="rx" )
layout = qd.layout.set_antenna( layout, 2, flags="rx", i_node=[0, 1] )
```

## Notes:
- **Antenna lists**: after the call, equal descriptions share one entry and unused entries are removed, so
  `i_antenna` of other nodes can change.
- **Bands**: when bands are set one by one, a band added later is not set for these nodes; the functions that check
  the layout report it.
- **QDANT file**: the array is used as stored, not rescaled to the frequency of a band; [[layout.csv_write]] writes
  the path relative to the CSV file.
- **Forms**: the C++ array form is [[set_antenna_array]]; the C++ index form is selected here by a numeric `type`.
- **`layout_in` / `layout_out`**: the C++ in/out argument `layout` is split, so that the input stays unchanged.

## See also:
- [[generate_antenna]] (the meaning of the arguments)
- [[set_grip]] (draws UT grips)
- [[qdant_read]] (reads the entries of a QDANT file)
- [[set_antenna_array]] (sets an array)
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
        quadriga_lib::set_antenna(lay, type_s, qd_pl_args(args, "args"), qd_python_flags(flags, {}, "flags"), i_node_a,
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
Draw a grip for each terminal of a layout and set its handheld antenna and orientation

- A grip is the way a user holds a handheld device: not at all, in one hand, in both hands, or at the head with one
  hand. The hand and the head attenuate some of the antenna elements and set how the device is tilted.
- The function draws a grip for each terminal at random, with the shares of TR 38.901 clause 7.6.14.2, gives the
  terminal a handheld antenna (`3GPP-UT` of [[generate_antenna]]) with the losses of that grip, and optionally sets
  its tilt and bank.

## Usage:
```
layout_out, grip = quadriga_lib.layout.set_grip( layout_in, args, *, i_node, share, flags, seed, strict )
```

## Inputs:
- **`layout_in`** — Layout, see [[layout]]
- **`args`** — Dict with the arguments of the `3GPP-UT` antenna, as in [[set_antenna]], e.g.
  `{"locations": [1, 7, 3, 5]}`; default: `None`
- **`i_node`** — Rx node indices, 0-based, int or `(n,)`; all nodes of the same terminal are set; `None` = all;
  default: `None`
- **`share`** — Weights of the four grips (none, one hand, dual hand, head and one hand), `(4,)`; `None` = 0.1, 0.522,
  0.261, 0.117 (TR 38.901 Table 7.6.14.2-1); default: `None`
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  none
  - `"fixed"`: keep the orientations; without it, the tilt and bank of the grip are set on all rows
- **`seed`** — Seed of the random numbers, >= 0; -1: `layout_in["seed"]` if it is set, else drawn from the system random
  device; default: -1
- **`strict`** — `True` / `False`: reject / ignore unknown keys of `layout_in`; `None`: the key `strict` of each dict
  decides (missing: reject); default: `None`

## Outputs:
- **`layout_out`** — The layout with the new antennas and orientations
- **`grip`** — Grip of each Rx node, 0 = none, 1 = one hand, 2 = dual hand, 3 = head and one hand; nodes that the call
  does not set report the grip of their antenna; `(n_rx_node,)`

## Example:
```
import quadriga_lib as qd
# UT side spatial non-stationarity of TR 38.901 Table 7.8-6C, config A
layout = qd.layout.generate_layout( "UMi", [7e9], n_ut=10, seed=1 )
layout, grip = qd.layout.set_grip( layout, {"locations": [1, 7, 3, 5]} )
```

## Notes:
- **Orientation** of each grip (TR 38.901 Table 7.8-6C); the heading stays:

| Grip | Tilt | Bank |
| ---- | ---- | ---- |
| 0, none | 45° | 0° |
| 1, one hand | 45° | 0° |
| 2, dual hand | 0° | 45° |
| 3, head and one hand | 90° | 0° |

- **Draws**: each terminal draws its grip from its own random stream, so it keeps its grip when other terminals are
  added.
- **Bands**: grips 1 to 3 need frequencies in the bands of TR 38.901 Table 7.6.14.2-2.
- **Order**: [[generate_track]] and [[set_orientation]] reset tilt and bank, so call set_grip after them, and before
  [[attach_terminals]] and the channel functions; existing link states stay valid.
- **`layout_in` / `layout_out`**: the C++ in/out argument `layout` is split, so that the input stays unchanged.

## See also:
- [[generate_antenna]] (the grip losses)
- [[set_antenna]] (sets one antenna, also with a fixed grip)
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
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");
    const arma::uvec grip = quadriga_lib::set_grip(lay, qd_pl_args(args, "args"), i_node_a, share_a, flags_l, (arma::sword)seed);
    return py::make_tuple(qd_python_layout2dict(lay), qd_python_copy2numpy<arma::uword, py::ssize_t>(&grip));
}

/*!MD
# set_antenna_array
Set the antenna of layout nodes from an antenna array

- Sets the antenna of Tx nodes or Rx nodes to an array, e.g. a measured pattern from [[qdant_read]].
- An antenna can apply to all bands of the layout or to one band.
- The function stores the antenna array, which [[layout.csv_write]] exports to a QDANT file.

## Usage:
```
layout_out = quadriga_lib.layout.set_antenna_array( layout_in, array, *, flags, i_node, center_freq, \
    strict )
```

## Inputs:
- **`layout_in`** — Layout, see [[layout]]
- **`array`** — Antenna array of one frequency, see [[arrayant]]
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  none
  - `"rx"`: set the antenna of Rx nodes; without it, of Tx nodes
- **`i_node`** — Indices of the nodes, 0-based; int or `(n,)`; `None` = all; default: `None`
- **`center_freq`** — Center frequency in Hz of the band that the antenna is set for; a new frequency is added to the
  layout; NaN = all bands; default: NaN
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
- **Name**: this is the array form of the C++ function `set_antenna`; the Notes of [[set_antenna]] apply.
- **`layout_in` / `layout_out`**: the C++ in/out argument `layout` is split, so that the input stays unchanged.

## See also:
- [[set_antenna]] (sets the antenna from a description)
- [[qdant_read]] (reads an array from a QDANT file)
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
Generate the antennas of a layout from their descriptions

- Generates the arrays of `antenna` that are not evaluated yet, e.g. after [[layout.csv_read]] or [[set_antenna]]
  with `"noeval"` (see Evaluation in [[layout]]).
- A frequency list replaces `layout_in["center_freq"]` and regenerates all arrays.
- This is the member function `eval_antennas` of the C++ layout class.

## Usage:
```
layout_out = quadriga_lib.layout.eval_antennas( layout_in, *, center_freq, strict )
```

## Inputs:
- **`layout_in`** — Layout, see [[layout]]
- **`center_freq`** — Center frequencies in Hz, strictly ascending; `None` = keep `layout_in["center_freq"]`;
  `(n_freq,)`; default: None
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

## Outputs:
- **`layout_out`** — The layout with evaluated `antenna`

## Notes:
- **`layout_in` / `layout_out`**: the C++ in/out argument `layout` is split, so that the input stays unchanged.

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
