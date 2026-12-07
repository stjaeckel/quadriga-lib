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
# SET_GRIP
Draw a grip for each terminal of a layout and set its 3GPP-UT antenna and orientation

- Draws one of the grips of TR 38.901 clause 7.6.14.2 for each terminal (the Rx nodes of one name): none, one hand,
  dual hand, or head and one hand. The antenna of its nodes becomes a `3GPP-UT` handheld with the loss of that grip
  ([[generate_antenna]]), and optionally its tilt and bank become those that the TR assumes for the grip
- One antenna line for all bands: all bands of a terminal have the same grip, each band the losses of its frequency

## Usage:
```
[ layout_out, grip ] = quadriga_lib.set_grip( layout_in, args, i_node, share, flags, seed );
```

## Inputs:
- **`layout_in`** — Layout struct, fields in [[layout]]
- **`args`** — Struct with the arguments of the `3GPP-UT` antenna, as in [[set_antenna]], e.g.
  `struct( 'locations', [1 7 3 5] )`; without `grip` and `center_freq`; default: `[]` (none)
- **`i_node`** — Rx node indices, 1-based; all nodes with the name of a given node are set; `[]` = all; default: `[]`
- **`share`** — Weights of no grip, one hand, dual hand, and head and one hand, 4 values >= 0 with a positive sum,
  normalised; `[]` = 0.1, 0.522, 0.261, 0.117 (Table 7.6.14.2-1: 90 % with a grip, of these 58 %, 29 %, 13 %); e.g.
  `[0 0 1 0]` gives all terminals the dual-hand grip; default: `[]`
- **`flags`** — Options, a char array or a cell array of char arrays ([usage
  notes](mex_api.html#sec-general-usage-notes)); default (omitted or `[]`): `{'orientation'}`; `{}` = none; a given list
  replaces the default list - `'orientation'`: tilt and bank of the grip on all rows of the nodes, heading kept; without
  it, the orientations
    stay unchanged
- **`seed`** — Seed >= 0; -1 = `layout_in.seed` if it is set, else the system random device; default: -1

## Outputs:
- **`layout_out`** — The layout with the new antennas and orientations
- **`grip`** — Grip of each Rx node, 0 = none, 1 = one hand, 2 = dual hand, 3 = head and one hand; uint64;
  `[n_rx_node, 1]`; nodes that the call does not set report the grip of their antenna line (of the first band), 0 if it
  has none

## Example:
```
% TR 38.901 Table 7.8-6C
layout = quadriga_lib.generate_layout( '38.901_UMi', 10, 7e9, [], [], [], [], [], [], [], [], [], 1 );
[ layout, grip ] = quadriga_lib.set_grip( layout, struct( 'locations', [1 7 3 5] ) );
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
  before [[attach_terminals]] with rule `'rsrp'` and before the channel stage; existing links stay valid
- **Order**: [[generate_track]] and [[set_orientation]] reset tilt and bank, so call set_grip after them; like
  [[set_antenna]], it also generates the other antennas of the layout that are not evaluated yet
- The C++ in/out argument `layout` is split into `layout_in` / `layout_out`, so that the input stays unchanged

## See also:
- [[generate_antenna]] (the grip losses)
- [[set_antenna]] (sets one antenna, also with a fixed grip)
- [[set_orientation]] (orientation from the motion)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 1 || nrhs > 6)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 2)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    quadriga_lib::layout layout = qd_mex_struct2layout(prhs[0], true, "layout_in");
    const auto args = (nrhs < 2) ? std::unordered_map<std::string, arma::mat>() : qd_mex_layout_args(prhs[1], "args");
    const arma::uvec i_node = (nrhs < 3) ? arma::uvec() : qd_mex_get_index_Col<arma::uword>(prhs[2], "i_node"); // 1-based -> 0-based
    const arma::vec share = qd_mex_layout_vec(nrhs, prhs, 3, "share");
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 5) ? nullptr : prhs[4], {"orientation"}, "flags");
    const arma::sword seed = (nrhs < 6) ? -1 : (arma::sword)qd_mex_get_seed(prhs[5], "seed");

    arma::uvec grip;
    CALL_QD(grip = quadriga_lib::set_grip(layout, args, i_node, share, flags, seed));

    plhs[0] = qd_mex_layout2struct(layout);
    if (nlhs > 1)
        plhs[1] = qd_mex_copy2matlab(&grip);
}
