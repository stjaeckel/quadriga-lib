// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex_types.hpp"

/*!SECTION
Network layouts and mobility
SECTION!*/

/*!MD
# SET_GRIP
Draw a grip for each terminal of a layout and set its handheld antenna and orientation

- A grip is the way a user holds a handheld device: not at all, in one hand, in both hands, or at the head with one
  hand. The hand and the head attenuate some of the antenna elements and set how the device is tilted.
- The function draws a grip for each terminal at random, with the shares of TR 38.901 clause 7.6.14.2, gives the
  terminal a handheld antenna (`3GPP-UT` of [[generate_antenna]]) with the losses of that grip, and optionally sets
  its tilt and bank.

## Usage:
```
[ layout_out, grip ] = quadriga_lib.set_grip( layout_in, args, i_node, share, flags, seed );
```

## Inputs:
- **`layout_in`** — Layout, see [[layout]]
- **`args`** — Struct with the arguments of the `3GPP-UT` antenna, as in [[set_antenna]], e.g.
  `struct( 'locations', [1 7 3 5] )`; default: `[]` (none)
- **`i_node`** — Rx node indices, 1-based; all nodes of the same terminal are set; `[]` = all; default: `[]`
- **`share`** — Weights of the four grips (none, one hand, dual hand, head and one hand); `[]` = 0.1, 0.522, 0.261,
  0.117 (TR 38.901 Table 7.6.14.2-1); default: `[]`
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'fixed'`: keep the orientations; without it, the tilt and bank of the grip are set on all rows
- **`seed`** — Seed of the random numbers, >= 0; -1: `layout_in.seed` if it is set, else drawn from the system random
  device; default: -1

## Outputs:
- **`layout_out`** — The layout with the new antennas and orientations
- **`grip`** — Grip of each Rx node, 0 = none, 1 = one hand, 2 = dual hand, 3 = head and one hand; nodes that the call
  does not set report the grip of their antenna; uint64; `[n_rx_node, 1]`

## Example:
```
% UT side spatial non-stationarity of TR 38.901 Table 7.8-6C, config A
layout = quadriga_lib.generate_layout( 'UMi', 7e9, 10, 1 );
[ layout, grip ] = quadriga_lib.set_grip( layout, struct( 'locations', [1 7 3 5] ) );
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
- The C++ in/out argument `layout` is split into `layout_in` / `layout_out`, so that the input stays unchanged.

## See also:
- [[generate_antenna]] (the grip losses)
- [[set_antenna]] (sets one antenna, also with a fixed grip)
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
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 5) ? nullptr : prhs[4], {}, "flags");
    const arma::sword seed = (nrhs < 6) ? -1 : (arma::sword)qd_mex_get_seed(prhs[5], "seed");

    arma::uvec grip;
    CALL_QD(grip = quadriga_lib::set_grip(layout, args, i_node, share, flags, seed));

    plhs[0] = qd_mex_layout2struct(layout);
    if (nlhs > 1)
        plhs[1] = qd_mex_copy2matlab(&grip);
}
