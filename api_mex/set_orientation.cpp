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
# SET_ORIENTATION
Set the orientation of nodes from their motion, or to a given value

- Turns the antennas of tracks along their motion, e.g. for a UT held in the direction of travel, or sets all rows of
  the nodes to a fixed orientation
- Without the flag `'force'`: tracks get bank 0 and the tilt and heading of the steps between their rows, plus
  `orientation` as an offset; point drops keep their orientation plus the offset
- With the flag `'force'`: every row of the nodes gets exactly `orientation`

## Usage:
```
nodes_out = quadriga_lib.set_orientation( nodes_in, orientation, i_node, flags );
```

## Inputs:
- **`nodes_in`** — The Tx nodes or the Rx nodes of a layout (`layout.tx` or `layout.rx`); fields in [[layout]]
- **`orientation`** — Bank, tilt, heading in [rad], 3 finite values; `[]` = 0; default: `[]`
- **`i_node`** — Node indices, 1-based; `[]` = all nodes; default: `[]`
- **`flags`** — Options, a char array or a cell array of char arrays ([usage
  notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'force'`: `orientation` on all rows; without it, the orientation from the motion of tracks, plus `orientation`
    as offset

## Outputs:
- **`nodes_out`** — The nodes with the new orientations

## Example:
```
layout.rx = quadriga_lib.set_orientation( layout.rx );                    % The antennas look along the motion
layout.rx = quadriga_lib.set_orientation( layout.rx, [0 0 0.5] );         % The same, turned by 0.5 rad
```

## Notes:
- **Tracks** (without `'force'`): forward differences between the rows, the last step repeated, or for a closed track the
  step to the first row, as `qd_track.calc_orientation` of the NG library does; the angles are wrapped to [-π, π]. A
  step of zero length keeps the previous orientation, at the start the next one that exists. A vertical step has the
  tilt -90° (up) or 90° (down) and keeps the previous heading (a deliberate deviation from NG, where it is 0). A rising
  track has a negative tilt; a track that does not move keeps its orientation (plus the offset)
- **Point drops** (without `'force'`): without an offset, the orientation is not touched; random orientations are not
  generated here
- **Mounted antennas**: without `'force'`, nodes with `relative = 1` stay unchanged, offset included, since their
  orientation is relative to the motion, which [[sample_track]] applies at each snapshot; `'force'` sets them too
- The C++ in/out argument `nodes` is split into `nodes_in` / `nodes_out`, so that the input stays unchanged

## See also:
- [[generate_track]] (creates tracks with this orientation)
- [[sample_track]] (applies the motion to mounted antennas)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 1 || nrhs > 4)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 1)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    quadriga_lib::layout_nodes nodes = qd_mex_struct2nodes(prhs[0], "nodes_in");
    const arma::vec orientation = (nrhs < 2) ? arma::vec() : qd_mex_get_Col<double>(prhs[1], false, "orientation");
    const arma::uvec i_node = (nrhs < 3) ? arma::uvec() : qd_mex_get_index_Col<arma::uword>(prhs[2], "i_node"); // 1-based -> 0-based
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 4) ? nullptr : prhs[3], {}, "flags");

    CALL_QD(quadriga_lib::set_orientation(nodes, orientation, i_node, flags));

    plhs[0] = qd_mex_nodes2struct(nodes);
}
