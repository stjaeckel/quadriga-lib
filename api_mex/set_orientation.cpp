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
# SET_ORIENTATION
Set the orientation of nodes from their motion, or to a given value

- Turns the antennas of tracks along their motion, e.g. for a UT held in the direction of travel. A given orientation
  is added as an offset.
- With the flag `'force'`, every row of the nodes gets exactly the given orientation instead.

## Usage:
```
nodes_out = quadriga_lib.set_orientation( nodes_in, orientation, i_node, flags );
```

## Inputs:
- **`nodes_in`** — The Tx nodes or the Rx nodes of a layout (`layout.tx` or `layout.rx`), see [[layout]]
- **`orientation`** — Orientation (bank, tilt, heading) in rad; `[]` = (0, 0, 0); default: `[]`
- **`i_node`** — Node indices, 1-based; `[]` = all nodes; default: `[]`
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'force'`: set `orientation` on all rows, without the motion

## Outputs:
- **`nodes_out`** — The nodes with the new orientations

## Example:
```
layout = quadriga_lib.layout_csv_read( 'tx.csv', 'rx.csv' );
layout.rx = quadriga_lib.set_orientation( layout.rx );              % The antennas look along the motion
layout.rx = quadriga_lib.set_orientation( layout.rx, [0 0 0.5] );   % The same, turned by 0.5 rad
```

## Notes:
- **Tracks** get bank 0 and the tilt and heading of the step to the next row; a rising track has a negative tilt.
  Point drops keep their orientation plus the offset.
- **Mounted antennas** (`relative` = 1) stay unchanged without `'force'`, since [[sample_track]] applies their
  motion.
- The C++ in/out argument `nodes` is split into `nodes_in` / `nodes_out`, so that the input stays unchanged.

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
