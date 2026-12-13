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
# SAMPLE_TRACK
Sample the position and orientation of a node at given times

- Returns the position and the orientation of one node at each snapshot time, for point drops and tracks.
- The orientation includes the rotation of mounted antennas, so it is the orientation in global coordinates.

## Usage:
```
[ pos, orientation, i_row ] = quadriga_lib.sample_track( nodes, i_node, times );
```

## Inputs:
- **`nodes`** — The Tx nodes or the Rx nodes of a layout (`layout.tx` or `layout.rx`), see [[layout]]
- **`i_node`** — Node index, 1-based
- **`times`** — Snapshot times in [s]; `[]` = one snapshot per row; `[n_snap]`

## Outputs:
- **`pos`** — Positions in [m]; `[3, n_snap]`
- **`orientation`** — Orientations (bank, tilt, heading) in [rad]; `[3, n_snap]`
- **`i_row`** — Row at or before each snapshot, 1-based index into all rows of `nodes`, not into the rows of node
  `i_node`; uint64; `[n_snap, 1]`

## Example:
```
layout = quadriga_lib.layout_csv_read( 'tx.csv', 'rx.csv' );
[ pos, ori ] = quadriga_lib.sample_track( layout.rx, 1, 0:0.1:1 );
```

## Notes:
- **Point drop** (one row): the node moves from its position with the speed of the row along its `direction`, or
  along its heading and tilt if `direction` is NaN. The orientation is constant.
- **Track** (several rows): the time of each row is its `time`, else it follows from the speeds of the rows. Position
  and orientation are interpolated linearly in time; before the first and after the last row, that row holds.
- **Mounted antennas** (`relative` = 1): the orientation of the row is relative to the direction of motion at the
  snapshot.

## See also:
- [[generate_track]] (creates tracks)
- [[set_orientation]] (orientation from the motion)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs != 3)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 3)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const quadriga_lib::layout_nodes nodes = qd_mex_struct2nodes(prhs[0], "nodes");
    if (mxIsEmpty(prhs[1]))
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Input 'i_node' must not be empty.");
    const arma::uword i_node = qd_mex_get_index(prhs[1], "i_node"); // 1-based -> 0-based
    const arma::vec times = qd_mex_get_Col<double>(prhs[2], false, "times");

    arma::mat pos, orientation;
    arma::uvec i_row;
    arma::uvec *p_i_row = (nlhs > 2) ? &i_row : nullptr;
    CALL_QD(quadriga_lib::sample_track(nodes, i_node, times, pos, orientation, p_i_row));

    plhs[0] = qd_mex_copy2matlab(&pos);
    if (nlhs > 1)
        plhs[1] = qd_mex_copy2matlab(&orientation);
    if (nlhs > 2)
    {
        i_row += 1; // 0-based -> 1-based
        plhs[2] = qd_mex_copy2matlab(&i_row);
    }
}
