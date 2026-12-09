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
# GENERATE_TRACK
Replace the rows of nodes by a generated track or a point drop, or append a node with one

- Gives nodes a straight, circular or street-like track, or makes them point drops with a speed and a direction, the
  short-term mobility of 3GPP TR 38.901
- All nodes with the name of a given node (the sectors of a site, the panels of a terminal) get the same track. It
  starts at the first position of the node and is horizontal at the height of the first row
- The antennas look along the motion, as [[set_orientation]] turns them; [[sample_track]] gives the positions at
  snapshot times
- An empty `i_node` appends new nodes at `start` and gives them the track (see Notes)

## Usage:
```
nodes_out = quadriga_lib.generate_track( nodes_in, i_node, type, start, length, spacing, speed, ...
    direction, street, name, seed );
```

## Inputs:
- **`nodes_in`** — The Tx nodes or the Rx nodes of a layout (`layout.tx` or `layout.rx`), see [[layout]]
- **`i_node`** — Node indices, 1-based; `[]`: append new nodes (one per position of `start`)
- **`type`** — Type of the track, not case sensitive:
  - `point`: a point drop with `speed` and a horizontal `direction`; the rows after the first are removed; `length` is
    not used
  - `linear`: a straight track of `length` (default 1 m) in the start direction
  - `circular`: a closed circle of circumference `length` (default 20π m, radius 10 m); the first and the last point are
    equal
  - `street`: the route of a car through a city grid of straight streets and crossings, of `length` (default 1000 m),
    see Notes
- **`start`** — Start positions `[x, y, z]` in [m], `[3, n]` or `[1, 3]`: one for all entries of `i_node` or one per
  entry; `[]` = the first position of each node. Appending: one new node per position; `[]` = one node at the origin;
  default: `[]`
- **`length`** — Length in [m], finite and >= 0; one value for all nodes or one per entry of `i_node`; NaN or 0 = the
  default of the type; default: `[]`
- **`spacing`** — Point spacing in [m], > 0; one value or one per entry; NaN = two points (`linear`), 129 points
  (`circular`), 1 m (`street`); default: `[]`
- **`speed`** — Speed in [m/s], one value for all nodes or one per entry of `i_node`; `point`: >= 0, tracks: > 0. NaN
  = keep the current speed of the node (its first row). A node without a valid speed gets 0 for `point`; for a track,
  the call raises an error; default: `[]`
- **`direction`** — Start direction (azimuth) in [rad], finite; one value or one per entry; `[]` = uniform random in
  [0, 2π); default: `[]`
- **`street`** — `[street_length_min, street_length_mu, street_length_std, curve_radius, turn_probability]` of the
  `street` type (Notes), lengths in [m] >= 0, the probability in [0, 1]; a missing or NaN entry keeps its default 50,
  187, 83, 10, 0.5; with a std of 0, mu must be >= min and > 0; ignored for the other types; default: `[]`
- **`name`** — New name of the nodes: one terminal (or one appended node) gets it as given, several get a running
  index (`name1`, `name2`, …); all nodes of a terminal are renamed together; a name used by another node raises an
  error; `''`: the names stay, appended nodes get the next free name; default: `''`
- **`seed`** — Seed, >= 0 for reproducible draws; -1 = system random device; below -1 raises an error; default: -1

## Outputs:
- **`nodes_out`** — The nodes with the generated rows

## Example:
```
layout = quadriga_lib.layout_csv_read( '', 'rx.csv' );
layout.rx = quadriga_lib.generate_track( layout.rx, 1, 'street', [], 500, [], 10, [], [NaN, NaN, NaN, NaN, 0.3], '', 42 );
layout.rx = quadriga_lib.generate_track( layout.rx, [], 'linear', [10, 20, 1.5], 100, [], 1.5, 0, [], 'walker', 42 );
```

## Notes:
- **Points**: `linear` has two points, or `ceil(length / spacing) + 1` equidistant points; `circular` 129 points, or
  `max(3, ceil(length / spacing)) + 1`; `street` is sampled with the point spacing `spacing`, and the chords between the
  points are slightly shorter than the route at the corners
- **Direction of a circle**: the angle of the start point seen from the center of the circle. A positive value runs
  counter-clockwise, a negative one clockwise: 0 starts in the east of the circle and runs north, -π/2 starts in the
  south and runs west. A random direction is drawn in [0, 2π), so random circles run counter-clockwise
- **Street route**: straight streets of random length (normal distribution,
  drawn again below `street_length_min`, entry 1 of `street`) are separated by crossings. At a crossing the car turns
  with the probability `turn_probability` by about 90° (standard deviation 15°) to the left or right, cutting the corner
  along a path of length $2 r \cos(\varphi / 2)$ for the turn angle $\varphi$ and the `curve_radius` $r$. The direction
  stays within 105° of the start direction, so that the car does not drive in circles
- **Values of the new rows**: `linear`, `circular` and `street` give tracks of equal `speed` without `direction`,
  oriented along the motion as [[set_orientation]] without `'force'`; nodes with `relative = 1` keep the orientation
  of their first row on all rows. `point` keeps the orientation of the node. `scenario`, `indoor`, `floor`, `d2d_in` and
  the extra columns take the values of the first row; `time` is cleared
- **Reproducibility**: a seed >= 0 gives the same track on all platforms. Each name (all its nodes) has its own random
  stream, so the track does not depend on the other nodes or the order in `i_node`
- **Append mode**: with an empty `i_node`, one node per position of `start` (one at the origin without `start`) is
  appended with one row and the default values (sector 0, the generic antenna, orientation 0, speed 0, empty
  `scenario`), and gets the track; a track type therefore needs `speed`. The new nodes are the last ones of `nodes_out`.
  The default name is the common prefix of the names before their number with the next number (`UT3` after `UT1`,
  `UT2`), else `N<n>`
- **Start**: with `i_node`, `start` moves the first position of each terminal; the track starts there
- The C++ in/out argument `nodes` is split into `nodes_in` / `nodes_out`, so that the input stays unchanged

## See also:
- [[sample_track]] (snapshots of a track)
- [[set_orientation]] (orientation from the motion)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 3 || nrhs > 11)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 1)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    quadriga_lib::layout_nodes nodes = qd_mex_struct2nodes(prhs[0], "nodes_in");
    const arma::uvec i_node = qd_mex_get_index_Col<arma::uword>(prhs[1], "i_node"); // 1-based -> 0-based
    const std::string type = qd_mex_get_string(prhs[2], "", "type");
    const arma::mat start = (nrhs < 4) ? arma::mat() : qd_mex_get_Mat<double>(prhs[3], false, "start");
    const arma::vec length = (nrhs < 5) ? arma::vec() : qd_mex_get_Col<double>(prhs[4], false, "length");
    const arma::vec spacing = (nrhs < 6) ? arma::vec() : qd_mex_get_Col<double>(prhs[5], false, "spacing");
    const arma::vec speed = (nrhs < 7) ? arma::vec() : qd_mex_get_Col<double>(prhs[6], false, "speed");
    const arma::vec direction = (nrhs < 8) ? arma::vec() : qd_mex_get_Col<double>(prhs[7], false, "direction");
    const arma::vec street = (nrhs < 9) ? arma::vec() : qd_mex_get_Col<double>(prhs[8], false, "street");
    const std::string name = (nrhs < 10) ? std::string() : qd_mex_get_string(prhs[9], "", "name");
    const arma::sword seed = (nrhs < 11) ? -1 : (arma::sword)qd_mex_get_seed(prhs[10], "seed");

    CALL_QD(quadriga_lib::generate_track(nodes, i_node, type, start, length, spacing, speed, direction, street, name, seed));

    plhs[0] = qd_mex_nodes2struct(nodes);
}
