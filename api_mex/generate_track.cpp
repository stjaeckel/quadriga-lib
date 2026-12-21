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
# GENERATE_TRACK
Give nodes a generated track or a point drop, or append nodes with one

- Gives nodes a straight, circular or street-like track, or makes them point drops with a speed and a direction (the
  short-term mobility of 3GPP TR 38.901).
- All nodes with the same name, i.e. the sectors of a site or the panels of a terminal, get the same track. It starts
  at the first position of the node, is horizontal, and the antennas look along the motion.
- With no node given, the function appends new nodes with the track.

## Usage:
```
nodes_out = quadriga_lib.generate_track( nodes_in, i_node, type, start, length, spacing, speed, ...
    direction, street, name, seed );
```

## Inputs:
- **`nodes_in`** — The Tx nodes or the Rx nodes of a layout (`layout.tx` or `layout.rx`), see [[layout]]
- **`i_node`** — Node indices, 1-based; `[]` = append one new node per position of `start`
- **`type`** — Type of the track, not case sensitive:
  - `point`: a point drop with `speed` and `direction`
  - `linear`: a straight track of `length` (default 1 m)
  - `circular`: a closed circle of circumference `length` (default 20π m, radius 10 m)
  - `street`: the route of a car through a city grid of `length` (default 1000 m), see Notes
- **`start`** — Start positions in m, one for all nodes or one per node; `[]` = the first position of each node
  (appended nodes: the origin); `[3, n]`; default: `[]`
- **`length`** — Track length in m, one value or one per node; NaN or 0 = the default of the type; default: `[]`
- **`spacing`** — Point spacing in m, one value or one per node; NaN = 2 points (`linear`), 129 points
  (`circular`), 1 m (`street`); default: `[]`
- **`speed`** — Speed in m/s, one value or one per node; NaN = the current speed of the node; default: `[]`
- **`direction`** — Start direction (azimuth) in rad, one value or one per node; `[]` = random; default: `[]`
- **`street`** — Parameters of the `street` type; NaN or missing = default;
  `[street_length_min, street_length_mu, street_length_std, curve_radius, turn_probability]`; default: `[]`:
  - `street_length_min`, `street_length_mu`, `street_length_std`: length of the straight streets in m; default: at
    least 50, normal with mean 187 and standard deviation 83
  - `curve_radius`: radius of the turns in m; default: 10
  - `turn_probability`: probability of a turn at a crossing; default: 0.5
- **`name`** — New name of the nodes; several terminals get a running number (`name1`, `name2`, ...); `''` = the
  names stay, appended nodes get the next free name; default: `''`
- **`seed`** — Seed of the random numbers, >= 0; -1: drawn from the system random device; default: -1

## Outputs:
- **`nodes_out`** — The nodes with the generated rows

## Example:
```
layout = quadriga_lib.layout_csv_read( '', 'rx.csv' );
layout.rx = quadriga_lib.generate_track( layout.rx, 1, 'street', [], 500, [], 10, [], ...
    [NaN, NaN, NaN, NaN, 0.3], '', 42 );
layout.rx = quadriga_lib.generate_track( layout.rx, [], 'linear', [10, 20, 1.5], 100, [], 1.5, 0, ...
    [], 'walker', 42 );
```

## Notes:
- **Direction of a circle**: the angle of the start point seen from the center. A positive value runs
  counter-clockwise, a negative one clockwise.
- **Street route**: straight streets of random length are joined at crossings, where the car turns left or right by
  about 90° with `turn_probability`.
- **Appended nodes** have sector 0 and the generic antenna.
- **Reproducibility**: with a seed >= 0, each terminal gets the same track on all platforms, independent of the other
  nodes.
- The C++ in/out argument `nodes` is split into `nodes_in` / `nodes_out`, so that the input stays unchanged.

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
