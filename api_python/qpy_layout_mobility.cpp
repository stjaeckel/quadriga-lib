// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python_types.hpp"

/*!SECTION
Network layouts and mobility
SECTION!*/

/*!MD
# generate_track
Give nodes a generated track or a point drop, or append nodes with one

- Gives nodes a straight, circular or street-like track, or makes them point drops with a speed and a direction (the
  short-term mobility of 3GPP TR 38.901).
- All nodes with the same name, i.e. the sectors of a site or the panels of a terminal, get the same track. It starts
  at the first position of the node, is horizontal, and the antennas look along the motion.
- With no node given, the function appends new nodes with the track.

## Usage:
```
nodes_out = quadriga_lib.layout.generate_track( nodes_in, i_node, type, *, start, length, spacing, speed, \
    direction, street, name, seed, strict )
```

## Inputs:
- **`nodes_in`** — The Tx nodes or the Rx nodes of a layout (`layout["tx"]` or `layout["rx"]`), see [[layout]]
- **`i_node`** — Node indices, 0-based; int or `(n,)`; `None` or empty = append one new node per position of `start`
- **`type`** — Type of the track, not case sensitive:
  - `point`: a point drop with `speed` and `direction`
  - `linear`: a straight track of `length` (default 1 m)
  - `circular`: a closed circle of circumference `length` (default 20π m, radius 10 m)
  - `street`: the route of a car through a city grid of `length` (default 1000 m), see Notes
- **`start`** — Start positions in m, one for all nodes or one per node; `None` = the first position of each node
  (appended nodes: the origin); `(3, n)`; default: `None`
- **`length`** — Track length in m, one value or one per node; NaN or 0 = the default of the type; default: `None`
- **`spacing`** — Point spacing in m, one value or one per node; NaN = 2 points (`linear`), 129 points
  (`circular`), 1 m (`street`); default: `None`
- **`speed`** — Speed in m/s, one value or one per node; NaN = the current speed of the node; default: `None`
- **`direction`** — Start direction (azimuth) in rad, one value or one per node; `None` = random; default: `None`
- **`street`** — Parameters of the `street` type; NaN or missing = default;
  `[street_length_min, street_length_mu, street_length_std, curve_radius, turn_probability]`; default: `None`:
  - `street_length_min`, `street_length_mu`, `street_length_std`: length of the straight streets in m; default: at
    least 50, normal with mean 187 and standard deviation 83
  - `curve_radius`: radius of the turns in m; default: 10
  - `turn_probability`: probability of a turn at a crossing; default: 0.5
- **`name`** — New name of the nodes; several terminals get a running number (`name1`, `name2`, ...); `""` = the names
  stay, appended nodes get the next free name; default: `""`
- **`seed`** — Seed of the random numbers, >= 0; -1: drawn from the system random device; default: -1
- **`strict`** — `True` / `False`: reject / ignore unknown keys of `nodes_in`; `None`: the key `strict` of each dict
  decides (missing: reject); default: `None`

## Outputs:
- **`nodes_out`** — The nodes with the generated rows; dict

## Example:
```
import quadriga_lib as qd
layout, _, _ = qd.layout.csv_read( "", "rx.csv" )
layout["rx"] = qd.layout.generate_track( layout["rx"], 0, "street", length=500, speed=10, \
    street=[float("nan")] * 4 + [0.3], seed=42 )
layout["rx"] = qd.layout.generate_track( layout["rx"], None, "linear", start=[10, 20, 1.5], length=100, speed=1.5, \
    direction=0, name="walker", seed=42 )
```

## Notes:
- **Direction of a circle**: the angle of the start point seen from the center. A positive value runs
  counter-clockwise, a negative one clockwise.
- **Street route**: straight streets of random length are joined at crossings, where the car turns left or right by
  about 90° with `turn_probability`.
- **Appended nodes** have sector 0 and the generic antenna.
- **Reproducibility**: with a seed >= 0, each terminal gets the same track on all platforms, independent of the other
  nodes.
- **`nodes_in` / `nodes_out`**: the C++ in/out argument `nodes` is split, so that the input stays unchanged.

## See also:
- [[sample_track]] (snapshots of a track)
- [[set_orientation]] (orientation from the motion)
MD!*/
py::dict generate_track(const py::dict &nodes_in,
                        const py::handle &i_node,
                        const std::string &type,
                        py::handle start,
                        py::handle length,
                        py::handle spacing,
                        py::handle speed,
                        py::handle direction,
                        py::handle street,
                        const std::string &name,
                        long long seed,
                        const py::handle &strict)
{
    auto nodes = qd_python_dict2nodes(nodes_in, false, "nodes_in", strict);
    const auto i_node_a = qd_python_numpy2arma_Col<arma::uword>(i_node, true, false, "i_node");
    const auto vec = [](const py::handle &h) { return qd_python_numpy2arma_Col<double>(h, true); };
    const auto start_a = qd_python_numpy2arma_Mat<double>(start, true);

    quadriga_lib::generate_track(nodes, i_node_a, type, start_a, vec(length), vec(spacing), vec(speed), vec(direction), vec(street), name,
                                 (arma::sword)seed);
    return qd_python_nodes2dict(nodes);
}

/*!MD
# sample_track
Sample the position and orientation of a node at given times

- Returns the position and the orientation of one node at each snapshot time, for point drops and tracks.
- The orientation includes the rotation of mounted antennas, so it is the orientation in global coordinates.

## Usage:
```
pos, orientation, i_row = quadriga_lib.layout.sample_track( nodes, i_node, times, *, strict )
```

## Inputs:
- **`nodes`** — The Tx nodes or the Rx nodes of a layout (`layout["tx"]` or `layout["rx"]`), see [[layout]]
- **`i_node`** — Node index, 0-based; int
- **`times`** — Snapshot times in s; empty = one snapshot per row; `(n_snap,)`
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

## Outputs:
- **`pos`** — Positions in m; `(3, n_snap)`
- **`orientation`** — Orientations (bank, tilt, heading) in rad; `(3, n_snap)`
- **`i_row`** — Row at or before each snapshot, 0-based index into all rows of `nodes`, not into the rows of node
  `i_node`; int64; `(n_snap,)`

## Example:
```
import numpy as np, quadriga_lib as qd
layout, _, _ = qd.layout.csv_read( "tx.csv", "rx.csv" )
pos, ori, i_row = qd.layout.sample_track( layout["rx"], 0, np.arange(0, 1.01, 0.1) )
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
py::tuple sample_track(const py::dict &nodes,
                       arma::uword i_node,
                       const py::array_t<double> &times,
                       const py::handle &strict)
{
    const auto nodes_c = qd_python_dict2nodes(nodes, true, "nodes", strict);
    const auto times_a = qd_python_numpy2arma_Col<double>(times, true);

    arma::mat pos, orientation;
    arma::uvec i_row;
    quadriga_lib::sample_track(nodes_c, i_node, times_a, pos, orientation, &i_row);
    return py::make_tuple(qd_python_copy2numpy(&pos), qd_python_copy2numpy(&orientation),
                          qd_python_copy2numpy<arma::uword, py::ssize_t>(&i_row));
}

/*!MD
# set_orientation
Set the orientation of nodes from their motion, or to a given value

- Turns the antennas of tracks along their motion, e.g. for a UT held in the direction of travel. A given orientation
  is added as an offset.
- With the flag `"force"`, every row of the nodes gets exactly the given orientation instead.

## Usage:
```
nodes_out = quadriga_lib.layout.set_orientation( nodes_in, *, orientation, i_node, flags, strict )
```

## Inputs:
- **`nodes_in`** — The Tx nodes or the Rx nodes of a layout (`layout["tx"]` or `layout["rx"]`), see [[layout]]
- **`orientation`** — Orientation (bank, tilt, heading) in rad; `(3,)`; `None` = (0, 0, 0); default: None
- **`i_node`** — Node indices, 0-based; int or `(n,)`; `None` = all nodes; default: None
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  none
  - `"force"`: set `orientation` on all rows, without the motion
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

## Outputs:
- **`nodes_out`** — The nodes with the new orientations; dict

## Example:
```
import quadriga_lib as qd
layout, _, _ = qd.layout.csv_read( "tx.csv", "rx.csv" )
layout["rx"] = qd.layout.set_orientation( layout["rx"] )                          # The antennas look along the motion
layout["rx"] = qd.layout.set_orientation( layout["rx"], orientation=[0, 0, 0.5] )  # The same, turned by 0.5 rad
```

## Notes:
- **Tracks** get bank 0 and the tilt and heading of the step to the next row; a rising track has a negative tilt.
  Point drops keep their orientation plus the offset.
- **Mounted antennas** (`relative` = 1) stay unchanged without `"force"`, since [[sample_track]] applies their motion.
- **`nodes_in` / `nodes_out`**: the C++ in/out argument `nodes` is split, so that the input stays unchanged.

## See also:
- [[generate_track]] (creates tracks with this orientation)
- [[sample_track]] (applies the motion to mounted antennas)
MD!*/
py::dict set_orientation(const py::dict &nodes_in,
                         py::handle orientation,
                         py::handle i_node,
                         py::handle flags,
                         const py::handle &strict)
{
    auto nodes = qd_python_dict2nodes(nodes_in, false, "nodes_in", strict);
    const auto orientation_a = qd_python_numpy2arma_Col<double>(orientation, true);
    const auto i_node_a = qd_python_numpy2arma_Col<arma::uword>(i_node, true, false, "i_node");

    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");

    quadriga_lib::set_orientation(nodes, orientation_a, i_node_a, flags_l);
    return qd_python_nodes2dict(nodes);
}
