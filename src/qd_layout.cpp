// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_layout.hpp"
#include "qd_helpers_layout.hpp"
#include "qd_csv.hpp"
#include "qd_helpers_shared.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

/*!SECTION
Network layouts and mobility
SECTION!*/

/*!SECTION_DESC
A **layout** describes a radio network for channel simulation: the transmitters (Tx) and receivers (Rx), where they are
and how they move, which antenna each one has and which scenario family or scenario applies. The functions of this
section create layouts, store them in files, move the nodes along tracks and compute the channels of all Tx-Rx pairs.

**What a layout holds** ([[layout]]):

- The **Tx nodes** in `layout.tx` (base stations, access points) and the **Rx nodes** in `layout.rx` (user terminals,
  stations), each a [[layout_nodes]] table. A node has a name, a sector number, an antenna and one or more rows:
  positions with orientation, scenario family or scenario, and indoor state
- The **antennas** of the nodes and the simulation frequencies `layout.center_freq`
- The **link states** `layout.links` of one realization: LOS and indoor state, scenario and seeds of each Tx-Rx pair
  ([[layout_links]])

**Typical workflow** (for the channels of a TR 38.901 scenario family in one call, see [[get_channels_tr38901]]):

1. Create a layout: [[generate_layout]] from a preset of 3GPP TR 38.901, ITU-R M.2412 or 3GPP TR 37.885, or
   [[layout_csv_read]] from two CSV files; [[drop_terminals]] drops new UTs into the cells of the Tx nodes
2. Set the frequencies `layout.center_freq` (or give them to [[generate_layout]]) and the antennas ([[set_antenna]])
3. Optionally, move the nodes: [[generate_track]] creates tracks, [[set_orientation]] turns the antennas along the
   motion, [[sample_track]] gives the positions at given times; [[set_grip]] gives handheld UTs the grips of TR 38.901
   (antenna and orientation) and comes after the first two, which reset tilt and bank
4. Compute the channels with [[get_channels_layout]]
5. Store the layout with [[layout_csv_write]]

For more control, step 4 runs in three stages: [[init_link_states]] draws the link states, [[generate_rays]] the rays of
the [geometry-based stochastic model](cpp_api.html#sec-geometry-based-stochastic-model) (GBSM), and
[[get_channels_from_rays]] applies the antennas, the motion and the link gain. Between the stages, link states and rays
can be inspected or edited, [[attach_terminals]] selects the serving cell of each terminal, [[export_rays_qrt]] stores
the rays in a [QRT path file](formats.html#qrt), and [[get_link_lsp]] gives the large-scale parameters of the links.

**Antennas.** Each node has one antenna. [[set_antenna]] sets it from the arguments of [[generate_antenna]], from an
entry of a QDANT file, from an array or by the index of an antenna that the layout already has; in the CSV files,
antenna columns describe it. A node has one antenna for all bands or one per band. A node without an antenna uses the
generic antenna: two co-located isotropic elements with vertical and horizontal polarization.

**Terms**:

| Term | Meaning |
| --- | --- |
| Node | one transmitter (Tx node, `layout.tx`) or receiver (Rx node, `layout.rx`), identified by `name` and `sector`, with one antenna and one track |
| Site | the Tx nodes of one name, e.g. the three sectors of a base station; they share position and `scenario` value |
| Terminal | the Rx nodes of one name, e.g. the antenna panels of one device; they share their positions |
| Row | one position and orientation of a node, with the values that apply from there on (speed, `scenario`, indoor state) |
| Point drop, track | a node with one row (it stays, or moves along its direction with its speed) or with several rows (it moves along them) |
| Snapshot | one sample of the channel in time; without snapshot times, each row is one snapshot |
| Segment | the part of a track with one `scenario` value and indoor state; its ray data are valid only up to the limit of the path model ([[ssf_models]]), which the layout functions do not check (Notes of [[get_channels_from_rays]]) |
| Propagation link | one site, one terminal and one segment, with its own LOS and indoor state, LSPs and rays |
| Channel link | one Tx node and one Rx node; it applies their antennas to the rays of its propagation link, which the sectors of a site share |
| Scenario, family | a scenario is one conf file (e.g. `UMa_NLOS`), as in [Geometry-based stochastic model](cpp_api.html#sec-geometry-based-stochastic-model); a scenario family (e.g. `UMa`) holds the scenarios of one environment for the LOS and indoor states. The `scenario` value of a row is a family, which draws the states of each link, or a scenario, which fixes them |
| Wrap-around | copies (images) of the sites, displaced by `layout.wrap`, so that a cluster of cells tiles the plane; each link uses one image, see the Notes of [[layout]] |
| Screen | a rectangle on the map that stands for a blocker (a person, a vehicle) and attenuates the rays of nearby terminals (TR 38.901 blockage model B), see [[layout_screens]] |

**Conventions.** Angles are in radians in the classes and in degrees in the CSV files. Indices are 0-based, except
`i_antenna`, the antenna of a node, where 0 is the generic antenna and 1 the first antenna of the layout. Random values
follow from the seeds and the positions, not from the order of evaluation, the batches or the number of threads. The
file format is described in [Layout CSV files](formats.html#layout_csv).
SECTION_DESC!*/

/*!MD
# layout_nodes
The Tx nodes or the Rx nodes of a layout, as a table of flat arrays

- `layout.tx` holds the Tx nodes, `layout.rx` the Rx nodes. Per-node members have one entry per node, per-row members
  one per row; the members are the columns of the [Layout CSV files](formats.html#layout-csv-columns), with angles in
  rad
- The rows of node `i` are `offset(i)` to `offset(i+1) - 1` (the last node to the end), so each node has at least one
  row
- Optional members may be empty, with the meaning given below

## Attributes:<br>
| Attribute | Size | Description |
| --------- | ---- | ----------- |
| `std::vector<std::string> name` | `[n_node]` | Site or terminal name, 1 to 255 bytes, without comma, semicolon, quote and line break, and without leading or trailing blank |
| `arma::u32_vec sector` | `[n_node]` | Sector number; (`name`, `sector`) is unique |
| `arma::u32_vec i_antenna` | `[n_node]` | Antenna: 1-based index into the antenna lists of the layout, 0 = generic antenna |
| `arma::uvec offset` | `[n_node]` | First row of each node, 0-based |
| `arma::mat pos` | `[3, n_row]` | Positions in [m] |
| `arma::mat orientation` | `[3, n_row]` | Bank, tilt, heading in [rad] |
| `arma::mat direction` | `[2, n_row]` | Azimuth, elevation of travel in [rad]; NaN azimuth = along the orientation; NaN on all rows of a track; empty = all NaN |
| `arma::vec speed` | `[n_row]` | Speed in [m/s] from this row on; empty = 0 |
| `arma::vec time` | `[n_row]` | Time in [s]; NaN on all rows of a node = not given; empty = none |
| `std::vector<std::string> scenario` | `[n_row]` | Scenario family or conf name, "" = none; empty = none |
| `arma::s32_vec indoor` | `[n_row]` | -1 = draw, 0 outdoor, 1 building, 2 car, 3 residential building; empty = all -1 |
| `arma::s32_vec floor` | `[n_row]` | Floor number from 1, -1 = from z in m: round((z - 1.5) / 3) + 1 (3 m floor height), at least 1; a floor above 1000 is an error in a building; empty = all -1 |
| `arma::vec d2d_in` | `[n_row]` | Indoor 2D distance in [m], NaN = draw; empty = all NaN |
| `arma::mat clutter` | `[3, n_node]` | `d_clutter`, `r_clutter` and `h_clutter`, NaN = model default; empty = all NaN |
| `std::unordered_map<std::string, arma::vec> scenpar_override` | each `[n_node]` | Overrides of scenario parameters by key, NaN = none; `NumClusters` may be below the `NumClusters_min` of the conf |
| `arma::s64_vec seed` | `[n_node]` | Seed of the site, -1 = derived from the seed of the layout; empty = all -1 |
| `arma::u32_vec relative` | `[n_node]` | 1 = orientation relative to the direction of motion; empty = all 0 |
| `arma::u32_vec cell` | `[n_node]` | Tx nodes only: 0 = the site has no drop cells of its own ([[drop_terminals]]); empty = all 1 |
| `std::vector<std::string> extra_names` | `[n_extra]` | Names of unknown CSV columns |
| `std::vector<std::vector<std::string>> extra` | `[n_extra][n_row]` | Their cells as text |

## Member functions:<br>
| Function | Description |
| -------- | ----------- |
| `.n_node()` | Number of nodes |
| `.n_row()` | Number of rows of all nodes |
| `.n_row(i_node)` | Number of rows of one node (0-based, throws `std::invalid_argument` for an index outside the nodes) |
| `.is_valid()` | `std::string`: empty if the object is valid, else an error message; checks the sizes, `offset`, finite positions and orientations, names, ranges and the rules for `time`, `speed`, `direction`, `floor` and `d2d_in` of the [Layout CSV files](formats.html#layout-csv-columns) |

## See also:
- [[layout]] (the class that holds the Tx nodes and the Rx nodes)
- [[layout_csv_read]] (fills the members from a CSV file)
MD!*/

// ---- Validation ----

arma::uword quadriga_lib::layout_nodes::n_node() const { return (arma::uword)name.size(); }
arma::uword quadriga_lib::layout_nodes::n_row() const { return pos.n_cols; }
arma::uword quadriga_lib::layout_nodes::n_row(arma::uword i_node) const
{
    if (i_node >= offset.n_elem)
        throw std::invalid_argument("Input 'i_node' is out of range.");
    return (i_node + 1 < offset.n_elem ? offset[i_node + 1] : pos.n_cols) - offset[i_node];
}

std::string quadriga_lib::layout_nodes::is_valid() const
{
    const arma::uword nn = (arma::uword)name.size(), nr = pos.n_cols;
    if (sector.n_elem != nn || i_antenna.n_elem != nn || offset.n_elem != nn)
        return "Members 'name', 'sector', 'i_antenna' and 'offset' must have one entry per node.";
    if (pos.n_rows != 3 && pos.n_rows + nr != 0)
        return "Member 'pos' must have 3 rows.";
    if ((orientation.n_rows != 3 && orientation.n_rows + nr != 0) || orientation.n_cols != nr)
        return "Member 'orientation' must have 3 rows and one column per row of 'pos'.";
    if (!direction.is_empty() && (direction.n_rows != 2 || direction.n_cols != nr))
        return "Member 'direction' must be empty or have 2 rows and one column per row of 'pos'.";
    if ((!speed.is_empty() && speed.n_elem != nr) || (!time.is_empty() && time.n_elem != nr) ||
        (!d2d_in.is_empty() && d2d_in.n_elem != nr) || (!indoor.is_empty() && indoor.n_elem != nr) ||
        (!floor.is_empty() && floor.n_elem != nr) || (!scenario.empty() && scenario.size() != nr))
        return "Members 'speed', 'time', 'scenario', 'indoor', 'floor' and 'd2d_in' must be empty or have one entry per row.";
    if (!clutter.is_empty() && (clutter.n_rows != 3 || clutter.n_cols != nn))
        return "Member 'clutter' must be empty or have 3 rows and one column per node.";
    for (const auto &kv : scenpar_override)
        if (kv.second.n_elem != nn)
            return "Member 'scenpar_override' must have one entry per node for the key '" + kv.first + "'.";
    if ((!seed.is_empty() && seed.n_elem != nn) || (!relative.is_empty() && relative.n_elem != nn) || (!cell.is_empty() && cell.n_elem != nn))
        return "Members 'seed', 'relative' and 'cell' must be empty or have one entry per node.";
    if (extra.size() != extra_names.size())
        return "Members 'extra_names' and 'extra' must have the same length.";
    for (const auto &col : extra)
    {
        if (col.size() != nr)
            return "Each entry of 'extra' must have one cell per row.";
        for (const std::string &s : col)
            if (s.find_first_of("\r\n") != std::string::npos)
                return "The cells of 'extra' must not contain a line break.";
    }
    for (size_t e = 0; e < extra_names.size(); ++e)
        if (qd_layout::find_column(extra_names[e]) >= 0 || extra_names[e].find_first_of("\r\n") != std::string::npos ||
            std::count(extra_names.begin(), extra_names.end(), extra_names[e]) > 1)
            return "Member 'extra_names' must not repeat a name or a column of the format, and must not contain a line break ('" + extra_names[e] + "').";
    for (const auto &kv : scenpar_override)
        if (const std::string p = qd_layout::qd_scenpar_override_problem(kv.first); !p.empty())
            return "Member 'scenpar_override': " + p + ".";

    // Rows of the nodes
    if (nn == 0 && nr != 0)
        return "Member 'pos' has rows but there are no nodes.";
    for (arma::uword i = 0; i < nn; ++i)
        if ((i == 0 && offset[0] != 0) || (i > 0 && offset[i] <= offset[i - 1]) || offset[i] >= nr)
            return "Member 'offset' must start at the first row, increase strictly and stay within the rows.";
    if (!pos.is_finite())
        return "Member 'pos' must be finite.";
    if (!orientation.is_finite())
        return "Member 'orientation' must be finite.";

    // Names
    std::unordered_set<std::string> seen;
    for (arma::uword i = 0; i < nn; ++i)
    {
        if (name[i].empty() || name[i].size() > 255)
            return "Node names must have 1 to 255 bytes.";
        if (name[i].find_first_of(",;\"\r\n") != std::string::npos || qd_csv::is_blank(name[i].front()) || qd_csv::is_blank(name[i].back()))
            return "Node names must not contain a comma, semicolon, quote or line break, and must not start or end with a blank ('" + name[i] + "').";
        if (!seen.insert(std::to_string(sector[i]) + ":" + name[i]).second)
            return "The pair of name '" + name[i] + "' and sector " + std::to_string(sector[i]) + " is used by two nodes.";
    }

    // Values per row
    if (!direction.is_empty())
        for (arma::uword i = 0; i < direction.n_elem; ++i)
            if (std::isinf(direction[i]))
                return "Member 'direction' must not be infinite.";
    for (arma::uword r = 0; r < speed.n_elem; ++r)
        if (!std::isfinite(speed[r]) || speed[r] < 0.0)
            return "Member 'speed' must be finite and >= 0.";
    for (arma::uword r = 0; r < time.n_elem; ++r)
        if (std::isinf(time[r]))
            return "Member 'time' must be finite or NaN.";
    for (arma::uword r = 0; r < d2d_in.n_elem; ++r)
        if (std::isinf(d2d_in[r]) || d2d_in[r] < 0.0)
            return "Member 'd2d_in' must be NaN or >= 0.";
    for (arma::uword r = 0; r < indoor.n_elem; ++r)
        if (indoor[r] < -1 || indoor[r] > 3)
            return "Member 'indoor' must be -1, 0, 1, 2 or 3.";
    for (arma::uword r = 0; r < floor.n_elem; ++r)
        if (floor[r] != -1 && floor[r] < 1)
            return "Member 'floor' must be -1 or >= 1.";
    for (arma::uword r = 0; r < scenario.size(); ++r)
        if (scenario[r].find_first_of("/\\\r\n") != std::string::npos)
            return "Member 'scenario' must not contain a path separator or a line break ('" + scenario[r] + "').";
    for (arma::uword i = 0; i < seed.n_elem; ++i)
        if (seed[i] < -1)
            return "Member 'seed' must be >= -1.";
    for (arma::uword i = 0; i < relative.n_elem; ++i)
        if (relative[i] > 1)
            return "Member 'relative' must be 0 or 1.";
    for (arma::uword i = 0; i < cell.n_elem; ++i)
        if (cell[i] > 1)
            return "Member 'cell' must be 0 or 1.";

    // Per node
    for (arma::uword i = 0; i < nn; ++i)
    {
        const arma::uword first = offset[i], n = n_row(i), last = first + n;
        const std::string who = "Node '" + name[i] + "' (sector " + std::to_string(sector[i]) + "): ";

        bool has_time = false, has_nan_time = false, has_speed = false;
        for (arma::uword r = first; r < last && !time.is_empty(); ++r)
        {
            (std::isnan(time[r]) ? has_nan_time : has_time) = true;
            if (r > first && !std::isnan(time[r]) && !std::isnan(time[r - 1]) && !(time[r] > time[r - 1]))
                return who + "'time' must increase strictly.";
        }
        if (has_time && has_nan_time)
            return who + "'time' must be given on all rows or on none.";
        for (arma::uword r = first; r < last && !speed.is_empty(); ++r)
            has_speed = has_speed || speed[r] != 0.0;
        if (has_time && has_speed)
            return who + "must have either 'time' or 'speed', not both.";

        if (n == 1 && !relative.is_empty() && relative[i] == 1 && (direction.is_empty() || std::isnan(direction(0, first))))
            return who + "'relative' = 1 needs a 'direction' on a node with one row.";
        if (n > 1)
        {
            for (arma::uword r = first; r < last && !direction.is_empty(); ++r)
                if (!std::isnan(direction(0, r)))
                    return who + "a track must not have a 'direction'.";
            if (!has_time && has_speed)
                for (arma::uword r = first; r + 1 < last; ++r)
                    if (speed[r] == 0.0 && (pos(0, r) != pos(0, r + 1) || pos(1, r) != pos(1, r + 1) || pos(2, r) != pos(2, r + 1)))
                        return who + "rows " + std::to_string(r - first) + " and " + std::to_string(r - first + 1) +
                               " are at different positions, but 'speed' is 0 and there is no 'time'.";

            // The floor and the indoor distance change only where a segment starts
            for (arma::uword r = first + 1; r < last; ++r)
            {
                const bool same_segment = (scenario.empty() || scenario[r] == scenario[r - 1]) && (indoor.is_empty() || indoor[r] == indoor[r - 1]);
                if (same_segment && ((!floor.is_empty() && floor[r] != floor[r - 1]) ||
                                     (!d2d_in.is_empty() && !qd_layout::same_value(d2d_in[r], d2d_in[r - 1]))))
                    return who + "'floor' and 'd2d_in' can change only where 'scenario' or 'indoor' changes.";
            }
        }
    }
    return "";
}

// ---- Screens ----

/*!MD
# layout_screens
Rectangular screens on the map that block rays at the terminals

- People, vehicles and other objects near a terminal block some of its rays. `layout.screens` places them as
  rectangular screens (TR 38.901 clause 7.6.4.2, blockage model B); recommended sizes are in Table 7.6.4.2-5, e.g.
  0.3 × 1.7 m for a person or 4.8 × 1.4 m for a vehicle
- The Notes say which functions apply them, how they move and which rays they act on

## Attributes:<br>
| Attribute | Size | Description |
| --------- | ---- | ----------- |
| `arma::mat pos` | `[3, n_screen]` | Centers at time 0 in [m] |
| `arma::mat size` | `[2, n_screen]` | Width, height in [m], > 0 |
| `arma::vec speed` | `[n_screen]` | Speed in [m/s], >= 0; empty = 0 |
| `arma::vec direction` | `[n_screen]` | Azimuth of travel in [rad]; empty = 0 |
| `arma::vec range` | `[n_screen]` | Range in [m], > 0 (Notes); empty = Inf |

## Member functions:<br>
| Function | Description |
| -------- | ----------- |
| `.n_screen()` | Number of screens (columns of `pos`) |
| `.is_valid()` | `std::string`: empty if the object is valid, else an error message |

## Notes:
- **Applied by**: the channels of the layout ([[get_channels_layout]], [[get_channels_from_rays]]), [[attach_terminals]]
  with `"rsrp"` and [[export_rays_qrt]], to each ray with [[screen_loss]]; the coupling-gain attachment ignores them
- **Motion**: each screen moves on a straight horizontal line: from `pos` at time 0 by `speed` · t toward the azimuth
  `direction`
- **Time**: a snapshot has the screens at its time: `times`, else the row time of the terminal (from `time`, or from the
  arc length and `speed`; 0 without); `"rsrp"` takes the time of the first row
- **Rays**: the screens act at the Rx end of each link (the terminals). LOS rays arrive from the Tx; NLOS and GR rays
  use their last-bounce scatterer as source where the rays have scatterers (`"drift"`, or rays from [[generate_rays]]
  with `"scatterers"`), else the plane wave of the TR
- **Range**: the largest distance from the terminal at which a screen acts. The loss falls slowly with the distance,
  e.g. 6 dB at 100 m for a vehicle on the ray at 30 GHz; a finite value leaves out distant screens to save time (about
  45 ns per ray, screen and snapshot), at the cost of their loss
- **Uplink**: the layout channels are downlink channels; their reverse ([[channel_reverse]]) has the screens at the
  terminal as well
- **Storage**: [[layout_csv_write]] writes them to a CSV file of their own
  ([Layout CSV files](formats.html#layout-csv-screens))

## See also:
- [[layout]] (holds the screens)
- [[screen_loss]] (the loss of one link)
MD!*/

arma::uword quadriga_lib::layout_screens::n_screen() const { return pos.n_cols; }

std::string quadriga_lib::layout_screens::is_valid() const
{
    const arma::uword n = pos.n_cols;
    if (pos.is_empty() && size.is_empty() && speed.is_empty() && direction.is_empty() && range.is_empty())
        return "";
    if (pos.n_rows != 3)
        return "Member 'pos' must have 3 rows.";
    if (size.n_rows != 2 || size.n_cols != n)
        return "Member 'size' must have 2 rows and one column per screen.";
    const std::pair<const arma::vec *, const char *> opt[3] = {{&speed, "speed"}, {&direction, "direction"}, {&range, "range"}};
    for (const auto &o : opt)
        if (!o.first->is_empty() && o.first->n_elem != n)
            return "Member '" + std::string(o.second) + "' must be empty or have one entry per screen.";
    if (!pos.is_finite())
        return "Member 'pos' must be finite.";
    if (!size.is_finite() || arma::any(arma::vectorise(size) <= 0.0))
        return "Member 'size' must be finite and > 0.";
    if (!speed.is_finite() || arma::any(speed < 0.0))
        return "Member 'speed' must be finite and >= 0.";
    if (!direction.is_finite())
        return "Member 'direction' must be finite.";
    if (range.has_nan() || arma::any(range <= 0.0))
        return "Member 'range' must be > 0 (Inf allowed).";
    return "";
}

// ---- Layout ----

/*!MD
# layout
Class for a network layout: Tx and Rx nodes, antennas, frequencies and link states

- Holds the Tx nodes `tx` and the Rx nodes `rx` (each a [[layout_nodes]] table), the antennas they use, the simulation
  frequencies and the link states of one realization
- Created by [[generate_layout]] or [[layout_csv_read]], stored by [[layout_csv_write]]; the section introduction
  describes the model

## Attributes:<br>
| Attribute | Size | Description |
| --------- | ---- | ----------- |
| `std::string name` | string | Name of the layout; not stored in the CSV files |
| `layout_nodes tx`, `layout_nodes rx` | | Tx nodes (BS, AP) and Rx nodes (UT, STA) |
| `layout_links links` | | Link states of the current realization, see [[layout_links]] |
| `arma::sword seed` | scalar | Seed of the layout, -1 = not set |
| `arma::vec center_freq` | `[n_freq]` | Simulation frequencies (bands) in [Hz], strictly ascending |
| `std::vector<std::vector<arrayant<double>>> antenna` | `[n_antenna][0, 1 or n_freq]` | Evaluated arrays, one for all bands or one per band; empty = not evaluated |
| `std::vector<std::string> antenna_cols` | `[n_col]` | Names of the antenna columns of the lines in `antenna_args` |
| `std::vector<std::vector<std::string>> antenna_args` | `[n_antenna][0, 1 or n_freq]` | Antenna descriptions, one line for all bands or one per band (see Notes) |
| `arma::mat wrap` | `[2, 1]` or `[2, 2]` | Lattice vectors of the wrap-around in [m], one per column (see Notes); empty = none |
| `arma::umat pairing` | `[2, n_pair]` | Site index and terminal index of the linked pairs, 0-based; empty = all pairs |
| `layout_screens screens` | | Blockage screens near the terminals, see [[layout_screens]]; empty = none |

## Member functions:<br>
| Function | Description |
| -------- | ----------- |
| `.n_antenna()` | Number of antennas: length of `antenna_args`, or of `antenna` if there are no descriptions |
| `.eval_antennas(center_freq)` | Generates the arrays of `antenna` that are not evaluated yet; a frequency list in [Hz] (optional; finite, positive, strictly ascending) replaces `center_freq` and regenerates all (see Notes) |
| `.is_valid()` | `std::string`: empty if the object is valid, else an error message (see Notes) |

## Notes:
- **Antenna descriptions**: a line of `antenna_args` holds the cells of the antenna columns `antenna_cols` as in the
  [Layout CSV files](formats.html#layout-csv-antennas). Nodes with equal lines share one antenna; `i_antenna` of a node
  is its 1-based index, 0 the generic antenna. No line or an empty line is an array without description (array form of
  [[set_antenna]]); a line without antenna type is a band that is not set yet
- **Evaluation** (`eval_antennas`): a line for all bands is generated once per band at its frequency, so that an array
  spaced in wavelengths keeps its spacing (an array of co-located elements is stored once for all bands, unless it has
  a `grip`, whose loss depends on the band); a line of a band at the frequency of that band; a `qdant` line is read as
  stored. Until an antenna is evaluated (its entry of `antenna` holds no arrays, or an array without elements), its
  nodes use the generic antenna, except `ula` and `3GPP` arrays and antennas with a `grip`, which the channel
  functions and [[attach_terminals]] reject. Throws for a band without description and for an array spaced in
  wavelengths or an antenna with a `grip` in a layout without frequencies
- **New frequencies** (`eval_antennas` with a list): arrays without description are kept; the new list must fit them:
  the same number of bands and, for a band that holds such an array, the same frequency
- **Wrap-around**: a cluster of a few rings of sites is finite, so the cells at its edge lack the interferers that
  surround them in a large network. With `wrap`, the cluster is repeated periodically by the lattice vectors, and each
  link uses the copy (image) of its site nearest to the first position of the terminal, kept for the whole track, which
  the channel generation treats as a site of its own (TR 38.901 Table 7.8-1: geographical distance based wrapping;
  clause 7.5, step 1). Every terminal then has neighbors on all sides, as in the middle of a network. One vector
  repeats the cluster along one direction, e.g. along a road
- **Wrap vectors**: two vectors form a reduced basis,
  $0 \le a_1 \cdot a_2 \le \min(\lvert a_1 \rvert^2, \lvert a_2 \rvert^2) / 2$, so that $\pm a_1$, $\pm a_2$ and
  $\pm(a_1 - a_2)$ are the shortest lattice vectors
- **Validity** (`is_valid()`): checks both node tables and `links`, the values that the nodes of one site or terminal
  share ([Layout CSV files](formats.html#layout-csv-rows)), the antenna lists (a node with a band that is not set is
  reported), the frequencies, `wrap`, `pairing` and `screens`

## See also:
- [[layout_nodes]] (the Tx nodes and the Rx nodes)
- [[layout_links]] (link states)
- [[layout_screens]] (blockage screens)
- [[get_link_lsp]] (large-scale parameters of the links)
- [[layout_csv_read]], [[layout_csv_write]] (load and store a layout)
- [[set_antenna]] (sets the antennas of nodes)
MD!*/

arma::uword quadriga_lib::layout::n_antenna() const
{
    return antenna_args.empty() ? (arma::uword)antenna.size() : (arma::uword)antenna_args.size();
}

namespace
{
// Equal positions, and for a site also equal values of the shared members, row by row, of all nodes with one name
std::string qd_check_groups(const quadriga_lib::layout_nodes &N, bool is_site)
{
    size_t n_group = 0;
    const std::vector<size_t> group = qd_layout::site_of_node(N, &n_group);
    std::vector<size_t> first(n_group, (size_t)-1);
    for (size_t i = 0; i < group.size(); ++i)
    {
        if (first[group[i]] == (size_t)-1)
        {
            first[group[i]] = i;
            continue;
        }
        const size_t a = first[group[i]];
        const std::string who = "Nodes '" + N.name[i] + "' (sectors " + std::to_string(N.sector[a]) + " and " + std::to_string(N.sector[i]) + "): ";
        const arma::uword na = N.n_row(a), nb = N.n_row(i), oa = N.offset[a], ob = N.offset[i];
        if (na != nb)
            return who + "must have the same number of rows.";
        for (arma::uword r = 0; r < na; ++r)
        {
            if (N.pos(0, oa + r) != N.pos(0, ob + r) || N.pos(1, oa + r) != N.pos(1, ob + r) || N.pos(2, oa + r) != N.pos(2, ob + r))
                return who + "must have equal positions in each row.";
            // The first node stands for the motion of all nodes with its name
            const bool diff_speed = !N.speed.is_empty() && N.speed[oa + r] != N.speed[ob + r];
            const bool diff_time = !N.time.is_empty() && !qd_layout::same_value(N.time[oa + r], N.time[ob + r]);
            const bool diff_dir = !N.direction.is_empty() && (!qd_layout::same_value(N.direction(0, oa + r), N.direction(0, ob + r)) ||
                                                              !qd_layout::same_value(N.direction(1, oa + r), N.direction(1, ob + r)));
            if (diff_speed || diff_time || diff_dir)
                return who + "must have equal 'speed', 'time' and 'direction' in each row.";
            const bool diff_scenario = !N.scenario.empty() && N.scenario[oa + r] != N.scenario[ob + r];
            const bool diff_indoor = !N.indoor.is_empty() && N.indoor[oa + r] != N.indoor[ob + r];
            const bool diff_floor = !N.floor.is_empty() && N.floor[oa + r] != N.floor[ob + r];
            const bool diff_d2d = !N.d2d_in.is_empty() && !qd_layout::same_value(N.d2d_in[oa + r], N.d2d_in[ob + r]);
            if (diff_scenario || (!is_site && (diff_indoor || diff_floor || diff_d2d)))
                return who + (is_site ? "must have equal 'scenario'." : "must have equal 'scenario', 'indoor', 'floor' and 'd2d_in'.");
        }
        if (is_site)
        {
            for (int k = 0; k < 3 && !N.clutter.is_empty(); ++k)
                if (!qd_layout::same_value(N.clutter(k, a), N.clutter(k, i)))
                    return who + "must have equal 'clutter'.";
            for (const auto &kv : N.scenpar_override)
                if (!qd_layout::same_value(kv.second[a], kv.second[i]))
                    return who + "must have equal 'scenpar_override' for the key '" + kv.first + "'.";
            if (!N.seed.is_empty() && N.seed[a] != N.seed[i])
                return who + "must have equal 'seed'.";
            if (!N.cell.is_empty() && N.cell[a] != N.cell[i])
                return who + "must have equal 'cell'.";
        }
    }
    return "";
}
} // namespace

std::string quadriga_lib::layout::is_valid() const
{
    std::string msg = tx.is_valid();
    if (!msg.empty())
        return "tx: " + msg;
    msg = rx.is_valid();
    if (!msg.empty())
        return "rx: " + msg;
    msg = links.is_valid();
    if (!msg.empty())
        return "links: " + msg;
    if (!rx.cell.is_empty())
        return "rx: Member 'cell' is a member of the Tx side and must be empty.";
    if (!(msg = qd_check_groups(tx, true)).empty())
        return "tx: " + msg;
    if (!(msg = qd_check_groups(rx, false)).empty())
        return "rx: " + msg;
    if (!(msg = screens.is_valid()).empty())
        return "screens: " + msg;

    // The scenario of a Tx site is constant along its rows
    for (arma::uword i = 0; i < tx.n_node(); ++i)
        for (arma::uword r = tx.offset[i] + 1; r < tx.offset[i] + tx.n_row(i) && !tx.scenario.empty(); ++r)
            if (tx.scenario[r] != tx.scenario[r - 1])
                return "tx: Node '" + tx.name[i] + "': the scenario of a Tx site must be constant along its rows.";

    // Antennas
    const arma::uword n_ant = n_antenna(), n_freq = center_freq.n_elem;
    for (arma::uword i = 0; i < tx.i_antenna.n_elem; ++i)
        if (tx.i_antenna[i] > n_ant)
            return "tx: Member 'i_antenna' is larger than the number of antennas.";
    for (arma::uword i = 0; i < rx.i_antenna.n_elem; ++i)
        if (rx.i_antenna[i] > n_ant)
            return "rx: Member 'i_antenna' is larger than the number of antennas.";
    if (!antenna_args.empty() && !antenna.empty() && antenna_args.size() != antenna.size())
        return "Members 'antenna' and 'antenna_args' must have the same length.";
    for (arma::uword i = 0; i < center_freq.n_elem; ++i)
        if (!std::isfinite(center_freq[i]) || center_freq[i] <= 0.0 || (i > 0 && !(center_freq[i] > center_freq[i - 1])))
            return "Member 'center_freq' must be finite, positive and strictly ascending.";
    for (const auto &lines : antenna)
        if (!lines.empty() && lines.size() != 1 && lines.size() != n_freq)
            return "Each entry of 'antenna' must have 0, 1 or n_freq arrays.";
    {
        std::unordered_set<std::string> cols;
        for (const std::string &c : antenna_cols)
        {
            const int id = qd_layout::find_column(c);
            if (id < qd_layout::c_center_freq || !cols.insert(c).second)
                return "Member 'antenna_cols' must hold names of antenna columns, each once ('" + c + "').";
        }
    }
    // The lines of an antenna are valid for their types, as the reader checks the antenna columns; one line has no
    // frequency, n_freq lines carry the frequencies of center_freq; an empty line is an evaluated array, a line
    // without type a band without description
    int ci[qd_layout::n_col];
    std::fill(ci, ci + qd_layout::n_col, -1);
    std::string header;
    for (size_t j = 0; j < antenna_cols.size(); ++j)
        ci[qd_layout::find_column(antenna_cols[j])] = (int)j, header += (j == 0 ? "" : ",") + antenna_cols[j];
    auto user = [&](size_t a) // The first node that uses antenna a (0-based), for the messages
    {
        for (const layout_nodes *N : {&tx, &rx})
            for (arma::uword i = 0; i < N->i_antenna.n_elem; ++i)
                if (N->i_antenna[i] == a + 1)
                    return std::string(N == &tx ? "tx: " : "rx: ") + "Node '" + N->name[i] + "' (sector " + std::to_string(N->sector[i]) + "): its antenna ";
        return std::string("Member 'antenna_args': an entry that no node uses ");
    };
    auto has_arrays = [&](size_t a) // The evaluated arrays of an antenna without description are there
    {
        return antenna.empty() || (!antenna[a].empty() && std::all_of(antenna[a].begin(), antenna[a].end(), [](const arrayant<double> &x) { return x.n_elements() != 0; }));
    };
    for (size_t a = 0; a < antenna_args.size(); ++a)
    {
        const auto &lines = antenna_args[a];
        if (lines.size() > 1 && lines.size() != n_freq)
            return "Each entry of 'antenna_args' must have 0, 1 or n_freq lines.";
        if ((lines.empty() || (lines.size() == 1 && lines[0].empty())) && !has_arrays(a))
            return user(a) + "has neither an antenna line nor an evaluated array.";
        for (size_t i = 0; i < lines.size(); ++i)
        {
            if (lines[i].empty())
            {
                if (lines.size() > 1 && !antenna.empty() && (antenna[a].size() != n_freq || antenna[a][i].n_elements() == 0))
                    return user(a) + "has an evaluated array at the band " + qd_num::format_message(center_freq[i]) +
                           " Hz, but 'antenna' does not hold it.";
                continue;
            }
            std::string freq_cell, type_cell;
            try
            {
                if (lines[i].find_first_of("\r\n") != std::string::npos)
                    throw std::runtime_error("the line contains a line break");
                if (antenna_cols.empty())
                    throw std::runtime_error("the line has cells, but there are no antenna columns");
                const qd_csv::table T = qd_csv::parse(header + "\n" + lines[i] + "\n", "antenna line");
                if (T.n_rows() == 1)
                {
                    qd_layout::check_antenna_cells(T, 0, ci);
                    if (ci[qd_layout::c_center_freq] >= 0)
                        freq_cell = std::string(T.cell(0, (size_t)ci[qd_layout::c_center_freq]));
                    if (ci[qd_layout::c_antenna] >= 0)
                        type_cell = std::string(T.cell(0, (size_t)ci[qd_layout::c_antenna]));
                }
                else if (!qd_csv::trim(lines[i]).empty())
                    throw std::runtime_error("the line is a comment");
            }
            catch (const std::exception &e)
            {
                return "Member 'antenna_args' has a line that is not valid ('" + lines[i] + "'): " + e.what();
            }
            double f = 0.0;
            const bool has_f = !freq_cell.empty() && qd_csv::parse_number(freq_cell, f) == qd_csv::number_status::ok;
            if (lines.size() > 1 && !(has_f && qd_layout::same_freq(f, center_freq[i])))
                return "Member 'antenna_args': the 'center_freq' of the antenna line " + std::to_string(i) + " must be the frequency " +
                       std::to_string(i) + " of 'center_freq' (one line per frequency).";
            if (lines.size() == 1 && !freq_cell.empty())
                return "Member 'antenna_args': the 'center_freq' of a single antenna line must be empty (the line applies to all frequencies).";
            if (type_cell.empty() && lines.size() > 1)
                return user(a) + "has no description for the band " + qd_num::format_message(center_freq[i]) + " Hz; set it with set_antenna.";
            if (type_cell.empty())
                return user(a) + "has a line without antenna type.";
            if (type_cell == "none")
                return user(a) + "has a line of the type 'none', which is not stored as a line ('i_antenna' = 0 is no antenna).";
        }
    }
    if (antenna_args.empty())
        for (size_t a = 0; a < antenna.size(); ++a)
            if (!has_arrays(a))
                return user(a) + "has neither an antenna line nor an evaluated array.";
    if (seed < -1)
        return "Member 'seed' must be >= -1.";

    // Lattice vectors and pairs
    if (!wrap.is_empty())
    {
        if (wrap.n_rows != 2 || (wrap.n_cols != 1 && wrap.n_cols != 2) || !wrap.is_finite())
            return "Member 'wrap' must be finite with 2 rows and 1 or 2 columns.";
        const double a = std::hypot(wrap(0, 0), wrap(1, 0));
        if (a == 0.0)
            return "Member 'wrap' must not have a zero vector.";
        if (wrap.n_cols == 2)
        {
            const double b = std::hypot(wrap(0, 1), wrap(1, 1)), det = wrap(0, 0) * wrap(1, 1) - wrap(1, 0) * wrap(0, 1);
            if (!(std::abs(det) > 1.0e-9 * a * b))
                return "Member 'wrap' must have linearly independent columns.";
            // A reduced basis: then +-a1, +-a2 and +-(a1 - a2) are the nearest lattice points, and qd_wrap_nearest
            // finds the nearest image of a link by a local search
            const double dot = wrap(0, 0) * wrap(0, 1) + wrap(1, 0) * wrap(1, 1), m = std::min(a * a, b * b);
            if (dot < -1.0e-3 * m || dot > 0.5 * m * (1.0 + 1.0e-3))
                return "Member 'wrap' must have columns a1, a2 with 0 <= a1.a2 <= min(|a1|^2, |a2|^2) / 2, so that +-a1, +-a2 and +-(a1 - a2) are the "
                       "nearest images: replace a2 by -a2 if a1.a2 < 0, or by a2 - a1 if a1.a2 is too large.";
        }
    }
    if (!pairing.is_empty())
    {
        size_t n_site = 0, n_terminal = 0;
        qd_layout::site_of_node(tx, &n_site), qd_layout::site_of_node(rx, &n_terminal);
        if (pairing.n_rows != 2)
            return "Member 'pairing' must have 2 rows.";
        std::unordered_set<unsigned long long> pairs;
        for (arma::uword k = 0; k < pairing.n_cols; ++k)
        {
            if (pairing(0, k) >= n_site || pairing(1, k) >= n_terminal)
                return "Member 'pairing' has an index outside the sites or terminals.";
            if (!pairs.insert((unsigned long long)pairing(0, k) * n_terminal + pairing(1, k)).second)
                return "Member 'pairing' must not list a pair twice.";
        }
    }
    return "";
}

// ---- Antennas ----

namespace
{
using namespace qd_layout;
using qd_ant = quadriga_lib::arrayant<double>;
constexpr size_t cf = (size_t)c_center_freq; // Offset of the antenna columns in 'antenna_cells'

// Source of the array of one band: entry >= 0 is the array 'band' of layout.antenna[entry] before the call; -1 = none
// (not evaluated); -2 = the array given to set_antenna; -3 - k = the generated array k
struct qd_slot
{
    long entry = -1, band = 0;
};
inline bool qd_is_set(const qd_slot &s) { return s.entry != -1; }

// The antenna lists of a layout while they change: the text, and where the array of each band comes from
struct qd_ant_state
{
    std::vector<double> freq;
    std::vector<std::string> cols;
    std::vector<std::vector<std::string>> args; // [n_antenna][0, 1 or n_freq]
    std::vector<std::vector<qd_slot>> slots;    // [n_antenna][0, 1 or n_freq]
};

qd_ant_state qd_state_of(const quadriga_lib::layout &L)
{
    qd_ant_state S;
    S.freq.assign(L.center_freq.begin(), L.center_freq.end());
    S.cols = L.antenna_cols;
    const size_t n = (size_t)L.n_antenna();
    S.args = L.antenna_args;
    S.args.resize(n);
    S.slots.resize(n);
    for (size_t i = 0; i < n && i < L.antenna.size(); ++i)
    {
        S.slots[i].resize(L.antenna[i].size());
        for (size_t b = 0; b < L.antenna[i].size(); ++b)
            if (L.antenna[i][b].n_elements() != 0)
                S.slots[i][b] = {(long)i, (long)b};
    }
    return S;
}

// Kind of an antenna line: an evaluated array (empty line), a description, or a band without a description (no type)
enum
{
    k_array,
    k_text,
    k_missing
};
int qd_line_kind(const std::string &line, const std::vector<std::string> &cols)
{
    if (line.empty())
        return k_array;
    return parse_antenna_line(line, cols)[c_antenna - cf].empty() ? k_missing : k_text;
}

// True if all elements are at one position
bool qd_colocated(const qd_ant &a)
{
    const arma::mat &p = a.element_pos;
    for (arma::uword c = 1; c < p.n_cols; ++c)
        if (p(0, c) != p(0, 0) || p(1, c) != p(1, 0) || p(2, c) != p(2, 0))
            return false;
    return true;
}

// Sizes and ranges of the antenna lists that the functions of this section need; "" if they fit
std::string qd_check_lists(const quadriga_lib::layout &L)
{
    const size_t n = (size_t)L.n_antenna(), nf = L.center_freq.n_elem;
    if (!L.antenna_args.empty() && !L.antenna.empty() && L.antenna_args.size() != L.antenna.size())
        return "Members 'antenna' and 'antenna_args' must have the same length.";
    for (const quadriga_lib::layout_nodes *N : {&L.tx, &L.rx})
    {
        if (N->i_antenna.n_elem != N->name.size())
            return "Member 'i_antenna' must have one entry per node.";
        for (arma::uword i = 0; i < N->i_antenna.n_elem; ++i)
            if (N->i_antenna[i] > n)
                return "Member 'i_antenna' is larger than the number of antennas.";
    }
    for (size_t i = 0; i < nf; ++i)
        if (!std::isfinite(L.center_freq[i]) || L.center_freq[i] <= 0.0 || (i > 0 && !(L.center_freq[i] > L.center_freq[i - 1])))
            return "Member 'center_freq' must be finite, positive and strictly ascending.";
    for (size_t j = 0; j < L.antenna_cols.size(); ++j)
        if (find_column(L.antenna_cols[j]) < c_center_freq || std::count(L.antenna_cols.begin(), L.antenna_cols.end(), L.antenna_cols[j]) > 1)
            return "Member 'antenna_cols' must hold names of antenna columns, each once.";
    for (const auto &lines : L.antenna_args)
        if (lines.size() > 1 && lines.size() != nf)
            return "Each entry of 'antenna_args' must have 0, 1 or n_freq lines.";
    for (const auto &arrays : L.antenna)
        if (arrays.size() > 1 && arrays.size() != nf)
            return "Each entry of 'antenna' must have 0, 1 or n_freq arrays.";
    return "";
}

// The array of an antenna line at a frequency (NaN = the default of generate_antenna)
qd_ant qd_generate(const std::string &line, const std::vector<std::string> &cols, double freq)
{
    int ci[n_col];
    std::fill(ci, ci + n_col, -1);
    std::string header;
    for (size_t j = 0; j < cols.size(); ++j)
        ci[find_column(cols[j])] = (int)j, header += (j == 0 ? "" : ",") + cols[j];
    const qd_csv::table T = qd_csv::parse(header + "\n" + line + "\n", "antenna line");
    if (T.n_rows() != 1)
        throw std::invalid_argument("The antenna line '" + line + "' is not valid.");
    check_antenna_cells(T, 0, ci);
    auto has = [&](int id) { return ci[id] >= 0 && !T.cell(0, (size_t)ci[id]).empty(); };
    if (!has(c_antenna))
        throw std::invalid_argument("The antenna line '" + line + "' has no antenna type.");
    const std::string type(T.cell(0, (size_t)ci[c_antenna]));
    if (antenna_type_mask(type) == t_qdant)
    {
        const arma::uword id = has(c_qdant_id) ? (arma::uword)T.get_double(0, (size_t)ci[c_qdant_id]) : 1;
        const std::string fn(T.cell(0, (size_t)ci[c_qdant_file]));
        try
        {
            return quadriga_lib::qdant_read<double>(fn, {id})[0];
        }
        catch (const std::invalid_argument &e) // An entry that the file does not have
        {
            throw std::invalid_argument("QDANT file '" + fn + "': " + e.what());
        }
    }
    auto num = [&](int id) { return has(id) ? T.get_double(0, (size_t)ci[id]) : NAN; };
    auto vec = [&](int id) { return has(id) ? arma::vec(T.get_list(0, (size_t)ci[id])) : arma::vec(); };
    auto mat = [&](int id) { return has(id) ? T.get_matrix(0, (size_t)ci[id]) : arma::mat(); };
    const arma::vec panel = vec(c_panel), pol = vec(c_pol), ports = vec(c_ports), locations = vec(c_locations);
    return quadriga_lib::generate_antenna<double>(type, num(c_res), freq, vec(c_element), panel, vec(c_spacing), pol, ports,
                                                  mat(c_steer), vec(c_device_size), locations, has(c_grip) ? (arma::uword)num(c_grip) : 0,
                                                  qd_ant(), qd_flags({{"combine", has(c_apply_weights) && num(c_apply_weights) != 0.0}}));
}

// Number of pattern samples of the grid of a generated antenna; a QDANT file counts as large
double qd_grid_points(const std::string &line, const std::vector<std::string> &cols)
{
    const antenna_cells a = parse_antenna_line(line, cols);
    const std::string &type = a[c_antenna - cf];
    if (antenna_type_mask(type) == t_qdant)
        return 1.0e6;
    double res = NAN;
    if (qd_csv::parse_number(a[c_res - cf], res, true) != qd_csv::number_status::ok || !(res > 0.0))
        res = type == "iso" || type == "omni" || type == "xpol" ? 10.0 : 1.0; // Defaults of generate_antenna
    res = std::min(std::max(res, 0.1), 90.0);
    return (std::floor(360.0 / res) + 1.0) * (std::floor(180.0 / res) + 1.0);
}

// Generates the arrays of the described bands that have none. 'strict': a band without a description, an array band
// without its array, and an array spaced in wavelengths or a grip without a frequency throw; else they stay without an
// array (the last two are deferred until a frequency is set). A single line with a grip has one array per band, also
// for co-located elements, since the loss depends on the band. 'only': the marked entries, nullptr = all. 'who': the
// node that the messages name for each entry
void qd_eval(qd_ant_state &S, std::vector<qd_ant> &gen, bool strict, const std::vector<char> *only, const std::vector<std::string> &who)
{
    const size_t nf = S.freq.size(), n = S.args.size();
    auto band_text = [&](size_t b) { return "the band " + qd_num::format_message(S.freq[b]) + " Hz"; };
    auto fail = [&](size_t i, const std::string &m) { throw std::invalid_argument(who[i] + ": " + m); };
    struct job
    {
        size_t entry, line, band;
        bool all; // A single line for all bands, generated at the first band
        qd_ant out;
    };
    std::vector<job> jobs;
    for (size_t i = 0; i < n; ++i)
    {
        if (only != nullptr && !(*only)[i])
            continue;
        const std::vector<std::string> &lines = S.args[i];
        std::vector<qd_slot> &sl = S.slots[i];
        const bool all_set = !sl.empty() && std::all_of(sl.begin(), sl.end(), qd_is_set);
        if (lines.empty() || (lines.size() == 1 && lines[0].empty()))
        {
            if (strict && !all_set)
                fail(i, "the antenna has neither an antenna line nor an evaluated array.");
            continue;
        }
        if (lines.size() == 1)
        {
            if (qd_line_kind(lines[0], S.cols) == k_missing)
            {
                if (strict)
                    fail(i, "the antenna line has no antenna type.");
                continue;
            }
            const bool grip = has_grip(parse_antenna_line(lines[0], S.cols));
            if (all_set && (sl.size() == nf || (sl.size() == 1 && !grip)))
                continue;
            sl.clear();
            if (grip && nf == 0) // The loss depends on the band: no generation at the default frequency
            {
                if (strict)
                    fail(i, "the antenna has a grip loss, which depends on the band, but the layout has no frequency; set 'center_freq'.");
                continue;
            }
            jobs.push_back({i, 0, 0, true, qd_ant()});
            continue;
        }
        if (lines.size() != nf)
        {
            if (strict)
                fail(i, "the antenna must have 0, 1 or n_freq lines.");
            continue;
        }
        if (sl.size() != nf)
            sl.assign(nf, qd_slot());
        for (size_t b = 0; b < nf; ++b)
        {
            const int kind = qd_line_kind(lines[b], S.cols);
            if (kind == k_array && strict && !qd_is_set(sl[b]))
                fail(i, band_text(b) + " is an evaluated array, but there is no array for it.");
            else if (kind == k_missing && strict)
                fail(i, "there is no antenna for " + band_text(b) + "; set it with set_antenna.");
            else if (kind == k_text && !qd_is_set(sl[b]))
                jobs.push_back({i, b, b, false, qd_ant()});
        }
    }

    // The errors of the jobs are kept and the one of the first failing job is thrown after the loop, so that the
    // message does not depend on the threads
    auto run = [&](std::vector<job> &J)
    {
        // Serial cost of a job, measured (g++-12 -O3, Ryzen 9 5950X): about 7 us plus 20 ns per pattern sample of
        // one element; parallel runs are 1.1 to 1.8 times faster from about 20 us of serial work (2x was reached in
        // single runs only: the generation is bound by memory allocation). Elements are not counted here.
        double work_us = 0.0;
        for (const job &x : J)
            work_us += 7.0 + 0.02 * qd_grid_points(S.args[x.entry][x.line], S.cols);
        std::vector<std::string> err(J.size());
        std::vector<char> bad(J.size(), 0); // 1 = std::invalid_argument, 2 = other
        qd_batch_loop(J.size(), J.size() >= 2 && work_us >= 20.0, "Antenna", [&](size_t j)
                      {
            try
            {
                J[j].out = qd_generate(S.args[J[j].entry][J[j].line], S.cols, nf == 0 ? NAN : S.freq[J[j].band]);
            }
            catch (const std::invalid_argument &e)
            {
                bad[j] = 1, err[j] = e.what();
            }
            catch (const std::exception &e)
            {
                bad[j] = 2, err[j] = e.what();
            } });
        for (size_t j = 0; j < J.size(); ++j)
            if (bad[j] != 0)
            {
                const std::string m = who[J[j].entry] + ": " + (J[j].all ? "" : band_text(J[j].band) + ": ") + err[j];
                if (bad[j] == 1)
                    throw std::invalid_argument(m);
                throw std::runtime_error(m);
            }
    };
    auto store = [&](job &x)
    {
        S.slots[x.entry][x.band] = {-3 - (long)gen.size(), 0};
        gen.push_back(std::move(x.out));
    };

    // A single line is generated at the first band; the other bands follow if the elements are not co-located
    run(jobs);
    std::vector<job> more;
    for (job &x : jobs)
    {
        if (!x.all)
        {
            store(x);
            continue;
        }
        const unsigned mask = antenna_type_mask(parse_antenna_line(S.args[x.entry][0], S.cols)[c_antenna - cf]);
        const bool colocated = qd_colocated(x.out);
        if (nf == 0 && !colocated && (mask & (t_ula | t_3gpp)) != 0)
        {
            if (strict)
                fail(x.entry, "the element spacing is given in wavelengths, but the layout has no frequency; set 'center_freq'.");
            continue;
        }
        const bool grip = has_grip(parse_antenna_line(S.args[x.entry][0], S.cols));
        S.slots[x.entry].assign(nf <= 1 || ((colocated || mask == t_qdant) && !grip) ? 1 : nf, qd_slot());
        store(x);
        for (size_t b = 1; b < S.slots[x.entry].size(); ++b)
            more.push_back({x.entry, 0, b, false, qd_ant()});
    }
    run(more);
    for (job &x : more)
        store(x);
}

// Writes the state into the layout: the text, the frequencies and the arrays (moved where they are used once)
void qd_commit(quadriga_lib::layout &L, qd_ant_state &S, std::vector<qd_ant> &gen, const qd_ant *given)
{
    std::vector<std::vector<unsigned>> uses(L.antenna.size());
    for (size_t i = 0; i < L.antenna.size(); ++i)
        uses[i].assign(L.antenna[i].size(), 0);
    for (const auto &sl : S.slots)
        for (const qd_slot &s : sl)
            if (s.entry >= 0)
                ++uses[(size_t)s.entry][(size_t)s.band];
    std::vector<std::vector<qd_ant>> A(S.args.size());
    bool any = false;
    for (size_t i = 0; i < S.args.size(); ++i)
    {
        if (std::none_of(S.slots[i].begin(), S.slots[i].end(), qd_is_set))
            continue; // Not evaluated
        A[i].resize(S.slots[i].size());
        for (size_t b = 0; b < S.slots[i].size(); ++b)
        {
            const qd_slot &s = S.slots[i][b];
            if (s.entry >= 0)
            {
                qd_ant &src = L.antenna[(size_t)s.entry][(size_t)s.band];
                if (--uses[(size_t)s.entry][(size_t)s.band] == 0)
                    A[i][b] = std::move(src);
                else
                    A[i][b] = src;
            }
            else if (s.entry == -2)
                A[i][b] = *given;
            else if (s.entry <= -3)
                A[i][b] = std::move(gen[(size_t)(-3 - s.entry)]);
        }
        any = true;
    }
    L.antenna = any ? std::move(A) : std::vector<std::vector<qd_ant>>();
    L.center_freq = arma::vec(S.freq);
    L.antenna_cols = S.cols;
    L.antenna_args = S.args;
}

// The antenna columns 'cols' and those that the cells 'need' use, in the order of the table
std::vector<std::string> qd_cols_with(const std::vector<std::string> &cols, const antenna_cells &need)
{
    bool in[n_antenna_col] = {};
    for (const std::string &c : cols)
        in[(size_t)find_column(c) - cf] = true;
    std::vector<std::string> out;
    for (size_t k = 0; k < (size_t)n_antenna_col; ++k)
        if (in[k] || !need[k].empty())
            out.push_back(column_of((int)(cf + k)).name);
    return out;
}

// Description of a node in messages, e.g. "Tx node 'BS1', sector 0"
std::string qd_node_text(const quadriga_lib::layout_nodes &N, size_t n, bool rx)
{
    return std::string(rx ? "Rx" : "Tx") + " node '" + N.name[n] + "', sector " + std::to_string(N.sector[n]);
}

// The node that the messages about each antenna entry name: the first that uses it, Tx nodes first; 'where' replaces
// the description of the nodes of a side (nullptr = qd_node_text)
std::vector<std::string> qd_who(const quadriga_lib::layout &L, const std::vector<arma::u32> ia[2], size_t n_antenna,
                                const std::vector<std::string> *const where[2])
{
    std::vector<std::string> who(n_antenna);
    for (int s = 0; s < 2; ++s)
        for (size_t n = 0; n < ia[s].size(); ++n)
            if (ia[s][n] != 0 && who[ia[s][n] - 1].empty())
                who[ia[s][n] - 1] = where[s] != nullptr && n < where[s]->size() ? (*where[s])[n] : qd_node_text(s == 0 ? L.tx : L.rx, n, s == 1);
    for (std::string &w : who)
        if (w.empty())
            w = "An antenna that no node uses";
    return who;
}

// Sets the antenna of the nodes 'i_node' of one side to the description 'cells', to the array 'given' or, with both
// nullptr, to none, for all bands (freq NaN) or for one band. The antenna of each node is decoded into its lines and
// arrays, the picked nodes get their new antenna, and the table is encoded again as the reader does: equal descriptions
// (lines without arrays) share one entry, an antenna with arrays stays shared by the nodes that shared it, entries are
// numbered in order of first use (Tx nodes first), and unused entries disappear. eval_mode: 0 = no evaluation, 1 = the
// entries that had arrays before or hold the given array, 2 = all entries not evaluated yet. 'entry' (one per node of
// the side, 1-based, 0 = none) replaces 'cells' and 'given': the picked nodes get these entries of the layout, or with
// a band, that band of them
void qd_set_antenna(quadriga_lib::layout &L, const antenna_cells *cells, const qd_ant *given, bool rx,
                    const quadriga_lib::uint_list &i_node, double freq, int eval_mode, const std::vector<arma::u32> *entry = nullptr)
{
    std::string msg = qd_check_lists(L);
    if (!msg.empty())
        throw std::invalid_argument("Input 'layout' is not valid: " + msg);
    if (!std::isnan(freq) && !(std::isfinite(freq) && freq > 0.0))
        throw std::invalid_argument("Input 'center_freq' must be positive and finite, or NaN.");
    const size_t n_node = (size_t)(rx ? L.rx : L.tx).n_node();
    std::vector<char> picked(n_node, i_node.vec().is_empty() ? 1 : 0);
    for (arma::uword v : i_node.vec())
    {
        if (v >= n_node)
            throw std::invalid_argument("Input 'i_node' has an index outside the nodes of the " + std::string(rx ? "Rx" : "Tx") + " side.");
        picked[(size_t)v] = 1;
    }

    qd_ant_state S = qd_state_of(L);
    std::vector<char> had_arrays(S.args.size());
    for (size_t i = 0; i < S.args.size(); ++i)
        had_arrays[i] = std::any_of(S.slots[i].begin(), S.slots[i].end(), qd_is_set);

    // Columns of the new line, and center_freq for one line per band
    {
        antenna_cells need = cells != nullptr ? *cells : antenna_cells();
        if (!std::isnan(freq))
            need[0] = "f", need[c_antenna - cf] = "a"; // The generic antenna of other bands is an xpol line
        const std::vector<std::string> cols = qd_cols_with(S.cols, need);
        rewrite_antenna_lines(S.args, S.cols, cols);
        S.cols = cols;
    }

    // The band: a frequency of the list, or a new one, which the antennas with one line per band do not describe yet
    long band = -1;
    if (!std::isnan(freq))
    {
        for (size_t b = 0; b < S.freq.size(); ++b)
            if (same_freq(S.freq[b], freq))
                band = (long)b;
        if (band < 0 && entry != nullptr)
            throw std::invalid_argument("Input 'center_freq' must be one of the frequencies of the layout.");
        if (band < 0)
        {
            const size_t n_old = S.freq.size(), p = (size_t)(std::upper_bound(S.freq.begin(), S.freq.end(), freq) - S.freq.begin());
            S.freq.insert(S.freq.begin() + (long)p, freq);
            antenna_cells missing;
            missing[0] = qd_num::format(freq);
            for (size_t i = 0; i < S.args.size(); ++i)
            {
                std::vector<std::string> &lines = S.args[i];
                std::vector<qd_slot> &sl = S.slots[i];
                if (lines.size() > 1)
                {
                    lines.insert(lines.begin() + (long)p, join_antenna_line(missing, S.cols));
                    if (sl.size() == n_old)
                        sl.insert(sl.begin() + (long)p, qd_slot());
                }
                else if (lines.size() == 1 && !lines[0].empty() && !sl.empty())
                {
                    // One line for all bands: kept if its array holds for every band (co-located without a grip, or read
                    // from a file)
                    const antenna_cells a = parse_antenna_line(lines[0], S.cols);
                    const bool qdant = antenna_type_mask(a[c_antenna - cf]) == t_qdant;
                    if (!(sl.size() == 1 && sl[0].entry >= 0 && !has_grip(a) &&
                          (qdant || qd_colocated(L.antenna[(size_t)sl[0].entry][(size_t)sl[0].band]))))
                        sl.clear();
                }
            }
            band = (long)p;
        }
    }
    const size_t nf = S.freq.size();

    // The new antenna of the picked nodes whose antenna was 'a' (1-based, 0 = none). One band: the antenna of the node
    // turned into one line (or array) per band, then the band replaced
    struct value
    {
        std::vector<std::string> lines;
        std::vector<qd_slot> slots;
        bool want = false; // Evaluated in eval_mode 1
    };
    // Band b of the antenna 'a' (1-based, 0 = none) as a line (or array) of that band
    auto band_of = [&](size_t a, size_t b, std::string &line, qd_slot &slot)
    {
        static const std::vector<std::string> no_lines;
        static const std::vector<qd_slot> no_slots;
        const std::vector<std::string> &old = a == 0 ? no_lines : S.args[a - 1];
        const std::vector<qd_slot> &old_sl = a == 0 ? no_slots : S.slots[a - 1];
        line.clear(), slot = qd_slot();
        if (old.size() == nf && nf > 1) // One line per band
        {
            line = old[b];
            slot = old_sl.size() == nf ? old_sl[b] : qd_slot();
            return;
        }
        if (a != 0)
            slot = old_sl.size() == 1 ? old_sl[0] : (old_sl.size() == nf ? old_sl[b] : qd_slot());
        if (a != 0 && (old.empty() || old[0].empty())) // One array for all bands
            return;
        antenna_cells m; // One line for all bands, or the generic antenna: an xpol line, as the channel functions use it
        if (a != 0)
            m = parse_antenna_line(old[0], S.cols);
        else
            m[c_antenna - cf] = "xpol";
        m[0] = qd_num::format(S.freq[b]);
        line = join_antenna_line(m, S.cols);
    };
    auto compose = [&](size_t a, size_t e)
    {
        value v;
        v.want = given != nullptr;
        if (band < 0)
        {
            if (cells != nullptr)
                v.lines.push_back(join_antenna_line(*cells, S.cols));
            else if (given != nullptr)
                v.slots.push_back({-2, 0});
            return v;
        }
        v.want = v.want || (a != 0 && had_arrays[a - 1]);
        v.lines.assign(nf, std::string()), v.slots.assign(nf, qd_slot());
        for (size_t b = 0; b < nf; ++b)
            band_of(a, b, v.lines[b], v.slots[b]);
        if (entry != nullptr)
        {
            band_of(e, (size_t)band, v.lines[(size_t)band], v.slots[(size_t)band]);
            v.want = v.want || had_arrays[e - 1];
        }
        else if (cells != nullptr)
        {
            antenna_cells m = *cells;
            m[0] = qd_num::format(S.freq[(size_t)band]);
            v.lines[(size_t)band] = join_antenna_line(m, S.cols), v.slots[(size_t)band] = qd_slot();
        }
        else
            v.lines[(size_t)band].clear(), v.slots[(size_t)band] = {-2, 0};
        if (nf == 1) // The only band: one line without frequency, or the array
        {
            if (v.lines[0].empty())
                v.lines.clear();
            else
            {
                antenna_cells m = parse_antenna_line(v.lines[0], S.cols);
                m[0].clear();
                v.lines[0] = join_antenna_line(m, S.cols);
            }
        }
        return v;
    };

    // Encoding in the order of the nodes, Tx first; 'origin' identifies an antenna with arrays
    qd_ant_state T;
    T.freq = S.freq, T.cols = S.cols;
    std::vector<char> want;
    std::map<std::string, arma::u32> index, done;
    auto n_set = [](const std::vector<qd_slot> &sl) { return std::count_if(sl.begin(), sl.end(), qd_is_set); };
    auto encode = [&](value v, const std::string &origin) -> arma::u32
    {
        if (v.lines.empty() && v.slots.empty())
            return 0;
        const bool text = !v.lines.empty() && std::none_of(v.lines.begin(), v.lines.end(), [](const std::string &l) { return l.empty(); });
        std::string key = text ? "t" : origin;
        for (size_t b = 0; text && b < v.lines.size(); ++b)
            key += "\n" + v.lines[b];
        const auto it = index.find(key);
        if (it == index.end())
        {
            T.args.push_back(std::move(v.lines)), T.slots.push_back(std::move(v.slots)), want.push_back(v.want);
            return index[key] = (arma::u32)T.args.size();
        }
        const size_t t = it->second - 1; // The same description: the arrays of the more evaluated one
        if (n_set(v.slots) > n_set(T.slots[t]))
            T.slots[t] = std::move(v.slots);
        want[t] = want[t] || v.want;
        return it->second;
    };
    std::vector<arma::u32> ia[2];
    for (int s = 0; s < 2; ++s)
    {
        const arma::u32_vec &old = (s == 0 ? L.tx : L.rx).i_antenna;
        for (arma::uword n = 0; n < old.n_elem; ++n)
        {
            arma::u32 a = old[n];
            bool pick = (s == 1) == rx && picked[n];
            const arma::u32 e = pick && entry != nullptr ? (*entry)[n] : 0;
            if (pick && entry != nullptr && band < 0) // An entry for all bands: as if the node had it
                a = e, pick = false;
            const std::string origin = pick ? (band < 0 ? "n" : "c" + std::to_string(a) + "e" + std::to_string(e)) : "o" + std::to_string(a);
            const auto it = done.find(origin);
            if (it != done.end())
                ia[s].push_back(it->second);
            else if (!pick && a == 0)
                ia[s].push_back(done[origin] = 0);
            else
                ia[s].push_back(done[origin] = encode(pick ? compose(a, e) : value{S.args[a - 1], S.slots[a - 1], had_arrays[a - 1] != 0}, origin));
        }
    }
    const std::vector<std::string> cols = used_antenna_cols(T.args, T.cols);
    rewrite_antenna_lines(T.args, T.cols, cols);
    T.cols = cols;

    std::vector<qd_ant> gen;
    const std::vector<std::string> *const where[2] = {nullptr, nullptr};
    if (eval_mode != 0)
        qd_eval(T, gen, false, eval_mode == 1 ? &want : nullptr, qd_who(L, ia, T.args.size(), where));
    qd_commit(L, T, gen, given);
    L.tx.i_antenna = arma::u32_vec(ia[0]);
    L.rx.i_antenna = arma::u32_vec(ia[1]);
}
} // namespace

void qd_layout::eval_antennas(quadriga_lib::layout &L, const arma::vec &center_freq_new, const std::vector<std::string> *where_tx,
                              const std::vector<std::string> *where_rx)
{
    const std::string msg = qd_check_lists(L);
    if (!msg.empty())
        throw std::invalid_argument("The layout is not valid: " + msg);
    qd_ant_state S = qd_state_of(L);
    const std::vector<arma::u32> ia[2] = {std::vector<arma::u32>(L.tx.i_antenna.begin(), L.tx.i_antenna.end()),
                                          std::vector<arma::u32>(L.rx.i_antenna.begin(), L.rx.i_antenna.end())};
    const std::vector<std::string> *const where[2] = {where_tx, where_rx};
    const std::vector<std::string> who = qd_who(L, ia, S.args.size(), where);
    if (!center_freq_new.is_empty())
    {
        for (arma::uword i = 0; i < center_freq_new.n_elem; ++i)
            if (!std::isfinite(center_freq_new[i]) || center_freq_new[i] <= 0.0 || (i > 0 && !(center_freq_new[i] > center_freq_new[i - 1])))
                throw std::invalid_argument("Input 'center_freq' must be finite, positive and strictly ascending.");
        const size_t nf = center_freq_new.n_elem;
        for (size_t i = 0; i < S.args.size(); ++i) // All checks first: a failing call changes nothing
        {
            const std::vector<std::string> &lines = S.args[i];
            const std::string nfs = "Input 'center_freq' has " + std::to_string(nf) + " frequencies; " + who[i] + ": the antenna has ";
            const bool no_lines = lines.empty() || (lines.size() == 1 && lines[0].empty());
            if (no_lines && S.slots[i].size() > 1 && S.slots[i].size() != nf)
                throw std::invalid_argument(nfs + "evaluated arrays for " + std::to_string(S.slots[i].size()) + " bands.");
            if (!no_lines && lines.size() > 1 && lines.size() != nf)
                throw std::invalid_argument(nfs + "one line for each of " + std::to_string(lines.size()) + " bands.");
            if (lines.size() < 2 && !(no_lines && S.slots[i].size() > 1))
                continue;
            // One array or line per band: a line must name the new frequency of its band, an array keeps the old one
            for (size_t b = 0; b < nf; ++b)
            {
                double f = 0.0;
                const bool array = no_lines || lines[b].empty();
                const std::string cell = array ? std::string() : parse_antenna_line(lines[b], S.cols)[0];
                if (!array && (qd_csv::parse_number(cell, f) != qd_csv::number_status::ok || !same_freq(f, center_freq_new[b])))
                    throw std::invalid_argument("Entry " + std::to_string(b) + ": Input 'center_freq' does not match; " + who[i] +
                                                ": the antenna has the band '" + cell + "'.");
                if (array && !same_freq(S.freq[b], center_freq_new[b]))
                    throw std::invalid_argument("Entry " + std::to_string(b) + ": Input 'center_freq' does not match; " + who[i] +
                                                ": the antenna has an evaluated array at the band " + qd_num::format_message(S.freq[b]) + " Hz.");
            }
        }
        for (size_t i = 0; i < S.args.size(); ++i) // The lines are generated again; evaluated arrays stay
        {
            const std::vector<std::string> &lines = S.args[i];
            std::vector<qd_slot> &sl = S.slots[i];
            if (lines.size() == 1 && !lines[0].empty())
                sl.clear();
            for (size_t b = 0; lines.size() > 1 && b < lines.size() && b < sl.size(); ++b)
                if (!lines[b].empty())
                    sl[b] = qd_slot();
        }
        S.freq.assign(center_freq_new.begin(), center_freq_new.end());
    }
    std::vector<qd_ant> gen;
    qd_eval(S, gen, true, nullptr, who);
    qd_commit(L, S, gen, nullptr);
}

void quadriga_lib::layout::eval_antennas(const double_list &center_freq_new)
{
    qd_layout::eval_antennas(*this, center_freq_new.vec(), nullptr, nullptr);
}

/*!MD
# set_antenna
Set the antenna of layout nodes from the arguments of generate_antenna, a QDANT file, an array, or by index

- Sets the antenna of Tx nodes or Rx nodes from the arguments of [[generate_antenna]] or from an entry of a QDANT file
  (first form), from an array (second form), e.g. a measured pattern read with [[qdant_read]], or to antennas that the
  layout already has, by their index (third form)
- Without `center_freq`, the antenna applies to all bands; with `center_freq`, it is the antenna of that band
- The first form stores an antenna description, which [[layout_csv_write]] writes as antenna columns (a QDANT file as a
  reference, without a copy); the second form stores the array, which the writer exports to a QDANT file

## Declarations:
```
void quadriga_lib::set_antenna(
    quadriga_lib::layout &layout,
    const std::string &type,
    const std::unordered_map<std::string, arma::mat> &args = {},
    const flag_list &flags = {},
    const uint_list &i_node = {},
    double center_freq = NAN);

void quadriga_lib::set_antenna(
    quadriga_lib::layout &layout,
    const arrayant<double> &array,
    const flag_list &flags = {},
    const uint_list &i_node = {},
    double center_freq = NAN);

void quadriga_lib::set_antenna(
    quadriga_lib::layout &layout,
    const uint_list &i_antenna,
    const flag_list &flags = {},
    const uint_list &i_node = {},
    double center_freq = NAN);
```

## Inputs:
- **`layout`** — Layout, updated in place; its antenna lists must fit its nodes and frequencies
- **`type`** — Antenna type of [[generate_antenna]], e.g. `3GPP`, `dipole`; a QDANT file, i.e. a name ending in `.qdant`
  (any case), absolute or relative to the current folder; or `none` (no antenna, for all bands, without `args`)
- **`args`** *(optional)* — Arguments of [[generate_antenna]] by name, with the meaning given there: `res`,
  `center_freq`, `element`, `panel`, `spacing`, `pol`, `ports`, `steer`, `device_size`, `locations`, `grip` as
  numbers, vectors or matrices in the shapes given there (`steer`: one matrix for all panels), `apply_weights` as
  0 or 1; a name that the type does not use throws; `pattern` is not available (an array built with it is set with the
  second form); `center_freq` here is the same as the argument. For a QDANT file only `id`, the 1-based entry of the
  file (default 1)
- **`array`** — Valid single-frequency array
- **`i_antenna`** — Antenna entries of the layout, 1-based as `i_antenna` of the nodes, 0 = generic antenna; one value
  for all picked nodes or one per node in the order of `i_node`; empty: 0
- **`flags`** *(optional)* — Options ([usage notes](cpp_api.html#sec-general-usage-notes)); default: none
  - `"rx"`: set the antenna of Rx nodes (`layout.rx`); without it, of Tx nodes (`layout.tx`)
  - `"noeval"`: do not generate the antennas now; the nodes of new antennas use the generic antenna until
    `layout.eval_antennas()` is called, except the antennas listed under **Evaluation** in [[layout]]; without it, all
    antennas of the layout that are not evaluated yet are generated; only with an antenna type or a QDANT file
- **`i_node`** *(optional)* — Indices of the Tx nodes or Rx nodes chosen by the flag `"rx"`, 0-based; empty: all of them
- **`center_freq`** *(optional)* — Band in [Hz], positive; NaN: one antenna for all bands. Third form: a band of the
  layout, which the nodes take from the given entries

## Example:
```
quadriga_lib::layout L = quadriga_lib::layout_csv_read("tx.csv", "rx.csv");
quadriga_lib::set_antenna(L, "3GPP", {{"panel", {4, 4, 1, 2}}, {"pol", {3}}}, {}, {}, 3.5e9);
quadriga_lib::set_antenna(L, "measured/handset.qdant", {{"id", {2}}}, "rx");
quadriga_lib::set_antenna(L, quadriga_lib::qdant_read<double>("handset.qdant")[0], "rx");
quadriga_lib::set_antenna(L, arma::uvec{2}, "rx", {0, 1});
```

## Notes:
- **Bands**: with `center_freq`, only that band of the antenna of the nodes is set. A frequency that is not in
  `layout.center_freq` is added; the other bands of the nodes keep their antenna (nodes on the generic antenna keep it
  as an `xpol` line), and nodes that shared the old entry keep it. Until all bands of a node are set,
  `layout.is_valid()` reports it
- **Bands set one by one**: such a node keeps one line per band, also when the lines are equal, so a band added later is
  reported as not set for it. In a layout with one band, the line of a node set for that band also covers bands added
  later
- **Antenna lists**: after the call, equal descriptions share one entry, entries are numbered in order of first use (Tx
  nodes first), and entries that no node uses are removed, so `i_antenna` of other nodes can change
- **Deferred evaluation**: an array spaced in wavelengths (`ula`, `3GPP` with several element positions) or an antenna
  with a `grip` in a layout without frequencies is generated only when a frequency is set; until then, the channel
  functions and [[attach_terminals]] reject its nodes. An antenna with a `grip` has one array per band, also when its
  elements are co-located
- **QDANT file**: stored as a normalized absolute path; [[layout_csv_write]] writes it relative to the CSV file. The
  array is used as stored, not rescaled to the frequency of a band. A missing or unreadable file throws
  `std::runtime_error`; with `"noeval"`, an entry that the file does not have throws when the antennas are evaluated
- **Index form**: with `center_freq`, that band of the antenna of each node becomes the band of its entry, copied as in
  the other forms; the generic antenna (0) applies to all bands only. A node listed twice in `i_node` with different
  entries throws. In C++, a brace list such as `{2}` also builds a `std::string` and makes the call ambiguous, and so
  does a literal `0` or `{}` with only two arguments; pass a number, a variable, an `arma::uvec` or a `uint_list`, e.g.
  `uint_list(0)` or `arma::uvec{0}` to reset nodes to the generic antenna
- A failed call leaves the layout unchanged
- **Grips** (TR 38.901 clause 7.6.14.2): [[set_grip]] draws them for the terminals of a layout and sets their
  orientations; `grip` in `args` gives the chosen nodes one grip

## See also:
- [[generate_antenna]] (the meaning of the arguments)
- [[set_grip]] (draws UT grips)
- [[qdant_read]] (reads the entries of a QDANT file)
- [[layout]] (the antenna lists and the member function `eval_antennas`)
- [[layout_csv_write]] (writes the lines and exports the arrays)
MD!*/

void quadriga_lib::set_antenna(quadriga_lib::layout &layout, const std::string &type, const std::unordered_map<std::string, arma::mat> &args,
                               const flag_list &flags, const uint_list &i_node, double center_freq)
{
    flags.check({"rx", "noeval"});
    const bool rx = flags.has("rx"), evaluate = !flags.has("noeval");
    // A file name ending in ".qdant" selects the QDANT type with that file
    std::string suffix = type.size() > 6 ? type.substr(type.size() - 6) : std::string();
    std::transform(suffix.begin(), suffix.end(), suffix.begin(), [](unsigned char c) { return (char)std::tolower(c); });
    if (suffix == ".qdant")
    {
        arma::uword id = 1;
        for (const auto &kv : args)
        {
            if (kv.first != "id")
                throw std::invalid_argument("Input 'args': a QDANT file takes only 'id' ('" + kv.first + "').");
            const arma::mat &v = kv.second;
            if (v.n_elem != 1 || !(v[0] >= 1.0 && v[0] <= 2147483647.0 && std::floor(v[0]) == v[0]))
                throw std::invalid_argument("Input 'args': 'id' must be an integer between 1 and 2147483647.");
            id = (arma::uword)v[0];
        }
        std::error_code ec;
        if (!std::filesystem::is_regular_file(type, ec))
            throw std::runtime_error("QDANT file '" + type + "' does not exist or is not a file.");
        if (!std::ifstream(type, std::ios::binary).good())
            throw std::runtime_error("QDANT file '" + type + "' cannot be read.");
        antenna_cells cells; // The cells that layout_csv_read composes for this file
        cells[c_antenna - cf] = "qdant";
        cells[c_qdant_file - cf] = std::filesystem::absolute(type).lexically_normal().generic_string();
        cells[c_qdant_id - cf] = std::to_string(id);
        qd_set_antenna(layout, &cells, nullptr, rx, i_node, center_freq, evaluate ? 2 : 0);
        return;
    }
    const unsigned mask = antenna_type_mask(type);
    if (mask == 0 || mask == t_qdant)
        throw std::invalid_argument("Input 'type' must be an antenna type of generate_antenna, a QDANT file or 'none' ('" + type + "').");
    antenna_cells cells;
    cells[c_antenna - cf] = type;
    double freq = center_freq;
    auto cell_text = [](const arma::mat &M) // Rows joined by ';', the values of a row by ','
    {
        std::string s;
        for (arma::uword r = 0; r < M.n_rows; ++r)
            for (arma::uword c = 0; c < M.n_cols; ++c)
                s += (c == 0 ? (r == 0 ? "" : ";") : ",") + qd_num::format(M(r, c));
        return s;
    };
    std::vector<std::string> keys;
    for (const auto &kv : args)
        keys.push_back(kv.first);
    std::sort(keys.begin(), keys.end());
    for (const std::string &key : keys)
    {
        const arma::mat &v = args.at(key);
        auto fail = [&](const std::string &what) { throw std::invalid_argument("Input 'args': '" + key + "' must be " + what + "."); };
        if (key == "center_freq")
        {
            if (v.n_elem != 1)
                fail("a scalar");
            if (!std::isnan(v[0]) && !std::isnan(center_freq))
                throw std::invalid_argument("Inputs 'center_freq' and 'args' must not both give 'center_freq'.");
            if (!std::isnan(v[0]))
                freq = v[0];
            continue;
        }
        if (key == "pattern")
            throw std::invalid_argument("Input 'args': 'pattern' is not available; an array built from a pattern is set with the array form of set_antenna.");
        const int id = find_column(key);
        if (id < c_res)
            throw std::invalid_argument("Input 'args' has the unknown argument '" + key + "'.");
        if ((column_of(id).antenna_types & mask) == 0)
            throw std::invalid_argument("Input 'args': the argument '" + key + "' is not used by the antenna type '" + type + "'.");
        if (v.is_empty())
            continue;
        std::string &cell = cells[(size_t)id - cf];
        switch (column_of(id).kind)
        {
        case col_kind::number:
            if (v.n_elem != 1)
                fail("a scalar");
            cell = qd_num::format(v[0]);
            break;
        case col_kind::flag:
            if (v.n_elem != 1 || (v[0] != 0.0 && v[0] != 1.0))
                fail("0 or 1");
            cell = v[0] == 1.0 ? "1" : "0";
            break;
        case col_kind::integer:
            if (v.n_elem != 1 || !(v[0] >= column_of(id).lo && v[0] <= column_of(id).hi && std::floor(v[0]) == v[0]))
                fail("an integer from " + qd_num::format_message(column_of(id).lo) + " to " + qd_num::format_message(column_of(id).hi));
            cell = qd_num::format(v[0]);
            break;
        case col_kind::matrix:
            cell = cell_text(v);
            break;
        default: // Lists
            if (!v.is_vec())
                fail("a vector");
            if (column_of(id).kind == col_kind::int_list)
                for (double x : v)
                    if (!(x >= 0.0 && x <= 4294967295.0 && std::floor(x) == x))
                        fail("a vector of non-negative integers");
            cell = cell_text(arma::mat(arma::vectorise(v)).t());
        }
    }
    if (mask == t_none && !std::isnan(freq))
        throw std::invalid_argument("Input 'center_freq': the antenna type 'none' applies to all bands.");
    qd_set_antenna(layout, mask == t_none ? nullptr : &cells, nullptr, rx, i_node, freq, evaluate ? 2 : 0);
}

void quadriga_lib::set_antenna(quadriga_lib::layout &layout, const arrayant<double> &array, const flag_list &flags, const uint_list &i_node, double center_freq)
{
    flags.check({"rx"});
    const bool rx = flags.has("rx");
    const std::string msg = array.is_valid();
    if (!msg.empty())
        throw std::invalid_argument("Input 'array' is not valid: " + msg);
    qd_set_antenna(layout, nullptr, &array, rx, i_node, center_freq, 1);
}

void quadriga_lib::set_antenna(quadriga_lib::layout &layout, const uint_list &i_antenna, const flag_list &flags, const uint_list &i_node, double center_freq)
{
    flags.check({"rx"});
    const bool rx = flags.has("rx");
    const arma::uvec &ia = i_antenna.vec(), &in = i_node.vec();
    const arma::uword n_node = (rx ? layout.rx : layout.tx).n_node(), n_sel = in.is_empty() ? n_node : in.n_elem;
    if (ia.n_elem > 1 && ia.n_elem != n_sel)
        throw std::invalid_argument(n_sel <= 1 ? std::string("Input 'i_antenna' must have 0 or 1 entries for one node.")
                                               : "Input 'i_antenna' must have 0, 1 or " + std::to_string(n_sel) + " entries (one per node).");
    for (arma::uword v : ia)
        if (v > layout.n_antenna())
            throw std::invalid_argument("Input 'i_antenna' has an entry larger than the number of antennas (" + std::to_string(layout.n_antenna()) + ").");
    if (!std::isnan(center_freq) && (ia.is_empty() || arma::any(ia == 0)))
        throw std::invalid_argument("Input 'i_antenna': the generic antenna (0) applies to all bands.");
    std::vector<arma::u32> entry(n_node, 0);
    std::vector<char> seen(n_node, 0);
    for (arma::uword k = 0; k < n_sel; ++k)
        if (const arma::uword n = in.is_empty() ? k : in[k]; n < n_node) // An index outside the nodes throws below
        {
            const arma::u32 e = ia.is_empty() ? 0 : (arma::u32)ia[ia.n_elem == 1 ? 0 : k];
            if (seen[n] && entry[n] != e)
                throw std::invalid_argument("Input 'i_node' lists the node " + std::to_string(n) + " twice with different entries.");
            entry[n] = e, seen[n] = 1;
        }
    qd_set_antenna(layout, nullptr, nullptr, rx, i_node, center_freq, 1, &entry);
}

/*!MD
# set_grip
Draw a grip for each terminal of a layout and set its 3GPP-UT antenna and orientation

- Draws one of the grips of TR 38.901 clause 7.6.14.2 for each terminal (the Rx nodes of one name): none, one hand,
  dual hand, or head and one hand. The antenna of its nodes becomes a `3GPP-UT` handheld with the loss of that grip
  ([[generate_antenna]]), and optionally its tilt and bank become those that the TR assumes for the grip
- One antenna line for all bands: all bands of a terminal have the same grip, each band the losses of its frequency
- Returns the grip of each Rx node

## Declaration:
```
arma::uvec quadriga_lib::set_grip(
    quadriga_lib::layout &layout,
    const std::unordered_map<std::string, arma::mat> &args = {},
    const uint_list &i_node = {},
    const double_list &share = {},
    const flag_list &flags = {},
    arma::sword seed = -1);
```

## Inputs:
- **`layout`** — Layout, updated in place
- **`args`** *(optional)* — Arguments of the `3GPP-UT` antenna by name, as in [[set_antenna]], e.g.
  `{{"locations", {1, 7, 3, 5}}}`; without `grip` and `center_freq`
- **`i_node`** *(optional)* — Rx node indices, 0-based; all nodes with the name of a given node are set; empty: all
- **`share`** *(optional)* — Weights of no grip, one hand, dual hand, and head and one hand, 4 values >= 0 with a
  positive sum, normalized; empty: 0.1, 0.522, 0.261, 0.117 (Table 7.6.14.2-1: 90 % with a grip, of these 58 %, 29 %,
  13 %); e.g. `{0, 0, 1, 0}` gives all terminals the dual-hand grip
- **`flags`** *(optional)* — Options ([usage notes](cpp_api.html#sec-general-usage-notes)); default: none
  - `"fixed"`: the orientations of the nodes stay unchanged; without it, tilt and bank of the grip on all rows of
    the nodes, heading kept
- **`seed`** *(optional)* — Seed >= 0; -1 = `layout.seed` if it is set, else the system random device

## Output:
- **`grip`** — Grip of each Rx node, 0 = none, 1 = one hand, 2 = dual hand, 3 = head and one hand, `[n_rx_node]`;
  nodes that the call does not set report the grip of their antenna line (of the first band), 0 if it has none

## Example:
```
// UT side spatial non-stationarity of TR 38.901 Table 7.8-6C, config A
auto layout = quadriga_lib::generate_layout("UMi", 10, {7e9}, {}, {}, {}, {}, {}, {}, {},
                                            {}, {}, {}, 1);
arma::uvec grip = quadriga_lib::set_grip(layout, {{"locations", {1, 7, 3, 5}}});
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
  throw (the message names the input `grip` of generate_antenna); grip 0 has no loss and works at any frequency. In a layout
  without frequencies, the antennas are generated when a frequency is set
- **Device**: the losses belong to the handheld of clause 7.3 (15 cm × 7 cm); another `device_size` keeps the losses of
  each location
- Replaces the antennas of the chosen terminals. Antennas and orientations are not part of the link states: call it
  before [[attach_terminals]] with the flag `"rsrp"` and before the channel stage; existing `layout.links` stay valid
- **Order**: [[generate_track]] and [[set_orientation]] reset tilt and bank, so call set_grip after them; like
  [[set_antenna]], it also generates the other antennas of the layout that are not evaluated yet
- A failed call leaves the layout unchanged

## See also:
- [[generate_antenna]] (the grip losses)
- [[set_antenna]] (sets one antenna, also with a fixed grip)
- [[set_orientation]] (orientation from the motion)
MD!*/

arma::uvec quadriga_lib::set_grip(quadriga_lib::layout &layout, const std::unordered_map<std::string, arma::mat> &args, const uint_list &i_node,
                                  const double_list &share, const flag_list &flags, arma::sword seed)
{
    flags.check({"fixed"});
    const bool orientation = !flags.has("fixed");
    if (args.count("grip"))
        throw std::invalid_argument("Input 'args' must not hold 'grip'; set_grip draws it.");
    if (args.count("center_freq"))
        throw std::invalid_argument("Input 'args' must not hold 'center_freq'; the antenna applies to all bands.");
    const arma::vec &w_in = share.vec();
    if (!w_in.is_empty() && w_in.n_elem != 4)
        throw std::invalid_argument("Input 'share' must have 4 entries (no grip, one hand, dual hand, head and one hand).");
    const arma::vec w = w_in.is_empty() ? arma::vec{0.1, 0.522, 0.261, 0.117} : w_in;
    double cum[4], sum = 0.0;
    for (arma::uword g = 0; g < 4; ++g)
    {
        if (!(std::isfinite(w[g]) && w[g] >= 0.0))
            throw std::invalid_argument("Input 'share' must be finite and >= 0, with a positive sum.");
        cum[g] = (sum += w[g]);
    }
    if (!(sum > 0.0))
        throw std::invalid_argument("Input 'share' must be finite and >= 0, with a positive sum.");
    if (seed < -1)
        throw std::invalid_argument("Input 'seed' must be >= 0 or -1.");
    const layout_nodes &R = layout.rx;
    if (const std::string msg = R.is_valid(); !msg.empty())
        throw std::invalid_argument("Input 'layout': the Rx nodes are not valid: " + msg);
    const arma::uword n_node = R.n_node();
    const arma::uvec &in = i_node.vec();
    for (arma::uword v : in)
        if (v >= n_node)
            throw std::invalid_argument("Input 'i_node' has an index outside the nodes of the Rx side.");

    // The chosen terminals and the grip of each: one uniform draw from the stream "grip|<terminal name>"
    std::unordered_set<std::string> chosen;
    for (arma::uword k = 0, n = in.is_empty() ? n_node : in.n_elem; k < n; ++k)
        chosen.insert(R.name[in.is_empty() ? k : in[k]]);
    arma::sword base = seed >= 0 ? seed : layout.seed;
    if (base < 0)
        base = (arma::sword)(qd_rng(-1)() & 0x7FFFFFFFFFFFFFFFULL);
    std::vector<std::vector<arma::uword>> nodes(4);
    std::vector<int> grip_of(n_node, -1);
    for (arma::uword i = 0; i < n_node; ++i)
        if (chosen.count(R.name[i])) // The nodes of one terminal share the stream, so they get the same grip
        {
            const double u = qd_layout::hash_rng(qd_layout_seed_hash(base, "grip|" + R.name[i])).uniform() * sum;
            int g = 0;
            while (g < 3 && u >= cum[g]) // A grip of weight 0 has an empty interval
                ++g;
            grip_of[i] = g;
            nodes[(size_t)g].push_back(i);
        }

    // Antennas and orientations on a copy, so that a failed call leaves the layout unchanged
    quadriga_lib::layout L = layout;
    const double deg = arma::datum::pi / 180.0, tilt[4] = {45.0, 45.0, 0.0, 90.0}, bank[4] = {0.0, 0.0, 45.0, 0.0};
    for (size_t g = 0; g < 4; ++g)
    {
        if (nodes[g].empty()) // An empty i_node would select all nodes
            continue;
        std::unordered_map<std::string, arma::mat> a = args;
        a["grip"] = arma::mat{(double)g};
        quadriga_lib::set_antenna(L, "3GPP-UT", a, "rx", arma::uvec(nodes[g]));
    }
    if (orientation)
        for (arma::uword i = 0; i < n_node; ++i)
            if (grip_of[i] >= 0)
                for (arma::uword r = L.rx.offset[i], r_end = r + L.rx.n_row(i); r < r_end; ++r)
                    L.rx.orientation(0, r) = bank[grip_of[i]] * deg, L.rx.orientation(1, r) = tilt[grip_of[i]] * deg;

    // The grip of each node from its antenna line
    arma::uvec out(n_node, arma::fill::zeros);
    for (arma::uword i = 0; i < n_node; ++i)
    {
        const arma::u32 e = L.rx.i_antenna[i];
        if (e == 0 || e > L.antenna_args.size() || L.antenna_args[e - 1].empty())
            continue;
        const std::string g = qd_layout::parse_antenna_line(L.antenna_args[e - 1][0], L.antenna_cols)[(size_t)(qd_layout::c_grip - qd_layout::c_center_freq)];
        double v = 0.0;
        if (!g.empty() && qd_csv::parse_number(g, v) == qd_csv::number_status::ok && v > 0.0)
            out[i] = (arma::uword)v;
    }
    layout = std::move(L);
    return out;
}
