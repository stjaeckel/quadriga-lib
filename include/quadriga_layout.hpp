// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#ifndef quadriga_layout_H
#define quadriga_layout_H

#include <armadillo>
#include <string>
#include <unordered_map>
#include <vector>

#include "quadriga_common.hpp"
#include "quadriga_gbsm.hpp"

namespace quadriga_lib
{

    // ---- Network layouts and mobility ----

    // One side of a layout (Tx or Rx); flat arrays, nodes in order of first appearance
    // - A node is one (name, sector) pair with one antenna and one track; its rows are consecutive, starting at offset
    // - Optional members may be empty, which has the meaning given in the comment
    class layout_nodes
    {
      public:
        std::vector<std::string> name;                    // Site or terminal name, [n_node]; no comma, semicolon, quote, line break, no blank at the ends
        arma::u32_vec sector;                             // Sector index, [n_node]
        arma::u32_vec i_antenna;                          // 1-based index into the antenna lists of the layout, 0 = generic xpol, [n_node]
        arma::uvec offset;                                // First row of each node, 0-based, [n_node]
        arma::mat pos;                                    // Positions in [m], [3, n_row]
        arma::mat orientation;                            // Bank, tilt, heading in [rad], [3, n_row]
        arma::mat direction;                              // Azimuth, elevation of travel in [rad], [2, n_row]; NaN azimuth = follow the orientation; empty = all NaN
        arma::vec speed;                                  // Speed in [m/s], applies from this row on, [n_row]; empty = 0
        arma::vec time;                                   // Time in [s], [n_row]; NaN on all rows of a node = not given; empty = none
        std::vector<std::string> scenario;                // Scenario family or conf name, "" = none, [n_row]; empty = none
        arma::s32_vec indoor;                             // -1 = draw, 0 = outdoor, 1 = building (commercial), 2 = car, 3 = residential building, [n_row]; empty = all -1
        arma::s32_vec floor;                              // Floor number from 1, -1 = derive from z, [n_row]; empty = all -1
        arma::vec d2d_in;                                 // Indoor 2D distance in [m], NaN = draw, [n_row]; empty = all NaN
        arma::mat clutter;                                // d_clutter in [m], r_clutter, h_clutter in [m], NaN = model default, [3, n_node]; empty = all NaN
        std::unordered_map<std::string, arma::vec> scenpar_override; // Scenario parameter overrides by key, NaN = none, each [n_node]
        arma::s64_vec seed;                               // Site seed, -1 = derived from the layout seed, [n_node]; empty = all -1
        arma::u32_vec relative;                           // 1 = orientation relative to the direction of motion, [n_node]; empty = all 0
        arma::u32_vec cell;                               // Tx side: 1 = the site has drop cells, 0 = none of its own, [n_node]; empty = all 1
        std::vector<std::string> extra_names;             // Names of unknown columns that were kept, [n_extra]
        std::vector<std::vector<std::string>> extra;      // Their cells as text, [n_extra][n_row]

        arma::uword n_node() const;                       // Number of nodes
        arma::uword n_row() const;                        // Number of rows of all nodes
        arma::uword n_row(arma::uword i_node) const;      // Number of rows of one node
        std::string is_valid() const;                     // Empty string if valid, else an error message
    };

    // State of the propagation links of one realization; empty until it is set
    class layout_links
    {
      public:
        arma::u32_vec i_tx, i_rx, i_segment;              // Site, terminal and segment of each propagation link, 0-based, [n_link]
        arma::u32_vec image;                              // Nearest wrap image, 0 = real site, 1-6 and rings as in init_link_states, [n_link]
        arma::u32_vec i_conf;                             // Index into conf_names, derived from scenario, LOS and indoor state, [n_link]
        std::vector<std::string> conf_names;              // Resolved conf names, [n_conf]
        arma::u32_vec los;                                // 1 = LOS, [n_link]
        arma::s32_vec indoor;                             // O2I state at the start of the segment, [n_link]
        arma::u32_vec floor_id;                           // Floor number - 1, 0 outdoors, [n_link]
        arma::vec d2d_in;                                 // Indoor 2D distance in [m], [n_link]
        arma::mat o2i_rnd;                                // Random inputs of o2i_loss per terminal, [n_terminal, 4]
        arma::u32_vec o2i_model;                          // Chosen O2I model, index into the list of the family, [n_terminal]
        arma::s64_vec gbsm_seed;                          // Seed of the random phases; equal for one site, image and conf, [n_link]
        arma::sword seed = -1;                            // Master seed
        std::string method, sos_preset;                   // Method and SOS preset as used
        double anchor_freq = 2.0e9;                       // Anchor frequency of the multi-frequency model in [Hz]
        bool polvar = false;                              // Polarization power variability
        bool sns = false;                                 // Visibility regions at the Tx arrays (TR 38.901 clause 7.6.14.1.3)
        bool nearfield = false;                           // Curved wavefronts at the Tx arrays (near field, TR 38.901 clause 7.6.13)
        double bandwidth = 0.0;                           // Bandwidth in [Hz] for the rays per cluster of the _LB methods; 0 = array size only
        arma::uword n_ray_max = 100;                      // Upper limit of the rays per cluster of the _LB methods
        arma::vec blockage;                               // Blockers (TR 38.901 clause 7.6.4.1): input 'blockage' of init_link_states, NaN = family value, [8]; empty = none
        bool selfblock = false;                           // Self-blocking region of each terminal, mode from its grip (TR 38.901 clause 7.6.4.1)
        std::vector<std::string> conf_files;              // Resolved paths of the conf files, [n_conf]
        unsigned long long layout_hash = 0;               // Hash of all layout members that determine the links

        arma::uword n_link() const;                       // Number of propagation links
        bool empty() const;                               // True if there are no links
        void reset();                                     // Empties all members and restores the defaults
        std::string is_valid() const;                     // Empty string if valid, else an error message
    };

    // Rectangular screens on the map that block rays at the terminals (TR 38.901 clause 7.6.4.2, blockage model B)
    // - Each screen moves on a straight horizontal line: its center at time t is pos + speed · t · (cos(direction), sin(direction), 0)
    class layout_screens
    {
      public:
        arma::mat pos;                                    // Screen centers at time 0 in [m], [3, n_screen]
        arma::mat size;                                   // Width and height in [m], [2, n_screen]
        arma::vec speed;                                  // Speed in [m/s], [n_screen]; empty = all 0
        arma::vec direction;                              // Azimuth of travel in [rad], [n_screen]; empty = all 0
        arma::vec range;                                  // Largest distance from the terminal at which a screen acts in [m], [n_screen]; empty = all Inf

        arma::uword n_screen() const;                     // Number of screens
        std::string is_valid() const;                     // Empty string if valid, else an error message
    };

    // A network layout: Tx and Rx nodes with tracks, scenarios and antennas
    class layout
    {
      public:
        std::string name;                                 // Name of the layout
        layout_nodes tx, rx;                              // BS/AP side and UT/STA side
        layout_links links;                               // Link states of the current realization
        arma::sword seed = -1;                            // Layout seed, -1 = not set
        arma::vec center_freq;                            // Simulation frequencies in [Hz], strictly ascending, [n_freq]
        std::vector<std::vector<arrayant<double>>> antenna;      // Evaluated antennas, [n_antenna][0, 1 or n_freq]; empty = not evaluated
        std::vector<std::string> antenna_cols;                   // Names of the antenna columns, [n_col]
        std::vector<std::vector<std::string>> antenna_args;      // CSV lines of the antenna columns, [n_antenna][0, 1 or n_freq]; "" = evaluated array
        arma::mat wrap;                                   // Lattice vectors in [m], one per column, [2, 1] or [2, 2]; empty = none
        arma::umat pairing;                               // Tx site index and Rx terminal index of each linked pair, 0-based, [2, n_pair]; empty = all pairs
        layout_screens screens;                           // Blockage screens; empty = none

        arma::uword n_antenna() const;                    // Length of antenna_args, or of antenna if there are no arguments
        void eval_antennas(const double_list &center_freq = {}); // Generates 'antenna' from 'antenna_args'; a given list in [Hz] replaces center_freq
        std::string is_valid() const;                     // Empty string if valid, else an error message
    };

    // Read the Tx, Rx and screens CSV files of a layout
    // - Any file name may be "" for no nodes on that side, or no screens
    // - Antenna columns are composed into antenna_args, antenna_cols and i_antenna; equal descriptions share one entry
    // - Without "noeval", the arrays are generated as by layout.eval_antennas()
    layout layout_csv_read(
        const std::string &fn_tx,                         // Tx CSV file, "" = no Tx nodes
        const std::string &fn_rx,                         // Rx CSV file, "" = no Rx nodes
        const std::string &fn_screens = {},               // Screens CSV file, "" = no screens
        const double_list &center_freq = {},              // Simulation frequencies in [Hz]; empty = from the files
        const flag_list &flags = {},                       // Options "noeval" (antenna stays empty; without it, the antennas are generated)
        std::vector<std::string> *extra_tx = nullptr,     // Optional output: names of unknown Tx columns
        std::vector<std::string> *extra_rx = nullptr);    // Optional output: names of unknown Rx columns

    // Write a layout to the Tx, Rx and screens CSV files
    // - Any file name may be "" for not written; all files are composed and written to temporary files first, and
    //   only then are the existing files replaced
    // - Antenna bands that are evaluated arrays without text go to QDANT files <stem>_<k>.qdant next to the CSV file;
    //   such files that the new CSV files do not reference are deleted
    void layout_csv_write(
        const layout &layout,                             // Layout
        const std::string &fn_tx,                         // Tx CSV file, "" = not written
        const std::string &fn_rx,                         // Rx CSV file, "" = not written
        const std::string &fn_screens = {},               // Screens CSV file, "" = not written
        const flag_list &flags = {});                      // Options "full" (every cell written; without it, empty cells where the format allows)

    // Set the antenna of nodes from the arguments of generate_antenna; the layout stores them as an antenna line
    // - Argument names as in generate_antenna; a name that the type does not use throws
    // - A type ending in ".qdant" is a QDANT file, stored as a reference; 'args' may then only hold the 1-based entry "id"
    // - With a center_freq, only that band is set, in a new antenna entry if others share the old one; a frequency
    //   that is not in layout.center_freq is added
    void set_antenna(
        layout &layout,                                                // Layout, updated in place
        const std::string &type,                                       // Antenna type of generate_antenna, a QDANT file, or "none"
        const std::unordered_map<std::string, arma::mat> &args = {},   // Arguments by name, e.g. {"panel", {4, 4, 1, 2}}; flags 0 or 1
        const flag_list &flags = {},                                   // Options "rx" (Rx nodes; without it, Tx nodes), "noeval" (do not generate the antennas now)
        const uint_list &i_node = {},                                  // Node indices, 0-based; empty = all nodes of the side
        double center_freq = NAN);                                     // Band in [Hz]; NaN = one antenna for all bands

    // Set the antenna of nodes from an evaluated array, e.g. a measurement read with qdant_read
    void set_antenna(
        layout &layout,                                                // Layout, updated in place
        const arrayant<double> &array,                                 // Single-frequency array
        const flag_list &flags = {},                                   // Options "rx" (Rx nodes; without it, Tx nodes)
        const uint_list &i_node = {},                                  // Node indices, 0-based; empty = all nodes of the side
        double center_freq = NAN);                                     // Band in [Hz]; NaN = the same array for all bands

    // Set the antenna of nodes to antenna entries of the layout by index
    // - C++ callers pass a typed value (a uint_list, a uvec or a variable), since a brace list also builds a std::string
    void set_antenna(
        layout &layout,                                                // Layout, updated in place
        const uint_list &i_antenna,                                    // Entries, 1-based, 0 = generic antenna; one value or one per node; empty = 0
        const flag_list &flags = {},                                   // Options "rx" (Rx nodes; without it, Tx nodes)
        const uint_list &i_node = {},                                  // Node indices, 0-based; empty = all nodes of the side
        double center_freq = NAN);                                     // Band in [Hz] of the layout; NaN = all bands

    // Draw a grip (TR 38.901 clause 7.6.14.2) for each terminal and set its 3GPP-UT antenna and orientation; returns the grip of each Rx node
    // - The call applies to all Rx nodes with the name of a given node; the antenna is one line for all bands, so each band
    //   gets the losses of its frequency
    arma::uvec set_grip(
        layout &layout,                                                // Layout, updated in place
        const std::unordered_map<std::string, arma::mat> &args = {},   // Arguments of the 3GPP-UT antenna as in set_antenna, without "grip"
        const uint_list &i_node = {},                                  // Rx node indices, 0-based; empty = all
        const double_list &share = {},                                 // Weights of no grip, one hand, dual hand, head and one hand, [4]; empty = 0.1, 0.522, 0.261, 0.117
        const flag_list &flags = {},                                   // Options "fixed" (orientations unchanged; without it, tilt and bank of TR Table 7.8-6C on all rows, heading kept)
        arma::sword seed = -1);                                        // Seed; -1 = layout.seed if set, else the system random device

    // ---- Tracks: sampling, generation and orientation ----

    // Positions and orientations of one node at the snapshot times
    // - Without times, each row of the node is one snapshot; with times, a point drop moves along its direction with its speed, and a
    //   track is interpolated between its rows (linear position, shortest-way interpolation of each angle, ends held)
    // - Row times come from 'time', else from the arc length and 'speed'; a track with neither throws if times are given
    // - Orientations are in the GCS; for a node with relative = 1 they include the rotation by the direction of motion
    void sample_track(
        const layout_nodes &nodes,           // Nodes
        arma::uword i_node,                  // Node index, 0-based
        const double_list &times,            // Snapshot times in [s], [n_snap]; empty = one snapshot per row
        arma::mat &pos,                      // Output: positions in [m], [3, n_snap]
        arma::mat &orientation,              // Output: orientations (bank, tilt, heading) in [rad] in the GCS, [3, n_snap]
        arma::uvec *i_row = nullptr);        // Optional output: row (0-based, into the arrays of 'nodes') at or before each snapshot, [n_snap]

    // Replace the rows of nodes by a generated track or by a point drop
    // - Each node keeps its first position; the call applies to all nodes with the name of a given node (sectors, panels)
    // - An empty i_node appends one new node per column of 'start' (one at the origin without it) and gives it the track
    // - 'point' keeps one row with speed and an explicit horizontal direction; the other types are tracks of equal speed whose
    //   orientation follows the motion (as set_orientation without "force" does), without direction and time
    void generate_track(
        layout_nodes &nodes,                 // Nodes, updated in place
        const uint_list &i_node,             // Node indices, 0-based; empty = append a new node
        const std::string &type,             // "point", "linear", "circular" or "street"
        const double_mat &start = {},        // Start positions [3, n] or [1, 3] in [m]; empty = first position (append: origin)
        const double_list &length = {},      // Length in [m], [1] or one per entry; NaN or 0 = type default; "point": unused
        const double_list &spacing = {},     // Point spacing in [m], [1] or one per entry; NaN = type default
        const double_list &speed = {},       // Speed in [m/s], [1] or one per entry; NaN = keep the speed of the first row if valid
        const double_list &direction = {},   // Start direction (azimuth) in [rad], [1] or one per entry; empty = uniform random
        const double_list &street = {},      // "street": {length_min, length_mu, length_std, curve_radius, turn_probability}; NaN = default
        const std::string &name = "",        // New name (several: name1, name2, ...); "" = names stay, appended nodes get the next free name
        arma::sword seed = -1);              // Seed of the random draws, -1 = system random device

    // Set the orientation of nodes from their motion, or to a given value
    void set_orientation(
        layout_nodes &nodes,                 // Nodes, updated in place
        const double_list &orientation = {}, // [bank, tilt, heading] in [rad]; empty = 0
        const uint_list &i_node = {},        // Node indices, 0-based; empty = all nodes
        const flag_list &flags = {});        // Options "force" ('orientation' on all rows; without it, from the motion of tracks plus 'orientation' as offset)

    // ---- Layout generators ----

    // A network layout from a preset: BS sites (hexagonal grid with wrap-around, or indoor grid) and a drop of UTs, or
    // roads with vehicles
    // - Presets of 3GPP TR 38.901: "UMi", "UMa", "RMa", "SMa", "InH_Open",
    //   "InH_Mixed", "InF_SL", "InF_DL", "InF_SH", "InF_DH", "InF_HH"
    // - Presets of ITU-R M.2412: "M.2412_InH", "M.2412_DenseUrban", "M.2412_Rural", "M.2412_UrbanMacro"
    // - Presets of 3GPP TR 37.885: "37.885_Urban", "37.885_Highway" (n_ut must be 0)
    // - Tuple entries that are NaN or omitted take the preset value; an entry the preset does not use throws
    // - UTs are point drops with orientation, speed and direction; O2I presets also get indoor, floor and d2d_in
    layout generate_layout(
        const std::string &type,                // Preset
        arma::uword n_ut = 0,                   // UTs per cell, or in total with "global"; 0 = no UTs
        const double_list &center_freq = {},    // Simulation frequencies in [Hz], stored as layout.center_freq; empty = not set
        const double_list &spacing = {},        // [d_x, d_y] in [m]; hexagonal: d_x = ISD
        const double_list &grid = {},           // [n_x, n_y, n_sector]; hexagonal: n_x = rings (0 = one site), n_y unused
        const double_list &area = {},           // [length, width, height] of the hall, floor or road area in [m]; with bs_pos the drop area
        const double_list &bs = {},             // [height, tilt, azimuth_offset] in [m], [deg], [deg]
        const double_list &ut = {},             // [height, min_distance, speed, bank, tilt, heading, direction] in [m], [m], [m/s], [deg]
        const double_list &indoor = {},         // [indoor_ratio, min_floors, max_floors, floor_height in [m]]
        const double_mat &ut_pos = {},          // UT positions in [m], placed before the n_ut random UTs, [3, n_pos]; NaN z = scenario height
        const double_mat &bs_pos = {},          // BS site positions in [m] instead of the preset grid, [3, n_site]; NaN z = preset height
        const flag_list &flags = {},            // Options "global" (n_ut in total; without it, n_ut per cell), "urllc" (M.2412_UrbanMacro URLLC)
        const std::unordered_map<std::string, double> &options = {},  // Settings of single presets, e.g. {{"p_residential", 0.8}}
        const std::unordered_map<std::string, double> &scenpar = {},  // Overrides of scenario parameters at all BS nodes, e.g. {{"SF_sigma", 0.0}}
        arma::sword seed = -1);                 // Seed of the drop, -1 = system random device; stored as layout.seed

    // Drop UTs into the cells of the Tx side of a layout, replacing the Rx side
    // - Cells are the Voronoi regions of the sites (with the wrap images), split into wedges around the sector headings
    // - The scenario family of each site gives the rules of the drop in its cells, as in generate_layout
    // - Sites with cell = 0 form no cells; without "global", each of their nodes adds n_ut UTs to the cell that holds it
    void drop_terminals(
        layout &layout,                         // Layout, updated in place: Rx side replaced, pairing and links emptied
        arma::uword n_ut,                       // UTs per cell, or in total with "global"
        const double_list &bounds = {},         // [x_min, x_max, y_min, y_max] in [m]; required without two wrap vectors
        const double_list &ut = {},             // As in generate_layout
        const double_list &indoor = {},         // As in generate_layout
        const double_mat &ut_pos = {},          // UT positions in [m], placed before the n_ut random UTs, [3, n_pos]; NaN z = scenario height
        const flag_list &flags = {},            // Options "global" (n_ut in total; without it, n_ut per cell)
        const std::unordered_map<std::string, double> &options = {},  // "p_residential", as in generate_layout
        arma::sword seed = -1);                 // Seed, -1 = layout.seed if set, else the system random device

    // ---- Channels from a layout ----

    // Channel coefficients of a layout in one call: link states, rays and channels
    // - Uses layout.links if it is filled; else draws the link states on a local copy and leaves the layout unchanged
    // - One channel per Tx node, Rx node and frequency of the linked pairs: Tx node fastest, then Rx node, then frequency
    std::vector<channel<double>> get_channels_layout(
        const layout &layout,                                // Layout with frequencies; antennas evaluated or the generic antenna
        const flag_list &flags = {},                         // Options "rays" (one path per ray; without it, taps), "phase", "drift" (mobility; without them, phase for the TR methods, drift for quadriga), "oxygen" (TR 38.901 clause 7.6.1, also with "nolinkgain"), "nolinkgain" (no path loss, O2I loss and shadow fading in the coefficients)
        const uint_list &i_tx_node = {},                     // Tx node per Rx terminal, 0-based, e.g. from attach_terminals, [n_rx_terminal]; empty = all
        const double_list &times = {},                       // Times in [s] at which all nodes are sampled, [n_snap]; empty = one snapshot per row
        double overlap = 0.5,                                // Ramp length as part of the shorter segment, 0 to 1
        const std::string &method = "",                      // "38.901", "38.901_MF", "38.901_LB", "38.901_MF_LB" or "quadriga"; "" = method of layout.links, else "38.901"
        arma::sword seed = -1,                               // Master seed if layout.links is empty; -1 = layout.seed, else the system random device
        const std::vector<std::string> &config_dirs = {},    // Folders of user conf files, searched before the shipped folder; unused with filled links
        arma::umat *chan_ind = nullptr);                     // Optional output: Tx node, Rx node, frequency, link, serving Tx node of each channel, 0-based, [5, n_channel]

    // Stage 1: draw the discrete state of the propagation links (LOS, indoor state, scenario, wrap image, seeds)
    // - Writes layout.links and the master seed used into layout.seed; a failed call leaves the layout unchanged
    void init_link_states(
        layout &layout,                                      // Layout, links and seed updated in place
        const std::string &method = "38.901",                // "38.901", "38.901_MF", "38.901_LB", "38.901_MF_LB" or "quadriga"
        const flag_list &flags = {},                         // Options "polvar" (TR 38.901 clause 7.6.16; TR methods only), "sns" (visibility regions), "nearfield" (near field, TR 38.901 clause 7.6.13), "blockage" (blockers, TR 38.901 clause 7.6.4.1), "selfblock" (self-blocking, mode from the grip); default: none
        const double_list &anchor = {},                      // [anchor_freq, bandwidth, n_ray_max] in [Hz], [Hz], [1]: anchor of the _MF methods, rays per cluster of the _LB methods (TR 38.901 eq. (7.6-8)); NaN or omitted = 2 GHz, 0 (array size only), 100
        const double_list &o2i_low = {},                     // Share of the low-loss building model, [1]; empty = family value
        const double_list &blockage = {},                    // [n_blocker, width_min, width_max, height_min, height_max, distance, d_corr, speed] in [1], [deg], [m], [m/s]; NaN or omitted = family value
        const std::string &sos_preset = "",                  // SOS preset of the GBSM sets; "" = Exp256 for the TR methods, Comb256 for quadriga
        arma::sword seed = -1,                               // Master seed; -1 = layout.seed, else the system random device
        const std::vector<std::string> &config_dirs = {});   // Folders of user conf files, searched before the shipped folder

    // Stage 2: rays of propagation links at the start of their segment
    // - Returns [n_out][n_freq] objects for the TR methods (one frequency each), [n_out][1] for quadriga
    std::vector<std::vector<gbsm_rays>> generate_rays(
        const layout &layout,                                // Layout with links from init_link_states
        const uint_list &i_link = {},                        // Propagation links, 0-based, [n_out]; empty = all
        const flag_list &flags = {});                        // Options "scatterers" (solve the scatterers, needed for drift; always done for quadriga); default: none

    // Large-scale parameters of the links of a layout, as drawn for its rays
    // - The values at the drop (first row of each link's segment), with the site at its wrap image
    // - Returns [n_out, n_freq, 8]: DS [s], KF, SF [linear], ASD, ASA, ESD, ESA [deg], XPR [linear]
    arma::cube get_link_lsp(
        const layout &layout,                                // Layout with links from init_link_states
        const uint_list &i_link = {});                       // Links, 0-based, distinct, [n_out]; empty = all

    // Stage 3: channels of the channel links of the given propagation links
    // - Applies the antennas, the motion along the tracks and the link gain to the rays
    std::vector<channel<double>> get_channels_from_rays(
        const layout &layout,                                // Layout with links from init_link_states
        const std::vector<std::vector<gbsm_rays>> &rays,     // Rays from generate_rays, possibly edited, [n_out][1 or n_freq]
        const flag_list &flags = {},                         // Options "rays" (one path per ray; without it, taps), "phase", "drift" (mobility; without them, phase for the TR methods, drift for quadriga; "drift" needs rays with scatterers), "oxygen" (TR 38.901 clause 7.6.1), "absolute" (LOS delay in all delays), "nolinkgain" (no path loss, O2I loss and shadow fading in the coefficients)
        const uint_list &i_link = {},                        // Propagation links that 'rays' belongs to, as passed to generate_rays, 0-based, [n_out]; empty = all
        const uint_list &i_tx_node = {},                     // Tx node per Rx terminal, 0-based, e.g. from attach_terminals, [n_rx_terminal]; empty = all
        const double_list &times = {},                       // Times in [s] at which all nodes are sampled, [n_snap]; empty = one snapshot per row
        double overlap = 0.5,                                // Ramp length as part of the shorter segment, 0 to 1
        arma::umat *chan_ind = nullptr);                     // Optional output: Tx node, Rx node, frequency, link, serving Tx node of each channel, 0-based, [5, n_channel]

    // Serving Tx node of each terminal by the large-scale gain or by RSRP; returns the Tx node per Rx terminal (i_tx_node), 0-based, [n_rx_terminal]
    // - Evaluates all sites at the first position of each node and ignores layout.pairing; a terminal with several nodes
    //   takes the highest value of its nodes, a tie the lowest Tx node index
    arma::uvec attach_terminals(
        const layout &layout,                                    // Layout with links from init_link_states
        const flag_list &flags = {},                             // Options "rsrp" (RSRP of the rays; without it, the coupling gain), "oxygen" (TR 38.901 clause 7.6.1 in the gains)
        const uint_list &i_port_freq = {},                       // {i_tx_port, i_freq}: Tx port and frequency index, 0-based; empty = {0, 0}
        const std::vector<std::vector<gbsm_rays>> &rays = {},    // "rsrp": rays of all links from generate_rays; empty = generated in batches; else unused
        arma::uvec *i_site = nullptr,                            // Optional output: serving site per Rx terminal, 0-based, [n_rx_terminal]
        arma::mat *gain_dB = nullptr);                           // Optional output: coupling gain or RSRP in [dB], [n_rx_terminal, n_tx_node]

    // Write the rays of a layout with their link gain to a QRT file; returns the x-y shift of the local coordinates in [m], [2]
    // - One origin per site, one destination per terminal, one CIR per row of the terminal; the file holds local
    //   positions, the caller adds the shift back
    // - Evaluate with qrt_file_read, gbsm_paths2rays and gbsm_channel (link gain 0)
    arma::vec export_rays_qrt(
        const std::string &fn,                                   // QRT file, replaced if it exists
        const layout &layout,                                    // Layout with links from init_link_states; static sites, no wrap-around
        const std::vector<std::vector<gbsm_rays>> &rays = {});   // Rays of all links from generate_rays, [n_link][1]; empty = generated in batches

    // ---- TR 38.901 channel generator ----

    // Channels of a TR 38.901 scenario in one call: a preset layout, the given arrays and the serving link of each UT
    // - One channel per UT and frequency (or per BS sector, UT and frequency); the serving sector as by attach_terminals
    // - The layout tuples are those of generate_layout; layout_out returns the layout with its links, for the manual path
    std::vector<channel<double>> get_channels_tr38901(
        const std::vector<arrayant<double>> &bs_array,       // BS array, used by all sectors; one for all bands or one per frequency, [1 or n_freq]
        const std::vector<arrayant<double>> &ut_array,       // UT array; one for all bands or one per frequency, [1 or n_freq]
        const std::string &scenario,                         // Family "UMa", "UMi", "RMa", "SMa", "InH_Open", "InH_Mixed", "InF_SL", ...
        const double_list &center_freq = {3.5e9},            // Frequencies in [Hz], [n_freq]
        arma::uword n_ut = 1,                                // UTs per cell, or in total with "global"; 0 = only the UTs of ut_pos
        arma::sword seed = -1,                               // Seed of the drop and the channels; -1 = system random device
        const double_list &spacing = {},                     // [d_x, d_y] in [m]; hexagonal: d_x = ISD (generate_layout)
        const double_list &grid = {},                        // [n_x, n_y, n_sector]; hexagonal: n_x = rings (generate_layout)
        const double_list &area = {},                        // [length, width, height] of the hall, or the drop area with bs_pos, in [m] (generate_layout)
        const double_list &bs = {},                          // [height, tilt, azimuth_offset] in [m], [deg], [deg] (generate_layout)
        const double_list &ut = {},                          // [height, min_distance, speed, bank, tilt, heading, direction] in [m], [m], [m/s], [deg] (generate_layout)
        const double_list &indoor = {},                      // [indoor_ratio, min_floors, max_floors, floor_height in [m]] (generate_layout)
        const double_list &time_grid = {},                   // [observation_time, update_interval] in [s]; empty = one snapshot; one entry: interval 1 ms
        const std::string &method = "",                      // A method of ssf_rays; "" = "38.901" for one frequency, "38.901_MF" for several
        const flag_list &flags = {},                         // Options "site", "all" (links returned; none: the serving sector), "los", "nlos" (state of all links; none: drawn), "rays" (one path per ray; without it, taps), "rsrp" (serving sector by RSRP), "nolinkgain" (no path loss, O2I loss, SF in the coefficients), "uplink" (UT as Tx), "oxygen" (TR 38.901 clause 7.6.1), "wrap" (wrap-around images), "sns" (visibility regions), "nearfield" (near field), "blockage", "selfblock" (TR 38.901 clause 7.6.4.1), "grip" (UT grips, TR 38.901 clause 7.6.14.2), "global" (n_ut in total)
        double o2i_low = NAN,                                // Share of the low-loss building model, 0 to 1; NaN = family value
        const double_list &anchor = {},                      // [anchor_freq, bandwidth, n_ray_max] as in init_link_states
        const double_mat &ut_pos = {},                       // UT positions in [m], placed before the random UTs, [3, n_pos]; NaN z = scenario height
        const double_mat &bs_pos = {},                       // BS site positions in [m] instead of the scenario grid, [3, n_site] (generate_layout)
        const std::unordered_map<std::string, double> &scenpar = {}, // Overrides of scenario parameters, as in generate_layout
        const std::vector<std::string> &config_dirs = {},    // Folders of user conf files, searched before the shipped folder
        arma::mat *gain_dB = nullptr,                        // Optional output: coupling gain or RSRP in [dB], [n_ut_total, n_bs_node]
        layout *layout_out = nullptr,                        // Optional output: the layout with links and pairing
        arma::umat *chan_ind = nullptr);                     // Optional output: Tx node, Rx node, frequency, link, serving Tx node of each channel, 0-based, [5, n_channel]
}

#endif
