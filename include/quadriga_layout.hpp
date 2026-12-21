// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#ifndef quadriga_layout_H
#define quadriga_layout_H

#include <armadillo>
#include <cmath>
#include <string>
#include <unordered_map>
#include <vector>

#include "quadriga_common.hpp"
#include "quadriga_gbsm.hpp"

namespace quadriga_lib
{
    // ---- Network layouts and mobility ----

    // The Tx nodes or the Rx nodes of a layout, as a table of flat arrays
    // - A node is one (name, sector) pair with one antenna and one track; its rows are consecutive, starting at offset
    // - Per-node members have one entry per node, per-row members one entry per row
    // - Members from direction on may be empty; unless stated otherwise, this means NaN or -1 for all entries
    class layout_nodes
    {
      public:
        std::vector<std::string> name;                               // Site or terminal name, [n_node]
        arma::u32_vec sector;                                        // Sector number, unique per name, [n_node]
        arma::u32_vec i_antenna;                                     // Antenna of the layout, 1-based, 0 = generic antenna, [n_node]
        arma::uvec offset;                                           // First row of each node, 0-based, [n_node]
        arma::mat pos;                                               // Positions in m, [3, n_row]
        arma::mat orientation;                                       // Bank, tilt, heading in rad, [3, n_row]
        arma::mat direction;                                         // Azimuth, elevation of travel in rad; NaN = along orientation, [2, n_row]
        arma::vec speed;                                             // Speed in m/s from this row on; empty: 0, [n_row]
        arma::vec time;                                              // Time in s; NaN on all rows of a node = not given; empty: none, [n_row]
        std::vector<std::string> scenario;                           // Scenario family or conf name, "" = none; empty: none, [n_row]
        arma::s32_vec indoor;                                        // -1 = draw, 0 outdoor, 1 building, 2 car, 3 residential building, [n_row]
        arma::s32_vec floor;                                         // Floor number from 1, -1 = from the height z, [n_row]
        arma::vec d2d_in;                                            // Indoor 2D distance in m, NaN = draw, [n_row]
        arma::mat clutter;                                           // d_clutter in m, r_clutter, h_clutter in m; NaN = default, [3, n_node]
        std::unordered_map<std::string, arma::vec> scenpar_override; // Scenario parameter overrides by key, NaN = none, each [n_node]
        arma::s64_vec seed;                                          // Seed of the site, -1 = from the layout seed, [n_node]
        arma::u32_vec relative;                                      // 1 = orientation relative to the direction of motion; empty: all 0, [n_node]
        arma::u32_vec cell;                                          // Tx only: 0 = site without own drop cells; empty: all 1, [n_node]
        std::vector<std::string> extra_names;                        // Names of unknown CSV columns, [n_extra]
        std::vector<std::vector<std::string>> extra;                 // Their cells as text, [n_extra][n_row]

        arma::uword n_node() const;                                  // Number of nodes
        arma::uword n_row() const;                                   // Number of rows of all nodes
        arma::uword n_row(arma::uword i_node) const;                 // Number of rows of one node, 0-based index
        std::string is_valid() const;                                // Empty if the object is valid, else an error message
    };

    // State of the propagation links of one realization of a layout
    // - A propagation link is one site, one terminal and one segment; init_link_states writes the members
    // - The later stages regenerate the large-scale parameters and rays from them
    class layout_links
    {
      public:
        arma::u32_vec i_tx, i_rx, i_segment; // Site, terminal and segment of each link, 0-based, [n_link]
        arma::u32_vec image;                 // Wrap image of the site, 0 = the real site, [n_link]
        arma::u32_vec i_conf;                // Index into conf_names, 0-based, [n_link]
        std::vector<std::string> conf_names; // Names of the conf files in use, [n_conf]
        arma::u32_vec los;                   // 1 = line of sight, [n_link]
        arma::s32_vec indoor;                // Indoor state at the start of the segment, as in layout_nodes, [n_link]
        arma::u32_vec floor_id;              // Floor of the Rx node minus 1, 0 = ground floor and outdoors, [n_link]
        arma::vec d2d_in;                    // Indoor 2D distance in m, [n_link]
        arma::mat o2i_rnd;                   // Random inputs of o2i_loss, [n_terminal, 4]
        arma::u32_vec o2i_model;             // Building O2I model, 0-based index into the list of the family, [n_terminal]
        arma::s64_vec gbsm_seed;             // Seed of the random phases, [n_link]
        arma::sword seed = -1;               // Master seed of all random values, -1 = not set
        std::string method, sos_preset;      // Method and SOS preset in use; empty method = links not filled
        double anchor_freq = 2.0e9;          // Anchor frequency of the _MF methods in Hz
        bool polvar = false;                 // Polarization power variability
        bool sns = false;                    // Visibility regions at the Tx arrays
        bool nearfield = false;              // Curved wavefronts at the Tx arrays (near field)
        double bandwidth = 0.0;              // Bandwidth in Hz for the rays per cluster of the _LB methods; 0 = array size only
        arma::uword n_ray_max = 100;         // Largest number of rays per cluster of the _LB methods
        arma::vec blockage;                  // Input blockage of init_link_states; empty: no blockers, [8]
        bool selfblock = false;              // Self-blocking region of each terminal
        std::vector<std::string> conf_files; // Paths of the conf files; empty: not resolved, [n_conf]
        unsigned long long layout_hash = 0;  // Hash of the layout members that determine the links

        arma::uword n_link() const;          // Number of links
        bool empty() const;                  // True if there are no links
        void reset();                        // Empties all members and restores the defaults
        std::string is_valid() const;        // Empty if the object is valid, else an error message
    };

    // Rectangular screens on the map that block rays at the terminals
    // - Blockage model B of TR 38.901 clause 7.6.4.2, e.g. for people and vehicles
    // - Each screen moves on a straight horizontal line
    class layout_screens
    {
      public:
        arma::mat pos;                // Centers at time 0 in m, [3, n_screen]
        arma::mat size;               // Width, height in m, > 0, [2, n_screen]
        arma::vec speed;              // Speed in m/s, >= 0; empty: 0, [n_screen]
        arma::vec direction;          // Azimuth of travel in rad; empty: 0, [n_screen]
        arma::vec range;              // Largest distance from the terminal at which a screen acts in m, > 0; empty: Inf, [n_screen]

        arma::uword n_screen() const; // Number of screens
        std::string is_valid() const; // Empty if the object is valid, else an error message
    };

    // Class for a network layout: Tx and Rx nodes, antennas, frequencies and link states
    // - generate_layout and layout_csv_read create layouts, layout_csv_write stores them
    class layout
    {
      public:
        std::string name;                                        // Name of the layout, not stored in the CSV files
        layout_nodes tx, rx;                                     // Tx nodes (BS, AP) and Rx nodes (UT, STA)
        layout_links links;                                      // Link states of the current realization
        arma::sword seed = -1;                                   // Seed of the layout, -1 = not set
        arma::vec center_freq;                                   // Center frequencies (bands) in Hz, strictly ascending, [n_freq]
        std::vector<std::vector<arrayant<double>>> antenna;      // Evaluated antenna arrays; empty: not evaluated, [n_antenna][0, 1 or n_freq]
        std::vector<std::string> antenna_cols;                   // Names of the antenna columns, [n_col]
        std::vector<std::vector<std::string>> antenna_args;      // Antenna descriptions, one for all bands or per band, [n_antenna][0, 1 or n_freq]
        arma::mat wrap;                                          // Lattice vectors of the wrap-around in m; empty: none, [2, 1] or [2, 2]
        arma::umat pairing;                                      // Site and terminal of the linked pairs, 0-based; empty: all, [2, n_pair]
        layout_screens screens;                                  // Blockage screens near the terminals; empty: none

        arma::uword n_antenna() const;                           // Number of antennas
        void eval_antennas(const double_list &center_freq = {}); // Generates missing arrays; a frequency list in Hz replaces center_freq
        std::string is_valid() const;                            // Empty if the object is valid, else an error message
    };

    // Select the serving Tx node of each terminal by coupling gain or RSRP
    // - Evaluates every Tx node at the first position of each node; layout.pairing is ignored
    // - Returns the serving Tx node of each terminal, 0-based, [n_rx_terminal]
    arma::uvec attach_terminals(
        const layout &layout,                                 // Layout with links from init_link_states
        const flag_list &flags = {},                          // Options "rsrp", "oxygen"; default: none
        const uint_list &i_port_freq = {},                    // {i_tx_port, i_freq}, 0-based; empty: {0, 0}
        const std::vector<std::vector<gbsm_rays>> &rays = {}, // Rays of all links, for "rsrp"; empty: generated, [n_link][1 or n_freq]
        arma::uvec *i_site = nullptr,                         // Optional output: Serving site of each terminal, 0-based, [n_rx_terminal]
        arma::mat *gain_dB = nullptr);                        // Optional output: Coupling gain or RSRP in dB, [n_rx_terminal, n_tx_node]

    // Drop new UTs into the cells of the Tx nodes of a layout
    // - Replaces the Rx nodes by new UTs, dropped with the rules of each site's scenario family, as in generate_layout
    // - The Tx nodes and antennas stay; the pairing and the link states are emptied
    void drop_terminals(
        layout &layout,                                               // Layout, updated in place
        arma::uword n_ut,                                             // UTs per cell, or in total with "global"; 0 = no random UTs
        arma::sword seed = -1,                                        // Seed, >= 0; -1 = layout.seed if set, else the system random device
        const flag_list &flags = {},                                  // Options "global"; default: none
        const double_list &bounds = {},                               // Drop area {x_min, x_max, y_min, y_max} in m; not needed with two wrap vectors
        const double_list &ut = {},                                   // UT values, as in generate_layout; NaN or omitted = scenario rule
        const double_list &indoor = {},                               // UTs in buildings, as in generate_layout
        const double_mat &ut_pos = {},                                // UT positions in m, before the random UTs; NaN z = usual UT height, [3, n_pos]
        const std::unordered_map<std::string, double> &options = {}); // Setting "p_residential" (SMa), as in generate_layout

    // Write the rays of a layout with their link gain to a QRT file
    // - Writes one origin per site, one destination per terminal and one CIR per row of the terminal
    // - Returns the x-y shift of the local coordinates in m, to add to the positions read back, [2]
    arma::vec export_rays_qrt(
        const std::string &fn,                                 // QRT file, replaced if it exists
        const layout &layout,                                  // Layout with links from init_link_states; static sites, no wrap-around
        const std::vector<std::vector<gbsm_rays>> &rays = {}); // Rays of all links from generate_rays; empty: generated, [n_link][1]

    // Generate a network layout from a preset: BS sites and a drop of UTs
    // - Presets of 3GPP TR 38.901, ITU-R M.2412 and 3GPP TR 37.885 (roads with vehicles, no BSs)
    // - Tuple entries that are NaN or omitted keep the preset value; an entry the preset does not use throws
    // - All nodes use the generic antenna until set_antenna sets their antennas
    layout generate_layout(
        const std::string &type,                                      // Preset, e.g. "UMa", "InF_SL", "M.2412_Rural"
        const double_list &center_freq = {},                          // Center frequencies in Hz, ascending; empty: not set, [n_freq]
        arma::uword n_ut = 0,                                         // UTs per cell, or in total with "global"; 0 = no UTs
        arma::sword seed = -1,                                        // Seed, >= 0; -1 = system random device
        const flag_list &flags = {},                                  // Options "global", "urllc"; default: none
        const double_list &spacing = {},                              // Distances between the BSs {d_x, d_y} in m; hexagonal: d_x = ISD
        const double_list &grid = {},                                 // {n_x, n_y, n_sector}; hexagonal: n_x = rings of sites
        const double_list &area = {},                                 // {length, width, height} in m of the hall, road or drop area
        const double_list &bs = {},                                   // {height, tilt, azimuth_offset} of the BSs in m, deg, deg
        const double_list &ut = {},                                   // {height, min_distance, speed, bank, tilt, heading, direction} in m, m/s, deg
        const double_list &indoor = {},                               // {indoor_ratio, min_floors, max_floors, floor_height}, height in m
        const double_mat &ut_pos = {},                                // UT positions in m, before the random UTs; NaN z = usual UT height, [3, n_pos]
        const double_mat &bs_pos = {},                                // BS site positions in m, not the preset grid; NaN z = BS height, [3, n_site]
        const std::unordered_map<std::string, double> &options = {},  // Settings of single presets, e.g. {{"p_residential", 0.8}}
        const std::unordered_map<std::string, double> &scenpar = {}); // Overrides of scenario parameters, e.g. {{"SF_sigma", 0.0}}

    // Generate the rays of the propagation links of a layout
    // - Stage 2 of the channel computation, after init_link_states; the rays have no antennas and can be edited
    // - Returns the rays, [n_out][n_freq] for the TR methods, [n_out][1] with all frequencies for "quadriga"
    std::vector<std::vector<gbsm_rays>> generate_rays(
        const layout &layout,         // Layout with links from init_link_states
        const uint_list &i_link = {}, // Propagation links, 0-based, distinct; empty: all, [n_out]
        const flag_list &flags = {}); // Options "scatterers"; default: none

    // Give nodes a generated track or a point drop, or append nodes with one
    // - The track is horizontal and starts at the first position of the node or at start; the antennas look along the motion
    // - All nodes with the same name get the same track
    void generate_track(
        layout_nodes &nodes,               // Nodes, updated in place
        const uint_list &i_node,           // Node indices, 0-based; empty: append one node per position of start
        const std::string &type,           // "point", "linear", "circular" or "street"
        const double_mat &start = {},      // Start positions in m, one or one per node; empty: first position (appended: origin), [3, n]
        const double_list &length = {},    // Track length in m, one value or one per node; NaN or 0 = default of the type
        const double_list &spacing = {},   // Point spacing in m, one value or one per node; NaN = default of the type
        const double_list &speed = {},     // Speed in m/s, one value or one per node; NaN = current speed of the node
        const double_list &direction = {}, // Start direction (azimuth) in rad, one value or one per node; empty: random
        const double_list &street = {},    // "street": {street_length_min, street_length_mu, street_length_std, curve_radius, turn_probability}, lengths in m; NaN or missing = default
        const std::string &name = "",      // New name, numbered for several terminals; "" = names stay, appended nodes get a free name
        arma::sword seed = -1);            // Seed, >= 0; -1 = system random device

    // Compute the channels of a layout from given rays
    // - Stage 3 of the channel computation: applies the antennas, the motion of the nodes and the link gain to the rays
    // - Returns one channel per Tx node, Rx node and frequency, Tx node fastest, [n_channel]
    std::vector<channel<double>> get_channels_from_rays(
        const layout &layout,                            // Layout with links from init_link_states
        const std::vector<std::vector<gbsm_rays>> &rays, // Rays from generate_rays, possibly edited, [n_out][1 or n_freq]
        const flag_list &flags = {},                     // Options "rays", "phase", "drift", "oxygen", "absolute", "nolinkgain", "all"; default: none
        const uint_list &i_link = {},                    // Links that rays belongs to, 0-based; empty: all, [n_out]
        const uint_list &i_tx_node = {},                 // Serving Tx node of each terminal, 0-based; empty: all Tx nodes, [n_rx_terminal]
        const double_list &times = {},                   // Times in s at which all nodes are sampled; empty: one snapshot per row, [n_snap]
        double overlap = 0.5,                            // Cross-fade between segments, as a part of the shorter one, 0 to 1
        arma::umat *chan_ind = nullptr);                 // Optional output: {Tx node, Rx node, frequency, link, serving Tx node} of each channel, 0-based, [5, n_channel]

    // Compute the channels of a layout in one call
    // - Runs init_link_states, generate_rays and get_channels_from_rays; link states in the layout are used as they are
    // - A layout without link states gets them for this call only; the layout does not change
    // - Returns one channel per Tx node, Rx node and frequency, Tx node fastest, [n_channel]
    std::vector<channel<double>> get_channels_layout(
        const layout &layout,                             // Layout with center_freq
        const flag_list &flags = {},                      // Options "rays", "phase", "drift", "oxygen", "nolinkgain", "all"; default: none
        const uint_list &i_tx_node = {},                  // Serving Tx node of each terminal, 0-based; empty: all Tx nodes, [n_rx_terminal]
        const double_list &times = {},                    // Times in s at which all nodes are sampled; empty: one snapshot per row, [n_snap]
        double overlap = 0.5,                             // Cross-fade between segments, as a part of the shorter one, 0 to 1
        const std::string &method = "",                   // Method, as in init_link_states; "" = that of the links in the layout, else "38.901"
        arma::sword seed = -1,                            // Master seed for links drawn here; -1 = layout.seed if set, else the system random device
        const std::vector<std::string> &config_dirs = {}, // Folders of user conf files for links drawn here
        arma::umat *chan_ind = nullptr);                  // Optional output: {Tx node, Rx node, frequency, link, serving Tx node} of each channel, 0-based, [5, n_channel]

    // Return the large-scale parameters that generate_rays draws for the links of a layout
    // - The values hold at the first row of each segment
    // - Returns DS in s, KF and SF (linear), ASD, ASA, ESD, ESA in deg and XPR (linear), [n_out, n_freq, 8]
    arma::cube get_link_lsp(
        const layout &layout,          // Layout with links from init_link_states
        const uint_list &i_link = {}); // Propagation links, 0-based, distinct; empty: all, [n_out]

    // Draw the link states of a layout: LOS and indoor state, scenario and seeds
    // - Stage 1 of the channel computation: one state per site, terminal and segment, stored in layout.links
    // - The states depend only on the seeds and the positions; the master seed in use is written to layout.seed
    void init_link_states(
        layout &layout,                                    // Layout with center_freq; links and seed updated in place
        const std::string &method = "38.901",              // "38.901", "38.901_MF", "38.901_LB", "38.901_MF_LB" or "quadriga"
        const flag_list &flags = {},                       // Options "polvar", "sns", "nearfield", "blockage", "selfblock"; default: none
        const double_list &anchor = {},                    // {anchor_freq, bandwidth, n_ray_max}, first two in Hz; NaN or omitted = 2 GHz, 0, 100
        const double_list &o2i_low = {},                   // Share of the low-loss O2I model (UMa, UMi), 0 to 1; empty: 0.5
        const double_list &blockage = {},                  // {n_blocker, width_min, width_max, height_min, height_max, distance, d_corr, speed}, spans in deg, distances in m, speed in m/s; NaN or omitted = default
        const std::string &sos_preset = "",                // SOS preset; "" = "Exp256" (TR methods) or "Comb256" ("quadriga")
        arma::sword seed = -1,                             // Master seed, >= 0; -1 = layout.seed if set, else the system random device
        const std::vector<std::string> &config_dirs = {}); // Folders of user conf files, searched before the shipped folder

    // Read a layout from its Tx, Rx and screens CSV files
    // - Generates the antennas of the nodes from their antenna columns
    // - Unknown columns of the node files are kept and their names returned
    // - Returns the layout, with angles in rad
    layout layout_csv_read(
        const std::string &fn_tx,                      // Tx CSV file; "" = no Tx nodes
        const std::string &fn_rx,                      // Rx CSV file; "" = no Rx nodes
        const std::string &fn_screens = {},            // Screens CSV file; "" = no screens
        const double_list &center_freq = {},           // Center frequencies in Hz, ascending; empty: from the files, [n_freq]
        const flag_list &flags = {},                   // Options "noeval"; default: none
        std::vector<std::string> *extra_tx = nullptr,  // Optional output: Names of the unknown Tx columns
        std::vector<std::string> *extra_rx = nullptr); // Optional output: Names of the unknown Rx columns

    // Write a layout to its Tx, Rx and screens CSV files
    // - Antennas without a description, e.g. measured arrays, go to QDANT files next to the CSV file
    // - The name and the link states are not stored
    // - All files are replaced together; a failed call leaves the existing files unchanged
    void layout_csv_write(
        const layout &layout,               // Layout to write
        const std::string &fn_tx,           // Tx CSV file; "" = not written
        const std::string &fn_rx,           // Rx CSV file; "" = not written
        const std::string &fn_screens = {}, // Screens CSV file; "" = not written
        const flag_list &flags = {});       // Options "full"; default: none

    // Sample the position and orientation of a node at given times
    // - A point drop moves along its direction with its speed; a track is interpolated between its rows
    // - The orientation is in global coordinates and includes the rotation of mounted antennas
    void sample_track(
        const layout_nodes &nodes,    // Tx nodes or Rx nodes of a layout
        arma::uword i_node,           // Node index, 0-based
        const double_list &times,     // Snapshot times in s; empty: one snapshot per row, [n_snap]
        arma::mat &pos,               // Output: Positions in m, [3, n_snap]
        arma::mat &orientation,       // Output: Orientations (bank, tilt, heading) in rad, [3, n_snap]
        arma::uvec *i_row = nullptr); // Optional output: Row of nodes at or before each snapshot, 0-based, [n_snap]

    // Set the antenna of layout nodes
    // - From the arguments of generate_antenna or an entry of a QDANT file; the layout stores the description
    // - Applies to all bands of the layout or to one band
    void set_antenna(
        layout &layout,                                              // Layout, updated in place
        const std::string &type,                                     // Type of generate_antenna, a ".qdant" file, or "none" (generic antenna)
        const std::unordered_map<std::string, arma::mat> &args = {}, // Arguments by name, e.g. {{"panel", {4, 4, 1, 2}}}; QDANT: "id", 1-based
        const flag_list &flags = {},                                 // Options "rx", "noeval"; default: none
        const uint_list &i_node = {},                                // Node indices, 0-based; empty: all
        double center_freq = NAN);                                   // Band in Hz, added to the layout if new; NaN = all bands

    // Array form: sets an antenna array, e.g. a measured pattern from qdant_read
    void set_antenna(
        layout &layout,                // Layout, updated in place
        const arrayant<double> &array, // Antenna array of one frequency
        const flag_list &flags = {},   // Options "rx"; default: none
        const uint_list &i_node = {},  // Node indices, 0-based; empty: all
        double center_freq = NAN);     // Band in Hz, added to the layout if new; NaN = all bands

    // Index form: sets antennas that the layout already has
    // - Pass a uint_list or an arma::uvec, since a brace list also builds a std::string
    void set_antenna(
        layout &layout,               // Layout, updated in place
        const uint_list &i_antenna,   // Antennas of the layout, 1-based, 0 = generic antenna; one value or one per node; empty: 0
        const flag_list &flags = {},  // Options "rx"; default: none
        const uint_list &i_node = {}, // Node indices, 0-based; empty: all
        double center_freq = NAN);    // Band of the layout in Hz; NaN = all bands

    // Draw a grip for each terminal of a layout and set its handheld antenna and orientation
    // - Grips of TR 38.901 clause 7.6.14.2; the antenna is "3GPP-UT" of generate_antenna with the losses of the grip
    // - Returns the grip of each Rx node, 0 = none, 1 = one hand, 2 = dual hand, 3 = head and one hand, [n_rx_node]
    arma::uvec set_grip(
        layout &layout,                                              // Layout, updated in place
        const std::unordered_map<std::string, arma::mat> &args = {}, // Arguments of the "3GPP-UT" antenna, as in set_antenna
        const uint_list &i_node = {},                                // Rx node indices, 0-based; empty: all
        const double_list &share = {},                               // Weights of the four grips (0 to 3); empty: 0.1, 0.522, 0.261, 0.117, [4]
        const flag_list &flags = {},                                 // Options "fixed"; default: none
        arma::sword seed = -1);                                      // Seed, >= 0; -1 = layout.seed if set, else the system random device

    // Set the orientation of nodes from their motion, or to a given value
    // - Turns tracks along their motion and adds the given orientation as an offset
    // - With "force", every row gets exactly the given orientation
    void set_orientation(
        layout_nodes &nodes,                 // Nodes, updated in place
        const double_list &orientation = {}, // Orientation (bank, tilt, heading) in rad; empty: 0
        const uint_list &i_node = {},        // Node indices, 0-based; empty: all
        const flag_list &flags = {});        // Options "force"; default: none
}

#endif
