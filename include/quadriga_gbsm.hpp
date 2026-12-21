// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#ifndef quadriga_gbsm_H
#define quadriga_gbsm_H

#include <armadillo>
#include <string>
#include <unordered_map>
#include <vector>

#include "quadriga_common.hpp"
#include "quadriga_arrayant.hpp"
#include "quadriga_channel.hpp"

// If arma::uword and size_t are not the same width (e.g. 64 bit), the compiler will throw an error here
// This allows the use of "uword", "size_t" and "unsigned long long" interchangeably
// This requires a 64 bit platform, but will compile on Linux, Windows and macOS
static_assert(sizeof(arma::uword) == sizeof(unsigned long long), "arma::uword and unsigned long long have different sizes");
static_assert(sizeof(size_t) == sizeof(unsigned long long), "size_t and unsigned long long have different sizes");

namespace quadriga_lib
{
    // ---- Geometry-based stochastic model ----

    // Class for the ray data of one link (geometry-based stochastic model)
    // - Holds the rays of one link at one drop, without antennas
    // - Written by ssf_rays, gbsm_paths2rays or generate_rays; ssf_scatterers adds the scatterer positions
    // - Used by ssf_paths and gbsm_channel; set the attributes by name, later versions append attributes
    class gbsm_rays
    {
    public:
        std::string method = "38.901"; // Model that made the rays, a method of ssf_rays; sets the GR power law and the default path model
        arma::mat tx_pos;              // Tx position in m the ray data refer to, [3, 1]
        arma::mat rx_pos;              // Rx position in m the ray data refer to, [3, 1]
        arma::vec center_freq;         // Center frequencies in Hz, [n_freq]
        arma::vec delay;               // Delays in s relative to the direct path, [n_ray]
        arma::mat power;               // Ray powers (linear) without the link gain; data from paths: path gains, [n_ray, n_freq]
        arma::vec aod;                 // Azimuth of departure in rad, GCS, [n_ray]
        arma::vec eod;                 // Elevation of departure in rad, GCS, [n_ray]
        arma::vec aoa;                 // Azimuth of arrival in rad, GCS, [n_ray]
        arma::vec eoa;                 // Elevation of arrival in rad, GCS, [n_ray]
        arma::cube polmat;             // Polarization transfer matrices with the initial phase, interleaved complex, [8, n_ray, n_freq]
        arma::u32_vec path_type;       // Path type, 0 = LOS, 1 = GR, 2 = NLOS, [n_ray]
        arma::u32_vec tap;             // Tap index; rays with equal index are summed into one tap, [n_ray]
        arma::cx_vec gr_eps;           // Ground permittivity, imaginary part <= 0; needed for a GR ray with "drift", [n_freq] or empty
        arma::mat fbs_pos;             // First-bounce scatterer positions in m; needed by "drift", [3, n_ray] or empty
        arma::mat lbs_pos;             // Last-bounce scatterer positions in m; needed by "drift", [3, n_ray] or empty
        arma::u32_vec fallback;        // 1 = no scatterers fit the delay, the path is longer than the delay says, [n_ray] or empty
        arma::cube vis_region;         // Visibility region at the Tx array: azimuth of the visible side in rad, vertical side (+1 upper, -1 lower), width and height as parts of the array; empty: all elements see all rays, [4, n_ray, n_freq]
        arma::mat nf_scale;            // Near-field scale: distance of the virtual source from the Tx, relative to the path length; NaN: plane wave; empty: plane waves, [n_ray, n_freq]
        gbsm_rays() {};                // Default constructor

        arma::uword n_ray() const;                     // Number of rays, length of delay
        arma::uword n_freq() const;                    // Number of frequencies, length of center_freq
        bool empty() const;                            // Returns true if the object holds no rays
        std::string is_valid() const;                  // Returns an empty string if the object is valid, else an error message
        arma::vec b_med(arma::uword i_freq = 0) const; // Validity scale of "drift" in m: median distance Tx to FBS and Rx to LBS; i_freq is 0-based; NaN without scatterers or NLOS power, [2]
        arma::vec b_eff(arma::uword i_freq = 0) const; // Validity scale of "phase" in m: effective source distance of Tx and Rx; i_freq is 0-based; NaN without scatterers or power, [2]
    };

    // Loss of arrival directions by blockers around the receiver
    // - Blockage model A of TR 38.901 (clause 7.6.4.1): knife-edge loss of angular blocker regions, 30 dB inside the self-blocking region
    // - Returns the loss in dB, >= 0, for use as ray_loss_dB of gbsm_channel, [n_dir, n_freq]
    arma::mat blocker_loss(
        const double_list &center_freq,      // Center frequencies in Hz, [n_freq]
        const arma::vec &aoa,                // Azimuth of arrival in rad, GCS, [n_dir]
        const arma::vec &eoa,                // Elevation of arrival in rad, GCS, [n_dir]
        const double_mat &blockers,          // Blocker regions in the GCS: {azimuth, elevation, width, height, distance} in rad, distance in m, [5, n_blocker]
        const double_list &self_region = {}, // Self-blocking region: {azimuth, elevation, width, height} in rad, azimuth relative to the heading; empty: none, [4]
        double heading = 0.0,                // Heading of the Rx in rad; turns the self-blocking region
        const arma::vec &src_dist = {});     // Distance from the Rx to the source of each direction in m; empty: plane wave, [n_dir]

    // List the scenarios defined by the conf files in a set of directories
    // - Covers the given directories and then the conf files that come with the library; of files with equal names, the first counts
    // - Returns the scenario names, each followed by its short names, [n_scen]
    std::vector<std::string> conf_file_list(
        const std::vector<std::string> &dirs,           // Directories, searched in this order, not recursive; can be empty
        const flag_list &flags = {},                    // Options "files", "nobuiltin"; default: none
        std::vector<std::string> *file_names = nullptr, // Optional output: File name including ".conf" per entry, [n_scen]
        std::vector<std::string> *file_dirs = nullptr); // Optional output: Directory of the file per entry, [n_scen]

    // Read and validate a scenario configuration file
    // - The TR 38.901 scenarios come with the library and are found by name, e.g. "UMa_NLOS"
    // - Returns the numeric scenario parameters (scenpar) with all n_key keys; keys not in the file have their default
    std::unordered_map<std::string, double> conf_file_read(
        const std::string &fn,                                                 // Path to a conf file, or the name or short name of a scenario
        const flag_list &flags = {},                                           // Options "nocheck"; default: none
        const std::vector<std::string> &dirs = {},                             // Folders searched for a name before the folder of the shipped files
        std::string *pl_model = nullptr,                                       // Optional output: Value of PL_model; empty if not in the file
        std::unordered_map<std::string, std::vector<double>> *plpar = nullptr, // Optional output: Path-loss parameters, keys without "PL_"
        arma::mat *lsp_xcorr = nullptr,                                        // Optional output: LSP cross-correlation matrix, [8, 8]
        bool *lsp_xcorr_pd = nullptr,                                          // Optional output: true if lsp_xcorr is positive definite
        std::vector<std::string> *key_order = nullptr,                         // Optional output: Canonical order of the scenpar keys, [n_key]
        std::vector<std::string> *pl_order = nullptr,                          // Optional output: Keys of plpar in file order, [n_pl]
        std::vector<std::string> *short_names = nullptr,                       // Optional output: Values of the ShortName lines, [n_short]
        std::vector<std::string> *ignored_keys = nullptr);                     // Optional output: Unknown keys in the file, [n_ignored]

    // Write a scenario configuration file
    // - conf_file_read reads the file back with the same values in single precision
    // - An existing file is replaced; a failed call leaves it unchanged
    void conf_file_write(
        const std::string &fn,                                                  // Path of the conf file to write
        const std::unordered_map<std::string, double> &scenpar,                 // Scenario parameters; missing keys have their default
        const flag_list &flags = {},                                            // Options "defaults"; default: none
        const std::string &pl_model = "",                                       // Value of PL_model; empty: not written
        const std::unordered_map<std::string, std::vector<double>> &plpar = {}, // Path-loss parameters, keys without "PL_"; n_pl entries
        const std::vector<std::string> &pl_order = {},                          // Order of the plpar keys; empty: sorted by name, [n_pl]
        const std::vector<std::string> &short_names = {},                       // Values of the ShortName lines
        const std::string &ref = "",                                            // Reference of the parameters for the header; empty: none
        const std::vector<std::string> &ref_sec = {},                           // References per section, up to 10 entries; empty entry: none
        const double_mat &valid_range = {});                                    // Lower and upper end of the validity range: frequency in GHz, distance, BS height and UT height in m; empty: none, [4, 2]

    // Channel coefficients of one link at one frequency over one segment
    // - Computes one snapshot per position and orientation; the rays stay fixed over the segment
    // - Output form: taps, the rays summed per tap index, or with "rays" one path per ray
    // - Path model: "phase" (plane waves), the default for the TR methods, or "drift" (spherical waves), the default for "quadriga"
    // - Returns the channel; its entries limit, ratio and ratio_total report the displacement relative to the validity limit
    channel<double> gbsm_channel(
        const arrayant<double> &tx_array,      // Tx antenna array with n_tx ports
        const arrayant<double> &rx_array,      // Rx antenna array with n_rx ports
        const gbsm_rays &rays,                 // Ray data of the link; "drift" needs scatterers (ssf_scatterers)
        const flag_list &flags = {},           // Options "rays", "phase", "drift", "oxygen", "absolute"; default: none
        arma::uword i_freq = 0,                // Frequency index in rays.center_freq, 0-based
        const double_list &link_gain_dB = {},  // Link gain (path loss, O2I loss, shadow fading) in dB; empty: 0 dB, [n_snap] or [1]
        const double_mat &tx_pos = {},         // Tx positions in m; empty: rays.tx_pos, [3, n_snap], [3, 1] or [1, 3]
        const double_mat &rx_pos = {},         // Rx positions in m; empty: rays.rx_pos, [3, n_snap], [3, 1] or [1, 3]
        const double_mat &tx_orientation = {}, // Tx orientation (bank, tilt, heading) in rad; empty: 0, [3, n_snap], [3, 1] or [1, 3]
        const double_mat &rx_orientation = {}, // Rx orientation (bank, tilt, heading) in rad; empty: 0, [3, n_snap], [3, 1] or [1, 3]
        const double_list &kf_ratio = {},      // KF(snapshot) / KF(drop), linear; empty: 1, [n_snap] or [1]
        const double_mat &ray_loss_dB = {});   // Extra loss per ray in dB, Inf allowed; empty: 0 dB, [n_ray, n_snap] or [n_ray, 1]

    // Evaluate a random set at the links: spatially correlated random values
    // - Evaluates the SOS phases of gbsm_init at the link positions, one column per generator
    // - 2D mode (default): correlated in the x-y plane, independent between floors; 3D mode ("3d"): also correlated over the height
    // - Returns the random values, [n_link, n_gen]
    arma::mat gbsm_draw(
        const std::unordered_map<std::string, double> &scenpar, // Scenario parameters from conf_file_read
        const std::string &set_type,                            // Random set "lsf", "cluster", "clsf" or "ray", as in gbsm_init
        const arma::cube &sos_phase,                            // SOS phases in rad from gbsm_init, [n_sin, n_gen, 2]
        const double_mat &tx_pos,                               // Tx positions in m; can be empty without "dual", [3, n_link], [3, 1] or [1, 3]
        const double_mat &rx_pos,                               // Rx positions in m, [3, n_link]
        const flag_list &flags = {},                            // Options "dual", "3d"; default: none
        arma::sword i_freq = -1,                                // Frequency index of the set, as in gbsm_init
        const double_mat &sos_rotation = {},                    // Rotation from gbsm_init; empty: no rotation, [3, 3]
        const std::string &preset = "Exp256",                   // SOS preset, as in gbsm_init
        const arma::u32_vec &floor_id = {},                     // Floor number per link, 2D mode only; empty: floor 0, [n_link]
        const double_list &center_freq = {});                   // Center frequencies in Hz; required by "ray", [n_freq]

    // Draw the SOS phases of one random set of a BS site and scenario
    // - Call once per BS site, scenario and set; gbsm_draw evaluates the phases at the links
    // - With at least 3 link positions, the "lsf" set is corrected so that its values have mean 0 over these links (bias removal)
    // - Returns the SOS phases in rad; slice 0 = Rx side, slice 1 = Tx side, [n_sin, n_gen, 2]
    arma::cube gbsm_init(
        const std::unordered_map<std::string, double> &scenpar, // Scenario parameters from conf_file_read
        const std::string &set_type,                            // Random set "lsf", "cluster", "clsf" or "ray"
        const flag_list &flags = {},                            // Options "dual", "3d"; default: none
        arma::sword i_freq = -1,                                // Frequency index, 0-based; required by "clsf"; "ray": -1 = one set for all frequencies; not used by the other sets
        arma::sword seed = -1,                                  // Seed of the site and scenario, the same for all sets; -1 = system random device
        const std::string &preset = "Exp256",                   // SOS preset, see sos_preset; sets n_sin
        const double_mat &tx_pos = {},                          // Tx positions in m for the bias removal, "lsf" only, required with "dual"; [3, n_link], [3, 1] or [1, 3]
        const double_mat &rx_pos = {},                          // Rx positions in m for the bias removal, "lsf" only; empty: none, [3, n_link]
        arma::mat *sos_rotation = nullptr);                     // Optional output: Rotation of the spatial frequencies; nullptr: no rotation, [3, 3]

    // Ray data of one link from path data, e.g. of a ray tracer
    // - Takes the paths of one link, e.g. from qrt_read; each path becomes one ray and keeps its scatterers
    // - The ray powers are the path gains, so they include the path loss
    gbsm_rays gbsm_paths2rays(
        const double_list &center_freq,         // Center frequencies in Hz, [n_freq]
        const double_mat &tx_pos,               // Tx position in m, [3, 1] or [1, 3]
        const double_mat &rx_pos,               // Rx position in m, [3, 1] or [1, 3]
        const arma::mat &fbs_pos,               // First-bounce scatterer positions in m, [3, n_path]
        const arma::mat &lbs_pos,               // Last-bounce scatterer positions in m, [3, n_path]
        const arma::mat &path_gain,             // Path gains (linear), [n_path, n_freq]
        const arma::vec &path_length,           // Path lengths in m, [n_path]
        const arma::cube &polmat,               // Polarization transfer matrices, interleaved complex, [8, n_path, n_freq]
        const std::string &method = "quadriga", // Value of rays.method; sets the GR power law and the default path model
        const arma::u32_vec &path_type = {},    // Path type, 0 = LOS, 1 = GR, 2 = NLOS; empty: LOS on the direct line, else NLOS, [n_path]
        const arma::u32_vec &tap = {},          // Tap index; empty: one tap per path, [n_path]
        const arma::cx_vec &gr_eps = {});       // Ground permittivity, imaginary part <= 0; needed for a GR ray with "drift" at moved ends, [n_freq]

    // Probability that a link has line of sight between BS and UT
    // - Models of TR 38.901 ("UMa", "UMi", "RMa", "SMa", "InH_*", "InF_*"), TR 38.811 ("38.811_*") and others
    // - On request, also gives the soft LOS state of TR 38.901, which blends the LOS and NLOS channels of a link
    // - Returns the LOS probability in [0, 1], [n_link]
    arma::vec los_probability(
        const std::string &model,            // Model name, e.g. "UMa"
        const double_list &h_bs,             // BS height in m, [n_link] or [1]
        const double_list &h_ut,             // UT height in m, [n_link] or [1]
        const double_list &d2d_out,          // 2D outdoor distance in m; indoor scenarios: 2D distance, [n_link]
        const double_list &clutter = {},     // {d_clutter, r_clutter, h_clutter} of InF and SMa, size and height in m; missing or NaN: TR default
        const double_list &rnd_g = {},       // Normal(0,1) value per link; required with soft_los, [n_link]
        const double_list &center_freq = {}, // Center frequencies in Hz; required with soft_los, [n_freq]
        arma::mat *soft_los = nullptr);      // Optional output: Soft LOS state in [0, 1], [n_link, n_freq]

    // Large-scale parameters of a set of links from normalized random values
    // - Applies the means, standard deviations and cross-correlations of the scenario to the "lsf" set of gbsm_draw
    // - Returns the LSPs DS in s, KF, SF (linear), ASD, ASA, ESD, ESA in deg, XPR (linear), [n_link, n_freq, 8]
    arma::cube lsp_generate(
        const std::unordered_map<std::string, double> &scenpar, // Scenario parameters from conf_file_read
        const double_list &center_freq,                         // Center frequencies in Hz, [n_freq]
        const double_mat &tx_pos,                               // Tx positions in m, [3, n_link], [3, 1] or [1, 3]
        const double_mat &rx_pos,                               // Rx positions in m, [3, n_link]
        const arma::mat &rnd,                                   // Random values of the "lsf" set from gbsm_draw, [n_link, 11]
        const arma::mat &sf_sigma_dB = {},                      // SF standard deviation in dB from path_loss; empty: from scenpar, [n_link, n_freq]
        const flag_list &flags = {},                            // Options "sqrtm", "noclip"; default: none
        arma::vec *abs_toa = nullptr,                           // Optional output: Absolute TOA offset in s, 0 if not active, [n_link]
        arma::cx_mat *gr_eps = nullptr,                         // Optional output: Ground permittivity, imaginary part <= 0, [n_link, n_freq]
        arma::mat *eod_offset_deg = nullptr,                    // Optional output: EoD offset in deg, positive = up, [n_link, n_freq]
        arma::cube *lsp_mu = nullptr,                           // Optional output: Mean of the LSPs in the log domain, [n_link, n_freq, 8]
        arma::cube *lsp_sigma = nullptr);                       // Optional output: Standard deviation in the log domain, [n_link, n_freq, 8]

    // O2I building or car penetration loss of a set of UTs
    // - Draws one of the given penetration-loss models of TR 38.901 (clause 7.4.3) for each UT
    // - Returns the penetration loss in dB, [n_ut, n_freq]
    arma::mat o2i_loss(
        const double_list &center_freq,         // Center frequencies in Hz, [n_freq]
        const arma::mat &rnd,                   // Random values: columns 0 to 2 Uniform(0,1), column 3 Normal(0,1), [n_ut, 4]
        const std::vector<std::string> &models, // Models "low", "high", "low_A", "36.873", "car", "car_metal", [n_model]
        const double_list &weights,             // Share of the UTs per model, sum 1, [n_model]
        double d2d_in_max = 25.0,               // Maximum indoor 2D distance in m
        arma::vec *d2d_in = nullptr,            // Optional output: Indoor 2D distance in m, 0 for the car models, [n_ut]
        arma::uvec *model_ind = nullptr);       // Optional output: Chosen model per UT, 0-based index into models, [n_ut]

    // Path loss and shadow-fading standard deviation of a set of links
    // - Evaluates the path-loss model of a conf file for every link and frequency
    // - The O2I penetration loss is not included, see o2i_loss
    // - Returns the path loss in dB, [n_link, n_freq]
    arma::mat path_loss(
        const std::string &pl_model,                                       // Path-loss model from conf_file_read; empty: zero loss
        const std::unordered_map<std::string, std::vector<double>> &plpar, // Path-loss parameters from conf_file_read, keys without "PL_"
        const std::unordered_map<std::string, double> &scenpar,            // Scenario parameters from conf_file_read
        const double_list &center_freq,                                    // Center frequencies in Hz, [n_freq]
        const double_mat &tx_pos,                                          // Tx positions in m, [3, n_link], [3, 1] or [1, 3]
        const double_mat &rx_pos,                                          // Rx positions in m, [3, n_link]
        arma::mat *sf_sigma_dB = nullptr,                                  // Optional output: SF standard deviation in dB, [n_link, n_freq]
        const arma::vec &d2d_in = {},                                      // Indoor 2D distance in m; where > 0, the outdoor part of the distance is used; empty: geometric distances (TR), [n_link]
        const arma::vec &rnd_he = {});                                     // Uniform(0,1) value for the random environment height, column 10 of the "lsf" set; empty: fixed height, [n_link]

    // Validate scenario parameters and complete them with default values
    // - An empty scenpar gives the complete default set
    // - Returns true if the LSP cross-correlation matrix is positive definite, as lsp_generate requires
    bool scenpar_validate(
        std::unordered_map<std::string, double> &scenpar, // Scenario parameters, updated in place: missing keys are added
        const flag_list &flags = {},                      // Options "nocheck"; default: none
        arma::mat *lsp_xcorr = nullptr,                   // Optional output: LSP cross-correlation matrix, [8, 8]
        std::vector<std::string> *key_order = nullptr);   // Optional output: Canonical order of the scenpar keys, [n_key]

    // Loss of rays by rectangular screens near the receiver
    // - Blockage model B of TR 38.901 (clause 7.6.4.2): knife-edge loss of screens that face the ray, summed over the screens in dB
    // - Returns the loss in dB, >= 0, for use as ray_loss_dB of gbsm_channel, [n_ray, n_freq]
    arma::mat screen_loss(
        const double_list &center_freq,      // Center frequencies in Hz, [n_freq]
        const double_mat &tx_pos,            // Tx position in m, used by LOS rays, [3, 1] or [1, 3]
        const double_mat &rx_pos,            // Rx position in m, [3, 1] or [1, 3]
        const arma::vec &aoa,                // Azimuth of arrival in rad, GCS, not used by LOS rays, [n_ray]
        const arma::vec &eoa,                // Elevation of arrival in rad, GCS, not used by LOS rays, [n_ray]
        const double_mat &screen_pos,        // Screen centers in m, [3, n_screen]
        const double_mat &screen_size,       // Width and height of the screens in m, [2, n_screen]
        const arma::u32_vec &path_type = {}, // Path type, 0 = LOS, 1 = GR, 2 = NLOS; empty: all NLOS, [n_ray]
        const arma::mat &lbs_pos = {});      // Last-bounce scatterer positions in m; empty: plane waves for NLOS and GR, [3, n_ray]

    // Cluster delays, powers and angles of a set of links
    // - Turns the LSPs and the cluster random values into clusters (TR 38.901 clause 7.5 steps 5 to 7)
    // - Slots: 0 = LOS, 1 = ground reflection (GR) if enabled, then the N = NumClusters - 1 NLOS clusters
    // - n_fd = n_freq for the methods "38.901_MF" and "38.901_MF_LB", else 1
    void ssf_clusters(
        const std::unordered_map<std::string, double> &scenpar, // Scenario parameters from conf_file_read
        const double_mat &tx_pos,                               // Tx positions in m, [3, n_link], [3, 1] or [1, 3]
        const double_mat &rx_pos,                               // Rx positions in m, [3, n_link]
        const arma::cube &lsp,                                  // LSPs from lsp_generate, [n_link, n_freq, 8]
        const arma::mat &rnd,                                   // The "cluster" set from gbsm_draw, [n_link, 14·N + 5] or [n_link, 9·N]
        arma::cube &delay,                                      // Output: Delays in s relative to the LOS delay, [n_link, n_slot, n_fd]
        arma::cube &power,                                      // Output: Powers (linear) without link gain, [n_link, n_slot, n_freq]
        arma::cube &aod,                                        // Output: Azimuth of departure in rad, [n_link, n_slot, n_fd]
        arma::cube &eod,                                        // Output: Elevation of departure in rad, [n_link, n_slot, n_fd]
        arma::cube &aoa,                                        // Output: Azimuth of arrival in rad, [n_link, n_slot, n_fd]
        arma::cube &eoa,                                        // Output: Elevation of arrival in rad, [n_link, n_slot, n_fd]
        const std::string &method = "38.901",                   // "38.901", "38.901_MF", "38.901_LB", "38.901_MF_LB" or "quadriga"
        const arma::cube &rnd_freq = {},                        // The "clsf" sets, one per frequency; required by the TR methods, [n_link, N, n_freq]
        const arma::cube &lsp_anchor = {},                      // LSPs at the anchor frequency; required by the "_MF" methods, [n_link, 1, 8]
        const arma::mat &eod_offset_deg = {},                   // EoD offset in deg from lsp_generate; empty: 0, [n_link, n_freq]
        const arma::vec &abs_toa = {},                          // Absolute TOA offset in s from lsp_generate; empty: none; required by "quadriga" in NLOS scenarios with absTOA_mu > -30, [n_link]
        const arma::cx_mat &gr_eps = {},                        // Ground permittivity from lsp_generate; required with GR, [n_link, n_freq]
        const std::vector<bool> &o2i = {},                      // O2I flag per link; empty: none, [n_link]
        const arma::u32_vec &n_cluster = {},                    // Number of active NLOS clusters per link; empty: N, [n_link]
        arma::u32_vec *n_active = nullptr);                     // Optional output: Number of NLOS clusters with power > 0, [n_link]

    // Antenna-free paths of one link at one position
    // - Turns the rays into paths at Tx and Rx positions near those of the ray data; one path per ray with power, LOS and GR always kept
    // - "phase" (plane waves), the default for the TR methods: use the paths with get_channels_planar and the arrays at the positions of rays
    // - "drift" (spherical waves), the default for "quadriga": use the paths with get_channels_spherical at the new positions
    void ssf_paths(
        const gbsm_rays &rays,                // Ray data of the link; "drift" needs scatterers (ssf_scatterers)
        arma::mat &path_gain,                 // Output: Path gains (linear), [n_path, n_freq]
        arma::vec &path_length,               // Output: Path lengths in m, [n_path]
        arma::cube &polmat,                   // Output: Polarization transfer matrices, interleaved complex, [8, n_path, n_freq]
        const flag_list &flags = {},          // Options "phase", "drift", "oxygen"; default: none
        const double_list &link_gain_dB = {}, // Link gain (path loss, O2I loss, shadow fading) in dB; empty: 0 dB, [n_freq]
        const double_mat &tx_pos = {},        // Tx position in m; empty: rays.tx_pos, [3, 1] or [1, 3]
        const double_mat &rx_pos = {},        // Rx position in m; empty: rays.rx_pos, [3, 1] or [1, 3]
        const double_list &kf_ratio = {},     // KF(position) / KF(drop), linear; empty: 1, [n_freq]
        arma::vec *aod = nullptr,             // Optional output: Azimuth of departure in rad, [n_path]
        arma::vec *eod = nullptr,             // Optional output: Elevation of departure in rad, [n_path]
        arma::vec *aoa = nullptr,             // Optional output: Azimuth of arrival in rad, [n_path]
        arma::vec *eoa = nullptr,             // Optional output: Elevation of arrival in rad, [n_path]
        arma::mat *fbs_pos = nullptr,         // Optional output: First-bounce scatterers in m; [3, n_path], "phase": [3, 0]
        arma::mat *lbs_pos = nullptr,         // Optional output: Last-bounce scatterers in m; [3, n_path], "phase": [3, 0]
        arma::u32_vec *path_type = nullptr,   // Optional output: Path type, 0 = LOS, 1 = GR, 2 = NLOS, [n_path]
        arma::uvec *ray_ind = nullptr);       // Optional output: Index of the ray in rays, 0-based, [n_path]

    // Rays of a set of links from their clusters
    // - Splits the clusters of ssf_clusters into rays (TR 38.901 clause 7.5 steps 7 to 10)
    // - The TR methods compute the rays of frequency i_freq, "quadriga" those of all frequencies
    // - n_fd = n_freq for the methods "38.901_MF" and "38.901_MF_LB", else 1
    // - Returns the ray data without scatterers (see ssf_scatterers), one object per link, [n_link]
    std::vector<gbsm_rays> ssf_rays(
        const std::unordered_map<std::string, double> &scenpar, // Scenario parameters from conf_file_read
        const double_mat &tx_pos,                               // Tx positions in m, [3, n_link], [3, 1] or [1, 3]
        const double_mat &rx_pos,                               // Rx positions in m, [3, n_link]
        const double_list &center_freq,                         // Center frequencies in Hz, [n_freq]
        const arma::cube &lsp,                                  // LSPs from lsp_generate, [n_link, n_freq, 8]
        const arma::cube &lsp_mu,                               // Means of the LSPs in the log domain, [n_link, n_freq, 8]
        const arma::cube &lsp_sigma,                            // Standard deviations of the LSPs in the log domain, [n_link, n_freq, 8]
        const arma::cube &delay,                                // Cluster delays in s, [n_link, n_slot, n_fd]
        const arma::cube &power,                                // Cluster powers (linear), [n_link, n_slot, n_freq]
        const arma::cube &aod,                                  // Cluster azimuth of departure in rad, [n_link, n_slot, n_fd]
        const arma::cube &eod,                                  // Cluster elevation of departure in rad, [n_link, n_slot, n_fd]
        const arma::cube &aoa,                                  // Cluster azimuth of arrival in rad, [n_link, n_slot, n_fd]
        const arma::cube &eoa,                                  // Cluster elevation of arrival in rad, [n_link, n_slot, n_fd]
        const arma::cube &rnd_ray,                              // The "ray" sets from gbsm_draw, one per frequency, or only the set that is used (i_freq; "quadriga": -1), [n_link, n_gen, n_freq] or [n_link, n_gen, 1]
        const flag_list &flags = {},                            // Options "nophase", "polvar", "sns", "nearfield"; default: none
        const std::string &method = "38.901",                   // Method of ssf_clusters
        arma::uword i_freq = 0,                                 // Index into center_freq, 0-based; "quadriga": must be 0
        const arma::cx_mat &gr_eps = {},                        // Ground permittivity from lsp_generate; required with GR, [n_link, n_freq]
        const arma::mat &rnd_cluster = {});                     // The "cluster" set; required by "sns" and "nearfield", [n_link, 14·N + 5]

    // Place the first- and last-bounce scatterers of the rays of one link
    // - Needed before ssf_paths or gbsm_channel with "drift"
    // - Writes fbs_pos, lbs_pos and fallback of all rays; given scatterers are overwritten
    void ssf_scatterers(
        gbsm_rays &rays,     // Ray data of one link, updated in place
        double d_min = 2.0); // Minimum distance of the scatterers to both ends in m, > 0
}

#endif
