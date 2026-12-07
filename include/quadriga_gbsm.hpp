// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#ifndef quadriga_gbsm_H
#define quadriga_gbsm_H

#include <armadillo>
#include <cmath>
#include <string>
#include <unordered_map>
#include <vector>

#include "quadriga_common.hpp"
#include "quadriga_channel.hpp"

// If arma::uword and size_t are not the same width (e.g. 64 bit), the compiler will throw an error here
// This allows the use of "uword", "size_t" and "unsigned long long" interchangeably
// This requires a 64 bit platform, but will compile on Linux, Windows and macOS
static_assert(sizeof(arma::uword) == sizeof(unsigned long long), "arma::uword and unsigned long long have different sizes");
static_assert(sizeof(size_t) == sizeof(unsigned long long), "size_t and unsigned long long have different sizes");

namespace quadriga_lib
{

    // ---- Scenario parameters ----

    // Read and validate a QuaDRiGa scenario configuration file
    // - Returns the numeric scenario parameters 'scenpar', always all n_key keys; keys not in the file have their default value
    std::unordered_map<std::string, double> conf_file_read(
        const std::string &fn,                                                 // Path to the .conf file, or a shipped scenario name
        std::string *pl_model = nullptr,                                       // Optional output: Value of 'PL_model', empty if not in file
        std::unordered_map<std::string, std::vector<double>> *plpar = nullptr, // Optional output: Path-loss parameters, keys without "PL_"
        arma::mat *lsp_xcorr = nullptr,                                        // Optional output: LSP cross-correlation matrix, [8, 8]
        bool *lsp_xcorr_pd = nullptr,                                          // Optional output: true if 'lsp_xcorr' is positive definite
        std::vector<std::string> *key_order = nullptr,                         // Optional output: Canonical order of the scenpar keys, [n_key]
        std::vector<std::string> *pl_order = nullptr,                          // Optional output: plpar keys in file order
        std::vector<std::string> *short_names = nullptr,                       // Optional output: Values of 'ShortName' in file order
        std::vector<std::string> *ignored_keys = nullptr,                      // Optional output: Keys in the file that are not known
        bool validate = true);                                                 // Apply the value checks of 'scenpar_validate'

    // Validate scenario parameters and complete them with default values
    // - Returns true if the LSP cross-correlation matrix is positive definite
    // - An empty 'scenpar' returns the complete default parameter set
    bool scenpar_validate(
        std::unordered_map<std::string, double> &scenpar, // In/out: Missing keys are added with their default
        arma::mat *lsp_xcorr = nullptr,                   // Optional output: LSP cross-correlation matrix, [8, 8]
        std::vector<std::string> *key_order = nullptr,    // Optional output: Canonical order of the scenpar keys, [n_key]
        bool validate = true);                            // false: only complete with defaults, no value checks

    // List the scenarios defined by the conf files in a set of directories
    // - Returns the scenario names and short names, [n_scen]
    std::vector<std::string> conf_file_list(
        const std::vector<std::string> &dirs,           // Directories, searched in this order, not recursive
        std::vector<std::string> *file_names = nullptr, // Optional output: File name incl. ".conf" per entry, [n_scen]
        std::vector<std::string> *file_dirs = nullptr,  // Optional output: Directory per entry, as given in 'dirs' or the shipped folder, [n_scen]
        bool parse_shortnames = true,                   // Read the files and add their short names
        bool include_shipped = true);                   // Search the folder of the shipped conf files after 'dirs'

    // Write a QuaDRiGa scenario configuration file
    // - All inputs are validated and the complete text is composed before the file is opened; an existing file is replaced;
    //   a failed call leaves it unchanged
    // - Numbers are written in single precision (the shortest text of the nearest float); Inf and -Inf are written as
    //   such, a finite value beyond the range of a float is an error
    // - The scenario name in the header comment is the file name without the extension ".conf"
    void conf_file_write(
        const std::string &fn,                                                                                                      // Path of the .conf file to write
        const std::unordered_map<std::string, double> &scenpar,                                                                     // Numeric scenario parameters, any subset of the n_key keys; missing keys have their default
        const std::string &pl_model = "",                                                                                           // Value of 'PL_model', empty: not written
        const std::unordered_map<std::string, std::vector<double>> &plpar = std::unordered_map<std::string, std::vector<double>>(), // Optional input: Path-loss parameters, keys without "PL_", [n_pl]
        const std::vector<std::string> &pl_order = std::vector<std::string>(),                                                      // Optional input: Order of the plpar keys, [n_pl]; empty: sorted by name
        const std::vector<std::string> &short_names = std::vector<std::string>(),                                                   // Optional input: Values of 'ShortName'
        const std::string &ref = "",                                                                                                // Literature reference for the header, empty: none
        const std::vector<std::string> &ref_sec = std::vector<std::string>(),                                                       // Optional input: Reference per section, up to n_sec = 10 entries, empty entry: none
        const double_mat &valid_range = {},                                                                                         // Optional input: Validity range of frequency [GHz], distance, BS height, UT height [m], [4, 2]
        bool write_defaults = false);                                                                                               // true: write all keys; false: only keys whose value differs from the default

    // ---- Random sets ----

    // Draw the SOS phases of one random set of a BS site and scenario: the random phases of the sinusoids of its n_gen
    // generators, and on request the random rotation of its frequency set (pass it on to gbsm_draw)
    // - Set types: "lsf" large-scale generators, "cluster" cluster random values, "ray" ray random values; generators
    //   and columns: see gbsm_draw
    // - The SOS phases and the rotation are a fixed function of seed, set_type and set_id (within rounding); the sets are
    //   independent; bias-removed "lsf" phases also depend on whether the rotation is requested
    // - "lsf": bias removal over the positions in 'rx_pos' (and 'tx_pos' for dual mobility) when given and n_link > 2
    // - Returns the SOS phases in [rad], [n_coeff, n_gen, 2]; slice 0 = Rx side, slice 1 = Tx side
    arma::cube gbsm_init(
        const std::unordered_map<std::string, double> &scenpar, // Scenario parameters (decorrelation distances; NumClusters; NumSubPaths for "ray")
        const std::string &set_type,                            // "lsf", "cluster" or "ray"
        arma::sword seed = -1,                                  // Seed of the site and scenario, the same for all set types; -1 = system random device
        arma::sword set_id = -1,                                // "cluster", "ray": -1 = shared set, k >= 0 = set of frequency k (0-based); ignored for "lsf"
        const std::string &preset = "Comb256",                  // SOS preset, see sos_preset
        const double_mat &tx_pos = {},                          // Optional: Tx positions for the bias removal, [3, 1], [1, 3] or [3, n_link]; "lsf" only
        const double_mat &rx_pos = {},                          // Optional: Rx positions for the bias removal (2D: one floor), [3, n_link]; "lsf" only
        const flag_list &flags = {"remove_bias", "horizontal"}, // "lsf": options "dual_mobility" (Tx side a second device), "remove_bias" (sample mean over the positions), "horizontal" (2D bias removal, TR; without: 3D, legacy); shared "cluster" set: "sns_trp" (13·N + 5 columns with the visibility regions, TR 7.6.14.1.3)
        arma::mat *rotation = nullptr);                         // Optional output: random rotation of the frequency set, [3, 3]; nullptr = no rotation

    // Spatially correlated normalized random values of one random set at a set of links
    // - Columns, distributions and decorrelation distances of each set type: see the set table in the gbsm_draw documentation
    // - Dual mobility: the Tx side uses the mirror generator; swapping 'tx_pos' and 'rx_pos' exchanges the mirror pairs
    // - Links with different floor IDs are uncorrelated at equal horizontal positions (2D mode only)
    // - Returns the random values, [n_link, n_gen]
    arma::mat gbsm_draw(
        const std::unordered_map<std::string, double> &scenpar, // Scenario parameters (decorrelation distances, NumClusters, NumSubPaths, PerCluster* for "ray")
        const std::string &set_type,                            // "lsf", "cluster" or "ray"; must match gbsm_init
        const double_mat &tx_pos,                               // Tx positions in [m], [3, 1], [1, 3] or [3, n_link]
        const double_mat &rx_pos,                               // Rx positions in [m], [3, n_link]
        const arma::cube &phase,                                // SOS phases from gbsm_init, [n_coeff, n_gen, 2]
        const double_mat &rotation = {},                        // Optional: rotation from gbsm_init, [3, 3]; empty = no rotation
        arma::sword set_id = -1,                                // As in gbsm_init; ignored for "lsf"
        const std::string &preset = "Comb256",                  // Must match gbsm_init
        const arma::u32_vec &floor_id = arma::u32_vec(),        // Optional: Floor index per link, [n_link]; empty = all on one floor; 2D only
        const double_list &center_freq = {},                    // Optional: Carrier frequencies in [Hz], [n_freq]; required by the shared "ray" set, same list as for ssf_rays
        const flag_list &flags = {"horizontal"});               // Options "dual_mobility" (Tx and Rx both move), "horizontal" (2D correlation in the x-y plane, TR; without: 3D, legacy)

    // ---- Large-scale fading ----
    // Large-scale generators ("lsf" set of gbsm_init and gbsm_draw): see the set table in the gbsm_draw documentation

    // Path loss and shadow-fading standard deviation of a set of links
    // - Models: logdist, logdist_simple, constant, winner_los, winner_nlos, winner_pathloss, dual_slope,
    //   tripple_slope, nlos, satellite; parameters in 'plpar' as in the conf files (keys without "PL_")
    // - An empty 'pl_model' gives zero loss
    // - Returns the path loss in [dB], [n_link, n_freq]
    arma::mat path_loss(
        const std::string &pl_model,                                       // Path-loss model, value of 'PL_model'
        const std::unordered_map<std::string, std::vector<double>> &plpar, // Path-loss parameters
        const std::unordered_map<std::string, double> &scenpar,            // Scenario parameters (SF std, LSP_fc_min)
        const double_list &center_freq,                                    // Carrier frequencies in [Hz], [n_freq]
        const double_mat &tx_pos,                                          // Tx positions, [3, 1], [1, 3] or [3, n_link]
        const double_mat &rx_pos,                                          // Rx positions, [3, n_link]
        arma::mat *sf_sigma_dB = nullptr,                                  // Optional output: SF standard deviation in [dB], [n_link, n_freq]
        const arma::vec &d2d_in = arma::vec(),                             // Optional: Indoor 2D distance in [m], [n_link]; given = outdoor distance only (legacy); 0 = outdoor link, geometric distance
        const arma::vec &rnd_he = arma::vec());                            // Optional: Uniform(0,1) per link for the random hE, column 10 of gbsm_draw ("lsf"), [n_link]

    // Large-scale parameters of a set of links from normalized random values
    // - Mean and std per link and frequency from the scenario parameters (incl. LSP_fc_min, ES_D_mu_B/C/D);
    //   cross-correlation by the root of the LSP cross-correlation matrix; transformation to linear values
    // - Same random values for all frequencies (TR 7.6.5)
    // - Returns [n_link, n_freq, 8]: DS [s], KF, SF [linear], ASD, ASA, ESD, ESA [deg], XPR [linear]
    arma::cube lsp_generate(
        const std::unordered_map<std::string, double> &scenpar, // Scenario parameters
        const double_list &center_freq,                         // Carrier frequencies in [Hz], [n_freq]
        const double_mat &tx_pos,                               // Tx positions, [3, 1], [1, 3] or [3, n_link]
        const double_mat &rx_pos,                               // Rx positions, [3, n_link]
        const arma::mat &rnd,                                   // Random values from gbsm_draw ("lsf"), [n_link, 11]
        const arma::mat &sf_sigma_dB = arma::mat(),             // Optional: SF std in [dB] from path_loss, replaces the scenpar value, [n_link, n_freq]
        const flag_list &flags = {"cholesky", "clip_spreads"},  // Options "cholesky" (Cholesky in TR order; without: symmetric square root, legacy), "clip_spreads" (AS to 104 deg, ES to 52 deg, TR step 4)
        arma::vec *abs_toa = nullptr,                           // Optional output: Absolute TOA offset in [s], 0 if disabled, [n_link]
        arma::cx_mat *gr_eps = nullptr,                         // Optional output: Ground permittivity, imaginary part >= 0, TR eq. 7.6-40: conj(gr_eps), [n_link, n_freq]
        arma::mat *eod_offset_deg = nullptr,                    // Optional output: EoD offset in [deg], positive = up, [n_link, n_freq]
        arma::cube *lsp_mu = nullptr,                           // Optional output: Mean in the log domain (lg or dB), [n_link, n_freq, 8]
        arma::cube *lsp_sigma = nullptr);                       // Optional output: Std in the log domain, [n_link, n_freq, 8]

    // LOS probability of a set of links, TR 38.901 Table 7.4.2-1 and other named models
    // - Models: "38.901_RMa", "38.901_UMi", "38.901_UMa", "38.901_InH_Mixed", "38.901_InH_Open",
    //   "38.901_InF_SL", "38.901_InF_DL", "38.901_InF_SH", "38.901_InF_DH", "38.901_InF_HH", "38.901_SMa",
    //   "38.811_DenseUrban", "38.811_Urban", "38.811_Suburban", "38.811_Rural", "QuaDRiGa_Industrial",
    //   "LOS" (always 1), "NLOS" (always 0); the "38.901_*" models also without the prefix, e.g. "UMa"
    // - Soft LOS (7.6-18) when 'rnd_g', 'center_freq' and 'los_soft' are given
    // - Returns the LOS probability, [n_link]
    arma::vec los_probability(
        const std::string &model,                   // Model name
        const arma::vec &d2d_out,                   // 2D outdoor distance in [m] (indoor scenarios: 2D distance), [n_link]
        const double_list &h_bs,                    // BS height in [m], [n_link] or [1]
        const double_list &h_ut,                    // UT height in [m], [n_link] or [1]
        double d_clutter = NAN,                     // InF, SMa: clutter size in [m]; NaN or <= 0 = TR default of the model
        double r_clutter = NAN,                     // InF: clutter density; SMa: vegetation density r_vegetation; NaN = default
        double h_clutter = NAN,                     // InF SH, DH: clutter height in [m]; NaN = default
        const arma::vec &rnd_g = arma::vec(),       // Optional: Normal(0,1) per link for the soft LOS state, [n_link]
        const double_list &center_freq = {},        // Optional: Carrier frequencies in [Hz] for the soft LOS state, [n_freq]
        arma::mat *los_soft = nullptr);             // Optional output: Soft LOS state in [0, 1], [n_link, n_freq]

    // O2I building or car penetration loss of a set of UTs, TR 38.901 clause 7.4.3
    // - Models: "low", "high", "low_A" (Table 7.4.3-2), "legacy_6GHz" (Table 7.4.3-3), "car", "car_metal" (7.4.3.2)
    // - The model of each UT is chosen by comparing column 0 of 'rnd' with the cumulative 'weights'
    // - Returns the penetration loss in [dB], [n_ut, n_freq]
    arma::mat o2i_loss(
        const double_list &center_freq,         // Carrier frequencies in [Hz], [n_freq]
        const arma::mat &rnd,                   // Random values per UT, [n_ut, 4]: U model, U d2D-in 1, U d2D-in 2, N deviation
        const std::vector<std::string> &models, // Models to mix, [n_model]
        const double_list &weights,             // Probability of each model, sum 1, [n_model]
        double d2d_in_max = 25.0,               // Maximum indoor 2D distance in [m] (key O2I_d2D_in_max)
        arma::vec *d2d_in = nullptr,            // Optional output: Indoor 2D distance in [m], 0 for car models, [n_ut]
        arma::uvec *model_ind = nullptr);       // Optional output: Chosen model per UT, 0-based index into 'models', [n_ut]

    // ---- Small-scale fading ----
    // Cluster level (ssf_clusters) and ray level (gbsm_rays, ssf_rays, ssf_paths) of TR 38.901 clause 7.5;
    // N = NumClusters - 1 NLOS clusters, M = NumSubPaths rays per cluster. The column layout of the random values:
    // see the set table in the gbsm_draw documentation

    // Cluster delays, powers and angles of a set of links (TR 38.901 clause 7.5 steps 5 to 7)
    // - Methods "38.901", "38.901_MF" (clause 7.6.5.1), "quadriga"; "38.901_LB" and "38.901_MF_LB" as "38.901" and "38.901_MF"
    // - Slots: 0 = LOS path, 1 = ground reflection if GR_enabled, then the N NLOS clusters
    void ssf_clusters(
        const std::unordered_map<std::string, double> &scenpar, // Scenario parameters
        const double_mat &tx_pos,                               // Tx positions in [m], [3, 1], [1, 3] or [3, n_link]
        const double_mat &rx_pos,                               // Rx positions in [m], [3, n_link]
        const arma::cube &lsp,                                  // LSPs from lsp_generate, [n_link, n_freq, 8]
        const arma::mat &rnd,                                   // Shared cluster set from gbsm_draw ("cluster", set_id = -1), [n_link, 9·N]
        arma::cube &delay,                                      // Output: Delays in [s], [n_link, n_slot, n_freq] for 38.901_MF, else [n_link, n_slot, 1]
        arma::cube &power,                                      // Output: Powers (linear), [n_link, n_slot, n_freq]
        arma::cube &aod,                                        // Output: Azimuth of departure in [rad], [n_link, n_slot, n_freq] for 38.901_MF, else [n_link, n_slot, 1]
        arma::cube &eod,                                        // Output: Elevation of departure in [rad], [n_link, n_slot, n_freq] for 38.901_MF, else [n_link, n_slot, 1]
        arma::cube &aoa,                                        // Output: Azimuth of arrival in [rad], [n_link, n_slot, n_freq] for 38.901_MF, else [n_link, n_slot, 1]
        arma::cube &eoa,                                        // Output: Elevation of arrival in [rad], [n_link, n_slot, n_freq] for 38.901_MF, else [n_link, n_slot, 1]
        const std::string &method = "38.901",                   // "38.901", "38.901_MF", "38.901_LB", "38.901_MF_LB" or "quadriga"
        const arma::cube &rnd_freq = arma::cube(),              // Optional: Per-frequency cluster sets from gbsm_draw ("cluster", set_id = k), [n_link, N, n_freq]; required by the TR methods
        const arma::cube &lsp_anchor = arma::cube(),            // Optional: LSPs at the anchor frequency, [n_link, 1, 8]; required by 38.901_MF, 38.901_MF_LB
        const arma::mat &eod_offset_deg = arma::mat(),          // Optional: EoD offset in [deg] from lsp_generate, positive = up, [n_link, n_freq]; empty = 0
        const arma::vec &abs_toa = arma::vec(),                 // Optional: Absolute TOA offset in [s] from lsp_generate, [n_link]; required by quadriga in NLOS if absTOA_mu > -30
        const arma::cx_mat &gr_eps = arma::cx_mat(),            // Optional: Ground permittivity from lsp_generate, [n_link, n_freq]; required if GR_enabled
        const std::vector<bool> &o2i = std::vector<bool>(),     // Optional: O2I flag per link (mean arrival elevation 0 in 38.901), [n_link]; empty = none
        const arma::u32_vec &n_cluster = arma::u32_vec(),       // Optional: Number of NLOS clusters per link (TR clause 7.6.15), [n_link]; empty = N
        arma::u32_vec *n_active = nullptr);                     // Optional output: Number of NLOS clusters with power > 0, [n_link]

    // Ray data of one link (geometry-based stochastic model)
    // - Output of ssf_rays and gbsm_rays_from_paths; ssf_scatterers adds the scatterer positions
    // - Input of ssf_paths and gbsm_single_link_channel, which call is_valid() first
    // - Set the attributes by name: later versions append attributes
    class gbsm_rays
    {
    public:
        std::string method = "38.901"; // Method of the ray data: a method of ssf_rays; sets the GR power law and the default mobility
        arma::mat tx_pos;              // Tx position the ray data refer to in [m], 3 elements, [3, 1] as written by the library
        arma::mat rx_pos;              // Rx position the ray data refer to in [m], 3 elements, [3, 1] as written by the library
        arma::vec center_freq;         // Carrier frequencies in [Hz], [n_freq]
        arma::vec delay;               // Delays in [s] relative to the LOS delay |rx_pos - tx_pos| / c, [n_ray]
        arma::mat power;               // Coefficient powers (linear), without link gain; data from paths: path gain, [n_ray, n_freq]
        arma::vec aod;                 // Azimuth of departure in [rad], GCS, [n_ray]
        arma::vec eod;                 // Elevation of departure in [rad], GCS, [n_ray]
        arma::vec aoa;                 // Azimuth of arrival in [rad], GCS, [n_ray]
        arma::vec eoa;                 // Elevation of arrival in [rad], GCS, [n_ray]
        arma::cube polmat;             // Polarization transfer matrices incl. initial phases, row order of get_channels_*, [8, n_ray, n_freq]
        arma::u32_vec path_type;       // Path type, 0 = LOS, 1 = GR, 2 = NLOS, [n_ray]
        arma::u32_vec tap;             // Tap index, rays with equal index form one tap, [n_ray]
        arma::cx_vec gr_eps;           // Ground permittivity, used as conj(gr_eps), [n_freq] or empty; needed where a GR ray is recomputed
        arma::mat fbs_pos;             // First-bounce scatterer positions in [m], [3, n_ray]; empty until ssf_scatterers
        arma::mat lbs_pos;             // Last-bounce scatterer positions in [m], [3, n_ray]; empty until ssf_scatterers
        arma::u32_vec fallback;        // 1 = lengthened by the solver fallback, [n_ray]; empty until ssf_scatterers
        arma::cube vis_region;         // Visibility region at the Tx array per ray (TR 38.901 7.6.14.1.3): azimuth of the visible side in [rad] (GCS),
                                       // vertical side (+1 upper, -1 lower), a/W, b/H; [4, n_ray, n_freq]; empty = all elements see all rays
        gbsm_rays() {};                // Default constructor

        arma::uword n_ray() const;                     // Number of rays, length of 'delay'
        arma::uword n_freq() const;                    // Number of frequencies, length of 'center_freq'
        bool empty() const;                            // true if the object holds no rays
        std::string is_valid() const;                  // Empty string if the object is valid, else an error message
        arma::vec b_med(arma::uword i_freq = 0) const; // b_med of the Tx (to FBS) and the Rx (to LBS) in [m], [2]; NaN without scatterers or NLOS power
        arma::vec b_eff(arma::uword i_freq = 0) const; // b_eff of the Tx and the Rx in [m], [2]; NaN without scatterers or power
    };

    // First- and last-bounce scatterers of the rays of one link (two-bounce solver), in place
    // - Writes fbs_pos, lbs_pos and fallback; nothing else changes
    void ssf_scatterers(gbsm_rays &rays,       // Ray data of one link
                        double d_min = 2.0);   // Minimum distance of the scatterers to both ends in [m], > 0

    // Ray parameters of a set of links at the drop (TR 38.901 clause 7.5 steps 7 to 10, clauses 7.6.2.2 and 7.6.16)
    // - One geometry per call: the TR methods compute frequency 'i_freq' (with slice i_freq of 'rnd_ray');
    //   "quadriga" all frequencies; all other inputs as ssf_clusters and lsp_generate return them
    // - A pure function of the clusters, the LSPs and the random values: no seed, batch-independent
    void ssf_rays(
        const std::unordered_map<std::string, double> &scenpar, // Scenario parameters (NumClusters, NumSubPaths, PerCluster*, GR_enabled, PolVar_sigma)
        const double_mat &tx_pos,                               // Tx positions in [m], [3, 1], [1, 3] or [3, n_link]
        const double_mat &rx_pos,                               // Rx positions in [m], [3, n_link]
        const double_list &center_freq,                         // Carrier frequencies in [Hz], [n_freq]
        const arma::cube &lsp,                                  // LSPs from lsp_generate, [n_link, n_freq, 8]
        const arma::cube &lsp_mu,                               // Log-domain means from lsp_generate, [n_link, n_freq, 8]
        const arma::cube &lsp_sigma,                            // Log-domain std from lsp_generate, [n_link, n_freq, 8]
        const arma::cube &delay,                                // Cluster delays from ssf_clusters, [n_link, n_slot, n_freq] ("38.901_MF") or [n_link, n_slot, 1]
        const arma::cube &power,                                // Cluster powers from ssf_clusters, [n_link, n_slot, n_freq]
        const arma::cube &aod,                                  // Cluster AOD from ssf_clusters, size as 'delay'
        const arma::cube &eod,                                  // Cluster EOD from ssf_clusters, size as 'delay'
        const arma::cube &aoa,                                  // Cluster AOA from ssf_clusters, size as 'delay'
        const arma::cube &eoa,                                  // Cluster EOA from ssf_clusters, size as 'delay'
        const arma::cube &rnd_ray,                              // "ray" sets from gbsm_draw, [n_link, n_gen, n_freq] (TR methods: slice k = set k), [n_link, n_gen, 1] (TR methods: set i_freq; quadriga: set -1)
        std::vector<gbsm_rays> &rays,                           // Output: Ray data, n_link entries; fbs_pos, lbs_pos, fallback empty
        const std::string &method = "38.901",                   // "38.901", "38.901_MF", "38.901_LB", "38.901_MF_LB" or "quadriga"
        arma::uword i_freq = 0,                                 // TR methods: index into center_freq and slice of rnd_ray, 0-based; quadriga: must be 0
        const arma::cx_mat &gr_eps = arma::cx_mat(),            // Optional: Ground permittivity from lsp_generate, [n_link, n_freq]; required if GR_enabled
        const flag_list &flags = {"random_phase"},             // Options "pol_variability" (TR 7.6.16 polarisation power variability; TR methods only), "random_phase" (without: all initial phases 0), "sns_trp" (visibility regions at the Tx, TR 7.6.14.1.3: writes rays.vis_region)
        const arma::mat &rnd_cluster = arma::mat());             // Optional: shared "cluster" set with the SNS columns (gbsm_init flag "sns_trp"), [n_link, 13·N + 5]; required by "sns_trp"

    // Antenna-free paths of one link at one position
    // - "phase": use the outputs with get_channels_planar and the arrays at the positions of 'rays' (the displacement
    //   phase is in polmat); "drift": inputs of get_channels_spherical / get_channels_multifreq and qrt_paths_from_scatterers
    // - Rays with zero power at all frequencies are dropped, LOS and GR rays are kept
    // - Validity: "phase" up to about sqrt(lambda * b_eff / 8) per moving end (see gbsm_rays::b_eff),
    //   "drift" up to about 0.2 * b_med per moving end
    void ssf_paths(
        const gbsm_rays &rays,                   // Ray data of the link
        const double_list &link_gain_dB,         // Link gain -PL - O2I + 10·lg(SF) at the position in [dB], [n_freq]; 0 for data from paths
        arma::mat &path_gain,                    // Output: Path gains (linear), [n_path, n_freq]
        arma::vec &path_length,                  // Output: Path lengths in [m], [n_path]
        arma::cube &polmat,                      // Output: Polarization transfer matrices, [8, n_path, n_freq]
        const std::string &mobility = "auto",    // "phase", "drift" or "auto" (phase for the TR methods, drift for quadriga)
        const double_mat &tx_pos = {},           // Optional: Tx position in [m], [3, 1] or [1, 3]; empty = rays.tx_pos
        const double_mat &rx_pos = {},           // Optional: Rx position in [m], [3, 1] or [1, 3]; empty = rays.rx_pos
        const double_list &kf_ratio = {},        // Optional: K(position) / K(drop), [n_freq]; empty = 1
        const flag_list &flags = {},             // Options "oxygen" (TR 7.6.1 oxygen absorption from each path's own length); default: none
        arma::vec *aod = nullptr,                // Optional output: Azimuth of departure in [rad], [n_path]
        arma::vec *eod = nullptr,                // Optional output: Elevation of departure in [rad], [n_path]
        arma::vec *aoa = nullptr,                // Optional output: Azimuth of arrival in [rad], [n_path]
        arma::vec *eoa = nullptr,                // Optional output: Elevation of arrival in [rad], [n_path]
        arma::mat *fbs_pos = nullptr,            // Optional output: First-bounce scatterer positions in [m], [3, n_path]; "phase": [3, 0]
        arma::mat *lbs_pos = nullptr,            // Optional output: Last-bounce scatterer positions in [m], [3, n_path]; "phase": [3, 0]
        arma::u32_vec *path_type = nullptr,      // Optional output: Path type, 0 = LOS, 1 = GR, 2 = NLOS, [n_path]
        arma::uvec *ray_ind = nullptr);          // Optional output: Index of the ray in 'rays', 0-based, [n_path]

    // Ray data of one link from spherical path data (e.g. read with qrt_file_read)
    // - Delays from the path lengths, angles from the scatterer positions, power = path gain
    // - Fills a pre-initialised object; members of the right size keep their memory
    void gbsm_rays_from_paths(
        const double_list &center_freq,                   // Frequencies in [Hz], [n_freq]
        const double_mat &tx_pos,                         // Tx position in [m], [3, 1] or [1, 3]
        const double_mat &rx_pos,                         // Rx position in [m], [3, 1] or [1, 3]
        const arma::mat &fbs_pos,                         // First-bounce scatterer positions in [m], [3, n_path]
        const arma::mat &lbs_pos,                         // Last-bounce scatterer positions in [m], [3, n_path]
        const arma::mat &path_gain,                       // Path gains (linear), [n_path, n_freq]
        const arma::vec &path_length,                     // Path lengths in [m], [n_path]
        const arma::cube &polmat,                         // Polarization transfer matrices, [8, n_path, n_freq]
        gbsm_rays &rays,                                  // Output: Ray data, n_ray = n_path
        const std::string &method = "quadriga",           // Value of rays.method: GR power law and default mobility
        const arma::u32_vec &path_type = arma::u32_vec(), // Optional: Path type, 0 = LOS, 1 = GR, 2 = NLOS, [n_path]; empty = LOS where FBS = LBS on the direct line, else NLOS
        const arma::u32_vec &tap = arma::u32_vec(),       // Optional: Tap index, [n_path]; empty = one tap per path
        const arma::cx_vec &gr_eps = arma::cx_vec()); // Optional: Ground permittivity, used as conj(gr_eps), [n_freq]; needed where a GR path is recomputed

    // Channel coefficients of one link at one frequency over one segment (geometry-based stochastic model)
    // - Per snapshot get_channels_planar ("phase", arrays at the positions of 'rays', computed once per distinct
    //   orientation) or get_channels_spherical ("drift") with the paths of ssf_paths
    // - "taps": rays summed per tap, LOS and GR taps always present, tap count fixed per call; "rays": one path per ray
    // - Validity: see ssf_paths; the channel's 'par' reports the largest displacement relative to the limit
    //   ("phase": sqrt(lambda * b_eff / 8); "drift": 0.2 * b_med)
    channel<double> gbsm_single_link_channel(
        const arrayant<double> &tx_array,              // Tx antenna array, n_tx ports
        const arrayant<double> &rx_array,              // Rx antenna array, n_rx ports
        const gbsm_rays &rays,                         // Ray data of the link
        const double_list &link_gain_dB,               // Link gain -PL - O2I + 10·lg(SF) at rays.center_freq(i_freq) in [dB], [n_snap] or [1]
        const std::string &mobility = "auto",          // "phase", "drift" or "auto" (phase for the TR methods, drift for quadriga)
        const std::string &output = "taps",            // "taps" or "rays"
        arma::uword i_freq = 0,                        // Frequency index in rays.center_freq, 0-based; TR methods: 0 (one entry)
        const double_mat &tx_pos = {},                 // Optional: Tx positions in [m], [3, n_snap], [3, 1] or [1, 3]; empty = rays.tx_pos
        const double_mat &rx_pos = {},                 // Optional: Rx positions in [m], [3, n_snap], [3, 1] or [1, 3]; empty = rays.rx_pos
        const double_mat &tx_orientation = {},         // Optional: Tx Euler angles (bank, tilt, heading) in [rad], [3, n_snap], [3, 1] or [1, 3]; empty = 0
        const double_mat &rx_orientation = {},         // Optional: Rx Euler angles (bank, tilt, heading) in [rad], [3, n_snap], [3, 1] or [1, 3]; empty = 0
        const double_list &kf_ratio = {},              // Optional: K(snapshot) / K(drop) at rays.center_freq(i_freq), [n_snap] or [1]; empty = 1
        const double_mat &ray_loss_dB = {},            // Optional: Extra loss per ray at rays.center_freq(i_freq) in [dB], Inf allowed, [n_ray, n_snap] or [n_ray, 1]; empty = 0
        const flag_list &flags = {});                  // Options "oxygen" (TR 7.6.1 oxygen absorption from each path's own length), "use_absolute_delays" (LOS delay in all delays, as get_channels_*); default: none

    // ---- Blockage ----

    // Loss of rays by rectangular screens near the receiver (TR 38.901 clause 7.6.4.2, blockage model B)
    // - Each screen faces the ray, top and bottom edges horizontal; LOS uses both ends (Tx as source), NLOS and GR the
    //   receiver only (plane wave, TR) or both ends with their last-bounce scatterer as source ('lbs_pos')
    // - Losses of several screens add in dB; returns the loss in [dB], >= 0, [n_ray, n_freq]
    arma::mat screen_loss(
        const double_list &center_freq,       // Carrier frequencies in [Hz], [n_freq]
        const double_mat &tx_pos,             // Tx position in [m], [3, 1] or [1, 3]; used by LOS rays
        const double_mat &rx_pos,             // Rx position in [m], [3, 1] or [1, 3]
        const arma::vec &aoa,                 // Azimuth of arrival in [rad], GCS, [n_ray]
        const arma::vec &eoa,                 // Elevation of arrival in [rad], GCS, [n_ray]
        const double_mat &screen_pos,         // Screen centres in [m], [3, n_screen]
        const double_mat &screen_size,        // Width and height in [m], [2, n_screen]
        const arma::u32_vec &path_type = {},  // Optional: Path type, 0 = LOS, 1 = GR, 2 = NLOS, [n_ray]; empty = all NLOS
        const arma::mat &lbs_pos = {});       // Optional: Last-bounce scatterer positions in [m], [3, n_ray]; empty = TR plane-wave form for NLOS and GR
}

#endif
