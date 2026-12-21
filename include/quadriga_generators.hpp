// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#ifndef quadriga_generators_H
#define quadriga_generators_H

#include <armadillo>
#include <cmath>
#include <complex>
#include <string>
#include <unordered_map>
#include <vector>

#include "quadriga_common.hpp"
#include "quadriga_layout.hpp"

namespace quadriga_lib
{
    // ---- Channel generators ----

    // Generate the channels of a CDL model of TR 38.901 or TR 38.811 with real antenna arrays
    // - Each row of the model table is one path; ds_kf, spread_deg, mean_deg and window change the table first
    // - All inputs describe the downlink; "uplink" reverses the finished channel
    // - Returns one channel per realization, [n_drop]
    std::vector<channel<double>> get_channels_cdl(
        const arrayant<double> &tx_array,      // Tx antenna array (BS, departure side of the tables) with n_tx ports
        const arrayant<double> &rx_array,      // Rx antenna array (UT, arrival side) with n_rx ports
        const std::string &model,              // "CDL-A" to "CDL-E" or "NTN-CDL-A" to "NTN-CDL-D"
        double center_freq = 3.5e9,            // Center frequency in Hz, > 0
        arma::uword n_drop = 1,                // Number of independent realizations, >= 1
        arma::sword seed = -1,                 // Seed, >= 0; -1 = system random device
        const flag_list &flags = {},           // Options "uplink", "raw", "keeplos", "scale"; default: none
        const double_list &ds_kf = {},         // RMS delay spread, K-factor {ds, kf_dB} in s, dB; NaN or missing = default
        const double_list &time_grid = {},     // {observation_time, update_interval} in s; empty: one snapshot
        const double_mat &tx_velocity = {},    // Tx velocity in m/s; empty: 0, [3, 1] or [1, 3]
        const double_mat &rx_velocity = {},    // Rx velocity in m/s; empty: 0, [3, 1] or [1, 3]
        const double_mat &tx_orientation = {}, // Tx orientation (bank, tilt, heading) in rad; empty: 0, [3, 1] or [1, 3]
        const double_mat &rx_orientation = {}, // Rx orientation (bank, tilt, heading) in rad; empty: 0, [3, 1] or [1, 3]
        const double_list &spread_deg = {},    // Cluster angular spreads {ASD, ASA, ESD, ESA} in deg, >= 0; NaN or missing = not scaled
        const double_list &mean_deg = {},      // Cluster mean angles {AOD, AOA, EOD, EOA} in deg; NaN or missing = model mean
        const double_list &window = {},        // Delay window {start, end} in s; empty: none
        arma::cx_cube *corr = nullptr);        // Optional output: Spatial correlation of each path, [n_rx * n_tx, n_rx * n_tx, n_path]

    // Generate the channels of the IEEE 802.11 indoor models in one call
    // - Models A to F of TGn with the extensions of TGac, TGah and TGax; all paths and the motion are horizontal
    // - Returns one channel per STA to its serving AP or, with "all", one per AP and STA, AP fastest
    std::vector<channel<double>> get_channels_ieee_indoor(
        const arrayant<double> &ap_array,      // AP antenna array, used by all APs
        const arrayant<double> &sta_array,     // STA antenna array
        const std::string &channel_type,       // TGn model "A" to "F"
        double center_freq = 5.25e9,           // Center frequency in Hz, > 100 MHz; below 1 GHz: TGah values
        arma::uword n_sta = 1,                 // STAs placed at each AP, after those of sta_pos; 0 = only those of sta_pos
        arma::sword seed = -1,                 // Seed, >= 0; -1 = system random device
        const flag_list &flags = {},           // Options "all", "uplink", "los", "nlos", "nolinkgain"; default: none
        double tap_spacing = 10.0e-9,          // Tap spacing in s, 10 ns divided by a power of 2
        arma::uword n_subpath = 20,            // Sub-paths per tap, >= 1
        const double_mat &n_floors = {},       // Floors between AP and STA, 0 to 4; empty: 0, [1], [n_sta_total] or [n_sta_total, n_ap]
        const double_mat &n_walls = {},        // Walls between AP and STA; empty: 0, sizes as n_floors
        const double_list &time_grid = {},     // {observation_time, update_interval} in s; empty: one snapshot
        const double_list &doppler = {},       // {speed_sta, speed_env, speed_vehicle, mains_freq} in m/s, m/s, m/s, Hz; NaN or missing = TGn value
        const double_mat &sta_pos = {},        // STA positions in m; missing or NaN z = 3 m per floor above the first AP, [2 or 3, n_pos] or [1, 3]
        const double_mat &ap_pos = {},         // AP positions in m; missing or NaN z = 0; empty: one AP at the origin, [2 or 3, n_ap] or [1, 3]
        const double_mat &sta_angles_deg = {}, // {heading, aod_nlos_offset, aoa_nlos_offset} of sta_pos in deg; NaN = default, [1 to 3, n_pos]
        const double_list &modelpar = {},      // {kf_dB, xpr_nlos_dB, xpr_los_dB, sf_los_dB, sf_nlos_dB, d_bp, wall_loss_dB}, d_bp in m, others in dB; NaN or missing = model default
        arma::mat *gain_dB = nullptr,          // Optional output: Coupling gain in dB, [n_sta_total, n_ap]
        arma::umat *chan_ind = nullptr);       // Optional output: 0-based {AP, STA, frequency, link, serving AP} per channel, [5, n_channel]

    // Calculate MIMO channel coefficients and delays for paths over an intelligent reflecting surface
    // - Combines each path from the Tx to the IRS (segment 1) with each path from the IRS to the Rx (segment 2)
    // - The IRS port weights hold the reflection weights, one column per codebook entry
    // - The outputs have the n_path_irs path pairs above threshold_dB, or those set in active_path
    template <typename dtype>
    void get_channels_irs(
        const arrayant<dtype> &tx_array,              // Tx antenna array with n_tx ports
        const arrayant<dtype> &rx_array,              // Rx antenna array with n_rx ports
        const arrayant<dtype> &irs_array,             // IRS antenna array with n_irs elements and the reflection weights
        const double_mat &tx_pos,                     // Tx position in m, [3, 1] or [1, 3]
        const double_mat &tx_orientation,             // Tx orientation (bank, tilt, heading) in rad, [3, 1] or [1, 3]
        const double_mat &rx_pos,                     // Rx position in m, [3, 1] or [1, 3]
        const double_mat &rx_orientation,             // Rx orientation (bank, tilt, heading) in rad, [3, 1] or [1, 3]
        const double_mat &irs_pos,                    // IRS position in m, [3, 1] or [1, 3]
        const double_mat &irs_orientation,            // IRS orientation (bank, tilt, heading) in rad, [3, 1] or [1, 3]
        const arma::Mat<dtype> &fbs_pos_1,            // First-bounce scatterer positions of segment 1 in m, [3, n_path_1]
        const arma::Mat<dtype> &lbs_pos_1,            // Last-bounce scatterer positions of segment 1 in m, [3, n_path_1]
        const arma::Col<dtype> &path_gain_1,          // Path gains of segment 1, linear power, [n_path_1]
        const arma::Col<dtype> &path_length_1,        // Path lengths of segment 1 in m, Tx to IRS phase center, [n_path_1]
        const arma::Mat<dtype> &polmat_1,             // Jones matrices of segment 1, interleaved complex, [8, n_path_1]
        const arma::Mat<dtype> &fbs_pos_2,            // First-bounce scatterer positions of segment 2 in m, [3, n_path_2]
        const arma::Mat<dtype> &lbs_pos_2,            // Last-bounce scatterer positions of segment 2 in m, [3, n_path_2]
        const arma::Col<dtype> &path_gain_2,          // Path gains of segment 2, linear power, [n_path_2]
        const arma::Col<dtype> &path_length_2,        // Path lengths of segment 2 in m, IRS to Rx phase center, [n_path_2]
        const arma::Mat<dtype> &polmat_2,             // Jones matrices of segment 2, interleaved complex, [8, n_path_2]
        arma::Cube<std::complex<dtype>> &coeff,       // Output: Channel coefficients, [n_rx, n_tx, n_path_irs]
        arma::Cube<dtype> &delay,                     // Output: Delays in s, [n_rx, n_tx, n_path_irs]
        arma::uword i_irs = 0,                        // Codebook entry, 0-based column of the IRS port weights
        double threshold_dB = -140.0,                 // Minimum power in dB of the strongest coefficient of a kept path pair
        double center_freq = 0.0,                     // Center frequency in Hz; 0 or NaN: no delay phase
        const flag_list &flags = {},                  // Options "absolute"; default: none
        arma::Cube<dtype> *aod = nullptr,             // Optional output: Azimuth of departure in rad, [n_rx, n_tx, n_path_irs]
        arma::Cube<dtype> *eod = nullptr,             // Optional output: Elevation of departure in rad, [n_rx, n_tx, n_path_irs]
        arma::Cube<dtype> *aoa = nullptr,             // Optional output: Azimuth of arrival in rad, [n_rx, n_tx, n_path_irs]
        arma::Cube<dtype> *eoa = nullptr,             // Optional output: Elevation of arrival in rad, [n_rx, n_tx, n_path_irs]
        const arrayant<dtype> &irs_array_2 = {},      // IRS patterns for segment 2, n_irs elements; empty: irs_array
        const std::vector<bool> &active_path = {},    // Path pairs to keep; empty: by threshold_dB, [n_path_1 * n_path_2]
        std::vector<bool> *active_path_out = nullptr, // Optional output: Kept path pairs, [n_path_1 * n_path_2]
        int use_kernel = 0);                          // Kernel of both segments: 0 = auto, 1 = GENERIC, 2 = AVX2

    // Calculate MIMO channel coefficients and delays for spherical wave propagation at several frequencies
    // - As get_channels_spherical, with frequency-dependent antennas, path gains and Jones matrices, for radio and sound
    // - Interpolates antennas, path_gain and polmat to the output frequencies freq_new
    // - The outputs have one cube per output frequency with n_out = n_path paths, one more with "losfirst"
    template <typename dtype>
    void get_channels_multifreq(
        const std::vector<arrayant<dtype>> &tx_array,        // Tx multi-frequency antenna array with n_tx ports
        const std::vector<arrayant<dtype>> &rx_array,        // Rx multi-frequency antenna array with n_rx ports
        const double_mat &tx_pos,                            // Tx position in m, [3, 1] or [1, 3]
        const double_mat &tx_orientation,                    // Tx orientation (bank, tilt, heading) in rad, [3, 1] or [1, 3]
        const double_mat &rx_pos,                            // Rx position in m, [3, 1] or [1, 3]
        const double_mat &rx_orientation,                    // Rx orientation (bank, tilt, heading) in rad, [3, 1] or [1, 3]
        const arma::Mat<dtype> &fbs_pos,                     // First-bounce scatterer positions in m, [3, n_path]
        const arma::Mat<dtype> &lbs_pos,                     // Last-bounce scatterer positions in m, [3, n_path]
        const arma::Mat<dtype> &path_gain,                   // Path gains at the frequencies freq, linear power, [n_path, n_freq]
        const arma::Col<dtype> &path_length,                 // Path lengths in m between the phase centers, [n_path]
        const arma::Cube<dtype> &polmat,                     // Jones matrices or scalars (sound) at freq, [8 or 2, n_path, n_freq]
        const double_list &freq,                             // Sample frequencies of path_gain and polmat in Hz, [n_freq]
        const double_list &freq_new,                         // Output frequencies in Hz, [n_freq_new]
        std::vector<arma::Cube<std::complex<dtype>>> &coeff, // Output: Channel coefficients, [n_freq_new][n_rx, n_tx, n_out]
        std::vector<arma::Cube<dtype>> &delay,               // Output: Delays in s, [n_freq_new][n_rx, n_tx, n_out]
        const flag_list &flags = {},                         // Options "absolute", "losfirst"; default: none
        double propagation_speed = 299792458.0,              // Wave speed in m/s, > 0
        int use_kernel = 0);                                 // Kernel of the antenna interpolation: 0 = auto, 1 = GENERIC, 2 = AVX2

    // Calculate MIMO channel coefficients and delays for planar wave propagation
    // - A path is given by its departure and arrival angles, which all elements of an array share
    // - The positions enter only through the Tx-Rx distance (relative delays, LOS path)
    // - The outputs have n_out = n_path paths, one more with "losfirst"
    template <typename dtype>
    void get_channels_planar(
        const arrayant<dtype> &tx_array,                            // Tx antenna array with n_tx ports
        const arrayant<dtype> &rx_array,                            // Rx antenna array with n_rx ports
        const double_mat &tx_pos,                                   // Tx position in m, [3, 1] or [1, 3]
        const double_mat &tx_orientation,                           // Tx orientation (bank, tilt, heading) in rad, [3, 1] or [1, 3]
        const double_mat &rx_pos,                                   // Rx position in m, [3, 1] or [1, 3]
        const double_mat &rx_orientation,                           // Rx orientation (bank, tilt, heading) in rad, [3, 1] or [1, 3]
        const arma::Col<dtype> &aod,                                // Azimuth of departure in rad, [n_path]
        const arma::Col<dtype> &eod,                                // Elevation of departure in rad, [n_path]
        const arma::Col<dtype> &aoa,                                // Azimuth of arrival in rad, [n_path]
        const arma::Col<dtype> &eoa,                                // Elevation of arrival in rad, [n_path]
        const arma::Col<dtype> &path_gain,                          // Path gains, linear power, [n_path]
        const arma::Col<dtype> &path_length,                        // Path lengths in m between the phase centers, [n_path]
        const arma::Mat<dtype> &polmat,                             // Jones matrices, interleaved complex, [8, n_path]
        arma::Cube<std::complex<dtype>> &coeff,                     // Output: Channel coefficients, [n_rx, n_tx, n_out]
        arma::Cube<dtype> &delay,                                   // Output: Delays in s, [n_rx, n_tx, n_out]
        double center_freq = 0.0,                                   // Center frequency in Hz; 0 or NaN: no delay phase
        const flag_list &flags = {},                                // Options "absolute", "losfirst"; default: none
        const arma::Mat<std::complex<dtype>> &tx_element_gain = {}, // Complex gain per Tx element and path; empty: 1, [n_tx_elements, n_path]
        arma::Col<dtype> *rx_Doppler = nullptr,                     // Optional output: Doppler weights, Rx moving along its x-axis, [n_out]
        int use_kernel = 0);                                        // Kernel of the antenna interpolation: 0 = auto, 1 = GENERIC, 2 = AVX2

    // Vector form: several snapshots, with one entry per snapshot in the path inputs and the outputs
    // - The snapshots are computed in parallel; one column in tx_pos, rx_pos or an orientation holds for all snapshots
    // - tx_element_gain applies to all snapshots
    template <typename dtype>
    void get_channels_planar(
        const arrayant<dtype> &tx_array,                            // Tx antenna array with n_tx ports
        const arrayant<dtype> &rx_array,                            // Rx antenna array with n_rx ports
        const double_mat &tx_pos,                                   // Tx positions in m, [3, n_snap], [3, 1] or [1, 3]
        const double_mat &tx_orientation,                           // Tx orientations (bank, tilt, heading) in rad, [3, n_snap], [3, 1] or [1, 3]
        const double_mat &rx_pos,                                   // Rx positions in m, [3, n_snap], [3, 1] or [1, 3]
        const double_mat &rx_orientation,                           // Rx orientations (bank, tilt, heading) in rad, [3, n_snap], [3, 1] or [1, 3]
        const std::vector<arma::Col<dtype>> &aod,                   // Azimuth of departure in rad, [n_snap][n_path]
        const std::vector<arma::Col<dtype>> &eod,                   // Elevation of departure in rad, [n_snap][n_path]
        const std::vector<arma::Col<dtype>> &aoa,                   // Azimuth of arrival in rad, [n_snap][n_path]
        const std::vector<arma::Col<dtype>> &eoa,                   // Elevation of arrival in rad, [n_snap][n_path]
        const std::vector<arma::Col<dtype>> &path_gain,             // Path gains, linear power, [n_snap][n_path]
        const std::vector<arma::Col<dtype>> &path_length,           // Path lengths in m between the phase centers, [n_snap][n_path]
        const std::vector<arma::Mat<dtype>> &polmat,                // Jones matrices, interleaved complex, [n_snap][8, n_path]
        std::vector<arma::Cube<std::complex<dtype>>> &coeff,        // Output: Channel coefficients, [n_snap][n_rx, n_tx, n_out]
        std::vector<arma::Cube<dtype>> &delay,                      // Output: Delays in s, [n_snap][n_rx, n_tx, n_out]
        double center_freq = 0.0,                                   // Center frequency in Hz; 0 or NaN: no delay phase
        const flag_list &flags = {},                                // Options "absolute", "losfirst"; default: none
        const arma::Mat<std::complex<dtype>> &tx_element_gain = {}, // Complex gain per Tx element and path; empty: 1, [n_tx_elements, n_path]
        std::vector<arma::Col<dtype>> *rx_Doppler = nullptr,        // Optional output: Doppler weights, Rx moving along its x-axis, [n_snap][n_out]
        int use_kernel = 0);                                        // Kernel of the antenna interpolation: 0 = auto, 1 = GENERIC, 2 = AVX2

    // Calculate MIMO channel coefficients and delays for spherical wave propagation
    // - Every element sees each path from its own position, so delays and phases follow the geometry
    // - A path runs from the Tx over its first- and last-bounce scatterer to the Rx
    // - The outputs have n_out = n_path paths, one more with "losfirst"
    template <typename dtype>
    void get_channels_spherical(
        const arrayant<dtype> &tx_array,                            // Tx antenna array with n_tx ports
        const arrayant<dtype> &rx_array,                            // Rx antenna array with n_rx ports
        const double_mat &tx_pos,                                   // Tx position in m, [3, 1] or [1, 3]
        const double_mat &tx_orientation,                           // Tx orientation (bank, tilt, heading) in rad, [3, 1] or [1, 3]
        const double_mat &rx_pos,                                   // Rx position in m, [3, 1] or [1, 3]
        const double_mat &rx_orientation,                           // Rx orientation (bank, tilt, heading) in rad, [3, 1] or [1, 3]
        const arma::Mat<dtype> &fbs_pos,                            // First-bounce scatterer positions in m, [3, n_path]
        const arma::Mat<dtype> &lbs_pos,                            // Last-bounce scatterer positions in m, [3, n_path]
        const arma::Col<dtype> &path_gain,                          // Path gains, linear power, [n_path]
        const arma::Col<dtype> &path_length,                        // Path lengths in m; 0 = from the scatterers, [n_path]
        const arma::Mat<dtype> &polmat,                             // Jones matrices, interleaved complex, [8, n_path]
        arma::Cube<std::complex<dtype>> &coeff,                     // Output: Channel coefficients, [n_rx, n_tx, n_out]
        arma::Cube<dtype> &delay,                                   // Output: Delays in s, [n_rx, n_tx, n_out]
        double center_freq = 0.0,                                   // Center frequency in Hz; 0 or NaN: no delay phase
        const flag_list &flags = {},                                // Options "absolute", "losfirst"; default: none
        const arma::Mat<std::complex<dtype>> &tx_element_gain = {}, // Complex gain per Tx element and path; empty: 1, [n_tx_elements, n_path]
        arma::Cube<dtype> *aod = nullptr,                           // Optional output: Azimuth of departure in rad, [n_rx, n_tx, n_out]
        arma::Cube<dtype> *eod = nullptr,                           // Optional output: Elevation of departure in rad, [n_rx, n_tx, n_out]
        arma::Cube<dtype> *aoa = nullptr,                           // Optional output: Azimuth of arrival in rad, [n_rx, n_tx, n_out]
        arma::Cube<dtype> *eoa = nullptr,                           // Optional output: Elevation of arrival in rad, [n_rx, n_tx, n_out]
        int use_kernel = 0);                                        // Kernel: 0 = auto, 1 = GENERIC, 2 = AVX2

    // Vector form: several snapshots, with one entry per snapshot in the path inputs and the outputs
    // - The snapshots are computed in parallel; one column in tx_pos, rx_pos or an orientation holds for all snapshots
    // - tx_element_gain applies to all snapshots
    template <typename dtype>
    void get_channels_spherical(
        const arrayant<dtype> &tx_array,                            // Tx antenna array with n_tx ports
        const arrayant<dtype> &rx_array,                            // Rx antenna array with n_rx ports
        const double_mat &tx_pos,                                   // Tx positions in m, [3, n_snap], [3, 1] or [1, 3]
        const double_mat &tx_orientation,                           // Tx orientations (bank, tilt, heading) in rad, [3, n_snap], [3, 1] or [1, 3]
        const double_mat &rx_pos,                                   // Rx positions in m, [3, n_snap], [3, 1] or [1, 3]
        const double_mat &rx_orientation,                           // Rx orientations (bank, tilt, heading) in rad, [3, n_snap], [3, 1] or [1, 3]
        const std::vector<arma::Mat<dtype>> &fbs_pos,               // First-bounce scatterer positions in m, [n_snap][3, n_path]
        const std::vector<arma::Mat<dtype>> &lbs_pos,               // Last-bounce scatterer positions in m, [n_snap][3, n_path]
        const std::vector<arma::Col<dtype>> &path_gain,             // Path gains, linear power, [n_snap][n_path]
        const std::vector<arma::Col<dtype>> &path_length,           // Path lengths in m; 0 = from the scatterers, [n_snap][n_path]
        const std::vector<arma::Mat<dtype>> &polmat,                // Jones matrices, interleaved complex, [n_snap][8, n_path]
        std::vector<arma::Cube<std::complex<dtype>>> &coeff,        // Output: Channel coefficients, [n_snap][n_rx, n_tx, n_out]
        std::vector<arma::Cube<dtype>> &delay,                      // Output: Delays in s, [n_snap][n_rx, n_tx, n_out]
        double center_freq = 0.0,                                   // Center frequency in Hz; 0 or NaN: no delay phase
        const flag_list &flags = {},                                // Options "absolute", "losfirst"; default: none
        const arma::Mat<std::complex<dtype>> &tx_element_gain = {}, // Complex gain per Tx element and path; empty: 1, [n_tx_elements, n_path]
        std::vector<arma::Cube<dtype>> *aod = nullptr,              // Optional output: Azimuth of departure in rad, [n_snap][n_rx, n_tx, n_out]
        std::vector<arma::Cube<dtype>> *eod = nullptr,              // Optional output: Elevation of departure in rad, [n_snap][n_rx, n_tx, n_out]
        std::vector<arma::Cube<dtype>> *aoa = nullptr,              // Optional output: Azimuth of arrival in rad, [n_snap][n_rx, n_tx, n_out]
        std::vector<arma::Cube<dtype>> *eoa = nullptr,              // Optional output: Elevation of arrival in rad, [n_snap][n_rx, n_tx, n_out]
        int use_kernel = 0);                                        // Kernel: 0 = auto, 1 = GENERIC, 2 = AVX2

    // Generate the channels of a TDL model of TR 38.901 or TR 38.811, or a 3GPP test profile
    // - Each tap is one path with its own fading for every port pair, independent or correlated by corr
    // - All inputs describe the downlink; "uplink" reverses the finished channel
    // - Returns one channel per realization, [n_drop]
    std::vector<channel<double>> get_channels_tdl(
        const std::string &model,             // "TDL-A" to "TDL-E", "NTN-TDL-A" to "NTN-TDL-D", or a test profile, e.g. "TDLA30", "EPA"
        arma::uword n_tx = 1,                 // Number of Tx (BS) ports, >= 1
        arma::uword n_rx = 1,                 // Number of Rx (UT) ports, >= 1
        double center_freq = 3.5e9,           // Center frequency in Hz, > 0, only stored in the channels
        arma::uword n_drop = 1,               // Number of independent realizations, >= 1
        arma::sword seed = -1,                // Seed, >= 0; -1 = system random device
        const flag_list &flags = {},          // Options "uplink", "raw"; default: none
        const double_list &ds_kf = {},        // RMS delay spread, K-factor {ds, kf_dB} in s, dB; NaN or missing = default
        const double_list &time_grid = {},    // {observation_time, update_interval} in s; empty: one snapshot
        const double_list &doppler = {},      // {max_doppler, doppler_shift} in Hz: maximum Doppler shift, shift of all paths; missing = 0
        const arma::cx_cube &corr = {},       // Fading correlation; empty: independent, [n_rx * n_tx, n_rx * n_tx, 1 or n_path]
        const arma::cx_mat &los_matrix = {},  // LOS coefficients of the port pairs; empty: all ones, [n_rx, n_tx]
        const double_list &tx_beam_deg = {},  // Tx beam, full widths {azimuth, elevation} in deg, or one for both; empty: isotropic
        const double_list &rx_beam_deg = {},  // Rx beam, as tx_beam_deg
        const double_list &beam_dir_deg = {}, // Beam directions {AOD, AOA, EOD, EOA} in deg; NaN or missing = strongest row
        const double_list &window = {},       // Delay window {start, end} in s; empty: none
        arma::uword n_sin = 32);              // Number of waves per fading process, >= 1

    // Generate the channels of a TR 38.901 scenario in one call
    // - The scenario sets the BS layout and the drop of the UTs; tuple entries that are NaN or omitted keep its values
    // - Returns one channel per UT and frequency, UT fastest, to the serving BS sector of the UT
    // - With "site" or "all", returns one per BS sector, UT and frequency, BS sector fastest
    std::vector<channel<double>> get_channels_tr38901(
        const std::vector<arrayant<double>> &bs_array,               // BS antenna array, used by every sector, [1 or n_freq]
        const std::vector<arrayant<double>> &ut_array,               // UT antenna array, [1 or n_freq]
        const std::string &scenario,                                 // "UMa", "UMi", "RMa", "SMa", "InH_Open", "InH_Mixed", "InF_SL", "InF_DL", "InF_SH", "InF_DH" or "InF_HH"
        const double_list &center_freq = {3.5e9},                    // Center frequencies in Hz, strictly ascending, [n_freq]
        arma::uword n_ut = 1,                                        // UTs per cell, or in total with "global"; 0 = only the UTs of ut_pos
        arma::sword seed = -1,                                       // Seed, >= 0; -1 = system random device
        const flag_list &flags = {},                                 // Options "site", "all", "rays", "uplink", "global", "wrap", "los", "nlos", "rsrp", "nolinkgain", "oxygen", "blockage", "selfblock", "nearfield", "sns", "grip"; default: none
        const double_list &spacing = {},                             // Distances between the BSs {d_x, d_y} in m; hexagonal: d_x = ISD
        const double_list &grid = {},                                // {n_x, n_y, n_sector}; hexagonal: n_x = rings of sites
        const double_list &area = {},                                // {length, width, height} in m of the hall, or of the drop area with bs_pos
        const double_list &bs = {},                                  // {height, tilt, azimuth_offset} of the BSs in m, deg, deg
        const double_list &ut = {},                                  // {height, min_distance, speed, bank, tilt, heading, direction} in m, m/s, deg
        const double_list &indoor = {},                              // {indoor_ratio, min_floors, max_floors, floor_height}, height in m
        const double_list &time_grid = {},                           // {observation_time, update_interval} in s; empty: one snapshot
        const double_list &anchor = {},                              // {anchor_freq, bandwidth, n_ray_max}, first two in Hz, as in init_link_states
        const std::string &method = "",                              // Method of ssf_rays; "" = "38.901" for one frequency, "38.901_MF" for several
        double o2i_low = NAN,                                        // Share of buildings with the low-loss O2I model, 0 to 1; NaN = scenario value
        const double_mat &ut_pos = {},                               // UT positions in m, before the random UTs; NaN z = usual UT height, [3, n_pos]
        const double_mat &bs_pos = {},                               // BS site positions in m, not the scenario grid; NaN z = BS height, [3, n_site]
        const std::unordered_map<std::string, double> &scenpar = {}, // Overrides of scenario parameters, as in generate_layout
        const std::vector<std::string> &config_dirs = {},            // Folders of user conf files, searched before the shipped folder
        arma::mat *gain_dB = nullptr,                                // Optional output: Coupling gain or RSRP in dB, [n_ut_total, n_bs_node]
        layout *layout_out = nullptr,                                // Optional output: Simulated layout with link states and pairing
        arma::umat *chan_ind = nullptr);                             // Optional output: {BS sector, UT, frequency, link, serving BS sector} of each channel, 0-based, [5, n_channel]
}

#endif
