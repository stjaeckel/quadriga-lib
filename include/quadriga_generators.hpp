// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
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

    // Generate the channels of a CDL model of TR 38.901 clause 7.7.1 or TR 38.811 clause 6.9.1 with real antenna arrays
    // - One channel per realization; the model table is scaled by ds_kf, spread_deg, mean_deg and window first
    // - Angle tuples {AOD, AOA, EOD, EOA} in [deg], elevation = 90 - zenith (unlike channel::path_angles)
    std::vector<channel<double>> get_channels_cdl(
        const arrayant<double> &tx_array,      // Tx antenna array (departure side of the tables)
        const arrayant<double> &rx_array,      // Rx antenna array (arrival side of the tables)
        const std::string &model,              // "CDL-A" to "CDL-E" or "NTN-CDL-A" to "NTN-CDL-D"
        double center_freq = 3.5e9,            // Carrier frequency in [Hz], finite, > 0
        arma::uword n_drop = 1,                // Number of independent realizations, >= 1
        arma::sword seed = -1,                 // Seed >= 0; -1 = system random device
        const flag_list &flags = {},            // Options "uplink" (reversed channel), "raw" (table powers; without it, powers sum to 1), "keeplos" (eq. 7.7-6), "scale" (cluster widths)
        const double_list &ds_kf = {},         // {ds, kf_dB}: RMS delay spread in [s], > 0, and K-factor in [dB], LOS over all fading power, may be +-Inf; NaN or missing = model default
        const double_list &time_grid = {},     // {observation_time, update_interval} in [s], as get_channels_tr38901; empty = one snapshot
        const double_mat &tx_velocity = {},    // Tx velocity in [m/s], [3, 1] or [1, 3]; empty = 0
        const double_mat &rx_velocity = {},    // Rx velocity in [m/s], [3, 1] or [1, 3]; empty = 0
        const double_mat &tx_orientation = {}, // Tx Euler angles (bank, tilt, heading) in [rad], [3, 1] or [1, 3]; empty = 0
        const double_mat &rx_orientation = {}, // Rx Euler angles (bank, tilt, heading) in [rad], [3, 1] or [1, 3]; empty = 0
        const double_list &spread_deg = {},    // Cluster angular spreads {ASD, ASA, ESD, ESA} in [deg], >= 0
        const double_list &mean_deg = {},      // Cluster mean angles {AOD, AOA, EOD, EOA} in [deg]; NTN: EOD = -satellite elevation
        const double_list &window = {},        // Delay window {start, end} in [s], 0 <= start <= end, both included; empty = none
        arma::cx_cube *corr = nullptr);        // Output: spatial correlation per path, [n_rx*n_tx, n_rx*n_tx, n_path]

    // Generate the channels of the IEEE 802.11 indoor models TGn, TGac, TGah and TGax in one call
    // - One channel per STA to its serving AP (highest gain_dB) or, with "all", per AP and STA; outputs as get_channels_tr38901
    // - 2D model: azimuth angles only, motion in the horizontal plane; the path loss uses the 3D distance
    std::vector<channel<double>> get_channels_ieee_indoor(
        const arrayant<double> &ap_array,         // AP antenna array, all APs use it
        const arrayant<double> &sta_array,        // STA antenna array
        const std::string &channel_type,          // TGn model "A" to "F"
        double center_freq = 5.25e9,              // Carrier frequency in [Hz], > 100 MHz; below 1 GHz: TGah
        arma::uword n_sta = 1,                    // STAs placed at each AP, after those of sta_pos; 0 = only those of sta_pos
        arma::sword seed = -1,                    // Seed >= 0; -1 = system random device
        const flag_list &flags = {},              // Options "all", "uplink", "los", "nlos", "nolinkgain"
        double tap_spacing = 10.0e-9,             // Tap spacing in [s], 10 ns divided by a power of 2 (TGac)
        arma::uword n_subpath = 20,               // Sub-paths per tap, >= 1
        const double_mat &n_floors = {},          // Floors between AP and STA, 0 to 4; [1], [n_sta_total] or [n_sta_total, n_ap]; empty = 0
        const double_mat &n_walls = {},           // Walls between AP and STA (TGax); shapes as n_floors; empty = 0
        const double_list &time_grid = {},        // {observation_time, update_interval} in [s], as get_channels_tr38901; empty = one snapshot
        const double_list &doppler = {},          // {speed_sta, speed_env, speed_vehicle} in [m/s], mains_freq in [Hz]; NaN or missing = TGn value
        const double_mat &sta_pos = {},           // STA positions in [m], [2 or 3, n_pos]; NaN z = 3 m per floor above the first AP
        const double_mat &ap_pos = {},            // AP positions in [m], [2 or 3, n_ap]; empty = one AP at the origin
        const double_mat &sta_angles_deg = {},    // {heading, aod_nlos_offset, aoa_nlos_offset} in [deg] per STA of sta_pos, [1 to 3, n_pos]; NaN = default
        const double_list &modelpar = {},         // {kf_dB, xpr_nlos_dB, xpr_los_dB, sf_los_dB, sf_nlos_dB, d_bp, wall_loss_dB}; NaN or missing = model default
        arma::mat *gain_dB = nullptr,             // Output: coupling gain in [dB], [n_sta_total, n_ap]
        arma::umat *chan_ind = nullptr);          // Output: indices {AP, STA, frequency, link, serving AP} of each channel, [5, n_channel]

    // Calculate channels for Intelligent Reflective Surfaces (IRS)
    // - IRS is provided as a 3rd antenna array model comprised of 'n_irs' elements
    // - Requires 2 channel segments: (1) TX -> IRS and (2) IRS -> RX
    // - Assumes a low-rank channel where the IRS creates additional multipath components
    // - The IRS weights (phase shifts) are provided as Port weights of the IRS array (column vectors); it must not be empty
    // - Multiple columns in the Port weights can be seen as multiple IRS codebook entries. Only one entry can be selected
    // - Generates n_path_irs output paths where n_path_irs <= n_path_1 * n_path_2
    // - By default the 'irs_array' for both, the receive (TX-IRS) and receive (IRS-RX) direction.
    // - If different IRS patterns are required for the receive (IRS-RX) direction, a second IRS array can be supplied as optional input
    // - The optional output 'active_path_out' flags which of the n_path_1 * n_path_2 paths are in the output
    template <typename dtype> // Supported types: float or double
    void get_channels_irs(
        const arrayant<dtype> &tx_array,                            // Transmit antenna array with 'n_tx' elements (= ports after the port weights)
        const arrayant<dtype> &rx_array,                            // Receive antenna array with 'n_rx' elements (= ports after the port weights)
        const arrayant<dtype> &irs_array,                           // IRS array with 'n_irs' elements (only one port can be selected for channel generation)
        const double_mat &tx_pos,                                   // Transmitter position in Cartesian coordinates [m], [3, 1] or [1, 3]
        const double_mat &tx_orientation,                           // Transmitter orientation (bank, tilt, heading) in [rad], [3, 1] or [1, 3]
        const double_mat &rx_pos,                                   // Receiver position in Cartesian coordinates [m], [3, 1] or [1, 3]
        const double_mat &rx_orientation,                           // Receiver orientation (bank, tilt, heading) in [rad], [3, 1] or [1, 3]
        const double_mat &irs_pos,                                  // IRS position in Cartesian coordinates [m], [3, 1] or [1, 3]
        const double_mat &irs_orientation,                          // IRS orientation (bank, tilt, heading) in [rad], [3, 1] or [1, 3]
        const arma::Mat<dtype> &fbs_pos_1,                          // First-bounce scatterer positions of TX-IRS paths, matrix of size [3, n_path_1]
        const arma::Mat<dtype> &lbs_pos_1,                          // Last-bounce scatterer positions of TX-IRS paths, matrix of size [3, n_path_1]
        const arma::Col<dtype> &path_gain_1,                        // Path gain (linear scale) of TX-IRS paths, vector of length [n_path_1]
        const arma::Col<dtype> &path_length_1,                      // Absolute path length from TX to IRS phase center, vector of length [n_path_1]
        const arma::Mat<dtype> &polmat_1,                           // Polarization transfer matrix of TX-IRS paths, matrix of size [8, n_path_1]
        const arma::Mat<dtype> &fbs_pos_2,                          // First-bounce scatterer positions of IRS-RX paths, matrix of size [3, n_path_2]
        const arma::Mat<dtype> &lbs_pos_2,                          // Last-bounce scatterer positions of IRS-RX paths, matrix of size [3, n_path_2]
        const arma::Col<dtype> &path_gain_2,                        // Path gain (linear scale) of IRS-RX paths, vector of length [n_path_2]
        const arma::Col<dtype> &path_length_2,                      // Absolute path length from IRS to RX phase center, vector of length [n_path_2]
        const arma::Mat<dtype> &polmat_2,                           // Polarization transfer matrix of IRS-RX paths, matrix of size [8, n_path_2]
        arma::Cube<std::complex<dtype>> &coeff,                     // Output: Channel coefficients, tensor of size [n_rx, n_tx, n_path_irs]
        arma::Cube<dtype> &delay,                                   // Output: Propagation delay in seconds, tensor of size [n_rx, n_tx, n_path_irs]
        arma::uword i_irs = 0,                                      // IRS codebook entry (= port number in the IRS array)
        double threshold_dB = -140.0,                               // Minimum absolute power in dB of the strongest coefficient of a kept path pair
        double center_freq = 0.0,                                   // Center frequency in [Hz]; 0 or NaN: no delay phase
        const flag_list &flags = {},                                // Options "absolute" (LOS delay in all paths); default: none
        arma::Cube<dtype> *aod = nullptr,                           // Optional output: Azimuth of Departure angles in [rad], Size [n_rx, n_tx, n_path_irs]
        arma::Cube<dtype> *eod = nullptr,                           // Optional output: Elevation of Departure angles in [rad], Size [n_rx, n_tx, n_path_irs]
        arma::Cube<dtype> *aoa = nullptr,                           // Optional output: Azimuth of Arrival angles in [rad], Size [n_rx, n_tx, n_path_irs]
        arma::Cube<dtype> *eoa = nullptr,                           // Optional output: Elevation of Arrival angles in [rad], Size [n_rx, n_tx, n_path_irs]
        const arrayant<dtype> &irs_array_2 = {},                    // Optional input: Transmit IRS for the second segment with 'n_irs' elements; empty = irs_array
        const std::vector<bool> &active_path = {},                  // Optional input: Switch to activate individual paths, ignores threshold_dB
        std::vector<bool> *active_path_out = nullptr,               // Optional output: Paths in the output, [n_path_1 * n_path_2]
        int use_kernel = 0);                                        // Kernel of both segments (get_channels_spherical): 0 = auto (AVX2 if available), 1 = GENERIC, 2 = AVX2

    // Calculate channel coefficients for spherical waves across multiple frequencies
    // - Extends get_channels_spherical to support frequency-dependent antenna patterns, path gains, and Jones matrices
    // - Geometry (angles, delays, LOS detection) is computed once and reused for all output frequencies
    // - TX/RX antenna patterns are interpolated from multi-frequency arrayant vectors at each output frequency
    // - Path gain and polarization transfer matrix are interpolated from freq to freq_new grids
    // - Supports both radio (speed of light) and acoustic (speed of sound) propagation
    // - Jones matrix polmat can have 2 rows (scalar pressure: Re, Im of (V rx, V tx) only) or 8 rows (full polarimetric, row
    //   order as in get_channels_spherical)
    // - NLOS path lengths and losfirst as in get_channels_spherical
    // - For freq_response_mf without the flag "dephased", generate the channels with the flag "absolute"
    // - Output coefficients and delays are returned as vectors of cubes, one per output frequency
    template <typename dtype>
    void get_channels_multifreq(
        const std::vector<arrayant<dtype>> &tx_array,                  // Multi-frequency transmit array
        const std::vector<arrayant<dtype>> &rx_array,                  // Multi-frequency receive array
        const double_mat &tx_pos,                                      // Transmitter position [m], [3, 1] or [1, 3]
        const double_mat &tx_orientation,                              // Transmitter orientation (bank, tilt, heading) [rad], [3, 1] or [1, 3]
        const double_mat &rx_pos,                                      // Receiver position [m], [3, 1] or [1, 3]
        const double_mat &rx_orientation,                              // Receiver orientation (bank, tilt, heading) [rad], [3, 1] or [1, 3]
        const arma::Mat<dtype> &fbs_pos,                               // First-bounce scatterer positions [3, n_path]
        const arma::Mat<dtype> &lbs_pos,                               // Last-bounce scatterer positions [3, n_path]
        const arma::Mat<dtype> &path_gain,                             // Path gain (linear), [n_path, n_freq]
        const arma::Col<dtype> &path_length,                           // Absolute path length TX→RX [n_path]
        const arma::Cube<dtype> &polmat,                               // Polarization transfer matrix [8, n_path, n_freq] or [2, n_path, n_freq]
        const double_list &freq,                                       // Input sample frequencies [Hz], length [n_freq]
        const double_list &freq_new,                                   // Target frequencies [Hz], length [n_freq_new]
        std::vector<arma::Cube<std::complex<dtype>>> &coeff,           // Output: Channel coefficients, length [n_freq_new], each [n_rx, n_tx, n_path]
        std::vector<arma::Cube<dtype>> &delay,                         // Output: delays [s], length [n_freq_new], each [n_rx, n_tx, n_path]
        const flag_list &flags = {},                                   // Options "absolute" (LOS delay in all paths), "losfirst" (slot 0 = LOS path); default: none
        double propagation_speed = 299792458.0,                        // Wave propagation speed [m/s]
        int use_kernel = 0);                                           // Kernel of the antenna interpolation: 0 = auto (AVX2 if available), 1 = GENERIC, 2 = AVX2

    // Calculate channel coefficients for planar waves
    // - Interpolates the transmit antenna pattern (including orientation and polarization)
    // - Interpolates the receive antenna pattern (including orientation and polarization)
    // - Calculates the channel response and delays in time domain for each MIMO sub-link (including the port weights)
    // - LOS-Path identification: path-length must equal the TX-RX 3D-distance within 0.1 mm (float: 8 eps of the distance)
    // - Angles are ignored for LOS path identification
    // - Polarization transfer matrix: 2x2 Jones matrix (rows = RX pol. V/H, columns = TX pol. V/H), column-major, Re/Im
    //   interleaved: rows 0-1 = (V rx, V tx), 2-3 = (H rx, V tx), 4-5 = (V rx, H tx), 6-7 = (H rx, H tx)
    // - Polarization transfer matrix must be normalized (i.e., not include the path gain)
    // - losfirst always adds one output path: slot 0 holds the strongest LOS path (zero power if none was found);
    //   a LOS path found in the input leaves a zero-power path in its original slot
    // - Option to calculate the Doppler weights from orientation (+1 Moves towards path, -1 moves away from path)
    template <typename dtype>
    void get_channels_planar(
        const arrayant<dtype> &tx_array,        // Transmit antenna array with 'n_tx' elements (= ports after the port weights)
        const arrayant<dtype> &rx_array,        // Receive antenna array with 'n_rx' elements (= ports after the port weights)
        const double_mat &tx_pos,               // Transmitter position in Cartesian coordinates [m], [3, 1] or [1, 3]
        const double_mat &tx_orientation,       // Transmitter orientation (bank, tilt, heading) in [rad], [3, 1] or [1, 3]
        const double_mat &rx_pos,               // Receiver position in Cartesian coordinates [m], [3, 1] or [1, 3]
        const double_mat &rx_orientation,       // Receiver orientation (bank, tilt, heading) in [rad], [3, 1] or [1, 3]
        const arma::Col<dtype> &aod,            // Departure azimuth angles in [rad], vector of length 'n_path'
        const arma::Col<dtype> &eod,            // Departure elevation angles in [rad], vector of length 'n_path'
        const arma::Col<dtype> &aoa,            // Arrival azimuth angles in [rad], vector of length 'n_path'
        const arma::Col<dtype> &eoa,            // Arrival elevation angles in [rad], vector of length 'n_path'
        const arma::Col<dtype> &path_gain,      // Path gain (linear scale), vector of length [n_path]
        const arma::Col<dtype> &path_length,    // Absolute path length from TX to RX phase center, vector of length [n_path]
        const arma::Mat<dtype> &polmat,         // Polarization transfer matrix, matrix of size [8, n_path]
        arma::Cube<std::complex<dtype>> &coeff, // Output: Channel coefficients, tensor of size [n_rx, n_tx, n_path(+1)]
        arma::Cube<dtype> &delay,               // Output: Propagation delay in seconds, tensor of size [n_rx, n_tx, n_path(+1)]
        double center_freq = 0.0,               // Center frequency in [Hz]; 0 or NaN: no delay phase
        const flag_list &flags = {},            // Options "absolute" (LOS delay in all paths), "losfirst" (slot 0 = LOS path); default: none
        const arma::Mat<std::complex<dtype>> &tx_element_gain = {}, // Optional: complex gain per Tx element and input path, before the port weights; [n_tx_elem, n_path]; empty = 1
        arma::Col<dtype> *rx_Doppler = nullptr, // Optional output: Doppler weights for moving RX, vector of length 'n_path(+1)'
        int use_kernel = 0);                    // Kernel of the antenna interpolation: 0 = auto (AVX2 if available), 1 = GENERIC, 2 = AVX2

    // Calculate channel coefficients for planar waves for several snapshots
    // - Calls get_channels_planar for each snapshot, snapshots in parallel (OpenMP)
    // - Positions and orientations have one column per snapshot, or one column for all snapshots
    // - Output vectors get n_snap entries; entries that already have the output size are written in place
    template <typename dtype>
    void get_channels_planar(
        const arrayant<dtype> &tx_array,                               // Transmit antenna array with 'n_tx' elements (= ports after the port weights)
        const arrayant<dtype> &rx_array,                               // Receive antenna array with 'n_rx' elements (= ports after the port weights)
        const double_mat &tx_pos,                                      // Transmitter positions in Cartesian coordinates [m], [3, n_snap], [3, 1] or [1, 3]
        const double_mat &tx_orientation,                              // Transmitter orientations (bank, tilt, heading) in [rad], [3, n_snap], [3, 1] or [1, 3]
        const double_mat &rx_pos,                                      // Receiver positions in Cartesian coordinates [m], [3, n_snap], [3, 1] or [1, 3]
        const double_mat &rx_orientation,                              // Receiver orientations (bank, tilt, heading) in [rad], [3, n_snap], [3, 1] or [1, 3]
        const std::vector<arma::Col<dtype>> &aod,                      // Departure azimuth angles in [rad], vector (n_snap) of vectors [n_path]
        const std::vector<arma::Col<dtype>> &eod,                      // Departure elevation angles in [rad], vector (n_snap) of vectors [n_path]
        const std::vector<arma::Col<dtype>> &aoa,                      // Arrival azimuth angles in [rad], vector (n_snap) of vectors [n_path]
        const std::vector<arma::Col<dtype>> &eoa,                      // Arrival elevation angles in [rad], vector (n_snap) of vectors [n_path]
        const std::vector<arma::Col<dtype>> &path_gain,                // Path gain (linear scale), vector (n_snap) of vectors [n_path]
        const std::vector<arma::Col<dtype>> &path_length,              // Absolute path length from TX to RX phase center, vector (n_snap) of vectors [n_path]
        const std::vector<arma::Mat<dtype>> &polmat,                   // Polarization transfer matrix, vector (n_snap) of matrices [8, n_path]
        std::vector<arma::Cube<std::complex<dtype>>> &coeff,           // Output: Channel coefficients, vector (n_snap) of tensors [n_rx, n_tx, n_path(+1)]
        std::vector<arma::Cube<dtype>> &delay,                         // Output: Propagation delay in seconds, vector (n_snap) of tensors [n_rx, n_tx, n_path(+1)]
        double center_freq = 0.0,                                      // Center frequency in [Hz]; 0 or NaN: no delay phase
        const flag_list &flags = {},                                   // Options "absolute" (LOS delay in all paths), "losfirst" (slot 0 = LOS path); default: none
        const arma::Mat<std::complex<dtype>> &tx_element_gain = {},                    // Optional: complex gain per Tx element and input path, before the port weights; [n_tx_elem, n_path], the same for all snapshots; empty = 1
        std::vector<arma::Col<dtype>> *rx_Doppler = nullptr,           // Optional output: Doppler weights for moving RX, vector (n_snap) of vectors [n_path(+1)]
        int use_kernel = 0);                                           // Kernel of the antenna interpolation: 0 = auto (AVX2 if available), 1 = GENERIC, 2 = AVX2

    // Calculate channel coefficients for spherical waves
    // - Interpolates the transmit antenna pattern (including orientation and polarization)
    // - Interpolates the receive antenna pattern (including orientation and polarization)
    // - Calculates the channel response and delays in time domain for each MIMO sub-link (including the port weights)
    // - LOS-Path identification: the path whose length is closest to the TX-RX 3D-distance, within 0.1 mm (float: 8 eps of the distance)
    // - For the LOS-Path, FBS and LBS must be on the direct line between Tx and Rx (i.e. FBS-Pos = TX-Pos, LBS-Pos = RX-Pos)
    // - LOS-Path delays and amplitudes are calculated including the individual element positions
    // - If path length is shorter than the shortest possible path (TX > FBS > LBS > RX), shortest possible path is used for delay calculation
    // - If path length is longer (more interactions than FBS and LBS), it is used for the delay and phase of the phase centers;
    //   the extra length is added to the FBS-LBS segment, per-element offsets follow the FBS / LBS geometry
    // - Polarization transfer matrix: 2x2 Jones matrix (rows = RX pol. V/H, columns = TX pol. V/H), column-major, Re/Im
    //   interleaved: rows 0-1 = (V rx, V tx), 2-3 = (H rx, V tx), 4-5 = (V rx, H tx), 6-7 = (H rx, H tx)
    // - Polarization transfer matrix must be normalized (i.e., not include the free-space equivalent path gain)
    // - losfirst always adds one output path: slot 0 holds the LOS path (zero power if none was found); a LOS path
    //   found in the input leaves a zero-power path in its original slot
    template <typename dtype>
    void get_channels_spherical(
        const arrayant<dtype> &tx_array,        // Transmit antenna array with 'n_tx' elements (= ports after the port weights)
        const arrayant<dtype> &rx_array,        // Receive antenna array with 'n_rx' elements (= ports after the port weights)
        const double_mat &tx_pos,               // Transmitter position in Cartesian coordinates [m], [3, 1] or [1, 3]
        const double_mat &tx_orientation,       // Transmitter orientation (bank, tilt, heading) in [rad], [3, 1] or [1, 3]
        const double_mat &rx_pos,               // Receiver position in Cartesian coordinates [m], [3, 1] or [1, 3]
        const double_mat &rx_orientation,       // Receiver orientation (bank, tilt, heading) in [rad], [3, 1] or [1, 3]
        const arma::Mat<dtype> &fbs_pos,        // First-bounce scatterer positions, matrix of size [3, n_path]
        const arma::Mat<dtype> &lbs_pos,        // Last-bounce scatterer positions, matrix of size [3, n_path]
        const arma::Col<dtype> &path_gain,      // Path gain (linear scale), vector of length [n_path]
        const arma::Col<dtype> &path_length,    // Absolute path length from TX to RX phase center, vector of length [n_path]
        const arma::Mat<dtype> &polmat,         // Polarization transfer matrix, matrix of size [8, n_path]
        arma::Cube<std::complex<dtype>> &coeff, // Output: Channel coefficients, tensor of size [n_rx, n_tx, n_path]
        arma::Cube<dtype> &delay,               // Output: Propagation delay in seconds, tensor of size [n_rx, n_tx, n_path]
        double center_freq = 0.0,               // Center frequency in [Hz]; 0 or NaN: no delay phase
        const flag_list &flags = {},            // Options "absolute" (LOS delay in all paths), "losfirst" (slot 0 = LOS path); default: none
        const arma::Mat<std::complex<dtype>> &tx_element_gain = {}, // Optional: complex gain per Tx element and input path, before the port weights; [n_tx_elem, n_path]; empty = 1
        arma::Cube<dtype> *aod = nullptr,       // Optional output: Azimuth of Departure angles in [rad], Size [n_rx, n_tx, n_path]
        arma::Cube<dtype> *eod = nullptr,       // Optional output: Elevation of Departure angles in [rad], Size [n_rx, n_tx, n_path]
        arma::Cube<dtype> *aoa = nullptr,       // Optional output: Azimuth of Arrival angles in [rad], Size [n_rx, n_tx, n_path]
        arma::Cube<dtype> *eoa = nullptr,       // Optional output: Elevation of Arrival angles in [rad], Size [n_rx, n_tx, n_path]
        int use_kernel = 0);                    // Kernel of antenna interpolation and coefficients: 0 = auto (AVX2 if available), 1 = GENERIC, 2 = AVX2

    // Calculate channel coefficients for spherical waves for several snapshots
    // - Calls get_channels_spherical for each snapshot, snapshots in parallel (OpenMP)
    // - Positions and orientations have one column per snapshot, or one column for all snapshots
    // - Output vectors get n_snap entries; entries that already have the output size are written in place
    template <typename dtype>
    void get_channels_spherical(
        const arrayant<dtype> &tx_array,                               // Transmit antenna array with 'n_tx' elements (= ports after the port weights)
        const arrayant<dtype> &rx_array,                               // Receive antenna array with 'n_rx' elements (= ports after the port weights)
        const double_mat &tx_pos,                                      // Transmitter positions in Cartesian coordinates [m], [3, n_snap], [3, 1] or [1, 3]
        const double_mat &tx_orientation,                              // Transmitter orientations (bank, tilt, heading) in [rad], [3, n_snap], [3, 1] or [1, 3]
        const double_mat &rx_pos,                                      // Receiver positions in Cartesian coordinates [m], [3, n_snap], [3, 1] or [1, 3]
        const double_mat &rx_orientation,                              // Receiver orientations (bank, tilt, heading) in [rad], [3, n_snap], [3, 1] or [1, 3]
        const std::vector<arma::Mat<dtype>> &fbs_pos,                  // First-bounce scatterer positions, vector (n_snap) of matrices [3, n_path]
        const std::vector<arma::Mat<dtype>> &lbs_pos,                  // Last-bounce scatterer positions, vector (n_snap) of matrices [3, n_path]
        const std::vector<arma::Col<dtype>> &path_gain,                // Path gain (linear scale), vector (n_snap) of vectors [n_path]
        const std::vector<arma::Col<dtype>> &path_length,              // Absolute path length from TX to RX phase center, vector (n_snap) of vectors [n_path]
        const std::vector<arma::Mat<dtype>> &polmat,                   // Polarization transfer matrix, vector (n_snap) of matrices [8, n_path]
        std::vector<arma::Cube<std::complex<dtype>>> &coeff,           // Output: Channel coefficients, vector (n_snap) of tensors [n_rx, n_tx, n_path]
        std::vector<arma::Cube<dtype>> &delay,                         // Output: Propagation delay in seconds, vector (n_snap) of tensors [n_rx, n_tx, n_path]
        double center_freq = 0.0,                                      // Center frequency in [Hz]; 0 or NaN: no delay phase
        const flag_list &flags = {},                                   // Options "absolute" (LOS delay in all paths), "losfirst" (slot 0 = LOS path); default: none
        const arma::Mat<std::complex<dtype>> &tx_element_gain = {},                    // Optional: complex gain per Tx element and input path, before the port weights; [n_tx_elem, n_path], the same for all snapshots; empty = 1
        std::vector<arma::Cube<dtype>> *aod = nullptr,                 // Optional output: Azimuth of Departure angles in [rad], vector (n_snap) of tensors [n_rx, n_tx, n_path]
        std::vector<arma::Cube<dtype>> *eod = nullptr,                 // Optional output: Elevation of Departure angles in [rad], vector (n_snap) of tensors [n_rx, n_tx, n_path]
        std::vector<arma::Cube<dtype>> *aoa = nullptr,                 // Optional output: Azimuth of Arrival angles in [rad], vector (n_snap) of tensors [n_rx, n_tx, n_path]
        std::vector<arma::Cube<dtype>> *eoa = nullptr,                 // Optional output: Elevation of Arrival angles in [rad], vector (n_snap) of tensors [n_rx, n_tx, n_path]
        int use_kernel = 0);                                           // Kernel of antenna interpolation and coefficients: 0 = auto (AVX2 if available), 1 = GENERIC, 2 = AVX2

    // Generate the channels of a TDL model of TR 38.901 clause 7.7.2 or TR 38.811 clause 6.9.2, or a 3GPP test profile
    // - One channel per realization; fading per path and port pair, independent or with the spatial correlation corr; the LOS path at 0.7 max_doppler
    // - Fixed profiles of TS 38.101-4, TS 36.101 and TS 38.101-5: delays and powers as printed, no ds_kf and no beams
    // - All inputs describe the downlink (the BS is the Tx); the flag "uplink" reverses the finished channel
    std::vector<channel<double>> get_channels_tdl(
        const std::string &model,                         // "TDL-A" to "TDL-E", "NTN-TDL-A" to "NTN-TDL-D", or "TDLA30", "TDLB100", "TDLC300", "TDLC60", "TDLD30", "TDLA10", "TDLD10", "EPA", "EVA", "ETU", "NTN-TDLA100", "NTN-TDLC5"
        arma::uword n_tx = 1,                             // Number of Tx ports, >= 1
        arma::uword n_rx = 1,                             // Number of Rx ports, >= 1
        double center_freq = 3.5e9,                       // Carrier frequency in [Hz], finite, > 0; only stored in the channel
        arma::uword n_drop = 1,                           // Number of independent realizations, >= 1
        arma::sword seed = -1,                            // Seed >= 0; -1 = system random device
        const flag_list &flags = {},                      // Options "uplink" (reversed channel), "raw" (table powers; without it, powers sum to 1, incl. LOS)
        const double_list &ds_kf = {},                    // {ds, kf_dB}, as get_channels_cdl; fixed profiles: not allowed
        const double_list &time_grid = {},                // {observation_time, update_interval} in [s], as get_channels_cdl
        const double_list &doppler = {},                  // {max_doppler, doppler_shift} in [Hz]: maximum Doppler shift f_D, >= 0, and shift of all paths f_s; missing = 0
        const arma::cx_cube &corr = {},                   // Spatial correlation of the fading part, [n_rx*n_tx, n_rx*n_tx, 1 or n_path]; empty = independent
        const arma::cx_mat &los_matrix = {},              // LOS matrix, [n_rx, n_tx]; empty = all ones
        const double_list &tx_beam_deg = {},              // Tx beam: full widths {azimuth, elevation} in [deg], > 0, one value = both; empty = isotropic; TR models only
        const double_list &rx_beam_deg = {},              // Rx beam, as tx_beam_deg
        const double_list &beam_dir_deg = {},             // Beam directions {AOD, AOA, EOD, EOA} in [deg]; not given = strongest row
        const double_list &window = {},                   // Delay window {start, end} in [s], as get_channels_cdl
        arma::uword n_sin = 32);                          // Number of waves per fading process, >= 1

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
        const flag_list &flags = {},                         // Options "site", "all" (links returned; none: the serving sector), "los", "nlos" (state of all links; none: drawn), "rays" (one path per ray; without it, taps), "rsrp" (serving sector by RSRP), "nolinkgain" (no path loss, O2I loss, SF in the coefficients), "uplink" (UT as Tx), "oxygen" (TR 38.901 clause 7.6.1), "wrap" (wrap-around images), "sns" (visibility regions), "nearfield" (near field), "blockage", "selfblock" (TR 38.901 clause 7.6.4.1), "grip" (UT grips, TR 38.901 clause 7.6.14.2), "global" (n_ut in total)
        const double_list &spacing = {},                     // [d_x, d_y] in [m]; hexagonal: d_x = ISD (generate_layout)
        const double_list &grid = {},                        // [n_x, n_y, n_sector]; hexagonal: n_x = rings (generate_layout)
        const double_list &area = {},                        // [length, width, height] of the hall, or the drop area with bs_pos, in [m] (generate_layout)
        const double_list &bs = {},                          // [height, tilt, azimuth_offset] in [m], [deg], [deg] (generate_layout)
        const double_list &ut = {},                          // [height, min_distance, speed, bank, tilt, heading, direction] in [m], [m], [m/s], [deg] (generate_layout)
        const double_list &indoor = {},                      // [indoor_ratio, min_floors, max_floors, floor_height in [m]] (generate_layout)
        const double_list &time_grid = {},                   // [observation_time, update_interval] in [s]; empty = one snapshot; one entry: interval 1 ms
        const double_list &anchor = {},                      // [anchor_freq, bandwidth, n_ray_max] as in init_link_states
        const std::string &method = "",                      // A method of ssf_rays; "" = "38.901" for one frequency, "38.901_MF" for several
        double o2i_low = NAN,                                // Share of the low-loss building model, 0 to 1; NaN = family value
        const double_mat &ut_pos = {},                       // UT positions in [m], placed before the random UTs, [3, n_pos]; NaN z = scenario height
        const double_mat &bs_pos = {},                       // BS site positions in [m] instead of the scenario grid, [3, n_site] (generate_layout)
        const std::unordered_map<std::string, double> &scenpar = {}, // Overrides of scenario parameters, as in generate_layout
        const std::vector<std::string> &config_dirs = {},    // Folders of user conf files, searched before the shipped folder
        arma::mat *gain_dB = nullptr,                        // Optional output: coupling gain or RSRP in [dB], [n_ut_total, n_bs_node]
        layout *layout_out = nullptr,                        // Optional output: the layout with links and pairing
        arma::umat *chan_ind = nullptr);                     // Optional output: Tx node, Rx node, frequency, link, serving Tx node of each channel, 0-based, [5, n_channel]
}

#endif
