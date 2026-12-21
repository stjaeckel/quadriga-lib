// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#ifndef quadriga_channel_H
#define quadriga_channel_H

#include <armadillo>
#include <any>
#include <complex>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

#include "quadriga_common.hpp"
#include "quadriga_tools.hpp"

namespace quadriga_lib
{
    // ---- Channel data and processing ----

    // MIMO channel between a transmit and a receive antenna array: coefficients, delays and path data per snapshot, and
    // metadata
    // - Holds the data of one link; the fields are public and set directly
    // - Snapshot fields are vectors with one entry per snapshot; an empty field is not present
    // - Positions and orientations with one column apply to all snapshots
    // - The number of paths n_path may differ between the snapshots
    template <typename dtype>
    class channel
    {
    public:
        std::string name = "empty";                         // Name of the channel, at most 255 characters
        arma::Col<dtype> center_freq;                       // Center frequency in Hz, [1], [n_snap] or []
        arma::Mat<dtype> tx_pos;                            // Tx positions in m, [3, 1] or [3, n_snap]
        arma::Mat<dtype> rx_pos;                            // Rx positions in m, [3, 1] or [3, n_snap]
        arma::Mat<dtype> tx_orientation;                    // Tx orientation (bank, tilt, heading) in rad, [3, 1], [3, n_snap] or []
        arma::Mat<dtype> rx_orientation;                    // Rx orientation (bank, tilt, heading) in rad, [3, 1], [3, n_snap] or []
        std::vector<arma::Cube<std::complex<dtype>>> coeff; // Coefficients, [n_snap][n_rx, n_tx, n_path]
        std::vector<arma::Cube<dtype>> delay;               // Delays in s, [n_snap][n_rx, n_tx, n_path] or [1, 1, n_path]
        std::vector<arma::Col<dtype>> path_gain;            // Path gain, linear, without antennas, [n_snap][n_path]
        std::vector<arma::Col<dtype>> path_length;          // Path length in m from the Tx to the Rx phase center, [n_snap][n_path]
        std::vector<arma::Mat<dtype>> polmat;               // Polarization transfer matrices, interleaved real and imaginary parts, [n_snap][8, n_path]
        std::vector<arma::Mat<dtype>> path_angles;          // Departure and arrival angles (AOD, EOD, AOA, EOA) in rad, [n_snap][n_path, 4]
        std::vector<arma::Mat<dtype>> fbs_pos;              // First-bounce scatterer positions in m, [n_snap][3, n_path]
        std::vector<arma::Mat<dtype>> lbs_pos;              // Last-bounce scatterer positions in m, [n_snap][3, n_path]
        std::vector<arma::Col<unsigned>> n_interact;        // Number of interactions of each path, 0 = LOS, [n_snap][n_path]
        std::vector<arma::Mat<dtype>> interact_coord;       // Interaction points of the paths in m, in path order, [n_snap][3, sum(n_interact)]
        std::vector<std::string> par_names;                 // Names of the metadata fields, [n_par]
        std::vector<std::any> par_data;                     // Metadata values, of a type any_type_id knows, [n_par]
        int initial_position = 0;                           // Index of the reference snapshot, 0-based, mainly for internal use
        channel() {};                                       // Empty channel

        arma::uword n_snap() const;   // Number of snapshots
        arma::uword n_rx() const;     // Number of Rx antennas; 0 without coefficients
        arma::uword n_tx() const;     // Number of Tx antennas; 0 without coefficients
        arma::uvec n_path() const;    // Number of paths of each snapshot, [n_snap]
        bool empty() const;           // True if the channel holds no structured data
        std::string is_valid() const; // Empty string if the channel is valid, else an error message
    };

    // Get the type ID and the shape of the value in a std::any object
    // - Returns the type ID, e.g. 11 for double, 21 for arma::Mat<double>, 9 for std::string; -1: other type, -2: no value
    int any_type_id(
        const std::any *data,                // Object to inspect
        unsigned long long *dims = nullptr); // Optional output: 3 values {rows, cols, slices}, for a string {length, 0, 0}; not changed for -2

    // Calculate the azimuth and elevation angular spreads of the paths of each snapshot
    // - Without "rotate", the spreads are those of the given azimuth and elevation angles
    // - "rotate" first turns the power-weighted mean direction of the paths to azimuth 0 on the equator; "bank" also turns
    //   them about that direction, for the largest azimuth spread
    // - Returns the azimuth spread in rad, [n_snap]
    template <typename dtype>
    arma::Col<dtype> calc_angular_spread(
        const std::vector<arma::Col<dtype>> &az,         // Path azimuths in rad, [n_snap][n_path]
        const std::vector<arma::Col<dtype>> &el,         // Path elevations in rad, like az
        const std::vector<arma::Col<dtype>> &powers,     // Path powers, linear, like az
        const std::string &definition = "rms",           // Definition of the two spreads: "rms", "25.996" or "38.901"
        const flag_list &flags = {},                     // Options "rotate", "bank"; default: none
        double quantize_deg = 0.0,                       // Quantization step of the angle deviations in deg; 0 = none
        arma::Col<dtype> *elevation_spread = nullptr,    // Optional output: Elevation spread in rad, [n_snap]
        arma::Mat<dtype> *orientation = nullptr,         // Optional output: Orientation (bank, tilt, heading) in rad of an antenna pointing at the mean direction, zero without "rotate", [3, n_snap]
        std::vector<arma::Col<dtype>> *phi = nullptr,    // Optional output: Path azimuths in rad in the frame of that antenna, like az
        std::vector<arma::Col<dtype>> *theta = nullptr); // Optional output: Path elevations in rad in that frame, like az

    // Calculate the capacity or rate of each served UT in the downlink or uplink per carrier and snapshot
    // - Without flags: the downlink, each UT served alone with equal power on the BS antennas
    // - Flags select the uplink, water-filling, or a scheme that serves the UTs of a cell jointly
    // - Interference from the other cells is treated as Gaussian noise
    // - Returns the rate in bit/s/Hz, one slice per serving channel, [n_carrier, n_snap, n_serving]
    template <typename dtype>
    arma::Cube<dtype> calc_capacity(
        const std::vector<channel<dtype>> &chan, // Channels of the computed direction (downlink: Rx = UT, "uplink": Rx = BS) or, with "reverse", of the other one, [n_channel]
        const double_list &pilot_grid,           // Subcarrier positions relative to the bandwidth, 0 = carrier, 1 = carrier + bandwidth, [n_carrier]
        double bandwidth,                        // Bandwidth in Hz: span of pilot_grid and, with tx_power_dBm, noise bandwidth
        const flag_list &flags = {},             // Options "uplink", "reverse", "normalize", "waterfill", "dpc", "mrt", "zf", "rzf", "mrc", "mmse", "sic", "mac", "sumpower", "blind", "steered"; default: none
        const arma::umat &chan_ind = {},         // Index of each channel (Tx node, Rx node, frequency, link, serving Tx node), 0-based, Tx node = BS; empty: one BS serves all channels, [5, n_channel]
        const double_list &snr_dB = {},          // Fixed SNR in dB, one value; empty: 10 dB, unless tx_power_dBm is given
        const double_list &tx_power_dBm = {},    // Total Tx power in dBm of each BS or, with "uplink", of each UT, for the actual SNR; one value or one per node; empty: fixed SNR
        const double_list &noise_figure_dB = {}, // Noise figure of all Rx in dB, one value, used with tx_power_dBm; empty: 9 dB (UT) or, with "uplink", 5 dB (BS)
        arma::Cube<dtype> *power = nullptr);     // Optional output: Tx power spent on each served UT, in W with tx_power_dBm, else over the noise power, [n_carrier, n_snap, n_serving]

    // Frequency response form: channel matrices per subcarrier instead of channels and pilot_grid
    template <typename dtype>
    arma::Cube<dtype> calc_capacity(
        const std::vector<std::vector<arma::Cube<std::complex<dtype>>>> &hmat, // Frequency responses, [n_channel][n_snap] cubes [n_rx, n_tx, n_carrier]
        double bandwidth,                                                      // Noise bandwidth in Hz, used only with tx_power_dBm
        const flag_list &flags = {},                                           // Options as above; default: none
        const arma::umat &chan_ind = {},                                       // Index of each channel as above, 0-based, [5, n_channel]
        const double_list &snr_dB = {},                                        // Fixed SNR in dB as above
        const double_list &tx_power_dBm = {},                                  // Total Tx power in dBm as above
        const double_list &noise_figure_dB = {},                               // Noise figure of all Rx in dB as above
        arma::Cube<dtype> *power = nullptr);                                   // Optional output: Tx power of each served UT as above, [n_carrier, n_snap, n_serving]

    // Calculate the channel gain of each snapshot, the power summed over all paths and antenna pairs
    // - Without coefficients, the gain follows from polmat for ideal dual-polarized antennas at both ends
    // - Returns the channel gain, linear, [n_snap]
    template <typename dtype>
    arma::Col<dtype> calc_channel_gain(
        const channel<dtype> &chan); // Channel, valid, with coeff or polmat

    // Calculate the RMS delay spread of each snapshot from its path delays and powers
    // - Returns the RMS delay spread in s, [n_snap]
    template <typename dtype>
    arma::Col<dtype> calc_delay_spread(
        const std::vector<arma::Col<dtype>> &delays, // Path delays in s, [n_snap][n_path]
        const std::vector<arma::Col<dtype>> &powers, // Path powers, linear, [n_snap][n_path]
        double threshold_dB = 100.0,                 // Power range in dB below the strongest path that is kept, > 0
        double granularity = 0.0,                    // Spacing in s of the grid the delays are rounded to; 0 = no grid
        arma::Col<dtype> *mean_delay = nullptr);     // Optional output: Mean delay in s, [n_snap]

    // Calculate the eigenvalues of the channel covariance for groups of subcarriers
    // - The covariance of a group is a mean over its subcarriers; the mean of the channel is not subtracted
    // - Returns all eigenvalues, linear powers in descending order, [n_eig, n_group, n_snap] with n_eig = n_rx, or n_tx
    //   with "tx"
    template <typename dtype>
    arma::Cube<dtype> calc_eigenvalues(
        const std::vector<arma::Cube<std::complex<dtype>>> &hmat, // Frequency response, [n_snap][n_rx, n_tx, n_carrier]
        arma::uword group_size = 12,                              // Subcarriers per group, a divisor of n_carrier; 0 = all in one group
        const flag_list &flags = {});                             // Options "tx"; default: none

    // Calculate the Rician K-factor of each snapshot, the ratio of the LOS to the NLOS power
    // - Paths up to window_size longer than the Tx-Rx distance are LOS, all others NLOS
    // - With "strongest" or "first", only one path of this window is LOS
    // - Returns the K-factor, linear, [n_snap]
    template <typename dtype>
    arma::Col<dtype> calc_k_factor(
        const std::vector<arma::Col<dtype>> &powers,      // Path powers, linear, [n_snap][n_path]
        const std::vector<arma::Col<dtype>> &path_length, // Path lengths in m, [n_snap][n_path]
        const double_mat &tx_pos,                         // Tx position in m, [3, n_snap], or [3, 1] or [1, 3] for all snapshots
        const double_mat &rx_pos,                         // Rx position in m, [3, n_snap], or [3, 1] or [1, 3] for all snapshots
        const flag_list &flags = {},                      // Options "strongest", "first"; default: none
        double window_size = 0.01,                        // LOS window in m, >= 0
        arma::Col<dtype> *pg = nullptr);                  // Optional output: Sum of all path powers, linear, [n_snap]

    // Calculate the cross-polarization ratio (XPR) of each snapshot in the linear and the circular polarization basis
    // - Ratio of the co-polar to the cross-polar power, summed over the paths
    // - Paths up to window_size longer than the Tx-Rx distance are LOS and left out unless "los" is set
    // - Returns the XPR, linear, [n_snap, 6]; columns: 0 = linear, 1 = V, 2 = H, 3 = circular, 4 = LHCP, 5 = RHCP
    template <typename dtype>
    arma::Mat<dtype> calc_xpr(
        const std::vector<arma::Col<dtype>> &powers,      // Path powers, linear, [n_snap][n_path]
        const std::vector<arma::Mat<dtype>> &polmat,      // Polarization transfer matrices, [n_snap][8, n_path]
        const std::vector<arma::Col<dtype>> &path_length, // Path lengths in m, [n_snap][n_path]
        const double_mat &tx_pos,                         // Tx position in m, [3, n_snap], or [3, 1] or [1, 3] for all snapshots
        const double_mat &rx_pos,                         // Rx position in m, [3, n_snap], or [3, 1] or [1, 3] for all snapshots
        const flag_list &flags = {},                      // Options "los", "strongest", "first"; default: none
        double window_size = 0.01,                        // LOS window in m, >= 0
        arma::Col<dtype> *pg = nullptr);                  // Optional output: Path gain of all paths, LOS included, linear, [n_snap]

    // Reverse the direction of a channel, with Tx and Rx swapped
    // - For reciprocal channels, e.g. the uplink of a TDD system from its downlink
    // - Transposes the coefficients and delays without conjugation
    template <typename dtype>
    void channel_reverse(
        channel<dtype> &chan); // Channel, valid, updated in place

    // Join the channels of consecutive segments of one link by a cross-fade
    // - Consecutive segments share the snapshots of a ramp, over which the clusters of the old segment are exchanged for
    //   those of the new one
    // - Returns the joined channel
    channel<double> crossfade_segments(
        const std::vector<channel<double>> &segments, // Channels of one link in track order, generated with "rays", [n_segment]
        const flag_list &flags = {},                  // Options "rays"; default: none
        const arma::uvec &n_overlap = {});            // Number of snapshots each segment shares with the preceding one, first entry 0; empty: the snapshots with matching positions, [n_segment]

    // Export propagation paths to a Wavefront OBJ file for 3D visualization
    // - Writes the paths as tubes to an OBJ file and their colors to an MTL file of the same name, e.g. for Blender
    // - The path gain sets the color and the radius of a tube
    // - Existing files are overwritten
    template <typename dtype>
    void export_channel_obj(
        const std::string &fn,               // Path of the OBJ file, ending in .obj
        const channel<dtype> &chan,          // Channel with center_freq, n_interact, interact_coord and coeff or polmat
        arma::uword max_paths = 0,           // Number of the strongest paths per snapshot to export; 0 = all
        double gain_max_dB = -60.0,          // Gain in dB of the largest radius and the last color
        double gain_min_dB = -140.0,         // Gain in dB of the first color; weaker paths are left out
        const std::string &colormap = "jet", // Name of the colormap
        const uint_list &i_snap = {},        // Indices of the snapshots to export, 0-based; empty: all
        double radius_max = 0.05,            // Tube radius in m at gain_max_dB, >= 0
        double radius_min = 0.01,            // Smallest tube radius in m, >= 0
        arma::uword n_edges = 5);            // Vertices of the tube cross-section, >= 3

    // Frequency response of a MIMO channel at the given subcarriers
    template <typename dtype>
    void freq_response(
        const arma::Cube<std::complex<dtype>> &coeff, // Channel coefficients, [n_rx, n_tx, n_path]
        const arma::Cube<dtype> &delay,               // Delays in s, [n_rx, n_tx, n_path] or [1, 1, n_path]
        const double_list &pilot_grid,                // Subcarrier positions relative to the bandwidth, 0 = carrier, 1 = carrier + bandwidth, [n_carrier]
        const double bandwidth,                       // Bandwidth in Hz, >= 0
        arma::Cube<std::complex<dtype>> &hmat,        // Output: Frequency response, [n_rx, n_tx, n_carrier]
        int use_kernel = 0);                          // Kernel: 0 = auto, 1 = GENERIC, 2 = AVX2

    // Vector form: one cube per snapshot, computed in parallel
    template <typename dtype>
    void freq_response(
        const std::vector<arma::Cube<std::complex<dtype>>> &coeff, // Channel coefficients, [n_snap][n_rx, n_tx, n_path]
        const std::vector<arma::Cube<dtype>> &delay,               // Delays in s, [n_snap][n_rx, n_tx, n_path] or [1, 1, n_path]
        const double_list &pilot_grid,                             // Subcarrier positions relative to the bandwidth, 0 = carrier, 1 = carrier + bandwidth, [n_carrier]
        const double bandwidth,                                    // Bandwidth in Hz, >= 0
        std::vector<arma::Cube<std::complex<dtype>>> &hmat,        // Output: Frequency response, [n_out] cubes [n_rx, n_tx, n_carrier]
        const uint_list &i_snap = {},                              // Indices of the snapshots to compute, 0-based; empty: all, [n_out]
        int use_kernel = 0);                                       // Kernel: 0 = auto, 1 = GENERIC, 2 = AVX2

    // Frequency response of a MIMO channel from coefficients sampled at several frequencies
    // - Interpolates the coefficients to the output frequencies and applies the delay phase there
    // - Without "dephased", the channels must be generated with the flag "absolute"
    // - Outside the range of the input frequencies, the coefficients stay constant
    template <typename dtype>
    void freq_response_mf(
        const std::vector<arma::Cube<std::complex<dtype>>> &coeff, // Channel coefficients, [n_freq] cubes [n_rx, n_tx, n_path]
        const std::vector<arma::Cube<dtype>> &delay,               // Delays in s, only entry 0 is used, [n_freq] cubes [n_rx, n_tx, n_path] or [1, 1, n_path]
        const double_list &freq,                                   // Input frequencies in Hz, strictly ascending, [n_freq]
        const double_list &freq_new,                               // Output carrier frequencies in Hz, [n_carrier]
        arma::Cube<std::complex<dtype>> &hmat,                     // Output: Frequency response, [n_rx, n_tx, n_carrier]
        const flag_list &flags = {},                               // Options "dephased"; default: none
        int use_kernel = 0);                                       // Kernel: 0 = auto, 1 = GENERIC, 2 = AVX2

    // Vector form: one vector per snapshot, indexed [snapshot][input frequency], computed in parallel
    template <typename dtype>
    void freq_response_mf(
        const std::vector<std::vector<arma::Cube<std::complex<dtype>>>> &coeff, // Channel coefficients, [n_snap][n_freq][n_rx, n_tx, n_path]
        const std::vector<std::vector<arma::Cube<dtype>>> &delay,               // Delays in s, only entry 0 of each snapshot is used, [n_snap][n_freq][n_rx, n_tx, n_path] or [1, 1, n_path]
        const double_list &freq,                                                // Input frequencies in Hz, strictly ascending, [n_freq]
        const double_list &freq_new,                                            // Output carrier frequencies in Hz, [n_carrier]
        std::vector<arma::Cube<std::complex<dtype>>> &hmat,                     // Output: Frequency response, [n_out] cubes [n_rx, n_tx, n_carrier]
        const flag_list &flags = {},                                            // Options "dephased"; default: none
        const uint_list &i_snap = {},                                           // Indices of the snapshots to compute, 0-based; empty: all, [n_out]
        int use_kernel = 0);                                                    // Kernel: 0 = auto, 1 = GENERIC, 2 = AVX2

    // Create a new HDF5 channel file with a given storage layout
    // - The slot count nx * ny * nz * nw is fixed; hdf5_reshape_layout changes only the dimensions
    // - The write functions create a missing file themselves, with the layout that just holds their slots
    void hdf5_create_file(
        const std::string &fn, // File name; the file must not exist
        unsigned nx = 65536,   // Number of slots along x, >= 1
        unsigned ny = 1,       // Number of slots along y, >= 1
        unsigned nz = 1,       // Number of slots along z, >= 1
        unsigned nw = 1);      // Number of slots along w, >= 1

    // Read channel objects from one or several slots of an HDF5 channel file
    // - Returns the channel of the slot; an empty slot or a slot outside the layout gives an empty channel
    template <typename dtype = double>
    channel<dtype> hdf5_read_channel(
        const std::string &fn,         // File name of an existing channel file
        unsigned ix = 0,               // Slot index along x, 0-based
        unsigned iy = 0,               // Slot index along y, 0-based
        unsigned iz = 0,               // Slot index along z, 0-based
        unsigned iw = 0,               // Slot index along w, 0-based
        const uint_list &i_snap = {}); // Indices of the snapshots to read, 0-based, any order; empty: all, [n_out]

    // Vector form: reads several slots with one opening of the file and returns one channel per slot, [n_slot]
    template <typename dtype = double>
    std::vector<channel<dtype>> hdf5_read_channel(
        const std::string &fn,         // File name of an existing channel file
        const arma::u32_mat &slots,    // Slot indices (ix, iy, iz, iw), 0-based, [4, n_slot]
        const uint_list &i_snap = {}); // Indices of the snapshots to read from every slot, 0-based, any order; empty: all, [n_out]

    // Read an unstructured dataset from a slot of an HDF5 channel file
    // - Returns the dataset in its stored type: a string, a scalar, an arma::Col, arma::Mat or arma::Cube
    // - Returns an empty std::any if the slot has no such dataset
    // - any_type_id gives the type and the shape
    std::any hdf5_read_dset(
        const std::string &fn,               // File name of an existing channel file
        const std::string &name,             // Dataset name without the prefix
        unsigned ix = 0,                     // Slot index along x, 0-based
        unsigned iy = 0,                     // Slot index along y, 0-based
        unsigned iz = 0,                     // Slot index along z, 0-based
        unsigned iw = 0,                     // Slot index along w, 0-based
        const std::string &prefix = "par_"); // Prefix of the dataset name

    // Read the names of the unstructured datasets of a slot of an HDF5 channel file
    // - Returns the names without the prefix, in the order they were written; empty if there are none
    std::vector<std::string> hdf5_read_dset_names(
        const std::string &fn,               // File name of an existing channel file
        unsigned ix = 0,                     // Slot index along x, 0-based
        unsigned iy = 0,                     // Slot index along y, 0-based
        unsigned iz = 0,                     // Slot index along z, 0-based
        unsigned iw = 0,                     // Slot index along w, 0-based
        const std::string &prefix = "par_"); // Prefix of the listed names; "" lists all datasets

    // Read the storage layout of an HDF5 channel file
    // - Returns the number of slots {nx, ny, nz, nw}, or {0, 0, 0, 0} for a missing file
    arma::u32_vec hdf5_read_layout(
        const std::string &fn,                // File name
        arma::u32_vec *channel_id = nullptr); // Optional output: Channel ID of each slot, 0 = never written, x fastest, [nx * ny * nz * nw]

    // Reshape the storage layout of an existing HDF5 channel file
    // - The new layout must have the slot count of the file
    // - The data stays in place: a channel keeps its linear index, x fastest, and gets the slot index of that position
    void hdf5_reshape_layout(
        const std::string &fn, // File name of an existing channel file
        unsigned nx,           // New number of slots along x
        unsigned ny = 1,       // New number of slots along y
        unsigned nz = 1,       // New number of slots along z
        unsigned nw = 1);      // New number of slots along w

    // Write channel objects to one or several slots of an HDF5 channel file
    // - A missing file is created with the layout that just holds the slot
    // - Replaces the data of a used slot and removes all its unstructured datasets
    // - Structured data is stored in single precision
    // - Returns 0 if the slot was empty, 1 if its data was replaced
    template <typename dtype>
    int hdf5_write_channel(
        const std::string &fn,                    // File name
        const quadriga_lib::channel<dtype> &chan, // Channel to write, valid
        unsigned ix = 0,                          // Slot index along x, 0-based
        unsigned iy = 0,                          // Slot index along y, 0-based
        unsigned iz = 0,                          // Slot index along z, 0-based
        unsigned iw = 0);                         // Slot index along w, 0-based

    // Vector form: writes one channel per slot and returns one value per slot, [n_slot]
    template <typename dtype>
    arma::s32_vec hdf5_write_channel(
        const std::string &fn,                       // File name
        const std::vector<channel<dtype>> &chan_vec, // Channels to write, valid, [n_slot]
        const arma::u32_mat &slots);                 // Slot indices (ix, iy, iz, iw), 0-based, each slot once, [4, n_slot]

    // Write an unstructured dataset to a slot of an HDF5 channel file
    // - Everything else stored in the slot stays; a dataset of the same name throws
    // - A missing file is created with the layout that just holds the slot
    void hdf5_write_dset(
        const std::string &fn,               // File name
        const std::string &name,             // Dataset name without the prefix; only letters, digits and _
        const std::any &data,                // Value of a type any_type_id knows: a string, a scalar, an Armadillo vector, matrix or cube
        unsigned ix = 0,                     // Slot index along x, 0-based
        unsigned iy = 0,                     // Slot index along y, 0-based
        unsigned iz = 0,                     // Slot index along z, 0-based
        unsigned iw = 0,                     // Slot index along w, 0-based
        const std::string &prefix = "par_"); // Prefix of the dataset name

    // Append the paths of one origin to an existing QRT file
    // - Writes the paths into the next free origin slot; throws if all slots are written
    // - A path belongs to the CIR of its index i_cir
    // - Returns the number of paths written
    size_t qrt_append(
        const std::string &fn,                            // File name of a QRT file
        const std::vector<quadriga_lib::path> &path_data, // Paths of the origin, [n_path]
        const double_mat &orig_pos,                       // Origin position in m, [3, 1] or [1, 3]
        const double_mat &orig_orientation = {},          // Origin orientation (bank, tilt, heading) in rad; empty: zeros, [3, 1] or [1, 3]
        const std::string &orig_name = "TX");             // Origin name, at most 255 characters

    // Create a new QRT file and write its metadata header
    // - Writes the frequencies, the CIR positions, the destinations and empty origin slots; qrt_append then writes the paths
    // - An EM file stores a polarization transfer matrix per path and frequency, a scalar file one complex coefficient
    void qrt_init(
        const std::string &fn,                               // File name; an existing file is overwritten
        const double_list &center_freq,                      // Center frequencies in Hz, 1 to 127 entries, [n_freq]
        const double_mat &cir_pos,                           // CIR positions in m, [n_cir, 3]
        const double_mat &cir_orientation,                   // CIR orientations (bank, tilt, heading) in rad; empty: zeros, [n_cir, 3]
        const std::vector<std::string> &dest_names = {"RX"}, // Destination names, at most 255 characters each, [n_dest]
        const uint_list &cir_offset = {0},                   // Index of the first CIR of each destination, 0-based, [n_dest]
        unsigned n_orig = 1,                                 // Number of origin slots, >= 1
        const flag_list &flags = {});                        // Options "scalar"; default: none

    // Read metadata from a QRT file
    // - Reads the file header only, no path data
    void qrt_parse(
        const std::string &fn,                          // File name; not used when file is given
        arma::uword *n_cir = nullptr,                   // Optional output: Number of CIRs of each origin
        arma::uword *n_orig = nullptr,                  // Optional output: Number of origin slots
        arma::uword *n_dest = nullptr,                  // Optional output: Number of destinations, >= 1
        arma::uword *n_freq = nullptr,                  // Optional output: Number of frequencies
        arma::uvec *cir_offset = nullptr,               // Optional output: Index of the first CIR of each destination, 0-based, [n_dest]
        std::vector<std::string> *orig_names = nullptr, // Optional output: Origin names, [n_orig]
        std::vector<std::string> *dest_names = nullptr, // Optional output: Destination names, [n_dest]
        int *version = nullptr,                         // Optional output: File version, 5 (EM) or 6 (scalar)
        arma::fvec *center_freq = nullptr,              // Optional output: Center frequencies in Hz, [n_freq]
        arma::fmat *cir_pos = nullptr,                  // Optional output: CIR positions in m, [n_cir, 3]
        arma::fmat *cir_orientation = nullptr,          // Optional output: CIR orientations (bank, tilt, heading) in rad, [n_cir, 3]
        arma::fmat *orig_pos = nullptr,                 // Optional output: Origin positions in m, [n_orig, 3]
        arma::fmat *orig_orientation = nullptr,         // Optional output: Origin orientations (bank, tilt, heading) in rad, [n_orig, 3]
        std::ifstream *file = nullptr);                 // Open binary stream of the file, left open; nullptr opens fn

    // Path objects of one CIR from spherical path data, for qrt_append
    // - LOS paths get no interaction, GR paths one reflection, NLOS paths two point scatterers
    // - Positions are stored in single precision: use local coordinates, shifted in x and y only
    // - Returns the path objects in input order, [n_path]
    std::vector<path> qrt_paths_from_scatterers(
        const double_list &center_freq, // Center frequencies in Hz, 1 to 127 entries, [n_freq]
        const double_mat &tx_pos,       // Tx (origin) position in m, [3, 1] or [1, 3]
        const double_mat &rx_pos,       // Rx position of the CIR in m, [3, 1] or [1, 3]
        const arma::mat &fbs_pos,       // First-bounce scatterer positions in m, [3, n_path]
        const arma::mat &lbs_pos,       // Last-bounce scatterer positions in m, [3, n_path]
        const arma::mat &path_gain,     // Path gains, linear, [n_path, n_freq]
        const arma::cube &polmat,       // Polarization transfer matrices, [8, n_path, n_freq]
        const arma::u32_vec &path_type, // Path type, 0 = LOS, 1 = GR, 2 = NLOS, [n_path]
        arma::uword i_cir = 0);         // CIR index, 0-based

    // Metadata of a QRT file for repeated reads, as returned by qrt_read_cache_init
    // - With this cache and an open stream, qrt_read and qrt_read_raw read only the requested data
    // - Describes the file as it was read: create a new one after qrt_append
    // - Plain data without file handles
    struct qrt_read_cache
    {
        int version = 0;                // File version, 5 (EM) or 6 (scalar)
        unsigned n_orig = 0;            // Number of origin slots
        unsigned n_cir = 0;             // Number of CIRs of each origin
        unsigned n_dest = 0;            // Number of destinations; 0 if the file lists none
        unsigned n_freq = 1;            // Number of frequencies
        arma::fvec freq;                // Center frequencies in Hz, [n_freq]
        arma::fmat cir_pos;             // CIR positions in m, [n_cir, 3]
        arma::fmat cir_orientation;     // CIR orientations (bank, tilt, heading) in rad, [n_cir, 3]
        arma::fmat orig_pos_all;        // Origin positions in m, [n_orig, 3]
        arma::fmat orig_orientation;    // Origin orientations (bank, tilt, heading) in rad, [n_orig, 3]
        arma::u64_vec orig_index;       // Byte offset of the data block of each origin, 0 = slot not written yet, [n_orig]
        arma::u64_vec path_data_offset; // Byte offset of the CIR index table of each origin, 0 = slot not written yet, [n_orig]
        arma::fvec orig_freq;           // Frequency of each origin in Hz, only for files with one frequency per origin; else empty, [n_orig]
    };

    // Read the paths of CIRs from a QRT file
    // - Reads the paths of a list of CIRs of one origin, with the positions and orientations of both ends
    // - The outputs are the inputs of get_channels_spherical and get_channels_planar
    // - With "uplink", the origin is the Rx and the destination the Tx; without it, the origin is the Tx
    // - With "raw", polmat is as stored and path_gain holds only the propagation loss; without it, polmat is scaled to a
    //   largest column power of 1 (uplink: row power) and its power is moved to path_gain
    template <typename dtype = double>
    void qrt_read(
        const std::string &fn,                                            // File name; not used when file is given
        const uint_list &i_cir = {},                                      // CIR indices, 0-based; empty: all, [n_out]
        arma::uword i_orig = 0,                                           // Origin index, 0-based
        const flag_list &flags = {},                                      // Options "uplink", "raw"; default: none
        arma::Col<dtype> *center_freq = nullptr,                          // Optional output: Center frequencies in Hz, [n_freq]
        arma::Mat<dtype> *tx_pos = nullptr,                               // Optional output: Tx positions in m, [3, n_out]
        arma::Mat<dtype> *tx_orientation = nullptr,                       // Optional output: Tx orientations (bank, tilt, heading) in rad, [3, n_out]
        arma::Mat<dtype> *rx_pos = nullptr,                               // Optional output: Rx positions in m, [3, n_out]
        arma::Mat<dtype> *rx_orientation = nullptr,                       // Optional output: Rx orientations (bank, tilt, heading) in rad, [3, n_out]
        std::vector<arma::Mat<dtype>> *fbs_pos = nullptr,                 // Optional output: First-bounce scatterer positions in m, [n_out] of [3, n_path]
        std::vector<arma::Mat<dtype>> *lbs_pos = nullptr,                 // Optional output: Last-bounce scatterer positions in m, [n_out] of [3, n_path]
        std::vector<arma::Mat<dtype>> *path_gain = nullptr,               // Optional output: Path gain, linear, [n_out] of [n_path, n_freq]
        std::vector<arma::Col<dtype>> *path_length = nullptr,             // Optional output: Path length in m from the Tx to the Rx, [n_out] of [n_path]
        std::vector<arma::Cube<dtype>> *polmat = nullptr,                 // Optional output: Polarization transfer matrices, [n_out] of [8, n_path, n_freq], for scalar files [2, n_path, n_freq]
        std::vector<arma::Col<dtype>> *aod = nullptr,                     // Optional output: Azimuth of departure at the Tx in rad, [n_out] of [n_path]
        std::vector<arma::Col<dtype>> *eod = nullptr,                     // Optional output: Elevation of departure at the Tx in rad, [n_out] of [n_path]
        std::vector<arma::Col<dtype>> *aoa = nullptr,                     // Optional output: Azimuth of arrival at the Rx in rad, [n_out] of [n_path]
        std::vector<arma::Col<dtype>> *eoa = nullptr,                     // Optional output: Elevation of arrival at the Rx in rad, [n_out] of [n_path]
        std::vector<std::vector<arma::Mat<dtype>>> *path_coord = nullptr, // Optional output: Points of each path from the Tx to the Rx in m, [n_out] of [n_path] of [3, n_interact + 2]
        std::vector<arma::u32_vec> *n_interact = nullptr,                 // Optional output: Number of interaction points of each path, 0 = LOS, [n_out] of [n_path]
        std::vector<arma::fmat> *coord = nullptr,                         // Optional output: Interaction points of all paths in m, in path order, [n_out] of [3, sum(n_interact)]
        std::vector<std::vector<uint8_t>> *interact_type = nullptr,       // Optional output: Interaction type codes, in the order of coord, [n_out] of [sum(n_interact)]
        std::ifstream *file = nullptr,                                    // Open binary stream of the file, left open; nullptr opens fn
        const qrt_read_cache *cache = nullptr);                           // Metadata from qrt_read_cache_init; nullptr reads the file header

    // Read the metadata of a QRT file into a cache for repeated reads
    // - Returns the cache for qrt_read and qrt_read_raw, e.g. to read a file in chunks of CIRs
    qrt_read_cache qrt_read_cache_init(
        const std::string &fn,          // File name; not used when file is given
        std::ifstream *file = nullptr); // Open binary stream of the file, left open; nullptr opens fn

    // Read the stored paths of one origin of a QRT file as path objects
    // - Returns the paths in CIR order, [n_path]; empty for an origin slot that is not written yet
    // - The length and the interaction counters of the paths are not stored in the file and stay 0
    std::vector<quadriga_lib::path> qrt_read_raw(
        const std::string &fn,                  // File name; not used when file is given
        arma::uword i_orig = 0,                 // Origin index, 0-based
        std::ifstream *file = nullptr,          // Open binary stream of the file, left open; nullptr opens fn
        const qrt_read_cache *cache = nullptr); // Metadata from qrt_read_cache_init; nullptr reads the file header

    // Map the path delays to a tap grid by two-tap interpolation
    // - For time-domain processing with a tapped delay line: each path is split between its two neighboring taps
    // - All snapshots of the output have the same number of taps n_taps
    // - fix_taps sets which coefficients share a tap grid: 0 = none, 1 = all antenna pairs and snapshots, 2 = the antenna
    //   pairs of each snapshot, 3 = the snapshots of each antenna pair
    template <typename dtype>
    void quantize_delays(
        const std::vector<arma::Cube<std::complex<dtype>>> &coeff, // Channel coefficients, [n_snap][n_rx, n_tx, n_path]
        const std::vector<arma::Cube<dtype>> &delay,               // Delays in s, above -tap_spacing / 2, [n_snap][n_rx, n_tx, n_path] or [1, 1, n_path]
        std::vector<arma::Cube<std::complex<dtype>>> &coeff_quant, // Output: Coefficients per tap, [n_snap][n_rx, n_tx, n_taps]
        std::vector<arma::Cube<dtype>> &delay_quant,               // Output: Tap delays in s, [n_snap][n_rx, n_tx, n_taps], or [1, 1, n_taps] for delays [1, 1, n_path] with fix_taps 1 or 2
        double tap_spacing = 5.0e-9,                               // Tap spacing in s, > 0
        arma::uword max_taps = 48,                                 // Largest number of taps of a grid; 0 = unlimited
        double power_exponent = 1.0,                               // Interpolation exponent, > 0; 1 = narrowband, 0.5 = wideband
        int fix_taps = 0);                                         // Which coefficients share a tap grid, 0 to 3, see above

    // MIMO correlation matrix of TS 36.101 and TS 38.101-4 for the TDL models
    // - For uniform linear and cross-polarized panel arrays, as input corr of get_channels_tdl
    // - Describes the downlink; the ports of each end are in the order of generate_antenna: polarization fastest, then row, then column
    // - Returns the correlation matrix, [n_pair, n_pair, 1] with n_pair = n_bs * n_ut
    arma::cx_cube spatial_correlation(
        const uint_list &bs_ports,     // BS ports {M_P, N_P, P}: per column (vertical), per row (horizontal), polarizations (1 or 2)
        const uint_list &ut_ports,     // UT ports {M_P, N_P, P}, as bs_ports
        const double_list &alpha = {}, // BS correlation {vertical, horizontal}, in [0, 1]; one value for both; empty: 0
        const double_list &beta = {},  // UT correlation {vertical, horizontal}, in [0, 1]; one value for both; empty: 0
        double gamma = 0.0);           // Cross-polar correlation between the two BS polarizations, in [-1, 1]
}

#endif
