// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#ifndef quadriga_arrayant_H
#define quadriga_arrayant_H

#include <armadillo>
#include <atomic>
#include <cmath>
#include <complex>
#include <string>
#include <vector>

#include "quadriga_common.hpp"

namespace quadriga_lib
{
    // ---- Antennas, transducers and patterns ----

    // Class for storing and manipulating an array of antenna or acoustic elements
    // - Holds the patterns of the elements on an azimuth and elevation grid, the element positions and the port weights
    // - A multi-frequency antenna array is a std::vector of arrayants
    template <typename dtype> // float or double
    class arrayant
    {
    public:
        std::string name = "empty";                  // Name of the antenna array object
        arma::Cube<std::complex<dtype>> e_theta;     // e-theta (vertical) field, [n_elevation, n_azimuth, n_elements]
        arma::Cube<std::complex<dtype>> e_phi;       // e-phi (horizontal) field, [n_elevation, n_azimuth, n_elements]
        arma::Col<dtype> azimuth_grid;               // Azimuth angles in rad, in [-pi, pi], strictly increasing, [n_azimuth]
        arma::Col<dtype> elevation_grid;             // Elevation angles in rad, in [-pi/2, pi/2], strictly increasing, [n_elevation]
        arma::Mat<dtype> element_pos;                // Element positions in m; empty: all at the origin, [3, n_elements]
        arma::Mat<std::complex<dtype>> port_weights; // Port weights; empty: identity, [n_elements, n_ports]
        dtype center_freq = dtype(299792458.0);      // Center frequency in Hz; 0 or NaN: no phase between the elements
        arrayant() {};                               // Default constructor

        // Copy and move; a copy is marked as validated if its source passes the full check, a moved-to object takes over the mark
        arrayant(const arrayant &other);
        arrayant(arrayant &&other) noexcept;
        arrayant &operator=(const arrayant &other);
        arrayant &operator=(arrayant &&other) noexcept;

        arma::uword n_elevation() const; // Number of elevation angles
        arma::uword n_azimuth() const;   // Number of azimuth angles
        arma::uword n_elements() const;  // Number of elements
        arma::uword n_ports() const;     // Number of ports (columns of the port weights)

        // Empty all data; center_freq returns to its default, name is kept
        void reset();

        // Resize all members; those that change in size: element positions zero, port weights identity, other data undefined
        void set_size(
            arma::uword n_elevation, // Number of elevation angles
            arma::uword n_azimuth,   // Number of azimuth angles
            arma::uword n_elements,  // Number of elements
            arma::uword n_ports);    // Number of ports (columns of the port weights)

        // Full check; returns an empty string if the object is valid, else an error message
        std::string is_valid() const;

    private:
        mutable std::atomic<const void *> check_ptr[6] = {}; // Data pointers of the last passed check
        friend struct qd_arrayant_access;                    // Library-internal access to check_ptr
    };

    // Apply the port weights of an antenna array: one pattern per port
    // - Each port pattern is the weighted sum of the element fields, including the phase of the element positions
    // - Returns an arrayant with one element per port and identity port weights; its elements are at the origin or, with the
    //   flag "center", at the power-weighted centers of their ports
    template <typename dtype>
    arrayant<dtype> apply_port_weights(
        const arrayant<dtype> &ant,                 // Antenna array
        const flag_list &flags = {},                // Options "center"; default: none
        const double_list &azimuth_grid_new = {},   // Output azimuth grid in rad; empty: the input grid, [n_azimuth_new]
        const double_list &elevation_grid_new = {}, // Output elevation grid in rad; empty: the input grid, [n_elevation_new]
        double propagation_speed = 299792458.0);    // Wave propagation speed in m/s; about 343 for acoustic arrays

    // Vector form: interpolates over frequency; returns one entry per output frequency
    template <typename dtype>
    std::vector<arrayant<dtype>> apply_port_weights(
        const std::vector<arrayant<dtype>> &arrayant_vec, // Multi-frequency antenna array that passes is_valid, [n_freq]
        const flag_list &flags = {},                      // Options "center"; default: none
        const double_list &azimuth_grid_new = {},         // Output azimuth grid in rad; empty: the input grid, [n_azimuth_new]
        const double_list &elevation_grid_new = {},       // Output elevation grid in rad; empty: the input grid, [n_elevation_new]
        const double_list &freq_new = {},                 // Output frequencies in Hz; empty: the center frequencies of the entries, [n_freq_new]
        double propagation_speed = 299792458.0);          // Wave propagation speed in m/s; about 343 for acoustic arrays

    // Size of an antenna array in m in its horizontal and vertical dimension
    // - Span between the outer element centers: D_v along the local z-axis, D_h along the horizontal direction in which the
    //   elements spread most (the local y-axis for an array that faces the local x-axis)
    // - Returns {D_h, D_v} in m, [2]
    template <typename dtype>
    arma::Col<dtype> calc_aperture(
        const arrayant<dtype> &ant); // Antenna array

    // Vector form: one column per entry; returns {D_h, D_v} in m, [2, n_freq]
    template <typename dtype>
    arma::Mat<dtype> calc_aperture(
        const std::vector<arrayant<dtype>> &arrayant_vec); // Multi-frequency antenna array that passes is_valid, [n_freq]

    // Calculate the beamwidth and pointing angles of the elements of an antenna array in degrees
    // - Calculated per element, not per port: the port weights are ignored
    // - Returns one row per element: azimuth beamwidth, elevation beamwidth, azimuth and elevation pointing angle of the main
    //   beam, in degrees, [n_out, 4]
    template <typename dtype>
    arma::Mat<dtype> calc_beamwidth(
        const arrayant<dtype> &ant,               // Antenna array
        const uint_list &i_element = {},          // Element indices, 0-based, duplicates allowed; empty: all elements, [n_out]
        double threshold_dB = 3.010299956639812); // Threshold below the peak in dB, > 0; default: half power

    // Vector form: one column per entry, the four results in the slices; returns [n_out, n_freq, 4]
    template <typename dtype>
    arma::Cube<dtype> calc_beamwidth(
        const std::vector<arrayant<dtype>> &arrayant_vec, // Multi-frequency antenna array that passes is_valid, [n_freq]
        const uint_list &i_element = {},                  // Element indices, 0-based, duplicates allowed; empty: all elements, [n_out]
        double threshold_dB = 3.010299956639812);         // Threshold below the peak in dB, > 0; default: half power

    // Calculate the directivity in dBi of the elements of an antenna array
    // - Calculated per element, not per port: the port weights are ignored
    // - Returns the directivity in dBi, [n_out]
    template <typename dtype>
    arma::Col<dtype> calc_directivity(
        const arrayant<dtype> &ant,       // Antenna array
        const uint_list &i_element = {}); // Element indices, 0-based, duplicates allowed; empty: all elements, [n_out]

    // Vector form: one column per entry; returns the directivity in dBi, [n_out, n_freq]
    template <typename dtype>
    arma::Mat<dtype> calc_directivity(
        const std::vector<arrayant<dtype>> &arrayant_vec, // Multi-frequency antenna array that passes is_valid, [n_freq]
        const uint_list &i_element = {});                 // Element indices, 0-based, duplicates allowed; empty: all elements, [n_out]

    // Copy a single element of an antenna array to one or more destination slots
    // - Copies the pattern and the position; the port weights of existing elements do not change
    // - A destination beyond the last element enlarges the array; each added element gets its own new port with weight 1
    template <typename dtype>
    void copy_element(
        arrayant<dtype> &ant,       // Antenna array, updated in place
        arma::uword i_source,       // Index of the element to copy, 0-based
        const uint_list &i_target); // Destination indices, 0-based

    // Vector form: makes the same copy in every entry
    template <typename dtype>
    void copy_element(
        std::vector<arrayant<dtype>> &arrayant_vec, // Vector of antenna arrays, updated in place, [n_freq]
        arma::uword i_source,                       // Index of the element to copy, 0-based
        const uint_list &i_target);                 // Destination indices, 0-based

    // Export antenna pattern geometry to a Wavefront OBJ file for 3D visualization
    // - Writes the power pattern of each element as a colored surface at its position, one object per element
    // - The distance of the surface from the element and its color show the level in dB
    template <typename dtype>
    void export_pattern_obj(
        const std::string &fn,               // Output OBJ file name, must end in .obj; existing files are overwritten
        const arrayant<dtype> &ant,          // Antenna array
        const uint_list &i_element = {},     // Element indices to export, 0-based; empty: all elements
        double directivity_range_dB = 30.0,  // Range of the plot below the peak in dB
        const std::string &colormap = "jet", // Colormap name, see colormap
        double object_radius = 1.0,          // Radius of the surface at the peak in m, > 0
        arma::uword icosphere_n_div = 4);    // Subdivisions of the icosphere; higher = finer mesh

    // Generate an antenna array of a given type
    // - Types: "iso", "xpol", "dipole", "half-wave-dipole", "custom", "ula", "3GPP", "3GPP-UT" (handheld), "3GPP-CPE"
    // - Tuples may be partial: entries left off or NaN (0 in panel, pol and ports) take their default
    // - An input that the type does not take throws
    // - Returns one pattern per element with the port weights; the flag "combine" gives one pattern per port
    template <typename dtype = double>
    arrayant<dtype> generate_antenna(
        const std::string &type,             // Antenna type
        double res = NAN,                    // Pattern grid resolution in degrees, 0.1 to 90; NaN: 10 for iso and xpol, else 1
        double center_freq = 299792458.0,    // Center frequency in Hz; NaN: 299792458
        const double_list &element = {},     // custom: {az_3dB, el_3dB, floor_dB} in degrees and dB; 3GPP, 3GPP-UT, 3GPP-CPE: {phi_3dB, theta_3dB, SLA_V, A_max, G_max} in degrees, dB, dBi
        const uint_list &panel = {},         // {M, N, Mg, Ng}: rows, columns, panel rows, panel columns (ula, 3GPP)
        const double_list &spacing = {},     // {d_V, d_H, d_gV, d_gH}: element and panel spacing in wavelengths (ula, 3GPP)
        const uint_list &pol = {},           // {polarization, model} (ula, 3GPP, 3GPP-UT, 3GPP-CPE)
        const uint_list &ports = {},         // {M_P, N_P}: ports per column and row of a panel (ula, 3GPP)
        const double_cube &steer = {},       // Beams {tilt, pan, gain} in degrees and dB, one per row (ula, 3GPP), [n_beams, 1 to 3] or, per panel, [n_beams, 1 to 3, Mg Ng]
        const double_list &device_size = {}, // {X, Y, Z}: depth, width, height in m (3GPP-UT, 3GPP-CPE)
        const uint_list &locations = {},     // Location labels, 1-based; empty: all (3GPP-UT: 1 to 8, 3GPP-CPE: 1 to 9)
        arma::uword grip = 0,                // Grip (3GPP-UT): 0 = none, 1 = one hand, 2 = dual hand, 3 = head and one hand
        const arrayant<dtype> &pattern = {}, // Element pattern; empty: that of the type (ula, 3GPP, 3GPP-UT, 3GPP-CPE)
        const flag_list &flags = {});        // Options "combine"; default: none

    // Generate a passive reflecting surface (IRS) with a codebook
    // - Each end, Tx and Rx, is given by its position (spherical wave) or by its direction (plane wave); the two can be mixed
    // - The port weights are reflection coefficients; port i is the codebook entry i_irs = i of get_channels_irs (0-based)
    // - Returns the IRS array with port weights [n_elements, n_codebook]
    template <typename dtype = double>
    arrayant<dtype> generate_irs(
        double res = 5.0,                       // Pattern grid resolution in degrees, 0.1 to 90; NaN: 5
        double center_freq = 299792458.0,       // Center frequency in Hz; NaN: 299792458
        const double_list &element = {},        // {az_3dB, el_3dB, floor_dB} in degrees and dB, default {120, 120, Inf}
        const uint_list &panel = {},            // {M, N, Mg, Ng}: rows, columns, panel rows, panel columns
        const double_list &spacing = {},        // {d_V, d_H, d_gV, d_gH}: element and panel spacing in wavelengths
        const uint_list &pol = {},              // {polarization, model}, as in generate_antenna
        const double_mat &tx_pos = {},          // Tx positions in m, [3, n_codebook], [3, 1] or [1, 3]
        const double_mat &rx_pos = {},          // Rx positions in m, [3, n_codebook], [3, 1] or [1, 3]
        const double_mat &irs_pos = {},         // IRS position in m, only with tx_pos or rx_pos, [3, 1] or [1, 3]
        const double_mat &irs_orientation = {}, // IRS orientation (bank, tilt, heading) in rad, only with tx_pos or rx_pos, [3, 1] or [1, 3]
        const double_list &gain = {},           // Reflection gain in dB; empty: 0, one value or [n_codebook]
        const double_mat &steer_tx = {},        // Instead of tx_pos: directions {tilt, pan} in degrees, [n_codebook, 2] or [1, 2]
        const double_mat &steer_rx = {});       // Instead of rx_pos: directions {tilt, pan} in degrees, [n_codebook, 2] or [1, 2]

    // Generate a parametric frequency-dependent loudspeaker directivity model
    // - Tuple entries left off or NaN take their default; an entry that the driver or radiation type does not use throws
    // - Several drivers: one call per driver, combined with join_arrays and set_element_pos
    // - Returns one arrayant with a single element per frequency, [n_freq]
    template <typename dtype = double>
    std::vector<arrayant<dtype>> generate_speaker(
        const std::string &driver_type = "piston",        // Driver type: "piston", "horn", "omni"
        const std::string &radiation_type = "hemisphere", // Radiation type: "monopole", "hemisphere", "dipole", "cardioid"
        double res = NAN,                                 // Pattern grid resolution in degrees, 0.1 to 90; NaN: 5
        const double_list &center_freq = {},              // Center frequencies in Hz; empty: third-octave bands around the passband, [n_freq]
        const double_list &driver = {},                   // {radius, hor_coverage_deg, ver_coverage_deg, control_freq} in m, degrees and Hz; default {0.05, 90, 60, c / (2 pi radius)}
        const double_list &response = {},                 // {lower_cutoff, upper_cutoff, lower_slope_dB, upper_slope_dB, sensitivity_dB} in Hz, dB per octave and dB SPL; default {80, 12000, 12, 12, 85}
        const double_list &baffle = {});                  // {width, height} in m ("hemisphere"), default {0.15, 0.25}

    // Interpolate the polarimetric field pattern of an antenna array at given azimuth and elevation angles
    // - Takes directions in the global coordinate system (GCS) and applies the orientation of the array
    // - Angles in one row are the same for all outputs (planar wave), in n_out rows one per output (spherical wave)
    template <typename dtype>
    void interpolate_pattern(
        const arrayant<dtype> &ant,                // Antenna array
        const arma::Mat<dtype> &azimuth,           // Azimuth angles in GCS in rad, [1, n_ang] or [n_out, n_ang]
        const arma::Mat<dtype> &elevation,         // Elevation angles in GCS in rad, [1, n_ang] or [n_out, n_ang]
        arma::Mat<std::complex<dtype>> &V,         // Output: e-theta (vertical) field, [n_out, n_ang]
        arma::Mat<std::complex<dtype>> &H,         // Output: e-phi (horizontal) field, [n_out, n_ang]
        const uint_list &i_element = {},           // Element indices, 0-based, duplicates allowed; empty: all elements, [n_out]
        const double_cube &orientation = {},       // Orientation (bank, tilt, heading) in rad; empty: no rotation, [3, 1, 1] or [1, 3, 1], [3, n_out, 1], [3, 1, n_ang] or [3, n_out, n_ang]
        const double_mat &element_pos = {},        // Element positions in m, used for dist; empty: those of ant, [3, n_out] or [1, 3]
        arma::Mat<dtype> *dist = nullptr,          // Optional output: Distance from the wavefront plane through the origin in m, [n_out, n_ang]
        arma::Mat<dtype> *azimuth_loc = nullptr,   // Optional output: Azimuth in the local antenna frame in rad, [n_out, n_ang]
        arma::Mat<dtype> *elevation_loc = nullptr, // Optional output: Elevation in the local antenna frame in rad, [n_out, n_ang]
        arma::Mat<dtype> *gamma = nullptr,         // Optional output: Polarization rotation angle in rad, [n_out, n_ang]
        int use_kernel = 0);                       // Kernel: 0 = auto, 1 = GENERIC, 2 = AVX2

    // Vector form: interpolates a multi-frequency antenna array also over frequency
    template <typename dtype>
    void interpolate_pattern(
        const std::vector<arrayant<dtype>> &arrayant_vec, // Multi-frequency antenna array that passes is_valid, in any order of frequency
        const arma::Mat<dtype> &azimuth,                  // Azimuth angles in GCS in rad, [1, n_ang] or [n_out, n_ang]
        const arma::Mat<dtype> &elevation,                // Elevation angles in GCS in rad, [1, n_ang] or [n_out, n_ang]
        arma::Cube<std::complex<dtype>> &V,               // Output: e-theta (vertical) field, [n_out, n_ang, n_freq]
        arma::Cube<std::complex<dtype>> &H,               // Output: e-phi (horizontal) field, [n_out, n_ang, n_freq]
        const double_list &freq_new = {},                 // Target frequencies in Hz; empty: the center frequencies of the entries, [n_freq]
        const uint_list &i_element = {},                  // Element indices, 0-based, duplicates allowed; empty: all elements, [n_out]
        const double_cube &orientation = {},              // Orientation (bank, tilt, heading) in rad; empty: no rotation, [3, 1, 1] or [1, 3, 1], [3, n_out, 1], [3, 1, n_ang] or [3, n_out, n_ang]
        const double_mat &element_pos = {},               // Element positions in m; no effect on the outputs, [3, n_out] or [1, 3]
        int use_kernel = 0);                              // Kernel: 0 = auto, 1 = GENERIC, 2 = AVX2

    // Validate a vector of arrayant objects for multi-frequency consistency
    // - Checks each entry and compares it with the first: angle grids, number of elements, element positions, size of port_weights
    // - Returns an empty string if valid, else a message that names the failing entry and property
    template <typename dtype>
    std::string is_valid(
        const std::vector<arrayant<dtype>> &arrayant_vec); // Vector of antenna arrays to validate, [n_freq]

    // Join the elements of two antenna arrays into a new array
    // - The ports stay separate: the elements of each array connect only to its own ports
    // - Returns an array with the elements and ports of both; name and center_freq are taken from the first
    template <typename dtype>
    arrayant<dtype> join_arrays(
        const arrayant<dtype> &ant_1,  // First antenna array
        const arrayant<dtype> &ant_2); // Second antenna array with the same grids

    // Vector form: joins the entries pairwise; returns one entry per frequency
    template <typename dtype>
    std::vector<arrayant<dtype>> join_arrays(
        const std::vector<arrayant<dtype>> &arrayant_vec1,  // First multi-frequency antenna array that passes is_valid, [n_freq]
        const std::vector<arrayant<dtype>> &arrayant_vec2); // Second one, with the same grids and center frequencies, [n_freq]

    // Read arrayant objects from a QDANT file
    // - Returns one arrayant per requested ID, in the order of ids
    template <typename dtype = double>
    std::vector<arrayant<dtype>> qdant_read(
        const std::string &fn,            // Path to the QDANT file
        const uint_list &ids = {},        // IDs of the entries to read, 1-based, duplicates allowed; empty: those in the layout, or all without one
        arma::u32_mat *layout = nullptr); // Optional output: Layout matrix of the entry IDs in the file, 1-based; 0 = empty slot

    // Write arrayant data to a QDANT (XML) file
    // - An existing file is updated: an entry with the same ID is replaced, other entries are kept
    // - Returns the ID of the written entry, 1-based
    template <typename dtype>
    unsigned qdant_write(
        const std::string &fn,             // Output QDANT file name
        const arrayant<dtype> &ant,        // Antenna array
        unsigned id = 0,                   // Target ID in the file, 1-based; 0 appends with the next free ID
        const arma::u32_mat &layout = {}); // Matrix of the entry IDs that arranges the file, 1-based; empty: one row with all IDs

    // Vector form: writes the entries with the IDs 1, 2, ..., n_freq to a new file, which must not exist
    template <typename dtype>
    void qdant_write(
        const std::string &fn,                             // Output QDANT file name
        const std::vector<arrayant<dtype>> &arrayant_vec); // Vector of antenna arrays, [n_freq]

    // Rotate the patterns of an antenna array using Euler rotations, in place
    // - Turns the patterns, the polarization and the element positions; port weights are kept
    // - A positive tilt turns the main beam down, as in 3GPP TR 38.901
    // - Adjusts non-uniform sampling grids, which needs all elements; the flag "nogrid" keeps the grid
    template <typename dtype>
    void rotate_pattern(
        arrayant<dtype> &ant,             // Antenna array, updated in place
        const double_mat &orientation,    // Orientation (bank, tilt, heading) in rad, [3, 1] or [1, 3]
        const flag_list &flags = {},      // Options "pattern", "pol", "nogrid"; default: none
        const uint_list &i_element = {}); // Element indices to rotate, 0-based, no duplicates; empty: all elements

    // Vector form: rotates every entry; the sampling grid is never adjusted
    template <typename dtype>
    void rotate_pattern(
        std::vector<arrayant<dtype>> &arrayant_vec, // Vector of antenna arrays, updated in place, [n_freq]
        const double_mat &orientation,              // Orientation (bank, tilt, heading) in rad, [3, 1] or [1, 3]
        const flag_list &flags = {},                // Options "pattern", "pol", "nogrid"; default: none
        const uint_list &i_element = {});           // Element indices to rotate, 0-based, no duplicates; empty: all elements

    // Set element positions for all entries in a multi-frequency antenna arrayant vector
    // - Writes the same positions to every entry
    template <typename dtype>
    void set_element_pos(
        std::vector<arrayant<dtype>> &arrayant_vec, // Vector of antenna arrays with equal element counts, updated in place, [n_freq]
        const double_mat &element_pos,              // New (x, y, z) positions in m, [3, n_update] or [1, 3]
        const uint_list &i_element = {});           // Indices of the elements to update, 0-based; empty: all elements, [n_update]

    // Remove zero-valued entries from antenna pattern data, reducing its size
    // - Removes the azimuth columns and elevation rows without power from the grid and the patterns
    template <typename dtype>
    void trim_pattern(
        arrayant<dtype> &ant); // Antenna array, updated in place
}

#endif
