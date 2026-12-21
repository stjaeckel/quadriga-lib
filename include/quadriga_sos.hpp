// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#ifndef quadriga_sos_H
#define quadriga_sos_H

#include <armadillo>
#include <string>
#include <vector>

#include "quadriga_common.hpp"

// If arma::uword and size_t are not the same width (e.g. 64 bit), the compiler will throw an error here
// This allows the use of "uword", "size_t" and "unsigned long long" interchangeably
// This requires a 64 bit platform, but will compile on Linux, Windows and macOS
static_assert(sizeof(arma::uword) == sizeof(unsigned long long), "arma::uword and unsigned long long have different sizes");
static_assert(sizeof(size_t) == sizeof(unsigned long long), "size_t and unsigned long long have different sizes");

namespace quadriga_lib
{
    // ---- Sum-of-sinusoids random fields ----

    // Target ACF on a 2-D grid
    // - The grid axis runs from -2 to 2 times the last distance, with n_grid = 4 n_acf - 3 points
    // - Returns the target ACF on the grid, 0 beyond the last distance, [n_grid, n_grid]
    template <typename dtype>
    arma::Mat<dtype> sos_acf_2d(
        const arma::Col<dtype> &acf,          // Target ACF at the distances dist, [n_acf]
        const arma::Col<dtype> &dist,         // Distances of the target ACF in m, from 0, equally spaced, [n_acf]
        arma::Col<dtype> *dist_2d = nullptr); // Optional output: Grid axis in m, [n_grid]

    // ACF produced by a set of sinusoids
    // - Uses the grid axis of sos_acf_2d
    // - Returns the ACF along the axis for n_dim = 1, [n_grid, 1, 1], in the x-y plane for n_dim = 2, [n_grid, n_grid, 1],
    //   or in the x-y, x-z and y-z planes for n_dim = 3, [n_grid, n_grid, 3]
    template <typename dtype>
    arma::Cube<dtype> sos_acf_approx(
        const arma::Mat<dtype> &spatial_freq, // Spatial frequencies in 1/m, n_dim = 1, 2 or 3, [n_sin, n_dim]
        const arma::Col<dtype> &dist,         // Distances of the target ACF in m, from 0, equally spaced, [n_acf]
        arma::Col<dtype> *dist_2d = nullptr); // Optional output: Grid axis in m, [n_grid]

    // Monte-Carlo estimate of the ACF of one generator
    // - Correlates the values at 2 n_pos random positions, for all pairs whose distance falls into a bin
    // - Returns the estimated ACF, NaN for bins with too few pairs, [n_bin]
    template <typename dtype>
    arma::Col<dtype> sos_acf_estimate(
        const arma::Mat<dtype> &spatial_freq,      // Spatial frequencies in 1/m, [n_sin, 3]
        const arma::Col<dtype> &sos_phase,         // SOS phases of one generator in rad, [n_sin]
        const arma::Col<dtype> &bins,              // Bin centers in m, >= 0, increasing, [n_bin]
        arma::uword n_pos,                         // Number of random positions per device, > 1
        arma::sword seed = -1,                     // Seed of the positions, >= 0; -1 = system random device
        arma::Col<dtype> *dist_est = nullptr,      // Optional output: Mean distance of the pairs in each bin in m, [n_bin]
        arma::Col<dtype> *acf_est_dual = nullptr); // Optional output: Estimated ACF for two devices, [n_bin]

    // Target ACF at given distances
    // - Interpolates linearly; beyond the last distance of the target ACF, its last value is used
    // - Returns the ACF at the distances dist_out, [n_out]
    template <typename dtype>
    arma::Col<dtype> sos_acf_interp(
        const arma::Col<dtype> &acf,  // Target ACF at the distances dist, [n_acf]
        const arma::Col<dtype> &dist, // Distances of the target ACF in m, from 0, increasing, [n_acf]
        const double_list &dist_out); // Distances in m at which the ACF is wanted, >= 0, [n_out]

    // Mean squared error of the ACF of a set of sinusoids
    // - Compares the ACF of the sinusoids with the target ACF; the three MSE results differ in their test points
    // - Returns the mean squared error (MSE) in dB at the distances dist along the test directions
    template <typename dtype>
    dtype sos_calc_mse(
        const arma::Mat<dtype> &spatial_freq,  // Spatial frequencies in 1/m, n_dim = 1, 2 or 3, [n_sin, n_dim]
        const arma::Col<dtype> &acf,           // Target ACF at the distances dist, [n_acf]
        const arma::Col<dtype> &dist,          // Distances of the target ACF in m, from 0, equally spaced, [n_acf]
        arma::uword n_dir = 10,                // Number of test directions, > 0; not used for n_dim = 1
        dtype *mse_core_dB = nullptr,          // Optional output: MSE in dB within n_acf grid steps around the center of the grid
        dtype *mse_all_dB = nullptr,           // Optional output: MSE in dB on the complete grid
        arma::Col<dtype> *acf_tail = nullptr,  // Optional output: Mean ACF of the sinusoids at 2, 4, 10 and 20 times max(dist), [4]
        arma::Mat<dtype> *test_dir = nullptr); // Optional output: Test directions {azimuth, elevation} in rad, [n_dir, 2]; n_dim = 2: azimuth, [n_dir, 1]; n_dim = 1: empty

    // Find the spatial frequencies of a sum-of-sinusoids generator for a given ACF
    // - Fits the spatial frequencies so that the ACF of the sinusoids approximates the target ACF in all directions
    // - The target ACF should reach to about 5 decorrelation distances
    // - Returns the spatial frequencies in 1/m, [n_sin, n_dim]
    template <typename dtype>
    arma::Mat<dtype> sos_generate(
        const arma::Col<dtype> &acf,           // Target ACF at the distances dist, [n_acf]
        const arma::Col<dtype> &dist,          // Distances of the target ACF in m, from 0, increasing, [n_acf]
        const uint_list &sizes,                // {n_sin, n_dim, n_dir}: sinusoids, dimensions (default 3), test directions (default 10)
        const double_list &fit = {},           // {spatial_freq_min, spatial_freq_max, tail_weight}, limits in 1/m, weight for n_dim = 1 only; default {0, 15 / max(dist), 0.1}
        const flag_list &flags = {},           // Options "randdir", "incremental"; default: none
        arma::sword seed = -1,                 // Seed of the random directions, start values and signs, >= 0; -1 = system random device
        arma::Col<dtype> *mse_pass = nullptr,  // Optional output: Mean squared error (linear) of the ACF after each pass, [n_pass]
        arma::Mat<dtype> *test_dir = nullptr); // Optional output: Test directions {azimuth, elevation} in rad, [n_dir, 2]; n_dim = 2: azimuth, [n_dir, 1]; n_dim = 1: empty

    // Draw random phases and a random rotation for a set of sum-of-sinusoids generators
    // - For the same seed, column g of the phases does not depend on n_gen
    // - Returns the SOS phases in rad, uniform in [-pi, pi), [n_sin, n_gen]
    template <typename dtype = double>
    arma::Mat<dtype> sos_init(
        arma::uword n_sin,                         // Number of sinusoids per generator, > 0
        arma::uword n_gen,                         // Number of generators, > 0
        arma::sword seed = -1,                     // Seed of the SOS phases and the rotation, >= 0; -1 = system random device
        arma::Mat<dtype> *sos_rotation = nullptr); // Optional output: Random rotation of the spatial frequencies, [3, 3]

    // Spatially correlated random values on a regular grid
    // - Evaluates the generators for one device at all combinations of the grid points
    // - Meshgrid order: element (iy, ix, iz) of a cube belongs to the position {x(ix), y(iy), z(iz)}
    template <typename dtype>
    void sos_map(
        const arma::Mat<dtype> &spatial_freq,      // Spatial frequencies in 1/m, n_dim = 1, 2 or 3, [n_sin, n_dim]
        const arma::Mat<dtype> &sos_phase,         // SOS phases in rad, one column per generator, [n_sin, n_gen]
        const double_list &x,                      // Grid points on the x-axis in m, [nx]
        std::vector<arma::Cube<dtype>> &map,       // Output: Values, one cube [ny, nx, nz] per generator, [n_gen]
        const arma::Mat<dtype> &sos_rotation = {}, // Rotation of the spatial frequencies, from sos_init; empty: none, [3, 3]
        const flag_list &flags = {},               // Options "uniform"; default: none
        const double_list &y = {},                 // Grid points on the y-axis in m, needs n_dim >= 2; empty: one sample at 0, [ny]
        const double_list &z = {},                 // Grid points on the z-axis in m, needs n_dim = 3; empty: one sample at 0, [nz]
        int use_kernel = 0);                       // Kernel: 0 = auto, 1 = GENERIC, 2 = AVX2

    // Spatial frequencies and ACF of a predefined sum-of-sinusoids generator
    // - Presets: ACF type Exp, Gauss or Comb and the number of sinusoids 128, 256, 512 or 1024, e.g. "Comb256"
    // - Returns the spatial frequencies in 1/m, [n_sin, 3]
    template <typename dtype = double>
    arma::Mat<dtype> sos_preset(
        const std::string &name,           // Name of the preset, case-sensitive
        double dist_decorr = 10.0,         // Decorrelation distance in m, > 0
        arma::Col<dtype> *acf = nullptr,   // Optional output: Target ACF at the distances dist, [200]
        arma::Col<dtype> *dist = nullptr); // Optional output: Distances of the target ACF in m, [200]

    // Spatially correlated Uniform distributed random numbers
    // - One independent generator per entry of dist_decorr, built from a preset
    // - Two devices (pos_b given): reciprocal values for equal decorrelation distances, else directed values
    template <typename dtype>
    void sos_rand(
        const double_list &dist_decorr,        // Decorrelation distances in m, >= 0, one generator per entry, [n_gen]
        const arma::Mat<dtype> &pos,           // Positions of the first device in m, [n_pos, 1], [n_pos, 2] or [n_pos, 3]
        arma::Mat<dtype> &val,                 // Output: Values between 0 and 1, [n_pos, n_gen]
        const arma::Mat<dtype> &pos_b = {},    // Positions of the second device in m; empty: one device, [n_pos, 1], [n_pos, 2] or [n_pos, 3]
        const double_list &dist_decorr_b = {}, // Decorrelation distances of the second device in m; empty: as dist_decorr, [n_gen]
        const std::string &preset = "Comb256", // Name of the preset, see sos_preset
        arma::sword seed = -1);                // Seed of the SOS phases and the rotation, >= 0; -1 = system random device

    // Spatially correlated integer random numbers
    // - One independent generator per entry of dist_decorr, built from a preset
    // - Two devices (pos_b given): reciprocal values for equal decorrelation distances, else directed values
    template <typename dtype>
    void sos_randi(
        const double_list &dist_decorr,        // Decorrelation distances in m, >= 0, one generator per entry, [n_gen]
        const arma::Mat<dtype> &pos,           // Positions of the first device in m, [n_pos, 1], [n_pos, 2] or [n_pos, 3]
        arma::uword imax,                      // Largest value, > 0
        arma::Mat<dtype> &val,                 // Output: Integer values from 1 to imax, [n_pos, n_gen]
        const arma::Mat<dtype> &pos_b = {},    // Positions of the second device in m; empty: one device, [n_pos, 1], [n_pos, 2] or [n_pos, 3]
        const double_list &dist_decorr_b = {}, // Decorrelation distances of the second device in m; empty: as dist_decorr, [n_gen]
        const std::string &preset = "Comb256", // Name of the preset, see sos_preset
        arma::sword seed = -1);                // Seed of the SOS phases and the rotation, >= 0; -1 = system random device

    // Spatially correlated Normal distributed random numbers
    // - One independent generator per entry of dist_decorr, built from a preset
    // - Two devices (pos_b given): reciprocal values for equal decorrelation distances, else directed values
    template <typename dtype>
    void sos_randn(
        const double_list &dist_decorr,        // Decorrelation distances in m, >= 0, one generator per entry, [n_gen]
        const arma::Mat<dtype> &pos,           // Positions of the first device in m, [n_pos, 1], [n_pos, 2] or [n_pos, 3]
        arma::Mat<dtype> &val,                 // Output: Values with zero mean and unit variance, [n_pos, n_gen]
        const arma::Mat<dtype> &pos_b = {},    // Positions of the second device in m; empty: one device, [n_pos, 1], [n_pos, 2] or [n_pos, 3]
        const double_list &dist_decorr_b = {}, // Decorrelation distances of the second device in m; empty: as dist_decorr, [n_gen]
        const std::string &preset = "Comb256", // Name of the preset, see sos_preset
        arma::sword seed = -1);                // Seed of the SOS phases and the rotation, >= 0; -1 = system random device

    // Remove the sample mean of sum-of-sinusoids generators over a set of positions
    // - Adds one offset per generator to its SOS phases, so that the mean of the Normal distributed values of sos_val is 0
    // - Holds for exactly these positions; meant for positions spread over many decorrelation distances
    template <typename dtype>
    void sos_remove_bias(
        const arma::Mat<dtype> &spatial_freq,      // Spatial frequencies in 1/m, n_dim = 1, 2 or 3, [n_sin, n_dim]
        arma::Mat<dtype> &sos_phase,               // SOS phases in rad, one column per generator, updated in place, [n_sin, n_gen]
        const arma::Mat<dtype> &pos,               // Positions of the first device in m, [n_pos, 1], [n_pos, 2] or [n_pos, 3]
        const arma::Mat<dtype> &sos_rotation = {}, // Rotation of the spatial frequencies, from sos_init; empty: none, [3, 3]
        const flag_list &flags = {},               // Options "directed"; default: none
        const arma::Mat<dtype> &pos_b = {},        // Positions of the second device in m; empty: one device, [n_pos, 1], [n_pos, 2] or [n_pos, 3]
        double decorr_ratio = 1.0,                 // Decorrelation distance of the first device divided by that of the second, > 0
        arma::Mat<dtype> *offset = nullptr,        // Optional output: Offsets added to the phases in rad, [n_gen, 1]
        arma::Mat<dtype> *mean_before = nullptr);  // Optional output: Mean of the values before the correction, [n_gen, 1]

    // Spatially correlated random values at given positions
    // - One device (pos_b empty): the value at each position
    // - Two devices (pos_b given): the reciprocal value, unchanged when the devices swap positions; with the flag "directed"
    //   or a decorr_ratio other than 1, the directed value
    template <typename dtype>
    void sos_val(
        const arma::Mat<dtype> &spatial_freq,      // Spatial frequencies in 1/m, n_dim = 1, 2 or 3, [n_sin, n_dim]
        const arma::Mat<dtype> &sos_phase,         // SOS phases in rad, one column per generator, [n_sin, n_gen]
        const arma::Mat<dtype> &pos,               // Positions of the first device in m, [n_pos, 1], [n_pos, 2] or [n_pos, 3]
        arma::Mat<dtype> &val,                     // Output: Values, [n_pos, n_gen]
        const arma::Mat<dtype> &sos_rotation = {}, // Rotation of the spatial frequencies, from sos_init; empty: none, [3, 3]
        const flag_list &flags = {},               // Options "directed", "uniform"; default: none
        const arma::Mat<dtype> &pos_b = {},        // Positions of the second device in m; empty: one device, [n_pos, 1], [n_pos, 2] or [n_pos, 3]
        double decorr_ratio = 1.0,                 // Decorrelation distance of the first device divided by that of the second, > 0
        int use_kernel = 0);                       // Kernel: 0 = auto, 1 = GENERIC, 2 = AVX2
}

#endif
