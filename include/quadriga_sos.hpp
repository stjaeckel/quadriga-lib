// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#ifndef quadriga_sos_H
#define quadriga_sos_H

#include <armadillo>
#include <cmath>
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

    // A generator with N sinusoids produces at position x the value s(x) = sqrt(2/N) · sum_n cos( 2·pi · f_n·x + phi_n )
    // with the spatial frequencies f_n (rows of 'spatial_freq') and the phases phi_n (one column of 'sos_phase' per generator)
    // The functions are documented in src/sos_*.cpp

    // Spatial frequencies and ACF of a predefined sum-of-sinusoids generator
    // - Presets: Exp, Gauss or Comb followed by the number of sinusoids 128, 256, 512 or 1024, e.g. "Comb256"
    // - Returns the spatial frequencies in [1/m], [n_sin, 3]
    template <typename dtype = double>
    arma::Mat<dtype> sos_preset(
        const std::string &name,           // Name of the preset, e.g. "Comb256"
        double dist_decorr = 10.0,         // Decorrelation distance in [m], must be > 0
        arma::Col<dtype> *acf = nullptr,   // Optional output: Target ACF, [200]
        arma::Col<dtype> *dist = nullptr); // Optional output: Distances of the target ACF in [m], [200]

    // Draw random phases and a random rotation for a set of sum-of-sinusoids generators
    // - Uniform in [-pi, pi); for the same seed, column g does not depend on n_gen
    // - Rotation: uniform over all rotations, own stream (the phases do not depend on it); use spatial_freq * rotation.t()
    // - Returns the phases in [rad], [n_sin, n_gen]
    template <typename dtype = double>
    arma::Mat<dtype> sos_init(
        arma::uword n_sin,                   // Number of sinusoids, must be > 0
        arma::uword n_gen,                     // Number of generators, must be > 0
        arma::sword seed = -1,                 // Seed, -1 = system random device
        arma::Mat<dtype> *sos_rotation = nullptr); // Optional output: random rotation of the spatial frequencies, [3, 3]

    // Target ACF at given distances
    // - Linear interpolation of the target ACF; distances beyond the last one return the last value
    // - Returns the ACF at dist_out, [n_out]
    template <typename dtype>
    arma::Col<dtype> sos_acf_interp(
        const arma::Col<dtype> &acf,      // Target ACF, [n_acf]
        const arma::Col<dtype> &dist,     // Distances of the target ACF in [m], [n_acf]
        const double_list &dist_out);     // Distances in [m], must be >= 0, [n_out]

    // Spatially correlated random values at given positions
    // - One device (pos_b omitted) or two devices (pos_b given): one generator over the positions of both devices,
    //   reciprocal (value unchanged when the devices swap) or, with "directed" or a scale other than 1, not
    template <typename dtype>
    void sos_val(
        const arma::Mat<dtype> &spatial_freq,                 // Spatial frequencies in [1/m], [n_sin, n_dim]
        const arma::Mat<dtype> &sos_phase,                    // SOS phases in [rad], [n_sin, n_gen]
        const arma::Mat<dtype> &pos,                          // Positions of the first device in [m], [n_pos, 1], [n_pos, 2] or [n_pos, 3]
        arma::Mat<dtype> &val,                                // Output: Values, [n_pos, n_gen]
        const arma::Mat<dtype> &sos_rotation = {},            // Optional: Rotation of the spatial frequencies (spatial_freq * sos_rotation.t()), [3, 3]
        const flag_list &flags = {},                          // Options "directed" (two devices: s(pos, pos_b), not reciprocal), "uniform" (Uniform in [0, 1]; without: Normal)
        const arma::Mat<dtype> &pos_b = {},                   // Optional: Positions of the second device in [m], [n_pos, 1], [n_pos, 2] or [n_pos, 3]
        double decorr_ratio = 1.0,                            // Decorrelation distance of the first device / that of the second, finite and > 0
        int use_kernel = 0);                                  // Kernel: 0 = auto, 1 = GENERIC, 2 = AVX2

    // Spatially correlated random values on a regular grid
    // - One device; output in meshgrid order: map[g](iy, ix, iz) belongs to position {x(ix), y(iy), z(iz)}
    template <typename dtype>
    void sos_map(
        const arma::Mat<dtype> &spatial_freq,           // Spatial frequencies in [1/m], [n_sin, n_dim]
        const arma::Mat<dtype> &sos_phase,              // SOS phases in [rad], [n_sin, n_gen]
        const double_list &x,                           // Grid points on the x-axis in [m], [nx]
        std::vector<arma::Cube<dtype>> &map,            // Output: Values, vector (n_gen) of cubes [ny, nx, nz]
        const arma::Mat<dtype> &sos_rotation = {},      // Optional: Rotation of the spatial frequencies, as in sos_val, [3, 3]
        const flag_list &flags = {},                    // Options "uniform" (Uniform in [0, 1]; without: Normal); default: none
        const double_list &y = {},                      // Optional: Grid points on the y-axis in [m], [ny], default: ny = 1
        const double_list &z = {},                      // Optional: Grid points on the z-axis in [m], [nz], default: nz = 1
        int use_kernel = 0);                            // Kernel: 0 = auto, 1 = GENERIC, 2 = AVX2

    // Spatially correlated random numbers: Normal (sos_randn), Uniform (sos_rand), integer (sos_randi)
    // - One independent generator per entry of dist_decorr, built from the preset with phases drawn from the seed
    // - With pos_b one generator over both devices: reciprocal for equal decorrelation distances, else not
    template <typename dtype>
    void sos_randn(
        const double_list &dist_decorr,                             // Decorrelation distances in [m], must be >= 0, [n_gen]
        const arma::Mat<dtype> &pos,                                // Positions of the first device in [m], [n_pos, 1], [n_pos, 2] or [n_pos, 3]
        arma::Mat<dtype> &val,                                      // Output: Values, Normal(0,1), [n_pos, n_gen]
        const arma::Mat<dtype> &pos_b = {},                         // Optional: Positions of the second device in [m], [n_pos, 1], [n_pos, 2] or [n_pos, 3]
        const double_list &dist_decorr_b = {},                      // Optional: Decorrelation distances of the second device in [m], [n_gen]
        const std::string &preset = "Comb256",                      // Name of the preset, see sos_preset
        arma::sword seed = -1);                                     // Seed, -1 = system random device

    template <typename dtype>
    void sos_rand(
        const double_list &dist_decorr,                             // Decorrelation distances in [m], must be >= 0, [n_gen]
        const arma::Mat<dtype> &pos,                                // Positions of the first device in [m], [n_pos, 1], [n_pos, 2] or [n_pos, 3]
        arma::Mat<dtype> &val,                                      // Output: Values, Uniform in [0, 1], [n_pos, n_gen]
        const arma::Mat<dtype> &pos_b = {},                         // Optional: Positions of the second device in [m], [n_pos, 1], [n_pos, 2] or [n_pos, 3]
        const double_list &dist_decorr_b = {},                      // Optional: Decorrelation distances of the second device in [m], [n_gen]
        const std::string &preset = "Comb256",                      // Name of the preset, see sos_preset
        arma::sword seed = -1);                                     // Seed, -1 = system random device

    template <typename dtype>
    void sos_randi(
        const double_list &dist_decorr,                             // Decorrelation distances in [m], must be >= 0, [n_gen]
        const arma::Mat<dtype> &pos,                                // Positions of the first device in [m], [n_pos, 1], [n_pos, 2] or [n_pos, 3]
        arma::uword imax,                                           // Largest value, must be > 0
        arma::Mat<dtype> &val,                                      // Output: Integer values 1 ... imax, [n_pos, n_gen]
        const arma::Mat<dtype> &pos_b = {},                         // Optional: Positions of the second device in [m], [n_pos, 1], [n_pos, 2] or [n_pos, 3]
        const double_list &dist_decorr_b = {},                      // Optional: Decorrelation distances of the second device in [m], [n_gen]
        const std::string &preset = "Comb256",                      // Name of the preset, see sos_preset
        arma::sword seed = -1);                                     // Seed, -1 = system random device

    // Remove the sample mean of the generators over a set of positions by a phase offset
    // - Closed form, one offset per generator; same device modes as sos_val
    template <typename dtype>
    void sos_remove_bias(
        const arma::Mat<dtype> &spatial_freq,               // Spatial frequencies in [1/m], [n_sin, n_dim]
        arma::Mat<dtype> &sos_phase,                        // SOS phases in [rad], updated in-place, [n_sin, n_gen]
        const arma::Mat<dtype> &pos,                        // Positions of the first device in [m], [n_pos, 1], [n_pos, 2] or [n_pos, 3]
        const arma::Mat<dtype> &sos_rotation = {},          // Optional: Rotation of the spatial frequencies, as in sos_val, [3, 3]
        const flag_list &flags = {},                        // Options "directed" (two devices: as in sos_val)
        const arma::Mat<dtype> &pos_b = {},                 // Optional: Positions of the second device in [m], [n_pos, 1], [n_pos, 2] or [n_pos, 3]
        double decorr_ratio = 1.0,                          // Decorrelation distance of the first device / that of the second, finite and > 0
        arma::Mat<dtype> *offset = nullptr,                 // Optional output: Applied offsets in [rad], [n_gen, 1]
        arma::Mat<dtype> *mean_before = nullptr);           // Optional output: Sample mean before the correction, [n_gen, 1]

    // Target ACF on a 2-D grid
    // - Grid axis from -2·Dmax to 2·Dmax with the spacing of 'dist', Dmax = last distance, n_grid = 4·n_acf - 3
    // - Returns the 2-D ACF, [n_grid, n_grid]
    template <typename dtype>
    arma::Mat<dtype> sos_acf_2d(
        const arma::Col<dtype> &acf,          // Target ACF, [n_acf]
        const arma::Col<dtype> &dist,         // Distances of the target ACF in [m], [n_acf]
        arma::Col<dtype> *dist_2d = nullptr); // Optional output: Grid axis in [m], [n_grid]

    // ACF produced by a set of sinusoids, on the grid axis of sos_acf_2d
    // - n_dim = 1: along the axis; n_dim = 2: x-y plane; n_dim = 3: x-y, x-z and y-z plane (slices 0, 1, 2)
    // - Returns the approximated ACF, see above
    template <typename dtype>
    arma::Cube<dtype> sos_acf_approx(
        const arma::Mat<dtype> &spatial_freq, // Spatial frequencies in [1/m], [n_sin, n_dim]
        const arma::Col<dtype> &dist,         // Distances of the target ACF in [m], [n_acf]
        arma::Col<dtype> *dist_2d = nullptr); // Optional output: Grid axis in [m], [n_grid]

    // Mean squared error of the ACF of a set of sinusoids
    // - All results are MSE_dB = 10·log10( mean squared error ), smaller is better
    // - Returns MSE_dB along the test directions at the distances 'dist'
    template <typename dtype>
    dtype sos_calc_mse(
        const arma::Mat<dtype> &spatial_freq, // Spatial frequencies in [1/m], [n_sin, n_dim]
        const arma::Col<dtype> &acf,          // Target ACF, [n_acf]
        const arma::Col<dtype> &dist,         // Distances of the target ACF in [m], equally spaced, [n_acf]
        arma::uword n_dir = 10,               // Number of test directions, must be > 0
        dtype *mse_core_dB = nullptr,         // Optional output: MSE_dB within the core radius
        dtype *mse_all_dB = nullptr,          // Optional output: MSE_dB on the complete grid
        arma::Col<dtype> *acf_tail = nullptr, // Optional output: ACF of the sinusoids beyond max(dist), [4]
        arma::Mat<dtype> *test_dir = nullptr); // Optional output: Test directions in [rad], [n_dir, 2] = {azimuth, elevation}; [n_dir, 1] for n_dim = 2; empty for n_dim = 1

    // Monte-Carlo estimate of the ACF of one generator
    // - Correlates the values at 2·n_pos random positions for all position pairs whose distance falls into a bin
    // - Returns the estimated ACF, [n_bin]
    template <typename dtype>
    arma::Col<dtype> sos_acf_estimate(
        const arma::Mat<dtype> &spatial_freq,              // Spatial frequencies in [1/m], [n_sin, 3]
        const arma::Col<dtype> &sos_phase,                 // SOS phases of the generator in [rad], [n_sin]
        const arma::Col<dtype> &bins,                      // Bin centers in [m], >= 0, increasing, finite, [n_bin]
        arma::uword n_pos,                                 // Number of random positions per device, must be > 1
        arma::sword seed = -1,                             // Seed for the positions, -1 = system random device
        arma::Col<dtype> *dist_est = nullptr,              // Optional output: Mean distance of the pairs in each bin in [m], [n_bin]
        arma::Col<dtype> *acf_est_dual = nullptr);         // Optional output: Estimated ACF for two devices, [n_bin]

    // Find the spatial frequencies of a sum-of-sinusoids generator for a given ACF
    // - Iterative fit, one sinusoid at a time; computation in double precision for both instantiations
    // - Returns the spatial frequencies in [1/m], [n_sin, n_dim]
    template <typename dtype>
    arma::Mat<dtype> sos_generate(
        const arma::Col<dtype> &acf,              // Target ACF, [n_acf]
        const arma::Col<dtype> &dist,             // Distances of the target ACF in [m], [n_acf]
        const uint_list &sizes,                   // {n_sin, n_dim = 3, n_dir = 10}: sinusoids (> 0), dimensions (1, 2 or 3), test directions (> 0)
        const double_list &fit = {},              // {spatial_freq_min = 0, spatial_freq_max = NaN, tail_weight = 0.1}: limits of abs(f) in [1/m] (NaN or <= 0 = 15 / max(dist)), tail weight (1-D only)
        const flag_list &flags = {},              // Options "randdir" (random directions; without: regular), "incremental" (built up sinusoid by sinusoid; without: random start)
        arma::sword seed = -1,                    // Seed, -1 = system random device
        arma::Col<dtype> *mse_pass = nullptr,     // Optional output: Mean squared error after each pass, linear, [n_pass]
        arma::Mat<dtype> *test_dir = nullptr);    // Optional output: Test directions in [rad], as in sos_calc_mse
}

#endif
