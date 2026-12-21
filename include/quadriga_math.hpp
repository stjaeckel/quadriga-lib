// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#ifndef quadriga_math_H
#define quadriga_math_H

#include <armadillo>
#include <complex>

#include "quadriga_common.hpp"

// If arma::uword and size_t are not the same width (e.g. 64 bit), the compiler will throw an error here
// This allows the use of "uword", "size_t" and "unsigned long long" interchangeably
// This requires a 64 bit platform, but will compile on Linux, Windows and macOS
static_assert(sizeof(arma::uword) == sizeof(unsigned long long), "arma::uword and unsigned long long have different sizes");
static_assert(sizeof(size_t) == sizeof(unsigned long long), "size_t and unsigned long long have different sizes");

namespace quadriga_lib
{
    // ---- Math functions ----

    // Empirical cumulative distribution functions (CDF) of several data sets, their average and quantile statistics
    // - Each finite value counts for the nearest of the common bins; the average is taken in quantile space
    // - mu and sig measure how much the distribution varies between the data sets
    template <typename dtype>
    void acdf(
        const arma::Mat<dtype> &data,            // Data sets, one per column, [n_samples, n_sets]
        arma::Col<dtype> *bins = nullptr,        // Optional input or output: Bin centers, ascending; empty: generated and stored, [n_bins]
        arma::Mat<dtype> *cdf_per_set = nullptr, // Optional output: CDF of each set at the bin centers, [n_bins, n_sets]
        arma::Col<dtype> *cdf_avg = nullptr,     // Optional output: Average CDF of the sets, [n_bins]
        arma::Col<dtype> *mu = nullptr,          // Optional output: Mean over the sets of the quantiles at 0.1, 0.2, ..., 0.9, [9]
        arma::Col<dtype> *sig = nullptr,         // Optional output: Standard deviation over the sets of these quantiles, [9]
        arma::uword n_bins = 201);               // Number of generated bins, >= 2; not used with given bins

    // Rotation matrices from orientations (bank, tilt, heading)
    // - The matrix maps local (object) to global coordinates, its transpose global to local
    template <typename dtype>
    void calc_rotation_matrix(
        const arma::Cube<dtype> &orientation, // Orientations (bank, tilt, heading) in rad, [3, n_row, n_col]
        arma::Cube<dtype> &rotation,          // Output: Rotation matrices in column-major order, [9, n_row, n_col]
        const flag_list &flags = {});         // Options "transpose"; default: none

    // Fast approximate arc-cosine of a vector
    // - For large arrays: computes in single precision, also for double input
    template <typename dtype>
    void fast_acos(
        const arma::Col<dtype> &x, // Input values in [-1, 1], [n_elem]
        arma::fvec &acos_x,        // Output: acos(x) in rad, [n_elem]
        int use_kernel = 0);       // Kernel: 0 = auto, 1 = GENERIC, 2 = AVX2

    // Fast approximate arc-sine of a vector
    // - For large arrays: computes in single precision, also for double input
    template <typename dtype>
    void fast_asin(
        const arma::Col<dtype> &x, // Input values in [-1, 1], [n_elem]
        arma::fvec &asin_x,        // Output: asin(x) in rad, [n_elem]
        int use_kernel = 0);       // Kernel: 0 = auto, 1 = GENERIC, 2 = AVX2

    // Fast approximate two-argument arc-tangent of two vectors
    // - For large arrays: computes in single precision, also for double input
    template <typename dtype>
    void fast_atan2(
        const arma::Col<dtype> &y, // Y-coordinates (numerator), [n_elem]
        const arma::Col<dtype> &x, // X-coordinates (denominator), [n_elem]
        arma::fvec &atan2_yx,      // Output: atan2(y, x) in rad, [n_elem]
        int use_kernel = 0);       // Kernel: 0 = auto, 1 = GENERIC, 2 = AVX2

    // Azimuth, elevation and length of Cartesian vectors
    // - For large arrays: the AVX2 kernel computes the angles in single precision
    template <typename dtype>
    void fast_cart2geo(
        const arma::Col<dtype> &x,       // X-coordinates, [n_elem]
        const arma::Col<dtype> &y,       // Y-coordinates, [n_elem]
        const arma::Col<dtype> &z,       // Z-coordinates, [n_elem]
        arma::Col<dtype> &az,            // Output: Azimuth angles in rad, [n_elem]
        arma::Col<dtype> &el,            // Output: Elevation angles in rad, [n_elem]
        arma::Col<dtype> *len = nullptr, // Optional output: Vector lengths, [n_elem]
        int use_kernel = 0);             // Kernel: 0 = auto, 1 = GENERIC, 2 = AVX2

    // Cartesian vectors from azimuth, elevation and length
    // - For large arrays: the AVX2 kernel computes sine and cosine in single precision
    template <typename dtype>
    void fast_geo2cart(
        const arma::Col<dtype> &az,         // Azimuth angles in rad, [n_elem]
        const arma::Col<dtype> &el,         // Elevation angles in rad, [n_elem]
        arma::Col<dtype> &x,                // Output: X-coordinates, [n_elem]
        arma::Col<dtype> &y,                // Output: Y-coordinates, [n_elem]
        arma::Col<dtype> &z,                // Output: Z-coordinates, [n_elem]
        arma::Col<dtype> *sin_az = nullptr, // Optional output: sin(az), [n_elem]
        arma::Col<dtype> *cos_az = nullptr, // Optional output: cos(az), [n_elem]
        arma::Col<dtype> *sin_el = nullptr, // Optional output: sin(el), [n_elem]
        arma::Col<dtype> *cos_el = nullptr, // Optional output: cos(el), [n_elem]
        const arma::Col<dtype> &len = {},   // Vector lengths; empty: 1 (unit vectors), [n_elem]
        int use_kernel = 0);                // Kernel: 0 = auto, 1 = GENERIC, 2 = AVX2

    // Fast approximate sine and cosine of a vector
    // - For large arrays: computes in single precision, also for double input
    template <typename dtype>
    void fast_sincos(
        const arma::Col<dtype> &x,   // Angles in rad, [n_elem]
        arma::fvec *sin_x = nullptr, // Optional output: sin(x), [n_elem]
        arma::fvec *cos_x = nullptr, // Optional output: cos(x), [n_elem]
        int use_kernel = 0);         // Kernel: 0 = auto, 1 = GENERIC, 2 = AVX2

    // Fast interpolation between two complex vectors along the phase arc (SLERP)
    // - The phase moves along the shorter arc between the two phases, the amplitude changes linearly
    // - For large arrays: computes in single precision, also for double input
    template <typename dtype>
    void fast_slerp(
        const arma::Col<std::complex<dtype>> &A, // Values at w = 0, [n_elem]
        const arma::Col<std::complex<dtype>> &B, // Values at w = 1, [n_elem]
        const arma::Col<dtype> &w,               // Interpolation weight per element, in [0, 1], [n_elem]
        arma::cx_fvec &X,                        // Output: Interpolated values, [n_elem]
        int use_kernel = 0);                     // Kernel: 0 = auto, 1 = GENERIC, 2 = AVX2

    // Linear interpolation (1D) of several data sets
    // - Points outside the grid take the nearest end value
    template <typename dtype>
    void interp_1D(
        const arma::Col<dtype> &x,     // Sample points of the input, [nx]
        const arma::Mat<dtype> &input, // Data, one column per data set, [nx, n_sets]
        const arma::Col<dtype> &x_new, // Output sample points, [nx_new]
        arma::Mat<dtype> &output);     // Output: Interpolated data, [nx_new, n_sets]

    // Linear interpolation (1D or 2D) of several data sets
    // - Bilinear on a 2D grid; interp_1D is the 1D form
    // - Points outside the grid take the nearest end value
    template <typename dtype>
    void interp_2D(
        const arma::Col<dtype> &x,      // Sample points of the input along x, [nx]
        const arma::Col<dtype> &y,      // Sample points of the input along y, [ny]
        const arma::Cube<dtype> &input, // Data, one slice per data set, [ny, nx, n_sets]
        const arma::Col<dtype> &x_new,  // Output sample points along x, [nx_new]
        const arma::Col<dtype> &y_new,  // Output sample points along y, [ny_new]
        arma::Cube<dtype> &output);     // Output: Interpolated data, [ny_new, nx_new, n_sets]
}

#endif
