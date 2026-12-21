// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Helpers shared by the sources of the sum-of-sinusoids functions (sos_*.cpp)

#ifndef qd_helpers_sos_hpp
#define qd_helpers_sos_hpp

#include <armadillo>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

// Validate an ACF table given as (acf, dist), throws std::invalid_argument
// Used by:
// - sos_acf_2d.cpp (sos_acf_2d)
// - sos_acf_interp.cpp (sos_acf_interp)
// - sos_calc_mse.cpp (sos_calc_mse)
// - sos_generate.cpp (sos_generate)
template <typename dtype>
static inline void qd_sos_check_acf(const arma::Col<dtype> &acf, const arma::Col<dtype> &dist)
{
    if (acf.n_elem < 2)
        throw std::invalid_argument("Input 'acf' must have at least 2 elements.");
    if (dist.n_elem != acf.n_elem)
        throw std::invalid_argument("Number of elements in 'dist' does not match number of elements in 'acf'.");
    const dtype *p = dist.memptr();
    if (p[0] != (dtype)0.0)
        throw std::invalid_argument("Input 'dist' must start at 0.");
    for (arma::uword i = 1; i < dist.n_elem; ++i)
        if (!(p[i] > p[i - 1]))
            throw std::invalid_argument("Input 'dist' must increase strictly.");
    if (!std::isfinite((double)p[dist.n_elem - 1]))
        throw std::invalid_argument("Input 'dist' must be finite.");
    for (arma::uword i = 0; i < acf.n_elem; ++i)
        if (!std::isfinite((double)acf.at(i)))
            throw std::invalid_argument("Input 'acf' must be finite.");
}

// Frequencies as separate x, y, z vectors in double, scaled; missing dimensions are 0; with 'perm', row perm[n] goes
// to element n
// Used by:
// - sos_remove_bias.cpp (sos_remove_bias)
// - sos_val.cpp (sos_val)
template <typename dtype>
static inline void qd_sos_split_freq(const arma::Mat<dtype> &spatial_freq, double scale,
                              std::vector<double> &fx, std::vector<double> &fy, std::vector<double> &fz,
                              const std::vector<arma::uword> *perm = nullptr)
{
    arma::uword n_sin = spatial_freq.n_rows;
    fx.assign(n_sin, 0.0), fy.assign(n_sin, 0.0), fz.assign(n_sin, 0.0);
    for (arma::uword n = 0; n < n_sin; ++n)
    {
        const arma::uword r = perm ? (*perm)[n] : n;
        fx[n] = scale * (double)spatial_freq.at(r, 0);
        if (spatial_freq.n_cols > 1)
            fy[n] = scale * (double)spatial_freq.at(r, 1);
        if (spatial_freq.n_cols > 2)
            fz[n] = scale * (double)spatial_freq.at(r, 2);
    }
}

// Optional rotation of the spatial frequencies: returns false for an empty 'sos_rotation'. Otherwise checks it (finite
// [3, 3], 'spatial_freq' with 3 columns, throws std::invalid_argument) and, if 'freq_rot' is given, writes
// spatial_freq * sos_rotation.t() in double to it
// Used by:
// - sos_map.cpp (sos_map)
// - sos_remove_bias.cpp (sos_remove_bias)
// - sos_val.cpp (sos_val)
template <typename dtype>
static inline bool qd_sos_rotate_freq(const arma::Mat<dtype> &spatial_freq, const arma::Mat<dtype> &sos_rotation,
                                      arma::mat *freq_rot = nullptr)
{
    if (sos_rotation.is_empty())
        return false;
    if (sos_rotation.n_rows != 3 || sos_rotation.n_cols != 3 || !sos_rotation.is_finite())
        throw std::invalid_argument("Input 'sos_rotation' must be a finite 3x3 matrix or empty.");
    if (spatial_freq.n_cols != 3)
        throw std::invalid_argument("Input 'sos_rotation' requires 'spatial_freq' with 3 columns.");
    if (freq_rot != nullptr)
    {
        const arma::uword n_sin = spatial_freq.n_rows;
        freq_rot->set_size(n_sin, 3);
        for (arma::uword i = 0; i < 3; ++i)
        {
            const double r0 = (double)sos_rotation.at(i, 0), r1 = (double)sos_rotation.at(i, 1), r2 = (double)sos_rotation.at(i, 2);
            for (arma::uword n = 0; n < n_sin; ++n)
                freq_rot->at(n, i) = (double)spatial_freq.at(n, 0) * r0 + (double)spatial_freq.at(n, 1) * r1 +
                                     (double)spatial_freq.at(n, 2) * r2;
        }
    }
    return true;
}

// Fixed permutation p of the sinusoids for two devices of sos_val, sos_remove_bias and gbsm_draw: the second device uses
// frequency p(n) in sinusoid n; one cycle through all sinusoids (no fixed point for n_sin >= 2), a function of n_sin
// only (defined in qd_helpers_sos.cpp)
// Used by:
// - sos_remove_bias.cpp (sos_remove_bias)
// - sos_val.cpp (sos_val)
std::vector<arma::uword> qd_sos_permutation(arma::uword n_sin);

// Type and number of sinusoids of a preset of sos_preset (defined in qd_helpers_sos.cpp)
// type: 0 = Exp, 1 = Gauss, 2 = Comb; returns false for a name that is not a preset
// Used by:
// - gbsm_phases.cpp (qd_gbsm_n_sin)
// - sos_preset.cpp (sos_preset)
// - sos_rand.cpp (qd_sos_rand_impl)
bool qd_sos_preset_lookup(const std::string &name, int &type, arma::uword &n_sin);

// Check that the sample points of an ACF table are equally spaced
// Tolerance: 1e-4 of the step, but not less than 4 spacings of dtype at the last sample point, which is
// what the rounding of the sample points themselves can amount to in a long single-precision table
// Used by:
// - sos_acf_2d.cpp (sos_acf_2d)
// - sos_acf_approx.cpp (sos_acf_approx)
// - sos_calc_mse.cpp (sos_calc_mse)
// - sos_generate.cpp (sos_generate)
template <typename dtype>
static inline bool qd_sos_equally_spaced(const arma::Col<dtype> &dist)
{
    double step = (double)dist.at(dist.n_elem - 1) / (double)(dist.n_elem - 1);
    double tol = std::max(1.0e-4 * step, 4.0 * (double)std::numeric_limits<dtype>::epsilon() * (double)dist.at(dist.n_elem - 1));
    for (arma::uword i = 0; i < dist.n_elem; ++i)
        if (std::abs((double)dist.at(i) - (double)i * step) > tol)
            return false;
    return true;
}

// Regular directions for the sum-of-sinusoids functions, unit vectors {ux, uy, uz}
// n_dim = 3: spiral (Fibonacci) lattice on the upper hemisphere, uz = (i + 0.5) / n
// n_dim = 2: equally spaced on the half circle, azimuth = pi · i / n, uz = 0
// n_dim = 1: ux = 1
// Optional outputs az, el: azimuth and elevation angles in [rad]
// Used by:
// - sos_calc_mse.cpp (sos_calc_mse)
// - sos_generate.cpp (sos_generate)
// - sos_preset.cpp (sos_preset)
static inline void qd_sos_directions(size_t n, size_t n_dim, double *ux, double *uy, double *uz,
                                     double *az = nullptr, double *el = nullptr)
{
    const double pi = 3.141592653589793;
    const double golden_angle = pi * (3.0 - std::sqrt(5.0));
    for (size_t i = 0; i < n; ++i)
    {
        double a = 0.0, e = 0.0;
        if (n_dim == 3)
        {
            e = std::asin(((double)i + 0.5) / (double)n);
            a = std::remainder((double)i * golden_angle, 2.0 * pi);
        }
        else if (n_dim == 2)
            a = pi * (double)i / (double)n;
        ux[i] = std::cos(a) * std::cos(e), uy[i] = std::sin(a) * std::cos(e), uz[i] = std::sin(e);
        if (az != nullptr)
            az[i] = a;
        if (el != nullptr)
            el[i] = e;
    }
}

#endif
