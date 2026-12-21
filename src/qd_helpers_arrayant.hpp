// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Helpers shared by the antenna array sources and the channel generators that use arrayants: value ranges, validity
// checks and their cache, the interpolation dispatch and the field scaling of the pattern metrics

#ifndef qd_helpers_arrayant_hpp
#define qd_helpers_arrayant_hpp

#include "quadriga_arrayant.hpp"
#include "qd_helpers_shared.hpp"

#include <algorithm>
#include <armadillo>
#include <atomic>
#include <climits>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

// Grid resolution in degrees for the pattern generators: NaN and values <= 0 (also -Inf) select the default; values below
// 0.1 deg (a 0.1 deg grid has 3601 x 1801 samples per element) or above 90 deg (also +Inf) throw
// Used by:
// - generate_antenna.cpp (qd_arrayant_grid, qd_polarized_element, generate_irs)
// - generate_speaker.cpp (generate_speaker)
template <typename dtype>
static inline dtype qd_arrayant_grid_resolution(dtype res, dtype res_default, const char *name)
{
    if ((res > (dtype)0.0 && res < (dtype)0.1) || res > (dtype)90.0)
        throw std::invalid_argument(std::string("Input '") + name + "' must be between 0.1 and 90 degrees, or NaN or <= 0 for the default.");
    return (std::isnan(res) || res <= (dtype)0.0) ? res_default : res;
}

// Inverse of the largest absolute field value of n samples (calc_directivity, export_pattern_obj, trim_pattern);
// scaling by it keeps the power of double patterns with amplitudes above about 1e154 inside the double range (only
// called when the unscaled power overflowed)
// Used by:
// - export_pattern_obj.cpp (export_pattern_obj)
// - pattern_metrics.cpp (qd_calc_directivity_element)
// - pattern_transform.cpp (trim_pattern)
template <typename dtype>
static inline double qd_inverse_max_field(const std::complex<dtype> *e_theta, const std::complex<dtype> *e_phi, size_t n)
{
    double m = 0.0;
    for (size_t i = 0; i < n; ++i)
    {
        double x = std::max(std::max(std::abs((double)e_theta[i].real()), std::abs((double)e_theta[i].imag())),
                            std::max(std::abs((double)e_phi[i].real()), std::abs((double)e_phi[i].imag())));
        m = x > m ? x : m;
    }
    return 1.0 / m;
}

// Center frequencies of a multi-frequency array pick the entries to interpolate: with more than one entry, each must
// be positive and finite (a single entry may store 0 or NaN); throws std::invalid_argument naming the entry and 'name'
// Used by:
// - get_channels_multifreq.cpp (get_channels_multifreq)
// - interpolate_pattern.cpp (interpolate_pattern)
template <typename dtype>
static inline void qd_arrayant_vec_check_freq(const std::vector<quadriga_lib::arrayant<dtype>> &arrayant_vec, const char *name)
{
    for (size_t i = 0; arrayant_vec.size() > 1 && i < arrayant_vec.size(); ++i)
        if (!(arrayant_vec[i].center_freq > dtype(0.0)) || !std::isfinite(arrayant_vec[i].center_freq))
            throw std::invalid_argument("Entry " + std::to_string(i) + ": Input '" + name +
                                        "' must have a positive and finite center_freq when it has more than one entry.");
}

// Resolves the kernel selector 'use_kernel' of the arrayant interpolation functions to the kernel that runs: 1
// (GENERIC) or 2 (AVX2); 0 (auto) takes AVX2 when it is available and the patterns fit its int32 gather offsets (at
// most INT_MAX / 2 samples, interleaved real and imaginary parts), else GENERIC. Throws std::invalid_argument for
// other values, and for 2 when the AVX2 kernel is not available (BUILD_WITH_AVX2 and the CPU check) or the pattern
// does not fit; n_pattern_values: number of samples of the largest pattern cube
// Used by:
// - get_channels_multifreq.cpp (get_channels_multifreq)
// - get_channels_planar.cpp (get_channels_planar)
// - get_channels_spherical.cpp (get_channels_spherical)
// - interpolate_pattern.cpp (interpolate_pattern)
// - qd_helpers_arrayant.cpp (qd_interpolate_pattern_dispatch)
// - qd_helpers_channel.hpp (qd_channels_vec_check)
static inline int qd_interpolate_pattern_kernel(int use_kernel, unsigned long long n_pattern_values)
{
    const bool fits = n_pattern_values <= (unsigned long long)INT_MAX / 2ULL;
    const int kernel = qd_kernel_auto_avx2(use_kernel == 0 && !fits ? 1 : use_kernel);
    if (kernel == 2 && !fits)
        throw std::invalid_argument("AVX2 kernel requested, but the antenna pattern has more than INT_MAX / 2 samples.");
    return kernel;
}

// Checks the shapes of the angles and of the optional inputs of the interpolation functions (empty
// optional inputs pass); n_out and n_ang as in interpolate_pattern
// Used by:
// - interpolate_pattern.cpp (interpolate_pattern)
// - qd_helpers_arrayant.cpp (qd_interpolate_pattern_dispatch)
template <typename dtype>
static inline void qd_check_interpolation_inputs(const arma::Mat<dtype> &azimuth, const arma::Mat<dtype> &elevation,
                                                 const arma::Cube<dtype> &orientation, const arma::Mat<dtype> &element_pos,
                                                 arma::uword n_out)
{
    const arma::uword n_ang = azimuth.n_cols;
    if (n_ang > (arma::uword)INT_MAX)
        throw std::invalid_argument("Input 'azimuth' cannot have more than INT_MAX columns.");
    if (azimuth.n_rows != 1 && azimuth.n_rows != n_out)
        throw std::invalid_argument("Input 'azimuth' must have 1 or n_out rows.");
    if (elevation.n_rows != azimuth.n_rows || elevation.n_cols != n_ang)
        throw std::invalid_argument("Input 'elevation' must have the same size as 'azimuth'.");
    if (orientation.n_elem != 0 &&
        (orientation.n_rows != 3 || (orientation.n_cols != 1 && orientation.n_cols != n_out) ||
         (orientation.n_slices != 1 && orientation.n_slices != n_ang)))
        throw std::invalid_argument("Input 'orientation' must have size [3, 1, 1], [3, n_out, 1], [3, 1, n_ang] or [3, n_out, n_ang].");
    if (element_pos.n_elem != 0 && (element_pos.n_rows != 3 || element_pos.n_cols != n_out))
        throw std::invalid_argument("Input 'element_pos' must have size [3, n_out].");
}

// Interpolates the pattern of 'ant' (interpolate_pattern without its argument handling), for library functions that
// have validated the arrayant themselves (e.g. with is_valid) and own the outputs
// - Preconditions, not checked: 'ant' is valid; no output aliases an input, a data member of 'ant' or another output
// - Checks, before a kernel runs: i_element not empty and its entries < n_elements; the sizes of the angles, the
//   orientation, the positions and the outputs; n_ang <= INT_MAX; kernel 1 or 2, for 2 as qd_interpolate_pattern_kernel;
//   throws std::invalid_argument on a violation. With n_ang = 0 it returns after the checks.
// - All outputs are pre-sized by the caller and completely written; optional outputs may be nullptr
// Used by:
// - apply_port_weights.cpp (apply_port_weights)
// - get_channels_multifreq.cpp (get_channels_multifreq)
// - get_channels_planar.cpp (get_channels_planar)
// - get_channels_spherical.cpp (get_channels_spherical)
// - interpolate_pattern.cpp (interpolate_pattern)
// - pattern_transform.cpp (rotate_pattern)
template <typename dtype>
void qd_interpolate_pattern_dispatch(const quadriga_lib::arrayant<dtype> &ant, // Valid antenna array with n_elements elements
                                      const arma::Mat<dtype> &azimuth,          // Azimuth angles in GCS in rad; [1, n_ang] or [n_out, n_ang]
                                      const arma::Mat<dtype> &elevation,        // Elevation angles in GCS in rad; same size as azimuth
                                      const arma::uvec &i_element,              // Element indices, 0-based; [n_out], n_out >= 1
                                      const arma::Cube<dtype> &orientation,     // Euler angles in rad; [3, 1 or n_out, 1 or n_ang]
                                      const arma::Mat<dtype> &element_pos,      // Element positions in m; [3, n_out]
                                      arma::Mat<std::complex<dtype>> &V,        // Output: e-theta field; [n_out, n_ang]
                                      arma::Mat<std::complex<dtype>> &H,        // Output: e-phi field; [n_out, n_ang]
                                      arma::Mat<dtype> *dist,                   // Optional output: projected distance in m; [n_out, n_ang] or nullptr
                                      arma::Mat<dtype> *azimuth_loc,            // Optional output: local azimuth in rad; [n_out, n_ang] or nullptr
                                      arma::Mat<dtype> *elevation_loc,          // Optional output: local elevation in rad; [n_out, n_ang] or nullptr
                                      arma::Mat<dtype> *gamma,                  // Optional output: polarization rotation angle in rad; [n_out, n_ang] or nullptr
                                      int kernel);                              // Kernel: 1 = GENERIC, 2 = AVX2

// Access to the private validity cache of an arrayant (member check_ptr) for the library and its tests
namespace quadriga_lib
{
    struct qd_arrayant_access
    {
        template <typename dtype>
        static auto &check_ptr(const arrayant<dtype> &ant) { return ant.check_ptr; }
    };
}

// Validity cache of an arrayant (member check_ptr): the data pointers of the members at the last passed check.
// The cache matches when all pointers are unchanged, the member sizes still fit together (Armadillo can keep a
// data pointer when a member is resized) and center_freq, which no pointer covers, is valid; empty element_pos (zeros)
// and port weights (identity) fit.
// A matching cache does not prove that the values are unchanged.
// Used by:
// - qd_arrayant.cpp (arrayant::operator=)
// - qd_helpers_arrayant.hpp (qd_arrayant_is_valid_quick)
template <typename dtype>
static inline bool qd_arrayant_cache_matches(const quadriga_lib::arrayant<dtype> &ant)
{
    // Relaxed atomic loads: is_valid may mark the object in another thread at the same time
    const void *p[6];
    for (int i = 0; i < 6; ++i)
        p[i] = quadriga_lib::qd_arrayant_access::check_ptr(ant)[i].load(std::memory_order_relaxed);
    return !(ant.center_freq < dtype(0.0)) && !std::isinf(ant.center_freq) &&
           arma::size(ant.e_phi) == arma::size(ant.e_theta) &&
           ant.azimuth_grid.n_elem == ant.e_theta.n_cols &&
           ant.elevation_grid.n_elem == ant.e_theta.n_rows &&
           (ant.element_pos.is_empty() || (ant.element_pos.n_rows == 3 && ant.element_pos.n_cols == ant.e_theta.n_slices)) &&
           (ant.port_weights.is_empty() || ant.port_weights.n_rows == ant.e_theta.n_slices) &&
           p[0] != nullptr && p[1] != nullptr && p[2] != nullptr && p[3] != nullptr &&
           p[0] == ant.e_theta.memptr() && p[1] == ant.e_phi.memptr() &&
           p[2] == ant.azimuth_grid.memptr() && p[3] == ant.elevation_grid.memptr() &&
           p[4] == ant.element_pos.memptr() && p[5] == ant.port_weights.memptr();
}

// Marks an arrayant as validated: sets the cache to the current data pointers (relaxed atomic stores, so threads that
// read the object at the same time see either the old or the new mark)
// Used by:
// - apply_port_weights.cpp (apply_port_weights)
// - copy_element.cpp (copy_element)
// - generate_antenna.cpp (qd_generate_arrayant_iso, qd_generate_arrayant_xpol and 7 more)
// - generate_speaker.cpp (generate_speaker)
// - pattern_transform.cpp (trim_pattern)
// - qd_arrayant.cpp (arrayant::is_valid, arrayant::operator=)
template <typename dtype>
static inline void qd_arrayant_mark_valid(const quadriga_lib::arrayant<dtype> &ant)
{
    const void *p[6] = {ant.e_theta.memptr(), ant.e_phi.memptr(), ant.azimuth_grid.memptr(), ant.elevation_grid.memptr(),
                        ant.element_pos.memptr(), ant.port_weights.memptr()};
    for (int i = 0; i < 6; ++i)
        quadriga_lib::qd_arrayant_access::check_ptr(ant)[i].store(p[i], std::memory_order_relaxed);
}

// Removes the mark of an arrayant
// Used by:
// - qd_arrayant.cpp (arrayant::operator=)
template <typename dtype>
static inline void qd_arrayant_clear_mark(const quadriga_lib::arrayant<dtype> &ant)
{
    for (auto &p : quadriga_lib::qd_arrayant_access::check_ptr(ant))
        p.store(nullptr, std::memory_order_relaxed);
}

// Full validity check of an arrayant (the checks of arrayant::is_valid), without writing to the object
// - Returns an empty string if valid or the error message of the first failed check
// - For library functions that need the full check: read only, so threads may check a shared object at the same time
// Used by:
// - apply_port_weights.cpp (apply_port_weights)
// - copy_element.cpp (copy_element)
// - pattern_transform.cpp (rotate_pattern, trim_pattern)
// - qd_arrayant.cpp (arrayant::is_valid, arrayant::operator=, qd_arrayant_vec_validate)
// - qd_helpers_arrayant.hpp (qd_arrayant_is_valid_quick)
// - qdant.cpp (qdant_write)
template <typename dtype>
std::string qd_arrayant_check(const quadriga_lib::arrayant<dtype> &ant);

// Validity check for library functions: passes at once when the cache matches, else runs the full check
// - Read only, so threads may check a shared object at the same time
// Used by:
// - export_pattern_obj.cpp
// - get_channels_ieee_indoor.cpp
// - get_channels_irs.cpp
// - interpolate_pattern.cpp
// - join_arrays.cpp
// - pattern_metrics.cpp
// - qd_arrayant.cpp
// - qd_helpers_arrayant.hpp
// - qdant.cpp
template <typename dtype>
static inline std::string qd_arrayant_is_valid_quick(const quadriga_lib::arrayant<dtype> &ant)
{
    return qd_arrayant_cache_matches(ant) ? std::string() : qd_arrayant_check(ant);
}

// Validity check of the TX and RX arrays of the channel generators (qd_arrayant_is_valid_quick); throws
// std::invalid_argument with the message prefixed by "Input 'tx_array' is not valid: " or "Input 'rx_array' is not valid: "
// Used by:
// - gbsm_channel.cpp (gbsm_channel)
// - get_channels_cdl.cpp (get_channels_cdl)
// - get_channels_planar.cpp (get_channels_planar)
// - get_channels_spherical.cpp (get_channels_spherical)
// - qd_helpers_channel.hpp (qd_channels_vec_check)
template <typename dtype>
static inline void qd_arrayant_check_tx_rx(const quadriga_lib::arrayant<dtype> &tx_array, const quadriga_lib::arrayant<dtype> &rx_array)
{
    std::string error_message = qd_arrayant_is_valid_quick(tx_array);
    if (!error_message.empty())
        throw std::invalid_argument("Input 'tx_array' is not valid: " + error_message);
    error_message = qd_arrayant_is_valid_quick(rx_array);
    if (!error_message.empty())
        throw std::invalid_argument("Input 'rx_array' is not valid: " + error_message);
}

// Throws std::invalid_argument if one of the outputs out[0 .. N-1] is a data member of 'ant' or shares memory with
// one; nullptr outputs are skipped
// Used by:
// - interpolate_pattern.cpp (interpolate_pattern)
// - pattern_metrics.cpp (calc_beamwidth)
template <typename T, std::size_t N, typename dtype>
static inline void qd_check_alias_arrayant(const T *const (&out)[N], const char *const (&name)[N],
                                           const quadriga_lib::arrayant<dtype> &ant)
{
    for (std::size_t i = 0; i < N; ++i)
        qd_check_alias(out[i], name[i], &ant.e_theta, &ant.e_phi, &ant.azimuth_grid, &ant.elevation_grid, &ant.element_pos,
                       &ant.port_weights);
}

// is_valid of a vector with the per-entry check of qd_arrayant_is_valid_quick (read only)
// Used by:
// - interpolate_pattern.cpp (interpolate_pattern)
// - pattern_metrics.cpp (calc_beamwidth, calc_directivity)
// - pattern_transform.cpp (rotate_pattern)
template <typename dtype>
std::string qd_arrayant_vec_is_valid_quick(const std::vector<quadriga_lib::arrayant<dtype>> &arrayant_vec);

// is_valid of a vector with the per-entry full check qd_arrayant_check (read only)
// Used by:
// - get_channels_multifreq.cpp (get_channels_multifreq)
// - join_arrays.cpp (join_arrays)
template <typename dtype>
std::string qd_arrayant_vec_check(const std::vector<quadriga_lib::arrayant<dtype>> &arrayant_vec);

// Axes of an array in its local frame, for its size (calc_aperture) and the visibility regions (gbsm_channel)
// - Horizontal axis [ux, uy]: the direction of the largest spread of the element positions in the local x-y plane;
//   the local y-axis when the spread has no main direction (one element, elements on a circle); its sign is arbitrary
//   (spans and visibility regions do not depend on it). Vertical axis: local z
// - h_lo, h_hi: smallest and largest element coordinate along the horizontal axis; v_lo, v_hi along z (all 0 without
//   element positions); the spans are D_h = h_hi - h_lo, D_v = v_hi - v_lo
// Used by:
// - pattern_metrics.cpp (calc_aperture)
// - gbsm_channel.cpp (gbsm_channel)
template <typename dtype>
static inline void qd_arrayant_axes(const arma::Mat<dtype> &pos, double &ux, double &uy, double &h_lo, double &h_hi,
                                    double &v_lo, double &v_hi)
{
    ux = 0.0, uy = 1.0, h_lo = 0.0, h_hi = 0.0, v_lo = 0.0, v_hi = 0.0;
    const arma::uword n = pos.n_cols;
    if (n == 0 || pos.n_rows != 3)
        return;
    double mx = 0.0, my = 0.0;
    for (arma::uword i = 0; i < n; ++i)
        mx += (double)pos(0, i), my += (double)pos(1, i);
    mx /= (double)n, my /= (double)n;
    double a = 0.0, b = 0.0, c = 0.0; // Covariance of the horizontal positions: [a, b; b, c]
    for (arma::uword i = 0; i < n; ++i)
    {
        const double dx = (double)pos(0, i) - mx, dy = (double)pos(1, i) - my;
        a += dx * dx, b += dx * dy, c += dy * dy;
    }
    const double tol = 1e-12 * (a + c);
    if (std::abs(a - c) > tol || std::abs(b) > tol) // Main direction: eigenvector of the larger eigenvalue
    {
        const double th = 0.5 * std::atan2(2.0 * b, a - c);
        ux = std::cos(th), uy = std::sin(th);
    }
    h_lo = h_hi = ux * (double)pos(0, 0) + uy * (double)pos(1, 0);
    v_lo = v_hi = (double)pos(2, 0);
    for (arma::uword i = 1; i < n; ++i)
    {
        const double h = ux * (double)pos(0, i) + uy * (double)pos(1, i), v = (double)pos(2, i);
        h_lo = std::min(h_lo, h), h_hi = std::max(h_hi, h), v_lo = std::min(v_lo, v), v_hi = std::max(v_hi, v);
    }
}

// A handheld UT array (generate_antenna "3GPP-UT", no grip, not edited) with the grip loss of TR 38.901 Table 7.6.14.2-2
// (grip 0 to 3) at center_freq, named "3gpp-ut-grip<grip>" (grip 0: the array unchanged); the location label of each element follows from the signs of
// its position; throws std::invalid_argument (message without the input name) for other arrays and bands without values
// Used by:
// - get_channels_tr38901.cpp (flag "grip")
quadriga_lib::arrayant<double> qd_handheld_grip(const quadriga_lib::arrayant<double> &a, arma::uword grip, double center_freq);

#endif
