// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_arrayant.hpp"
#include "quadriga_lib_generic_functions.hpp"

#if BUILD_WITH_AVX2
#include "quadriga_lib_avx2_functions.hpp"
#endif

#include <complex>
#include <stdexcept>
#include <string>

// Range and order of an angle grid in one pass; stops at the first value out of range
template <typename dtype>
static inline void qd_grid_range_order(const arma::Col<dtype> &grid, dtype max_abs, bool &in_range, bool &ascending)
{
    const dtype *p = grid.memptr();
    in_range = true, ascending = true;
    for (arma::uword i = 0; i < grid.n_elem; ++i)
    {
        if (!(p[i] >= -max_abs && p[i] <= max_abs))
        {
            in_range = false;
            return;
        }
        if (i != 0 && p[i] <= p[i - 1])
            ascending = false;
    }
}

// Full check of an arrayant without writing to it
template <typename dtype>
std::string qd_arrayant_check(const quadriga_lib::arrayant<dtype> &ant)
{
    const auto &e_theta = ant.e_theta, &e_phi = ant.e_phi;
    const auto &azimuth_grid = ant.azimuth_grid, &elevation_grid = ant.elevation_grid;
    const auto &element_pos = ant.element_pos;
    const auto &port_weights = ant.port_weights;

    if (e_theta.n_elem == 0ULL || e_phi.n_elem == 0ULL || azimuth_grid.n_elem == 0ULL || elevation_grid.n_elem == 0ULL)
        return std::string("Missing data for any of: 'e_theta', 'e_phi', 'azimuth_grid', 'elevation_grid'.");

    arma::uword n_elevation = e_theta.n_rows;
    arma::uword n_azimuth = e_theta.n_cols;
    arma::uword n_elements = e_theta.n_slices;

    if (e_phi.n_rows != n_elevation || e_phi.n_cols != n_azimuth || e_phi.n_slices != n_elements)
        return std::string("Sizes of 'e_theta' and 'e_phi' do not match.");

    if (azimuth_grid.n_elem != n_azimuth)
        return std::string("Number of elements in 'azimuth_grid' does not match number of columns in pattern data.");

    if (elevation_grid.n_elem != n_elevation)
        return std::string("Number of elements in 'elevation_grid' does not match number of rows in pattern data.");

    bool az_in_range, az_ascending, el_in_range, el_ascending;
    qd_grid_range_order(azimuth_grid, dtype(3.1415930), az_in_range, az_ascending);
    qd_grid_range_order(elevation_grid, dtype(1.5707965), el_in_range, el_ascending);

    if (!az_in_range)
        return std::string("Values of 'azimuth_grid' must be between -pi and pi (equivalent to -180 to 180 degree).");

    if (!el_in_range)
        return std::string("Values of 'elevation_grid' must be between -pi/2 and pi/2 (equivalent to -90 to 90 degree).");

    if (!az_ascending)
        return std::string("Values of 'azimuth_grid' must be sorted in strictly ascending order.");

    if (!el_ascending)
        return std::string("Values of 'elevation_grid' must be sorted in strictly ascending order.");

    if (!element_pos.empty() && (element_pos.n_rows != 3 || element_pos.n_cols != n_elements))
        return std::string("Size of 'element_pos' must be either empty or match [3, n_elements].");

    if (!port_weights.empty() && port_weights.n_rows != n_elements)
        return std::string("'port_weights' must have one row per element.");

    // A stored center_freq only sets the phase between the elements: 0 and NaN mean no phase
    if (ant.center_freq < dtype(0.0) || std::isinf(ant.center_freq))
        return std::string("Value of 'center_freq' must be finite and >= 0, or NaN.");

    return std::string("");
}

template std::string qd_arrayant_check(const quadriga_lib::arrayant<float> &);
template std::string qd_arrayant_check(const quadriga_lib::arrayant<double> &);

// Declared in qd_helpers_arrayant.hpp
template <typename dtype>
void qd_interpolate_pattern_dispatch(const quadriga_lib::arrayant<dtype> &ant,
                                      const arma::Mat<dtype> &azimuth, const arma::Mat<dtype> &elevation,
                                      const arma::uvec &i_element, const arma::Cube<dtype> &orientation,
                                      const arma::Mat<dtype> &element_pos,
                                      arma::Mat<std::complex<dtype>> &V, arma::Mat<std::complex<dtype>> &H,
                                      arma::Mat<dtype> *dist, arma::Mat<dtype> *azimuth_loc, arma::Mat<dtype> *elevation_loc,
                                      arma::Mat<dtype> *gamma, int kernel)
{
    const arma::uword n_out = i_element.n_elem, n_ang = azimuth.n_cols;

    if (n_out == 0)
        throw std::invalid_argument("Input 'i_element' cannot be empty.");
    if (arma::any(i_element >= ant.e_theta.n_slices))
        throw std::invalid_argument("Input 'i_element' contains an index that is out of range.");
    if (orientation.n_elem == 0 || element_pos.n_elem == 0)
        throw std::invalid_argument("Inputs 'orientation' and 'element_pos' cannot be empty.");
    qd_check_interpolation_inputs(azimuth, elevation, orientation, element_pos, n_out);
    if (V.n_rows != n_out || V.n_cols != n_ang || H.n_rows != n_out || H.n_cols != n_ang)
        throw std::invalid_argument("Outputs must have size [n_out, n_ang].");
    for (const arma::Mat<dtype> *out : {dist, azimuth_loc, elevation_loc, gamma})
        if (out != nullptr && (out->n_rows != n_out || out->n_cols != n_ang))
            throw std::invalid_argument("Outputs must have size [n_out, n_ang].");
    if (kernel != 1 && kernel != 2)
        throw std::invalid_argument("Kernel must be 1 (GENERIC) or 2 (AVX2).");
    if (kernel == 2)
        qd_interpolate_pattern_kernel(2, ant.e_theta.n_elem);

    if (n_ang == 0)
        return;

    // Transposed rotation matrices, 9 values per orientation column and slice
    const arma::uword n_rot = orientation.n_cols * orientation.n_slices;
    arma::Col<dtype> rotation(9 * n_rot, arma::fill::none);
    qd_rotation_matrix(orientation.memptr(), rotation.memptr(), n_rot, true);

    dtype *p_dist = dist == nullptr ? nullptr : dist->memptr();
    dtype *p_azimuth_loc = azimuth_loc == nullptr ? nullptr : azimuth_loc->memptr();
    dtype *p_elevation_loc = elevation_loc == nullptr ? nullptr : elevation_loc->memptr();
    dtype *p_gamma = gamma == nullptr ? nullptr : gamma->memptr();

    dtype *p_V = (dtype *)V.memptr(), *p_H = (dtype *)H.memptr(); // Interleaved real and imaginary parts

    if (kernel == 2)
    {
#if BUILD_WITH_AVX2
        qd_interpolate_pattern_AVX2<dtype>((const dtype *)ant.e_theta.memptr(), (const dtype *)ant.e_phi.memptr(),
                                            ant.e_theta.n_rows, ant.e_theta.n_cols,
                                            ant.azimuth_grid.memptr(), ant.elevation_grid.memptr(),
                                            azimuth.memptr(), elevation.memptr(), azimuth.n_rows, n_ang,
                                            rotation.memptr(), orientation.n_cols, orientation.n_slices,
                                            element_pos.memptr(), i_element.memptr(), n_out,
                                            p_V, p_H,
                                            p_dist, p_azimuth_loc, p_elevation_loc, p_gamma);
#endif
    }
    else
        qd_interpolate_pattern_GENERIC<dtype>((const dtype *)ant.e_theta.memptr(), (const dtype *)ant.e_phi.memptr(),
                                               ant.e_theta.n_rows, ant.e_theta.n_cols,
                                               ant.azimuth_grid.memptr(), ant.elevation_grid.memptr(),
                                               azimuth.memptr(), elevation.memptr(), azimuth.n_rows, n_ang,
                                               rotation.memptr(), orientation.n_cols, orientation.n_slices,
                                               element_pos.memptr(), i_element.memptr(), n_out,
                                               p_V, p_H,
                                               p_dist, p_azimuth_loc, p_elevation_loc, p_gamma);
}

template void qd_interpolate_pattern_dispatch(const quadriga_lib::arrayant<float> &ant,
                                               const arma::Mat<float> &azimuth, const arma::Mat<float> &elevation,
                                               const arma::uvec &i_element, const arma::Cube<float> &orientation,
                                               const arma::Mat<float> &element_pos,
                                               arma::Mat<std::complex<float>> &V, arma::Mat<std::complex<float>> &H,
                                               arma::Mat<float> *dist, arma::Mat<float> *azimuth_loc, arma::Mat<float> *elevation_loc,
                                               arma::Mat<float> *gamma, int kernel);

template void qd_interpolate_pattern_dispatch(const quadriga_lib::arrayant<double> &ant,
                                               const arma::Mat<double> &azimuth, const arma::Mat<double> &elevation,
                                               const arma::uvec &i_element, const arma::Cube<double> &orientation,
                                               const arma::Mat<double> &element_pos,
                                               arma::Mat<std::complex<double>> &V, arma::Mat<std::complex<double>> &H,
                                               arma::Mat<double> *dist, arma::Mat<double> *azimuth_loc, arma::Mat<double> *elevation_loc,
                                               arma::Mat<double> *gamma, int kernel);
