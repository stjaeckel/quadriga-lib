// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Antenna array rotations in the test cases, with the Euler angles (bank, tilt, heading) in rad.
// qd_rotate rotates one element (0-based) or, with element = -1, all elements, by rotate_pattern;
// qd_rotate_multi does the same for a multi-frequency vector by rotate_pattern.
// qd_beamwidth and qd_directivity return the results of calc_beamwidth and calc_directivity for one
// element (0-based) as scalars; qd_beamwidth computes only the outputs that are not nullptr.

#ifndef QD_TEST_ARRAYANT_HPP
#define QD_TEST_ARRAYANT_HPP

#include "quadriga_lib.hpp"

// Flags equal to the former usage codes of rotate_pattern: 0 = {}, 1 = pattern, 2 = pol, 3 = nogrid, 4 = pattern + nogrid
static inline std::vector<std::string> qd_rot_flags(unsigned usage)
{
    if (usage == 1) return {"pattern"};
    if (usage == 2) return {"pol"};
    if (usage == 3) return {"nogrid"};
    if (usage == 4) return {"pattern", "nogrid"};
    return {};
}

template <typename dtype>
static inline void qd_rotate(quadriga_lib::arrayant<dtype> &ant, double bank, double tilt = 0.0, double heading = 0.0,
                             unsigned usage = 0, unsigned element = unsigned(-1))
{
    const arma::Col<dtype> orientation = {dtype(bank), dtype(tilt), dtype(heading)};
    const arma::uvec i_element = element == unsigned(-1) ? arma::uvec() : arma::uvec{element};
    quadriga_lib::rotate_pattern(ant, orientation, qd_rot_flags(usage), i_element);
}

template <typename dtype>
static inline void qd_rotate_multi(std::vector<quadriga_lib::arrayant<dtype>> &vec, double bank, double tilt,
                                   double heading, unsigned usage = 0, const arma::uvec &i_element = {})
{
    const arma::Col<dtype> orientation = {dtype(bank), dtype(tilt), dtype(heading)};
    quadriga_lib::rotate_pattern(vec, orientation, qd_rot_flags(usage), i_element);
}

template <typename T> // Keeps the output pointers out of the template argument deduction (nullptr arguments)
struct qd_test_type
{
    using type = T;
};

template <typename dtype>
static inline void qd_beamwidth(const quadriga_lib::arrayant<dtype> &ant, arma::uword element, double threshold_dB,
                                typename qd_test_type<dtype>::type *beamwidth_az = nullptr,
                                typename qd_test_type<dtype>::type *beamwidth_el = nullptr,
                                typename qd_test_type<dtype>::type *az_point_ang = nullptr,
                                typename qd_test_type<dtype>::type *el_point_ang = nullptr)
{
    const arma::uvec i_element = {element};
    dtype *out[] = {beamwidth_az, beamwidth_el, az_point_ang, el_point_ang};
    const arma::Mat<dtype> res = quadriga_lib::calc_beamwidth(ant, i_element, threshold_dB); // [1, 4]
    for (int k = 0; k < 4; ++k)
        if (out[k] != nullptr)
            *out[k] = res(0, k);
}

template <typename dtype>
static inline dtype qd_directivity(const quadriga_lib::arrayant<dtype> &ant, arma::uword element)
{
    const arma::uvec i_element = {element};
    arma::Col<dtype> directivity_dBi;
    directivity_dBi = quadriga_lib::calc_directivity(ant, i_element);
    return directivity_dBi[0];
}

#endif
