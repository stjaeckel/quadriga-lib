// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_tools.hpp"
#include "qd_helpers_shared.hpp"
#include "qd_helpers_site.hpp"
#include "qd_number_format.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace
{
    // Ray counts for the verbose output, e.g. "1.25 Mio."
    static std::string MioNum(size_t number)
    {
        std::string str;
        if (number < 100000)
            str = std::to_string(number);
        else
        {
            str = qd_num::format_message(std::round(((double)number) / 1.0e4) / 100.0) + " Mio."; // 2 decimals
        }
        return str;
    }
}

// Elliptic arcs that sample the Fresnel ellipsoid of each link between Tx and Rx, which lie on its long axis, and their
// weights from the knife-edge diffraction model. Each of the n_path arcs of a link has n_seg straight segments; the
// products of the segment weights of all arcs of a link sum to 1.
//    lod     1   2   3   4   5   6   7
//    n_path  7  19  37  61   1   2   1
//    n_seg   3   3   4   5   2   2  10     (5 to 7: on the direct line, for debugging)
template <typename dtype>
static void qd_diffraction_arcs(const arma::Mat<dtype> &tx_pos, // Tx positions in [m], [n_pos, 3]
                                const arma::Mat<dtype> &rx_pos, // Rx positions in [m], [n_pos, 3]
                                double center_freq,             // Frequency in [Hz]
                                int lod,                        // Level of detail, 1 to 7
                                bool scalar_mode,               // Wavelength of sound instead of light
                                arma::Cube<dtype> &ray_x,       // Inner points of the arcs in [m], [n_pos, n_path, n_seg - 1]
                                arma::Cube<dtype> &ray_y,
                                arma::Cube<dtype> &ray_z,
                                arma::Cube<dtype> &weight)      // Segment weights, [n_pos, n_path, n_seg]
{
    // Normalized ellipsoid coordinates and weights
    arma::vec tx;     // Position along the axis of the inner points, same for all arcs, [n_seg - 1]
    arma::vec ty, tz; // Offsets from the axis, [n_path * (n_seg - 1)]
    arma::vec tw;     // Arc weights, [n_path]
    if (lod == 1)
    {
        tx = {0.25, 0.75};
        ty = {0.0, 0.6375, 0.1708, -0.4667, -0.6375, -0.1708, 0.4667,
              0.0, 0.6375, 0.1708, -0.4667, -0.6375, -0.1708, 0.4667};
        tz = {0.0, 0.1708, 0.6375, 0.4667, -0.1708, -0.6375, -0.4667,
              0.0, 0.1708, 0.6375, 0.4667, -0.1708, -0.6375, -0.4667};
        tw = {0.55, 0.075, 0.075, 0.075, 0.075, 0.075, 0.075};
    }
    else if (lod == 2)
    {
        tx = {0.25, 0.75};
        ty = {0.0, 0.7341, 0.1967, -0.5374, -0.7341, -0.1967, 0.5374, 2.1, 1.8187, 1.05, 0.0, -1.05, -1.8187, -2.1, -1.8187, -1.05, 0.0, 1.05, 1.8187,
              0.0, 0.7341, 0.1967, -0.5374, -0.7341, -0.1967, 0.5374, 2.1, 1.8187, 1.05, 0.0, -1.05, -1.8187, -2.1, -1.8187, -1.05, 0.0, 1.05, 1.8187};
        tz = {0.0, 0.1967, 0.7341, 0.5374, -0.1967, -0.7341, -0.5374, 0.0, 1.05, 1.8187, 2.1, 1.8187, 1.05, 0.0, -1.05, -1.8187, -2.1, -1.8187, -1.05,
              0.0, 0.1967, 0.7341, 0.5374, -0.1967, -0.7341, -0.5374, 0.0, 1.05, 1.8187, 2.1, 1.8187, 1.05, 0.0, -1.05, -1.8187, -2.1, -1.8187, -1.05};
        tw = {0.630004, 0.045, 0.045, 0.045, 0.045, 0.045, 0.045, 0.008333, 0.008333, 0.008333, 0.008333, 0.008333, 0.008333, 0.008333, 0.008333, 0.008333, 0.008333, 0.008333, 0.008333};
    }
    else if (lod == 3)
    {
        tx = {0.1464, 0.5, 0.8536};
        ty = {0.0, 0.316, 0.0847, -0.2314, -0.316, -0.0847, 0.2314, 0.9504, 0.8231, 0.4752, 0.0, -0.4752, -0.8231, -0.9504, -0.8231, -0.4752, 0.0, 0.4752, 0.8231, 2.0854, 1.8658, 1.4211, 0.8049, 0.0917, -0.6325, -1.2805, -1.774, -2.0536, -2.0854, -1.8658, -1.4211, -0.8049, -0.0917, 0.6325, 1.2805, 1.774, 2.0536,
              0.0, 0.4057, 0.1087, -0.297, -0.4057, -0.1087, 0.297, 1.22, 1.0566, 0.61, 0.0, -0.61, -1.0566, -1.22, -1.0566, -0.61, 0.0, 0.61, 1.0566, 2.6769, 2.3949, 1.8241, 1.0332, 0.1178, -0.8119, -1.6437, -2.2772, -2.636, -2.6769, -2.3949, -1.8241, -1.0332, -0.1178, 0.8119, 1.6437, 2.2772, 2.636,
              0.0, 0.316, 0.0847, -0.2314, -0.316, -0.0847, 0.2314, 0.9504, 0.8231, 0.4752, 0.0, -0.4752, -0.8231, -0.9504, -0.8231, -0.4752, 0.0, 0.4752, 0.8231, 2.0854, 1.8658, 1.4211, 0.8049, 0.0917, -0.6325, -1.2805, -1.774, -2.0536, -2.0854, -1.8658, -1.4211, -0.8049, -0.0917, 0.6325, 1.2805, 1.774, 2.0536};
        tz = {0.0, 0.0847, 0.316, 0.2314, -0.0847, -0.316, -0.2314, 0.0, 0.4752, 0.8231, 0.9504, 0.8231, 0.4752, 0.0, -0.4752, -0.8231, -0.9504, -0.8231, -0.4752, 0.2746, 0.9713, 1.5508, 1.9433, 2.1014, 2.0061, 1.6688, 1.1302, 0.4553, -0.2746, -0.9713, -1.5508, -1.9433, -2.1014, -2.0061, -1.6688, -1.1302, -0.4553,
              0.0, 0.1087, 0.4057, 0.297, -0.1087, -0.4057, -0.297, 0.0, 0.61, 1.0566, 1.22, 1.0566, 0.61, 0.0, -0.61, -1.0566, -1.22, -1.0566, -0.61, 0.3524, 1.2467, 1.9906, 2.4945, 2.6974, 2.575, 2.1421, 1.4507, 0.5844, -0.3524, -1.2467, -1.9906, -2.4945, -2.6974, -2.575, -2.1421, -1.4507, -0.5844,
              0.0, 0.0847, 0.316, 0.2314, -0.0847, -0.316, -0.2314, 0.0, 0.4752, 0.8231, 0.9504, 0.8231, 0.4752, 0.0, -0.4752, -0.8231, -0.9504, -0.8231, -0.4752, 0.2746, 0.9713, 1.5508, 1.9433, 2.1014, 2.0061, 1.6688, 1.1302, 0.4553, -0.2746, -0.9713, -1.5508, -1.9433, -2.1014, -2.0061, -1.6688, -1.1302, -0.4553};
        tw = {0.51001, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.010833, 0.010833, 0.010833, 0.010833, 0.010833, 0.010833, 0.010833, 0.010833, 0.010833, 0.010833, 0.010833, 0.010833, 0.003333, 0.003333, 0.003333, 0.003333, 0.003333, 0.003333, 0.003333, 0.003333, 0.003333, 0.003333, 0.003333, 0.003333, 0.003333, 0.003333, 0.003333, 0.003333, 0.003333, 0.003333};
    }
    else if (lod == 4)
    {
        tx = {0.0955, 0.3455, 0.6545, 0.9045};
        ty = {0.0, 0.2077, 0.0556, -0.152, -0.2077, -0.0556, 0.152, 0.6249, 0.5412, 0.3124, 0.0, -0.3124, -0.5412, -0.6249, -0.5412, -0.3124, 0.0, 0.3124, 0.5412, 1.279, 1.1443, 0.8715, 0.4937, 0.0563, -0.3879, -0.7853, -1.088, -1.2595, -1.279, -1.1443, -0.8715, -0.4937, -0.0563, 0.3879, 0.7853, 1.088, 1.2595, 2.5532, 2.4662, 2.2112, 1.8054, 1.2766, 0.6608, 0.0, -0.6608, -1.2766, -1.8054, -2.2112, -2.4662, -2.5532, -2.4662, -2.2112, -1.8054, -1.2766, -0.6608, 0.0, 0.6608, 1.2766, 1.8054, 2.2112, 2.4662,
              0.0, 0.3091, 0.0828, -0.2263, -0.3091, -0.0828, 0.2263, 0.93, 0.8054, 0.465, 0.0, -0.465, -0.8054, -0.93, -0.8054, -0.465, 0.0, 0.465, 0.8054, 1.9035, 1.7031, 1.2971, 0.7347, 0.0837, -0.5773, -1.1688, -1.6193, -1.8745, -1.9035, -1.7031, -1.2971, -0.7347, -0.0837, 0.5773, 1.1688, 1.6193, 1.8745, 3.8, 3.6704, 3.2908, 2.687, 1.9, 0.9835, 0.0, -0.9835, -1.9, -2.687, -3.2908, -3.6704, -3.8, -3.6704, -3.2908, -2.687, -1.9, -0.9835, 0.0, 0.9835, 1.9, 2.687, 3.2908, 3.6704,
              0.0, 0.3091, 0.0828, -0.2263, -0.3091, -0.0828, 0.2263, 0.93, 0.8054, 0.465, 0.0, -0.465, -0.8054, -0.93, -0.8054, -0.465, 0.0, 0.465, 0.8054, 1.9036, 1.7031, 1.2971, 0.7348, 0.0837, -0.5774, -1.1688, -1.6193, -1.8745, -1.9036, -1.7031, -1.2971, -0.7348, -0.0837, 0.5774, 1.1688, 1.6193, 1.8745, 3.8, 3.6705, 3.2909, 2.687, 1.9, 0.9835, 0.0, -0.9835, -1.9, -2.687, -3.2909, -3.6705, -3.8, -3.6705, -3.2909, -2.687, -1.9, -0.9835, 0.0, 0.9835, 1.9, 2.687, 3.2909, 3.6705,
              0.0, 0.2077, 0.0556, -0.152, -0.2077, -0.0556, 0.152, 0.6249, 0.5411, 0.3124, 0.0, -0.3124, -0.5411, -0.6249, -0.5411, -0.3124, 0.0, 0.3124, 0.5411, 1.279, 1.1443, 0.8715, 0.4937, 0.0563, -0.3879, -0.7853, -1.088, -1.2595, -1.279, -1.1443, -0.8715, -0.4937, -0.0563, 0.3879, 0.7853, 1.088, 1.2595, 2.5532, 2.4662, 2.2111, 1.8054, 1.2766, 0.6608, 0.0, -0.6608, -1.2766, -1.8054, -2.2111, -2.4662, -2.5532, -2.4662, -2.2111, -1.8054, -1.2766, -0.6608, 0.0, 0.6608, 1.2766, 1.8054, 2.2111, 2.4662};
        tz = {0.0, 0.0556, 0.2077, 0.152, -0.0556, -0.2077, -0.152, 0.0, 0.3124, 0.5412, 0.6249, 0.5412, 0.3124, 0.0, -0.3124, -0.5412, -0.6249, -0.5412, -0.3124, 0.1684, 0.5957, 0.9511, 1.1918, 1.2888, 1.2303, 1.0235, 0.6931, 0.2792, -0.1684, -0.5957, -0.9511, -1.1918, -1.2888, -1.2303, -1.0235, -0.6931, -0.2792, 0.0, 0.6608, 1.2766, 1.8054, 2.2112, 2.4662, 2.5532, 2.4662, 2.2112, 1.8054, 1.2766, 0.6608, 0.0, -0.6608, -1.2766, -1.8054, -2.2112, -2.4662, -2.5532, -2.4662, -2.2112, -1.8054, -1.2766, -0.6608,
              0.0, 0.0828, 0.3091, 0.2263, -0.0828, -0.3091, -0.2263, 0.0, 0.465, 0.8054, 0.93, 0.8054, 0.465, 0.0, -0.465, -0.8054, -0.93, -0.8054, -0.465, 0.2506, 0.8865, 1.4155, 1.7738, 1.9181, 1.8311, 1.5232, 1.0316, 0.4156, -0.2506, -0.8865, -1.4155, -1.7738, -1.9181, -1.8311, -1.5232, -1.0316, -0.4156, 0.0, 0.9835, 1.9, 2.687, 3.2908, 3.6704, 3.8, 3.6704, 3.2908, 2.687, 1.9, 0.9835, 0.0, -0.9835, -1.9, -2.687, -3.2908, -3.6704, -3.8, -3.6704, -3.2908, -2.687, -1.9, -0.9835,
              0.0, 0.0828, 0.3091, 0.2263, -0.0828, -0.3091, -0.2263, 0.0, 0.465, 0.8054, 0.93, 0.8054, 0.465, 0.0, -0.465, -0.8054, -0.93, -0.8054, -0.465, 0.2506, 0.8866, 1.4156, 1.7738, 1.9182, 1.8311, 1.5232, 1.0316, 0.4156, -0.2506, -0.8866, -1.4156, -1.7738, -1.9182, -1.8311, -1.5232, -1.0316, -0.4156, 0.0, 0.9835, 1.9, 2.687, 3.2909, 3.6705, 3.8, 3.6705, 3.2909, 2.687, 1.9, 0.9835, 0.0, -0.9835, -1.9, -2.687, -3.2909, -3.6705, -3.8, -3.6705, -3.2909, -2.687, -1.9, -0.9835,
              0.0, 0.0556, 0.2077, 0.152, -0.0556, -0.2077, -0.152, 0.0, 0.3124, 0.5411, 0.6249, 0.5411, 0.3124, 0.0, -0.3124, -0.5411, -0.6249, -0.5411, -0.3124, 0.1684, 0.5957, 0.9511, 1.1918, 1.2888, 1.2303, 1.0235, 0.6931, 0.2792, -0.1684, -0.5957, -0.9511, -1.1918, -1.2888, -1.2303, -1.0235, -0.6931, -0.2792, 0.0, 0.6608, 1.2766, 1.8054, 2.2111, 2.4662, 2.5532, 2.4662, 2.2111, 1.8054, 1.2766, 0.6608, 0.0, -0.6608, -1.2766, -1.8054, -2.2111, -2.4662, -2.5532, -2.4662, -2.2111, -1.8054, -1.2766, -0.6608};
        tw = {0.490012, 0.043333, 0.043333, 0.043333, 0.043333, 0.043333, 0.043333, 0.013333, 0.013333, 0.013333, 0.013333, 0.013333, 0.013333, 0.013333, 0.013333, 0.013333, 0.013333, 0.013333, 0.013333, 0.003333, 0.003333, 0.003333, 0.003333, 0.003333, 0.003333, 0.003333, 0.003333, 0.003333, 0.003333, 0.003333, 0.003333, 0.003333, 0.003333, 0.003333, 0.003333, 0.003333, 0.003333, 0.00125, 0.00125, 0.00125, 0.00125, 0.00125, 0.00125, 0.00125, 0.00125, 0.00125, 0.00125, 0.00125, 0.00125, 0.00125, 0.00125, 0.00125, 0.00125, 0.00125, 0.00125, 0.00125, 0.00125, 0.00125, 0.00125, 0.00125, 0.00125};
    }
    else // Arcs on the direct line
    {
        if (lod == 5)
            tx = {0.5}, tw = {1.0};
        else if (lod == 6)
            tx = {0.5}, tw = {0.5, 0.5};
        else // lod == 7
            tx = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9}, tw = {1.0};
        ty.zeros(tx.n_elem * tw.n_elem);
        tz.zeros(tx.n_elem * tw.n_elem);
    }

    const arma::uword n_pos = tx_pos.n_rows; // Number of links
    const arma::uword n_path = tw.n_elem;    // Number of arcs
    const arma::uword n_inner = tx.n_elem;   // Number of inner points per arc, n_seg - 1

    ray_x.set_size(n_pos, n_path, n_inner);
    ray_y.set_size(n_pos, n_path, n_inner);
    ray_z.set_size(n_pos, n_path, n_inner);
    weight.set_size(n_pos, n_path, n_inner + 1);

    // Each segment gets the same share of the arc weight
    tw = arma::pow(tw, 1.0 / double(n_inner + 1));
    qd_repeat_sequence(tw.memptr(), n_path, n_pos, n_inner + 1, weight.memptr());

    const dtype *p_ox = tx_pos.colptr(0), *p_oy = tx_pos.colptr(1), *p_oz = tx_pos.colptr(2);
    const dtype *p_dx = rx_pos.colptr(0), *p_dy = rx_pos.colptr(1), *p_dz = rx_pos.colptr(2);
    const double *p_tx = tx.memptr(), *p_ty = ty.memptr(), *p_tz = tz.memptr();
    dtype *p_rx = ray_x.memptr(), *p_ry = ray_y.memptr(), *p_rz = ray_z.memptr();

    const double lambda_div_8 = 0.125 * (scalar_mode ? qd_speed_of_sound : qd_speed_of_light) / center_freq;

#pragma omp parallel for schedule(static) if (n_pos >= 64) num_threads(qd_omp_threads())
    for (long long i = 0; i < (long long)n_pos; ++i)
    {
        // Calculate ellipsoid orientation and length of the semi-major axis
        double Ox = (double)p_ox[i], Oy = (double)p_oy[i], Oz = (double)p_oz[i];

        // Vector from O to D
        double ODx = (double)p_dx[i] - Ox,
               ODy = (double)p_dy[i] - Oy,
               ODz = (double)p_dz[i] - Oz;

        double d3d = std::sqrt(ODx * ODx + ODy * ODy + ODz * ODz);
        if (d3d > 2e-7) // Normalize
        {
            double scl = 1.0 / d3d;
            ODx *= scl, ODy *= scl, ODz *= scl;
        }
        else // Fallback
            ODx = 1.0, ODy = 0.0, ODz = 0.0;

        // Convert to geographic coordinates to obtain ellipsoid orientation
        ODz = (ODz > 1.0) ? 1.0 : (ODz < -1.0 ? -1.0 : ODz);
        double az = std::atan2(ODy, ODx);
        double el = std::asin(ODz);
        double sin_az = std::sin(az), cos_az = std::cos(az);
        double sin_el = ODz, cos_el = std::cos(el);

        // Width of the Fresnel ellipsoid (scales with distance)
        double width = std::sqrt(d3d * lambda_div_8);

        // Calculate ray coordinates
        for (arma::uword i_ray = 0; i_ray < n_path * n_inner; ++i_ray)
        {
            // Scale length and width of the ellipsoid
            double Rx = p_tx[i_ray / n_path] * d3d, Ry = p_ty[i_ray] * width, Rz = p_tz[i_ray] * width;

            // Rotate the ellipsoid
            double tmp = cos_el * Rx - sin_el * Rz;
            Rz = sin_el * Rx + cos_el * Rz, Rx = tmp;
            tmp = cos_az * Rx - sin_az * Ry;
            Ry = sin_az * Rx + cos_az * Ry, Rx = tmp;

            // Add origin, convert type and write to output
            arma::uword ij = i_ray * n_pos + i;
            p_rx[ij] = (dtype)(Rx + Ox);
            p_ry[ij] = (dtype)(Ry + Oy);
            p_rz[ij] = (dtype)(Rz + Oz);
        }
    }
}

// Ray count from which the matrix updates run in parallel; below it no thread team is started
#ifndef QD_XPR_OMP_MIN
#define QD_XPR_OMP_MIN 2048
#endif

// Left-multiplies the Jones matrices in the columns 'ind' of 'polmat' [nXPR, n_pos] by those in 'update' [nXPR, n_ind]:
// polmat[ind[i]] = update[i] * polmat[ind[i]]. nXPR = 8: {VV, HV, VH, HH}, nXPR = 2: one coefficient; interleaved
// complex. The entries of 'ind' must be unique, since the columns are updated in parallel.
template <typename dtype>
static void qd_polmat_update(arma::Mat<dtype> &polmat, const dtype *update, const arma::uword *ind, arma::uword n_ind)
{
    const arma::uword nXPR = polmat.n_rows;
    dtype *p_polmat = polmat.memptr();

#pragma omp parallel for schedule(static) if (n_ind >= QD_XPR_OMP_MIN) num_threads(qd_omp_threads())
    for (long long i = 0; i < (long long)n_ind; ++i)
    {
        const dtype *U = &update[nXPR * (arma::uword)i];
        dtype *P = &p_polmat[nXPR * ind[i]];
        if (nXPR == 2)
        {
            const dtype re = P[0], im = P[1];
            P[0] = U[0] * re - U[1] * im;
            P[1] = U[0] * im + U[1] * re;
            continue;
        }
        for (int c = 0; c < 8; c += 4) // Columns of the Jones matrix: transmitted V, H
        {
            const dtype Vr = P[c], Vi = P[c + 1], Hr = P[c + 2], Hi = P[c + 3];
            P[c] = U[0] * Vr - U[1] * Vi + U[4] * Hr - U[5] * Hi;
            P[c + 1] = U[0] * Vi + U[1] * Vr + U[4] * Hi + U[5] * Hr;
            P[c + 2] = U[2] * Vr - U[3] * Vi + U[6] * Hr - U[7] * Hi;
            P[c + 3] = U[2] * Vi + U[3] * Vr + U[6] * Hi + U[7] * Hr;
        }
    }
}

// Scales each Jones matrix in the columns of 'polmat' [nXPR, n_pos] to a largest column power of 1. A degenerate matrix
// (all powers underflow, or NaN) becomes the identity.
template <typename dtype>
static void qd_polmat_normalize(arma::Mat<dtype> &polmat)
{
    const arma::uword nXPR = polmat.n_rows, n_pos = polmat.n_cols;
    dtype *p_polmat = polmat.memptr();

#pragma omp parallel for schedule(static) if (n_pos >= QD_XPR_OMP_MIN) num_threads(qd_omp_threads())
    for (long long i = 0; i < (long long)n_pos; ++i)
    {
        dtype *P = &p_polmat[nXPR * (arma::uword)i];
        dtype A = P[0] * P[0] + P[1] * P[1], B = (dtype)0.0; // Column powers
        if (nXPR == 8)
        {
            A += P[2] * P[2] + P[3] * P[3];
            B = P[4] * P[4] + P[5] * P[5] + P[6] * P[6] + P[7] * P[7];
        }
        const dtype power = std::max(A, B);
        const bool valid = power >= std::numeric_limits<dtype>::min() && !std::isnan(A + B);
        const dtype scale = valid ? (dtype)1.0 / std::sqrt(power) : (dtype)0.0;
        for (arma::uword k = 0; k < nXPR; ++k)
            P[k] = valid ? P[k] * scale : ((k == 0 || k == 6) ? (dtype)1.0 : (dtype)0.0);
    }
}

/*!SECTION
Site-specific simulation tools
SECTION!*/

/*!MD
# calc_diffraction_gain
Calculate the diffraction gain of links in a triangle mesh

- The gain estimates how much of the Fresnel ellipsoid between Tx and Rx is blocked by the mesh. The ellipsoid is
  sampled by elliptic arcs that consist of straight segments. Each segment loses power at the faces it crosses (see the
  [material model](https://quadriga-lib.org/quadriga_lib_material_model.md)), and a weighted sum over all arcs gives the
  gain. The weights are fitted to the diffraction at a 2D edge (UTD) and applied to any 3D shape.
- With sub-meshes, an arc skips all faces of a sub-mesh whose bounding box it misses.

## Declaration:
```
void quadriga_lib::calc_diffraction_gain(
    const arma::Mat<dtype> &tx_pos,
    const arma::Mat<dtype> &rx_pos,
    const arma::Mat<dtype> &mesh,
    const arma::uvec &mtl_ind,
    const std::unordered_map<std::string, std::vector<dtype>> &mtl_prop,
    double center_freq,
    int lod = 2,
    const flag_list &flags = {},
    arma::Col<dtype> *gain = nullptr,
    arma::Mat<dtype> *polmat = nullptr,
    arma::Cube<dtype> *coord = nullptr,
    double thin_slab_threshold = 0.0,
    const arma::u32_vec &sub_mesh_ind = {},
    int use_kernel = 0,
    int gpu_id = 0);
```

## Inputs:
- **`tx_pos`**, **`rx_pos`** — Tx and Rx positions in m, one row per link; `[n_pos, 3]`
- **`mesh`** — Triangle mesh; `[n_mesh, 9]`
- **`mtl_ind`** — Material of each face, 1-based, 0 = none (the `csv_ind` output of [[obj_read]]); `[n_mesh]`
- **`mtl_prop`** — Material table (the `csv_prop` output of [[obj_read]])
- **`center_freq`** — Center frequency in Hz
- **`lod`** *(optional)* — Level of detail of the ellipsoid:<br><br>
   | `lod` | Arcs per link | Segments per arc | Use |
   | ----- | ------------- | ---------------- | --- |
   | 0     | 1             | 1                | direct line only |
   | 1     | 7             | 3                | coarse |
   | 2     | 19            | 3                | default |
   | 3     | 37            | 4                | fine |
   | 4     | 61            | 5                | finest |
   | 5, 6  | 1, 2          | 2                | tests; all arcs on the direct line |
   | 7     | 1             | 10               | direct line in 10 segments |

- **`flags`** *(optional)* — Options ([usage notes](cpp_api.html#sec-general-usage-notes)); default: none
  - `"scalar"`: scalar mode (section intro), e.g. for acoustics, with the speed of sound
  - `"fspl"`: `gain` includes the free-space loss of the direct distance (Notes)
  - `"phase"`: `polmat` includes the phase of the direct distance (Notes)
  - `"verbose"`: prints the progress per segment
- **`thin_slab_threshold`** *(optional)* — Amplitude of one round trip inside a layer (the product of its two
  reflection coefficients and its loss) at or above which the bounces inside the layer are summed in closed form; below
  it, the bounces are left out; 0: always summed
- **`sub_mesh_ind`** *(optional)* — First row of each sub-mesh, 0-based (from [[triangle_mesh_segmentation]]);
  `[n_sub]`
- **`use_kernel`** *(optional)* — Kernel of the intersections ([usage notes](cpp_api.html#sec-general-usage-notes)); 0
  selects as [[ray_triangle_intersect]]
- **`gpu_id`** *(optional)* — CUDA device

## Outputs:
- **`gain`** *(optional)* — Power gain of each link, linear: relative to free space, from 0 to 1; with `"fspl"`
  including the free-space loss; `[n_pos]`
- **`polmat`** *(optional)* — Polarization transfer matrix (section intro), normalized to a largest column power of 1,
  so that it holds only the polarization coupling and the phase; `[8, n_pos]`, or `[2, n_pos]` in scalar mode
- **`coord`** *(optional)* — Inner points of the diffraction path in m, the mean of all arcs weighted with their
  gains, without Tx and Rx; `[3, n_seg - 1, n_pos]` with `n_seg` the segments per arc

## Notes:
- **Free-space loss** (`"fspl"`) of the direct distance `d` in m, as [[qrt_read]] applies it to a path without
  reflections: in EM mode `32.45 + 20·log10(f_GHz) + 20·log10(d)` dB; in scalar mode `20·log10(d) + α(f)·d` dB, with
  the air absorption `α` of ISO 9613-1 at 20 °C, 50 % humidity and 1 atm.
- **Phase** (`"phase"`): $e^{-j 2\pi d / \lambda}$ with the wavelength of `center_freq`, the phase that
  [[get_channels_spherical]] adds from the path length. It has unit magnitude, so `polmat` stays normalized.
- **Thin layers**: the default `thin_slab_threshold` 0 differs from the 0.15 of the ray tracer [[ray_progress]].

## See also:
- [[triangle_mesh_segmentation]] (makes the sub-meshes)
MD!*/

template <typename dtype>
void quadriga_lib::calc_diffraction_gain(const arma::Mat<dtype> &tx_pos,
                                         const arma::Mat<dtype> &rx_pos,
                                         const arma::Mat<dtype> &mesh,
                                         const arma::uvec &mtl_ind,
                                         const std::unordered_map<std::string, std::vector<dtype>> &mtl_prop,
                                         double center_freq_in,
                                         int lod,
                                         const flag_list &flags,
                                         arma::Col<dtype> *gain,
                                         arma::Mat<dtype> *polmat,
                                         arma::Cube<dtype> *coord,
                                         double thin_slab_threshold,
                                         const arma::u32_vec &sub_mesh_ind,
                                         int use_kernel,
                                         int gpu_id)
{
    flags.check({"scalar", "fspl", "phase", "verbose"});
    const bool scalar_mode = flags.has("scalar"), apply_fspl = flags.has("fspl"), apply_phase = flags.has("phase");
    const bool verbose = flags.has("verbose");
    const flag_list sc_flags = scalar_mode ? flag_list("scalar") : flag_list(); // of the material functions
    const dtype center_freq = dtype(center_freq_in);
    if (tx_pos.n_elem == 0 || rx_pos.n_elem == 0)
        throw std::invalid_argument("Inputs 'tx_pos' and 'rx_pos' cannot be empty.");
    if (lod < 0 || lod > 7)
        throw std::invalid_argument("Input 'lod' must be 0-7.");

    // Check for correct number of columns
    if (tx_pos.n_cols != 3)
        throw std::invalid_argument("Input 'tx_pos' must have 3 columns containing x,y,z coordinates.");
    if (rx_pos.n_cols != 3)
        throw std::invalid_argument("Input 'rx_pos' must have 3 columns containing x,y,z coordinates.");
    if (mesh.n_cols != 9)
        throw std::invalid_argument("Input 'mesh' must have 9 columns containing x,y,z coordinates of 3 vertices.");

    const arma::uword n_pos = tx_pos.n_rows;            // Number of positions
    const arma::uword n_mesh = mesh.n_rows;           // Number of mesh elements
    const int interaction_type = scalar_mode ? 4 : 1; // Transmission only
    const arma::uword nXPR = scalar_mode ? 2 : 8;     // Number of rows in polmat (8 for EM, 2 for scalar)

    // Check for correct number of rows
    if (rx_pos.n_rows != n_pos)
        throw std::invalid_argument("Number of rows in 'tx_pos' and 'rx_pos' do not match.");
    if (mtl_ind.n_elem != n_mesh)
        throw std::invalid_argument("Length of 'mtl_ind' must match the number of mesh faces.");

    // NaN or Inf values make the intersection tests fail silently (a wrong gain instead of an error)
    if (!tx_pos.is_finite())
        throw std::invalid_argument("Input 'tx_pos' must be finite.");
    if (!rx_pos.is_finite())
        throw std::invalid_argument("Input 'rx_pos' must be finite.");
    if (!mesh.is_finite())
        throw std::invalid_argument("Input 'mesh' must be finite.");

    if (!std::isfinite(center_freq) || center_freq <= (dtype)0.0)
        throw std::invalid_argument("Input 'center_freq' must be finite and > 0.");

    // Material indices are carried as 14 bits of the signed 16-bit state words by ray_state_update.
    // Range and table validation happens inside ray_mesh_interact / ray_state_update.
    if (!mtl_ind.is_empty() && mtl_ind.max() > 16383)
        throw std::invalid_argument("Input 'mtl_ind' must not exceed 16383.");

    qd_check_alias(gain, "gain", &tx_pos, &rx_pos, &mesh);
    qd_check_alias(polmat, "polmat", &tx_pos, &rx_pos, &mesh);
    qd_check_alias_outputs(gain, "gain", polmat, "polmat");

    // Initialize XPRMAT output to unit matrices
    if (polmat)
    {
        polmat->zeros(nXPR, n_pos);
        polmat->row(0).ones(); // VV
        if (!scalar_mode)
            polmat->row(6).ones(); // HH
    }

    // Generate diffraction paths
    arma::Cube<dtype> ray_x, ray_y, ray_z, weight;
    if (lod == 0)
        weight.ones(n_pos, 1, 1);
    else
        qd_diffraction_arcs<dtype>(tx_pos, rx_pos, (double)center_freq, lod, scalar_mode, ray_x, ray_y, ray_z, weight);

    // Dimensions of the diffraction ellipsoid
    const arma::uword n_path = weight.n_cols;  // Number of diffraction arcs
    const arma::uword n_seg = weight.n_slices; // Number of segments
    const arma::uword G = n_pos * n_path;      // Global ray set

    if (verbose)
        std::cout << "Estimating diffraction gain with " << n_path << " paths * "
                  << n_seg << " segments for " << MioNum(n_pos) << " positions." << std::endl;

    // Track the state of each path: three signed-short words per ray (see ray_state_update),
    // mat = w & 0x3FFF (0 = outside), flags in bits 14 and 15. Zero-initialized = outside.
    arma::Col<short> g_prev(G, arma::fill::zeros); // previous medium + non-parallel flag
    arma::Col<short> g_cur(G, arma::fill::zeros);  // current medium + resolved flag
    arma::Col<short> g_buf(G, arma::fill::zeros);  // next-transition buffer

    // Refracted ray direction, 0-initialized falls back to geometric direction in ray_state_update
    arma::Mat<dtype> g_dir(G, 3, arma::fill::zeros);
    arma::Mat<dtype> g_normal(G, 3, arma::fill::zeros); // Entry face normals, init to 0

    // Cosine of the air-medium angle, needed for calculating the in-medium compression factor
    arma::Col<dtype> g_cosair(G, arma::fill::zeros);

    // Accumulated in-medium distance, tracked separately for the geometric and the refracted path
    arma::Col<dtype> g_acc_geo(G, arma::fill::zeros);
    arma::Col<dtype> g_acc_ref(G, arma::fill::zeros);

    // Allocate memory for continued rays start and end points
    arma::Mat<dtype> c_orig(G, 3, arma::fill::none); // Origin of continued ray
    arma::Mat<dtype> c_dest(G, 3, arma::fill::none); // Destination of continued ray
    arma::uvec c_iRAY(G, arma::fill::none);          // New ray index

    // Spine ray index
    arma::uvec c_iSPINE(G, arma::fill::none);
    arma::uword *p_iSPINE = c_iSPINE.memptr();

    // Pointer to the path weights
    dtype *p_weight = weight.memptr();

    // Pre-compute the AABB of the mesh
    const arma::Mat<dtype> aabb = quadriga_lib::triangle_mesh_aabb<dtype>(mesh, sub_mesh_ind);

    // Lambda for vector normalization
    auto NORMALIZE = [](double &x, double &y, double &z) -> double
    {
        double len = std::sqrt(x * x + y * y + z * z), s = 1.0 / len;
        x = len > 1e-6 ? x * s : 1.0, y = len > 1e-6 ? y * s : 0.0, z = len > 1e-6 ? z * s : 0.0;
        return len;
    };

    // Test if diffraction paths are blocked - segment by segment
    for (arma::uword iS = 0; iS < n_seg; ++iS)
    {
        bool first_segment = iS == 0;
        bool last_segment = iS == n_seg - 1;

        arma::uword R = 0;       // Number of tracked rays (R-set)
        arma::uvec s_iRAY;       // R to G-set mapping
        arma::Mat<dtype> s_orig; // Origin of paths for the current segment
        arma::Mat<dtype> s_dest; // Destination of paths for the current segment

        // Initialize set of tracked rays
        for (arma::uword iG = 0; iG < G; ++iG) // Iterate through all rays in global G-set
        {
            arma::uword iPos = iG % n_pos;      // Position index in repmat(*tx_pos, n_path, 1) layout
            arma::uword iD = iS * G + iG;       // Current destination index
            arma::uword iO = (iS - 1) * G + iG; // Current origin index
            arma::uword iP = (iS - 2) * G + iG; // Previous origin index

            double power = first_segment ? 1.0 : (dtype)p_weight[iO]; // Ray power from previous segment
            if (power > 1e-20)
            {
                // Previous ray origin
                double Px = (iS > 1) ? (double)ray_x[iP] : (double)tx_pos.at(iPos, 0);
                double Py = (iS > 1) ? (double)ray_y[iP] : (double)tx_pos.at(iPos, 1);
                double Pz = (iS > 1) ? (double)ray_z[iP] : (double)tx_pos.at(iPos, 2);

                // Current ray origin
                double Ox = first_segment ? Px : (double)ray_x[iO];
                double Oy = first_segment ? Py : (double)ray_y[iO];
                double Oz = first_segment ? Pz : (double)ray_z[iO];

                // Current ray destination
                double Dx = last_segment ? (double)rx_pos.at(iPos, 0) : (double)ray_x[iD];
                double Dy = last_segment ? (double)rx_pos.at(iPos, 1) : (double)ray_y[iD];
                double Dz = last_segment ? (double)rx_pos.at(iPos, 2) : (double)ray_z[iD];

                if (!first_segment) // Initialize XPR
                {
                    double Ux = Ox - Px, Uy = Oy - Py, Uz = Oz - Pz; // Previous geometric direction
                    if (NORMALIZE(Ux, Uy, Uz) <= 1e-6)
                        continue; // Co-located orig and dest, drop ray

                    double Vx = Dx - Ox, Vy = Dy - Oy, Vz = Dz - Oz; // Current geometric direction
                    if (NORMALIZE(Vx, Vy, Vz) <= 1e-6)
                        continue; // Co-located orig and dest, drop ray

                    // Rotate the carried refracted direction by the compressed arc bend (inside rays only)
                    short mtl_cur = g_cur[iG] & (short)0x3FFF;
                    if (mtl_cur)
                    {
                        double Ax, Ay, Az;
                        qd_crossp(Ux, Uy, Uz, Vx, Vy, Vz, &Ax, &Ay, &Az);
                        double axis_len = NORMALIZE(Ax, Ay, Az);
                        double dot = Ux * Vx + Uy * Vy + Uz * Vz;
                        dot = dot > 1.0 ? 1.0 : (dot < -1.0 ? -1.0 : dot);
                        double alpha = std::acos(dot);           // air-referenced bend
                        if (axis_len > 1.0e-6 && alpha > 1.0e-6) // co-linear gate
                        {
                            double n = (double)qd_refractive_index<dtype>(mtl_prop, (arma::uword)mtl_cur, center_freq, sc_flags);
                            double c = (double)g_cosair[iG]; // cos(theta_air) at entry
                            double s2 = 1.0 - (1.0 - c * c) / (n * n);
                            double C = (s2 > 1.0e-12) ? c / (n * std::sqrt(s2)) : 0.0; // s2<=0 => exit-side TIR
                            double rx, ry, rz;
                            qd_rotate_around_axis((double)g_dir.at(iG, 0), (double)g_dir.at(iG, 1), (double)g_dir.at(iG, 2),
                                                  Ax, Ay, Az, C * (double)alpha, &rx, &ry, &rz);
                            g_dir.at(iG, 0) = (dtype)rx, g_dir.at(iG, 1) = (dtype)ry, g_dir.at(iG, 2) = (dtype)rz;
                        }
                    }
                }

                // Move the origin and dest by 1 ULP along the OD axis to avoid missing a face
                double ODx = Dx - Ox, ODy = Dy - Oy, ODz = Dz - Oz;
                double odScale = std::max({std::abs(ODx), std::abs(ODy), std::abs(ODz), 1e-30}); // direction normalizer

                double posScale = std::max({std::abs(Ox), std::abs(Oy), std::abs(Oz), 1.0}); // Scale relative to O
                double offset = 1.0 * posScale * 1.1920929e-7 / odScale;                     // 1 float ULP along OD
                Ox -= offset * ODx, Oy -= offset * ODy, Oz -= offset * ODz;                  // Shift O back

                posScale = std::max({std::abs(Dx), std::abs(Dy), std::abs(Dz), 1.0}); // Scale relative to D
                offset = 1.0 * posScale * 1.1920929e-7 / odScale;                     // 1 float ULP along OD
                Dx += offset * ODx, Dy += offset * ODy, Dz += offset * ODz;           // Shift D forward

                arma::uword iR = R++;
                c_orig.at(iR, 0) = (dtype)Ox, c_orig.at(iR, 1) = (dtype)Oy, c_orig.at(iR, 2) = (dtype)Oz;
                c_dest.at(iR, 0) = (dtype)Dx, c_dest.at(iR, 1) = (dtype)Dy, c_dest.at(iR, 2) = (dtype)Dz;
                c_iRAY.at(iR) = iG;
            }
            else // Clear current segment power
                p_weight[iD] = (dtype)0.0;
        }

        // Compacted R-set
        s_orig = arma::resize(c_orig, R, 3);
        s_dest = arma::resize(c_dest, R, 3);
        s_iRAY = arma::resize(c_iRAY, R, 1);

        // Trace the rays of the current segment. Find where they are blocked by objects.
        // Calculate losses caused by materials until destination point is reached.

        arma::uword iT = 0; // Iteration counter
        while (R > 0)       // Run until there is no ray left to trace
        {
            // A straight segment crosses each face at most once, so n_mesh traces suffice in exact arithmetic. More
            // means that a relaunch did not get past the face it left (geometry not resolvable in this precision).
            if (iT == n_mesh + 2)
            {
                arma::uword i_pos = n_pos; // First affected position
                for (arma::uword iR = 0; iR < R; ++iR)
                    i_pos = std::min(i_pos, s_iRAY[iR] % n_pos);
                throw std::runtime_error("Entry " + std::to_string(i_pos) + ": tracing segment " + std::to_string(iS + 1) +
                                         " of " + std::to_string(n_seg) + " of the diffraction path did not end within " +
                                         std::to_string(iT) + " traces (number of mesh faces + 2).");
            }

            if (verbose) // Progress output
                std::cout << "  Seg. " << iS << "." << iT << " : " << MioNum(R) << " rays" << std::flush;

            // Calculate interaction points of rays and 3D mesh
            arma::Col<unsigned> n_interact, fbs_ind, sbs_ind;
            quadriga_lib::ray_triangle_intersect<dtype>(s_orig, s_dest, mesh, nullptr, nullptr,
                                                        &n_interact, &fbs_ind, &sbs_ind,
                                                        sub_mesh_ind, aabb, use_kernel, gpu_id);

            unsigned *p_no_interact = n_interact.memptr();
            unsigned *p_fbs_ind = fbs_ind.memptr();
            unsigned *p_sbs_ind = sbs_ind.memptr();

            // Declare outputs of ray_mesh_interact
            arma::Mat<dtype> fbsN, sbsN;   // FBS and SBS
            arma::Mat<dtype> origN;        // New origin after transmission, [R,3]
            arma::Mat<dtype> dirN;         // Refracted path direction after mesh interaction, [R,3]
            arma::Col<dtype> gainN;        // Path gain, [R]
            arma::Mat<dtype> polmatN;      // Polarization transfer matrix, [nXPR, R]
            arma::Col<dtype> fbs_angle;    // Incidence angle at FBS, [R]
            arma::Mat<dtype> normal_vec;   // FBS/SBS normals [Nx_F Ny_F Nz_F Nx_S Ny_S Nz_S], [R,6]
            std::vector<uint8_t> hit_type; // Interaction type code from ray_mesh_interact, [R]

            // Calculate the interface interactions; no compaction
            quadriga_lib::ray_mesh_interact<dtype>(interaction_type, center_freq, &s_orig, &s_dest, &mesh, &mtl_ind, &mtl_prop,
                                                   &fbs_ind, &sbs_ind, {}, nullptr, nullptr, &origN, nullptr, &fbsN,
                                                   &sbsN, &gainN, &polmatN, nullptr, nullptr, &fbs_angle,
                                                   nullptr, nullptr, &normal_vec, &hit_type, &dirN);

            // Declare outputs of ray_state_update
            arma::Col<short> prev_out, cur_out, buf_out; // State words
            arma::Col<dtype> acc_geo_out, acc_ref_out;   // Accumulated distance

            // Update ray state
            {
                // Declare current state words (to be read from G-set)
                arma::Col<short> prev_in(R, arma::fill::none), cur_in(R, arma::fill::none), buf_in(R, arma::fill::none);
                arma::Col<short> mtl_fbs(R, arma::fill::none);   // FBS face material, 1-based
                arma::Col<short> mtl_sbs(R, arma::fill::none);   // SBS face material, 1-based
                arma::Mat<dtype> dir_in(R, 3, arma::fill::none); // Physical ray direction
                arma::Col<dtype> acc_geo_in(R, arma::fill::none); // Accumulated geometric distance
                arma::Col<dtype> acc_ref_in(R, arma::fill::none); // Accumulated refracted distance

                short *p_prev_in = prev_in.memptr();
                short *p_cur_in = cur_in.memptr();
                short *p_buf_in = buf_in.memptr();
                short *p_mtl_fbs = mtl_fbs.memptr();
                short *p_mtl_sbs = mtl_sbs.memptr();
                dtype *p_dir_in = dir_in.memptr();
                dtype *p_acc_geo_in = acc_geo_in.memptr();
                dtype *p_acc_ref_in = acc_ref_in.memptr();

                for (arma::uword iR = 0; iR < R; ++iR) // R-set
                {
                    arma::uword iG = s_iRAY[iR];                                              // Corresponding index in G-set
                    p_prev_in[iR] = g_prev[iG];                                               // Previous material
                    p_cur_in[iR] = g_cur[iG];                                                 // Current material
                    p_buf_in[iR] = g_buf[iG];                                                 // Buffer material
                    p_mtl_fbs[iR] = p_fbs_ind[iR] ? (short)mtl_ind.at(p_fbs_ind[iR] - 1) : 0; // FBS material
                    p_mtl_sbs[iR] = p_sbs_ind[iR] ? (short)mtl_ind.at(p_sbs_ind[iR] - 1) : 0; // SBS material
                    p_dir_in[iR] = g_dir.at(iG, 0);                                           // Refracted direction (x)
                    p_dir_in[iR + R] = g_dir.at(iG, 1);                                       // Refracted direction (y)
                    p_dir_in[iR + 2 * R] = g_dir.at(iG, 2);                                   // Refracted direction (z)
                    p_acc_ref_in[iR] = g_acc_ref[iG];                                         // Refracted distance
                    p_acc_geo_in[iR] = g_acc_geo[iG];                                         // Geometric distance

                    if (n_interact[iR] == 0) // Overwrite zero-hit normal vectors with the buffered ones
                        normal_vec(iR, 0) = g_normal(iG, 0), normal_vec(iR, 1) = g_normal(iG, 1), normal_vec(iR, 2) = g_normal(iG, 2);
                }

                quadriga_lib::ray_state_update<dtype>(interaction_type, center_freq,
                                                      &s_orig, &s_dest, &fbsN, &sbsN, &n_interact,  // RT geometry
                                                      &fbs_angle, &normal_vec,                      // Incidence angle, normal vector
                                                      &hit_type,                                    // Hit type code
                                                      &mtl_prop, &mtl_fbs, &mtl_sbs,                // FBS/SBS materials
                                                      &prev_in, &cur_in, &buf_in,                   // Previous state, reduced-set
                                                      &dir_in, &acc_geo_in, &acc_ref_in,            // path_dir_prev, acc_dist in
                                                      &prev_out, &cur_out, &buf_out,                // Next state words
                                                      &gainN, &polmatN,                             // gain, polmat of transition
                                                      &dirN, &acc_geo_out, &acc_ref_out,            // path_dirN, acc_dist out
                                                      nullptr,                                      // resolved_typeN
                                                      nullptr,                                      // No compaction n_rayN == n_ray
                                                      thin_slab_threshold);
            }

            dtype *p_gainN = gainN.memptr();
            dtype *p_xprmatN = polmatN.memptr();
            const uint8_t *p_hit_type = hit_type.data();

            // Update path weights, taking material effects into account
            arma::uword n_continue = 0, n_spine = 0;
            for (arma::uword iR = 0; iR < R; ++iR) // R-set
            {
                arma::uword iG = s_iRAY[iR];  // Index in G-set
                arma::uword iD = iS * G + iG; // Current destination index

                unsigned nH = p_no_interact[iR];        // Number of mesh-hits between "orig" and "dest"
                int typeH = int(p_hit_type[iR] & 0x1F); // geometry bits only, drop TIR (bit 5)
                short old_cur = g_cur[iG] & (short)0x3FFF;
                short new_cur = cur_out[iR] & (short)0x3FFF;
                bool ray_continues = nH > 2 || (nH == 2 && (typeH == 1 || typeH == 3));

                // Update segment weight with resolved gain
                dtype seg_weight = p_weight[iD] * p_gainN[iR];

                // Account for in-medium gain if the last segment ends inside an object
                // Note: the in-medium gain for intermediate segments is resolved by ray_state_update
                if (last_segment && !ray_continues)
                    seg_weight *= new_cur ? qd_medium_gain<dtype>(mtl_prop, (arma::uword)new_cur, acc_ref_out[iR], center_freq, sc_flags) : dtype(1);

                // Capture cos(theta_air)
                if (old_cur == 0 && new_cur != 0)                     // air -> medium: capture cos(theta_air)
                    g_cosair[iG] = std::abs(std::sin(fbs_angle[iR])); // = |cos(theta+pi/2)| = |OF·N|, matches ray_state_update
                else if (new_cur == 0)                                // exited to air: clear
                    g_cosair[iG] = (dtype)0;

                // Store entry face normal
                {
                    arma::uword o = ((typeH == 5 || typeH == 23 || typeH == 29) && nH != 0) ? 3 : 0;
                    g_normal(iG, 0) = normal_vec(iR, o);
                    g_normal(iG, 1) = normal_vec(iR, o + 1);
                    g_normal(iG, 2) = normal_vec(iR, o + 2);
                }

                // polmatN is [nXPR, R], indexed by the R-set. iG < n_pos selects the spine arc (iP == 0) and equals
                // the target position. Compact those columns to the front of polmatN and record their positions;
                // off-spine arcs carry no polarization state and are dropped.
                if (iG < n_pos) // spine ray: iG is the position index
                {
                    if (n_spine != iR) // move column iR down to slot nS (nS <= iR, never clobbers)
                        std::memcpy(&p_xprmatN[nXPR * n_spine], &p_xprmatN[nXPR * iR], nXPR * sizeof(dtype));
                    p_iSPINE[n_spine] = iG;
                    ++n_spine;
                }

                // Update R-set state words based on outputs of ray_state_update
                g_prev[iG] = prev_out[iR];
                g_cur[iG] = cur_out[iR];
                g_buf[iG] = buf_out[iR];
                g_acc_geo[iG] = acc_geo_out[iR];
                g_acc_ref[iG] = acc_ref_out[iR];
                g_dir.row(iG) = dirN.row(iR);
                if (new_cur == 0) // outside: clear stale direction
                    g_dir.row(iG).zeros();

                // Write updated segment weight back to G-set
                p_weight[iD] = seg_weight;

                // Relaunch when more events remain on this segment
                if (ray_continues && seg_weight > (dtype)1.0e-20)
                {
                    arma::uword iC = n_continue++;
                    c_orig.at(iC, 0) = origN.at(iR, 0), c_orig.at(iC, 1) = origN.at(iR, 1), c_orig.at(iC, 2) = origN.at(iR, 2);
                    c_dest.at(iC, 0) = s_dest.at(iR, 0), c_dest.at(iC, 1) = s_dest.at(iR, 1), c_dest.at(iC, 2) = s_dest.at(iR, 2);
                    c_iRAY.at(iC) = iG;
                }
            }

            // Left-multiply the compacted spine transitions into polmat. The indices are unique: s_iRAY starts as an
            // ascending subset of the G-set and each relaunch keeps a subset in the same order, so p_iSPINE ascends.
            if (polmat)
                qd_polmat_update(*polmat, p_xprmatN, p_iSPINE, n_spine);

            // Add multi-hits to a new launch config
            if (n_continue > 0)
            {
                s_orig = arma::resize(c_orig, n_continue, 3);
                s_dest = arma::resize(c_dest, n_continue, 3);
                s_iRAY = arma::resize(c_iRAY, n_continue, 1);
            }
            R = n_continue;
            ++iT;

            if (verbose) // Progress output
                std::cout << " (" << MioNum(n_continue) << " continued)" << std::endl;
        }
    }

    // Size the output containers
    if (gain)
        gain->set_size(n_pos);
    if (coord)
        coord->set_size(3, n_seg - 1, n_pos);

    // Write output data
    dtype *p_ray_x = ray_x.memptr(), *p_ray_y = ray_y.memptr(), *p_ray_z = ray_z.memptr();
    dtype *p_gain = gain ? gain->memptr() : nullptr;
    dtype *p_coord = coord ? coord->memptr() : nullptr;

    // Compute gain and coordinates
    for (arma::uword iR = 0; iR < n_pos; ++iR)
    {
        dtype scl = (dtype)0.0;
        dtype path_gain[61]; // lod 4 has the most arcs (61)

        for (arma::uword iP = 0; iP < n_path; ++iP)
        {
            dtype w = (dtype)1.0;
            arma::uword iG = iP * n_pos + iR;

            for (arma::uword iS = 0; iS < n_seg; ++iS)
                w *= p_weight[iS * G + iG];
            path_gain[iP] = w;
            scl += w;
        }

        if (p_gain)
            p_gain[iR] = scl;

        if (p_coord)
        {
            scl = (scl <= 1e-6) ? dtype(1) : (dtype)1.0 / scl;
            for (arma::uword iS = 0; iS < n_seg - 1; ++iS)
            {
                dtype x = (dtype)0.0, y = (dtype)0.0, z = (dtype)0.0;
                for (arma::uword iP = 0; iP < n_path; ++iP)
                {
                    arma::uword iG = iS * n_pos * n_path + iP * n_pos + iR;
                    x += p_ray_x[iG] * path_gain[iP];
                    y += p_ray_y[iG] * path_gain[iP];
                    z += p_ray_z[iG] * path_gain[iP];
                }
                x *= scl, y *= scl, z *= scl;
                *p_coord++ = x;
                *p_coord++ = y;
                *p_coord++ = z;
            }
        }
    }

    // Finalize XPRMAT: normalize (remove gain)
    if (polmat)
        qd_polmat_normalize(*polmat);

    // Optionally fold the geometric spreading loss into 'gain' and the propagation phase into 'polmat'.
    // Both use the direct TX-RX distance, which is the 'path_length' that qrt_read and
    // get_channels_spherical see for a transmission-only path (the spine ray is a straight line).
    if ((apply_fspl && p_gain) || (apply_phase && polmat))
    {
        const double freq = (double)center_freq;

        // Path-loss reference at 1 m and air absorption, shared with the QRT reader
        const double gain_at_1m = qd_gain_at_1m(freq, scalar_mode);

        // Air absorption (ISO 9613-1) in scalar mode
        const double alpha_dB_per_m = scalar_mode ? qd_iso9613_alpha(freq) : 0.0;

        // Wave speed of the medium: light (EM) or sound (scalar mode)
        const double wave_speed = scalar_mode ? qd_speed_of_sound : qd_speed_of_light;
        const double wave_number = 6.283185307179586 * freq / wave_speed;
        const double wavelength = wave_speed / freq;

        dtype *p_xprmat = polmat ? polmat->memptr() : nullptr;

        for (arma::uword iR = 0; iR < n_pos; ++iR)
        {
            double dist = qd_calc_length((double)tx_pos.at(iR, 0), (double)tx_pos.at(iR, 1), (double)tx_pos.at(iR, 2),
                                         (double)rx_pos.at(iR, 0), (double)rx_pos.at(iR, 1), (double)rx_pos.at(iR, 2));

            if (dist < 1.0e-9) // Co-located TX and RX, path loss and phase are undefined
                continue;

            if (apply_fspl && p_gain)
            {
                double gainPL = gain_at_1m - 20.0 * std::log10(dist) - alpha_dB_per_m * dist;
                p_gain[iR] *= (dtype)std::pow(10.0, 0.1 * gainPL);
            }

            if (apply_phase && p_xprmat)
            {
                // exp(-j*k*d); wrap the distance to one wavelength first to keep the argument small
                double phase = -wave_number * std::fmod(dist, wavelength);
                double cp = std::cos(phase), sp = std::sin(phase);

                dtype *col = &p_xprmat[iR * nXPR];
                for (arma::uword k = 0; k < nXPR; k += 2) // Interleaved complex pairs
                {
                    double re = (double)col[k], im = (double)col[k + 1];
                    col[k] = (dtype)(re * cp - im * sp);
                    col[k + 1] = (dtype)(re * sp + im * cp);
                }
            }
        }

    }
}

template void quadriga_lib::calc_diffraction_gain(const arma::Mat<float> &tx_pos, const arma::Mat<float> &rx_pos,
                                                  const arma::Mat<float> &mesh, const arma::uvec &mtl_ind,
                                                  const std::unordered_map<std::string, std::vector<float>> &mtl_prop,
                                                  double center_freq, int lod, const flag_list &flags,
                                                  arma::Col<float> *gain, arma::Mat<float> *polmat, arma::Cube<float> *coord,
                                                  double thin_slab_threshold, const arma::u32_vec &sub_mesh_ind, int use_kernel, int gpu_id);

template void quadriga_lib::calc_diffraction_gain(const arma::Mat<double> &tx_pos, const arma::Mat<double> &rx_pos,
                                                  const arma::Mat<double> &mesh, const arma::uvec &mtl_ind,
                                                  const std::unordered_map<std::string, std::vector<double>> &mtl_prop,
                                                  double center_freq, int lod, const flag_list &flags,
                                                  arma::Col<double> *gain, arma::Mat<double> *polmat, arma::Cube<double> *coord,
                                                  double thin_slab_threshold, const arma::u32_vec &sub_mesh_ind, int use_kernel, int gpu_id);
