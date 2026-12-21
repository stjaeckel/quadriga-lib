// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Helpers shared by the sources of the channel sections: matrix products of the channel generators, the
// combination of antenna patterns into coefficients, the spherical-wave geometry, the port weights, the batch
// ("_vec") checks and snapshot loop, and the type ID of values in std::any

#ifndef qd_helpers_channel_hpp
#define qd_helpers_channel_hpp

#include "quadriga_arrayant.hpp"
#include "qd_helpers_arrayant.hpp"
#include "qd_helpers_shared.hpp"

#include <armadillo>
#include <any>
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Matrix product X = A^T * B * C
// - A, C can be nullptr to calculate X = A^T * B or X = B * C
// - Output does not need to be initialized to 0
// Used by:
// - get_channels_spherical.cpp (get_channels_spherical)
// - qd_helpers_channel.hpp (qd_port_weights_apply_slot)
template <typename dtype>
static inline void qd_multiply_3_mat(const dtype *A, // n rows, m columns
                                     const dtype *B, // n rows, o columns
                                     const dtype *C, // o rows, p columns
                                     dtype *X,       // m rows, p columns
                                     size_t n, size_t m, size_t o, size_t p)
{
    bool null_A = A == nullptr;
    bool null_C = C == nullptr;

    constexpr dtype zero = dtype(0.0), one = dtype(1.0);

    // Calculate the output row by row
    for (size_t im = 0; im < m; ++im)
    {
        for (size_t ip = 0; ip < p; ip++) // Initialize output to zero
            X[ip * m + im] = zero;

        // Process temporary matrix T = A^T * B column-wise
        for (size_t io = 0; io < o; ++io)
        {
            // Calculate one value of the temporary matrix T
            dtype t = zero;
            for (size_t in = 0; in < n; ++in)
            {
                dtype a = (null_A) ? (im == in ? one : zero) : A[im * n + in];
                t += a * B[io * n + in];
            }

            // Update all values of an entire row of the output matrix X = T * C
            for (size_t ip = 0; ip < p; ++ip)
            {
                dtype c = (null_C) ? (io == ip ? one : zero) : C[ip * o + io];
                X[ip * m + im] += t * c;
            }
        }
    }
}

// Complex matrix product X = A^T * B * C (transpose without conjugation)
// - A, C can be nullptr (identity)
// - Output does not need to be initialized to 0
// Used by:
// - qd_helpers_channel.hpp (qd_port_weights_apply_slot)
template <typename dtype>
static inline void qd_multiply_3_complex_mat(const std::complex<dtype> *A, // n rows, m columns
                                             const std::complex<dtype> *B, // n rows, o columns
                                             const std::complex<dtype> *C, // o rows, p columns
                                             std::complex<dtype> *X,       // m rows, p columns
                                             size_t n, size_t m, size_t o, size_t p)
{
    using cx = std::complex<dtype>;
    auto at = [](const cx *M, size_t ld, size_t i, size_t j) // M(i, j); identity for nullptr
    { return M ? M[j * ld + i] : cx((dtype)(i == j)); };

    for (size_t im = 0; im < m; ++im)
    {
        for (size_t ip = 0; ip < p; ++ip)
            X[ip * m + im] = cx(0);
        for (size_t io = 0; io < o; ++io)
        {
            cx t(0); // T(im, io) = (A^T * B)(im, io)
            for (size_t in = 0; in < n; ++in)
                t += qd_cmul(at(A, n, in, im), B[io * n + in]);
            for (size_t ip = 0; ip < p; ++ip)
                X[ip * m + im] += qd_cmul(t, at(C, o, io, ip));
        }
    }
}

// Calculates X = abs( A ).^2
// - Optional normalization of the columns by their sum-power
// - Returns identity matrix if normalization is true and input A is NULL
// Used by:
// - get_channels_irs.cpp (get_channels_irs)
// - get_channels_multifreq.cpp (get_channels_multifreq)
// - get_channels_planar.cpp (get_channels_planar)
// - get_channels_spherical.cpp (get_channels_spherical)
template <typename dtype>
static inline void qd_power_mat(size_t n, size_t m,                         // Matrix dimensions (n=rows, m=columns)
                                dtype *X,                                   // Output X with n rows, m columns
                                bool normalize_columns = false,             // Optional normalization
                                const std::complex<dtype> *A = nullptr)     // Input A with n rows, m columns
{
    constexpr dtype zero = (dtype)0.0, one = (dtype)1.0, limit = (dtype)1.0e-10;
    dtype avg = one / (dtype)n;

    for (size_t im = 0; im < n * m; im += n)
    {
        dtype sum = zero;
        for (size_t in = im; in < im + n; ++in)
        {
            X[in] = A ? std::norm(A[in]) : zero;
            sum += X[in];
        }
        if (normalize_columns)
        {
            if (A == nullptr) // Return identity matrix
                X[im + im / n] = one;
            else if (sum > limit) // Scale values by sum
            {
                sum = one / sum;
                for (size_t in = im; in < im + n; ++in)
                    X[in] *= sum;
            }
            else
                for (size_t in = im; in < im + n; ++in)
                    X[in] = avg;
        }
    }
}

// Jones product c = Vr * (M_VV * Vt + M_VH * Ht) + Hr * (M_HV * Vt + M_HH * Ht) of one TX-RX element pair;
// pM holds {Re_VV, Im_VV, Re_HV, Im_HV, Re_VH, Im_VH, Re_HH, Im_HH}, labels <rx><tx>
// Used by:
// - get_channels_planar.cpp (get_channels_planar)
// - qd_helpers_channel.hpp (qd_coeff_combine)
template <typename dtype>
static inline std::complex<dtype> qd_jones(std::complex<dtype> Vr, std::complex<dtype> Hr, std::complex<dtype> Vt,
                                           std::complex<dtype> Ht, const dtype *pM)
{
    const std::complex<dtype> a = qd_cmul({pM[0], pM[1]}, Vt) + qd_cmul({pM[4], pM[5]}, Ht);
    const std::complex<dtype> b = qd_cmul({pM[2], pM[3]}, Vt) + qd_cmul({pM[6], pM[7]}, Ht);
    return qd_cmul(Vr, a) + qd_cmul(Hr, b);
}

// Coefficient of a path with length dl: c * amplitude * exp(-i * wave_number * dl), the phase taken modulo the wavelength
// Used by:
// - get_channels_multifreq.cpp (get_channels_multifreq)
// - get_channels_planar.cpp (get_channels_planar)
// - qd_helpers_channel.hpp (qd_coeff_combine)
template <typename dtype>
static inline std::complex<dtype> qd_path_phase(std::complex<dtype> c, dtype dl, dtype wave_number, dtype wavelength, dtype amplitude)
{
    const dtype phase = wave_number * std::fmod(dl, wavelength);
    return qd_cmul(c, std::complex<dtype>(amplitude * std::cos(phase), -amplitude * std::sin(phase)));
}

// One slice of MIMO channel coefficients (one path, all TX-RX element pairs R): the Jones product of the interpolated
// patterns (qd_jones) times the path phase, p_coeff[R] = c * path_amplitude * exp(-j * wave_number * fmod(p_delays[R], wavelength))
// Used by:
// - get_channels_multifreq.cpp (get_channels_multifreq)
// - get_channels_spherical.cpp (get_channels_spherical)
template <typename dtype>
static inline void qd_coeff_combine(const std::complex<dtype> *pVr, const std::complex<dtype> *pHr, // RX V-pol and H-pol pattern, length n_links
                                    const std::complex<dtype> *pVt, const std::complex<dtype> *pHt, // TX V-pol and H-pol pattern, length n_links
                                    const dtype *pM,              // Polarization transfer matrix, 8 values (see qd_jones)
                                    const dtype *p_delays,        // Per-link path lengths in [m], length n_links
                                    dtype wave_number,            // 2*pi*f/c
                                    dtype wavelength,             // c/f
                                    dtype path_amplitude,         // sqrt(path_gain) scaling factor (set 0 for fake LOS path)
                                    std::complex<dtype> *p_coeff, // Output coefficients, length n_links
                                    size_t n_links)               // Number of TX-RX element pairs (n_tx * n_rx)
{
    for (size_t R = 0; R < n_links; ++R)
        p_coeff[R] = qd_path_phase(qd_jones(pVr[R], pHr[R], pVt[R], pHt[R], pM), p_delays[R], wave_number, wavelength, path_amplitude);
}

// LOS tolerance: a path is the LOS path if its length is within this of the TX-RX distance dist; 0.1 mm, or 8
// eps(dtype) of dist, since the lengths carry rounding errors of up to about 2 eps(dtype) * dist (in float, the second
// term takes over beyond about 100 m)
// Used by:
// - get_channels_planar.cpp (get_channels_planar)
// - qd_helpers_channel.hpp (qd_channels_spherical_geometry)
template <typename dtype>
static inline dtype qd_los_tolerance(dtype dist)
{
    return std::max(dtype(1.0e-4), dtype(8.0) * std::numeric_limits<dtype>::epsilon() * dist);
}

// Center frequency of a channel function in which it only sets the delay phase: NaN means 0 (no delay phase);
// negative and infinite values, also after the conversion to dtype, throw
// Used by:
// - get_channels_irs.cpp (get_channels_irs)
// - get_channels_planar.cpp (get_channels_planar)
// - get_channels_spherical.cpp (get_channels_spherical)
template <typename dtype>
static inline dtype qd_phase_center_freq(double center_freq)
{
    if (std::isnan(center_freq))
        return dtype(0.0);
    if (!(center_freq >= 0.0) || !std::isfinite((dtype)center_freq))
        throw std::invalid_argument("Input 'center_freq' must be finite and >= 0, or NaN (no delay phase).");
    return dtype(center_freq);
}

// Spherical-wave geometry of get_channels_spherical and get_channels_multifreq (frequency independent)
// - Element positions in GCS: the local positions 'tx_el' [3, n_tx] / 'rx_el' [3, n_rx] (empty = zeros), rotated by
//   the orientation (bank, tilt, heading) and moved to the array position; tx_pos, tx_ori, rx_pos, rx_ori have 3 values
// - Paths: fbs, lbs [3, n_path], path_length [n_path]; n_out = n_path, or n_path + 1 with losfirst (slot 0 is
//   the LOS path, path i_out - 1 in slot i_out)
// - Writes the departure and arrival angles and the element-pair path length in [m] of output path i_out and link
//   R = t * n_rx + r to aod, eod, aoa, eoa, len at i_out * n_links + R; each [n_links, n_out]
// - NLOS path length between the phase centers: max(path_length, TX-FBS-LBS-RX polyline); the extra length goes into
//   the FBS-LBS segment
// - Element indices and local positions for qd_interpolate_pattern_dispatch: i_tx, i_rx [n_links];
//   tx_pos_interp, rx_pos_interp [3, n_links]
// - dist_rx_tx: distance between the TX and RX phase centers
// - Returns the output slot of the path whose length is closest to dist_rx_tx, within qd_los_tolerance (the true LOS
//   path); 0 if there is none; only this path uses the direct line between the elements
// - Ground reflection: an NLOS path with FBS = LBS at the specular point of the phase centers on the ground z = 0
//   (TX and RX not below it, not both on it) and the length of the image path |RX - TX'|, TX' = (x, y, -z), both within
//   qd_los_tolerance,
//   uses the image of each TX element: length |RX_u - TX_s'|, departure towards the image of RX_u, arrival from TX_s'
// Used by:
// - get_channels_multifreq.cpp (get_channels_multifreq)
// - get_channels_spherical.cpp (get_channels_spherical)
template <typename dtype>
static inline arma::uword qd_channels_spherical_geometry(const arma::Mat<dtype> &tx_el, const arma::Mat<dtype> &rx_el,
                                                         arma::uword n_tx, arma::uword n_rx,
                                                         const dtype *tx_pos, const dtype *tx_ori,
                                                         const dtype *rx_pos, const dtype *rx_ori,
                                                         const dtype *fbs, const dtype *lbs, const dtype *path_length,
                                                         arma::uword n_out, bool losfirst,
                                                         dtype *aod, dtype *eod, dtype *aoa, dtype *eoa, dtype *len,
                                                         arma::uvec &i_tx, arma::Mat<dtype> &tx_pos_interp,
                                                         arma::uvec &i_rx, arma::Mat<dtype> &rx_pos_interp,
                                                         dtype &dist_rx_tx)
{
    constexpr dtype los_limit = (dtype)1.0e-4, zero = (dtype)0.0;
    const arma::uword n_links = n_rx * n_tx;
    const dtype Tx = tx_pos[0], Ty = tx_pos[1], Tz = tx_pos[2];
    const dtype Rx = rx_pos[0], Ry = rx_pos[1], Rz = rx_pos[2];

    // Element positions in GCS
    auto element_gcs = [](const arma::Mat<dtype> &el, arma::uword n, const dtype *pos, const dtype *ori)
    {
        arma::Mat<dtype> p(3, n, arma::fill::zeros);
        if (el.n_elem != 0)
            std::memcpy(p.memptr(), el.memptr(), 3 * n * sizeof(dtype));
        if (ori[0] != (dtype)0 || ori[1] != (dtype)0 || ori[2] != (dtype)0)
            qd_rotate_inplace(ori[0], ori[1], ori[2], p.memptr(), n);
        dtype *pp = p.memptr();
        for (arma::uword i = 0; i < 3 * n; i += 3)
            pp[i] += pos[0], pp[i + 1] += pos[1], pp[i + 2] += pos[2];
        return p;
    };
    const arma::Mat<dtype> tx_gcs = element_gcs(tx_el, n_tx, tx_pos, tx_ori), rx_gcs = element_gcs(rx_el, n_rx, rx_pos, rx_ori);
    const dtype *p_tx = tx_gcs.memptr(), *p_rx = rx_gcs.memptr();

    dist_rx_tx = qd_calc_length(Tx, Ty, Tz, Rx, Ry, Rz);

    // Phase-center length d_length of path i and the length of its FBS-LBS segment: the shortest possible length is the
    // TX-FBS-LBS-RX polyline; paths with more interactions than FBS and LBS are longer, and the extra length goes into
    // the FBS-LBS segment, so that the phase-center length equals d_length (= path_length)
    auto path_lengths = [&](arma::uword i, dtype &d_length, dtype &d_fbs_lbs)
    {
        const dtype *pf = &fbs[3 * i], *pl = &lbs[3 * i];
        d_fbs_lbs = qd_calc_length(pf[0], pf[1], pf[2], pl[0], pl[1], pl[2]);
        const dtype d_shortest = qd_calc_length(Tx, Ty, Tz, pf[0], pf[1], pf[2]) + d_fbs_lbs +
                                 qd_calc_length(pl[0], pl[1], pl[2], Rx, Ry, Rz);
        d_length = (path_length[i] < d_shortest) ? d_shortest : path_length[i];
        d_fbs_lbs += d_length - d_shortest;
    };

    // The true LOS path is the path whose length is closest to the TX-RX distance, within the LOS tolerance; only this
    // path uses the direct line, also when other paths lie within the tolerance
    arma::uword true_los_path = 0;
    bool has_los = false;
    dtype shortest_path = qd_los_tolerance(dist_rx_tx);
    for (arma::uword i_out = losfirst ? 1 : 0; i_out < n_out; ++i_out)
    {
        dtype d_length, d_fbs_lbs;
        path_lengths(losfirst ? i_out - 1 : i_out, d_length, d_fbs_lbs);
        if (std::abs(d_length - dist_rx_tx) < shortest_path)
            true_los_path = i_out, shortest_path = std::abs(d_length - dist_rx_tx), has_los = true;
    }

    // Ground reflection: the specular point of the phase centers and the length of the image path
    const bool above = Tz >= zero && Rz >= zero && Tz + Rz > zero;
    const dtype f_gr = above ? Tz / (Tz + Rz) : zero;
    const dtype Gx = Tx + f_gr * (Rx - Tx), Gy = Ty + f_gr * (Ry - Ty);
    const dtype dist_gr = qd_calc_length(Tx, Ty, -Tz, Rx, Ry, Rz), tol_gr = qd_los_tolerance(dist_gr);
    auto is_gr = [&](const dtype *pf, const dtype *pl, dtype d_length)
    {
        return above && pf[0] == pl[0] && pf[1] == pl[1] && pf[2] == pl[2] && std::abs(pf[2]) < tol_gr &&
               std::abs(pf[0] - Gx) < tol_gr && std::abs(pf[1] - Gy) < tol_gr && std::abs(d_length - dist_gr) < tol_gr;
    };

    std::vector<dtype> dr(n_rx);
    for (arma::uword i_out = 0; i_out < n_out; ++i_out)
    {
        const bool fake_los = losfirst && i_out == 0;
        const arma::uword i = losfirst && i_out != 0 ? i_out - 1 : i_out;
        const dtype *pf = &fbs[3 * i], *pl = &lbs[3 * i];
        const arma::uword o_slice = i_out * n_links;

        dtype d_length = dist_rx_tx, d_fbs_lbs = zero;
        if (!fake_los)
            path_lengths(i, d_length, d_fbs_lbs);

        // Slot 0 of losfirst is the LOS path by definition, also when the TX-RX distance overflows
        if (fake_los || (has_los && i_out == true_los_path)) // LOS path
        {
            for (arma::uword t = 0; t < n_tx; ++t)
            {
                const dtype *pt = &p_tx[3 * t];
                for (arma::uword r = 0; r < n_rx; ++r)
                {
                    const dtype *pr = &p_rx[3 * r];
                    const dtype x = pr[0] - pt[0], y = pr[1] - pt[1], z = pr[2] - pt[2];
                    const dtype d = std::sqrt(x * x + y * y + z * z);
                    const arma::uword io = o_slice + t * n_rx + r;
                    aod[io] = std::atan2(y, x);
                    eod[io] = (d < los_limit) ? zero : std::asin(z / d);
                    aoa[io] = std::atan2(-y, -x);
                    eoa[io] = -eod[io];
                    len[io] = d;
                }
            }
        }
        else if (is_gr(pf, pl, d_length)) // Ground reflection: image of each TX element
        {
            for (arma::uword t = 0; t < n_tx; ++t)
            {
                const dtype *pt = &p_tx[3 * t];
                for (arma::uword r = 0; r < n_rx; ++r)
                {
                    const dtype *pr = &p_rx[3 * r];
                    const dtype x = pr[0] - pt[0], y = pr[1] - pt[1], z = pr[2] + pt[2]; // RX_u - TX_s'
                    const dtype d = std::sqrt(x * x + y * y + z * z);
                    const arma::uword io = o_slice + t * n_rx + r;
                    aod[io] = std::atan2(y, x); // towards the image of RX_u: (x, y, -z)
                    eod[io] = (d < los_limit) ? zero : std::asin(-z / d);
                    aoa[io] = std::atan2(-y, -x); // from TX_s': (-x, -y, -z)
                    eoa[io] = eod[io];
                    len[io] = d;
                }
            }
        }
        else // NLOS path
        {
            for (arma::uword r = 0; r < n_rx; ++r)
            {
                const dtype *pr = &p_rx[3 * r];
                const dtype x = pl[0] - pr[0], y = pl[1] - pr[1], z = pl[2] - pr[2];
                dr[r] = std::sqrt(x * x + y * y + z * z);
                aoa[o_slice + r] = std::atan2(y, x);
                eoa[o_slice + r] = (dr[r] < los_limit) ? zero : std::asin(z / dr[r]);
            }
            for (arma::uword t = 0; t < n_tx; ++t)
            {
                const dtype *pt = &p_tx[3 * t];
                const dtype x = pf[0] - pt[0], y = pf[1] - pt[1], z = pf[2] - pt[2];
                const dtype dt = std::sqrt(x * x + y * y + z * z), at = std::atan2(y, x),
                            et = (dt < los_limit) ? zero : std::asin(z / dt);
                for (arma::uword r = 0; r < n_rx; ++r)
                {
                    const arma::uword io = o_slice + t * n_rx + r;
                    aod[io] = at;
                    eod[io] = et;
                    aoa[io] = aoa[o_slice + r];
                    eoa[io] = eoa[o_slice + r];
                    len[io] = dt + d_fbs_lbs + dr[r];
                }
            }
        }
    }

    // Element indices and local positions of the links
    i_tx.set_size(n_links), i_rx.set_size(n_links);
    tx_pos_interp.zeros(3, n_links), rx_pos_interp.zeros(3, n_links);
    const dtype *ptl = tx_el.n_elem != 0 ? tx_el.memptr() : nullptr, *prl = rx_el.n_elem != 0 ? rx_el.memptr() : nullptr;
    for (arma::uword t = 0; t < n_tx; ++t)
        for (arma::uword r = 0; r < n_rx; ++r)
        {
            const arma::uword R = t * n_rx + r;
            i_tx[R] = t, i_rx[R] = r;
            if (ptl != nullptr)
                std::memcpy(tx_pos_interp.colptr(R), &ptl[3 * t], 3 * sizeof(dtype));
            if (prl != nullptr)
                std::memcpy(rx_pos_interp.colptr(R), &prl[3 * r], 3 * sizeof(dtype));
        }

    return true_los_path;
}

// True if the port weights ([n_el, n_ports] or empty = identity) are the identity within 1e-6 per real and imaginary
// part, so that the channel generators can skip them
// Used by:
// - get_channels_multifreq.cpp (get_channels_multifreq)
// - get_channels_spherical.cpp (get_channels_spherical)
template <typename dtype>
static inline bool qd_port_weights_is_identity(const arma::Mat<std::complex<dtype>> &port_weights)
{
    constexpr dtype limit = (dtype)1.0e-6, one = (dtype)1.0;
    const arma::uword n = port_weights.n_rows;
    if (port_weights.n_elem != 0 && port_weights.n_cols != n)
        return false;
    const std::complex<dtype> *p = port_weights.memptr();
    for (arma::uword c = 0; c < port_weights.n_cols; ++c)
        for (arma::uword r = 0; r < n; ++r)
            if (std::abs(p[c * n + r].real() - (r == c ? one : (dtype)0.0)) > limit || std::abs(p[c * n + r].imag()) > limit)
                return false;
    return true;
}

// Applies the port weights to one path of the channel generators: coefficients C_out = A_rx^T * C_in * A_tx
// with the complex port weights (rx [n_rx, n_rx_ports], tx [n_tx, n_tx_ports], nullptr = identity), delays
// D_out = P_rx^T * D_in * P_tx with the column-normalized port-weight powers (rx_pwr, tx_pwr, see qd_power_mat)
// - Inputs c_in, dl_in [n_rx, n_tx]; outputs c_out, dl_out [n_rx_ports, n_tx_ports]
// - The outputs may be the inputs (in place, when the port counts equal the element counts); the result then goes
//   through 'temp', which is resized as needed
// Used by:
// - get_channels_multifreq.cpp (get_channels_multifreq)
// - get_channels_planar.cpp (get_channels_planar)
// - get_channels_spherical.cpp (get_channels_spherical)
template <typename dtype>
static inline void qd_port_weights_apply_slot(const std::complex<dtype> *rx, const std::complex<dtype> *tx,
                                              const dtype *rx_pwr, const dtype *tx_pwr,
                                              size_t n_rx, size_t n_rx_ports, size_t n_tx, size_t n_tx_ports,
                                              const std::complex<dtype> *c_in, const dtype *dl_in,
                                              std::complex<dtype> *c_out, dtype *dl_out, std::vector<std::complex<dtype>> &temp)
{
    const size_t n_ports = n_rx_ports * n_tx_ports;
    if (c_out != c_in)
    {
        qd_multiply_3_complex_mat(rx, c_in, tx, c_out, n_rx, n_rx_ports, n_tx, n_tx_ports);
        qd_multiply_3_mat(rx_pwr, dl_in, tx_pwr, dl_out, n_rx, n_rx_ports, n_tx, n_tx_ports);
        return;
    }
    if (temp.size() < n_ports)
        temp.resize(n_ports);
    std::complex<dtype> *tX = temp.data();
    qd_multiply_3_complex_mat(rx, c_in, tx, tX, n_rx, n_rx_ports, n_tx, n_tx_ports);
    std::memcpy((void *)c_out, tX, n_ports * sizeof(std::complex<dtype>));
    dtype *tD = (dtype *)tX; // The delays reuse the buffer (n_ports real values fit)
    qd_multiply_3_mat(rx_pwr, dl_in, tx_pwr, tD, n_rx, n_rx_ports, n_tx, n_tx_ports);
    std::memcpy(dl_out, tD, n_ports * sizeof(dtype));
}

// Checks of the "_vec" channel functions, before any output is changed: positions and orientations [3, 1] or
// [3, n_snap], antennas and kernel (also without snapshots; the single call checks them again, from a cache).
// 'n_path(s)' gives the number of input paths of snapshot s. Returns whether the snapshot loop runs in parallel: from
// a work of 64 coefficients (element pairs times output paths, plus 8 per call for its fixed cost; measured on one
// thread: 3.2 us per call and 0.35 us per coefficient). 8 SISO snapshots with one path each (work 80) run 2x
// (spherical) and 2.9x (planar) faster than on one thread, 4 snapshots 1.3x (spherical).
// Used by:
// - get_channels_planar.cpp (get_channels_planar)
// - get_channels_spherical.cpp (get_channels_spherical)
template <typename dtype, typename N>
static inline bool qd_channels_vec_check(const quadriga_lib::arrayant<dtype> &tx_array, const quadriga_lib::arrayant<dtype> &rx_array,
                                  const arma::Mat<dtype> &tx_pos, const arma::Mat<dtype> &tx_orientation,
                                  const arma::Mat<dtype> &rx_pos, const arma::Mat<dtype> &rx_orientation,
                                  size_t n_snap, N &&n_path, int use_kernel)
{
    if (tx_pos.n_rows != 3ULL || tx_orientation.n_rows != 3ULL || rx_pos.n_rows != 3ULL || rx_orientation.n_rows != 3ULL)
        throw std::invalid_argument("Inputs 'tx_pos', 'tx_orientation', 'rx_pos' and 'rx_orientation' must have 3 rows.");

    for (const arma::Mat<dtype> *m : {&tx_pos, &tx_orientation, &rx_pos, &rx_orientation})
        if (m->n_cols != 1ULL && m->n_cols != n_snap)
            throw std::invalid_argument("Inputs 'tx_pos', 'tx_orientation', 'rx_pos' and 'rx_orientation' must have 1 or 'n_snap' columns.");

    qd_interpolate_pattern_kernel(use_kernel, std::max(tx_array.e_theta.n_elem, rx_array.e_theta.n_elem));
    qd_arrayant_check_tx_rx(tx_array, rx_array);

    const arma::uword n_links = tx_array.e_theta.n_slices * rx_array.e_theta.n_slices;
    arma::uword n_work = 0ULL;
    for (size_t s = 0; s < n_snap; ++s)
        n_work += ((arma::uword)n_path(s) + 1ULL) * n_links + 8ULL;
    return n_snap > 1 && n_work >= 64;
}

// Column s of a position or orientation with 1 or n_snap columns, aliased without copying
// Used by:
// - get_channels_planar.cpp (get_channels_planar)
// - get_channels_spherical.cpp (get_channels_spherical)
template <typename dtype>
static inline arma::Mat<dtype> qd_channels_vec_col(const arma::Mat<dtype> &m, size_t s)
{
    return arma::Mat<dtype>(const_cast<dtype *>(m.colptr(m.n_cols == 1ULL ? 0ULL : s)), 3, 1, false, true);
}

// Calls 'call(s, coeff_s)' for the snapshots s = 0 ... n_snap - 1 with qd_batch_loop (prefix "Snapshot"), with
// 'coeff' resized to n_snap; entries that already have the output size are written in place
// - Inside the parallel region, parallel regions of 'call' run on one thread (one active level by default).
// Used by:
// - get_channels_planar.cpp (get_channels_planar)
// - get_channels_spherical.cpp (get_channels_spherical)
template <typename dtype, typename F>
static inline void qd_channels_snapshot_loop(size_t n_snap, bool parallel, std::vector<arma::Cube<std::complex<dtype>>> &coeff, F &&call)
{
    if (coeff.size() != n_snap)
        coeff.resize(n_snap);
    qd_batch_loop(n_snap, parallel, "Snapshot", [&](size_t s)
                  { call(s, coeff[s]); });
}

// Type ID, shape and a read-only pointer to the data of the value in a std::any (implementation of any_type_id)

// Codes 10 + k (scalar), 20 + k (arma::Mat), 30 + k (arma::Cube), 40 + k (arma::Col), 50 + k (arma::Row) for the
// element type E with index k; -1 if 'a' holds none of them
// Used by:
// - qd_helpers_channel.hpp (qd_any_type_id)
template <typename E>
static inline int qd_any_type_id_elem(const std::any *a, int k, unsigned long long *dims, const void **data)
{
    if (const E *x = std::any_cast<E>(a))
        return *data = x, 10 + k;
    if (const arma::Mat<E> *x = std::any_cast<arma::Mat<E>>(a))
        return dims[0] = x->n_rows, dims[1] = x->n_cols, *data = x->memptr(), 20 + k;
    if (const arma::Cube<E> *x = std::any_cast<arma::Cube<E>>(a))
        return dims[0] = x->n_rows, dims[1] = x->n_cols, dims[2] = x->n_slices, *data = x->memptr(), 30 + k;
    if (const arma::Col<E> *x = std::any_cast<arma::Col<E>>(a))
        return dims[0] = x->n_elem, *data = x->memptr(), 40 + k;
    if (const arma::Row<E> *x = std::any_cast<arma::Row<E>>(a))
        return dims[0] = x->n_elem, *data = x->memptr(), 50 + k;
    return -1;
}

// Type ID of the value in a std::any (codes of quadriga_lib::any_type_id), its shape and a pointer to its data
// - dims: optional, 3 values [rows, cols, slices]; vectors give [n_elem, 1, 1], a string [length, 0, 0]
// - data: optional, the data of the contained object (characters of a string); cast it to the type of the code
// Used by:
// - any_type_id.cpp (any_type_id)
// - qd_channel_hdf5.cpp (qHDF_emit_par)
static inline int qd_any_type_id(const std::any *a, unsigned long long *dims = nullptr, const void **data = nullptr)
{
    if (a == nullptr || !a->has_value())
        return -2;

    unsigned long long d[3];
    const void *p = nullptr;
    dims = dims == nullptr ? d : dims, data = data == nullptr ? &p : data;
    dims[0] = 1ULL, dims[1] = 1ULL, dims[2] = 1ULL;

    if (const std::string *s = std::any_cast<std::string>(a))
        return dims[0] = s->length(), dims[1] = 0ULL, dims[2] = 0ULL, *data = s->data(), 9;

    int id = -1;
    (void)((id = qd_any_type_id_elem<float>(a, 0, dims, data)) >= 0 ||
           (id = qd_any_type_id_elem<double>(a, 1, dims, data)) >= 0 ||
           (id = qd_any_type_id_elem<unsigned long long>(a, 2, dims, data)) >= 0 ||
           (id = qd_any_type_id_elem<long long>(a, 3, dims, data)) >= 0 ||
           (id = qd_any_type_id_elem<unsigned>(a, 4, dims, data)) >= 0 ||
           (id = qd_any_type_id_elem<int>(a, 5, dims, data)) >= 0);
    return id;
}

namespace quadriga_lib
{
    template <typename dtype>
    class channel;
}

// Column s of a [3, 1 or n] matrix, zeros if empty
// Used by:
// - crossfade_segments.cpp (crossfade_segments)
// - qd_helpers_channel.cpp (qd_crossfade)
static inline arma::vec qd_xf_col(const arma::mat &M, arma::uword s)
{
    if (M.is_empty())
        return arma::vec(3, arma::fill::zeros);
    return M.col(M.n_cols == 1 ? 0 : s);
}

// Cross-fade of crossfade_segments with the ray statistics given apart from the channel data; defined in
// qd_helpers_channel.cpp, used by the layout pipeline
// - data: channels of the segments, "rays" (with path gains) or "taps", one path or tap count per segment, par_data
//   entries path_type, tap, cluster as in crossfade_segments
// - stats: "rays" channels with the same clusters, from which the levels, the cluster powers and the spreads are taken:
//   snapshots [0, n_overlap[k]) of stats[k] are the ramp of transition k (from k - 1), [trail0[k], trail0[k] +
//   n_overlap[k + 1]) that of transition k + 1
// - order_stats: as stats with its own trail0 (order_trail0), used for the fade orders only; nullptr = stats
// - taps: output "taps", else "rays" (data with path gains)
// Used by:
// - crossfade_segments.cpp (crossfade_segments)
// - layout_pipeline.cpp (qd_channels)
quadriga_lib::channel<double> qd_crossfade(const std::vector<const quadriga_lib::channel<double> *> &data,
                                           const std::vector<const quadriga_lib::channel<double> *> &stats,
                                           const std::vector<const quadriga_lib::channel<double> *> *order_stats,
                                           const arma::uvec &trail0, const arma::uvec &order_trail0, const arma::uvec &n_overlap, bool taps);

// Snapshot times in [s] of the input 'time_grid' = {observation_time, update_interval} = {T, dt} of the channel
// generators: 0, dt, 2 dt, ... up to T, dt = 1 ms if omitted; empty or T = 0 gives no times (one snapshot). T / dt is
// rounded up by 1e-12 relative, since e.g. 0.3 / 0.1 is 2.9999999999999996. Throws std::invalid_argument
// Used by:
// - get_channels_cdl.cpp (get_channels_cdl)
// - get_channels_ieee_indoor.cpp (get_channels_ieee_indoor)
// - get_channels_tdl.cpp (get_channels_tdl)
// - get_channels_tr38901.cpp (get_channels_tr38901)
static inline arma::vec qd_time_grid(const arma::vec &time_grid)
{
    if (time_grid.n_elem > 2)
        throw std::invalid_argument("Input 'time_grid' must have at most 2 entries: [observation_time, update_interval].");
    const double t_obs = time_grid.n_elem > 0 ? time_grid[0] : 0.0, t_upd = time_grid.n_elem > 1 ? time_grid[1] : 1.0e-3;
    if (!std::isfinite(t_obs) || t_obs < 0.0 || !std::isfinite(t_upd) || t_upd <= 0.0)
        throw std::invalid_argument("Input 'time_grid' must hold a finite observation time >= 0 and a finite update interval > 0.");
    if (t_obs / t_upd >= 4294967295.0)
        throw std::invalid_argument("Input 'time_grid' must give observation_time / update_interval below 2^32 - 1.");
    if (t_obs == 0.0)
        return arma::vec();
    return arma::regspace(0.0, std::floor(t_obs / t_upd * (1.0 + 1e-12))) * t_upd;
}

// Table of a link-level channel model of TR 38.901 clause 7.7 (CDL or TDL) for one call, see qd_link_level_get_table;
// one row per path, rows with zero power removed. The angle order {AOD, AOA, EOD, EOA} is that of the TR tables, not
// that of channel::path_angles ({AOD, EOD, AOA, EOA}).
struct qd_link_level_table
{
    arma::u32_vec type;  // Path type as in gbsm: 0 = LOS, 2 = NLOS (fading), [n_row]
    arma::vec delay;     // Delays in [s], [n_row]
    arma::vec power;     // Linear powers, [n_row]
    arma::mat angles;    // Cluster angles {AOD, AOA, EOD, EOA} in [deg], elevation = 90 - zenith, [n_row, 4]; NaN = none
    arma::vec width;     // Cluster widths {c_ASD, c_ASA, c_ZSD, c_ZSA} in [deg], times s with scale_rays, [4]; 0 = none
    double xpr_dB = 0.0; // Cluster XPR in [dB]
    bool los_model = false; // The model has a LOS row, also when kf_dB = -Inf or the window removed it
    arma::uvec row;         // Row of the printed table, 0-based, [n_row]
};

// Table of a CDL or TDL model: K-factor (eq. 7.7.6-1), delay scaling to the exact RMS delay spread (incl. LOS), angle
// translation and scaling (7.7.5.1, Annex A.3 to A.5; NTN: satellite elevation of TR 38.811 clause 6.9.1), beams
// (rectangular mask of 7.7.4 on the CDL rows of the same letter), delay window, power normalization; defined in
// qd_helpers_channel.cpp
// - model: "CDL-A" to "CDL-E", "NTN-CDL-A" to "NTN-CDL-D" (tdl = false) or "TDL-A" to "TDL-E", "NTN-TDL-A" to
//   "NTN-TDL-D" (tdl = true); TDL rows carry the angles, widths and XPR of the CDL model of the same letter. With
//   tdl = true also the fixed profiles of TS 38.101-4, TS 36.101 and TS 38.101-5 ("TDLA30", ..., "ETU", "NTN-TDLA100",
//   "NTN-TDLC5"): delays and powers as printed, not scaled, no angles (NaN); ds, kf_dB and beams throw
// - ds_kf, tx_beam_deg, rx_beam_deg, beam_dir_deg, spread_deg, mean_deg, window, normalize, keep_los, scale_rays: the
//   public inputs of get_channels_cdl and get_channels_tdl, checked with their messages (std::invalid_argument); beams
//   with tdl = false and angle inputs with tdl = true throw std::logic_error
// Used by:
// - get_channels_cdl.cpp (get_channels_cdl)
// - get_channels_tdl.cpp (get_channels_tdl)
qd_link_level_table qd_link_level_get_table(const std::string &model, bool tdl, const arma::vec &ds_kf,
                                            const arma::vec &tx_beam_deg, const arma::vec &rx_beam_deg,
                                            const arma::vec &beam_dir_deg, const arma::vec &spread_deg,
                                            const arma::vec &mean_deg, const arma::vec &window, bool normalize,
                                            bool keep_los, bool scale_rays);

// CDL channels of a table (TR 38.901 clause 7.7.1, steps 1 to 4), downlink, one per realization; the caller sets the
// names and the uplink; defined in qd_helpers_channel.cpp
// - Fading rows (type 2): 20 rays of equal power with the offsets of Table 7.5-3 times the widths (not ssf_rays, which
//   always splits the two strongest clusters), random coupling (AOD, EOD and EOA shuffled independently, AOA fixed),
//   four random phases in [-pi, pi) and the XPR; LOS rows (type 0, at most one): one ray with the polarization matrix
//   diag(1, -1) and no random phase
// - Realization i draws from qd_rng(s_i), with s_i the i-th raw output of qd_rng(seed), sign bit cleared: the outputs
//   of qd_rng(s_i) in order seed the rows of the printed table (t.row), each fading row from its own generator
// - times: snapshot times in [s], [n_snap], empty = one snapshot at 0; velocities in [m/s] and orientations in [rad],
//   [3] or empty (0); the ends start at the origin and move with their velocities
// - Output per realization: coeff and delay [n_rx, n_tx, n_row] (rows in table order), path_gain = t.power and
//   path_angles {AOD, EOD, AOA, EOA} in [rad] per snapshot, positions [3, n_snap], no par entries
// - corr: the spatial correlation of get_channels_cdl, [n_rx*n_tx, n_rx*n_tx, n_row]; nullptr = not computed
// - Trusts its inputs (assertions only)
// Used by:
// - get_channels_cdl.cpp (get_channels_cdl)
std::vector<quadriga_lib::channel<double>> qd_link_level_cdl(const quadriga_lib::arrayant<double> &tx_array,
                                                             const quadriga_lib::arrayant<double> &rx_array,
                                                             const qd_link_level_table &t, double center_freq,
                                                             arma::uword n_drop, arma::sword seed, const arma::vec &times,
                                                             const arma::vec &tx_velocity, const arma::vec &rx_velocity,
                                                             const arma::vec &tx_orientation,
                                                             const arma::vec &rx_orientation,
                                                             arma::cx_cube *corr = nullptr);

// Tx port-weight powers of one path slot with complex Tx element gains g [n_tx] (get_channels_planar,
// get_channels_spherical with tx_element_gain): |w(e, p)|^2 · |g(e)|^2, each port normalized to sum 1; a port whose
// weighted sum is 0 (all its element gains 0) keeps the unweighted powers 'tx_pwr' [n_tx, n_tx_ports]
// - 'tx_w' [n_tx, n_tx_ports] complex port weights, nullptr = identity (then the powers are the identity)
// Used by:
// - get_channels_planar.cpp (get_channels_planar)
// - get_channels_spherical.cpp (get_channels_spherical)
template <typename dtype>
static inline void qd_tx_gain_port_powers(const std::complex<dtype> *g, size_t n_tx, size_t n_tx_ports,
                                          const std::complex<dtype> *tx_w, const dtype *tx_pwr, dtype *pwr_out)
{
    if (tx_w == nullptr)
    {
        std::memcpy(pwr_out, tx_pwr, n_tx * n_tx_ports * sizeof(dtype));
        return;
    }
    for (size_t p = 0; p < n_tx_ports; ++p)
    {
        dtype sum = (dtype)0.0;
        for (size_t e = 0; e < n_tx; ++e)
            sum += (pwr_out[p * n_tx + e] = std::norm(tx_w[p * n_tx + e]) * std::norm(g[e]));
        if (sum > (dtype)0.0)
            for (size_t e = 0; e < n_tx; ++e)
                pwr_out[p * n_tx + e] /= sum;
        else
            std::memcpy(&pwr_out[p * n_tx], &tx_pwr[p * n_tx], n_tx * sizeof(dtype));
    }
}

// Checks tx_element_gain of get_channels_planar / get_channels_spherical: empty or [n_tx_elem, n_path], finite
// Used by:
// - get_channels_planar.cpp (get_channels_planar)
// - get_channels_spherical.cpp (get_channels_spherical)
template <typename dtype>
static inline void qd_check_tx_element_gain(const arma::Mat<std::complex<dtype>> &G, arma::uword n_tx, arma::uword n_path)
{
    if (G.n_elem == 0)
        return;
    if (G.n_rows != n_tx || G.n_cols != n_path)
        throw std::invalid_argument("Input 'tx_element_gain' must be empty or have size [n_tx_elements, n_path] = [" +
                                    std::to_string(n_tx) + ", " + std::to_string(n_path) + "].");
    if (!G.is_finite())
        throw std::invalid_argument("Input 'tx_element_gain' must be finite.");
}

#endif
