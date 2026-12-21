// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_sos.hpp"
#include "qd_helpers_shared.hpp"
#include "qd_helpers_sos.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

// Normalization of the reciprocal two-device value in double precision, as used by sos_remove_bias (sos_val computes c
// with its kernel): 1 / sqrt( 2 + 2·c ), c = (1/N) · sum_n cos( 2·pi·df_n·d ), df_n = f_n - f_p(n), d = (dx, dy, dz) =
// first minus second position; exactly even in d; NaN where 2 + 2·c <= 1e-6 (c = -1, tables with few sinusoids), as
// in sos_val
static inline double qd_sos_pair_weight(const double *dfx, const double *dfy, const double *dfz, size_t n_sin,
                                        double dx, double dy, double dz)
{
    double c = 0.0;
    for (size_t n = 0; n < n_sin; ++n)
    {
        const double t = std::remainder(dfx[n] * dx + dfy[n] * dy + dfz[n] * dz, 1.0);
        c += std::cos(6.283185307179586 * std::abs(t));
    }
    const double v = 2.0 + 2.0 * c / (double)n_sin;
    return (v > 1.0e-6) ? 1.0 / std::sqrt(v) : std::numeric_limits<double>::quiet_NaN();
}

/*!SECTION
Sum-of-sinusoids random fields
SECTION!*/

/*!MD
# sos_remove_bias
Remove the sample mean of sum-of-sinusoids generators over a set of positions

- One realization of a correlated field has a non-zero mean over positions that lie within a few decorrelation
  distances of each other ([section intro](cpp_api.html#sec-sum-of-sinusoids-random-fields)). This function adds one
  offset per generator to its SOS phases, so that the mean of the Normal distributed values of [[sos_val]] over the
  given positions becomes 0.
- The offset follows in closed form. With $z_n$ the mean of $e^{j 2\pi \mathbf{f}_n \cdot \mathbf{x}}$ over the
  positions and $Z = \sum_n z_n e^{j\varphi_n}$, the mean is $\sqrt{2/N}\, \operatorname{Re}( e^{j\delta} Z )$. Of its
  two zeros, the offset $\delta$ between $-\pi/2$ and $\pi/2$ is applied.
- With two devices (`pos_b` given), the mean of the value of [[sos_val]] with the same `decorr_ratio` and flags
  becomes 0.

## Declaration:
```
void quadriga_lib::sos_remove_bias(
    const arma::Mat<dtype> &spatial_freq,
    arma::Mat<dtype> &sos_phase,
    const arma::Mat<dtype> &pos,
    const arma::Mat<dtype> &sos_rotation = {},
    const flag_list &flags = {},
    const arma::Mat<dtype> &pos_b = {},
    double decorr_ratio = 1.0,
    arma::Mat<dtype> *offset = nullptr,
    arma::Mat<dtype> *mean_before = nullptr);
```

## Inputs:
- **`spatial_freq`** — Spatial frequencies in 1/m, one row per sinusoid (from [[sos_preset]] or [[sos_generate]]);
  `n_dim` = 1, 2 or 3; `[n_sin, n_dim]`
- **`sos_phase`** — SOS phases in rad, one column per generator (from [[sos_init]]); `[n_sin, n_gen]`; updated in
  place
- **`pos`** — Positions of the first device in m, one row per position; at most `n_dim` columns; `[n_pos, 1]`,
  `[n_pos, 2]` or `[n_pos, 3]`
- **`sos_rotation`** *(optional)* — Random rotation of the spatial frequencies (from [[sos_init]]); applied as
  `spatial_freq * sos_rotation.t()`; omitted or empty means the spatial frequencies are used as given; requires 3
  columns of `spatial_freq`; `[3, 3]`
- **`flags`** *(optional)* — Options ([usage notes](cpp_api.html#sec-general-usage-notes)); default: none
  - `"directed"`: with two devices, the directed value instead of the reciprocal value, as in [[sos_val]]
- **`pos_b`** *(optional)* — Positions of the second device in m, one row per position; omitted or empty means one
  device; at most `n_dim` columns, and the number may differ from `pos`; `[n_pos, 1]`, `[n_pos, 2]` or `[n_pos, 3]`
- **`decorr_ratio`** *(optional)* — Decorrelation distance of the first device divided by that of the second ($b$ in the
  [section intro](cpp_api.html#sec-sum-of-sinusoids-random-fields)); must be > 0; a value other than 1 requires `pos_b`
  and gives the directed value

## Outputs:
- **`offset`** *(optional)* — Offsets added to the phases in rad; `[n_gen, 1]`
- **`mean_before`** *(optional)* — Mean of the values over the positions before the correction; `[n_gen, 1]`

## Notes:
- **Loss of variance**: the result is the field under the condition of a zero mean over the positions. At a position,
  the variance drops from 1 to $1 - r^2 / v$, where $v$ is the variance of the sample mean (the mean ACF over all
  pairs of positions) and $r$ is the mean ACF between that position and all positions. Averaged over the positions,
  the loss is at least $v$.
- **Rule of thumb**, measured for 200 positions in a square with the edge $L$ and the decorrelation distance $d_c$
  (`Comb256`): the variance drops by 74 % for $L = d_c$, 44 % for $L = 2 d_c$, 14 % for $L = 5 d_c$, 5 % for
  $L = 10 d_c$, 2.5 % for $L = 20 d_c$, and by less than 1 % from $L = 50 d_c$ on. The function is meant for positions
  that spread over many decorrelation distances.
- **Validity**: the zero mean holds for exactly these positions and spatial frequencies. Other positions or another
  decorrelation distance lose it. The mean of the Uniform values of [[sos_val]] is not exactly 0.5 afterwards.
- **Phases**: phases that get an offset are returned in $[-\pi, \pi)$. A generator with $\lvert Z \rvert$ below
  $10^{-14} N$ already has a zero mean and is left unchanged.
- **Singular normalization**: two devices with the reciprocal value at a position where the term $c$ of the reciprocal
  value ([section intro](cpp_api.html#sec-sum-of-sinusoids-random-fields)) is -1 throw.

## See also:
- [[sos_val]] (the values whose mean is removed)
- [[gbsm_init]] (bias removal of the large-scale parameters)
MD!*/

template <typename dtype>
void quadriga_lib::sos_remove_bias(const arma::Mat<dtype> &spatial_freq,
                                   arma::Mat<dtype> &phase,
                                   const arma::Mat<dtype> &pos,
                                   const arma::Mat<dtype> &sos_rotation,
                                   const flag_list &flags,
                                   const arma::Mat<dtype> &pos_b,
                                   double decorr_ratio_in,
                                   arma::Mat<dtype> *offset,
                                   arma::Mat<dtype> *mean_before)
{
    const dtype decorr_ratio = dtype(decorr_ratio_in);
    const bool two_devices = !pos_b.is_empty();
    flags.check({"directed"});

    if (spatial_freq.n_elem == 0)
        throw std::invalid_argument("Input 'spatial_freq' cannot be empty.");
    if (spatial_freq.n_cols > 3)
        throw std::invalid_argument("Input 'spatial_freq' must have 1, 2 or 3 columns.");
    if (phase.n_elem == 0)
        throw std::invalid_argument("Input 'sos_phase' cannot be empty.");
    if (phase.n_rows != spatial_freq.n_rows)
        throw std::invalid_argument("Number of rows in 'sos_phase' does not match number of rows in 'spatial_freq'.");
    if (pos.n_elem == 0)
        throw std::invalid_argument("Input 'pos' cannot be empty.");
    if (pos.n_cols > spatial_freq.n_cols)
        throw std::invalid_argument("Input 'pos' cannot have more columns than 'spatial_freq'.");
    if (two_devices)
    {
        if (pos_b.n_cols > spatial_freq.n_cols)
            throw std::invalid_argument("Input 'pos_b' cannot have more columns than 'spatial_freq'.");
        if (pos_b.n_rows != pos.n_rows)
            throw std::invalid_argument("Number of rows in 'pos_b' does not match number of rows in 'pos'.");
    }
    if (!(decorr_ratio > (dtype)0.0) || !std::isfinite((double)decorr_ratio))
        throw std::invalid_argument("Input 'decorr_ratio' must be finite and > 0.");
    if (decorr_ratio != (dtype)1.0 && !two_devices)
        throw std::invalid_argument("Input 'decorr_ratio' other than 1 requires 'pos_b'.");
    // Two devices are reciprocal unless "directed" is set or the scale is not 1, as in sos_val
    const bool reciprocal = !flags.has("directed") && decorr_ratio == (dtype)1.0;

    // Rotated frequencies in double, or the frequencies as given
    arma::mat freq_rot;
    const bool rotate = qd_sos_rotate_freq(spatial_freq, sos_rotation, &freq_rot);

    // 'phase' is updated in place, 'offset' and 'mean_before' are written
    qd_check_alias(&phase, "sos_phase", &spatial_freq, &pos, &pos_b, &sos_rotation);
    qd_check_alias(offset, "offset", &spatial_freq, &phase, &pos, &pos_b, &sos_rotation);
    qd_check_alias(mean_before, "mean_before", &spatial_freq, &phase, &pos, &pos_b, &sos_rotation);
    qd_check_alias_outputs(offset, "offset", mean_before, "mean_before");

    const arma::uword n_gen = phase.n_cols, n_sin = spatial_freq.n_rows, n_pos = pos.n_rows;
    const double two_pi = 6.283185307179586, pi = 3.141592653589793, amp = std::sqrt(2.0 / (double)n_sin);

    // Positions as [n_pos, 3] in double, missing columns 0
    auto pos3 = [&](const arma::Mat<dtype> &p)
    {
        arma::mat q(n_pos, 3, arma::fill::zeros);
        for (arma::uword c = 0; c < p.n_cols; ++c)
            for (arma::uword i = 0; i < n_pos; ++i)
                q.at(i, c) = (double)p.at(i, c);
        return q;
    };

    std::vector<double> fx, fy, fz, gx, gy, gz;
    // Frequencies {x, y, z} in double: f of the first device; with two devices g = b·f_p(n) of the second (as sos_val)
    if (rotate)
        qd_sos_split_freq(freq_rot, 1.0, fx, fy, fz);
    else
        qd_sos_split_freq(spatial_freq, 1.0, fx, fy, fz);
    const arma::mat A = pos3(pos), B = two_devices ? pos3(pos_b) : arma::mat();
    std::vector<arma::uword> perm;
    std::vector<double> w(n_pos, 1.0 / (double)n_pos);
    if (two_devices)
    {
        perm = qd_sos_permutation(n_sin);
        if (rotate)
            qd_sos_split_freq(freq_rot, (double)decorr_ratio, gx, gy, gz, &perm);
        else
            qd_sos_split_freq(spatial_freq, (double)decorr_ratio, gx, gy, gz, &perm);
        if (reciprocal)
        {
            std::vector<double> dfx(n_sin), dfy(n_sin), dfz(n_sin);
            for (arma::uword n = 0; n < n_sin; ++n)
                dfx[n] = fx[n] - gx[n], dfy[n] = fy[n] - gy[n], dfz[n] = fz[n] - gz[n];
            for (arma::uword i = 0; i < n_pos; ++i)
            {
                w[i] = qd_sos_pair_weight(dfx.data(), dfy.data(), dfz.data(), n_sin, A.at(i, 0) - B.at(i, 0),
                                          A.at(i, 1) - B.at(i, 1), A.at(i, 2) - B.at(i, 2)) / (double)n_pos;
                if (std::isnan(w[i]))
                    throw std::invalid_argument("Inputs 'pos' and 'pos_b' give a singular normalization (c = -1) for the reciprocal value; use more sinusoids.");
            }
        }
    }

    // z_n = sum over the positions of w · exp( j·2·pi·t_n ), t_n = f_n·a (+ g_n·b, + the exchanged term for reciprocal)
    // Parallel over the sinusoids: each z_n is summed by one thread in the order of the positions
    std::vector<double> zr(n_sin, 0.0), zi(n_sin, 0.0);
    const long long n_sin_ll = (long long)n_sin;
    const bool recip = two_devices && reciprocal;
#pragma omp parallel for if (n_sin * n_pos > 4096) num_threads(qd_omp_threads())
    for (long long i_sin = 0; i_sin < n_sin_ll; ++i_sin)
    {
        const arma::uword n = (arma::uword)i_sin;
        double re = 0.0, im = 0.0;
        for (arma::uword i = 0; i < n_pos; ++i)
        {
            const double ta = fx[n] * A.at(i, 0) + fy[n] * A.at(i, 1) + fz[n] * A.at(i, 2);
            double t = ta;
            if (two_devices)
                t += gx[n] * B.at(i, 0) + gy[n] * B.at(i, 1) + gz[n] * B.at(i, 2);
            t -= std::floor(t + 0.5);
            re += w[i] * std::cos(two_pi * t), im += w[i] * std::sin(two_pi * t);
            if (recip) // s(b, a): f_p(n) at a, f_n at b
            {
                double u = gx[n] * A.at(i, 0) + gy[n] * A.at(i, 1) + gz[n] * A.at(i, 2) + fx[n] * B.at(i, 0) + fy[n] * B.at(i, 1) + fz[n] * B.at(i, 2);
                u -= std::floor(u + 0.5);
                re += w[i] * std::cos(two_pi * u), im += w[i] * std::sin(two_pi * u);
            }
        }
        zr[n] = re, zi[n] = im;
    }

    // Offset for each generator from (zr, zi), applied to the phases
    arma::vec off(n_gen), mean(n_gen);
    const long long n_gen_ll = (long long)n_gen;
#pragma omp parallel for if (n_sin * n_gen > 4096) num_threads(qd_omp_threads())
    for (long long i_gen = 0; i_gen < n_gen_ll; ++i_gen)
    {
        const arma::uword g = (arma::uword)i_gen;
        dtype *p = phase.colptr(g);
        double Zr = 0.0, Zi = 0.0;
        for (arma::uword n = 0; n < n_sin; ++n)
        {
            double c = std::cos((double)p[n]), s = std::sin((double)p[n]);
            Zr += zr[n] * c - zi[n] * s, Zi += zr[n] * s + zi[n] * c;
        }
        mean.at(g) = amp * Zr;

        double delta = 0.0;
        if (std::sqrt(Zr * Zr + Zi * Zi) >= 1.0e-14 * (double)n_sin)
        {
            // Zero of Re( exp( j·delta ) · Z ) with the smaller magnitude
            delta = std::remainder(0.5 * pi - std::atan2(Zi, Zr), pi);
            for (arma::uword n = 0; n < n_sin; ++n)
            {
                dtype v = (dtype)std::remainder((double)p[n] + delta, two_pi);
                p[n] = (v >= (dtype)pi) ? -(dtype)pi : v;
            }
        }
        off.at(g) = delta;
    }

    if (offset != nullptr)
        *offset = arma::conv_to<arma::Mat<dtype>>::from(arma::mat(off));
    if (mean_before != nullptr)
        *mean_before = arma::conv_to<arma::Mat<dtype>>::from(arma::mat(mean));
}

template void quadriga_lib::sos_remove_bias(const arma::Mat<float> &spatial_freq, arma::Mat<float> &phase, const arma::Mat<float> &pos, const arma::Mat<float> &sos_rotation,
                                            const flag_list &flags, const arma::Mat<float> &pos_b, double decorr_ratio, arma::Mat<float> *offset, arma::Mat<float> *mean_before);
template void quadriga_lib::sos_remove_bias(const arma::Mat<double> &spatial_freq, arma::Mat<double> &phase, const arma::Mat<double> &pos, const arma::Mat<double> &sos_rotation,
                                            const flag_list &flags, const arma::Mat<double> &pos_b, double decorr_ratio, arma::Mat<double> *offset, arma::Mat<double> *mean_before);
