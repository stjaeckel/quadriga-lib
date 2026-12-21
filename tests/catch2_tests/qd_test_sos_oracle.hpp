// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Oracles and helpers of the phase-set tests (test_gbsm_phases_*.cpp), independent of the functions under test:
//  - qd_ref_sos: the sum of sinusoids sqrt(2/N) · sum_n cos( 2·pi · F(n,:)·x + phi(n) + off(n) ), typed here
//  - qd_unif: the Uniform map 0.5·erfc(-v/sqrt(2))
//  - qd_preset / qd_acf_at: frequencies and ACF table of sos_preset, the ACF interpolated linearly by sos_acf_interp
//  - qd_floor_offset: floor offsets 2·pi·k·n/N + psi_b(n), k = q mod N, b = q div N, psi_0 = 0, psi_b(n) = 2·pi·u_n
//    with u_n from the raw outputs x_n of std::mt19937_64 seeded with b: u_n = (x_n >> 11)·2^-53
//  - qd_perm / qd_ref_sos2 / qd_ref_dual: the fixed permutation of the two-device generator of sos_val (Sattolo's
//    algorithm with u = (x >> 11)·2^-53 from std::mt19937_64 seeded with 2021), the two-device sum and the reciprocal
//    or plain two-device value, typed here
//  - qd_grid, qd_corr, qd_equal: positions on a regular grid, Pearson correlation, bitwise equality with size

#ifndef QD_TEST_SOS_ORACLE_HPP
#define QD_TEST_SOS_ORACLE_HPP

#include "quadriga_sos.hpp"

#include <cmath>
#include <random>
#include <string>
#include <utility>
#include <vector>

static inline double qd_ref_sos(const arma::mat &F, const double *phi, double x, double y, double z,
                                const arma::vec *off = nullptr)
{
    const double pi = arma::datum::pi;
    double s = 0.0;
    for (arma::uword n = 0; n < F.n_rows; ++n)
        s += std::cos(2.0 * pi * (F(n, 0) * x + F(n, 1) * y + F(n, 2) * z) + phi[n] + (off ? (*off)(n) : 0.0));
    return std::sqrt(2.0 / (double)F.n_rows) * s;
}

static inline std::vector<arma::uword> qd_perm(arma::uword N)
{
    std::vector<arma::uword> p(N);
    for (arma::uword n = 0; n < N; ++n)
        p[n] = n;
    std::mt19937_64 gen(2021);
    for (arma::uword i = N; i > 1; --i)
    {
        const double u = (double)(gen() >> 11) / 9007199254740992.0;
        std::swap(p[i - 1], p[(arma::uword)(u * (double)(i - 1))]);
    }
    return p;
}

// sqrt(2/N) · sum_n cos( 2·pi · (F(n,:)·a + scale·F(p(n),:)·b) + phi(n) + off(n) ), a and b {x, y, z}
static inline double qd_ref_sos2(const arma::mat &F, const double *phi, const double *a, const double *b,
                                 const std::vector<arma::uword> &p, double scale, const arma::vec *off = nullptr)
{
    const double pi = arma::datum::pi;
    double s = 0.0;
    for (arma::uword n = 0; n < F.n_rows; ++n)
    {
        double t = 0.0;
        for (arma::uword c = 0; c < 3; ++c)
            t += F(n, c) * a[c] + scale * F(p[n], c) * b[c];
        s += std::cos(2.0 * pi * t + phi[n] + (off ? (*off)(n) : 0.0));
    }
    return std::sqrt(2.0 / (double)F.n_rows) * s;
}

// Two-device value of sos_val: reciprocal ( s(a, b) + s(b, a) ) / sqrt( 2 + 2·c ), else s(a, b)
static inline double qd_ref_dual(const arma::mat &F, const double *phi, const double *a, const double *b,
                                 const std::vector<arma::uword> &p, double scale, bool reciprocal,
                                 const arma::vec *off = nullptr)
{
    if (!reciprocal)
        return qd_ref_sos2(F, phi, a, b, p, scale, off);
    const double pi = arma::datum::pi;
    double c = 0.0;
    for (arma::uword n = 0; n < F.n_rows; ++n)
    {
        double t = 0.0;
        for (arma::uword k = 0; k < 3; ++k)
            t += (F(n, k) - F(p[n], k)) * (a[k] - b[k]);
        c += std::cos(2.0 * pi * t) / (double)F.n_rows;
    }
    return (qd_ref_sos2(F, phi, a, b, p, 1.0, off) + qd_ref_sos2(F, phi, b, a, p, 1.0, off)) / std::sqrt(2.0 + 2.0 * c);
}

static inline double qd_unif(double v) { return 0.5 * std::erfc(-v / std::sqrt(2.0)); }

// Frequencies and ACF table of a preset at decorrelation distance d
struct qd_preset_tab
{
    arma::mat F;
    arma::vec acf, dist;
};

static inline qd_preset_tab qd_preset(const std::string &preset, double d)
{
    qd_preset_tab t;
    t.F = quadriga_lib::sos_preset<double>(preset, d, &t.acf, &t.dist);
    return t;
}

static inline double qd_acf_at(const qd_preset_tab &t, double D)
{
    arma::vec v;
    v = quadriga_lib::sos_acf_interp<double>(t.acf, t.dist, arma::vec{D});
    return v(0);
}

static inline arma::vec qd_floor_offset(arma::uword N, arma::uword q)
{
    const arma::uword k = q % N, b = q / N;
    arma::vec d(N);
    std::mt19937_64 gen(b);
    for (arma::uword n = 0; n < N; ++n)
    {
        d(n) = 2.0 * arma::datum::pi * (double)k * (double)n / (double)N;
        if (b > 0)
            d(n) += 2.0 * arma::datum::pi * ((double)(gen() >> 11) / 9007199254740992.0);
    }
    return d;
}

// Regular grid of nx · ny positions with the given spacing at height z, starting at (x0, y0); one column per
// position, [3, nx · ny]
static inline arma::mat qd_grid(arma::uword nx, arma::uword ny, double spacing, double z, double x0 = 0.0,
                                double y0 = 0.0)
{
    arma::mat p(3, nx * ny);
    for (arma::uword i = 0; i < nx; ++i)
        for (arma::uword j = 0; j < ny; ++j)
            p(0, i * ny + j) = x0 + spacing * (double)i, p(1, i * ny + j) = y0 + spacing * (double)j, p(2, i * ny + j) = z;
    return p;
}

static inline double qd_corr(const arma::vec &a, const arma::vec &b)
{
    double ma = arma::mean(a), mb = arma::mean(b), sab = 0.0, saa = 0.0, sbb = 0.0;
    for (arma::uword i = 0; i < a.n_elem; ++i)
        sab += (a(i) - ma) * (b(i) - mb), saa += (a(i) - ma) * (a(i) - ma), sbb += (b(i) - mb) * (b(i) - mb);
    return sab / std::sqrt(saa * sbb);
}

// Same size and bitwise equal values
static inline bool qd_equal(const arma::mat &a, const arma::mat &b)
{
    return arma::size(a) == arma::size(b) && arma::all(arma::vectorise(a) == arma::vectorise(b));
}

static inline bool qd_equal(const arma::cube &a, const arma::cube &b)
{
    return arma::size(a) == arma::size(b) && arma::all(arma::vectorise(a) == arma::vectorise(b));
}

#endif
