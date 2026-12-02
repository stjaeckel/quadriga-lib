// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// TDL channels of TR 38.901 clause 7.7.2: get_channels_tdl. Pinned down: the fading statistics over realisations
// (mean power per path, kurtosis 2 - 1/N of a sum of N waves, autocorrelation J0, independence between paths, port
// pairs and realisations, static fading), the LOS path (power, 0.7 f_D rotation, los_matrix, random phase), the
// K-factor, the profile (delays, powers, names, beams), doppler_shift, seeds, threads, the uplink, the use with
// freq_response and HDF5, and the input checks.
// Statistical checks use fixed seeds, averages over realisations at fixed times and limits of 5 standard errors,
// estimated from the samples.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "quadriga_lib.hpp"
#include "qd_helpers_channel.hpp"

#include <cmath>
#include <complex>
#include <cstdio>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
    using tdl_chan = quadriga_lib::channel<double>;
    using cplx = std::complex<double>;
    const double tdl_pi = arma::datum::pi;

    struct tdl_args
    {
        std::string model = "TDL-A";
        arma::uword n_tx = 1, n_rx = 1, n_drop = 1;
        arma::sword seed = 1;
        std::vector<double> ds_kf, time_grid;
        double fd = 0.0, fs = 0.0;
        arma::cx_mat los;
        std::vector<double> tx_beam, rx_beam, beam_dir, window;
        arma::uword n_sin = 32;
        bool uplink = false, normalize = true;
    };

    std::vector<tdl_chan> tdl_run(const tdl_args &a)
    {
        return quadriga_lib::get_channels_tdl(a.model, a.n_tx, a.n_rx, 3.5e9, a.n_drop, a.seed, a.ds_kf, a.time_grid, a.fd,
                                              a.fs, arma::cx_cube(), a.los, a.tx_beam, a.rx_beam, a.beam_dir, a.window,
                                              a.n_sin, a.uplink, a.normalize);
    }

    // Mean of the samples and its standard error
    void tdl_mean_se(const std::vector<double> &x, double &m, double &se)
    {
        double s = 0.0, s2 = 0.0;
        for (double v : x)
            s += v;
        m = s / (double)x.size();
        for (double v : x)
            s2 += (v - m) * (v - m);
        se = std::sqrt(s2 / (double)(x.size() - 1) / (double)x.size());
    }

    // Checks that the mean of the samples is 'expected' within 5 standard errors
    void tdl_check_mean(const std::vector<double> &x, double expected)
    {
        double m, se;
        tdl_mean_se(x, m, se);
        CAPTURE(m, se, expected, x.size());
        CHECK(std::abs(m - expected) <= 5.0 * se + 1e-12);
    }

    // Bessel function J0(x) = 1/pi int_0^pi cos(x cos(th)) dth, midpoint rule (periodic integrand: error < 1e-12 here)
    double tdl_j0(double x)
    {
        const int n = 2000;
        double s = 0.0;
        for (int i = 0; i < n; ++i)
            s += std::cos(x * std::cos(tdl_pi * (i + 0.5) / n));
        return s / n;
    }

    // Non-symmetric LOS matrix [n_rx = 2, n_tx = 3] and its transposed use [3, 2]
    const arma::cx_mat tdl_los23 = {{cplx(1.0, 0.0), cplx(0.0, 0.5), cplx(-0.8, 0.3)},
                                    {cplx(0.2, -0.1), cplx(1.5, 0.0), cplx(0.0, -1.0)}};
}

TEST_CASE("get_channels_tdl - Mean power per path and independence of the fading")
{
    // TDL-A, 4 x 2 ports, 1000 realisations at t = 10 ms with f_D = 50 Hz; z = h / sqrt(P) per path
    tdl_args a;
    a.n_tx = 4, a.n_rx = 2, a.n_drop = 1000, a.seed = 11, a.time_grid = {0.01, 0.01}, a.fd = 50.0;
    const auto ch = tdl_run(a);
    REQUIRE(ch.size() == 1000);
    REQUIRE(ch[0].n_snap() == 2);
    const arma::vec P = ch[0].path_gain[1];
    REQUIRE(P.n_elem == 23);
    auto z = [&](arma::uword d, arma::uword q, arma::uword p) { return ch[d].coeff[1](q % 2, q / 2, p) / std::sqrt(P[p]); };

    // Mean power of each path over realisations and port pairs: its profile power
    for (arma::uword p = 0; p < 23; ++p)
    {
        CAPTURE(p);
        std::vector<double> x;
        for (arma::uword d = 0; d < 1000; ++d)
            for (arma::uword q = 0; q < 8; ++q)
                x.push_back(std::norm(z(d, q, p)));
        tdl_check_mean(x, 1.0);
    }

    // Independence: complex and power correlation between two port pairs, two paths and two realisations
    auto check_pair = [&](auto &&za, auto &&zb, arma::uword n)
    {
        std::vector<double> re, im, pw;
        for (arma::uword i = 0; i < n; ++i)
        {
            const cplx x = za(i), y = zb(i);
            const cplx c = x * std::conj(y);
            re.push_back(c.real()), im.push_back(c.imag()), pw.push_back((std::norm(x) - 1.0) * (std::norm(y) - 1.0));
        }
        tdl_check_mean(re, 0.0), tdl_check_mean(im, 0.0), tdl_check_mean(pw, 0.0);
    };
    SECTION("port pairs")
    {
        check_pair([&](arma::uword i) { return z(i % 1000, 0, i / 1000); }, [&](arma::uword i) { return z(i % 1000, 5, i / 1000); }, 23000);
    }
    SECTION("paths")
    {
        check_pair([&](arma::uword i) { return z(i % 1000, i / 1000, 1); }, [&](arma::uword i) { return z(i % 1000, i / 1000, 2); }, 8000);
    }
    SECTION("realisations")
    {
        check_pair([&](arma::uword i) { return z(2 * (i % 500), (i / 500) % 8, i / 4000); },
                   [&](arma::uword i) { return z(2 * (i % 500) + 1, (i / 500) % 8, i / 4000); }, 92000);
    }
}

TEST_CASE("get_channels_tdl - Kurtosis of a sum of N waves")
{
    // E|h|^4 / (E|h|^2)^2 = 2 - 1/N at a fixed time; N = 1 gives |h|^2 = P exactly
    for (arma::uword N : {1, 2, 4})
    {
        CAPTURE(N);
        tdl_args a;
        a.n_tx = 4, a.n_rx = 2, a.n_drop = 300, a.seed = 21, a.time_grid = {0.01, 0.01}, a.fd = 50.0, a.n_sin = N;
        const auto ch = tdl_run(a);
        const arma::vec P = ch[0].path_gain[1];
        std::vector<double> x;
        for (const auto &c : ch)
            for (arma::uword p = 0; p < P.n_elem; ++p)
                for (arma::uword q = 0; q < 8; ++q)
                    x.push_back(std::norm(c.coeff[1].slice(p)[q]) / P[p]);
        if (N == 1)
        {
            double dev = 0.0;
            for (double v : x)
                dev = std::max(dev, std::abs(v - 1.0));
            CHECK(dev < 1e-12);
            continue;
        }
        // Ratio A / B^2 with A = mean(z^2), B = mean(z); its standard error from the linearised samples
        double A = 0.0, B = 0.0;
        for (double v : x)
            A += v * v, B += v;
        A /= (double)x.size(), B /= (double)x.size();
        std::vector<double> g;
        for (double v : x)
            g.push_back(v * v / (B * B) - 2.0 * A * v / (B * B * B));
        double m, se;
        tdl_mean_se(g, m, se);
        const double kurt = A / (B * B), expected = 2.0 - 1.0 / (double)N;
        CAPTURE(kurt, expected, se);
        CHECK(std::abs(kurt - expected) <= 5.0 * se);
    }
}

TEST_CASE("get_channels_tdl - Autocorrelation and static fading")
{
    // Averaged over realisations, E[h(t) conj(h(0))] / P = J0(2 pi f_D t) for any number of waves, because the wave
    // angles 2 pi (k + u) / N have a random offset u; lags up to 2 / f_D
    for (arma::uword N : {32, 4})
    {
        tdl_args a;
        a.n_tx = 4, a.n_rx = 2, a.n_drop = 200, a.seed = 31, a.time_grid = {0.02, 0.0025}, a.fd = 100.0, a.n_sin = N;
        const auto ch = tdl_run(a);
        REQUIRE(ch[0].n_snap() == 9);
        const arma::vec P = ch[0].path_gain[0];
        for (arma::uword s = 1; s < 9; ++s)
        {
            const double t = 0.0025 * (double)s;
            CAPTURE(N, t);
            std::vector<double> re, im;
            for (const auto &c : ch)
                for (arma::uword p = 0; p < P.n_elem; ++p)
                    for (arma::uword q = 0; q < 8; ++q)
                    {
                        const cplx r = c.coeff[s].slice(p)[q] * std::conj(c.coeff[0].slice(p)[q]) / P[p];
                        re.push_back(r.real()), im.push_back(r.imag());
                    }
            tdl_check_mean(re, tdl_j0(2.0 * tdl_pi * 100.0 * t));
            tdl_check_mean(im, 0.0);
        }
    }

    // f_D = 0: every snapshot is the same, also the LOS of TDL-D; realisations differ
    for (const std::string model : {"TDL-A", "TDL-D"})
    {
        tdl_args b;
        b.model = model, b.n_tx = 2, b.n_rx = 2, b.n_drop = 2, b.time_grid = {0.002};
        const auto st = tdl_run(b);
        for (arma::uword s = 1; s < 3; ++s)
            CHECK(arma::approx_equal(st[0].coeff[s], st[0].coeff[0], "absdiff", 1e-14));
        CHECK(arma::abs(st[0].coeff[0] - st[1].coeff[0]).max() > 1e-3);
    }
}

TEST_CASE("get_channels_tdl - Number of waves")
{
    // N = 1: one wave per path and port pair, constant magnitude sqrt(P) and one frequency within +-f_D
    tdl_args a;
    a.n_tx = 2, a.n_rx = 2, a.n_drop = 3, a.seed = 41, a.time_grid = {0.01, 0.001}, a.fd = 80.0, a.n_sin = 1;
    const auto ch = tdl_run(a);
    for (const auto &c : ch)
    {
        const arma::vec P = c.path_gain[0];
        for (arma::uword p = 0; p < P.n_elem; ++p)
            for (arma::uword q = 0; q < 4; ++q)
            {
                const cplx r = c.coeff[1].slice(p)[q] / c.coeff[0].slice(p)[q];
                CHECK(std::abs(std::abs(r) - 1.0) < 1e-12);
                CHECK(std::abs(std::arg(r)) <= 2.0 * tdl_pi * 80.0 * 0.001 + 1e-12);
                for (arma::uword s = 0; s < 11; ++s)
                {
                    CHECK(std::abs(std::abs(c.coeff[s].slice(p)[q]) - std::sqrt(P[p])) < 1e-12);
                    if (s > 0)
                        CHECK(std::abs(c.coeff[s].slice(p)[q] - c.coeff[s - 1].slice(p)[q] * r) < 1e-12);
                }
            }
    }
    // Each process has its own offset u, so its own frequency: no two port pairs, paths or realisations share one
    auto freq = [&](arma::uword d, arma::uword p, arma::uword q) { return std::arg(ch[d].coeff[1].slice(p)[q] / ch[d].coeff[0].slice(p)[q]); };
    for (arma::uword q = 1; q < 4; ++q)
        CHECK(std::abs(freq(0, 5, q) - freq(0, 5, 0)) > 1e-9);
    for (arma::uword p = 1; p < 23; ++p)
        CHECK(std::abs(freq(0, p, 0) - freq(0, 0, 0)) > 1e-9);
    for (arma::uword d = 1; d < 3; ++d)
        CHECK(std::abs(freq(d, 5, 2) - freq(0, 5, 2)) > 1e-9);

    // N = 2: two waves at the angles 2 pi u / 2 and pi + 2 pi u / 2, so with opposite Doppler shifts; then
    // h(t + dt) + h(t - dt) = 2 cos(2 pi f_D cos(pi u) dt) h(t), a real factor that is the same at every snapshot
    a.n_sin = 2;
    const auto c2 = tdl_run(a);
    for (const auto &c : c2)
        for (arma::uword p = 0; p < 23; ++p)
            for (arma::uword q = 0; q < 4; ++q)
            {
                const cplx f1 = (c.coeff[2].slice(p)[q] + c.coeff[0].slice(p)[q]) / c.coeff[1].slice(p)[q];
                CHECK(std::abs(f1.imag()) < 1e-9);
                CHECK(std::abs(f1.real()) <= 2.0 + 1e-9);
                for (arma::uword s = 2; s < 10; ++s)
                    CHECK(std::abs((c.coeff[s + 1].slice(p)[q] + c.coeff[s - 1].slice(p)[q]) / c.coeff[s].slice(p)[q] - f1) < 1e-9);
            }

    // The default number of waves is 32
    const auto d32 = quadriga_lib::get_channels_tdl("TDL-A", 2, 2, 3.5e9, 1, 41, {}, {0.01, 0.001}, 80.0);
    a.n_sin = 32, a.n_drop = 1;
    const auto e32 = tdl_run(a);
    for (arma::uword s = 0; s < 11; ++s)
        CHECK(arma::approx_equal(d32[0].coeff[s], e32[0].coeff[s], "absdiff", 1e-14));
}

TEST_CASE("get_channels_tdl - LOS path of TDL-D and TDL-E")
{
    // kf_dB = Inf: only the LOS path at delay 0, coefficient sqrt(P) L(i_rx, i_tx) exp(j (2 pi 0.7 f_D t + phi)), with
    // one phase phi per realisation for all port pairs
    const double P_table[2] = {std::pow(10.0, -0.02), std::pow(10.0, -0.003)};
    for (int m = 0; m < 2; ++m)
        for (bool normalize : {true, false})
        {
            const std::string model = m == 0 ? "TDL-D" : "TDL-E";
            CAPTURE(model, normalize);
            tdl_args a;
            a.model = model, a.n_tx = 3, a.n_rx = 2, a.n_drop = 3, a.seed = 51, a.ds_kf = {NAN, INFINITY};
            a.time_grid = {0.01, 0.001}, a.fd = 40.0, a.los = tdl_los23, a.normalize = normalize;
            const auto ch = tdl_run(a);
            const double P = normalize ? 1.0 : P_table[m];
            cplx c_first = 0.0;
            for (const auto &c : ch)
            {
                REQUIRE(c.n_path()[0] == 1);
                CHECK(std::abs(c.path_gain[0][0] - P) < 1e-12);
                CHECK(c.delay[0](0, 0, 0) == 0.0);
                const cplx c0 = c.coeff[0](0, 0, 0) / (std::sqrt(P) * tdl_los23(0, 0));
                CHECK(std::abs(std::abs(c0) - 1.0) < 1e-12);
                for (arma::uword s = 0; s < 11; ++s)
                {
                    const cplx rot = std::polar(1.0, 2.0 * tdl_pi * 0.7 * 40.0 * 0.001 * (double)s);
                    for (arma::uword q = 0; q < 6; ++q)
                        CHECK(std::abs(c.coeff[s](q % 2, q / 2, 0) - std::sqrt(P) * tdl_los23[q] * c0 * rot) < 1e-12);
                }
                if (&c != &ch[0])
                    CHECK(std::abs(c0 - c_first) > 1e-3); // Each realisation has its own phase
                c_first = &c == &ch[0] ? c0 : c_first;
            }
        }

    // The LOS phase is uniform: its mean phasor over realisations is 0; without los_matrix, all pairs are equal
    tdl_args a;
    a.model = "TDL-D", a.n_tx = 2, a.n_rx = 2, a.n_drop = 2000, a.seed = 52, a.ds_kf = {NAN, INFINITY};
    const auto ch = tdl_run(a);
    std::vector<double> re, im;
    for (const auto &c : ch)
    {
        re.push_back(c.coeff[0](0, 0, 0).real()), im.push_back(c.coeff[0](0, 0, 0).imag());
        CHECK(arma::abs(c.coeff[0] - c.coeff[0](0, 0, 0)).max() < 1e-15);
    }
    tdl_check_mean(re, 0.0), tdl_check_mean(im, 0.0);
}

TEST_CASE("get_channels_tdl - K-factor over all fading paths")
{
    // path_gain: P_LOS / sum of the fading powers = kf_dB; coefficients: the same within 5 standard errors
    for (const std::string model : {"TDL-D", "TDL-E"})
        for (double kf : {-3.0, 0.0, 6.0, 20.0})
        {
            CAPTURE(model, kf);
            tdl_args a;
            a.model = model, a.ds_kf = {NAN, kf};
            const arma::vec g = tdl_run(a)[0].path_gain[0];
            CHECK(std::abs(10.0 * std::log10(g[0] / arma::accu(g.tail(g.n_elem - 1))) - kf) < 1e-9);
            CHECK(std::abs(arma::accu(g) - 1.0) < 1e-12);
        }
    tdl_args a;
    a.model = "TDL-D", a.n_tx = 2, a.n_rx = 2, a.n_drop = 2000, a.seed = 61, a.ds_kf = {NAN, 6.0}, a.time_grid = {0.01, 0.01};
    a.fd = 20.0;
    const auto ch = tdl_run(a);
    const double P0 = ch[0].path_gain[0][0];
    std::vector<double> F;
    for (const auto &c : ch)
        for (arma::uword q = 0; q < 4; ++q)
        {
            CHECK(std::abs(std::norm(c.coeff[1].slice(0)[q]) - P0) < 1e-12);
            double f = 0.0;
            for (arma::uword p = 1; p < c.coeff[1].n_slices; ++p)
                f += std::norm(c.coeff[1].slice(p)[q]);
            F.push_back(f);
        }
    tdl_check_mean(F, P0 / std::pow(10.0, 0.6));
}

TEST_CASE("get_channels_tdl - Delays, powers and names from the profile")
{
    const char letters[5] = {'A', 'B', 'C', 'D', 'E'};
    const arma::uword n_path[5] = {23, 23, 24, 14, 15};
    for (int m = 0; m < 5; ++m)
    {
        const std::string model = std::string("TDL-") + letters[m];
        CAPTURE(model);
        const qd_link_level_table t = qd_link_level_get_table(model, true, {300e-9}, {}, {}, {}, {}, {}, {}, true, false, false);
        tdl_args a;
        a.model = model, a.n_tx = 3, a.n_rx = 2, a.n_drop = 2, a.ds_kf = {300e-9}, a.time_grid = {1e-3};
        const auto ch = tdl_run(a);
        REQUIRE(ch.size() == 2);
        for (arma::uword d = 0; d < 2; ++d)
        {
            const auto &c = ch[d];
            CHECK(c.name == model + "_" + std::to_string(d));
            CHECK(c.is_valid() == "");
            CHECK(c.n_snap() == 2);
            CHECK(arma::approx_equal(c.center_freq, arma::vec{3.5e9}, "absdiff", 0.0));
            CHECK(arma::approx_equal(c.tx_pos, arma::mat(3, 1, arma::fill::zeros), "absdiff", 0.0));
            CHECK(arma::approx_equal(c.rx_pos, arma::mat(3, 1, arma::fill::zeros), "absdiff", 0.0));
            CHECK(c.tx_orientation.n_elem == 0);
            CHECK(c.rx_orientation.n_elem == 0);
            CHECK(c.path_angles.empty());
            CHECK(c.polmat.empty());
            CHECK(c.par_names.empty());
            for (arma::uword s = 0; s < 2; ++s)
            {
                REQUIRE(c.coeff[s].n_rows == 2); REQUIRE(c.coeff[s].n_cols == 3); REQUIRE(c.coeff[s].n_slices == n_path[m]);
                REQUIRE(c.delay[s].n_rows == 1); REQUIRE(c.delay[s].n_cols == 1); REQUIRE(c.delay[s].n_slices == n_path[m]);
                CHECK(arma::approx_equal(arma::vec(c.delay[s].memptr(), n_path[m]), t.delay, "absdiff", 1e-20));
                CHECK(arma::approx_equal(c.path_gain[s], t.power, "absdiff", 0.0));
            }
        }
    }

    // K-factor, window and normalize = false reach the table
    const qd_link_level_table t = qd_link_level_get_table("TDL-D", true, {NAN, 3.0}, {}, {}, {}, {}, {}, {0.0, 500e-9}, false,
                                                          false, false);
    tdl_args a;
    a.model = "TDL-D", a.ds_kf = {NAN, 3.0}, a.window = {0.0, 500e-9}, a.normalize = false;
    const auto c = tdl_run(a)[0];
    REQUIRE(c.path_gain[0].n_elem == t.power.n_elem);
    CHECK(t.power.n_elem < 14);
    CHECK(arma::approx_equal(c.path_gain[0], t.power, "absdiff", 0.0));
    CHECK(arma::approx_equal(arma::vec(c.delay[0].memptr(), t.delay.n_elem), t.delay, "absdiff", 1e-20));
}

TEST_CASE("get_channels_tdl - TDL rows equal the CDL rows of the same letter")
{
    // Same powers, angles and types; delays the same except the last one of E (20.6519 in TDL-E, 20.6419 in CDL-E).
    // The delays are normalised to the RMS delay spread of each table, so all E delays differ by one common factor
    for (char l : {'A', 'B', 'C', 'D', 'E'})
    {
        CAPTURE(l);
        const auto td = qd_link_level_get_table(std::string("TDL-") + l, true, {1.0}, {}, {}, {}, {}, {}, {}, true, false, false);
        const auto cd = qd_link_level_get_table(std::string("CDL-") + l, false, {1.0}, {}, {}, {}, {}, {}, {}, true, false, false);
        REQUIRE(td.power.n_elem == cd.power.n_elem);
        CHECK(arma::all(td.type == cd.type));
        CHECK(arma::approx_equal(td.power, cd.power, "absdiff", 0.0));
        CHECK(arma::approx_equal(td.angles, cd.angles, "absdiff", 0.0));
        CHECK(td.los_model == (l == 'D' || l == 'E'));
        CHECK(cd.los_model == td.los_model);
        const arma::uword n = td.delay.n_elem;
        if (l != 'E')
            CHECK(arma::approx_equal(td.delay, cd.delay, "reldiff", 1e-14));
        else
        {
            const double f = td.delay[2] / cd.delay[2];
            CHECK(std::abs(f - 1.0) > 1e-5); // Different delay spread of the printed tables
            for (arma::uword i = 2; i < n - 1; ++i)
                CHECK(std::abs(td.delay[i] / cd.delay[i] - f) < 1e-12);
            CHECK(std::abs(td.delay[n - 1] / cd.delay[n - 1] / f - 20.6519 / 20.6419) < 1e-12);
        }
    }
}

TEST_CASE("get_channels_tdl - Beams")
{
    // Path powers as in the internal table with the same beams; the remaining delays unchanged
    const qd_link_level_table t0 = qd_link_level_get_table("TDL-C", true, {}, {}, {}, {}, {}, {}, {}, true, false, false);
    struct beam_case
    {
        std::vector<double> tx, rx, dir;
    };
    const std::vector<beam_case> cases = {{{60.0}, {}, {}}, {{60.0, 30.0}, {90.0, 40.0}, {NAN, 140.0, NAN, 10.0}}};
    for (const auto &b : cases)
    {
        const qd_link_level_table t = qd_link_level_get_table("TDL-C", true, {}, b.tx, b.rx, b.dir, {}, {}, {}, true, false, false);
        CHECK(t.power.n_elem < t0.power.n_elem);
        CHECK(t.power.n_elem > 1);
        if (!b.dir.empty()) // The given Rx direction keeps other rows than the strongest one
            CHECK(t.power.n_elem != qd_link_level_get_table("TDL-C", true, {}, b.tx, b.rx, {}, {}, {}, {}, true, false, false).power.n_elem);
        tdl_args a;
        a.model = "TDL-C", a.n_tx = 2, a.tx_beam = b.tx, a.rx_beam = b.rx, a.beam_dir = b.dir;
        const auto c = tdl_run(a)[0];
        REQUIRE(c.path_gain[0].n_elem == t.power.n_elem);
        CHECK(arma::approx_equal(c.path_gain[0], t.power, "absdiff", 0.0));
        for (arma::uword i = 0; i < t.delay.n_elem; ++i)
        {
            CHECK(c.delay[0](0, 0, i) == t.delay[i]);
            CHECK(arma::any(t0.delay == t.delay[i]));
        }
    }
}

TEST_CASE("get_channels_tdl - Doppler shift of all paths")
{
    // With the same seed: each coefficient with f_s over the one without is exp(j 2 pi f_s t), also for the LOS and
    // with uplink
    for (bool uplink : {false, true})
        for (double fs : {1234.5, -800.0})
        {
            CAPTURE(uplink, fs);
            tdl_args a;
            a.model = "TDL-D", a.n_tx = 3, a.n_rx = 2, a.n_drop = 2, a.seed = 71, a.ds_kf = {NAN, 3.0};
            a.time_grid = {0.005, 0.0005}, a.fd = 30.0, a.los = tdl_los23, a.uplink = uplink;
            const auto ref = tdl_run(a);
            a.fs = fs;
            const auto ch = tdl_run(a);
            for (arma::uword d = 0; d < 2; ++d)
                for (arma::uword s = 0; s < 11; ++s)
                {
                    const cplx e = std::polar(1.0, 2.0 * tdl_pi * fs * 0.0005 * (double)s);
                    CHECK(arma::abs(ref[d].coeff[s]).max() > 0.1);
                    CHECK(arma::abs(ch[d].coeff[s] - ref[d].coeff[s] * e).max() < 1e-12);
                }
        }
}

TEST_CASE("get_channels_tdl - Seeds, realisations and threads")
{
    tdl_args a;
    a.model = "TDL-E", a.n_tx = 3, a.n_rx = 2, a.n_drop = 2, a.seed = 81, a.time_grid = {2e-3}, a.fd = 50.0, a.los = tdl_los23;
    const auto x = tdl_run(a);
    a.n_drop = 5;
    const auto y = tdl_run(a);
    REQUIRE(y.size() == 5);
    for (arma::uword d = 0; d < 2; ++d)
        for (arma::uword s = 0; s < 3; ++s)
            CHECK(arma::approx_equal(x[d].coeff[s], y[d].coeff[s], "absdiff", 1e-12));
    CHECK(arma::abs(y[0].coeff[0] - y[1].coeff[0]).max() > 1e-3);

    // A tap keeps its fading when the window or kf_dB = -Inf removes other rows: h / sqrt(P) is the same
    {
        tdl_args b;
        b.model = "TDL-D", b.n_tx = 2, b.n_rx = 2, b.n_drop = 2, b.seed = 82, b.time_grid = {2e-3}, b.fd = 50.0;
        const auto full = tdl_run(b);
        b.window = {50e-9, 1e-6};
        const auto win = tdl_run(b);
        b.window = {}, b.ds_kf = {NAN, -INFINITY};
        const auto nolos = tdl_run(b);
        REQUIRE(nolos[0].coeff[0].n_slices == 13);
        for (arma::uword d = 0; d < 2; ++d)
        {
            const arma::vec df(full[d].delay[0].memptr(), 14), dw(win[d].delay[0].memptr(), win[d].coeff[0].n_slices);
            REQUIRE(dw.n_elem < 13);
            for (arma::uword s = 0; s < 3; ++s)
            {
                for (arma::uword i = 0; i < dw.n_elem; ++i)
                {
                    const arma::uvec k = arma::find(df == dw[i]);
                    REQUIRE(k.n_elem == 1);
                    CHECK(arma::approx_equal(win[d].coeff[s].slice(i) / std::sqrt(win[d].path_gain[s][i]),
                                             full[d].coeff[s].slice(k[0]) / std::sqrt(full[d].path_gain[s][k[0]]), "absdiff", 1e-12));
                }
                for (arma::uword i = 0; i < 13; ++i) // The delays change with K, the fading of each tap does not
                    CHECK(arma::approx_equal(nolos[d].coeff[s].slice(i) / std::sqrt(nolos[d].path_gain[s][i]),
                                             full[d].coeff[s].slice(i + 1) / std::sqrt(full[d].path_gain[s][i + 1]), "absdiff", 1e-12));
            }
        }
    }
#ifdef _OPENMP
    // A size above the parallel limit, then one thread: the same channels
    a.n_drop = 6, a.time_grid = {0.2}, a.n_tx = 4;
    a.los = arma::cx_mat(2, 4, arma::fill::ones);
    const auto par = tdl_run(a);
    const int n_threads = omp_get_max_threads();
    omp_set_num_threads(1);
    const auto ser = tdl_run(a);
    omp_set_num_threads(n_threads);
    for (arma::uword d = 0; d < 6; ++d)
        for (arma::uword s = 0; s < par[d].n_snap(); s += 50)
            CHECK(arma::approx_equal(ser[d].coeff[s], par[d].coeff[s], "absdiff", 1e-12));
#endif
    a = tdl_args();
    a.seed = -1;
    const auto e = tdl_run(a), f = tdl_run(a);
    CHECK(arma::abs(e[0].coeff[0] - f[0].coeff[0]).max() > 1e-3);
}

TEST_CASE("get_channels_tdl - Uplink")
{
    // Same seed: the transposed downlink with the ends swapped; n_tx, n_rx and los_matrix describe the downlink
    tdl_args a;
    a.model = "TDL-E", a.n_tx = 3, a.n_rx = 2, a.n_drop = 2, a.seed = 91, a.ds_kf = {NAN, 4.0}, a.time_grid = {2e-3};
    a.fd = 60.0, a.fs = 100.0, a.los = tdl_los23;
    const auto dl = tdl_run(a);
    a.uplink = true;
    const auto ul = tdl_run(a);
    REQUIRE(ul.size() == 2);
    for (arma::uword d = 0; d < 2; ++d)
    {
        CHECK(ul[d].name == dl[d].name);
        CHECK(ul[d].is_valid() == "");
        CHECK(arma::approx_equal(ul[d].tx_pos, dl[d].rx_pos, "absdiff", 0.0));
        CHECK(arma::approx_equal(ul[d].rx_pos, dl[d].tx_pos, "absdiff", 0.0));
        REQUIRE(ul[d].n_snap() == 3);
        for (arma::uword s = 0; s < 3; ++s)
        {
            const arma::uword n_path = dl[d].coeff[s].n_slices;
            CHECK(arma::abs(dl[d].coeff[s]).max() > 0.0);
            REQUIRE(ul[d].coeff[s].n_rows == 3); REQUIRE(ul[d].coeff[s].n_cols == 2); REQUIRE(ul[d].coeff[s].n_slices == n_path);
            for (arma::uword n = 0; n < n_path; ++n)
                CHECK(arma::approx_equal(ul[d].coeff[s].slice(n), dl[d].coeff[s].slice(n).st(), "absdiff", 1e-14));
            CHECK(arma::approx_equal(ul[d].delay[s], dl[d].delay[s], "absdiff", 0.0));
            CHECK(arma::approx_equal(ul[d].path_gain[s], dl[d].path_gain[s], "absdiff", 0.0));
        }
    }
}

TEST_CASE("get_channels_tdl - Use with freq_response and HDF5")
{
    tdl_args a;
    a.model = "TDL-B", a.n_tx = 2, a.n_rx = 2, a.ds_kf = {300e-9}, a.time_grid = {2e-3}, a.fd = 10.0;
    const tdl_chan c = tdl_run(a)[0];

    // H_k = sum_l a_l exp(-j 2 pi f_k tau_l) with f_k = bandwidth * pilot_grid[k]
    arma::cx_cube H;
    quadriga_lib::freq_response<double>(c.coeff[1], c.delay[1], {0.0, 0.25}, 20e6, H);
    REQUIRE(H.n_slices == 2);
    for (arma::uword k = 0; k < 2; ++k)
    {
        arma::cx_mat ref(2, 2, arma::fill::zeros);
        for (arma::uword p = 0; p < c.coeff[1].n_slices; ++p)
            ref += c.coeff[1].slice(p) * std::polar(1.0, -2.0 * tdl_pi * 20e6 * 0.25 * (double)k * c.delay[1](0, 0, p));
        CHECK(arma::approx_equal(H.slice(k), ref, "absdiff", 1e-6));
    }

    // Written and read back in single precision; missing orientations may come back as [3, 1]
    const std::string fn = "test_get_channels_tdl.hdf5";
    std::remove(fn.c_str());
    quadriga_lib::hdf5_write_channel(fn, c);
    const tdl_chan r = quadriga_lib::hdf5_read_channel<double>(fn);
    std::remove(fn.c_str());
    CHECK(r.name == c.name);
    CHECK(r.is_valid() == "");
    REQUIRE(r.n_snap() == 3);
    for (arma::uword s = 0; s < 3; ++s)
    {
        CHECK(arma::approx_equal(r.coeff[s], c.coeff[s], "absdiff", 1e-6));
        CHECK(arma::approx_equal(r.delay[s], c.delay[s], "absdiff", 1e-13));
        CHECK(arma::approx_equal(r.path_gain[s], c.path_gain[s], "absdiff", 1e-6));
    }
    CHECK(arma::approx_equal(r.tx_pos, c.tx_pos, "absdiff", 0.0));
    CHECK(arma::approx_equal(r.rx_pos, c.rx_pos, "absdiff", 0.0));
    for (const arma::mat *o : {&r.tx_orientation, &r.rx_orientation})
        CHECK((o->n_elem == 0 || (o->n_rows == 3 && o->n_cols == 1 && arma::all(arma::vectorise(*o) == 0.0))));
}

TEST_CASE("get_channels_tdl - input validation")
{
    using Catch::Matchers::Equals;
    const double NaN = arma::datum::nan, Inf = arma::datum::inf;
    const arma::cx_cube no_corr;
    const arma::cx_mat no_los;
    auto call = [&](const std::string &model, arma::uword n_tx = 1, arma::uword n_rx = 1, double fc = 3.5e9, arma::uword n_drop = 1,
                    arma::sword seed = 1, const std::vector<double> &ds_kf = {}, const std::vector<double> &time_grid = {},
                    double fd = 0.0, double fs = 0.0, const arma::cx_cube &corr = arma::cx_cube(),
                    const arma::cx_mat &los = arma::cx_mat(), const std::vector<double> &txb = {},
                    const std::vector<double> &rxb = {}, const std::vector<double> &dir = {},
                    const std::vector<double> &window = {}, arma::uword n_sin = 32, bool normalize = true)
    {
        return quadriga_lib::get_channels_tdl(model, n_tx, n_rx, fc, n_drop, seed, ds_kf, time_grid, fd, fs, corr, los, txb, rxb,
                                              dir, window, n_sin, false, normalize);
    };
    REQUIRE_NOTHROW(call("TDL-D", 3, 2, 3.5e9, 2, 0, {1e-7, 3.0}, {1e-3}, 10.0, -5.0, no_corr, tdl_los23, {60.0}, {90.0, 40.0},
                         {0.0, NaN, -8.5}, {0.0, 1e-6}, 4, false));
    REQUIRE_NOTHROW(call("TDL-D", 3, 2, 3.5e9, 1, 1, {NaN, -Inf}, {}, 0.0, 0.0, no_corr, tdl_los23)); // LOS removed
    REQUIRE_NOTHROW(call("TDL-D", 3, 2, 3.5e9, 1, 1, {}, {}, 0.0, 0.0, no_corr, tdl_los23, {}, {}, {}, {1e-8, 1e-6}));

    SECTION("model")
    {
        const std::string msg = "Input 'model' must be one of 'TDL-A', 'TDL-B', 'TDL-C', 'TDL-D', 'TDL-E'.";
        REQUIRE_THROWS_WITH(call("CDL-A"), Equals(msg));
        REQUIRE_THROWS_WITH(call("tdl-a"), Equals(msg));
    }
    SECTION("ports, center_freq, n_drop, seed")
    {
        REQUIRE_THROWS_WITH(call("TDL-A", 0), Equals("Input 'n_tx' must be at least 1."));
        REQUIRE_THROWS_WITH(call("TDL-A", 1, 0), Equals("Input 'n_rx' must be at least 1."));
        for (double f : {0.0, -1.0, NaN, Inf})
            REQUIRE_THROWS_WITH(call("TDL-A", 1, 1, f), Equals("Input 'center_freq' must be finite and > 0."));
        REQUIRE_THROWS_WITH(call("TDL-A", 1, 1, 3.5e9, 0), Equals("Input 'n_drop' must be at least 1."));
        REQUIRE_THROWS_WITH(call("TDL-A", 1, 1, 3.5e9, 1, -2), Equals("Input 'seed' must be >= 0, or -1 for the system random device."));
    }
    SECTION("time_grid, max_doppler, doppler_shift, corr, n_sin")
    {
        REQUIRE_THROWS_WITH(call("TDL-A", 1, 1, 3.5e9, 1, 1, {}, {1.0, 0.1, 0.0}),
                            Equals("Input 'time_grid' must have at most 2 entries: [observation_time, update_interval]."));
        REQUIRE_THROWS_WITH(call("TDL-A", 1, 1, 3.5e9, 1, 1, {}, {1.0, 0.0}),
                            Equals("Input 'time_grid' must hold a finite observation time >= 0 and a finite update interval > 0."));
        for (double f : {-1.0, NaN, Inf})
            REQUIRE_THROWS_WITH(call("TDL-A", 1, 1, 3.5e9, 1, 1, {}, {}, f), Equals("Input 'max_doppler' must be finite and >= 0."));
        for (double f : {NaN, Inf, -Inf})
            REQUIRE_THROWS_WITH(call("TDL-A", 1, 1, 3.5e9, 1, 1, {}, {}, 0.0, f), Equals("Input 'doppler_shift' must be finite."));
        REQUIRE_THROWS_WITH(call("TDL-A", 1, 1, 3.5e9, 1, 1, {}, {}, 0.0, 0.0, arma::cx_cube(1, 1, 1, arma::fill::ones)),
                            Equals("Input 'corr' must be empty."));
        REQUIRE_THROWS_WITH(call("TDL-A", 1, 1, 3.5e9, 1, 1, {}, {}, 0.0, 0.0, no_corr, no_los, {}, {}, {}, {}, 0),
                            Equals("Input 'n_sin' must be at least 1."));
    }
    SECTION("los_matrix")
    {
        REQUIRE_THROWS_WITH(call("TDL-A", 3, 2, 3.5e9, 1, 1, {}, {}, 0.0, 0.0, no_corr, tdl_los23),
                            Equals("Input 'los_matrix' must be empty for 'TDL-A', which has no LOS path."));
        REQUIRE_THROWS_WITH(call("TDL-D", 2, 3, 3.5e9, 1, 1, {}, {}, 0.0, 0.0, no_corr, tdl_los23),
                            Equals("Input 'los_matrix' must be empty or of size [n_rx, n_tx]."));
        arma::cx_mat bad = tdl_los23;
        bad(1, 2) = cplx(NaN, 0.0);
        REQUIRE_THROWS_WITH(call("TDL-D", 3, 2, 3.5e9, 1, 1, {}, {}, 0.0, 0.0, no_corr, bad),
                            Equals("Input 'los_matrix' must hold finite values."));
    }
    SECTION("table inputs, with the messages of the table")
    {
        REQUIRE_THROWS_WITH(call("TDL-A", 1, 1, 3.5e9, 1, 1, {-1e-7}), Equals("Input 'ds_kf' must hold a finite delay spread 'ds' > 0, or NaN."));
        REQUIRE_THROWS_WITH(call("TDL-A", 1, 1, 3.5e9, 1, 1, {NaN, 3.0}), Equals("Input 'ds_kf' must not set 'kf_dB' for 'TDL-A', which has no LOS path."));
        REQUIRE_THROWS_WITH(call("TDL-D", 1, 1, 3.5e9, 1, 1, {NaN, -Inf}, {}, 0.0, 0.0, no_corr, no_los, {}, {}, {}, {}, 32, false),
                            Equals("Input 'ds_kf' gives a 'kf_dB' that makes the fading power infinite with 'normalize' = false."));
        REQUIRE_THROWS_WITH(call("TDL-A", 1, 1, 3.5e9, 1, 1, {}, {}, 0.0, 0.0, no_corr, no_los, {0.0}),
                            Equals("Input 'tx_beam_deg' must be empty or hold 1 or 2 finite widths > 0 in [deg]."));
        REQUIRE_THROWS_WITH(call("TDL-A", 1, 1, 3.5e9, 1, 1, {}, {}, 0.0, 0.0, no_corr, no_los, {}, {1.0, 2.0, 3.0}),
                            Equals("Input 'rx_beam_deg' must be empty or hold 1 or 2 finite widths > 0 in [deg]."));
        REQUIRE_THROWS_WITH(call("TDL-A", 1, 1, 3.5e9, 1, 1, {}, {}, 0.0, 0.0, no_corr, no_los, {}, {}, {10.0, NaN, 0.0}),
                            Equals("Input 'beam_dir_deg' gives a Tx direction, but 'tx_beam_deg' is empty."));
        REQUIRE_THROWS_WITH(call("TDL-A", 1, 1, 3.5e9, 1, 1, {}, {}, 0.0, 0.0, no_corr, no_los, {}, {}, {10.0}),
                            Equals("Input 'beam_dir_deg' must give AOD and EOD together."));
        REQUIRE_THROWS_WITH(call("TDL-A", 1, 1, 3.5e9, 1, 1, {}, {}, 0.0, 0.0, no_corr, no_los, {1.0}, {}, {123.0, NaN, 33.0}),
                            Equals("Inputs 'tx_beam_deg' and 'rx_beam_deg' leave no path with power > 0."));
        REQUIRE_THROWS_WITH(call("TDL-A", 1, 1, 3.5e9, 1, 1, {}, {}, 0.0, 0.0, no_corr, no_los, {}, {}, {}, {1e-6}),
                            Equals("Input 'window' must be empty or hold 2 finite values {start, end} in [s] with 0 <= start <= end."));
        REQUIRE_THROWS_WITH(call("TDL-A", 1, 1, 3.5e9, 1, 1, {}, {}, 0.0, 0.0, no_corr, no_los, {}, {}, {}, {1.0, 2.0}),
                            Equals("Input 'window' leaves no path with power > 0."));
    }
}
