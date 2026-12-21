// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Tests of screen_loss (TR 38.901 v19.5.0 clause 7.6.4.2, blockage model B).
// Oracle: a separate transcription of eqs. (7.6-29) and (7.6-30) with the screen centre rotated into ray coordinates
// (x along the arrival direction, y horizontal across it, z perpendicular to both), the sign rule of Figure
// 7.6.4.2-2 and the sum over the screens in dB; closed forms: a knife edge through the ray gives 6.02 dB; values of a
// separate NumPy evaluation for a human (0.3 x 1.7 m) centred on an NLOS ray; the knife-edge loss J(v) of ITU-R
// P.526 (eq. 31, v > -0.78) for a semi-infinite edge, v = ±2·sqrt(Δ/λ) with the path difference Δ.
// Units: [m], [rad], [Hz], [dB]. Tolerances: 1e-9 dB against the transcription (the same formula, another order of
// operations), 0.01 dB for the knife edge of a finite 1000 km screen, 0.05 dB for the NumPy values printed to 0.1 dB;
// 0.2 dB against J(v) for 0 <= v <= 3 (measured: at most 0.14 dB; the atan form of eq. (7.6-30) is itself an
// approximation of the Fresnel integral).

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_exception.hpp>

#include "quadriga_gbsm.hpp"

#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

using Catch::Matchers::Message;

namespace
{
    const double pi = 3.141592653589793, c0 = 299792458.0, inf = std::numeric_limits<double>::infinity();

    // Loss of one ray by one screen; los: both ends (Tx at distance r along the ray)
    // lbs: last-bounce scatterer of an NLOS or GR ray, which then also uses both ends (source at |lbs - rx|)
    double ref_one(double f, const arma::vec &tx, const arma::vec &rx, double az, double el, const arma::vec &c,
                   double w, double h, bool los, const arma::vec *lbs = nullptr)
    {
        const arma::mat Rz = {{std::cos(az), std::sin(az), 0.0}, {-std::sin(az), std::cos(az), 0.0}, {0.0, 0.0, 1.0}};
        const arma::mat Ry = {{std::cos(el), 0.0, std::sin(el)}, {0.0, 1.0, 0.0}, {-std::sin(el), 0.0, std::cos(el)}};
        const arma::vec p = Ry * Rz * (c - rx); // (x, y, z) in ray coordinates
        const double x = p(0), r = arma::norm((los || lbs == nullptr ? tx : *lbs) - rx), lambda = c0 / f;
        los = los || lbs != nullptr;
        if (x <= 0.0 || (los && x >= r))
            return 0.0;
        auto view = [&](double o, double s) // sum of the two edge terms of one view
        {
            const double e[2] = {o - 0.5 * s, o + 0.5 * s};
            double D[2], dd[2];
            for (int k = 0; k < 2; ++k)
            {
                D[k] = std::sqrt(x * x + e[k] * e[k]);
                dd[k] = los ? D[k] + std::sqrt((r - x) * (r - x) + e[k] * e[k]) - r : D[k] - x;
                D[k] = los ? dd[k] + r : D[k];
            }
            const bool hit = e[0] <= 0.0 && e[1] >= 0.0;
            const int near = (D[0] <= D[1]) ? 0 : 1;
            double F = 0.0;
            for (int k = 0; k < 2; ++k)
            {
                const double sg = (hit || k != near) ? 1.0 : -1.0;
                F += std::atan(sg * 0.5 * pi * std::sqrt(pi / lambda * dd[k])) / pi;
            }
            return F;
        };
        const double a = 1.0 - view(p(2), h) * view(p(1), w);
        return (a > 0.0) ? -20.0 * std::log10(a) : inf;
    }

    arma::vec dir(double az, double el) { return {std::cos(el) * std::cos(az), std::cos(el) * std::sin(az), std::sin(el)}; }
}

TEST_CASE("screen_loss - a human centred on an NLOS ray")
{
    // NumPy evaluation of eqs. (7.6-29), (7.6-30): 1, 2 and 5 m from the UT
    const arma::vec rx = {10.0, -3.0, 1.5}, tx = {0.0, 0.0, 25.0}, fc = {3.5e9, 28e9, 60e9};
    const double az = 0.7, el = 0.25;
    const double expect[3][3] = {{5.1, 3.5, 2.0}, {12.1, 9.5, 6.5}, {15.2, 12.4, 9.0}};
    const double dist[3] = {1.0, 2.0, 5.0};
    for (int i = 0; i < 3; ++i)
    {
        const arma::mat pos = rx + dist[i] * dir(az, el), size = arma::vec{0.3, 1.7};
        const arma::mat L = quadriga_lib::screen_loss(fc, tx, rx, arma::vec{az}, arma::vec{el}, pos, size);
        REQUIRE((L.n_rows == 1 && L.n_cols == 3));
        for (int k = 0; k < 3; ++k)
        {
            INFO("distance " << dist[i] << ", frequency " << fc(k));
            CHECK(std::abs(L(0, k) - expect[k][i]) <= 0.05);
        }
    }
}

TEST_CASE("screen_loss - closed forms: knife edge, behind the ends, far beside, full cover, two screens")
{
    const arma::vec rx = {0.0, 0.0, 1.5}, tx = {50.0, 0.0, 1.5}, fc = {3.5e9};
    const arma::vec az = {0.0}, el = {0.0};
    auto loss = [&](const arma::vec &c, double w, double h, unsigned type = 2)
    {
        return quadriga_lib::screen_loss(fc, tx, rx, az, el, c, arma::vec{w, h}, arma::u32_vec{type})(0, 0);
    };
    // A 1000 km screen whose edge lies on the ray: 20·lg(2) = 6.02 dB, NLOS and LOS (the far edges converge as
    // 1 / sqrt(size): 5.98 dB for 1 km)
    CHECK(std::abs(loss({5.0, 5e5, 1.5}, 1e6, 1e6) - 20.0 * std::log10(2.0)) <= 0.01);
    CHECK(std::abs(loss({5.0, 0.0, 5e5 + 1.5}, 1e6, 1e6, 0) - 20.0 * std::log10(2.0)) <= 0.01);
    // Behind the receiver, and for LOS beyond the transmitter: no loss
    CHECK(loss({-2.0, 0.0, 1.5}, 0.3, 1.7) == 0.0);
    CHECK(loss({60.0, 0.0, 1.5}, 0.3, 1.7, 0) == 0.0);
    CHECK(loss({60.0, 0.0, 1.5}, 0.3, 1.7) > 0.1); // NLOS rays are not limited by the Tx (0.29 dB)
    // Boundaries at 1 mm: in front of / behind the Rx, in front of / beyond the Tx for LOS
    CHECK(loss({1e-3, 0.0, 1.5}, 0.3, 1.7) > 1.0);
    CHECK(loss({-1e-3, 0.0, 1.5}, 0.3, 1.7) == 0.0);
    CHECK(loss({50.0 - 1e-3, 0.0, 1.5}, 0.3, 1.7, 0) > 1.0);
    CHECK(loss({50.0 + 1e-3, 0.0, 1.5}, 0.3, 1.7, 0) == 0.0);
    // Far beside the ray: almost no loss
    CHECK(std::abs(loss({5.0, 40.0, 1.5}, 0.3, 1.7)) < 0.01);
    // A huge screen centred on the ray: about 104 dB (finite screens never block completely)
    CHECK(loss({5.0, 0.0, 1.5}, 1e9, 1e9) > 100.0);
    // Two screens add in dB; no screen gives 0
    const arma::mat c2 = {{3.0, 8.0}, {0.1, -0.4}, {1.6, 1.2}}, s2 = {{0.3, 4.8}, {1.7, 1.4}};
    const double l2 = quadriga_lib::screen_loss(fc, tx, rx, az, el, c2, s2)(0, 0);
    CHECK(std::abs(l2 - loss(c2.col(0), 0.3, 1.7) - loss(c2.col(1), 4.8, 1.4)) <= 1e-9);
    CHECK(quadriga_lib::screen_loss(fc, tx, rx, az, el, arma::mat(3, 0), arma::mat(2, 0))(0, 0) == 0.0);
    CHECK(quadriga_lib::screen_loss(fc, tx, rx, arma::vec(), arma::vec(), c2, s2).n_rows == 0);
    // One screen as rows [1, 3] and [1, 2]
    const arma::vec c1 = c2.col(1), s1 = s2.col(1);
    CHECK(quadriga_lib::screen_loss(fc, tx, rx, az, el, c1.t(), s1.t())(0, 0) == loss(c1, 4.8, 1.4));
}

TEST_CASE("screen_loss - a semi-infinite edge follows the knife-edge loss of ITU-R P.526")
{
    // Ray along +x from the Rx at the origin; a 1000 km screen whose upper edge lies h above the ray (v > 0, the ray
    // passes through the screen) or h below it (v < 0, the ray passes above); NLOS screen at 5 m, LOS (Tx at 50 m)
    // at 20 m
    const double fc = 3.5e9, lambda = c0 / fc, S = 1e6;
    auto J = [](double v) { return 6.9 + 20.0 * std::log10(std::sqrt((v - 0.1) * (v - 0.1) + 1.0) + v - 0.1); };
    for (bool los : {false, true})
        for (double v : {-0.5, 0.0, 0.5, 1.0, 2.0, 3.0})
        {
            const double x = los ? 20.0 : 5.0, r = 50.0, D = 0.25 * v * v * lambda;
            auto delta = [&](double h) { return std::hypot(x, h) - x + (los ? std::hypot(r - x, h) - (r - x) : 0.0); };
            double lo = 0.0, hi = 10.0; // bisection for delta(h) = D
            for (int i = 0; i < 200; ++i)
                (delta(0.5 * (lo + hi)) < D ? lo : hi) = 0.5 * (lo + hi);
            const double h = (v >= 0.0 ? 1.0 : -1.0) * 0.5 * (lo + hi);
            const arma::vec c = {x, 0.0, h - 0.5 * S};
            const double L = quadriga_lib::screen_loss(arma::vec{fc}, arma::vec{r, 0.0, 0.0}, arma::vec{0.0, 0.0, 0.0},
                                                       arma::vec{0.0}, arma::vec{0.0}, c, arma::vec{S, S},
                                                       arma::u32_vec{los ? 0u : 2u})(0, 0);
            INFO((los ? "LOS" : "NLOS") << ", v = " << v << ", loss " << L);
            if (v >= 0.0)
                CHECK(std::abs(L - J(v)) <= 0.2);
            else
                CHECK((L > 1.0 && L < 20.0 * std::log10(2.0) - 2.0)); // the ray is clear: below the 6.02 dB of v = 0
        }
}

TEST_CASE("screen_loss - a LOS ray at a screen edge has a finite loss")
{
    // Horizontal LOS ray with angles from atan2, edges on the ray: the path difference must not round below 0
    std::mt19937 g(7);
    std::uniform_real_distribution<double> U(0.0, 1.0);
    for (int n = 0; n < 500; ++n)
    {
        const arma::vec rx = {100.0 * U(g), 100.0 * U(g), 1.7}, tx = {100.0 * U(g), 100.0 * U(g), 1.7}, d = tx - rx;
        const double az = std::atan2(d(1), d(0)), el = std::atan2(d(2), std::hypot(d(0), d(1)));
        const arma::vec c = rx + U(g) * d + arma::vec{0.0, 0.0, -0.85}; // top edge of a human at the ray height
        const double L = quadriga_lib::screen_loss(arma::vec{28e9}, tx, rx, arma::vec{az}, arma::vec{el}, c,
                                                   arma::vec{0.3, 1.7}, arma::u32_vec{0})(0, 0);
        INFO("geometry " << n);
        REQUIRE((std::isfinite(L) && L >= 0.0 && L < 10.0));
    }
}

TEST_CASE("screen_loss - random rays and screens equal the transcription")
{
    std::mt19937 g(117);
    std::uniform_real_distribution<double> U(0.0, 1.0);
    const arma::vec fc = {2e9, 28e9}, rx = {20.0, 5.0, 1.5}, tx = {-30.0, 60.0, 25.0};
    const arma::uword n_ray = 40, n_scr = 6;
    arma::vec az(n_ray), el(n_ray);
    arma::u32_vec type(n_ray);
    for (arma::uword i = 0; i < n_ray; ++i)
        az(i) = 2.0 * pi * U(g) - pi, el(i) = (U(g) - 0.5) * pi, type(i) = (unsigned)(i % 3);
    const arma::vec d = tx - rx; // ray 0 is the LOS ray
    az(0) = std::atan2(d(1), d(0)), el(0) = std::atan2(d(2), std::hypot(d(0), d(1)));
    arma::mat pos(3, n_scr), size(2, n_scr);
    for (arma::uword s = 0; s < n_scr; ++s)
    {
        // Centres near the rays 0 to 5 at 0.5 to 6 m, offset by up to 1 m, so that rays pass through, beside, above
        const arma::vec o = {U(g) - 0.5, U(g) - 0.5, U(g) - 0.5};
        pos.col(s) = rx + (0.5 + 5.5 * U(g)) * dir(az(s), el(s)) + 2.0 * o;
        size.col(s) = arma::vec{0.2 + 4.0 * U(g), 0.2 + 2.0 * U(g)};
    }
    const arma::mat L = quadriga_lib::screen_loss(fc, tx, rx, az, el, pos, size, type);
    REQUIRE((L.n_rows == n_ray && L.n_cols == 2));
    arma::uword n_pos = 0;
    for (arma::uword i = 0; i < n_ray; ++i)
        for (arma::uword k = 0; k < 2; ++k)
        {
            double e = 0.0;
            for (arma::uword s = 0; s < n_scr; ++s)
                e += type(i) == 0 ? ref_one(fc(k), tx, rx, az(0), el(0), pos.col(s), size(0, s), size(1, s), true) // LOS: from the Tx
                                  : ref_one(fc(k), tx, rx, az(i), el(i), pos.col(s), size(0, s), size(1, s), false);
            INFO("ray " << i << ", frequency " << k);
            CHECK(std::abs(L(i, k) - e) <= 1e-9);
            n_pos += (e > 1.0) ? 1 : 0;
        }
    CHECK(n_pos >= 10); // the draw has real blockage
    // Empty path type: all NLOS
    const arma::mat N = quadriga_lib::screen_loss(fc, tx, rx, az, el, pos, size);
    double e0 = 0.0;
    for (arma::uword s = 0; s < n_scr; ++s)
        e0 += ref_one(fc(0), tx, rx, az(0), el(0), pos.col(s), size(0, s), size(1, s), false);
    CHECK(std::abs(N(0, 0) - e0) <= 1e-9);
}

TEST_CASE("screen_loss - NLOS and GR rays with the last-bounce scatterer as source")
{
    const arma::vec fc = {3.5e9, 28e9}, rx = {0.0, 0.0, 1.5}, tx = {80.0, 40.0, 25.0};
    const arma::vec az = {0.3, 0.3, 0.3}, el = {0.1, 0.1, 0.1};
    const arma::u32_vec type = {2, 1, 0};
    const arma::vec u = dir(0.3, 0.1);
    arma::mat lbs(3, 3);
    lbs.col(0) = rx + 8.0 * u, lbs.col(1) = rx + 1e4 * u, lbs.col(2) = rx + 3.0 * u; // LOS column: ignored
    const arma::mat s = arma::vec{0.3, 1.7};
    for (double d : {2.0, 6.0, 7.9, 8.1, 20.0})
    {
        INFO("screen at " << d << " m");
        const arma::vec c = rx + d * u + arma::vec{0.05, -0.1, 0.2};
        const arma::mat L = quadriga_lib::screen_loss(fc, tx, rx, az, el, c, s, type, lbs);
        const arma::mat T = quadriga_lib::screen_loss(fc, tx, rx, az, el, c, s, type); // TR plane-wave form
        for (arma::uword k = 0; k < 2; ++k)
        {
            const arma::vec l0 = lbs.col(0), l1 = lbs.col(1);
            CHECK(std::abs(L(0, k) - ref_one(fc(k), tx, rx, 0.3, 0.1, c, 0.3, 1.7, false, &l0)) <= 1e-9);
            // 1e-6 dB: the transcription subtracts r - x = 10 km from sqrt((r - x)² + b²) (cancellation, 1e-8 dB)
            CHECK(std::abs(L(1, k) - ref_one(fc(k), tx, rx, 0.3, 0.1, c, 0.3, 1.7, false, &l1)) <= 1e-6);
            CHECK(L(2, k) == T(2, k));                       // LOS keeps the Tx
            CHECK(std::abs(L(1, k) - T(1, k)) <= 0.01);       // a scatterer 10 km away: the TR form
            if (d > 8.0)
                CHECK(L(0, k) == 0.0);                       // beyond the scatterer: no loss
            else
                CHECK(L(0, k) > T(0, k));                    // in front of it: the D2 term adds loss
        }
    }
    // 1 mm in front of and behind the scatterer at 8 m
    for (double d : {8.0 - 1e-3, 8.0 + 1e-3})
    {
        const arma::mat L = quadriga_lib::screen_loss(fc, tx, rx, az, el, arma::vec(rx + d * u), s, type, lbs);
        CHECK((d < 8.0 ? L(0, 1) > 1.0 : L(0, 1) == 0.0));
    }
    // A semi-infinite edge between the Rx and a scatterer at 30 m follows J(v) with v from D1 + D2 - r
    const double lambda = c0 / 3.5e9, S = 1e6, x = 12.0, r = 30.0;
    for (double v : {0.5, 1.0, 2.0})
    {
        const double D = 0.25 * v * v * lambda;
        auto delta = [&](double h) { return std::hypot(x, h) - x + std::hypot(r - x, h) - (r - x); };
        double lo = 0.0, hi = 10.0;
        for (int i = 0; i < 200; ++i)
            (delta(0.5 * (lo + hi)) < D ? lo : hi) = 0.5 * (lo + hi);
        const double h = 0.5 * (lo + hi);
        const double L = quadriga_lib::screen_loss(arma::vec{3.5e9}, arma::vec{0.0, 50.0, 0.0}, arma::vec{0.0, 0.0, 0.0},
                                                   arma::vec{0.0}, arma::vec{0.0}, arma::vec{x, 0.0, h - 0.5 * S},
                                                   arma::vec{S, S}, arma::u32_vec{2}, arma::mat(arma::vec{r, 0.0, 0.0}))(0, 0);
        const double J = 6.9 + 20.0 * std::log10(std::sqrt((v - 0.1) * (v - 0.1) + 1.0) + v - 0.1);
        INFO("v = " << v << ", loss " << L);
        CHECK(std::abs(L - J) <= 0.2);
    }
}

TEST_CASE("screen_loss - input validation")
{
    const arma::vec fc = {3.5e9}, tx = {0.0, 0.0, 25.0}, rx = {10.0, 0.0, 1.5}, a = {0.1, 0.2};
    const arma::mat c = arma::vec{12.0, 0.0, 1.5}, s = arma::vec{0.3, 1.7};
    auto msg = [&](const std::string &m, const arma::vec &f, const arma::mat &T, const arma::mat &R, const arma::vec &az,
                   const arma::vec &el, const arma::mat &C, const arma::mat &S, const arma::u32_vec &t = {})
    { CHECK_THROWS_MATCHES(quadriga_lib::screen_loss(f, T, R, az, el, C, S, t), std::invalid_argument, Message(m)); };
    CHECK_NOTHROW(quadriga_lib::screen_loss(fc, tx, rx, a, a, c, s, arma::u32_vec{0, 1}));
    const double nan_v = std::numeric_limits<double>::quiet_NaN();
    msg("Input 'center_freq' must be finite and > 0.", arma::vec{0.0}, tx, rx, a, a, c, s);
    msg("Input 'center_freq' must be finite and > 0.", arma::vec{nan_v}, tx, rx, a, a, c, s);
    msg("Input 'tx_pos' must have 3 elements.", fc, arma::vec{0.0, 0.0}, rx, a, a, c, s);
    msg("Input 'rx_pos' must be finite.", fc, tx, arma::vec{0.0, nan_v, 0.0}, a, a, c, s);
    msg("Inputs 'aoa' and 'eoa' must have the same number of elements.", fc, tx, rx, a, arma::vec{0.1}, c, s);
    msg("Inputs 'aoa' and 'eoa' must be finite.", fc, tx, rx, arma::vec{0.1, nan_v}, a, c, s);
    msg("Input 'path_type' must have n_ray elements.", fc, tx, rx, a, a, c, s, arma::u32_vec{0});
    msg("Input 'path_type' must be 0, 1 or 2.", fc, tx, rx, a, a, c, s, arma::u32_vec{0, 3});
    msg("Input 'screen_pos' must have 3 rows.", fc, tx, rx, a, a, arma::mat(2, 1, arma::fill::zeros), s);
    msg("Input 'screen_size' must have 2 rows and n_screen columns.", fc, tx, rx, a, a, c, arma::mat(2, 2, arma::fill::ones));
    msg("Input 'screen_pos' must be finite.", fc, tx, rx, a, a, arma::vec{nan_v, 0.0, 0.0}, s);
    msg("Input 'screen_size' must be finite and > 0.", fc, tx, rx, a, a, c, arma::vec{0.3, 0.0});
    CHECK_THROWS_MATCHES(quadriga_lib::screen_loss(fc, tx, rx, a, a, c, s, {}, arma::mat(3, 1, arma::fill::zeros)),
                         std::invalid_argument, Message("Input 'lbs_pos' must have 3 rows and n_ray columns."));
    CHECK_THROWS_MATCHES(quadriga_lib::screen_loss(fc, tx, rx, a, a, c, s, {}, arma::mat{{1.0, nan_v}, {0.0, 0.0}, {0.0, 0.0}}),
                         std::invalid_argument, Message("Input 'lbs_pos' must be finite."));
}

TEST_CASE("screen_loss - a LOS ray arrives from the Tx, whatever its angles say")
{
    // UT moved 5 m from the position of its ray data: the stale LOS angles point beside a person standing 3 m from the UT
    // on the true LOS line; the loss equals that with the true angles
    const arma::vec T = {0.0, 0.0, 25.0}, R = {60.0, 5.0, 1.5}, d = T - R;
    const double az = std::atan2(d(1), d(0)), el = std::asin(d(2) / arma::norm(d));
    const arma::vec P = R + 3.0 / arma::norm(d) * d;
    const arma::mat pos = arma::mat(arma::vec{P(0), P(1), 1.5 + 3.0 * d(2) / arma::norm(d)}), size = arma::mat(arma::vec{0.3, 1.7});
    const arma::u32_vec los = {0};
    const arma::mat good = quadriga_lib::screen_loss({28.0e9}, T, R, arma::vec{az}, arma::vec{el}, pos, size, los);
    const arma::mat stale = quadriga_lib::screen_loss({28.0e9}, T, R, arma::vec{std::atan2(-1.5, -60.0) + 3.14159265358979}, arma::vec{0.3}, pos, size, los);
    CHECK(good(0, 0) > 5.0);
    CHECK(std::abs(stale(0, 0) - good(0, 0)) < 1e-12);
    // An NLOS ray keeps its angles: the same angles as the stale LOS ray miss the screen
    const arma::mat nlos = quadriga_lib::screen_loss({28.0e9}, T, R, arma::vec{std::atan2(-1.5, -60.0) + 3.14159265358979}, arma::vec{0.3}, pos, size, arma::u32_vec{2});
    CHECK(nlos(0, 0) < 1.0);
}
