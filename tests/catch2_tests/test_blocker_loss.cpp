// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Tests of blocker_loss (TR 38.901 clause 7.6.4.1, blockage model A).
// Oracle: eqs. (7.6-22) to (7.6-27) typed in the TR form (zenith angles, the sign table 7.6.4.1-3 as a lookup of its nine
// cells, 1/cos(A) - 1), independent of the implementation.

#include <catch2/catch_test_macros.hpp>

#include "quadriga_gbsm.hpp"

#include <cmath>
#include <string>

namespace
{
const double pi = 3.141592653589793, deg = pi / 180.0, c0 = 299792458.0;

// Loss of one blocker in the TR form; all angles in degrees, zenith = 90 - elevation; with a source at D (the edge at
// distance r and lateral offset r tan A: path difference r / cos A + sqrt((D - r)^2 + (r tan A)^2) - D), D = 0: plane wave
double tr_loss(double fc, double phi_aoa, double theta_zoa, double phi_k, double theta_k, double x, double y, double r, double D = 0.0)
{
    double dphi = std::fmod(phi_aoa - phi_k + 540.0, 360.0) - 180.0, dth = theta_zoa - theta_k;
    if (!(std::abs(dphi) < x && std::abs(dth) < y))
        return 0.0;
    const int row = dphi > x / 2 ? 0 : (dphi > -x / 2 ? 1 : 2), col = dth <= -y / 2 ? 0 : (dth <= y / 2 ? 1 : 2);
    // Table 7.6.4.1-3: (A1, A2) signs by row, (Z1, Z2) signs by column
    const double sA[3][2] = {{-1, 1}, {1, 1}, {1, -1}}, sZ[3][2] = {{1, -1}, {1, 1}, {-1, 1}};
    const double A1 = dphi - x / 2, A2 = dphi + x / 2, Z1 = dth - y / 2, Z2 = dth + y / 2, lambda = c0 / fc;
    auto F = [&](double a, double s)
    {
        const double d = D > 0.0 ? r / std::cos(a * deg) + std::sqrt((D - r) * (D - r) + std::pow(r * std::tan(a * deg), 2)) - D
                                 : r * (1.0 / std::cos(a * deg) - 1.0);
        return std::atan(s * pi / 2 * std::sqrt(pi / lambda * d)) / pi;
    };
    return -20.0 * std::log10(1.0 - (F(A1, sA[row][0]) + F(A2, sA[row][1])) * (F(Z1, sZ[col][0]) + F(Z2, sZ[col][1])));
}

double one(double fc, double aoa_deg, double eoa_deg, const arma::mat &B, const arma::vec &self = {}, double heading = 0.0,
           const arma::vec &src = {})
{
    return quadriga_lib::blocker_loss({fc}, arma::vec{aoa_deg * deg}, arma::vec{eoa_deg * deg}, B, self, heading, src)(0, 0);
}

arma::mat blk(double az, double el, double x, double y, double r) { return arma::mat({az * deg, el * deg, x * deg, y * deg, r}).t(); }
} // namespace

TEST_CASE("blocker_loss - the nine cells of the sign table against the TR form")
{
    const double fc = 28e9, az = 30.0, el = 0.0, x = 10.0, y = 5.0, r = 10.0;
    const arma::mat B = blk(az, el, x, y, r);
    for (double dp : {-7.5, 1.0, 7.5})     // rows: beyond -x/2, inside, beyond +x/2
        for (double de : {-3.5, 1.0, 3.5}) // elevation; zenith difference = -de
        {
            const double ref = tr_loss(fc, az + dp, 90.0 - (el + de), az, 90.0 - el, x, y, r);
            const double got = one(fc, az + dp, el + de, B);
            CHECK(ref > 0.0);
            CHECK(std::abs(got - ref) <= 1e-10 * ref);
        }
    // Wide InH-like region at 2 m
    const arma::mat C = blk(-100.0, 5.0, 40.0, 12.0, 2.0);
    for (double dp : {-35.0, -3.0, 25.0})
        for (double de : {-9.0, 0.5, 8.0})
        {
            const double ref = tr_loss(3.5e9, -100.0 + dp, 85.0 - de, -100.0, 85.0, 40.0, 12.0, 2.0);
            CHECK(std::abs(one(3.5e9, -100.0 + dp, 5.0 + de, C) - ref) <= 1e-10 * ref);
        }
}

TEST_CASE("blocker_loss - cut-off at the full span, azimuth wrap, sums and frequency")
{
    const double fc = 28e9;
    const arma::mat B = blk(30.0, 0.0, 10.0, 5.0, 10.0);
    CHECK(one(fc, 30.0 + 10.0 - 1e-7, 0.0, B) > 0.0);
    CHECK(one(fc, 30.0 + 10.0 + 1e-7, 0.0, B) == 0.0);
    CHECK(one(fc, 30.0 - 10.0 - 1e-7, 0.0, B) == 0.0);
    CHECK(one(fc, 30.0, 5.0 - 1e-7, B) > 0.0);
    CHECK(one(fc, 30.0, 5.0 + 1e-7, B) == 0.0);
    CHECK(one(fc, 30.0, 0.0, B) > 5.0); // center of the shadow

    // Across +-180 degrees: the same offsets as at 0 degrees
    const arma::mat W = blk(176.0, 0.0, 10.0, 5.0, 10.0), Z = blk(-4.0, 0.0, 10.0, 5.0, 10.0);
    for (double d : {-6.0, -1.0, 4.0, 8.0})
        CHECK(std::abs(one(fc, 176.0 + d - (176.0 + d > 180.0 ? 360.0 : 0.0), 1.0, W) - one(fc, -4.0 + d, 1.0, Z)) <= 1e-9);

    // Two blockers add in dB; no blockers give 0
    const arma::mat B2 = arma::join_rows(B, blk(34.0, 1.0, 8.0, 5.0, 10.0));
    CHECK(std::abs(one(fc, 33.0, 0.5, B2) - one(fc, 33.0, 0.5, B) - one(fc, 33.0, 0.5, B2.col(1))) <= 1e-12);
    CHECK(one(fc, 33.0, 0.5, arma::mat()) == 0.0);

    // Several frequencies: one column each; deeper shadow at the higher frequency
    const arma::mat L = quadriga_lib::blocker_loss({3.5e9, 28e9}, arma::vec{30.0 * deg}, arma::vec{0.0}, B);
    CHECK(L.n_rows == 1);
    CHECK(L.n_cols == 2);
    CHECK(L(0, 1) > L(0, 0));
    CHECK(std::abs(L(0, 0) - one(3.5e9, 30.0, 0.0, B)) <= 1e-12);
}

TEST_CASE("blocker_loss - self-blocking turns with the heading only")
{
    const arma::vec portrait = {260.0 * deg, -10.0 * deg, 120.0 * deg, 80.0 * deg}, landscape = {40.0 * deg, -20.0 * deg, 160.0 * deg, 75.0 * deg};
    const arma::mat none;
    CHECK(one(3.5e9, 260.0, -10.0, none, portrait) == 30.0);
    CHECK(one(3.5e9, 260.0 + 59.0, -10.0 + 39.0, none, portrait) == 30.0);
    CHECK(one(3.5e9, 260.0 + 61.0, -10.0, none, portrait) == 0.0);
    CHECK(one(3.5e9, 260.0, -10.0 - 41.0, none, portrait) == 0.0);
    CHECK(one(3.5e9, 40.0, -20.0, none, landscape) == 30.0);
    CHECK(one(3.5e9, 40.0 - 79.0, -20.0 + 37.0, none, landscape) == 30.0);
    CHECK(one(3.5e9, 40.0 - 81.0, -20.0, none, landscape) == 0.0);
    CHECK(one(3.5e9, 40.0 + 180.0, -20.0, none) == 0.0);
    // Heading and arrival azimuth turned together: the same loss
    for (double h : {-170.0, -35.0, 90.0, 333.0})
        for (double a : {205.0, 255.0, 300.0, 330.0}) // inside and outside, away from the edges at 200 and 320
            CHECK(one(3.5e9, a + h, -10.0, none, portrait, h * deg) == one(3.5e9, a, -10.0, none, portrait));
    // Self-blocking adds 30 dB to the blockers
    const arma::mat B = blk(260.0, -10.0, 10.0, 5.0, 10.0);
    CHECK(std::abs(one(28e9, 262.0, -9.0, B, portrait) - one(28e9, 262.0, -9.0, B) - 30.0) <= 1e-12);
}

TEST_CASE("blocker_loss - distance to the source")
{
    const double fc = 28e9;
    const arma::mat B = blk(30.0, 0.0, 10.0, 5.0, 10.0);
    const arma::vec inf = {arma::datum::inf};
    for (double d : {-7.0, 0.0, 3.0})
    {
        const double tr = one(fc, 30.0 + d, 1.0, B);
        CHECK(std::abs(one(fc, 30.0 + d, 1.0, B, {}, 0.0, inf) - tr) <= 1e-12 * tr);
        CHECK(std::abs(one(fc, 30.0 + d, 1.0, B, {}, 0.0, arma::vec{1e9}) - tr) <= 1e-6 * tr);
        CHECK(one(fc, 30.0 + d, 1.0, B, {}, 0.0, arma::vec{10.0}) == 0.0); // blocker at the source
        CHECK(one(fc, 30.0 + d, 1.0, B, {}, 0.0, arma::vec{5.0}) == 0.0);  // blocker beyond the source
        CHECK(std::abs(one(fc, 30.0 + d, 1.0, B, {}, 0.0, arma::vec{12.0}) - tr) > 1e-3);
        for (double D : {12.0, 25.0, 300.0}) // independent values at finite source distances
        {
            const double ref = tr_loss(fc, 30.0 + d, 90.0 - 1.0, 30.0, 90.0, 10.0, 5.0, 10.0, D);
            CHECK(std::abs(one(fc, 30.0 + d, 1.0, B, {}, 0.0, arma::vec{D}) - ref) <= 1e-9 * ref);
        }
    }
}

TEST_CASE("blocker_loss - input validation")
{
    const arma::mat B = blk(30.0, 0.0, 10.0, 5.0, 10.0);
    const arma::vec a = {0.1}, e = {0.0};
    auto msg = [&](auto f)
    {
        try
        {
            f();
        }
        catch (const std::invalid_argument &x)
        {
            return std::string(x.what());
        }
        return std::string();
    };
    CHECK(msg([&] { quadriga_lib::blocker_loss({0.0}, a, e, B); }) == "Input 'center_freq' must be finite and > 0.");
    CHECK(msg([&] { quadriga_lib::blocker_loss({1e9}, a, arma::vec{0.0, 0.0}, B); }) == "Inputs 'aoa' and 'eoa' must have the same number of elements.");
    CHECK(msg([&] { quadriga_lib::blocker_loss({1e9}, a, e, arma::mat(4, 1, arma::fill::ones)); }) == "Input 'blockers' must have 5 rows.");
    CHECK(msg([&] { quadriga_lib::blocker_loss({1e9}, a, e, blk(0.0, 0.0, 60.0, 5.0, 1.0)); }) == "Input 'blockers': width and height must be > 0 and < 60 degrees.");
    CHECK(msg([&] { quadriga_lib::blocker_loss({1e9}, a, e, blk(0.0, 0.0, 10.0, 0.0, 1.0)); }) == "Input 'blockers': width and height must be > 0 and < 60 degrees.");
    CHECK(msg([&] { quadriga_lib::blocker_loss({1e9}, a, e, blk(0.0, 0.0, 10.0, 5.0, 0.0)); }) == "Input 'blockers': the distance must be > 0.");
    CHECK(msg([&] { quadriga_lib::blocker_loss({1e9}, a, e, B, {1.0, 2.0, 3.0}); }) == "Input 'self_region' must be empty or have 4 finite entries.");
    CHECK(msg([&] { quadriga_lib::blocker_loss({1e9}, a, e, B, {0.0, 0.0, 7.0, 1.0}); }) == "Input 'self_region': width must be in (0, 360] and height in (0, 180] degrees.");
    CHECK(msg([&] { quadriga_lib::blocker_loss({1e9}, a, e, B, {}, NAN); }) == "Input 'heading' must be finite.");
    CHECK(msg([&] { quadriga_lib::blocker_loss({1e9}, a, e, B, {}, 0.0, arma::vec{1.0, 2.0}); }) == "Input 'src_dist' must be empty or have n_dir elements.");
    CHECK(msg([&] { quadriga_lib::blocker_loss({1e9}, a, e, B, {}, 0.0, arma::vec{0.0}); }) == "Input 'src_dist' must be > 0 (Inf allowed).");
    CHECK(msg([&] { quadriga_lib::blocker_loss({1e9}, a, e, B, {}, 0.0, arma::vec{NAN}); }) == "Input 'src_dist' must be > 0 (Inf allowed).");
    // One blocker as [1, 5]
    CHECK(quadriga_lib::blocker_loss({28e9}, a, e, B.t())(0, 0) == quadriga_lib::blocker_loss({28e9}, a, e, B)(0, 0));
}
