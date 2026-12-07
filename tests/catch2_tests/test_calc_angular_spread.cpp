// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Tests of quadriga_lib::calc_angular_spread: azimuth and elevation spreads, the mean-direction orientation
// (heading, tilt, bank) and the rotated path angles phi and theta, for symmetric path pairs with closed-form
// spreads, variable path counts, wrapping, quantization, float, the optional outputs and input validation. The spread
// definitions are compared with closed forms and with a search over the shifts of TR 25.996.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include "quadriga_tools.hpp"
#include "quadriga_arrayant.hpp"
#include "qd_test_flags.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <random>
#include <string>
#include <utility>

static const std::vector<std::string> as_definitions = {"rms", "25.996", "38.901"};

// Azimuth spread in rad of one CIR without wrapping
static double azimuth_spread(const arma::vec &az, const arma::vec &pw, const std::string &definition, double quantize_deg = 0.0)
{
    std::vector<arma::vec> a = {az}, e = {arma::vec(az.n_elem, arma::fill::zeros)}, p = {pw};
    arma::vec as;
    quadriga_lib::calc_angular_spread<double>(a, e, p, definition, &as, nullptr, nullptr, nullptr, nullptr, {}, quantize_deg);
    return as(0);
}

// Spread in rad of TR 25.996 Annex A, with n_shift common shifts of the angles instead of all
static double spread_25996_search(const arma::vec &az, const arma::vec &pw, int n_shift)
{
    const double two_pi = 2.0 * arma::datum::pi;
    auto wrap = [two_pi](double x) { return x - two_pi * std::floor(x / two_pi); }; // To [0, 2 pi)
    const arma::vec p = pw / arma::accu(pw);
    double best = INFINITY;
    for (int s = 0; s < n_shift; ++s)
    {
        double mean = 0.0, var = 0.0;
        for (arma::uword i = 0; i < az.n_elem; ++i)
            mean += p(i) * wrap(az(i) + two_pi * s / n_shift);
        for (arma::uword i = 0; i < az.n_elem; ++i)
        {
            const double d = wrap(wrap(az(i) + two_pi * s / n_shift) - mean + arma::datum::pi) - arma::datum::pi;
            var += p(i) * d * d;
        }
        best = std::min(best, var);
    }
    return std::sqrt(best);
}

TEST_CASE("calc_angular_spread - Single path returns zero spread")
{
    std::vector<arma::vec> az(1), el(1), powers(1);
    az[0] = {0.5};
    el[0] = {0.3};
    powers[0] = {1.0};

    arma::vec as, es;
    arma::mat orient;

    quadriga_lib::calc_angular_spread<double>(az, el, powers, "rms", &as, &es, &orient, nullptr, nullptr, {"rotate", "bank"});

    REQUIRE(as.n_elem == 1);
    REQUIRE(es.n_elem == 1);
    CHECK(as(0) < 1e-10);
    CHECK(es(0) < 1e-10);
    CHECK(std::abs(orient(2, 0) - 0.5) < 1e-10);  // heading ~ azimuth
    CHECK(std::abs(orient(1, 0) + 0.3) < 1e-10);  // tilt = -elevation (a positive tilt points down)
}

TEST_CASE("calc_angular_spread - Two symmetric azimuth paths")
{
    std::vector<arma::vec> az(1), el(1), powers(1);
    az[0] = {0.1, -0.1};
    el[0] = {0.0, 0.0};
    powers[0] = {1.0, 1.0};

    arma::vec as, es;
    arma::mat orient;

    quadriga_lib::calc_angular_spread<double>(az, el, powers, "rms", &as, &es, &orient, nullptr, nullptr, {"rotate", "bank"});

    CHECK(std::abs(as(0) - 0.1) < 1e-6);
    CHECK(es(0) < 1e-6);
    CHECK(std::abs(orient(2, 0)) < 1e-6);
}

TEST_CASE("calc_angular_spread - Two symmetric elevation paths")
{
    std::vector<arma::vec> az(1), el(1), powers(1);
    az[0] = {0.0, 0.0};
    el[0] = {0.2, -0.2};
    powers[0] = {1.0, 1.0};

    arma::vec as, es;
    arma::mat orient;
    std::vector<arma::vec> phi, theta;

    quadriga_lib::calc_angular_spread<double>(az, el, powers, "rms", &as, &es, &orient, &phi, &theta, {"rotate", "bank"});

    REQUIRE(phi.size() == 1);
    REQUIRE(phi[0].n_elem == 2);

    // After bank rotation, AS >= ES
    CHECK(as(0) >= es(0) - 1e-6);
    // Total angular extent preserved
    double total = std::sqrt(as(0) * as(0) + es(0) * es(0));
    CHECK(std::abs(total - 0.2) < 1e-4);
}

TEST_CASE("calc_angular_spread - Pole paths (near zenith)")
{
    std::vector<arma::vec> az(1), el(1), powers(1);
    az[0] = {0.0, 1.5707963, 3.1415927, -1.5707963};
    el[0] = {1.4, 1.4, 1.4, 1.4};
    powers[0] = {1.0, 1.0, 1.0, 1.0};

    arma::vec as, es;
    quadriga_lib::calc_angular_spread<double>(az, el, powers, "rms", &as, &es, nullptr, nullptr, nullptr, {"rotate", "bank"});

    CHECK(as(0) < 0.5);
    CHECK(es(0) < 0.5);
}

TEST_CASE("calc_angular_spread - Variable path counts per CIR")
{
    std::vector<arma::vec> az(3), el(3), powers(3);
    az[0] = {0.1, -0.1};                    // 2 paths
    el[0] = {0.0, 0.0};
    powers[0] = {1.0, 1.0};
    az[1] = {0.2, -0.2, 0.0};              // 3 paths
    el[1] = {0.0, 0.0, 0.0};
    powers[1] = {1.0, 1.0, 1.0};
    az[2] = {1.0, -1.0, 0.5, -0.5, 0.0};  // 5 paths
    el[2] = {0.0, 0.0, 0.0, 0.0, 0.0};
    powers[2] = {1.0, 1.0, 1.0, 1.0, 1.0};

    arma::vec as, es;
    std::vector<arma::vec> phi, theta;

    quadriga_lib::calc_angular_spread(az, el, powers, "rms", &as, &es,
                                      (arma::mat *)nullptr, &phi, &theta, {"rotate", "bank"});

    REQUIRE(as.n_elem == 3);
    REQUIRE(phi.size() == 3);
    CHECK(phi[0].n_elem == 2);
    CHECK(phi[1].n_elem == 3);
    CHECK(phi[2].n_elem == 5);
    CHECK(as(0) < as(1));
    CHECK(as(1) < as(2));
}

TEST_CASE("calc_angular_spread - No bank angle calculation")
{
    std::vector<arma::vec> az(1), el(1), powers(1);
    az[0] = {0.0, 0.0};
    el[0] = {0.2, -0.2};
    powers[0] = {1.0, 1.0};

    arma::vec as_bank, es_bank, as_nobank, es_nobank;
    arma::mat orient_bank, orient_nobank;

    quadriga_lib::calc_angular_spread(az, el, powers, "rms", &as_bank, &es_bank, &orient_bank,
                                      (std::vector<arma::vec> *)nullptr,
                                      (std::vector<arma::vec> *)nullptr,
                                      {"rotate", "bank"});
    quadriga_lib::calc_angular_spread(az, el, powers, "rms", &as_nobank, &es_nobank, &orient_nobank,
                                      (std::vector<arma::vec> *)nullptr,
                                      (std::vector<arma::vec> *)nullptr,
                                      "rotate");

    CHECK(std::abs(orient_nobank(0, 0)) < 1e-10); // bank = 0 when disabled
    CHECK(as_bank(0) >= as_nobank(0) - 1e-6);
}

TEST_CASE("calc_angular_spread - Without wrapping")
{
    std::vector<arma::vec> az(1), el(1), powers(1);
    az[0] = {0.1, -0.1, 0.05};
    el[0] = {0.2, -0.2, 0.0};
    powers[0] = {1.0, 1.0, 1.0};

    arma::vec as_wrap, es_wrap, as_raw, es_raw;
    arma::mat orient_raw;
    std::vector<arma::vec> phi_raw, theta_raw;

    quadriga_lib::calc_angular_spread<double>(az, el, powers, "rms", &as_wrap, &es_wrap, nullptr, nullptr, nullptr, {"rotate", "bank"});
    quadriga_lib::calc_angular_spread(az, el, powers, "rms", &as_raw, &es_raw, &orient_raw,
                                      &phi_raw, &theta_raw, {});

    // Orientation should be zero without wrapping
    CHECK(std::abs(orient_raw(0, 0)) < 1e-10);
    CHECK(std::abs(orient_raw(1, 0)) < 1e-10);
    CHECK(std::abs(orient_raw(2, 0)) < 1e-10);

    // phi/theta should equal the input az/el
    REQUIRE(phi_raw.size() == 1);
    CHECK(arma::approx_equal(phi_raw[0], az[0], "absdiff", 1e-14));
    CHECK(arma::approx_equal(theta_raw[0], el[0], "absdiff", 1e-14));
}

TEST_CASE("calc_angular_spread - Quantization groups nearby paths")
{
    std::vector<arma::vec> az(1), el(1), powers(1);
    az[0] = {0.0, 0.01};
    el[0] = {0.0, 0.0};
    powers[0] = {1.0, 1.0};

    arma::vec as_raw, as_quant;

    quadriga_lib::calc_angular_spread(az, el, powers, "rms", &as_raw,
                                      (arma::vec *)nullptr, (arma::mat *)nullptr,
                                      (std::vector<arma::vec> *)nullptr,
                                      (std::vector<arma::vec> *)nullptr,
                                      {"rotate", "bank"}, 0.0);
    quadriga_lib::calc_angular_spread(az, el, powers, "rms", &as_quant,
                                      (arma::vec *)nullptr, (arma::mat *)nullptr,
                                      (std::vector<arma::vec> *)nullptr,
                                      (std::vector<arma::vec> *)nullptr,
                                      {"rotate", "bank"}, 3.0);

    CHECK(as_quant(0) <= as_raw(0) + 1e-8);
}

// The deviations lie on an edge between two bins. Their rounding decides which one a path gets, so both are allowed,
// but each path must be in exactly one of them.
TEST_CASE("calc_angular_spread - Deviations on a bin edge are in exactly one bin")
{
    const double deg = arma::datum::pi / 180.0;
    const std::vector<std::pair<double, double>> cases = {// quantize_deg, azimuth +/- x in deg
                                                          {10.0, 25.0}, {10.0, 55.0}, {10.0, 65.0}, {10.0, 75.0}, {10.0, 85.0}, {0.5, 1.25}, {0.5, 2.75}};
    for (const auto &[q, x] : cases)
    {
        std::vector<arma::vec> az = {{-x * deg, x * deg}}, el = {{0.0, 0.0}}, pw = {{1.0, 1.0}};
        arma::vec as;
        quadriga_lib::calc_angular_spread<double>(az, el, pw, "rms", &as, nullptr, nullptr, nullptr, nullptr, {}, q);

        const double lo = x - 0.5 * q, hi = x + 0.5 * q; // The two bins next to the edge
        double err = INFINITY;                           // Distance to the closest allowed result in rad
        for (double s : {lo, std::sqrt(0.5 * (lo * lo + hi * hi)), hi})
            err = std::min(err, std::abs(as(0) - s * deg));
        INFO("quantize_deg " << q << ", x " << x << ", spread " << as(0) / deg << " deg");
        CHECK(err < 1.0e-9);
    }
}

// The last bin is the first multiple of quantize_deg at or above 180 deg. It also holds the deviations in the bin at or
// below -180 deg. With a step of 7 deg, the last bin is at 182 deg and the lowest one at -175 deg; steps that divide
// 180 deg have the last bin at 180 deg. The strong path at 0 deg keeps the mean at 0 deg.
TEST_CASE("calc_angular_spread - Last bin of quantize_deg")
{
    const double deg = arma::datum::pi / 180.0;
    const double cases[][3] = {// quantize_deg, azimuth +/- x, bin, all in deg
                               {7.0, 179.0, 182.0},
                               {7.0, 177.0, 175.0},
                               {10.0, 179.0, 180.0},
                               {1.44, 179.7, 180.0},
                               {0.72, 179.8, 180.0},
                               {0.8, 179.8, 180.0}};
    for (const auto &c : cases)
    {
        const double q = c[0], x = c[1], bin = c[2];
        std::vector<arma::vec> az = {{0.0, x * deg, -x * deg}}, el = {{0.0, 0.0, 0.0}}, pw = {{0.6, 0.2, 0.2}};
        arma::vec as;
        quadriga_lib::calc_angular_spread<double>(az, el, pw, "rms", &as, nullptr, nullptr, nullptr, nullptr, {}, q);
        INFO("quantize_deg " << q << ", x " << x << ", spread " << as(0) / deg << " deg");
        CHECK(std::abs(as(0) - std::sqrt(0.4) * bin * deg) < 1.0e-9);

        // The spread is near 2 rad; the bound is a few roundings of a float
        std::vector<arma::fvec> azf = {arma::conv_to<arma::fvec>::from(az[0])}, elf = {{0.0f, 0.0f, 0.0f}}, pwf = {{0.6f, 0.2f, 0.2f}};
        arma::fvec asf;
        quadriga_lib::calc_angular_spread<float>(azf, elf, pwf, "rms", &asf, nullptr, nullptr, nullptr, nullptr, {}, q);
        INFO("float spread " << asf(0) / deg << " deg");
        CHECK(std::abs((double)asf(0) - std::sqrt(0.4) * bin * deg) < 1.0e-6);
    }
}

TEST_CASE("calc_angular_spread - Wrap-around at +/- pi")
{
    std::vector<arma::vec> az(1), el(1), powers(1);
    az[0] = {3.0, -3.0};
    el[0] = {0.0, 0.0};
    powers[0] = {1.0, 1.0};

    arma::vec as, es;
    quadriga_lib::calc_angular_spread<double>(az, el, powers, "rms", &as, &es, nullptr, nullptr, nullptr, {"rotate", "bank"});

    double gap = 2.0 * (3.14159265358979 - 3.0);
    CHECK(as(0) < gap);
    CHECK(as(0) > 0.0);
}

TEST_CASE("calc_angular_spread - Float precision")
{
    std::vector<arma::fvec> az(1), el(1), powers(1);
    az[0] = {0.1f, -0.1f, 0.0f};
    el[0] = {0.0f, 0.0f, 0.0f};
    powers[0] = {1.0f, 1.0f, 2.0f};

    arma::fvec as, es;
    quadriga_lib::calc_angular_spread<float>(az, el, powers, "rms", &as, &es, nullptr, nullptr, nullptr, {"rotate", "bank"});

    REQUIRE(as.n_elem == 1);
    CHECK(as(0) > 0.0f);
    CHECK(es(0) < 0.01f);
}

TEST_CASE("calc_angular_spread - Output shapes and valid ranges")
{
    std::vector<arma::vec> az(1), el(1), powers(1);
    az[0] = {0.3, -0.2, 0.1, -0.4, 0.0};
    el[0] = {0.1, -0.1, 0.05, -0.05, 0.0};
    powers[0] = {1.0, 1.0, 1.0, 1.0, 1.0};

    arma::vec as, es;
    arma::mat orient;
    std::vector<arma::vec> phi, theta;

    quadriga_lib::calc_angular_spread<double>(az, el, powers, "rms", &as, &es, &orient, &phi, &theta, {"rotate", "bank"});

    REQUIRE(as.n_elem == 1);
    REQUIRE(es.n_elem == 1);
    REQUIRE(orient.n_rows == 3);
    REQUIRE(orient.n_cols == 1);
    REQUIRE(phi.size() == 1);
    REQUIRE(phi[0].n_elem == 5);
    REQUIRE(theta.size() == 1);
    REQUIRE(theta[0].n_elem == 5);

    for (arma::uword i = 0; i < 5; i++)
    {
        CHECK(phi[0](i) >= -3.15);
        CHECK(phi[0](i) <= 3.15);
        CHECK(theta[0](i) >= -1.58);
        CHECK(theta[0](i) <= 1.58);
    }
}

TEST_CASE("calc_angular_spread - Error on empty input")
{
    std::vector<arma::vec> az, el, powers;
    arma::vec as;
    CHECK_THROWS_AS(quadriga_lib::calc_angular_spread(az, el, powers, "rms", &as),
                    std::invalid_argument);
}

TEST_CASE("calc_angular_spread - Error on mismatched vector sizes")
{
    std::vector<arma::vec> az(2), el(1), powers(2);
    az[0] = {0.1};
    az[1] = {0.2};
    el[0] = {0.0};
    powers[0] = {1.0};
    powers[1] = {1.0};

    arma::vec as;
    CHECK_THROWS_AS(quadriga_lib::calc_angular_spread(az, el, powers, "rms", &as),
                    std::invalid_argument);
}

TEST_CASE("calc_angular_spread - Error on mismatched path count within CIR")
{
    std::vector<arma::vec> az(1), el(1), powers(1);
    az[0] = {0.1, 0.2};
    el[0] = {0.0};         // Length mismatch
    powers[0] = {1.0, 1.0};

    arma::vec as;
    CHECK_THROWS_AS(quadriga_lib::calc_angular_spread(az, el, powers, "rms", &as),
                    std::invalid_argument);
}

TEST_CASE("calc_angular_spread - Error on an unknown flag")
{
    std::vector<arma::vec> az(1), el(1), powers(1);
    az[0] = {0.1}, el[0] = {0.0}, powers[0] = {1.0};
    arma::vec as;
    CHECK_THROWS_WITH(quadriga_lib::calc_angular_spread<double>(az, el, powers, "rms", &as, nullptr, nullptr, nullptr, nullptr, "nosuchflag"),
                      "Input 'flags' has the unknown flag 'nosuchflag'; allowed: 'rotate', 'bank'.");
}

TEST_CASE("calc_angular_spread - Selective outputs (nullptr)")
{
    std::vector<arma::vec> az(1), el(1), powers(1);
    az[0] = {0.1, -0.1, 0.0};
    el[0] = {0.0, 0.0, 0.0};
    powers[0] = {1.0, 1.0, 1.0};

    arma::vec as;
    quadriga_lib::calc_angular_spread<double>(az, el, powers, "rms", &as,
                                              (arma::vec *)nullptr,
                                              (arma::mat *)nullptr,
                                              (std::vector<arma::vec> *)nullptr,
                                              (std::vector<arma::vec> *)nullptr,
                                              {"rotate", "bank"}, 0.0);
    CHECK(as(0) > 0.0);
}

TEST_CASE("calc_angular_spread - quantize_deg must be 0 or a finite value >= 1e-3 deg")
{
    std::vector<arma::vec> az = {{0.1, 0.2}}, el = {{0.0, 0.05}}, pw = {{1.0, 1.0}};
    arma::vec as;
    auto run = [&](double q, bool wrap)
    {
        quadriga_lib::calc_angular_spread<double>(az, el, pw, "rms", &as, nullptr, nullptr, nullptr, nullptr, qdt_flags({{"rotate", wrap}, {"bank", true}}), q);
    };
    for (bool wrap : {true, false})
    {
        INFO("wrapping " << wrap);
        for (double q : {1.0e-8, 9.99e-4, -1.0, -1.0e-8, (double)NAN, (double)INFINITY, -(double)INFINITY})
        {
            INFO("quantize_deg " << q);
            CHECK_THROWS_AS(run(q, wrap), std::invalid_argument);
        }
        CHECK_NOTHROW(run(0.0, wrap));
        CHECK_NOTHROW(run(1.0e-3, wrap));
        CHECK(std::isfinite(as(0)));
        CHECK_NOTHROW(run(400.0, wrap));
    }
    std::vector<arma::fvec> azf = {{0.1f, 0.2f}}, elf = {{0.0f, 0.05f}}, pwf = {{1.0f, 1.0f}};
    arma::fvec asf;
    CHECK_THROWS_AS(quadriga_lib::calc_angular_spread<float>(azf, elf, pwf, "rms", &asf, nullptr, nullptr, nullptr, nullptr,
                                                             {"rotate", "bank"}, 1.0e-8f),
                    std::invalid_argument);
    CHECK_NOTHROW(quadriga_lib::calc_angular_spread<float>(azf, elf, pwf, "rms", &asf, nullptr, nullptr, nullptr, nullptr,
                                                           {"rotate", "bank"}, 1.0e-3f));
}

TEST_CASE("calc_angular_spread - Defaults: wrapping off, bank angle off (as in MATLAB and Python)")
{
    std::vector<arma::vec> az = {{0.1, 2.9, -3.0}}, el = {{0.1, -0.2, 0.3}}, pw = {{1.0, 0.8, 0.5}};
    arma::vec as, es, as0, es0;
    arma::mat orient;
    quadriga_lib::calc_angular_spread<double>(az, el, pw, "rms", &as, &es, &orient);
    quadriga_lib::calc_angular_spread<double>(az, el, pw, "rms", &as0, &es0, nullptr, nullptr, nullptr, {});
    CHECK(as(0) == as0(0));
    CHECK(es(0) == es0(0));
    CHECK(std::abs(as(0) - 1.627282) < 1.0e-6); // MATLAB / Python default result on this input
    CHECK(std::abs(es(0) - 0.190512) < 1.0e-6);
    CHECK(arma::all(arma::vectorise(orient) == 0.0)); // no rotation without wrapping
}

TEST_CASE("calc_angular_spread - outputs that alias inputs")
{
    std::vector<arma::vec> az = {arma::vec({0.1, -0.1, 0.3})}, el = {arma::vec({0.0, 0.1, -0.1})}, pw = {arma::vec({1.0, 1.0, 0.5})};
    arma::vec as, es;
    arma::mat orient;
    std::vector<arma::vec> phi, theta;
    CHECK_NOTHROW(quadriga_lib::calc_angular_spread(az, el, pw, "rms", &as, &es, &orient, &phi, &theta, "rotate"));

    auto az2 = az;
    CHECK_THROWS_AS(quadriga_lib::calc_angular_spread(az2, el, pw, "rms", &as, &es, &orient, &az2, &theta, "rotate"), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::calc_angular_spread(az, el, pw, "rms", &as, &es, &orient, &phi, &phi, "rotate"), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::calc_angular_spread(az, el, pw, "rms", &as, &as), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::calc_angular_spread(az2, el, pw, "rms", &az2[0]), std::invalid_argument);
    CHECK(arma::approx_equal(az2[0], az[0], "absdiff", 0.0));

    arma::vec view(orient.memptr(), 1, false, true);
    CHECK_THROWS_AS(quadriga_lib::calc_angular_spread(az, el, pw, "rms", &view, (arma::vec *)nullptr, &orient), std::invalid_argument);
}

TEST_CASE("calc_angular_spread - phi and theta are the local angles of the output orientation")
{
    // An antenna with the output orientation points at the mean direction; the rotated angles equal the local angles
    // that interpolate_pattern returns for this orientation, with and without the bank angle. A mean direction 20
    // degree above the horizon gives tilt -20 degree (a positive tilt points down).
    const double d = arma::datum::pi / 180.0;
    const std::vector<arma::vec> az = {arma::vec{28.0 * d, 32.0 * d, 30.0 * d, 35.0 * d}};
    const std::vector<arma::vec> el = {arma::vec{18.0 * d, 22.0 * d, 20.0 * d, 19.0 * d}};
    const std::vector<arma::vec> pw = {arma::vec{1.0, 1.0, 1.0, 2.0}};
    const auto omni = quadriga_lib::generate_antenna<double>("omni", 10.0);
    for (bool bank : {false, true})
    {
        arma::mat ori;
        std::vector<arma::vec> phi, theta;
        quadriga_lib::calc_angular_spread<double>(az, el, pw, "rms", nullptr, nullptr, &ori, &phi, &theta, qdt_flags({{"rotate", true}, {"bank", bank}}));
        CHECK(std::abs(ori(1, 0) + 19.6 * d) < 0.1 * d);
        const arma::mat A = az[0].t(), E = el[0].t();
        const arma::cube O(ori.memptr(), 3, 1, 1);
        arma::cx_mat V, H;
        arma::mat az_loc, el_loc;
        quadriga_lib::interpolate_pattern(omni, A, E, V, H, {}, O, {}, (arma::mat *)nullptr, &az_loc, &el_loc);
        CHECK(arma::approx_equal(phi[0], arma::vec(az_loc.t()), "absdiff", 1e-6));
        CHECK(arma::approx_equal(theta[0], arma::vec(el_loc.t()), "absdiff", 1e-6));
    }
}

TEST_CASE("calc_angular_spread - Definitions have the closed-form spreads")
{
    const double deg = arma::datum::pi / 180.0;
    const double c10 = std::cos(10.0 * deg);
    const double rms_3 = std::sqrt((180.0 * 180.0 + 2.0 * 10.0 * 10.0) / 3.0) * deg;
    const double min_3 = std::sqrt((70.0 * 70.0 + 50.0 * 50.0 + 120.0 * 120.0) / 3.0) * deg;
    const double circ_3 = std::sqrt(-2.0 * std::log((2.0 * c10 - 1.0) / 3.0));
    const double circ_4 = std::sqrt(-2.0 * std::log(std::abs(0.75 * std::polar(1.0, -10.0 * deg) + 0.25 * std::polar(1.0, 20.0 * deg))));
    const double circ_30 = std::sqrt(-2.0 * std::log(std::cos(30.0 * deg)));
    struct test_row
    {
        arma::vec az;        // Azimuths in deg, equal powers
        double quantize_deg; // Quantization step in deg
        double expected[3];  // Spreads in rad in the order of as_definitions
    };
    const std::vector<test_row> rows = {
        {{-30.0, 30.0}, 0.0, {30.0 * deg, 30.0 * deg, circ_30}},
        {{150.0, 210.0}, 0.0, {30.0 * deg, 30.0 * deg, circ_30}},
        {{0.0, 120.0}, 0.0, {60.0 * deg, 60.0 * deg, std::sqrt(2.0 * std::log(2.0))}},
        {{0.0, 170.0, -170.0}, 0.0, {rms_3, min_3, circ_3}},
        {{0.0, 172.0, -172.0}, 10.0, {rms_3, min_3, circ_3}},
        {{0.0, 0.0, 0.0, 28.0}, 10.0, {std::sqrt(175.0) * deg, std::sqrt(168.75) * deg, circ_4}}}; // Bins at -10 and 20 deg
    for (const auto &r : rows)
        for (size_t k = 0; k < 3; ++k)
        {
            const double s = azimuth_spread(r.az * deg, arma::vec(r.az.n_elem, arma::fill::ones), as_definitions[k], r.quantize_deg);
            INFO("azimuths " << r.az.t() << "definition " << as_definitions[k] << ", spread " << s / deg << " deg");
            CHECK(std::abs(s - r.expected[k]) < 1.0e-10);
        }

    // Four equal paths 90 deg apart: the circular mean, and with it "rms", is arbitrary. A-1 grows without limit.
    const arma::vec az = arma::vec{0.0, 90.0, 180.0, 270.0} * deg, pw(4, arma::fill::ones);
    CHECK(std::abs(azimuth_spread(az, pw, "25.996") - std::sqrt(10125.0) * deg) < 1.0e-10);
    const double s = azimuth_spread(az, pw, "38.901");
    CHECK_FALSE(std::isnan(s));
    CHECK(s > 5.0);

    // No upper limit: two opposite paths with nearly equal powers give R = 5e-10. Rounding changes R by about 1e-16.
    const arma::vec az2 = {0.0, arma::datum::pi}, pw2 = {1.0, 1.0 + 1.0e-9};
    const double r2 = (pw2(1) - pw2(0)) / (pw2(0) + pw2(1));
    CHECK(std::abs(azimuth_spread(az2, pw2, "38.901") - std::sqrt(-2.0 * std::log(r2))) < 1.0e-6);

    // The best cut is between two inner angles: the linear angles are 0, 20, 40, 140, 210 and 240 deg
    const arma::vec az6 = arma::vec{-150.0, -120.0, 0.0, 20.0, 40.0, 140.0} * deg;
    const arma::vec linear = {0.0, 20.0, 40.0, 140.0, 210.0, 240.0};
    CHECK(std::abs(azimuth_spread(az6, arma::vec(6, arma::fill::ones), "25.996") - arma::stddev(linear, 1) * deg) < 1.0e-10);

    // Step of 7 deg: the deviations of +-179 deg are both in the bin at 182 deg
    const arma::vec az7 = arma::vec{0.0, 179.0, -179.0} * deg, pw7 = {0.6, 0.2, 0.2};
    const double r7 = std::abs(0.6 + 0.4 * std::polar(1.0, 182.0 * deg));
    CHECK(std::abs(azimuth_spread(az7, pw7, "38.901", 7.0) - std::sqrt(-2.0 * std::log(r7))) < 1.0e-10);
    CHECK(std::abs(azimuth_spread(az7, pw7, "25.996", 7.0) - std::sqrt(0.24) * 178.0 * deg) < 1.0e-10);

    // The elevation spread uses the definition, too
    std::vector<arma::vec> a = {{0.0, 0.0}}, e = {{0.0, 120.0 * deg}}, p = {{1.0, 1.0}};
    arma::vec es;
    quadriga_lib::calc_angular_spread<double>(a, e, p, "38.901", nullptr, &es, nullptr, nullptr, nullptr, {}, 0.0);
    CHECK(std::abs(es(0) - std::sqrt(2.0 * std::log(2.0))) < 1.0e-10);
}

TEST_CASE("calc_angular_spread - Small spreads stay accurate and are never NaN")
{
    // Tight clusters and a path without power beyond them, as MATLAB pads CIRs with fewer paths
    std::mt19937 rng(1);
    auto rnd = [&rng]() { return double(rng()) / 4294967296.0; };
    for (int link = 0; link < 50; ++link)
    {
        arma::vec az(21), pw(21, arma::fill::zeros);
        for (arma::uword i = 0; i < 20; ++i)
            az(i) = 1.0 + 2.0e-7 * (rnd() - 0.5), pw(i) = 0.05 + rnd();
        az(20) = 2.0;
        const arma::vec off = az.head(20) - 1.0, p = pw.head(20) / arma::accu(pw);
        const double mean = arma::dot(p, off);
        INFO("link " << link);
        CHECK(std::abs(azimuth_spread(az, pw, "25.996") - std::sqrt(arma::dot(p, arma::square(off - mean)))) < 1.0e-10);
    }

    // Equal angles: rounding can make the squared spread negative. The floor of A-1 is about 1e-8 rad.
    for (arma::uword n_path = 1; n_path <= 60; ++n_path)
        for (const auto &definition : as_definitions)
        {
            INFO("n_path " << n_path << ", definition " << definition);
            CHECK(azimuth_spread(arma::vec(n_path, arma::fill::value(0.5)), arma::vec(n_path, arma::fill::ones), definition) < 1.0e-6);
        }
}

TEST_CASE("calc_angular_spread - 25.996 is the minimum over the shifts; shifts and power scaling change nothing")
{
    std::mt19937 rng(109);
    auto rnd = [&rng]() { return double(rng()) / 4294967296.0; }; // Raw output, the same on all platforms
    for (int link = 0; link < 10; ++link)
    {
        const arma::uword n_path = 2 + link;
        arma::vec az(n_path), pw(n_path);
        for (arma::uword i = 0; i < n_path; ++i)
            az(i) = 18.0 * (rnd() - 0.5), pw(i) = 0.05 + rnd();
        INFO("link " << link);

        const double rms = azimuth_spread(az, pw, "rms"), min = azimuth_spread(az, pw, "25.996");
        CHECK(std::abs(min - spread_25996_search(az, pw, 7200)) < 1.0e-6 * arma::datum::pi / 180.0);
        CHECK(min <= rms + 1.0e-12);
        for (const auto &definition : as_definitions)
        {
            INFO("definition " << definition);
            const double s = azimuth_spread(az, pw, definition);
            CHECK(std::abs(azimuth_spread(az + 1.234, pw, definition) - s) < 1.0e-10);
            CHECK(std::abs(azimuth_spread(az, 7.5 * pw, definition) - s) < 1.0e-10);
        }
    }
}

TEST_CASE("calc_angular_spread - The definition changes only the spreads, not the rotation")
{
    std::mt19937 rng(901);
    auto rnd = [&rng]() { return double(rng()) / 4294967296.0; };
    std::vector<arma::vec> az(20), el(20), pw(20);
    for (size_t n = 0; n < 20; ++n)
    {
        az[n].set_size(6), el[n].set_size(6), pw[n].set_size(6);
        for (arma::uword i = 0; i < 6; ++i)
            az[n](i) = 6.0 * (rnd() - 0.5), el[n](i) = 2.0 * (rnd() - 0.5), pw[n](i) = 0.05 + rnd();
    }

    // Two links where another definition would choose the other axis for the bank angle: "rms" sees the larger spread
    // in azimuth, "38.901" in elevation (both links), and "25.996" in elevation (second link)
    az.push_back({-1.4, -0.7, 2.1}), el.push_back({0.5, -1.1, 0.1}), pw.push_back({0.3, 0.7, 0.8});
    az.push_back({0.4, 2.8, -2.8}), el.push_back({-0.8, 1.2, -0.7}), pw.push_back({0.3, 0.7, 0.9});
    for (double q : {0.0, 10.0})
        for (const auto &definition : as_definitions)
        {
            INFO("quantize_deg " << q << ", definition " << definition);
            arma::mat ori0;
            std::vector<arma::vec> phi0, theta0;
            quadriga_lib::calc_angular_spread<double>(az, el, pw, "rms", nullptr, nullptr, &ori0, &phi0, &theta0, {"rotate", "bank"}, q);
            arma::vec as, es, as1, es1;
            arma::mat ori;
            std::vector<arma::vec> phi, theta;
            quadriga_lib::calc_angular_spread<double>(az, el, pw, definition, &as, &es, &ori, &phi, &theta, {"rotate", "bank"}, q);
            quadriga_lib::calc_angular_spread<double>(phi, theta, pw, definition, &as1, &es1, nullptr, nullptr, nullptr, {}, q);
            CHECK(arma::approx_equal(ori, ori0, "absdiff", 1.0e-12));
            CHECK(arma::approx_equal(as, as1, "absdiff", 1.0e-10));
            CHECK(arma::approx_equal(es, es1, "absdiff", 1.0e-10));
            REQUIRE((phi.size() == az.size() && theta.size() == az.size()));
            for (size_t n = 0; n < az.size(); ++n)
            {
                CHECK(arma::approx_equal(phi[n], phi0[n], "absdiff", 1.0e-12));
                CHECK(arma::approx_equal(theta[n], theta0[n], "absdiff", 1.0e-12));
            }
        }
}

// Without the step, the azimuth spread is 0.057 rad larger along the principal axis and the axis stays. With the step of
// 20 deg, the elevation spread is 0.059 rad larger there, so the paths are turned by 90 deg. No angle is close to an edge.
TEST_CASE("calc_angular_spread - The choice of the axis uses the quantized angles")
{
    std::vector<arma::vec> az = {{0.3, -0.4, 0.4}}, el = {{-0.3, 0.2, 0.6}}, pw = {{0.3, 0.7, 0.5}};
    arma::vec as, es;
    quadriga_lib::calc_angular_spread<double>(az, el, pw, "rms", &as, &es, nullptr, nullptr, nullptr, {"rotate", "bank"}, 20.0);
    CHECK(as(0) > es(0) + 0.05);
}

TEST_CASE("calc_angular_spread - float inputs use the definition")
{
    const double deg = arma::datum::pi / 180.0;
    const double expected[] = {std::sqrt((180.0 * 180.0 + 2.0 * 10.0 * 10.0) / 3.0) * deg,
                               std::sqrt((70.0 * 70.0 + 50.0 * 50.0 + 120.0 * 120.0) / 3.0) * deg,
                               std::sqrt(-2.0 * std::log((2.0 * std::cos(10.0 * deg) - 1.0) / 3.0))};
    const std::vector<arma::fvec> az = {{0.0f, float(170.0 * deg), float(-170.0 * deg)}}, el = {arma::fvec(3, arma::fill::zeros)},
                                  pw = {arma::fvec(3, arma::fill::ones)};
    for (size_t k = 0; k < 3; ++k)
    {
        arma::fvec as;
        quadriga_lib::calc_angular_spread<float>(az, el, pw, as_definitions[k], &as, nullptr, nullptr, nullptr, nullptr, {}, 0.0);
        INFO("definition " << as_definitions[k] << ", spread " << as(0) / deg << " deg");
        CHECK(std::abs((double)as(0) - expected[k]) < 2.0e-6); // The float angles are off by up to 1.2e-7 rad
    }
}

TEST_CASE("calc_angular_spread - Small spreads of float inputs")
{
    for (const auto &definition : as_definitions)
    {
        INFO("definition " << definition);
        std::vector<arma::fvec> az = {{-1.0e-3f, 1.0e-3f}, {0.5f}}, el = {{0.0f, 0.0f}, {0.3f}}, pw = {{1.0f, 1.0f}, {0.7f}};
        arma::fvec as, es;
        quadriga_lib::calc_angular_spread<float>(az, el, pw, definition, &as, &es, nullptr, nullptr, nullptr, {}, 0.0);
        CHECK(std::abs(as(0) - 1.0e-3f) < 1.0e-5f);
        CHECK(std::abs(as(1)) < 1.0e-6f); // Single path; rounding of R in double gives about 1e-8 rad for A-1
        CHECK(std::abs(es(1)) < 1.0e-6f);

        // Many paths: float sums of the powers would hide the small spread or change it
        az = {arma::fvec(1000)}, el = {arma::fvec(1000, arma::fill::zeros)}, pw = {arma::fvec(1000, arma::fill::value(0.1f))};
        az[0].head(500).fill(-1.0e-3f), az[0].tail(500).fill(1.0e-3f);
        quadriga_lib::calc_angular_spread<float>(az, el, pw, definition, &as, nullptr, nullptr, nullptr, nullptr, {}, 0.0);
        CHECK(std::abs(as(0) - 1.0e-3f) < 1.0e-5f);
    }
}

TEST_CASE("calc_angular_spread - Non-finite angles and powers give NaN")
{
    for (double bad : {(double)NAN, (double)INFINITY})
        for (double quantize_deg : {0.0, 1.0})
            for (bool wrapping : {false, true})
                for (const auto &definition : as_definitions)
                {
                    INFO("value " << bad << ", quantize_deg " << quantize_deg << ", wrapping " << wrapping << ", definition " << definition);
                    std::vector<arma::vec> az = {{0.1, bad, 0.4}}, el = {{0.0, 0.1, 0.2}}, pw = {{1.0, 0.5, 0.7}};
                    arma::vec as, es;
                    quadriga_lib::calc_angular_spread<double>(az, el, pw, definition, &as, nullptr, nullptr, nullptr, nullptr,
                                                              qdt_flags({{"rotate", wrapping}, {"bank", true}}), quantize_deg);
                    CHECK(std::isnan(as(0)));

                    az[0](1) = 0.3, pw[0](1) = bad; // The same value as a power
                    quadriga_lib::calc_angular_spread<double>(az, el, pw, definition, &as, &es, nullptr, nullptr, nullptr,
                                                              qdt_flags({{"rotate", wrapping}, {"bank", true}}), quantize_deg);
                    CHECK(std::isnan(as(0)));
                    CHECK(std::isnan(es(0)));
                }
}

TEST_CASE("calc_angular_spread - An empty definition is the default, an unknown one is an error")
{
    // Equal paths at 0 and +/-170 deg tell the three definitions apart
    const arma::vec az3 = arma::vec{0.0, 170.0, -170.0} * (arma::datum::pi / 180.0), pw3 = {1.0, 1.0, 1.0};
    CHECK(std::abs(azimuth_spread(az3, pw3, "") - azimuth_spread(az3, pw3, "rms")) < 1.0e-12);
    CHECK(std::abs(azimuth_spread(az3, pw3, "") - azimuth_spread(az3, pw3, "25.996")) > 0.1);

    const arma::vec az = {0.1, 0.2}, pw = {1.0, 1.0};
    CHECK_NOTHROW(azimuth_spread(az, pw, "rms"));
    for (const char *definition : {"RMS", "circular", "38.901 "})
    {
        INFO("definition '" << definition << "'");
        CHECK_THROWS_AS(azimuth_spread(az, pw, definition), std::invalid_argument);
        CHECK_THROWS_WITH(azimuth_spread(az, pw, definition), Catch::Matchers::ContainsSubstring("'definition'"));
    }
}
