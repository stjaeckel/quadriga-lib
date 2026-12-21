// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Tests that the scalar (acoustic) mode of calc_diffraction_gain, qd_medium_gain and qd_refractive_index takes
// center_freq as the acoustic frequency. Oracle: the EM-mode result at the frequency of the same wavelength,
// f · c_light / 343 m/s. The diffraction values themselves are tested in test_calc_diffraction_gain.cpp and the
// material functions in their own suites.

#include <catch2/catch_test_macros.hpp>

#include "quadriga_tools.hpp"
#include "qd_helpers_site.hpp"

#include <cmath>

TEST_CASE("calc_diffraction_gain - scalar mode takes the acoustic frequency")
{
    // A direct path of half an acoustic wavelength at 1 kHz (speed of sound 343 m/s) and a far-away triangle. In scalar
    // mode center_freq is the acoustic frequency, so the propagation phase (apply_phase) is -pi; EM mode at the
    // frequency of the same wavelength, 1 kHz * c_light / c_sound, gives the same phase.
    const double c_sound = 343.0, c_light = 299792458.0;
    arma::mat orig = {{0.0, 0.0, 0.0}}, dest = {{0.5 * c_sound / 1000.0, 0.0, 0.0}};
    arma::mat mesh = {{100.0, 100.0, 100.0, 101.0, 100.0, 100.0, 100.0, 101.0, 100.0}};
    arma::uvec mtl = {0};
    std::unordered_map<std::string, std::vector<double>> prop;

    arma::vec gain;
    arma::mat xpr;
    quadriga_lib::calc_diffraction_gain<double>(orig, dest, mesh, mtl, prop, 1000.0, 0, {"scalar", "phase"}, &gain,
                                                &xpr, nullptr, 0.0, {}, 1, 0);
    REQUIRE(xpr.n_rows == 2);
    CHECK(std::abs(gain(0) - 1.0) < 1e-6);
    CHECK(std::abs(std::abs(std::atan2(xpr(1, 0), xpr(0, 0))) - arma::datum::pi) < 1e-6);

    quadriga_lib::calc_diffraction_gain<double>(orig, dest, mesh, mtl, prop, 1000.0 * c_light / c_sound, 0, "phase", &gain,
                                                &xpr, nullptr, 0.0, {}, 1, 0);
    REQUIRE(xpr.n_rows == 8);
    CHECK(std::abs(std::abs(std::atan2(xpr(1, 0), xpr(0, 0))) - arma::datum::pi) < 1e-6);
}

TEST_CASE("calc_diffraction_gain - scalar mode samples the Fresnel ellipsoid of the acoustic wavelength")
{
    // A screen with 300 dB loss blocks everything above z = 0.3 m halfway along a 10 m link. How much of the ellipsoid
    // that cuts depends on the wavelength alone: 1 kHz sound (0.343 m) gives the gain of EM waves of 0.343 m, and 100 Hz
    // (3.43 m) a smaller one, since a larger part of its wider ellipsoid is blocked.
    const double c_ratio = 299792458.0 / 343.0;
    const arma::mat tx = {{0.0, 0.0, 0.0}}, rx = {{10.0, 0.0, 0.0}};
    const arma::mat screen = {{5.0, 50.0, 0.3, 5.0, -50.0, 0.3, 5.0, 0.0, 100.0}}; // front side towards Tx
    const std::unordered_map<std::string, std::vector<double>> prop = {{"a", {1.0}}, {"att", {300.0}}};

    for (int lod = 1; lod <= 4; ++lod)
    {
        INFO("lod " << lod);
        arma::vec g_1k, g_1k_em, g_100;
        quadriga_lib::calc_diffraction_gain<double>(tx, rx, screen, {1}, prop, 1000.0, lod, "scalar", &g_1k);
        quadriga_lib::calc_diffraction_gain<double>(tx, rx, screen, {1}, prop, 1000.0 * c_ratio, lod, {}, &g_1k_em);
        quadriga_lib::calc_diffraction_gain<double>(tx, rx, screen, {1}, prop, 100.0, lod, "scalar", &g_100);
        CHECK(g_1k(0) > 0.5);
        CHECK(g_1k(0) < 0.99);
        CHECK(std::abs(g_1k(0) - g_1k_em(0)) < 1e-9);
        CHECK(g_100(0) < g_1k(0) - 0.01);
    }
}

// In scalar mode the material functions take the acoustic frequency and evaluate the
// material table at the EM-equivalent frequency of the same wavelength, 1 kHz * c_light / 343. A material whose every
// column depends on frequency gives the EM results at that frequency.
static const double su_f_ac = 1000.0, su_f_eq = su_f_ac * 299792458.0 / 343.0;
static const std::unordered_map<std::string, std::vector<double>> su_prop = {
    {"a", {4.0}}, {"b", {0.2}}, {"c", {0.05}}, {"d", {0.8}}, {"att", {3.0}}, {"attB", {0.5}}};

TEST_CASE("qd_medium_gain - scalar mode takes the acoustic frequency")
{
    const double g = qd_medium_gain<double>(su_prop, 1, 0.3, su_f_ac, "scalar");
    CHECK(g < 0.99);
    CHECK(std::abs(g / qd_medium_gain<double>(su_prop, 1, 0.3, su_f_eq) - 1.0) < 1e-12);
}

TEST_CASE("qd_refractive_index - scalar mode takes the acoustic frequency")
{
    const double n = qd_refractive_index<double>(su_prop, 1, su_f_ac, "scalar");
    CHECK(std::abs(n / qd_refractive_index<double>(su_prop, 1, su_f_eq) - 1.0) < 1e-12);
}
