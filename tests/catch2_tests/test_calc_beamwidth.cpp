// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Beamwidth and pointing angles of calc_beamwidth and its vector and _multi forms: threshold dependence,
// rotated and tilted patterns, element selection, the main-lobe search across +-180 deg and the poles. Oracles:
// custom-type patterns of generate_antenna, whose FWHM equals the requested beamwidth, rotated by rotate_pattern
// (helpers in qd_test_arrayant.hpp); results in degrees.

#include <catch2/catch_test_macros.hpp>

#include "quadriga_lib.hpp"
#include "qd_test_arrayant.hpp"

#include <cmath>

TEST_CASE("Arrayant calc_beamwidth - Custom antenna, half power")
{
    // Custom antenna: az_3dB = 30°, el_3dB = 20°, no rear lobe, 1° sampling.
    // The pattern is constructed such that the measured half-power width (10 log10(2) dB) equals the input.
    auto ant = quadriga_lib::generate_antenna<float>("custom", 1.0, NAN, {30.0f, 20.0f});

    float bw_az = 0.0f, bw_el = 0.0f, az_pt = 999.0f, el_pt = 999.0f;
    qd_beamwidth(ant, 0, 10.0 * std::log10(2.0), &bw_az, &bw_el, &az_pt, &el_pt);

    CHECK(std::abs(bw_az - 30.0f) < 0.1f);
    CHECK(std::abs(bw_el - 20.0f) < 0.1f);
    CHECK(std::abs(az_pt) < 0.05f);
    CHECK(std::abs(el_pt) < 0.05f);
}

TEST_CASE("Arrayant calc_beamwidth - Threshold dependence")
{
    auto ant = quadriga_lib::generate_antenna<float>("custom", 1.0, NAN, {30.0f, 30.0f});

    float bw1 = 0.0f, bw3 = 0.0f, bw6 = 0.0f;
    qd_beamwidth(ant, 0, 1.0f, &bw1, nullptr, nullptr, nullptr);
    qd_beamwidth(ant, 0, 3.0f, &bw3, nullptr, nullptr, nullptr);
    qd_beamwidth(ant, 0, 6.0f, &bw6, nullptr, nullptr, nullptr);

    CHECK(std::abs(bw3 - 30.0f) < 0.1f);
    CHECK(bw1 < bw3);          // narrower at 1dB
    CHECK(bw6 > bw3 + 5.0f);   // clearly wider at 6dB
}

TEST_CASE("Arrayant calc_beamwidth - Rotated antenna (heading)")
{
    auto ant = quadriga_lib::generate_antenna<float>("custom", 1.0, NAN, {20.0f, 20.0f});
    qd_rotate(ant, 0.0, 0.0, arma::datum::pi / 4.0); // heading +45° around z

    float bw_az = 0.0f, bw_el = 0.0f, az_pt = 0.0f, el_pt = 0.0f;
    qd_beamwidth(ant, 0, 3.0f, &bw_az, &bw_el, &az_pt, &el_pt);

    CHECK(std::abs(az_pt - 45.0f) < 0.1f);
    CHECK(std::abs(el_pt) < 0.5f);
    CHECK(std::abs(bw_az - 20.0f) < 0.1f);
    CHECK(std::abs(bw_el - 20.0f) < 0.1f);
}

TEST_CASE("Arrayant calc_beamwidth - Tilted antenna (elevation pointing)")
{
    // A tilt of -pi/6 (an uptilt, 3GPP TR 38.901) moves the main beam to elevation +30°
    auto ant = quadriga_lib::generate_antenna<float>("custom", 1.0, NAN, {20.0f, 20.0f});
    qd_rotate(ant, 0.0, -arma::datum::pi / 6.0, 0.0);

    float az_pt = 999.0f, el_pt = 999.0f;
    qd_beamwidth(ant, 0, 3.0f, nullptr, nullptr, &az_pt, &el_pt);

    CHECK(std::abs(az_pt) < 0.1f);
    CHECK(std::abs(el_pt - 30.0f) < 0.1f);
}

TEST_CASE("Arrayant calc_beamwidth - Multi-element selection")
{
    // Three elements pointing at -60°, 0°, +60° respectively
    auto ant = quadriga_lib::generate_antenna<float>("custom", 1.0, NAN, {20.0f, 20.0f});
    quadriga_lib::copy_element(ant, 0, arma::uvec({1, 2}));
    qd_rotate(ant, 0.0, 0.0, arma::datum::pi / 3.0, 0, 1);
    qd_rotate(ant, 0.0, 0.0, -arma::datum::pi / 3.0, 0, 2);

    float az_pt = 0.0f;

    qd_beamwidth(ant, 0, 3.0f, nullptr, nullptr, &az_pt, nullptr);
    CHECK(std::abs(az_pt) < 0.5f);

    qd_beamwidth(ant, 1, 3.0f, nullptr, nullptr, &az_pt, nullptr);
    CHECK(std::abs(az_pt - 60.0f) < 0.1f);

    qd_beamwidth(ant, 2, 3.0f, nullptr, nullptr, &az_pt, nullptr);
    CHECK(std::abs(az_pt + 60.0f) < 0.1f);
}

TEST_CASE("Arrayant calc_beamwidth - Omni antenna")
{
    // Constant pattern: every direction is above any negative-dB threshold,
    // so the measured beamwidth equals the full grid extent.
    auto ant = quadriga_lib::generate_antenna<float>("omni", 1.0);

    float bw_az = 0.0f, bw_el = 0.0f;
    qd_beamwidth(ant, 0, 3.0f, &bw_az, &bw_el, nullptr, nullptr);

    CHECK(std::abs(bw_az - 360.0f) < 0.05f);
    CHECK(std::abs(bw_el - 180.0f) < 0.05f);
}

TEST_CASE("Arrayant calc_beamwidth - Selective output pointers")
{
    auto ant = quadriga_lib::generate_antenna<float>("custom", 1.0, NAN, {30.0f, 30.0f});

    // All-null call must be a no-op (no crash, early return).
    CHECK_NOTHROW(qd_beamwidth(ant, 0, 3.0f, nullptr, nullptr, nullptr, nullptr));

    float bw_az = -1.0f;
    qd_beamwidth(ant, 0, 3.0f, &bw_az, nullptr, nullptr, nullptr);
    CHECK(std::abs(bw_az - 30.0f) < 0.1f);

    float el_pt = 999.0f;
    qd_beamwidth(ant, 0, 3.0f, nullptr, nullptr, nullptr, &el_pt);
    CHECK(std::abs(el_pt) < 0.1f);
}

TEST_CASE("Arrayant calc_beamwidth - Invalid element index")
{
    auto ant = quadriga_lib::generate_antenna<float>("custom", 1.0);
    float bw = 0.0f;
    REQUIRE_THROWS_AS(qd_beamwidth(ant, 5, 3.0f, &bw), std::invalid_argument);
}

// The beamwidth is measured on the main lobe, searched outwards from the maximum: circularly in azimuth and
// across the poles in elevation.
TEST_CASE("Arrayant calc_beamwidth - Main lobe across +-180 deg azimuth and at the poles")
{
    auto a = quadriga_lib::generate_antenna<double>("custom", 1.0, NAN, {90.0, 90.0}); // 90 deg FWHM in az and el
    double bw_az0 = 0.0, bw_el0 = 0.0, paz = 0.0, pel = 0.0;
    qd_beamwidth(a, 0, 3.0, &bw_az0, &bw_el0, &paz, &pel);
    CHECK(std::abs(bw_az0 - 90.0) < 1.0);
    CHECK(std::abs(bw_el0 - 90.0) < 1.0);

    for (double heading : {150.0, 180.0, -170.0})
    {
        auto b = a;
        qd_rotate(b, 0.0, 0.0, heading * arma::datum::pi / 180.0, 3); // calc_beamwidth returns degrees
        double bw_az = 0.0, bw_el = 0.0;
        qd_beamwidth(b, 0, 3.0, &bw_az, &bw_el, &paz, &pel);
        CHECK(std::abs(bw_az - bw_az0) < 1.0);
        CHECK(std::abs(bw_el - bw_el0) < 1.0);
        double d = std::fmod(paz - heading + 540.0, 360.0) - 180.0;
        CHECK(std::abs(d) < 0.5);
    }

    for (double tilt : {-90.0, 90.0, -80.0})
    {
        auto u = a;
        qd_rotate(u, 0.0, tilt * arma::datum::pi / 180.0, 0.0, 3); // -90: zenith, +90: nadir
        double bw_el = 0.0;
        qd_beamwidth(u, 0, 3.0, nullptr, &bw_el, nullptr, &pel);
        CHECK(std::abs(bw_el - bw_el0) < 2.0);
        CHECK(std::abs(pel + tilt) < 0.5);
    }

    // Side lobes above the threshold are not part of the main lobe: two separate lobes at az = 0 and az = 90 deg
    auto c = quadriga_lib::generate_antenna<double>("custom", 1.0, NAN, {20.0, 20.0});
    auto c2 = c;
    qd_rotate(c2, 0.0, 0.0, arma::datum::pi / 2.0, 3);
    c.e_theta.slice(0) += 0.9 * c2.e_theta.slice(0);
    double bw_az = 0.0;
    qd_beamwidth(c, 0, 3.0, &bw_az, nullptr, &paz, nullptr);
    CHECK(std::abs(paz) < 0.5);
    CHECK(bw_az < 25.0);
}

// Vector forms: element selection, defaults and shapes; _multi: column i_freq equals the single-frequency
// function on entry i_freq. The forms are compared with a tolerance far below the resolution of the method (about
// 1/100 of the grid step), so that a different evaluation order of the same computation passes.
TEST_CASE("Arrayant calc_beamwidth and calc_directivity - Element lists and multi-frequency vectors")
{
    const double tol = 1.0e-10; // degree or dB
    auto a = quadriga_lib::generate_antenna<double>("custom", 10.0, NAN, {40.0, 30.0});
    quadriga_lib::copy_element(a, 0, arma::uvec{1, 2});
    qd_rotate(a, 0.0, 0.0, arma::datum::pi / 3.0, 0, 1);
    qd_rotate(a, 0.0, -arma::datum::pi / 9.0, 0.0, 0, 2);

    // nullptr and empty select all elements; duplicates and any order are allowed
    arma::vec bw_az, bw_el, p_az, p_el, d, d_all, d_empty;
    const arma::mat bw_all = quadriga_lib::calc_beamwidth(a, {}, 3.0);
    REQUIRE(bw_all.n_rows == 3);
    REQUIRE(bw_all.n_cols == 4);
    bw_az = bw_all.col(0), bw_el = bw_all.col(1), p_az = bw_all.col(2), p_el = bw_all.col(3);
    REQUIRE(bw_az.n_elem == 3);
    REQUIRE(p_el.n_elem == 3);
    for (arma::uword i = 0; i < 3; ++i)
    {
        double s_az = 0.0, s_el = 0.0, s_paz = 0.0, s_pel = 0.0;
        qd_beamwidth(a, i, 3.0, &s_az, &s_el, &s_paz, &s_pel);
        CHECK(std::abs(bw_az[i] - s_az) < tol);
        CHECK(std::abs(bw_el[i] - s_el) < tol);
        CHECK(std::abs(p_az[i] - s_paz) < tol);
        CHECK(std::abs(p_el[i] - s_pel) < tol);
    }
    CHECK(std::abs(p_az[1] - 60.0) < 0.1);
    CHECK(std::abs(p_el[2] - 20.0) < 0.1);

    const arma::uvec empty, sel = {2, 0, 2};
    d_all = quadriga_lib::calc_directivity(a);
    d_empty = quadriga_lib::calc_directivity(a, empty);
    d = quadriga_lib::calc_directivity(a, sel);
    REQUIRE(d_all.n_elem == 3);
    CHECK(arma::approx_equal(d_all, d_empty, "absdiff", tol));
    REQUIRE(d.n_elem == 3);
    CHECK(std::abs(d[0] - d_all[2]) < tol);
    CHECK(std::abs(d[1] - d_all[0]) < tol);
    CHECK(std::abs(d[2] - d_all[2]) < tol);

    arma::vec bw_sel;
    bw_sel = quadriga_lib::calc_beamwidth(a, sel, 3.0).col(0);
    REQUIRE(bw_sel.n_elem == 3);
    CHECK(std::abs(bw_sel[0] - bw_az[2]) < tol);

    // Multi-frequency: entries with different patterns, same grids and element count
    auto b = a;
    qd_rotate(b, 0.0, 0.0, -arma::datum::pi / 4.0);
    const std::vector<quadriga_lib::arrayant<double>> v = {a, b};
    arma::mat m_az, m_el, m_paz, m_pel, m_d;
    const arma::cube m_bw = quadriga_lib::calc_beamwidth(v, sel, 6.0);
    REQUIRE(m_bw.n_slices == 4);
    m_az = m_bw.slice(0), m_el = m_bw.slice(1), m_paz = m_bw.slice(2), m_pel = m_bw.slice(3);
    m_d = quadriga_lib::calc_directivity(v, sel);
    REQUIRE(m_az.n_rows == 3);
    REQUIRE(m_az.n_cols == 2);
    REQUIRE(m_pel.n_rows == 3);
    REQUIRE(m_d.n_cols == 2);
    for (arma::uword f = 0; f < 2; ++f)
    {
        arma::vec s_az, s_el, s_paz, s_pel, s_d;
        const arma::mat s_bw = quadriga_lib::calc_beamwidth(v[f], sel, 6.0);
        s_az = s_bw.col(0), s_el = s_bw.col(1), s_paz = s_bw.col(2), s_pel = s_bw.col(3);
        s_d = quadriga_lib::calc_directivity(v[f], sel);
        CHECK(arma::approx_equal(m_az.col(f), s_az, "absdiff", tol));
        CHECK(arma::approx_equal(m_el.col(f), s_el, "absdiff", tol));
        CHECK(arma::approx_equal(m_paz.col(f), s_paz, "absdiff", tol));
        CHECK(arma::approx_equal(m_pel.col(f), s_pel, "absdiff", tol));
        CHECK(arma::approx_equal(m_d.col(f), s_d, "absdiff", tol));
    }
    CHECK(std::abs(m_paz(1, 0)) < 0.1);        // element 0 of a points to az 0 (selection {2, 0, 2})
    CHECK(std::abs(m_paz(1, 1) + 45.0) < 5.0); // b: heading -45 deg, resampled on the 10 deg grid

    // A one-entry vector equals the single-frequency function
    arma::mat o_az;
    o_az = quadriga_lib::calc_beamwidth(std::vector<quadriga_lib::arrayant<double>>{a}, {}, 3.0).slice(0);
    REQUIRE(o_az.n_cols == 1);
    CHECK(arma::approx_equal(o_az.col(0), bw_az, "absdiff", tol));

    // float: _multi equals the single-frequency function
    auto af = quadriga_lib::generate_antenna<float>("custom", 10.0f, NAN, {40.0f, 30.0f});
    arma::fvec f_az, f_d;
    arma::fmat fm_az, fm_d;
    f_az = quadriga_lib::calc_beamwidth(af, {}, 3.0f).col(0);
    f_d = quadriga_lib::calc_directivity(af);
    fm_az = quadriga_lib::calc_beamwidth(std::vector<quadriga_lib::arrayant<float>>{af, af}, {}, 3.0f).slice(0);
    fm_d = quadriga_lib::calc_directivity(std::vector<quadriga_lib::arrayant<float>>{af, af});
    REQUIRE(fm_az.n_cols == 2);
    CHECK(arma::approx_equal(fm_az.col(1), f_az, "absdiff", 1.0e-4f));
    CHECK(arma::approx_equal(fm_d.col(0), f_d, "absdiff", 1.0e-4f));
    CHECK(std::abs(f_az[0] - 40.0f) < 1.0f);
}

TEST_CASE("Arrayant calc_beamwidth and calc_directivity - Input validation")
{
    auto a = quadriga_lib::generate_antenna<double>("custom", 10.0, NAN, {40.0, 30.0});
    quadriga_lib::copy_element(a, 0, arma::uvec{1, 2});
    const std::vector<quadriga_lib::arrayant<double>> v = {a, a};
    arma::vec bw, d;
    arma::mat m;

    SECTION("ant / arrayant_vec")
    {
        auto broken = a;
        broken.azimuth_grid.resize(2);
        CHECK_THROWS_AS(quadriga_lib::calc_beamwidth(broken, {}, 3.0), std::invalid_argument);
        CHECK_THROWS_AS(d = quadriga_lib::calc_directivity(broken), std::invalid_argument);

        const std::vector<quadriga_lib::arrayant<double>> v_empty, v_bad = {a, quadriga_lib::generate_antenna<double>("omni", 1.0)};
        CHECK_THROWS_AS(quadriga_lib::calc_beamwidth(v_empty, {}, 3.0), std::invalid_argument);
        CHECK_THROWS_AS(m = quadriga_lib::calc_directivity(v_empty), std::invalid_argument);
        CHECK_THROWS_AS(quadriga_lib::calc_beamwidth(v_bad, {}, 3.0), std::invalid_argument);
        CHECK_THROWS_AS(m = quadriga_lib::calc_directivity(v_bad), std::invalid_argument);
    }

    SECTION("i_element")
    {
        const arma::uvec bad = {0, 3};
        CHECK_THROWS_AS(quadriga_lib::calc_beamwidth(a, bad, 3.0), std::invalid_argument);
        CHECK_THROWS_AS(d = quadriga_lib::calc_directivity(a, bad), std::invalid_argument);
        CHECK_THROWS_AS(quadriga_lib::calc_beamwidth(v, bad, 3.0), std::invalid_argument);
        CHECK_THROWS_AS(m = quadriga_lib::calc_directivity(v, bad), std::invalid_argument);
    }

    SECTION("threshold_dB")
    {
        for (double t : {arma::datum::nan, arma::datum::inf, -arma::datum::inf, 0.0, -3.0})
        {
            CHECK_THROWS_AS(quadriga_lib::calc_beamwidth(a, {}, t), std::invalid_argument);
            CHECK_THROWS_AS(quadriga_lib::calc_beamwidth(v, {}, t), std::invalid_argument);
        }
    }
}

TEST_CASE("Arrayant calc_aperture - Span of the element positions")
{
    // Hand-set positions: D_v is the span in z; D_h the span along the direction of the largest spread in the local
    // x-y plane, found here by a search over the directions in 0.001 deg steps; one element gives 0
    auto ant = quadriga_lib::generate_antenna<double>("omni", 10.0);
    quadriga_lib::copy_element(ant, 0, {1, 2});
    ant.element_pos = arma::mat({{0.0, 0.0, 0.0}, {0.0, -0.2, 0.1}, {0.3, 0.5, -0.4}}).t();
    double d_h = 0.0, var_max = -1.0;
    for (int k = 0; k < 180000; ++k)
    {
        const double a = k * arma::datum::pi / 180000.0;
        const arma::rowvec p = std::cos(a) * ant.element_pos.row(0) + std::sin(a) * ant.element_pos.row(1);
        const double var = arma::accu(arma::square(p - arma::mean(p)));
        if (var > var_max)
            var_max = var, d_h = p.max() - p.min();
    }
    const arma::vec s = quadriga_lib::calc_aperture(ant);
    REQUIRE(s.n_elem == 2);
    CHECK(std::abs(s[0] - d_h) < 1e-6);
    CHECK(std::abs(s[1] - 0.5) < 1e-12);
    CHECK(arma::all(quadriga_lib::calc_aperture(quadriga_lib::generate_antenna<double>("omni", 10.0)) == 0.0));

    // Arrays turned in their element positions (rotate_pattern): the span along the array, not along local y
    {
        const double lam = 299792458.0 / 3.5e9, pi = arma::datum::pi;
        const auto ula = quadriga_lib::generate_antenna<double>("3gpp", 10.0, 3.5e9, {}, {1, 8});
        const auto pan = quadriga_lib::generate_antenna<double>("3gpp", 10.0, 3.5e9, {}, {4, 8});
        auto turned = ula;
        quadriga_lib::rotate_pattern(turned, {0.0, 0.0, 0.5 * pi}); // elements along local x
        arma::vec t = quadriga_lib::calc_aperture(turned);
        CHECK(std::abs(t[0] - 3.5 * lam) < 1e-9);
        CHECK(std::abs(t[1]) < 1e-9);
        auto turned_pan = pan;
        quadriga_lib::rotate_pattern(turned_pan, {0.0, 0.0, 2.0 * pi / 3.0});
        t = quadriga_lib::calc_aperture(turned_pan);
        CHECK(std::abs(t[0] - 3.5 * lam) < 1e-9);
        CHECK(std::abs(t[1] - 1.5 * lam) < 1e-9);

        // Elements on a circle (no main direction): the span along local y, here the diameter
        auto cyl = quadriga_lib::generate_antenna<double>("omni", 10.0);
        quadriga_lib::copy_element(cyl, 0, arma::linspace<arma::uvec>(1, 15, 15));
        cyl.element_pos.zeros(3, 16);
        for (arma::uword i = 0; i < 16; ++i)
            cyl.element_pos(0, i) = lam * std::cos(i * pi / 8.0), cyl.element_pos(1, i) = lam * std::sin(i * pi / 8.0);
        t = quadriga_lib::calc_aperture(cyl);
        CHECK(std::abs(t[0] - 2.0 * lam) < 1e-9);
        CHECK(std::abs(t[1]) < 1e-12);
    }

    // 3GPP panel of 4 rows and 8 columns at lambda / 2: 3.5 lambda wide, 1.5 lambda high; vector form per entry
    const double lam = 299792458.0 / 3.5e9;
    const auto bs = quadriga_lib::generate_antenna<double>("3gpp", 10.0, 3.5e9, {}, {4, 8});
    const arma::vec b = quadriga_lib::calc_aperture(bs);
    CHECK(std::abs(b[0] - 3.5 * lam) < 1e-9);
    CHECK(std::abs(b[1] - 1.5 * lam) < 1e-9);
    const arma::mat v = quadriga_lib::calc_aperture(std::vector<quadriga_lib::arrayant<double>>{ant, bs});
    REQUIRE(arma::size(v) == arma::size(2, 2));
    CHECK(arma::approx_equal(v.col(0), s, "absdiff", 0.0));
    CHECK(arma::approx_equal(v.col(1), b, "absdiff", 0.0));

    quadriga_lib::arrayant<double> bad;
    CHECK_THROWS_AS(quadriga_lib::calc_aperture(bad), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::calc_aperture(std::vector<quadriga_lib::arrayant<double>>{}), std::invalid_argument);
}

TEST_CASE("Arrayant calc_beamwidth - Output shape and column order")
{
    // Columns: azimuth width, elevation width, azimuth pointing angle, elevation pointing angle
    auto a = quadriga_lib::generate_antenna<double>("custom", 1.0, NAN, {30.0, 20.0});
    quadriga_lib::copy_element(a, 0, arma::uvec{1});
    const arma::mat bw = quadriga_lib::calc_beamwidth(a);
    REQUIRE(bw.n_rows == 2);
    REQUIRE(bw.n_cols == 4);
    for (arma::uword i = 0; i < 2; ++i)
    {
        CHECK(std::abs(bw(i, 0) - 30.0) < 0.5);
        CHECK(std::abs(bw(i, 1) - 20.0) < 0.5);
        CHECK(std::abs(bw(i, 2)) < 0.5);
        CHECK(std::abs(bw(i, 3)) < 0.5);
    }

    const std::vector<quadriga_lib::arrayant<double>> v = {a, a, a};
    const arma::cube bc = quadriga_lib::calc_beamwidth(v, {1});
    REQUIRE(bc.n_rows == 1);
    REQUIRE(bc.n_cols == 3);
    REQUIRE(bc.n_slices == 4);
    for (arma::uword f = 0; f < 3; ++f)
    {
        CHECK(std::abs(bc(0, f, 0) - 30.0) < 0.5);
        CHECK(std::abs(bc(0, f, 1) - 20.0) < 0.5);
        CHECK(std::abs(bc(0, f, 2)) < 0.5);
        CHECK(std::abs(bc(0, f, 3)) < 0.5);
    }
}
