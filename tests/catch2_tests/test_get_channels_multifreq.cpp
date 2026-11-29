// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Tests of quadriga_lib::get_channels_multifreq: input validation, output sizes, agreement with
// get_channels_spherical at a single frequency, delays for radio and acoustic propagation speeds, interpolation
// of path gain (linear) and M (SLERP) between input frequencies and clamping outside them, unsorted frequency
// grids, frequency-dependent patterns and coupling, add_fake_los_path, 0 paths, the complex output, aliasing, the
// tilt convention and the AVX2 kernel. Oracles are closed-form path lengths and phases (k L) on axis-aligned
// geometry and the single-frequency function.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "quadriga_lib.hpp"
#include "qd_test_complex.hpp"

#include <cmath>
#include <limits>
#include <string>
#include <vector>

// Wraps a single-frequency arrayant into a 1-element vector
template <typename dtype>
static std::vector<quadriga_lib::arrayant<dtype>> wrap_single(const quadriga_lib::arrayant<dtype> &ant)
{
    return {ant};
}

// ---- Input validation ----

TEST_CASE("Multifreq - Empty TX array throws")
{
    std::vector<quadriga_lib::arrayant<double>> tx, rx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    arma::mat fbs(3, 1, arma::fill::zeros), lbs(3, 1, arma::fill::zeros);
    arma::mat pg(1, 1, arma::fill::ones);
    arma::vec pl = {1.0};
    arma::cube M(8, 1, 1, arma::fill::zeros); M(0, 0, 0) = 1.0;
    arma::vec fi = {1e9}, fo = {1e9};
    std::vector<arma::cube> cr, ci, dl;
    std::vector<arma::cx_cube> cx_cr;
    REQUIRE_THROWS_AS(
        quadriga_lib::get_channels_multifreq(tx, rx, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                              {10.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                              fbs, lbs, pg, pl, M, fi, fo, cx_cr, dl),
        std::invalid_argument);
}

TEST_CASE("Multifreq - fbs_pos with columns but no rows throws")
{
    // [0, 4] has no elements but 4 columns; with all other path inputs empty it is missing data, not 0 paths
    auto tx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0)), rx = tx;
    arma::mat fbs(0, 4), lbs, pg;
    arma::vec pl;
    arma::cube M;
    arma::vec fi = {1e9}, fo = {1e9};
    std::vector<arma::cube> cr, ci, dl;
    std::vector<arma::cx_cube> cx_cr;
    for (bool fake_los : {false, true})
        REQUIRE_THROWS_AS(
            quadriga_lib::get_channels_multifreq(tx, rx, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                                  {10.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                                  fbs, lbs, pg, pl, M, fi, fo, cx_cr, dl, false, fake_los),
            std::invalid_argument);
}

TEST_CASE("Multifreq - Empty RX array throws")
{
    std::vector<quadriga_lib::arrayant<double>> rx;
    auto tx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    arma::mat fbs(3, 1, arma::fill::zeros), lbs(3, 1, arma::fill::zeros);
    arma::mat pg(1, 1, arma::fill::ones);
    arma::vec pl = {1.0};
    arma::cube M(8, 1, 1, arma::fill::zeros); M(0, 0, 0) = 1.0;
    arma::vec fi = {1e9}, fo = {1e9};
    std::vector<arma::cube> cr, ci, dl;
    std::vector<arma::cx_cube> cx_cr;
    REQUIRE_THROWS_AS(
        quadriga_lib::get_channels_multifreq(tx, rx, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                              {10.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                              fbs, lbs, pg, pl, M, fi, fo, cx_cr, dl),
        std::invalid_argument);
}

TEST_CASE("Multifreq - Empty freq throws")
{
    auto tx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    auto rx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    arma::mat fbs(3, 1, arma::fill::zeros), lbs(3, 1, arma::fill::zeros);
    arma::mat pg(1, 1, arma::fill::ones);
    arma::vec pl = {1.0};
    arma::cube M(8, 1, 1, arma::fill::zeros); M(0, 0, 0) = 1.0;
    arma::vec fi, fo = {1e9}; // fi empty
    std::vector<arma::cube> cr, ci, dl;
    std::vector<arma::cx_cube> cx_cr;
    REQUIRE_THROWS_AS(
        quadriga_lib::get_channels_multifreq(tx, rx, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                              {10.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                              fbs, lbs, pg, pl, M, fi, fo, cx_cr, dl),
        std::invalid_argument);
}

TEST_CASE("Multifreq - Empty freq_new throws")
{
    auto tx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    auto rx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    arma::mat fbs(3, 1, arma::fill::zeros), lbs(3, 1, arma::fill::zeros);
    arma::mat pg(1, 1, arma::fill::ones);
    arma::vec pl = {1.0};
    arma::cube M(8, 1, 1, arma::fill::zeros); M(0, 0, 0) = 1.0;
    arma::vec fi = {1e9}, fo; // fo empty
    std::vector<arma::cube> cr, ci, dl;
    std::vector<arma::cx_cube> cx_cr;
    REQUIRE_THROWS_AS(
        quadriga_lib::get_channels_multifreq(tx, rx, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                              {10.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                              fbs, lbs, pg, pl, M, fi, fo, cx_cr, dl),
        std::invalid_argument);
}

TEST_CASE("Multifreq - Mismatched path_gain size throws")
{
    auto tx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    auto rx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    arma::mat fbs(3, 2, arma::fill::zeros), lbs(3, 2, arma::fill::zeros);
    fbs(0, 0) = 10.0; lbs(0, 0) = 10.0;
    fbs(0, 1) = 10.0; lbs(0, 1) = 10.0;
    arma::mat pg(3, 1, arma::fill::ones); // Wrong: 3 rows but only 2 paths
    arma::vec pl = {10.0, 10.0};
    arma::cube M(8, 2, 1, arma::fill::zeros); M(0, 0, 0) = 1.0; M(0, 1, 0) = 1.0;
    arma::vec fi = {1e9}, fo = {1e9};
    std::vector<arma::cube> cr, ci, dl;
    std::vector<arma::cx_cube> cx_cr;
    REQUIRE_THROWS_AS(
        quadriga_lib::get_channels_multifreq(tx, rx, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                              {10.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                              fbs, lbs, pg, pl, M, fi, fo, cx_cr, dl),
        std::invalid_argument);
}

TEST_CASE("Multifreq - M with wrong row count throws")
{
    auto tx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    auto rx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    arma::mat fbs(3, 1, arma::fill::zeros), lbs(3, 1, arma::fill::zeros);
    fbs(0, 0) = 10.0; lbs(0, 0) = 10.0;
    arma::mat pg(1, 1, arma::fill::ones);
    arma::vec pl = {10.0};
    arma::cube M(4, 1, 1, arma::fill::zeros); // Wrong: neither 8 nor 2
    arma::vec fi = {1e9}, fo = {1e9};
    std::vector<arma::cube> cr, ci, dl;
    std::vector<arma::cx_cube> cx_cr;
    REQUIRE_THROWS_AS(
        quadriga_lib::get_channels_multifreq(tx, rx, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                              {10.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                              fbs, lbs, pg, pl, M, fi, fo, cx_cr, dl),
        std::invalid_argument);
}

TEST_CASE("Multifreq - Non-positive propagation speed throws")
{
    auto tx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    auto rx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    arma::mat fbs(3, 1, arma::fill::zeros), lbs(3, 1, arma::fill::zeros);
    fbs(0, 0) = 10.0; lbs(0, 0) = 10.0;
    arma::mat pg(1, 1, arma::fill::ones);
    arma::vec pl = {10.0};
    arma::cube M(8, 1, 1, arma::fill::zeros); M(0, 0, 0) = 1.0;
    arma::vec fi = {1e9}, fo = {1e9};
    std::vector<arma::cube> cr, ci, dl;
    std::vector<arma::cx_cube> cx_cr;
    REQUIRE_THROWS_AS(
        quadriga_lib::get_channels_multifreq(tx, rx, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                              {10.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                              fbs, lbs, pg, pl, M, fi, fo, cx_cr, dl,
                                              false, false, -1.0),
        std::invalid_argument);
}

TEST_CASE("Multifreq - Non-finite TX or RX position or orientation throws")
{
    auto ant = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    arma::mat fbs = arma::vec({5.0, 5.0, 0.0});
    arma::mat pg(1, 1, arma::fill::ones);
    arma::vec pl = {15.0};
    arma::cube M(8, 1, 1, arma::fill::zeros);
    M(0, 0, 0) = 1.0, M(6, 0, 0) = -1.0;
    arma::mat fbs_0, pg_0;
    arma::vec pl_0;
    arma::cube M_0;
    arma::vec fi = {1e9}, fo = {1e9};
    std::vector<arma::cube> cr, ci, dl;
    std::vector<arma::cx_cube> cx_cr;

    // Pose values Tx, Ty, Tz, Tb, Tt, Th, Rx, Ry, Rz, Rb, Rt, Rh; the baseline is a valid link
    auto call = [&](const arma::vec &v, bool no_paths)
    {
        quadriga_lib::get_channels_multifreq<double>(ant, ant, {v(0), v(1), v(2)}, {v(3), v(4), v(5)},
                                                     {v(6), v(7), v(8)}, {v(9), v(10), v(11)},
                                                     no_paths ? fbs_0 : fbs, no_paths ? fbs_0 : fbs,
                                                     no_paths ? pg_0 : pg, no_paths ? pl_0 : pl,
                                                     no_paths ? M_0 : M, fi, fo, cx_cr, dl, true, true);
        cr = qd_re(cx_cr);
        ci = qd_im(cx_cr);
    };
    const arma::vec base = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    CHECK_NOTHROW(call(base, false));
    CHECK_NOTHROW(call(base, true));

    for (double bad : {std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
                       std::numeric_limits<double>::quiet_NaN()})
        for (arma::uword i = 0; i < 12; ++i)
        {
            arma::vec v = base;
            v(i) = bad;
            CHECK_THROWS_AS(call(v, false), std::invalid_argument);
            CHECK_THROWS_AS(call(v, true), std::invalid_argument); // 0 paths, only the LOS slot
        }
}

// ---- Outputs ----

TEST_CASE("Multifreq - Output vector and cube dimensions")
{
    auto tx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    auto rx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    arma::mat fbs(3, 3, arma::fill::zeros), lbs(3, 3, arma::fill::zeros);
    fbs(0, 0) = 10.0; fbs(0, 1) = 10.0; fbs(0, 2) = 10.0;
    lbs(0, 0) = 10.0; lbs(0, 1) = 10.0; lbs(0, 2) = 10.0;
    arma::mat pg(3, 2, arma::fill::ones);
    arma::vec pl = {10.0, 10.0, 10.0};
    arma::cube M(8, 3, 2, arma::fill::zeros);
    M(0, 0, 0) = 1.0; M(0, 1, 0) = 1.0; M(0, 2, 0) = 1.0;
    M(0, 0, 1) = 1.0; M(0, 1, 1) = 1.0; M(0, 2, 1) = 1.0;
    arma::vec fi = {1e9, 2e9}, fo = {1e9, 1.5e9, 2e9, 3e9};
    std::vector<arma::cube> cr, ci, dl;
    std::vector<arma::cx_cube> cx_cr;

    quadriga_lib::get_channels_multifreq(tx, rx, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          {10.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          fbs, lbs, pg, pl, M, fi, fo, cx_cr, dl);
    cr = qd_re(cx_cr);
    ci = qd_im(cx_cr);

    REQUIRE(cr.size() == 4); // n_freq_new = 4
    REQUIRE(ci.size() == 4);
    REQUIRE(dl.size() == 4);
    for (int f = 0; f < 4; ++f)
    {
        CHECK(cr[f].n_rows == 1);    // n_rx_ports = 1
        CHECK(cr[f].n_cols == 1);    // n_tx_ports = 1
        CHECK(cr[f].n_slices == 3);  // n_path = 3
    }
}

TEST_CASE("Multifreq - Fake LOS adds extra path slice")
{
    auto tx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    auto rx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    arma::mat fbs(3, 1, arma::fill::zeros), lbs(3, 1, arma::fill::zeros);
    fbs(0, 0) = 5.0; fbs(1, 0) = 5.0; // NLOS path
    lbs(0, 0) = 5.0; lbs(1, 0) = 5.0;
    arma::mat pg(1, 1, arma::fill::ones);
    arma::vec pl = {15.0};
    arma::cube M(8, 1, 1, arma::fill::zeros); M(0, 0, 0) = 1.0;
    arma::vec fi = {1e9}, fo = {1e9};
    std::vector<arma::cube> cr, ci, dl;
    std::vector<arma::cx_cube> cx_cr;

    quadriga_lib::get_channels_multifreq(tx, rx, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          {10.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          fbs, lbs, pg, pl, M, fi, fo, cx_cr, dl,
                                          false, true);
    cr = qd_re(cx_cr);
    ci = qd_im(cx_cr); // add_fake_los_path = true

    REQUIRE(cr[0].n_slices == 2); // 1 path + 1 fake LOS = 2
}

TEST_CASE("Multifreq - Matches get_channels_spherical for single freq, single entry")
{
    double C = 299792458.0;
    double fc = 2997924580.0; // 10 * C (wavelength = 0.1 m)

    auto ant_single = quadriga_lib::generate_antenna<double>("omni", 1.0);
    quadriga_lib::copy_element(ant_single, 0, {1});
    ant_single.element_pos(1, 0) = 1.0;
    ant_single.element_pos(1, 1) = -1.0;
    ant_single.e_theta.slice(1) *= 2;

    auto ant_vec = wrap_single(ant_single);

    arma::mat fbs(3, 2, arma::fill::zeros), lbs(3, 2, arma::fill::zeros);
    fbs(0, 0) = 10.0; fbs(2, 0) = 1.0;   // NLOS scatterer at (10, 0, 2)
    fbs(0, 1) = 20.0; fbs(2, 1) = 1.0;   // LOS at RX position
    lbs = fbs;

    arma::vec pg_vec = {1.0, 0.25}, pl_vec = {0.0, 0.0};
    arma::mat pg_mat(2, 1);
    pg_mat.col(0) = pg_vec;

    arma::mat M_single(8, 2, arma::fill::zeros);
    M_single(0, 0) = 1.0; M_single(6, 0) = -1.0;
    M_single(0, 1) = 1.0; M_single(6, 1) = -1.0;
    arma::cube M_multi(8, 2, 1);
    M_multi.slice(0) = M_single;

    arma::vec fi = {fc}, fo = {fc};

    // Single-frequency reference
    arma::cube cr_ref, ci_ref, dl_ref;
    arma::cx_cube cx_cr_ref;
    quadriga_lib::get_channels_spherical(ant_single, ant_single,
                                          {0.0, 0.0, 1.0}, {0.0, 0.0, 0.0},
                                          {20.0, 0.0, 1.0}, {0.0, 0.0, 0.0},
                                          fbs, fbs, pg_vec, pl_vec, M_single,
                                          cx_cr_ref, dl_ref, fc, true);
    cr_ref = qd_re(cx_cr_ref);
    ci_ref = qd_im(cx_cr_ref);

    // Multi-frequency version
    std::vector<arma::cube> cr, ci, dl;
    std::vector<arma::cx_cube> cx_cr;
    quadriga_lib::get_channels_multifreq(ant_vec, ant_vec,
                                          {0.0, 0.0, 1.0}, {0.0, 0.0, 0.0},
                                          {20.0, 0.0, 1.0}, {0.0, 0.0, 0.0},
                                          fbs, fbs, pg_mat, pl_vec, M_multi,
                                          fi, fo, cx_cr, dl, true);
    cr = qd_re(cx_cr);
    ci = qd_im(cx_cr);

    REQUIRE(cr.size() == 1);
    CHECK(arma::approx_equal(cr[0], cr_ref, "absdiff", 5e-6));
    CHECK(arma::approx_equal(ci[0], ci_ref, "absdiff", 5e-6));
    CHECK(arma::approx_equal(dl[0], dl_ref, "absdiff", 1e-6));
}

TEST_CASE("Multifreq - Speed of sound produces correct acoustic delays")
{
    double c_sound = 343.0; // m/s

    auto tx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    auto rx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));

    // LOS path: TX at origin, RX at (5, 0, 0)
    arma::mat fbs(3, 1, arma::fill::zeros), lbs(3, 1, arma::fill::zeros);
    fbs(0, 0) = 5.0; lbs(0, 0) = 5.0;
    arma::mat pg(1, 1, arma::fill::ones);
    arma::vec pl = {5.0};
    arma::cube M(2, 1, 1, arma::fill::zeros); M(0, 0, 0) = 1.0; // Scalar pressure
    arma::vec fi = {1000.0}, fo = {1000.0};
    std::vector<arma::cube> cr, ci, dl;
    std::vector<arma::cx_cube> cx_cr;

    // Absolute delays
    quadriga_lib::get_channels_multifreq(tx, rx, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          {5.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          fbs, lbs, pg, pl, M, fi, fo, cx_cr, dl,
                                          true, false, c_sound);
    cr = qd_re(cx_cr);
    ci = qd_im(cx_cr);

    double expected_delay = 5.0 / c_sound; // ~14.577 ms
    CHECK(std::abs(dl[0](0, 0, 0) - expected_delay) < 1e-12);

    // Relative delays (LOS delay subtracted)
    quadriga_lib::get_channels_multifreq(tx, rx, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          {5.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          fbs, lbs, pg, pl, M, fi, fo, cx_cr, dl,
                                          false, false, c_sound);
    cr = qd_re(cx_cr);
    ci = qd_im(cx_cr);

    CHECK(std::abs(dl[0](0, 0, 0)) < 1e-14); // LOS relative delay = 0
}

TEST_CASE("Multifreq - Radio vs acoustic delays differ by speed ratio")
{
    double c_radio = 299792458.0;
    double c_sound = 343.0;
    double dist = 10.0;

    auto tx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    auto rx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    arma::mat fbs(3, 1, arma::fill::zeros), lbs(3, 1, arma::fill::zeros);
    fbs(0, 0) = dist; lbs(0, 0) = dist;
    arma::mat pg(1, 1, arma::fill::ones);
    arma::vec pl = {dist};
    arma::cube M(2, 1, 1, arma::fill::zeros); M(0, 0, 0) = 1.0;
    arma::vec fi = {1e9}, fo = {1e9};
    std::vector<arma::cube> cr_r, ci_r, dl_r, cr_a, ci_a, dl_a;
    std::vector<arma::cx_cube> cx_cr_a;
    std::vector<arma::cx_cube> cx_cr_r;

    quadriga_lib::get_channels_multifreq(tx, rx, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          {dist, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          fbs, lbs, pg, pl, M, fi, fo, cx_cr_r, dl_r,
                                          true, false, c_radio);
    cr_r = qd_re(cx_cr_r);
    ci_r = qd_im(cx_cr_r);

    quadriga_lib::get_channels_multifreq(tx, rx, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          {dist, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          fbs, lbs, pg, pl, M, fi, fo, cx_cr_a, dl_a,
                                          true, false, c_sound);
    cr_a = qd_re(cx_cr_a);
    ci_a = qd_im(cx_cr_a);

    double ratio = dl_a[0](0, 0, 0) / dl_r[0](0, 0, 0);
    CHECK(std::abs(ratio - c_radio / c_sound) < 1e-6);
}

TEST_CASE("Multifreq - Scalar M (2 rows) produces same VV result as full M (8 rows)")
{
    auto tx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    auto rx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    arma::mat fbs(3, 1, arma::fill::zeros), lbs(3, 1, arma::fill::zeros);
    fbs(0, 0) = 10.0; lbs(0, 0) = 10.0;
    arma::mat pg(1, 1, arma::fill::ones);
    arma::vec pl = {10.0};

    // Full Jones: only VV is set
    arma::cube M_full(8, 1, 1, arma::fill::zeros);
    M_full(0, 0, 0) = 0.8;  // ReVV
    M_full(1, 0, 0) = 0.3;  // ImVV

    // Scalar: identical VV
    arma::cube M_scalar(2, 1, 1, arma::fill::zeros);
    M_scalar(0, 0, 0) = 0.8;
    M_scalar(1, 0, 0) = 0.3;

    arma::vec fi = {1e9}, fo = {1e9};
    std::vector<arma::cube> cr_f, ci_f, dl_f, cr_s, ci_s, dl_s;
    std::vector<arma::cx_cube> cx_cr_s;
    std::vector<arma::cx_cube> cx_cr_f;

    quadriga_lib::get_channels_multifreq(tx, rx, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          {10.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          fbs, lbs, pg, pl, M_full, fi, fo, cx_cr_f, dl_f);
    cr_f = qd_re(cx_cr_f);
    ci_f = qd_im(cx_cr_f);

    quadriga_lib::get_channels_multifreq(tx, rx, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          {10.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          fbs, lbs, pg, pl, M_scalar, fi, fo, cx_cr_s, dl_s);
    cr_s = qd_re(cx_cr_s);
    ci_s = qd_im(cx_cr_s);

    CHECK(arma::approx_equal(cr_f[0], cr_s[0], "absdiff", 1e-12));
    CHECK(arma::approx_equal(ci_f[0], ci_s[0], "absdiff", 1e-12));
    CHECK(arma::approx_equal(dl_f[0], dl_s[0], "absdiff", 1e-14));
}

TEST_CASE("Multifreq - Path gain linearly interpolated across frequency")
{
    auto tx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    auto rx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    arma::mat fbs(3, 1, arma::fill::zeros), lbs(3, 1, arma::fill::zeros);
    fbs(0, 0) = 10.0; lbs(0, 0) = 10.0;
    arma::vec pl = {10.0};

    // Path gain: 1.0 at 1 GHz, 4.0 at 2 GHz
    arma::mat pg = {{1.0, 4.0}};
    arma::cube M(2, 1, 2, arma::fill::zeros);
    M(0, 0, 0) = 1.0; M(0, 0, 1) = 1.0;
    arma::vec fi = {1e9, 2e9};

    // Query at midpoint → path_gain should be 2.5 → amplitude = sqrt(2.5)
    arma::vec fo = {1.5e9};
    std::vector<arma::cube> cr, ci, dl;
    std::vector<arma::cx_cube> cx_cr;
    quadriga_lib::get_channels_multifreq(tx, rx, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          {10.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          fbs, lbs, pg, pl, M, fi, fo, cx_cr, dl,
                                          true, false, 299792458.0);
    cr = qd_re(cx_cr);
    ci = qd_im(cx_cr);

    double amp = std::sqrt(cr[0](0, 0, 0) * cr[0](0, 0, 0) + ci[0](0, 0, 0) * ci[0](0, 0, 0));
    double expected_amp = std::sqrt(2.5); // Linear interpolation of gain, then sqrt
    CHECK(std::abs(amp - expected_amp) < 0.01);
}

TEST_CASE("Multifreq - M interpolated with SLERP (phase rotation)")
{
    // M rotates from (1,0) to (0,1) across frequency → 90° phase shift
    auto tx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    auto rx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    arma::mat fbs(3, 1, arma::fill::zeros), lbs(3, 1, arma::fill::zeros);
    fbs(0, 0) = 10.0; lbs(0, 0) = 10.0;
    arma::vec pl = {10.0};
    arma::mat pg(1, 2, arma::fill::ones);

    arma::cube M(2, 1, 2, arma::fill::zeros);
    M(0, 0, 0) = 1.0; // ReVV = 1 at freq[0]
    M(1, 0, 1) = 1.0; // ImVV = 1 at freq[1] (90° phase)

    arma::vec fi = {1e9, 2e9}, fo = {1.5e9}; // midpoint
    std::vector<arma::cube> cr, ci, dl;
    std::vector<arma::cx_cube> cx_cr;
    quadriga_lib::get_channels_multifreq(tx, rx, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          {10.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          fbs, lbs, pg, pl, M, fi, fo, cx_cr, dl,
                                          true, false, 299792458.0);
    cr = qd_re(cx_cr);
    ci = qd_im(cx_cr);

    // SLERP at midpoint: phase = 45° → both re and im components should be similar magnitude
    double amp = std::sqrt(cr[0](0, 0, 0) * cr[0](0, 0, 0) + ci[0](0, 0, 0) * ci[0](0, 0, 0));
    CHECK(amp > 0.5); // Should be ~1.0 (amplitude preserved by slerp)
    CHECK(amp < 1.5);
}

TEST_CASE("Multifreq - Extrapolation clamps path gain and M")
{
    auto tx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    auto rx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    arma::mat fbs(3, 1, arma::fill::zeros), lbs(3, 1, arma::fill::zeros);
    fbs(0, 0) = 10.0; lbs(0, 0) = 10.0;
    arma::vec pl = {10.0};
    arma::mat pg = {{1.0, 4.0}};
    arma::cube M(2, 1, 2, arma::fill::zeros);
    M(0, 0, 0) = 1.0; M(0, 0, 1) = 1.0;
    arma::vec fi = {1e9, 2e9};

    // Query below range → clamp to first
    arma::vec fo_lo = {100.0};
    std::vector<arma::cube> cr_lo, ci_lo, dl_lo;
    std::vector<arma::cx_cube> cx_cr_lo;
    quadriga_lib::get_channels_multifreq(tx, rx, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          {10.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          fbs, lbs, pg, pl, M, fi, fo_lo, cx_cr_lo, dl_lo);
    cr_lo = qd_re(cx_cr_lo);
    ci_lo = qd_im(cx_cr_lo);

    // Query at exact first entry
    arma::vec fo_ex = {1e9};
    std::vector<arma::cube> cr_ex, ci_ex, dl_ex;
    std::vector<arma::cx_cube> cx_cr_ex;
    quadriga_lib::get_channels_multifreq(tx, rx, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          {10.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          fbs, lbs, pg, pl, M, fi, fo_ex, cx_cr_ex, dl_ex);
    cr_ex = qd_re(cx_cr_ex);
    ci_ex = qd_im(cx_cr_ex);

    // Clamped below should use gain=1.0 (first entry), same as exact first entry
    // The phases differ (other wave number), the amplitudes match
    double amp_lo = std::sqrt(cr_lo[0](0, 0, 0) * cr_lo[0](0, 0, 0) + ci_lo[0](0, 0, 0) * ci_lo[0](0, 0, 0));
    double amp_ex = std::sqrt(cr_ex[0](0, 0, 0) * cr_ex[0](0, 0, 0) + ci_ex[0](0, 0, 0) * ci_ex[0](0, 0, 0));
    CHECK(std::abs(amp_lo - amp_ex) < 1e-10);
}

TEST_CASE("Multifreq - Multiple output frequencies produce correct count and finite values")
{
    auto tx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    auto rx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    arma::mat fbs(3, 1, arma::fill::zeros), lbs(3, 1, arma::fill::zeros);
    fbs(0, 0) = 10.0; lbs(0, 0) = 10.0;
    arma::mat pg(1, 1, arma::fill::ones);
    arma::vec pl = {10.0};
    arma::cube M(2, 1, 1, arma::fill::zeros); M(0, 0, 0) = 1.0;
    arma::vec fi = {1e9};

    arma::vec fo = arma::linspace(500e6, 3e9, 20);
    std::vector<arma::cube> cr, ci, dl;
    std::vector<arma::cx_cube> cx_cr;
    quadriga_lib::get_channels_multifreq(tx, rx, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          {10.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          fbs, lbs, pg, pl, M, fi, fo, cx_cr, dl);
    cr = qd_re(cx_cr);
    ci = qd_im(cx_cr);

    REQUIRE(cr.size() == 20);
    for (arma::uword f = 0; f < 20; ++f)
    {
        CHECK(cr[f].is_finite());
        CHECK(ci[f].is_finite());
        CHECK(dl[f].is_finite());
    }
}

TEST_CASE("Multifreq - GHz antenna with frequency-dependent pattern")
{
    // Build multi-frequency antenna (pattern changes with frequency)
    arma::vec ghz_freqs = {1.0e9, 2.0e9, 3.0e9};
    std::vector<quadriga_lib::arrayant<double>> tx_vec;
    for (arma::uword i = 0; i < ghz_freqs.n_elem; ++i)
    {
        auto ant = quadriga_lib::generate_antenna<double>("custom", 1.0, NAN, {90.0, 90.0});
        double scale = 1.0 + 0.5 * (double)i;
        ant.e_theta *= scale;
        ant.center_freq = ghz_freqs[i];
        tx_vec.push_back(ant);
    }
    auto rx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));

    arma::mat fbs(3, 1, arma::fill::zeros), lbs(3, 1, arma::fill::zeros);
    fbs(0, 0) = 10.0; lbs(0, 0) = 10.0;
    arma::mat pg(1, 1, arma::fill::ones);
    arma::vec pl = {10.0};
    arma::cube M(8, 1, 1, arma::fill::zeros); M(0, 0, 0) = 1.0; M(6, 0, 0) = -1.0;
    arma::vec fi = {1e9}, fo = {1e9, 2e9, 3e9};
    std::vector<arma::cube> cr, ci, dl;
    std::vector<arma::cx_cube> cx_cr;

    quadriga_lib::get_channels_multifreq(tx_vec, rx, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          {10.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          fbs, lbs, pg, pl, M, fi, fo, cx_cr, dl);
    cr = qd_re(cx_cr);
    ci = qd_im(cx_cr);

    REQUIRE(cr.size() == 3);
    // Amplitude should increase with frequency (pattern scales up)
    double a0 = std::sqrt(cr[0](0, 0, 0) * cr[0](0, 0, 0) + ci[0](0, 0, 0) * ci[0](0, 0, 0));
    double a1 = std::sqrt(cr[1](0, 0, 0) * cr[1](0, 0, 0) + ci[1](0, 0, 0) * ci[1](0, 0, 0));
    double a2 = std::sqrt(cr[2](0, 0, 0) * cr[2](0, 0, 0) + ci[2](0, 0, 0) * ci[2](0, 0, 0));
    CHECK(a1 > a0);
    CHECK(a2 > a1);
}

TEST_CASE("Multifreq - Acoustic 2-way speaker with omni microphone (documentation example)")
{
    // Build a 2-way speaker as TX (source)
    arma::vec freqs = {100.0, 500.0, 1000.0, 5000.0, 10000.0};
    auto tx_woofer = quadriga_lib::generate_speaker<double>(
        "piston", 0.083, 50.0, 3000.0, 12.0, 24.0, 87.0, "hemisphere",
        0.0, 0.0, 0.0, 0.20, 0.30, freqs, 10.0);
    auto tx_tweeter = quadriga_lib::generate_speaker<double>(
        "piston", 0.013, 1500.0, 20000.0, 24.0, 12.0, 90.0, "hemisphere",
        0.0, 0.0, 0.0, 0.20, 0.30, freqs, 10.0);
    auto tx = quadriga_lib::join_arrays(tx_woofer, tx_tweeter);

    // Omnidirectional microphone as RX (single entry, clamped for all frequencies)
    std::vector<quadriga_lib::arrayant<double>> rx = {quadriga_lib::generate_antenna<double>("omni", 1.0)};

    // Simple LOS path setup
    arma::mat fbs = arma::mat({0.5, 0.0, 0.0}).t();
    arma::mat lbs = arma::mat({0.5, 0.0, 0.0}).t();
    arma::vec path_length = {1.0};

    // Frequency-flat path gain and scalar Jones matrix
    arma::vec freq = {100.0, 10000.0};
    arma::mat path_gain_mat(1, 2, arma::fill::ones);
    arma::cube M_cube(2, 1, 2, arma::fill::zeros);
    M_cube(0, 0, 0) = 1.0; M_cube(0, 0, 1) = 1.0;

    arma::vec freq_new = {200.0, 1000.0, 5000.0};
    std::vector<arma::cube> coeff_re, coeff_im, delays;
    std::vector<arma::cx_cube> cx_coeff_re;

    quadriga_lib::get_channels_multifreq(tx, rx,
                                          {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          {1.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          fbs, lbs, path_gain_mat, path_length, M_cube,
                                          freq, freq_new, cx_coeff_re, delays,
                                          false, false, 343.0);
    coeff_re = qd_re(cx_coeff_re);
    coeff_im = qd_im(cx_coeff_re);

    REQUIRE(coeff_re.size() == 3);
    // TX has 2 elements (woofer + tweeter), RX has 1 element → [1, 2, 1]
    CHECK(coeff_re[0].n_rows == 1);
    CHECK(coeff_re[0].n_cols == 2);
    CHECK(coeff_re[0].n_slices == 1);

    for (int f = 0; f < 3; ++f)
    {
        CHECK(coeff_re[f].is_finite());
        CHECK(!coeff_re[f].has_nan());
        CHECK(delays[f].is_finite());
    }

    // Delays should all be zero (relative, LOS only)
    for (int f = 0; f < 3; ++f)
        CHECK(std::abs(delays[f](0, 0, 0)) < 1e-10);
}

TEST_CASE("Multifreq - Acoustic woofer dominates at low freq, tweeter at high freq")
{
    arma::vec freqs = {100.0, 500.0, 1000.0, 5000.0, 10000.0};
    auto tx_woofer = quadriga_lib::generate_speaker<double>(
        "piston", 0.083, 50.0, 3000.0, 12.0, 24.0, 87.0, "hemisphere",
        0.0, 0.0, 0.0, 0.20, 0.30, freqs, 10.0);
    auto tx_tweeter = quadriga_lib::generate_speaker<double>(
        "piston", 0.013, 1500.0, 20000.0, 24.0, 12.0, 90.0, "hemisphere",
        0.0, 0.0, 0.0, 0.20, 0.30, freqs, 10.0);
    auto tx = quadriga_lib::join_arrays(tx_woofer, tx_tweeter);
    std::vector<quadriga_lib::arrayant<double>> rx = {quadriga_lib::generate_antenna<double>("omni", 1.0)};

    arma::mat fbs = arma::mat({2.0, 0.0, 0.0}).t();
    arma::mat lbs = arma::mat({2.0, 0.0, 0.0}).t();
    arma::vec pl = {2.0};
    arma::vec fi = {100.0, 10000.0};
    arma::mat pg(1, 2, arma::fill::ones);
    arma::cube M(2, 1, 2, arma::fill::zeros);
    M(0, 0, 0) = 1.0; M(0, 0, 1) = 1.0;

    // Query at low and high frequency
    arma::vec fo = {200.0, 8000.0};
    std::vector<arma::cube> cr, ci, dl;
    std::vector<arma::cx_cube> cx_cr;
    quadriga_lib::get_channels_multifreq(tx, rx, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          {2.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          fbs, lbs, pg, pl, M, fi, fo, cx_cr, dl,
                                          true, false, 343.0);
    cr = qd_re(cx_cr);
    ci = qd_im(cx_cr);

    // At 200 Hz: woofer (col 0) should dominate over tweeter (col 1)
    double woof_200 = std::sqrt(cr[0](0, 0, 0) * cr[0](0, 0, 0) + ci[0](0, 0, 0) * ci[0](0, 0, 0));
    double tweet_200 = std::sqrt(cr[0](0, 1, 0) * cr[0](0, 1, 0) + ci[0](0, 1, 0) * ci[0](0, 1, 0));
    CHECK(woof_200 > tweet_200 * 3.0);

    // At 8000 Hz: tweeter (col 1) should dominate over woofer (col 0)
    double woof_8k = std::sqrt(cr[1](0, 0, 0) * cr[1](0, 0, 0) + ci[1](0, 0, 0) * ci[1](0, 0, 0));
    double tweet_8k = std::sqrt(cr[1](0, 1, 0) * cr[1](0, 1, 0) + ci[1](0, 1, 0) * ci[1](0, 1, 0));
    CHECK(tweet_8k > woof_8k * 2.0);
}

TEST_CASE("Multifreq - Full polarimetric Jones with cross-pol coupling")
{
    // Create a cross-pol probe as RX (has both V and H response)
    auto probe = quadriga_lib::generate_antenna<double>("xpol", 1.0);
    auto tx_ant = quadriga_lib::generate_antenna<double>("omni", 1.0);
    auto tx = wrap_single(tx_ant);
    auto rx = wrap_single(probe);

    arma::mat fbs(3, 1, arma::fill::zeros), lbs(3, 1, arma::fill::zeros);
    fbs(0, 0) = 10.0; lbs(0, 0) = 10.0;
    arma::mat pg(1, 1, arma::fill::ones);
    arma::vec pl = {10.0};

    // Jones with VH cross-pol term
    arma::cube M(8, 1, 1, arma::fill::zeros);
    M(0, 0, 0) = 1.0;  // ReVV
    M(2, 0, 0) = 0.5;  // ReVH (cross-pol)
    M(6, 0, 0) = -1.0; // ReHH

    arma::vec fi = {1e9}, fo = {1e9};
    std::vector<arma::cube> cr, ci, dl;
    std::vector<arma::cx_cube> cx_cr;

    quadriga_lib::get_channels_multifreq(tx, rx, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          {10.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          fbs, lbs, pg, pl, M, fi, fo, cx_cr, dl);
    cr = qd_re(cx_cr);
    ci = qd_im(cx_cr);

    // RX probe has 2 elements (V+H) → output should be [2, 1, 1]
    REQUIRE(cr[0].n_rows == 2);
    REQUIRE(cr[0].n_cols == 1);

    // Both rows should have non-zero response due to cross-pol
    double amp_v = std::sqrt(cr[0](0, 0, 0) * cr[0](0, 0, 0) + ci[0](0, 0, 0) * ci[0](0, 0, 0));
    double amp_h = std::sqrt(cr[0](1, 0, 0) * cr[0](1, 0, 0) + ci[0](1, 0, 0) * ci[0](1, 0, 0));
    CHECK(amp_v > 0.1);
    CHECK(amp_h > 0.1);
}

TEST_CASE("Multifreq - TX orientation rotates pattern")
{
    auto ant = quadriga_lib::generate_antenna<double>("omni", 1.0);
    quadriga_lib::copy_element(ant, 0, {1});
    ant.element_pos(1, 0) = 15.0;
    ant.element_pos(1, 1) = -15.0;
    ant.e_theta.slice(1) *= 2;

    auto probe = quadriga_lib::generate_antenna<double>("xpol", 1.0);
    auto tx = wrap_single(ant);
    auto rx = wrap_single(probe);

    arma::mat fbs(3, 1, arma::fill::zeros), lbs(3, 1, arma::fill::zeros);
    fbs(0, 0) = 10.0; fbs(2, 0) = 1.0;
    lbs = fbs;
    arma::mat pg(1, 1, arma::fill::ones);
    arma::vec pl(1, arma::fill::zeros);
    arma::cube M(8, 1, 1, arma::fill::zeros);
    M(0, 0, 0) = 1.0; M(6, 0, 0) = -1.0;
    arma::vec fi = {2997924580.0}, fo = {2997924580.0};

    double pi = arma::datum::pi;

    // With -90° bank rotation
    std::vector<arma::cube> cr, ci, dl;
    std::vector<arma::cx_cube> cx_cr;
    quadriga_lib::get_channels_multifreq(tx, rx,
                                          {0.0, 0.0, 1.0}, {-pi / 2.0, 0.0, 0.0},
                                          {20.0, 0.0, 1.0}, {0.0, 0.0, 0.0},
                                          fbs, lbs, pg, pl, M, fi, fo, cx_cr, dl, false);
    cr = qd_re(cx_cr);
    ci = qd_im(cx_cr);

    REQUIRE(cr.size() == 1);
    CHECK(cr[0].n_rows == 2);    // xpol probe has 2 elements
    CHECK(cr[0].n_cols == 2);    // TX has 2 elements
    CHECK(cr[0].is_finite());
}

TEST_CASE("Multifreq - Different frequencies produce different phases")
{
    auto tx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    auto rx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    arma::mat fbs(3, 1, arma::fill::zeros), lbs(3, 1, arma::fill::zeros);
    fbs(0, 0) = 10.0; lbs(0, 0) = 10.0;
    arma::mat pg(1, 1, arma::fill::ones);
    arma::vec pl = {10.0};
    arma::cube M(2, 1, 1, arma::fill::zeros); M(0, 0, 0) = 1.0;
    arma::vec fi = {1e9};

    // Two different frequencies
    arma::vec fo = {1.0e9, 1.5e9};
    std::vector<arma::cube> cr, ci, dl;
    std::vector<arma::cx_cube> cx_cr;
    quadriga_lib::get_channels_multifreq(tx, rx, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          {10.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          fbs, lbs, pg, pl, M, fi, fo, cx_cr, dl, true);
    cr = qd_re(cx_cr);
    ci = qd_im(cx_cr);

    // Amplitudes should be the same (same gain, same antenna)
    double a0 = std::sqrt(cr[0](0, 0, 0) * cr[0](0, 0, 0) + ci[0](0, 0, 0) * ci[0](0, 0, 0));
    double a1 = std::sqrt(cr[1](0, 0, 0) * cr[1](0, 0, 0) + ci[1](0, 0, 0) * ci[1](0, 0, 0));
    CHECK(std::abs(a0 - a1) < 1e-10);

    // Phases should differ (different wave number)
    double p0 = std::atan2(-ci[0](0, 0, 0), cr[0](0, 0, 0));
    double p1 = std::atan2(-ci[1](0, 0, 0), cr[1](0, 0, 0));
    CHECK(std::abs(p0 - p1) > 1e-6);

    // Delays should be the same (geometry doesn't change)
    CHECK(std::abs(dl[0](0, 0, 0) - dl[1](0, 0, 0)) < 1e-14);
}

TEST_CASE("Multifreq - LOS and NLOS paths have different delays")
{
    auto tx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    auto rx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    double C = 299792458.0;

    // Path 0: LOS (FBS = LBS = RX position)
    // Path 1: NLOS via scatterer at (5, 5, 0)
    arma::mat fbs(3, 2, arma::fill::zeros), lbs(3, 2, arma::fill::zeros);
    fbs(0, 0) = 10.0; lbs(0, 0) = 10.0;        // LOS path
    fbs(0, 1) = 5.0;  fbs(1, 1) = 5.0;         // NLOS FBS
    lbs(0, 1) = 5.0;  lbs(1, 1) = 5.0;         // NLOS LBS (same as FBS = single bounce)

    double d_nlos = std::sqrt(25.0 + 25.0) + std::sqrt(25.0 + 25.0); // TX→FBS + LBS→RX
    arma::vec pl = {10.0, d_nlos};
    arma::mat pg(2, 1, arma::fill::ones);
    arma::cube M(8, 2, 1, arma::fill::zeros);
    M(0, 0, 0) = 1.0; M(0, 1, 0) = 1.0;
    M(6, 0, 0) = -1.0; M(6, 1, 0) = -1.0;
    arma::vec fi = {1e9}, fo = {1e9};

    std::vector<arma::cube> cr, ci, dl;
    std::vector<arma::cx_cube> cx_cr;
    quadriga_lib::get_channels_multifreq(tx, rx, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          {10.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          fbs, lbs, pg, pl, M, fi, fo, cx_cr, dl, true);
    cr = qd_re(cx_cr);
    ci = qd_im(cx_cr);

    double delay_los = dl[0](0, 0, 0);
    double delay_nlos = dl[0](0, 0, 1);
    CHECK(delay_los < delay_nlos); // LOS should be shorter
    CHECK(std::abs(delay_los - 10.0 / C) < 1e-12);
    CHECK(std::abs(delay_nlos - d_nlos / C) < 1e-10);
}

TEST_CASE("Multifreq - 2x2 MIMO output dimensions and element scaling")
{
    auto tx_ant = quadriga_lib::generate_antenna<double>("omni", 1.0);
    quadriga_lib::copy_element(tx_ant, 0, {1});
    tx_ant.element_pos(1, 0) = 0.5;
    tx_ant.element_pos(1, 1) = -0.5;
    tx_ant.e_theta.slice(1) *= 2.0;

    auto rx_ant = quadriga_lib::generate_antenna<double>("omni", 1.0);
    quadriga_lib::copy_element(rx_ant, 0, {1});

    auto tx = wrap_single(tx_ant);
    auto rx = wrap_single(rx_ant);

    arma::mat fbs(3, 1, arma::fill::zeros), lbs(3, 1, arma::fill::zeros);
    fbs(0, 0) = 20.0; lbs(0, 0) = 20.0;
    arma::mat pg(1, 1, arma::fill::ones);
    arma::vec pl = {20.0};
    arma::cube M(8, 1, 1, arma::fill::zeros);
    M(0, 0, 0) = 1.0; M(6, 0, 0) = -1.0;
    arma::vec fi = {1e9}, fo = {1e9};
    std::vector<arma::cube> cr, ci, dl;
    std::vector<arma::cx_cube> cx_cr;

    quadriga_lib::get_channels_multifreq(tx, rx, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          {20.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          fbs, lbs, pg, pl, M, fi, fo, cx_cr, dl);
    cr = qd_re(cx_cr);
    ci = qd_im(cx_cr);

    REQUIRE(cr[0].n_rows == 2);  // 2 RX elements
    REQUIRE(cr[0].n_cols == 2);  // 2 TX elements
    REQUIRE(cr[0].n_slices == 1);

    // TX element 1 has 2x gain → its column should have ~2x amplitude
    double a00 = std::sqrt(cr[0](0, 0, 0) * cr[0](0, 0, 0) + ci[0](0, 0, 0) * ci[0](0, 0, 0));
    double a01 = std::sqrt(cr[0](0, 1, 0) * cr[0](0, 1, 0) + ci[0](0, 1, 0) * ci[0](0, 1, 0));
    CHECK(std::abs(a01 / a00 - 2.0) < 0.1);
}

TEST_CASE("Multifreq - Float template compiles and runs")
{
    auto tx = wrap_single(quadriga_lib::generate_antenna<float>("omni", 1.0));
    auto rx = wrap_single(quadriga_lib::generate_antenna<float>("omni", 1.0));
    arma::fmat fbs(3, 1, arma::fill::zeros), lbs(3, 1, arma::fill::zeros);
    fbs(0, 0) = 10.0f; lbs(0, 0) = 10.0f;
    arma::fmat pg(1, 1, arma::fill::ones);
    arma::fvec pl = {10.0f};
    arma::fcube M(2, 1, 1, arma::fill::zeros); M(0, 0, 0) = 1.0f;
    arma::fvec fi = {1e9f}, fo = {1e9f, 2e9f};
    std::vector<arma::fcube> cr, ci, dl;
    std::vector<arma::cx_fcube> cx_cr;

    REQUIRE_NOTHROW(
        quadriga_lib::get_channels_multifreq(tx, rx, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f},
                                              {10.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f},
                                              fbs, lbs, pg, pl, M, fi, fo, cx_cr, dl));
        cr = qd_re(cx_cr);
        ci = qd_im(cx_cr);
    REQUIRE(cr.size() == 2);
    CHECK(cr[0].is_finite());
    CHECK(cr[1].is_finite());
}

TEST_CASE("Multifreq - Zero output frequency disables phase rotation")
{
    auto tx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    auto rx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    arma::mat fbs(3, 1, arma::fill::zeros), lbs(3, 1, arma::fill::zeros);
    fbs(0, 0) = 10.0; lbs(0, 0) = 10.0;
    arma::mat pg(1, 1, arma::fill::ones);
    arma::vec pl = {10.0};
    arma::cube M(2, 1, 1, arma::fill::zeros); M(0, 0, 0) = 1.0;

    // freq_new = 0 should disable phase (wave_number = 0)
    arma::vec fi = {1e9}, fo = {0.0};
    std::vector<arma::cube> cr, ci, dl;
    std::vector<arma::cx_cube> cx_cr;
    quadriga_lib::get_channels_multifreq(tx, rx, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          {10.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          fbs, lbs, pg, pl, M, fi, fo, cx_cr, dl, true);
    cr = qd_re(cx_cr);
    ci = qd_im(cx_cr);

    // With zero wave number: phase = 0, so coeff_im should be zero
    CHECK(std::abs(ci[0](0, 0, 0)) < 1e-14);
    // coeff_re should be +1.0 (unit gain, no phase rotation)
    CHECK(std::abs(cr[0](0, 0, 0) - 1.0) < 1e-10);
}

TEST_CASE("Multifreq - Multiple freq entries with varying path gain")
{
    auto tx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    auto rx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    arma::mat fbs(3, 1, arma::fill::zeros), lbs(3, 1, arma::fill::zeros);
    fbs(0, 0) = 10.0; lbs(0, 0) = 10.0;
    arma::vec pl = {10.0};

    // 3 freq: gain increases linearly
    arma::vec fi = {1e9, 2e9, 3e9};
    arma::mat pg = {{1.0, 4.0, 9.0}};
    arma::cube M(2, 1, 3, arma::fill::zeros);
    M(0, 0, 0) = 1.0; M(0, 0, 1) = 1.0; M(0, 0, 2) = 1.0;

    arma::vec fo = {1e9, 2e9, 3e9};
    std::vector<arma::cube> cr, ci, dl;
    std::vector<arma::cx_cube> cx_cr;
    quadriga_lib::get_channels_multifreq(tx, rx, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          {10.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          fbs, lbs, pg, pl, M, fi, fo, cx_cr, dl, true);
    cr = qd_re(cx_cr);
    ci = qd_im(cx_cr);

    // At exact freq entries: amplitude = sqrt(gain)
    double a0 = std::sqrt(cr[0](0, 0, 0) * cr[0](0, 0, 0) + ci[0](0, 0, 0) * ci[0](0, 0, 0));
    double a1 = std::sqrt(cr[1](0, 0, 0) * cr[1](0, 0, 0) + ci[1](0, 0, 0) * ci[1](0, 0, 0));
    double a2 = std::sqrt(cr[2](0, 0, 0) * cr[2](0, 0, 0) + ci[2](0, 0, 0) * ci[2](0, 0, 0));
    CHECK(std::abs(a0 - 1.0) < 0.01);
    CHECK(std::abs(a1 - 2.0) < 0.01);
    CHECK(std::abs(a2 - 3.0) < 0.01);
}

TEST_CASE("Multifreq - Absolute delay includes LOS, relative subtracts it")
{
    double C = 299792458.0;
    double dist = 20.0;

    auto tx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    auto rx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    arma::mat fbs(3, 1, arma::fill::zeros), lbs(3, 1, arma::fill::zeros);
    fbs(0, 0) = dist; lbs(0, 0) = dist;
    arma::mat pg(1, 1, arma::fill::ones);
    arma::vec pl = {dist};
    arma::cube M(2, 1, 1, arma::fill::zeros); M(0, 0, 0) = 1.0;
    arma::vec fi = {1e9}, fo = {1e9};
    std::vector<arma::cube> cr_a, ci_a, dl_a, cr_r, ci_r, dl_r;
    std::vector<arma::cx_cube> cx_cr_r;
    std::vector<arma::cx_cube> cx_cr_a;

    // Absolute
    quadriga_lib::get_channels_multifreq(tx, rx, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          {dist, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          fbs, lbs, pg, pl, M, fi, fo, cx_cr_a, dl_a, true);
    cr_a = qd_re(cx_cr_a);
    ci_a = qd_im(cx_cr_a);
    // Relative
    quadriga_lib::get_channels_multifreq(tx, rx, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          {dist, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          fbs, lbs, pg, pl, M, fi, fo, cx_cr_r, dl_r, false);
    cr_r = qd_re(cx_cr_r);
    ci_r = qd_im(cx_cr_r);

    CHECK(std::abs(dl_a[0](0, 0, 0) - dist / C) < 1e-12);
    CHECK(std::abs(dl_r[0](0, 0, 0)) < 1e-14); // LOS relative = 0
}

TEST_CASE("Multifreq - Sweep: amplitude stable, phase varies with frequency")
{
    auto tx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    auto rx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    arma::mat fbs(3, 1, arma::fill::zeros), lbs(3, 1, arma::fill::zeros);
    fbs(0, 0) = 10.0; lbs(0, 0) = 10.0;
    arma::mat pg(1, 1, arma::fill::ones);
    arma::vec pl = {10.0};
    arma::cube M(2, 1, 1, arma::fill::zeros); M(0, 0, 0) = 1.0;
    arma::vec fi = {1e9};

    arma::vec fo = arma::linspace(1e9, 3e9, 10);
    std::vector<arma::cube> cr, ci, dl;
    std::vector<arma::cx_cube> cx_cr;
    quadriga_lib::get_channels_multifreq(tx, rx, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          {10.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          fbs, lbs, pg, pl, M, fi, fo, cx_cr, dl, true);
    cr = qd_re(cx_cr);
    ci = qd_im(cx_cr);

    // All amplitudes should be identical (same antenna, same gain)
    double amp_ref = std::sqrt(cr[0](0, 0, 0) * cr[0](0, 0, 0) + ci[0](0, 0, 0) * ci[0](0, 0, 0));
    for (arma::uword f = 1; f < fo.n_elem; ++f)
    {
        double amp = std::sqrt(cr[f](0, 0, 0) * cr[f](0, 0, 0) + ci[f](0, 0, 0) * ci[f](0, 0, 0));
        CHECK(std::abs(amp - amp_ref) < 1e-10);
    }
}

TEST_CASE("Multifreq - Pre-allocated output vectors are reused")
{
    auto tx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    auto rx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    arma::mat fbs(3, 1, arma::fill::zeros), lbs(3, 1, arma::fill::zeros);
    fbs(0, 0) = 10.0; lbs(0, 0) = 10.0;
    arma::mat pg(1, 1, arma::fill::ones);
    arma::vec pl = {10.0};
    arma::cube M(2, 1, 1, arma::fill::zeros); M(0, 0, 0) = 1.0;
    arma::vec fi = {1e9}, fo = {1e9, 2e9};

    // Pre-allocate with correct sizes
    std::vector<arma::cx_cube> cx_cr(2);
    std::vector<arma::cube> dl(2);
    for (int f = 0; f < 2; ++f)
    {
        cx_cr[f].set_size(1, 1, 1);
        dl[f].set_size(1, 1, 1);
    }

    // Remember pointers
    std::complex<double> *p0 = cx_cr[0].memptr();
    std::complex<double> *p1 = cx_cr[1].memptr();

    quadriga_lib::get_channels_multifreq(tx, rx, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          {10.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          fbs, lbs, pg, pl, M, fi, fo, cx_cr, dl);

    // Memory should not have been reallocated (same pointers)
    CHECK(cx_cr[0].memptr() == p0);
    CHECK(cx_cr[1].memptr() == p1);
}

TEST_CASE("Multifreq - Acoustic single-bounce produces NLOS delay > LOS")
{
    double c_sound = 343.0;
    auto tx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    auto rx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));

    // TX at origin, RX at (3, 0, 0), scatterer on wall at (1.5, 2, 0)
    arma::mat fbs(3, 2, arma::fill::zeros), lbs(3, 2, arma::fill::zeros);
    fbs(0, 0) = 3.0; lbs(0, 0) = 3.0;                          // LOS
    fbs(0, 1) = 1.5; fbs(1, 1) = 2.0; lbs(0, 1) = 1.5; lbs(1, 1) = 2.0; // Wall reflection

    double d_los = 3.0;
    double d_nlos = std::sqrt(1.5 * 1.5 + 4.0) + std::sqrt(1.5 * 1.5 + 4.0);
    arma::vec pl = {d_los, d_nlos};
    arma::mat pg(2, 1);
    pg(0, 0) = 1.0; pg(1, 0) = 0.5;
    arma::cube M(2, 2, 1, arma::fill::zeros);
    M(0, 0, 0) = 1.0; M(0, 1, 0) = 1.0;
    arma::vec fi = {500.0}, fo = {500.0};
    std::vector<arma::cube> cr, ci, dl;
    std::vector<arma::cx_cube> cx_cr;

    quadriga_lib::get_channels_multifreq(tx, rx, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          {3.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          fbs, lbs, pg, pl, M, fi, fo, cx_cr, dl,
                                          true, false, c_sound);
    cr = qd_re(cx_cr);
    ci = qd_im(cx_cr);

    CHECK(dl[0](0, 0, 0) < dl[0](0, 0, 1));
    CHECK(std::abs(dl[0](0, 0, 0) - d_los / c_sound) < 1e-10);
    CHECK(std::abs(dl[0](0, 0, 1) - d_nlos / c_sound) < 1e-10);
}

TEST_CASE("Multifreq - Air absorption increases with frequency (acoustic)")
{
    double c_sound = 343.0;
    auto tx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    auto rx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    arma::mat fbs(3, 1, arma::fill::zeros), lbs(3, 1, arma::fill::zeros);
    fbs(0, 0) = 5.0; lbs(0, 0) = 5.0;
    arma::vec pl = {5.0};

    // Simulate air absorption: higher frequency → lower gain
    arma::vec fi = {200.0, 1000.0, 5000.0, 10000.0};
    arma::mat pg(1, 4);
    pg(0, 0) = 1.0; pg(0, 1) = 0.8; pg(0, 2) = 0.4; pg(0, 3) = 0.1;
    arma::cube M(2, 1, 4, arma::fill::zeros);
    for (arma::uword s = 0; s < 4; ++s) M(0, 0, s) = 1.0;

    arma::vec fo = {200.0, 5000.0, 10000.0};
    std::vector<arma::cube> cr, ci, dl;
    std::vector<arma::cx_cube> cx_cr;
    quadriga_lib::get_channels_multifreq(tx, rx, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          {5.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          fbs, lbs, pg, pl, M, fi, fo, cx_cr, dl,
                                          true, false, c_sound);
    cr = qd_re(cx_cr);
    ci = qd_im(cx_cr);

    // Amplitude should decrease with frequency
    double a_lo = std::sqrt(cr[0](0, 0, 0) * cr[0](0, 0, 0) + ci[0](0, 0, 0) * ci[0](0, 0, 0));
    double a_mid = std::sqrt(cr[1](0, 0, 0) * cr[1](0, 0, 0) + ci[1](0, 0, 0) * ci[1](0, 0, 0));
    double a_hi = std::sqrt(cr[2](0, 0, 0) * cr[2](0, 0, 0) + ci[2](0, 0, 0) * ci[2](0, 0, 0));
    CHECK(a_lo > a_mid);
    CHECK(a_mid > a_hi);
}

TEST_CASE("Multifreq - Frequency-dependent coupling produces different coefficients")
{
    // Build 2-element antenna with different coupling at two frequencies
    std::vector<quadriga_lib::arrayant<double>> tx_vec;
    for (int i = 0; i < 2; ++i)
    {
        auto ant = quadriga_lib::generate_antenna<double>("omni", 1.0);
        quadriga_lib::copy_element(ant, 0, {1});
        ant.center_freq = (i == 0) ? 1e9 : 2e9;

        // Coupling: mix elements differently at each frequency
        // At 1 GHz: port 0 = elem0 + 0.5*elem1, port 1 = 0.5*elem0 + elem1
        // At 2 GHz: port 0 = elem0, port 1 = elem1 (identity)
        if (i == 0)
        {
            ant.port_weights = arma::cx_mat(arma::mat({{1.0, 0.5}, {0.5, 1.0}}), arma::mat(2, 2, arma::fill::zeros));
        }
        // i==1: no coupling set → identity
        tx_vec.push_back(ant);
    }
    auto rx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));

    arma::mat fbs(3, 1, arma::fill::zeros), lbs(3, 1, arma::fill::zeros);
    fbs(0, 0) = 10.0; lbs(0, 0) = 10.0;
    arma::mat pg(1, 1, arma::fill::ones);
    arma::vec pl = {10.0};
    arma::cube M(8, 1, 1, arma::fill::zeros);
    M(0, 0, 0) = 1.0; M(6, 0, 0) = -1.0;
    arma::vec fi = {1e9}, fo = {1e9, 2e9};
    std::vector<arma::cube> cr, ci, dl;
    std::vector<arma::cx_cube> cx_cr;

    quadriga_lib::get_channels_multifreq(tx_vec, rx, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          {10.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          fbs, lbs, pg, pl, M, fi, fo, cx_cr, dl);
    cr = qd_re(cx_cr);
    ci = qd_im(cx_cr);

    REQUIRE(cr.size() == 2);
    // At 1 GHz (with coupling), ports should have mixed signals
    // At 2 GHz (identity coupling), ports should equal elements directly
    // The two frequency outputs should differ
    CHECK(!arma::approx_equal(cr[0], cr[1], "absdiff", 1e-6));
}

TEST_CASE("Multifreq - Reversed freq_new order gives consistent results")
{
    auto tx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    auto rx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    arma::mat fbs(3, 1, arma::fill::zeros), lbs(3, 1, arma::fill::zeros);
    fbs(0, 0) = 10.0; lbs(0, 0) = 10.0;
    arma::mat pg = {{1.0, 4.0}};
    arma::vec pl = {10.0};
    arma::cube M(2, 1, 2, arma::fill::zeros);
    M(0, 0, 0) = 1.0; M(0, 0, 1) = 1.0;
    arma::vec fi = {1e9, 2e9};

    arma::vec fo_fwd = {1.2e9, 1.8e9};
    arma::vec fo_rev = {1.8e9, 1.2e9};
    std::vector<arma::cube> cr_f, ci_f, dl_f, cr_r, ci_r, dl_r;
    std::vector<arma::cx_cube> cx_cr_r;
    std::vector<arma::cx_cube> cx_cr_f;

    quadriga_lib::get_channels_multifreq(tx, rx, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          {10.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          fbs, lbs, pg, pl, M, fi, fo_fwd, cx_cr_f, dl_f, true);
    cr_f = qd_re(cx_cr_f);
    ci_f = qd_im(cx_cr_f);
    quadriga_lib::get_channels_multifreq(tx, rx, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          {10.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          fbs, lbs, pg, pl, M, fi, fo_rev, cx_cr_r, dl_r, true);
    cr_r = qd_re(cx_cr_r);
    ci_r = qd_im(cx_cr_r);

    // Forward[0] = Reverse[1] and vice versa
    CHECK(arma::approx_equal(cr_f[0], cr_r[1], "absdiff", 1e-12));
    CHECK(arma::approx_equal(cr_f[1], cr_r[0], "absdiff", 1e-12));
    CHECK(arma::approx_equal(dl_f[0], dl_r[1], "absdiff", 1e-14));
    CHECK(arma::approx_equal(dl_f[1], dl_r[0], "absdiff", 1e-14));
}

// freq / freq_new need not be sorted: acoustic ray tracing puts the path-culling reference frequency first,
// e.g. {125, 16, 31.5, 63, 250}, where entries 1..3 lie below entry 0. A bracket search that clamps everything
// <= freq[0] to column 0 would collapse these bands onto the reference value.
TEST_CASE("Multifreq - Unsorted freq is not clamped to first entry")
{
    auto tx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    auto rx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));

    // Single path, omni patterns: coefficient magnitude reduces to sqrt(path_gain),
    // so a per-frequency gain maps directly to a per-frequency amplitude.
    arma::mat fbs(3, 1, arma::fill::zeros), lbs(3, 1, arma::fill::zeros);
    fbs(0, 0) = 10.0; lbs(0, 0) = 10.0;
    arma::vec pl = {10.0};

    // Reference frequency (125) first, three lower bands after it, one higher band last
    arma::vec fi = {125.0, 16.0, 31.5, 63.0, 250.0};

    // Distinct, identifiable gains per input frequency (perfect squares for clean sqrt)
    arma::mat pg = {{4.0, 9.0, 16.0, 25.0, 36.0}}; // [1 x n_freq]

    // Frequency-independent scalar pressure transfer (ReVV = 1) at every input frequency
    arma::cube M(2, 1, 5, arma::fill::zeros);
    for (arma::uword s = 0; s < 5; ++s) M(0, 0, s) = 1.0;

    // Output grid identical to input grid: every output frequency has an exact match,
    // so the result must be a pure passthrough of the matching column (no interpolation).
    arma::vec fo = fi;
    std::vector<arma::cube> cr, ci, dl;
    std::vector<arma::cx_cube> cx_cr;

    quadriga_lib::get_channels_multifreq(tx, rx, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          {10.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                          fbs, lbs, pg, pl, M, fi, fo, cx_cr, dl,
                                          true, false, 343.0);
    cr = qd_re(cx_cr);
    ci = qd_im(cx_cr);

    REQUIRE(cr.size() == 5);

    auto amp = [&](arma::uword k)
    {
        return std::sqrt(cr[k](0, 0, 0) * cr[k](0, 0, 0) + ci[k](0, 0, 0) * ci[k](0, 0, 0));
    };

    // Amplitude must track the gain of the matching input column, not column 0.
    // Ratios against the reference cancel any constant antenna / M / phase factor.
    double a_ref = amp(0); // freq 125 -> col 0, gain 4
    REQUIRE(a_ref > 0.0);
    CHECK(std::abs(amp(1) / a_ref - std::sqrt(9.0 / 4.0)) < 1e-9);  // 16   -> col 1
    CHECK(std::abs(amp(2) / a_ref - std::sqrt(16.0 / 4.0)) < 1e-9); // 31.5 -> col 2
    CHECK(std::abs(amp(3) / a_ref - std::sqrt(25.0 / 4.0)) < 1e-9); // 63   -> col 3
    CHECK(std::abs(amp(4) / a_ref - std::sqrt(36.0 / 4.0)) < 1e-9); // 250  -> col 4

    // The bands below the reference do not collapse onto the reference amplitude
    CHECK(std::abs(amp(1) - a_ref) > 1e-6);
    CHECK(std::abs(amp(2) - a_ref) > 1e-6);
    CHECK(std::abs(amp(3) - a_ref) > 1e-6);
}

TEST_CASE("Multifreq - NLOS delay and phase follow path_length")
{
    // Geometry: TX (0,0,0), RX (100,0,0), 3-bounce path via (30,40,0), (50,60,0), (70,40,0);
    // full length 156.5685 m, geometric TX-FBS-LBS-RX polyline 140 m
    const double C = 299792458.0;
    auto va = wrap_single(quadriga_lib::generate_antenna<double>("omni", 10.0));
    arma::u32_vec n_interact = {3};
    arma::mat coord = {{30.0, 50.0, 70.0}, {40.0, 60.0, 40.0}, {0.0, 0.0, 0.0}};
    arma::vec len;
    arma::mat fbs, lbs;
    quadriga_lib::coord2path<double>({0, 0, 0}, {100, 0, 0}, n_interact, coord, &len, &fbs, &lbs);
    const double L_true = 100.0 + 40.0 * std::sqrt(2.0);
    REQUIRE(std::abs(len(0) - L_true) < 1e-9);

    arma::mat pg(1, 1, arma::fill::ones);
    arma::cube M(8, 1, 1, arma::fill::zeros);
    M(0, 0, 0) = 1.0, M(6, 0, 0) = -1.0;
    arma::vec fi = {3.0e9}, fo = {2.9e9, 3.0e9, 3.1e9};

    for (double L : {0.0, 120.0, L_true, 300.0})
    {
        const double L_exp = (L < 140.0) ? 140.0 : L;
        arma::vec pl = {L};
        std::vector<arma::cube> cr, ci, dl;
        std::vector<arma::cx_cube> cx_cr;
        quadriga_lib::get_channels_multifreq<double>(va, va, {0, 0, 0}, {0, 0, 0}, {100, 0, 0}, {0, 0, 0},
                                                     fbs, lbs, pg, pl, M, fi, fo, cx_cr, dl, true, false);
        cr = qd_re(cx_cr);
        ci = qd_im(cx_cr);
        for (arma::uword f = 0; f < fo.n_elem; ++f)
        {
            const double k = 2.0 * arma::datum::pi * fo(f) / C;
            CHECK(std::abs(dl[f](0) * C - L_exp) < 1e-6);
            CHECK(std::abs(cr[f](0) - std::cos(k * L_exp)) < 1e-6);
            CHECK(std::abs(ci[f](0) + std::sin(k * L_exp)) < 1e-6);
        }

        // Relative delays subtract the TX-RX distance (100 m)
        quadriga_lib::get_channels_multifreq<double>(va, va, {0, 0, 0}, {0, 0, 0}, {100, 0, 0}, {0, 0, 0},
                                                     fbs, lbs, pg, pl, M, fi, fo, cx_cr, dl, false, false);
        cr = qd_re(cx_cr);
        ci = qd_im(cx_cr);
        CHECK(std::abs(dl[0](0) * C - (L_exp - 100.0)) < 1e-6);
    }

    // Acoustic propagation speed: the same lengths, delay = length / 343
    arma::vec pl = {L_true};
    std::vector<arma::cube> cr, ci, dl;
    std::vector<arma::cx_cube> cx_cr;
    quadriga_lib::get_channels_multifreq<double>(va, va, {0, 0, 0}, {0, 0, 0}, {100, 0, 0}, {0, 0, 0},
                                                 fbs, lbs, pg, pl, M, fi, fo, cx_cr, dl, true, false, 343.0);
    cr = qd_re(cx_cr);
    ci = qd_im(cx_cr);
    CHECK(std::abs(dl[0](0) * 343.0 - L_true) < 1e-6);
}

TEST_CASE("Multifreq - add_fake_los_path layout")
{
    // Always one extra output path; slot 0 holds the LOS path (zero power if none was found);
    // if a LOS path was present, its original slot holds a zero-power path.
    const double C = 299792458.0;
    auto va = wrap_single(quadriga_lib::generate_antenna<double>("omni", 10.0));
    arma::mat F(3, 3); // TX (0,0,0), RX (50,0,0)
    F.col(0) = arma::vec({20, 20, 0}), F.col(2) = arma::vec({30, -25, 0});
    arma::mat pg = arma::vec({0.5, 1.0, 0.25});
    arma::cube M(8, 3, 1, arma::fill::zeros);
    M.slice(0).row(0).fill(1.0), M.slice(0).row(6).fill(-1.0);
    arma::vec PL = {0.0, 50.0, 0.0}, fi = {1e9}, fo = {1e9};
    std::vector<arma::cube> cr, ci, dl;
    std::vector<arma::cx_cube> cx_cr;

    // Case 1: LOS path at input index 1
    F.col(1) = arma::vec({25, 0, 0});
    quadriga_lib::get_channels_multifreq<double>(va, va, {0, 0, 0}, {0, 0, 0}, {50, 0, 0}, {0, 0, 0}, F, F, pg, PL, M, fi, fo,
                                                 cx_cr, dl, true, true);
    cr = qd_re(cx_cr);
    ci = qd_im(cx_cr);
    REQUIRE(cr[0].n_slices == 4);
    arma::vec p = arma::vectorise(arma::square(cr[0]) + arma::square(ci[0]));
    CHECK(std::abs(p(0) - 1.0) < 1e-9);
    CHECK(std::abs(p(1) - 0.5) < 1e-9);
    CHECK(p(2) == 0.0);
    CHECK(std::abs(p(3) - 0.25) < 1e-9);
    CHECK(std::abs(dl[0](0) * C - 50.0) < 1e-6);

    // Case 2: no LOS path
    F.col(1) = arma::vec({25, 10, 0});
    quadriga_lib::get_channels_multifreq<double>(va, va, {0, 0, 0}, {0, 0, 0}, {50, 0, 0}, {0, 0, 0}, F, F, pg, PL, M, fi, fo,
                                                 cx_cr, dl, true, true);
    cr = qd_re(cx_cr);
    ci = qd_im(cx_cr);
    REQUIRE(cr[0].n_slices == 4);
    p = arma::vectorise(arma::square(cr[0]) + arma::square(ci[0]));
    CHECK(p(0) == 0.0);
    CHECK(std::abs(p(1) - 0.5) < 1e-9);
    CHECK(std::abs(p(2) - 1.0) < 1e-9);
    CHECK(std::abs(p(3) - 0.25) < 1e-9);
    CHECK(std::abs(dl[0](0) * C - 50.0) < 1e-6);
}

TEST_CASE("Multifreq - 0 paths with add_fake_los_path")
{
    // The output holds exactly the zero-power LOS path for every output frequency; its delays per antenna pair equal
    // those of a real LOS path with the same geometry; without add_fake_los_path, the outputs are empty
    const double C = 299792458.0;
    auto tx = quadriga_lib::generate_antenna<double>("omni", 10.0);
    quadriga_lib::copy_element(tx, 0, {1});
    tx.element_pos = {{0.3, -0.2}, {0.1, 0.4}, {0.0, 0.2}};
    tx.center_freq = 3e9;
    auto rx = tx;
    rx.port_weights = arma::cx_mat(arma::vec({1.0, 0.5}), arma::vec({0.0, 0.2})); // 2 elements, 1 port
    std::vector<quadriga_lib::arrayant<double>> txv = {tx}, rxv = {rx};

    const double Tx = 1, Ty = 2, Tz = 3, Rx = 11, Ry = -3, Rz = 5;
    const double dx = Rx - Tx, dy = Ry - Ty, dz = Rz - Tz, dist = std::sqrt(dx * dx + dy * dy + dz * dz);
    arma::mat f0(3, 0), g0(0, 1), fL = {0.5 * (Tx + Rx), 0.5 * (Ty + Ry), 0.5 * (Tz + Rz)}, gL = {1.0};
    fL = fL.t();
    arma::cube M0(8, 0, 1), ML(8, 1, 1, arma::fill::zeros);
    ML(0, 0, 0) = 1.0, ML(6, 0, 0) = -1.0;
    arma::vec e, len = {dist}, fin = {3e9}, fout = {3e9, 4e9};

    for (bool abs_delays : {true, false})
    {
        std::vector<arma::cube> cr, ci, dl, crL, ciL, dlL;
        std::vector<arma::cx_cube> cx_crL;
        std::vector<arma::cx_cube> cx_cr;
        quadriga_lib::get_channels_multifreq<double>(txv, rxv, {Tx, Ty, Tz}, {0, 0, 0.3}, {Rx, Ry, Rz}, {0, 0, -0.2},
                                                     f0, f0, g0, e, M0, fin, fout, cx_cr, dl, abs_delays, true);
        cr = qd_re(cx_cr);
        ci = qd_im(cx_cr);
        quadriga_lib::get_channels_multifreq<double>(txv, rxv, {Tx, Ty, Tz}, {0, 0, 0.3}, {Rx, Ry, Rz}, {0, 0, -0.2},
                                                     fL, fL, gL, len, ML, fin, fout, cx_crL, dlL, abs_delays, true);
        crL = qd_re(cx_crL);
        ciL = qd_im(cx_crL);
        REQUIRE(cr.size() == 2);
        for (size_t f = 0; f < 2; ++f)
        {
            REQUIRE(cr[f].n_rows == 1);
            REQUIRE(cr[f].n_cols == 2);
            REQUIRE(cr[f].n_slices == 1);
            REQUIRE(dl[f].n_slices == 1);
            CHECK(arma::all(arma::vectorise(cr[f]) == 0.0));
            CHECK(arma::all(arma::vectorise(ci[f]) == 0.0));
            CHECK(arma::approx_equal(dl[f].slice(0), dlL[f].slice(0), "absdiff", 1e-18));
            if (abs_delays)
                CHECK(std::abs(arma::mean(arma::vectorise(dl[f])) * C - dist) < 0.5);
            else
                CHECK(std::abs(arma::mean(arma::vectorise(dl[f])) * C) < 0.5);
        }
    }

    auto omni = quadriga_lib::generate_antenna<double>("omni", 10.0);
    std::vector<quadriga_lib::arrayant<double>> ov = {omni};
    std::vector<arma::cube> cr, ci, dl;
    std::vector<arma::cx_cube> cx_cr;
    quadriga_lib::get_channels_multifreq<double>(ov, ov, {0, 0, 0}, {0, 0, 0}, {10, 0, 0}, {0, 0, 0},
                                                 f0, f0, g0, e, M0, fin, fin, cx_cr, dl, true, true);
    cr = qd_re(cx_cr);
    ci = qd_im(cx_cr);
    REQUIRE(dl.size() == 1);
    REQUIRE(dl[0].n_elem == 1);
    CHECK(std::abs(dl[0](0) - 10.0 / C) < 1e-20);
    CHECK(cr[0](0) == 0.0);
    quadriga_lib::get_channels_multifreq<double>(ov, ov, {0, 0, 0}, {0, 0, 0}, {10, 0, 0}, {0, 0, 0},
                                                 f0, f0, g0, e, M0, fin, fin, cx_cr, dl, true, false);
    cr = qd_re(cx_cr);
    ci = qd_im(cx_cr);
    CHECK(dl[0].n_slices == 0); // without add_fake_los_path: empty outputs
}

TEST_CASE("Multifreq - 0 paths without add_fake_los_path")
{
    // Empty outputs of size [n_rx_ports, n_tx_ports, 0] for every output frequency
    auto tx = quadriga_lib::generate_antenna<double>("omni", 10.0);
    quadriga_lib::copy_element(tx, 0, {1});
    tx.center_freq = 3e9;
    auto rx = tx;
    rx.port_weights = arma::cx_mat(arma::vec({1.0, 0.5}), arma::vec({0.0, 0.2})); // 2 elements, 1 port
    std::vector<quadriga_lib::arrayant<double>> txv = {tx}, rxv = {rx};
    arma::mat f0(3, 0), g0(0, 1), fx, gx;
    arma::cube M0(8, 0, 1), Mx;
    arma::vec e, fin = {3e9}, fout = {3e9, 4e9};
    for (int k = 0; k < 2; ++k)
    {
        std::vector<arma::cx_cube> cc(3, arma::cx_cube(2, 2, 2, arma::fill::ones));
        std::vector<arma::cube> dl;
        quadriga_lib::get_channels_multifreq<double>(txv, rxv, {0, 0, 0}, {0, 0, 0}, {10, 0, 0}, {0, 0, 0},
                                                     k == 0 ? f0 : fx, k == 0 ? f0 : fx, k == 0 ? g0 : gx, e,
                                                     k == 0 ? M0 : Mx, fin, fout, cc, dl, true, false);
        REQUIRE(cc.size() == 2);
        REQUIRE(dl.size() == 2);
        for (size_t f = 0; f < 2; ++f)
        {
            CHECK(cc[f].n_rows == 1);
            CHECK(cc[f].n_cols == 2);
            CHECK(cc[f].n_slices == 0);
            CHECK(dl[f].n_rows == 1);
            CHECK(dl[f].n_cols == 2);
            CHECK(dl[f].n_slices == 0);
        }
    }
    // The frequency inputs are still checked
    std::vector<arma::cx_cube> cx_cr;
    std::vector<arma::cube> dl;
    CHECK_THROWS_AS(quadriga_lib::get_channels_multifreq<double>(txv, rxv, {0, 0, 0}, {0, 0, 0}, {10, 0, 0}, {0, 0, 0},
                                                                 f0, f0, g0, e, M0, fin, arma::vec(), cx_cr, dl, true, false),
                    std::invalid_argument);
}

TEST_CASE("Multifreq - outputs that alias inputs")
{
    auto tx = wrap_single(quadriga_lib::generate_antenna<double>("omni", 10.0));
    arma::mat fbs = arma::mat({10.0, 5.0, 0.0}).t(), pg = {1.0};
    arma::vec pl = {0.0}, fi = {1e9}, fo = {1e9, 2e9};
    arma::cube M(8, 1, 1, arma::fill::zeros);
    M(0, 0, 0) = 1.0, M(6, 0, 0) = -1.0;
    std::vector<arma::cx_cube> cx_cr;
    std::vector<arma::cube> dl;
    CHECK_NOTHROW(quadriga_lib::get_channels_multifreq(tx, tx, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {20.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                                        fbs, fbs, pg, pl, M, fi, fo, cx_cr, dl));
    REQUIRE(cx_cr.size() == 2);

    SECTION("Output is an input")
    {
        std::vector<arma::cx_cube> c_in(1, arma::cx_cube(4, 1, 1));
        arma::cube M_on_c_in(reinterpret_cast<double *>(c_in[0].memptr()), 8, 1, 1, false, true);
        CHECK_THROWS_AS(quadriga_lib::get_channels_multifreq(tx, tx, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {20.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                                              fbs, fbs, pg, pl, M_on_c_in, fi, fo, c_in, dl),
                        std::invalid_argument);
    }
    SECTION("Output shares memory with an input")
    {
        arma::mat pg_on_ci(reinterpret_cast<double *>(cx_cr[1].memptr()), 1, 1, false, true); // cx_cr[1] is [1, 1, 1] from the baseline call
        CHECK_THROWS_AS(quadriga_lib::get_channels_multifreq(tx, tx, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {20.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                                              fbs, fbs, pg_on_ci, pl, M, fi, fo, cx_cr, dl),
                        std::invalid_argument);
    }
}

TEST_CASE("get_channels_multifreq - a positive tilt points down (3GPP TR 38.901)")
{
    // The TX is 10 m above the RX and 10 m away: the RX is 45 degree below the TX. A beam along x reaches the other
    // end only when turned toward it: TX tilt +pi/4 (down); RX heading pi and tilt -pi/4 (up).
    const double q = arma::datum::pi / 4.0;
    const auto beam = wrap_single(quadriga_lib::generate_antenna<double>("custom", 5.0, NAN, {40.0, 40.0}));
    const auto omni = wrap_single(quadriga_lib::generate_antenna<double>("omni", 5.0));
    const arma::mat pos(arma::vec{5.0, 0.0, 5.0}), gain(1, 1, arma::fill::ones); // A scatterer on the LOS
    const arma::vec length = {0.0}, freq = {299792458.0};
    arma::cube M(8, 1, 1, arma::fill::zeros);
    M(0, 0, 0) = 1.0, M(6, 0, 0) = -1.0;
    auto power = [&](const std::vector<quadriga_lib::arrayant<double>> &tx, const std::vector<quadriga_lib::arrayant<double>> &rx,
                     double Tt, double Rt)
    {
        std::vector<arma::cube> cr, ci, dl;
        std::vector<arma::cx_cube> cx_cr;
        quadriga_lib::get_channels_multifreq(tx, rx, {0.0, 0.0, 10.0}, {0.0, Tt, 0.0}, {10.0, 0.0, 0.0}, {0.0, Rt, arma::datum::pi},
                                             pos, pos, gain, length, M, freq, freq, cx_cr, dl);
        cr = qd_re(cx_cr);
        ci = qd_im(cx_cr);
        return arma::accu(cr[0] % cr[0] + ci[0] % ci[0]);
    };
    CHECK(power(beam, omni, q, 0.0) > 100.0 * power(beam, omni, -q, 0.0));
    CHECK(power(omni, beam, 0.0, -q) > 100.0 * power(omni, beam, 0.0, q));

    // Element positions turn with the array as in get_channels_spherical (two elements along y, tilted and banked)
    auto pair = quadriga_lib::generate_antenna<double>("omni", 5.0);
    quadriga_lib::copy_element(pair, 0, {1});
    pair.element_pos = {{0.0, 0.0}, {1.0, -1.0}, {0.0, 0.0}};
    std::vector<arma::cube> cr, ci, dl;
    std::vector<arma::cx_cube> cx_cr;
    quadriga_lib::get_channels_multifreq(wrap_single(pair), wrap_single(pair), {0.0, 0.0, 10.0}, {-q, 0.5, 0.2}, {10.0, 0.0, 0.0},
                                         {0.3, -0.4, arma::datum::pi}, pos, pos, gain, length, M, freq, freq, cx_cr, dl);
    cr = qd_re(cx_cr);
    ci = qd_im(cx_cr);
    arma::cube sr, si, sd;
    arma::cx_cube cx_sr;
    const arma::vec g = {1.0};
    const arma::mat M1 = M.slice(0);
    quadriga_lib::get_channels_spherical<double>(pair, pair, {0.0, 0.0, 10.0}, {-q, 0.5, 0.2}, {10.0, 0.0, 0.0},
                                                 {0.3, -0.4, arma::datum::pi}, pos, pos, g, length, M1, cx_sr, sd, freq(0));
    sr = qd_re(cx_sr);
    si = qd_im(cx_sr);
    CHECK(arma::approx_equal(dl[0], sd, "absdiff", 1e-15));
    CHECK(arma::approx_equal(cr[0], sr, "absdiff", 1e-9));
    CHECK(arma::approx_equal(ci[0], si, "absdiff", 1e-9));
}

TEST_CASE("Multifreq - outputs that share memory with inputs or other outputs throw")
{
    auto ant = wrap_single(quadriga_lib::generate_antenna<double>("omni", 1.0));
    arma::mat fbs = arma::vec({10.0, 5.0, 0.0}), pg(1, 1, arma::fill::ones);
    arma::vec pl = {0.0}, fi = {1e9};
    arma::cube M(8, 1, 1, arma::fill::zeros);
    std::vector<arma::cube> dl;
    std::vector<arma::cx_cube> cx_cr;

    // A complex output that shares memory with an input throws
    std::vector<arma::cx_cube> alias;
    alias.emplace_back((std::complex<double> *)M.memptr(), 4, 1, 1, false, true);
    CHECK_THROWS_AS(quadriga_lib::get_channels_multifreq<double>(ant, ant, {0, 0, 0}, {0, 0, 0}, {20, 0, 0}, {0, 0, 0}, fbs, fbs, pg, pl,
                                                                 M, fi, fi, alias, dl, false, false, 299792458.0),
                    std::invalid_argument);

    // Output cubes that share memory with another output cube throw: the coefficients viewing the delays of another frequency
    const arma::vec fo = {1e9, 2e9};
    dl.assign(2, arma::cube(2, 1, 100));
    std::vector<arma::cx_cube> cx_cr_on_dl;
    cx_cr_on_dl.emplace_back((std::complex<double> *)dl[1].memptr(), 1, 1, 1, false, true);
    CHECK_THROWS_AS(quadriga_lib::get_channels_multifreq<double>(ant, ant, {0, 0, 0}, {0, 0, 0}, {20, 0, 0}, {0, 0, 0}, fbs, fbs, pg, pl,
                                                                 M, fi, fo, cx_cr_on_dl, dl),
                    std::invalid_argument);
}

TEST_CASE("Get Channels Multifreq - Position and orientation shapes")
{
    // Positions and orientations: [3, 1] and [1, 3] give the same result; other sizes throw before any output is written
    const std::vector<quadriga_lib::arrayant<double>> ant = {quadriga_lib::generate_antenna<double>("omni", 1.0)};
    const arma::mat fbs = arma::mat({10.0, 5.0, 1.0}).t(), gain = {1.0};
    const arma::vec length = {0.0}, freq = {1.0e9};
    arma::cube M(8, 1, 1, arma::fill::zeros);
    M(0, 0, 0) = 1.0, M(6, 0, 0) = -1.0;
    const arma::mat col[4] = {arma::vec{0.0, 0.0, 1.0}, arma::vec{0.1, 0.2, 0.3}, arma::vec{20.0, 0.0, 1.0}, arma::vec{0.0, -0.1, 0.5}};
    const char *name[4] = {"tx_pos", "tx_orientation", "rx_pos", "rx_orientation"};
    using cubes = std::vector<arma::cube>;
    using cx_cubes = std::vector<arma::cx_cube>;
    auto run = [&](const arma::mat *p, cx_cubes &cc, cubes &dl)
    { quadriga_lib::get_channels_multifreq(ant, ant, p[0], p[1], p[2], p[3], fbs, fbs, gain, length, M, freq, freq, cc, dl); };

    cx_cubes cc, cc_row;
    cubes dl, dl_row;
    const arma::mat row[4] = {col[0].t(), col[1].t(), col[2].t(), col[3].t()};
    run(col, cc, dl), run(row, cc_row, dl_row);
    REQUIRE(cc.size() == 1);
    REQUIRE(cc_row.size() == 1);
    CHECK(arma::approx_equal(arma::real(cc[0]), arma::real(cc_row[0]), "absdiff", 0.0));
    CHECK(arma::approx_equal(arma::imag(cc[0]), arma::imag(cc_row[0]), "absdiff", 0.0));
    CHECK(arma::approx_equal(dl[0], dl_row[0], "absdiff", 0.0));

    const arma::mat bad[] = {arma::mat(2, 1, arma::fill::zeros), arma::mat(4, 1, arma::fill::zeros), arma::mat(),
                             arma::mat(3, 3, arma::fill::zeros)};
    for (int k = 0; k < 4; ++k)
        for (const arma::mat &b : bad)
        {
            arma::mat p[4] = {col[0], col[1], col[2], col[3]};
            p[k] = b;
            cx_cubes c_cx = cc;
            cubes d = dl;
            CHECK_THROWS_WITH(run(p, c_cx, d), Catch::Matchers::ContainsSubstring("Input '" + std::string(name[k]) + "' must have 3 elements"));
            REQUIRE(c_cx.size() == 1);
            CHECK(arma::approx_equal(arma::real(c_cx[0]), arma::real(cc[0]), "absdiff", 0.0));
            CHECK(arma::approx_equal(d[0], dl[0], "absdiff", 0.0));
        }
}

TEST_CASE("Get Channels Multifreq - AVX2 interpolation agrees with GENERIC, auto is GENERIC")
{
    // AVX2 antenna interpolation agrees with GENERIC; auto selects GENERIC (identical results); invalid values throw
    auto tx = quadriga_lib::generate_antenna<double>("custom", 5.0, NAN, {90.0, 90.0});
    auto tx2 = quadriga_lib::generate_antenna<double>("custom", 5.0, NAN, {70.0, 70.0});
    const auto rx = quadriga_lib::generate_antenna<double>("xpol", 10.0);
    const std::vector<quadriga_lib::arrayant<double>> txv = {tx, tx2}, rxv = {rx, rx};
    const arma::uword n = 13;
    arma::mat fbs = arma::randu<arma::mat>(3, n) * 60.0 - 30.0;
    fbs.row(0) += 25.0;
    const arma::mat gain(n, 2, arma::fill::ones);
    const arma::vec len(n, arma::fill::zeros), freq = {3.0e9, 3.6e9}, freq_new = {3.0e9, 3.3e9, 3.6e9};
    const arma::cube M = arma::randn<arma::cube>(8, n, 2);

    std::vector<arma::cx_cube> cc[3];
    std::vector<arma::cube> dl[3];
    const bool avx2 = quadriga_lib::quadriga_lib_has_AVX2();
    for (int k : {0, 1, 2})
    {
        if (k == 2 && !avx2)
        {
            CHECK_THROWS_AS(quadriga_lib::get_channels_multifreq<double>(txv, rxv, {0, 0, 10}, {0, 0.1, 0.5}, {50, 0, 1.5}, {0, 0, 2.0},
                                                                         fbs, fbs, gain, len, M, freq, freq_new, cc[k], dl[k],
                                                                         false, false, 299792458.0, k),
                            std::invalid_argument);
            continue;
        }
        quadriga_lib::get_channels_multifreq<double>(txv, rxv, {0, 0, 10}, {0, 0.1, 0.5}, {50, 0, 1.5}, {0, 0, 2.0},
                                                     fbs, fbs, gain, len, M, freq, freq_new, cc[k], dl[k],
                                                     false, false, 299792458.0, k);
    }
    for (arma::uword f = 0; f < freq_new.n_elem; ++f)
    {
        const arma::cube cr[3] = {arma::real(cc[0][f]), arma::real(cc[1][f]), arma::real(cc[2][f])};
        const arma::cube ci[3] = {arma::imag(cc[0][f]), arma::imag(cc[1][f]), arma::imag(cc[2][f])};
        CHECK((arma::approx_equal(cr[0], cr[1], "absdiff", 0.0) && arma::approx_equal(ci[0], ci[1], "absdiff", 0.0)));
        if (!avx2)
            continue;
        const double amax = arma::sqrt(arma::square(cr[1]) + arma::square(ci[1])).max();
        CHECK(arma::sqrt(arma::square(cr[2] - cr[1]) + arma::square(ci[2] - ci[1])).max() < 1e-5 * amax);
        CHECK(arma::approx_equal(dl[2][f], dl[1][f], "absdiff", 1e-12));
    }
    CHECK_THROWS_AS(quadriga_lib::get_channels_multifreq<double>(txv, rxv, {0, 0, 10}, {0, 0, 0}, {50, 0, 1.5}, {0, 0, 0},
                                                                 fbs, fbs, gain, len, M, freq, freq_new, cc[0], dl[0],
                                                                 false, false, 299792458.0, -1),
                    std::invalid_argument);
}

TEST_CASE("Multifreq - Parallel frequency loop equals one call per frequency")
{
    // 9 output frequencies run the frequency loop in parallel, 1 runs it serially
    auto tx = wrap_single(quadriga_lib::generate_antenna<double>("xpol", 10.0));
    auto rx = wrap_single(quadriga_lib::generate_antenna<double>("xpol", 10.0));
    arma::mat fbs = {{10.0, 5.0, -3.0}, {0.0, 8.0, 6.0}, {2.0, 1.0, 4.0}};
    arma::mat pg = {{1.0, 0.5}, {0.3, 0.2}, {0.1, 0.4}};
    arma::vec pl = {12.0, 20.0, 18.0};
    arma::cube M(8, 3, 2, arma::fill::randn);
    arma::vec fi = {1e9, 3e9};
    arma::vec fo = arma::linspace(0.8e9, 3.2e9, 9);

    std::vector<arma::cube> cr, ci, dl;
    std::vector<arma::cx_cube> cx_cr;
    quadriga_lib::get_channels_multifreq(tx, rx, {0.0, 0.0, 1.0}, {0.0, 0.1, 0.2}, {15.0, 2.0, 1.5}, {0.0, 0.0, 0.5},
                                         fbs, fbs, pg, pl, M, fi, fo, cx_cr, dl);
    cr = qd_re(cx_cr);
    ci = qd_im(cx_cr);
    REQUIRE(cr.size() == 9);
    for (arma::uword f = 0; f < fo.n_elem; ++f)
    {
        std::vector<arma::cube> cr1, ci1, dl1;
        std::vector<arma::cx_cube> cx_cr1;
        quadriga_lib::get_channels_multifreq(tx, rx, {0.0, 0.0, 1.0}, {0.0, 0.1, 0.2}, {15.0, 2.0, 1.5}, {0.0, 0.0, 0.5},
                                             fbs, fbs, pg, pl, M, fi, arma::vec{fo(f)}, cx_cr1, dl1);
        cr1 = qd_re(cx_cr1);
        ci1 = qd_im(cx_cr1);
        INFO("frequency " << f);
        CHECK(arma::approx_equal(cr[f], cr1[0], "absdiff", 1e-12));
        CHECK(arma::approx_equal(ci[f], ci1[0], "absdiff", 1e-12));
        CHECK(arma::approx_equal(dl[f], dl1[0], "absdiff", 1e-14));
    }
}
