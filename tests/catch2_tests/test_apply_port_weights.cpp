// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// apply_port_weights and rotate_pattern (through qd_rotate): exact patterns from omni and custom
// antennas, so the expected main-lobe indices and amplitudes are known; the propagation-speed case uses the
// two-element array factor 2 |cos(pi f d / c)| for a wave along the array axis.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "quadriga_lib.hpp"
#include "qd_test_arrayant.hpp"

#include <algorithm>
#include <complex>
#include <iostream>
#include <string>
#include <cmath>
#include <vector>

TEST_CASE("Apply port weights - Minimal test")
{
    auto ant = quadriga_lib::generate_antenna<float>("omni", 1.0);
    quadriga_lib::copy_element(ant, 0, {2});
    ant.port_weights.ones(3, 1);

    ant = quadriga_lib::apply_port_weights(ant);

    arma::fcube T(181, 361, 1, arma::fill::value(2.0f));
    CHECK(arma::approx_equal(arma::real(ant.e_theta), T, "absdiff", 1e-6));

    T.zeros();
    CHECK(arma::approx_equal(arma::imag(ant.e_theta), T, "absdiff", 1e-6));
    CHECK(arma::approx_equal(arma::real(ant.e_phi), T, "absdiff", 1e-6));
    CHECK(arma::approx_equal(arma::imag(ant.e_phi), T, "absdiff", 1e-6));

    arma::fmat Q(3, 1);
    CHECK(arma::approx_equal(ant.element_pos, Q, "absdiff", 1e-6));

    Q.ones(1, 1);
    CHECK(arma::approx_equal(arma::real(ant.port_weights), Q, "absdiff", 1e-6));

    Q.zeros(1, 1);
    CHECK(arma::approx_equal(arma::imag(ant.port_weights), Q, "absdiff", 1e-6));

    // Multiple copies
    quadriga_lib::copy_element(ant, 0, {1,2});
    CHECK(arma::approx_equal(arma::real(ant.e_theta.slice(0)), arma::real(ant.e_theta.slice(1)), "absdiff", 1e-6));
    CHECK(arma::approx_equal(arma::real(ant.e_theta.slice(0)), arma::real(ant.e_theta.slice(2)), "absdiff", 1e-6));
}

TEST_CASE("Arrayant rotation - Minimal test")
{
    auto ant = quadriga_lib::generate_antenna<float>("custom", 1.0, NAN, {5.0, 5.0});

    arma::uword i = arma::fcube(arma::real(ant.e_theta)).index_max();
    arma::uvec s = arma::ind2sub(arma::size(arma::real(ant.e_theta)), i);
    CHECK(s(0) == 90);
    CHECK(s(1) == 180);

    qd_rotate(ant, 0.0, 0.0, arma::datum::pi / 2.0);

    i = arma::fcube(arma::real(ant.e_theta)).index_max();
    s = arma::ind2sub(arma::size(arma::real(ant.e_theta)), i);
    CHECK(s(0) == 90);
    CHECK(s(1) == 270);

    ant = quadriga_lib::generate_antenna<float>("custom", 1.0, NAN, {5.0, 5.0});
    qd_rotate(ant, 0.0, -arma::datum::pi / 4.0);

    i = arma::fcube(arma::real(ant.e_theta)).index_max();
    s = arma::ind2sub(arma::size(arma::real(ant.e_theta)), i);
    CHECK(s(0) == 135);
    CHECK(s(1) == 180);
}

TEST_CASE("Arrayant rotation - Full sphere, inplace")
{
    auto ant = quadriga_lib::generate_antenna<float>("custom", 1.0, NAN, {5.0, 5.0});
    arma::fmat T = {1.0, 2.0, 3.0};
    ant.element_pos = T.t();
    quadriga_lib::copy_element(ant, 0, {1});
    ant.e_theta.slice(1) = ant.e_theta.slice(0) * 2.0f;
    ant.element_pos.col(1) = 10.0 * T.t();

    arma::uword n_elem = ant.e_theta.n_elem;
    float val = ant.e_theta.at(90, 180, 0).real();

    // First element
    T = {{-2.0, 10.0}, {1, 20.0}, {3.0, 30.0}};
    qd_rotate(ant, 0.0, 0.0, arma::datum::pi / 2.0, 0, 0);
    CHECK(ant.e_theta.n_elem == n_elem);
    CHECK(ant.e_theta.n_elem == n_elem);
    CHECK(ant.e_phi.n_elem == n_elem);
    CHECK(ant.e_phi.n_elem == n_elem);
    CHECK(std::abs(ant.e_theta.at(90, 270, 0).real() - val) < 0.001);
    CHECK(std::abs(ant.e_theta.at(90, 180, 1).real() - 2.0 * val) < 0.001);
    CHECK(arma::approx_equal(ant.element_pos, T, "absdiff", 1e-5));

    // Second element
    T = {{-2.0, 20.0}, {1.0, -10.0}, {3.0, 30.0}};
    qd_rotate(ant, 0.0, 0.0, -arma::datum::pi / 2.0, 0, 1);
    CHECK(std::abs(ant.e_theta.at(90, 270, 0).real() - val) < 0.001);
    CHECK(std::abs(ant.e_theta.at(90, 90, 1).real() - 2.0 * val) < 0.001);
    CHECK(arma::approx_equal(ant.element_pos, T, "absdiff", 1e-5));

    // Both elements
    T = {{2.0, -20.0}, {-1.0, 10.0}, {3.0, 30.0}};
    qd_rotate(ant, 0.0, 0.0, arma::datum::pi, 0);
    CHECK(std::abs(ant.e_theta.at(90, 90, 0).real() - val) < 0.001);
    CHECK(std::abs(ant.e_theta.at(90, 270, 1).real() - 2.0 * val) < 0.001);
    CHECK(arma::approx_equal(ant.element_pos, T, "absdiff", 1e-5));

    // Polarization
    T = {{1.0, -20.0}, {2.0, 10.0}, {3.0, 30.0}};
    qd_rotate(ant, 0.0, 0.0, arma::datum::pi / 2.0, 0, 0);
    qd_rotate(ant, arma::datum::pi / 2.0, 0.0, 0.0, 2, 0);
    CHECK(std::abs(ant.e_phi.at(90, 180, 0).real() - val) < 0.001);
    CHECK(arma::approx_equal(ant.element_pos, T, "absdiff", 1e-5));
}

TEST_CASE("Arrayant rotation - Partial sphere, inplace")
{
    arma::fmat T = {1.0, 2.0, 3.0};

    auto ant = quadriga_lib::generate_antenna<float>("omni", 1.0);
    ant.e_theta.zeros();
    ant.e_theta.at(90, 180, 0) = 1.0f;
    quadriga_lib::trim_pattern(ant);
    ant.element_pos = T.t();
    quadriga_lib::copy_element(ant, 0, {1});
    ant.e_theta.slice(1) = ant.e_theta.slice(0) * 2.0f;
    ant.element_pos.col(1) = 10.0 * T.t();
    // The sampling grid of a partial-sphere pattern cannot be updated for a single element
    REQUIRE_THROWS_AS(qd_rotate(ant, 0.0, 0.0, arma::datum::pi / 2.0, 0, 0), std::invalid_argument);

    // Both elements
    qd_rotate(ant, 0.0, 0.0, arma::datum::pi);

    T = {{-1.0, -10.0}, {-2.0, -20.0}, {3.0, 30.0}};
    arma::uword end = ant.n_azimuth() - 1;
    CHECK(ant.n_elevation() == 3);
    CHECK(ant.n_elements() == 2);
    CHECK(arma::approx_equal(ant.elevation_grid, ant.elevation_grid, "absdiff", 1e-5f));
    CHECK(std::abs(ant.azimuth_grid.at(0) + arma::fdatum::pi) < 1e-5f);
    CHECK(std::abs(ant.azimuth_grid.at(end) - arma::fdatum::pi) < 1e-5f);
    CHECK(std::abs(ant.e_theta.at(1, 0, 0).real() - 1.0f) < 1e-4f);
    CHECK(std::abs(ant.e_theta.at(1, end, 0).real() - 1.0f) < 1e-4f);
    CHECK(std::abs(ant.e_theta.at(1, 0, 1).real() - 2.0f) < 1e-4f);
    CHECK(std::abs(ant.e_theta.at(1, end, 1).real() - 2.0f) < 1e-4f);
    CHECK(arma::approx_equal(ant.element_pos, T, "absdiff", 1e-5));
}

TEST_CASE("Apply port weights - Propagation speed")
{
    // Two omni elements 0.2 m apart on the y-axis at 1 kHz, summed into one port
    auto ant = quadriga_lib::generate_antenna<double>("omni", 10.0);
    quadriga_lib::copy_element(ant, 0, {1});
    ant.element_pos = {{0.0, 0.0}, {-0.1, 0.1}, {0.0, 0.0}};
    ant.port_weights = arma::cx_mat(arma::mat(2, 1, arma::fill::ones), arma::mat(2, 1, arma::fill::zeros));
    ant.center_freq = 1000.0;

    const arma::uword ie = 9, ia0 = 18, ia90 = 27; // el = 0; az = 0 and 90 deg on the 10 deg grid
    auto amp = [](const quadriga_lib::arrayant<double> &a, arma::uword i, arma::uword j)
    { return std::hypot(a.e_theta(i, j, 0).real(), a.e_theta(i, j, 0).imag()); };

    // Default: speed of light, the 0.2 m spacing is negligible at 1 kHz
    auto em = quadriga_lib::apply_port_weights(ant);
    CHECK(std::abs(amp(em, ie, ia0) - 2.0) < 1e-6);
    CHECK(std::abs(amp(em, ie, ia90) - 2.0) < 1e-6);

    // Speed of sound
    const double c = 344.0, expected = 2.0 * std::abs(std::cos(arma::datum::pi * 1000.0 * 0.2 / c));
    auto ac = quadriga_lib::apply_port_weights<double>(ant, {}, {}, {}, c);
    CHECK(std::abs(amp(ac, ie, ia0) - 2.0) < 1e-6);
    CHECK(std::abs(amp(ac, ie, ia90) - expected) < 1e-6);
    CHECK(std::abs(expected - 0.506) < 1e-3);

    // Explicit speed of light equals the default
    auto em2 = quadriga_lib::apply_port_weights<double>(ant, {}, {}, {}, 299792458.0);
    CHECK(arma::approx_equal(arma::real(em.e_theta), arma::real(em2.e_theta), "absdiff", 0.0));
    CHECK(arma::approx_equal(arma::imag(em.e_theta), arma::imag(em2.e_theta), "absdiff", 0.0));

    // Float
    auto antf = quadriga_lib::generate_antenna<float>("omni", 10.0f);
    quadriga_lib::copy_element(antf, 0, {1});
    antf.element_pos = {{0.0f, 0.0f}, {-0.1f, 0.1f}, {0.0f, 0.0f}};
    antf.port_weights = arma::cx_fmat(arma::fmat(2, 1, arma::fill::ones), arma::fmat(2, 1, arma::fill::zeros));
    antf.center_freq = 1000.0f;
    auto acf = quadriga_lib::apply_port_weights<float>(antf, {}, {}, {}, 344.0f);
    CHECK(std::abs(std::hypot(acf.e_theta(ie, ia90, 0).real(), acf.e_theta(ie, ia90, 0).imag()) - expected) < 1e-4);

    // Invalid speeds
    for (double v : {0.0, -344.0, arma::datum::nan, arma::datum::inf})
        CHECK_THROWS_AS(quadriga_lib::apply_port_weights<double>(ant, {}, {}, {}, v), std::invalid_argument);
}

// ---------------------------------------------------------------------------------------------------------------------
// Tests of quadriga_lib::apply_port_weights: input validation, the output structure, agreement with
// the single-frequency apply_port_weights per entry, custom angle grids, SLERP interpolation of pattern
// and coupling between entries and clamping outside them, the frequency-dependent phase of element positions,
// and the propagation speed. Fixtures are 1- and 2-element vectors on a 2-point azimuth grid with real
// patterns that scale with the entry index, so interpolated values follow by hand.

// Multi-frequency arrayant vector: each entry has 1 element, 1 elevation sample, 2 azimuth samples (0 and pi);
// the pattern values scale with the entry index (1, 2, 3, ...)
static std::vector<quadriga_lib::arrayant<double>>
build_simple_multi(const arma::vec &center_freqs, bool polarimetric = false)
{
    double pi = arma::datum::pi;
    std::vector<quadriga_lib::arrayant<double>> vec;
    for (arma::uword i = 0; i < center_freqs.n_elem; ++i)
    {
        quadriga_lib::arrayant<double> ant;
        double scale = (double)(i + 1);
        ant.e_theta.zeros(1, 2, 1);
        ant.e_theta.slice(0) = arma::cx_mat(arma::mat({{scale, -scale}}), arma::mat(1, 2, arma::fill::zeros));
        if (polarimetric)
        {
            ant.e_phi.zeros(1, 2, 1);
            ant.e_phi.slice(0) = arma::cx_mat(arma::mat({{-0.5 * scale, 0.5 * scale}}), arma::mat(1, 2, arma::fill::zeros));
        }
        else
        {
            ant.e_phi.zeros(1, 2, 1);
        }
        ant.azimuth_grid = {0.0, pi};
        ant.elevation_grid = {0.0};
        ant.element_pos.zeros(3, 1);
        ant.port_weights.ones(1, 1);
        ant.center_freq = center_freqs[i];
        ant.name = "entry_" + std::to_string(i);
        vec.push_back(ant);
    }
    return vec;
}

// Multi-frequency vector of 2 elements at zero position (no phase shift); the coupling [1; 1] sums both
// elements into 1 port
static std::vector<quadriga_lib::arrayant<double>>
build_2elem_multi(const arma::vec &center_freqs)
{
    double pi = arma::datum::pi;
    std::vector<quadriga_lib::arrayant<double>> vec;
    for (arma::uword i = 0; i < center_freqs.n_elem; ++i)
    {
        quadriga_lib::arrayant<double> ant;
        double s = (double)(i + 1);
        ant.e_theta.zeros(1, 2, 2);
        ant.e_theta(0, 0, 0) = s;        // Elem 0, az=0
        ant.e_theta(0, 1, 0) = -s;       // Elem 0, az=pi
        ant.e_theta(0, 0, 1) = 2.0 * s;  // Elem 1, az=0
        ant.e_theta(0, 1, 1) = -2.0 * s; // Elem 1, az=pi
        ant.e_phi.zeros(1, 2, 2);
        ant.azimuth_grid = {0.0, pi};
        ant.elevation_grid = {0.0};
        ant.element_pos.zeros(3, 2);
        ant.port_weights.ones(2, 1);
        ant.center_freq = center_freqs[i];
        vec.push_back(ant);
    }
    return vec;
}

// ---- Input validation ----

TEST_CASE("Apply port weights, vector - Empty vector throws")
{
    std::vector<quadriga_lib::arrayant<double>> empty_vec;
    REQUIRE_THROWS_AS(quadriga_lib::apply_port_weights(empty_vec),
                      std::invalid_argument);
}

TEST_CASE("Apply port weights, vector - Invalid arrayant_vec caught by validation")
{
    arma::vec freqs = {1000.0, 2000.0};
    auto vec = build_simple_multi(freqs);
    vec[1].azimuth_grid = {0.0}; // Corrupt: grid size mismatch
    REQUIRE_THROWS_AS(quadriga_lib::apply_port_weights(vec),
                      std::invalid_argument);
}

TEST_CASE("Apply port weights, vector - Out-of-range azimuth_grid_new throws")
{
    arma::vec freqs = {1000.0};
    auto vec = build_simple_multi(freqs);
    arma::vec bad_az = {-4.0, 0.0, 4.0}; // Outside [-pi, pi]
    REQUIRE_THROWS_AS(quadriga_lib::apply_port_weights(vec, {}, bad_az),
                      std::invalid_argument);
}

TEST_CASE("Apply port weights, vector - Out-of-range elevation_grid_new throws")
{
    arma::vec freqs = {1000.0};
    auto vec = build_simple_multi(freqs);
    arma::vec bad_el = {-2.0, 0.0, 2.0}; // Outside [-pi/2, pi/2]
    REQUIRE_THROWS_AS(
        quadriga_lib::apply_port_weights<double>(vec, {}, {}, bad_el),
        std::invalid_argument);
}

TEST_CASE("Apply port weights, vector - Non-positive freq_new throws")
{
    arma::vec freqs = {1000.0};
    auto vec = build_simple_multi(freqs);
    arma::vec bad_freq = {0.0, 1000.0};
    REQUIRE_THROWS_AS(
        quadriga_lib::apply_port_weights<double>(vec, {}, {}, {}, bad_freq),
        std::invalid_argument);

    arma::vec neg_freq = {-100.0, 1000.0};
    REQUIRE_THROWS_AS(
        quadriga_lib::apply_port_weights<double>(vec, {}, {}, {}, neg_freq),
        std::invalid_argument);

    // Infinite values are rejected with a message that names this function's argument
    arma::vec inf_freq = {1000.0, arma::datum::inf};
    CHECK_THROWS_WITH(quadriga_lib::apply_port_weights<double>(vec, {}, {}, {}, inf_freq),
                      Catch::Matchers::ContainsSubstring("freq_new"));
}

TEST_CASE("Apply port weights, vector - Unsorted freq_new produces correct results")
{
    arma::vec entry_freqs = {1000.0, 2000.0, 3000.0};
    auto vec = build_simple_multi(entry_freqs);

    // Sorted query
    arma::vec freq_sorted = {1200.0, 1800.0, 2500.0};
    auto out_sorted = quadriga_lib::apply_port_weights<double>(vec, {}, {}, {}, freq_sorted);

    // Same frequencies in scrambled order
    arma::vec freq_unsorted = {2500.0, 1200.0, 1800.0};
    auto out_unsorted = quadriga_lib::apply_port_weights<double>(vec, {}, {}, {}, freq_unsorted);

    REQUIRE(out_sorted.size() == 3);
    REQUIRE(out_unsorted.size() == 3);

    // Match by frequency: out_unsorted[0]↔out_sorted[2], [1]↔[0], [2]↔[1]
    CHECK(arma::approx_equal(arma::real(out_unsorted[0].e_theta), arma::real(out_sorted[2].e_theta), "absdiff", 1e-12));
    CHECK(arma::approx_equal(arma::real(out_unsorted[1].e_theta), arma::real(out_sorted[0].e_theta), "absdiff", 1e-12));
    CHECK(arma::approx_equal(arma::real(out_unsorted[2].e_theta), arma::real(out_sorted[1].e_theta), "absdiff", 1e-12));

    CHECK(std::abs(out_unsorted[0].center_freq - 2500.0) < 1e-6);
    CHECK(std::abs(out_unsorted[1].center_freq - 1200.0) < 1e-6);
    CHECK(std::abs(out_unsorted[2].center_freq - 1800.0) < 1e-6);
}

TEST_CASE("Apply port weights, vector - Reversed freq_new (descending)")
{
    arma::vec entry_freqs = {500.0, 1000.0, 2000.0};
    auto vec = build_simple_multi(entry_freqs);

    arma::vec freq_desc = {2000.0, 1000.0, 500.0};
    auto out = quadriga_lib::apply_port_weights<double>(vec, {}, {}, {}, freq_desc);

    REQUIRE(out.size() == 3);
    // At exact match each output should equal that entry's single-freq combine_pattern
    auto ref0 = quadriga_lib::apply_port_weights(vec[2]); // 2000 Hz
    auto ref1 = quadriga_lib::apply_port_weights(vec[1]); // 1000 Hz
    auto ref2 = quadriga_lib::apply_port_weights(vec[0]); //  500 Hz
    CHECK(arma::approx_equal(arma::real(out[0].e_theta), arma::real(ref0.e_theta), "absdiff", 1e-10));
    CHECK(arma::approx_equal(arma::real(out[1].e_theta), arma::real(ref1.e_theta), "absdiff", 1e-10));
    CHECK(arma::approx_equal(arma::real(out[2].e_theta), arma::real(ref2.e_theta), "absdiff", 1e-10));
}

TEST_CASE("Apply port weights, vector - Duplicate freq_new entries produce identical outputs")
{
    arma::vec entry_freqs = {1000.0, 2000.0};
    auto vec = build_simple_multi(entry_freqs);

    arma::vec freq_dup = {1500.0, 1500.0, 1500.0};
    auto out = quadriga_lib::apply_port_weights<double>(vec, {}, {}, {}, freq_dup);

    REQUIRE(out.size() == 3);
    CHECK(arma::approx_equal(arma::real(out[0].e_theta), arma::real(out[1].e_theta), "absdiff", 1e-12));
    CHECK(arma::approx_equal(arma::real(out[0].e_theta), arma::real(out[2].e_theta), "absdiff", 1e-12));
    for (auto &o : out)
        CHECK(std::abs(o.center_freq - 1500.0) < 1e-6);
}

// ---- Output structure ----

TEST_CASE("Apply port weights, vector - Output count defaults to input count")
{
    arma::vec freqs = {1000.0, 2000.0, 3000.0};
    auto vec = build_simple_multi(freqs);
    auto out = quadriga_lib::apply_port_weights(vec);
    CHECK(out.size() == 3);
}

TEST_CASE("Apply port weights, vector - Output count matches freq_new")
{
    arma::vec freqs = {1000.0, 2000.0};
    auto vec = build_simple_multi(freqs);
    arma::vec freq_new = {500.0, 1500.0, 2500.0, 3500.0};
    auto out = quadriga_lib::apply_port_weights<double>(vec, {}, {}, {}, freq_new);
    CHECK(out.size() == 4);
}

TEST_CASE("Apply port weights, vector - Each output entry has coupling = identity, element_pos = zeros")
{
    arma::vec freqs = {1000.0, 2000.0};
    auto vec = build_2elem_multi(freqs); // n_elements=2, n_ports=1
    auto out = quadriga_lib::apply_port_weights(vec);

    REQUIRE(out.size() == 2);
    for (auto &o : out)
    {
        // Each output has n_ports = 1 element, identity coupling [1x1]
        CHECK(o.n_elements() == 1);
        CHECK(o.n_ports() == 1);
        CHECK(o.port_weights.n_rows == 1);
        CHECK(o.port_weights.n_cols == 1);
        CHECK(std::abs(o.port_weights(0, 0).real() - 1.0) < 1e-12);
        CHECK(std::abs(o.port_weights(0, 0).imag()) < 1e-12);
        // Element position should be all zeros
        CHECK(arma::approx_equal(o.element_pos, arma::mat(3, 1, arma::fill::zeros),
                                 "absdiff", 1e-12));
    }
}

TEST_CASE("Apply port weights, vector - Each output entry has correct pattern dimensions")
{
    arma::vec freqs = {1000.0, 2000.0};
    auto vec = build_2elem_multi(freqs);
    auto out = quadriga_lib::apply_port_weights(vec);

    for (auto &o : out)
    {
        CHECK(o.e_theta.n_rows == 1);   // n_elevation
        CHECK(o.e_theta.n_cols == 2);   // n_azimuth
        CHECK(o.e_theta.n_slices == 1); // n_ports (after coupling)
        CHECK(o.azimuth_grid.n_elem == 2);
        CHECK(o.elevation_grid.n_elem == 1);
    }
}

TEST_CASE("Apply port weights, vector - Output passes is_valid")
{
    arma::vec freqs = {1000.0, 2000.0, 3000.0};
    auto vec = build_simple_multi(freqs);
    auto out = quadriga_lib::apply_port_weights(vec);
    for (auto &o : out)
        CHECK(o.is_valid().empty());
}

TEST_CASE("Apply port weights, vector - Output center_freq matches requested freq grid")
{
    arma::vec freqs = {1000.0, 2000.0};
    auto vec = build_simple_multi(freqs);

    // Default: per-entry center_freq in input order
    auto out_default = quadriga_lib::apply_port_weights(vec);
    REQUIRE(out_default.size() == 2);
    CHECK(std::abs(out_default[0].center_freq - 1000.0) < 1e-9);
    CHECK(std::abs(out_default[1].center_freq - 2000.0) < 1e-9);

    // Custom: requested values
    arma::vec freq_new = {750.0, 1500.0, 2500.0};
    auto out_custom = quadriga_lib::apply_port_weights<double>(vec, {}, {}, {}, freq_new);
    REQUIRE(out_custom.size() == 3);
    CHECK(std::abs(out_custom[0].center_freq - 750.0) < 1e-9);
    CHECK(std::abs(out_custom[1].center_freq - 1500.0) < 1e-9);
    CHECK(std::abs(out_custom[2].center_freq - 2500.0) < 1e-9);
}

TEST_CASE("Apply port weights, vector - Output name inherited from arrayant_vec[0]")
{
    arma::vec freqs = {1000.0, 2000.0};
    auto vec = build_simple_multi(freqs);
    vec[0].name = "my_array";
    vec[1].name = "other_name";
    auto out = quadriga_lib::apply_port_weights(vec);
    for (auto &o : out)
        CHECK(o.name == "my_array");
}

// ---- Single entry: equivalent to the single-frequency combine_pattern ----

TEST_CASE("Apply port weights, vector - Single entry matches single-freq combine_pattern")
{
    arma::vec freqs = {1.0e9};
    auto vec = build_simple_multi(freqs, true);
    auto ref = quadriga_lib::apply_port_weights(vec[0]);
    auto out = quadriga_lib::apply_port_weights(vec);

    REQUIRE(out.size() == 1);
    CHECK(arma::approx_equal(arma::real(out[0].e_theta), arma::real(ref.e_theta), "absdiff", 1e-10));
    CHECK(arma::approx_equal(arma::imag(out[0].e_theta), arma::imag(ref.e_theta), "absdiff", 1e-10));
    CHECK(arma::approx_equal(arma::real(out[0].e_phi), arma::real(ref.e_phi), "absdiff", 1e-10));
    CHECK(arma::approx_equal(arma::imag(out[0].e_phi), arma::imag(ref.e_phi), "absdiff", 1e-10));
}

TEST_CASE("Apply port weights, vector - Single entry, clamped query frequency uses that entry's pattern")
{
    arma::vec freqs = {1.0e9};
    auto vec = build_simple_multi(freqs);

    // Query at lots of different frequencies — all should clamp to entry 0
    arma::vec freq_new = {1.0e6, 1.0e9, 1.0e12};
    auto out = quadriga_lib::apply_port_weights<double>(vec, {}, {}, {}, freq_new);
    REQUIRE(out.size() == 3);

    // Field amplitudes should be identical (clamped), only the center_freq changes
    for (arma::uword f = 0; f < 3; ++f)
    {
        CHECK(std::abs(out[f].e_theta(0, 0, 0).real() - 1.0) < 1e-10);
        CHECK(std::abs(out[f].e_theta(0, 1, 0).real() - (-1.0)) < 1e-10);
    }
}

// ---- Exact frequency match: equal to combine_pattern per entry ----

TEST_CASE("Apply port weights, vector - Default output matches per-entry single-freq combine_pattern")
{
    arma::vec freqs = {500.0, 1000.0, 2000.0};
    auto vec = build_simple_multi(freqs, true);
    auto out = quadriga_lib::apply_port_weights(vec);

    REQUIRE(out.size() == 3);
    for (arma::uword f = 0; f < 3; ++f)
    {
        auto ref = quadriga_lib::apply_port_weights(vec[f]);
        CHECK(arma::approx_equal(arma::real(out[f].e_theta), arma::real(ref.e_theta), "absdiff", 1e-10));
        CHECK(arma::approx_equal(arma::imag(out[f].e_theta), arma::imag(ref.e_theta), "absdiff", 1e-10));
        CHECK(arma::approx_equal(arma::real(out[f].e_phi), arma::real(ref.e_phi), "absdiff", 1e-10));
        CHECK(arma::approx_equal(arma::imag(out[f].e_phi), arma::imag(ref.e_phi), "absdiff", 1e-10));
    }
}

TEST_CASE("Apply port weights, vector - 2-element coupling sums elements correctly at exact freq")
{
    arma::vec freqs = {1000.0};
    auto vec = build_2elem_multi(freqs); // Each entry: elem0=s, elem1=2s, coupling=[1;1]

    auto out = quadriga_lib::apply_port_weights(vec);
    REQUIRE(out.size() == 1);

    // Port output = elem0 + elem1 = s + 2s = 3s, with s=1 → 3.0 at az=0
    CHECK(std::abs(out[0].e_theta(0, 0, 0).real() - 3.0) < 1e-10);
    CHECK(std::abs(out[0].e_theta(0, 1, 0).real() - (-3.0)) < 1e-10);
}

// ---- Custom output grids ----

TEST_CASE("Apply port weights, vector - Custom azimuth_grid_new used in output")
{
    // Build an entry with broad angular coverage
    double pi = arma::datum::pi;
    auto base = quadriga_lib::generate_antenna<double>("omni", 1.0);
    base.center_freq = 1.0e9;
    std::vector<quadriga_lib::arrayant<double>> vec = {base};

    arma::vec az_new = {-pi / 2.0, 0.0, pi / 2.0};
    auto out = quadriga_lib::apply_port_weights(vec, {}, az_new);

    REQUIRE(out.size() == 1);
    CHECK(out[0].azimuth_grid.n_elem == 3);
    CHECK(arma::approx_equal(out[0].azimuth_grid, az_new, "absdiff", 1e-12));
    CHECK(out[0].e_theta.n_cols == 3);
}

TEST_CASE("Apply port weights, vector - Custom elevation_grid_new used in output")
{
    double pi = arma::datum::pi;
    auto base = quadriga_lib::generate_antenna<double>("omni", 1.0);
    base.center_freq = 1.0e9;
    std::vector<quadriga_lib::arrayant<double>> vec = {base};

    arma::vec el_new = {-pi / 4.0, 0.0, pi / 4.0};
    auto out = quadriga_lib::apply_port_weights<double>(vec, {}, {}, el_new);

    REQUIRE(out.size() == 1);
    CHECK(out[0].elevation_grid.n_elem == 3);
    CHECK(arma::approx_equal(out[0].elevation_grid, el_new, "absdiff", 1e-12));
    CHECK(out[0].e_theta.n_rows == 3);
}

TEST_CASE("Apply port weights, vector - All three grids custom")
{
    double pi = arma::datum::pi;
    auto base = quadriga_lib::generate_antenna<double>("omni", 1.0);
    base.center_freq = 1.0e9;
    std::vector<quadriga_lib::arrayant<double>> vec = {base};

    arma::vec az_new = {-pi / 2.0, 0.0, pi / 2.0};
    arma::vec el_new = {-pi / 6.0, 0.0, pi / 6.0};
    arma::vec freq_new = {0.5e9, 1.0e9, 1.5e9};
    auto out = quadriga_lib::apply_port_weights(vec, {}, az_new, el_new, freq_new);

    REQUIRE(out.size() == 3);
    for (auto &o : out)
    {
        CHECK(o.n_azimuth() == 3);
        CHECK(o.n_elevation() == 3);
        CHECK(o.e_theta.n_rows == 3);
        CHECK(o.e_theta.n_cols == 3);
    }
}

// ---- Frequency interpolation between entries ----

TEST_CASE("Apply port weights, vector - Midpoint frequency interpolation (in-phase reals)")
{
    // Two entries with constant patterns; in-phase → SLERP collapses to linear amplitude blend.
    double pi = arma::datum::pi;
    std::vector<quadriga_lib::arrayant<double>> vec;
    for (int i = 0; i < 2; ++i)
    {
        quadriga_lib::arrayant<double> ant;
        double val = (i == 0) ? 1.0 : 3.0;
        ant.e_theta.zeros(1, 2, 1);
        ant.e_theta.fill(val);
        ant.e_phi.zeros(1, 2, 1);
        ant.azimuth_grid = {0.0, pi};
        ant.elevation_grid = {0.0};
        ant.element_pos.zeros(3, 1);
        ant.port_weights.ones(1, 1);
        ant.center_freq = (i == 0) ? 1000.0 : 2000.0;
        vec.push_back(ant);
    }

    arma::vec freq_new = {1500.0};
    auto out = quadriga_lib::apply_port_weights<double>(vec, {}, {}, {}, freq_new);
    REQUIRE(out.size() == 1);

    // SLERP with in-phase → linear blend: 0.5*1 + 0.5*3 = 2.0
    CHECK(std::abs(out[0].e_theta(0, 0, 0).real() - 2.0) < 1e-9);
}

TEST_CASE("Apply port weights, vector - Coupling SLERPed between bracketing entries")
{
    // 1 element, 1 port, but coupling magnitude changes with freq
    // Entry 0: coupling = 1.0 + 0j, freq = 1000
    // Entry 1: coupling = 3.0 + 0j, freq = 2000
    // Pattern is constant = 1.0 (real) at all entries.
    // At f=1500 (midpoint): coupling SLERP = 2.0 (in-phase real linear blend);
    //                       pattern SLERP = 1.0 (no variation); result = 2.0.
    double pi = arma::datum::pi;
    std::vector<quadriga_lib::arrayant<double>> vec;
    for (int i = 0; i < 2; ++i)
    {
        quadriga_lib::arrayant<double> ant;
        ant.e_theta.zeros(1, 2, 1);
        ant.e_theta.fill(1.0); // Constant pattern across entries
        ant.e_phi.zeros(1, 2, 1);
        ant.azimuth_grid = {0.0, pi};
        ant.elevation_grid = {0.0};
        ant.element_pos.zeros(3, 1);
        ant.port_weights.set_size(1, 1);
        ant.port_weights(0, 0) = (i == 0) ? 1.0 : 3.0;
        ant.center_freq = (i == 0) ? 1000.0 : 2000.0;
        vec.push_back(ant);
    }

    arma::vec freq_new = {1500.0};
    auto out = quadriga_lib::apply_port_weights<double>(vec, {}, {}, {}, freq_new);

    // result = coupling(1500) * pattern(1500) = 2.0 * 1.0 = 2.0
    CHECK(std::abs(out[0].e_theta(0, 0, 0).real() - 2.0) < 1e-9);
}

TEST_CASE("Apply port weights, vector - Coupling magnitude SLERP equals nearest at quarter point")
{
    // Pattern is constant 1.0; coupling magnitudes |c0|=2, |c1|=6 in-phase reals.
    // At w=0.25: coupling = 0.75*2 + 0.25*6 = 3.0  → output = 3.0
    // At w=0.75: coupling = 0.25*2 + 0.75*6 = 5.0  → output = 5.0
    double pi = arma::datum::pi;
    std::vector<quadriga_lib::arrayant<double>> vec;
    for (int i = 0; i < 2; ++i)
    {
        quadriga_lib::arrayant<double> ant;
        ant.e_theta.zeros(1, 2, 1);
        ant.e_theta.fill(1.0);
        ant.e_phi.zeros(1, 2, 1);
        ant.azimuth_grid = {0.0, pi};
        ant.elevation_grid = {0.0};
        ant.element_pos.zeros(3, 1);
        ant.port_weights.set_size(1, 1);
        ant.port_weights(0, 0) = (i == 0) ? 2.0 : 6.0;
        ant.center_freq = (i == 0) ? 1000.0 : 2000.0;
        vec.push_back(ant);
    }

    arma::vec freq_new = {1250.0, 1750.0};
    auto out = quadriga_lib::apply_port_weights<double>(vec, {}, {}, {}, freq_new);
    REQUIRE(out.size() == 2);
    CHECK(std::abs(out[0].e_theta(0, 0, 0).real() - 3.0) < 1e-9);
    CHECK(std::abs(out[1].e_theta(0, 0, 0).real() - 5.0) < 1e-9);
}

// ---- Extrapolation (clamping) ----

TEST_CASE("Apply port weights, vector - Query below lowest center_freq clamps to first entry")
{
    arma::vec freqs = {500.0, 1000.0, 2000.0};
    auto vec = build_simple_multi(freqs);

    arma::vec freq_new = {10.0}; // Way below lowest
    auto out = quadriga_lib::apply_port_weights<double>(vec, {}, {}, {}, freq_new);

    auto ref = quadriga_lib::apply_port_weights(vec[0]);
    REQUIRE(out.size() == 1);
    CHECK(arma::approx_equal(arma::real(out[0].e_theta), arma::real(ref.e_theta), "absdiff", 1e-9));
    CHECK(arma::approx_equal(arma::imag(out[0].e_theta), arma::imag(ref.e_theta), "absdiff", 1e-9));
}

TEST_CASE("Apply port weights, vector - Query above highest center_freq clamps to last entry")
{
    arma::vec freqs = {500.0, 1000.0, 2000.0};
    auto vec = build_simple_multi(freqs);

    arma::vec freq_new = {1.0e9}; // Way above highest
    auto out = quadriga_lib::apply_port_weights<double>(vec, {}, {}, {}, freq_new);

    auto ref = quadriga_lib::apply_port_weights(vec[2]);
    REQUIRE(out.size() == 1);
    CHECK(arma::approx_equal(arma::real(out[0].e_theta), arma::real(ref.e_theta), "absdiff", 1e-9));
    CHECK(arma::approx_equal(arma::imag(out[0].e_theta), arma::imag(ref.e_theta), "absdiff", 1e-9));
}

// ---- Empty coupling ----

TEST_CASE("Apply port weights, vector - Empty coupling treated as identity")
{
    // 2-element entries, all with empty coupling (the entries of a vector share the coupling shape, or all
    // have none)
    double pi = arma::datum::pi;
    std::vector<quadriga_lib::arrayant<double>> vec;
    for (int i = 0; i < 2; ++i)
    {
        quadriga_lib::arrayant<double> ant;
        double s = (double)(i + 1);
        ant.e_theta.zeros(1, 2, 2);
        ant.e_theta(0, 0, 0) = s;
        ant.e_theta(0, 1, 0) = -s;
        ant.e_theta(0, 0, 1) = 2.0 * s;
        ant.e_theta(0, 1, 1) = -2.0 * s;
        ant.e_phi.zeros(1, 2, 2);
        ant.azimuth_grid = {0.0, pi};
        ant.elevation_grid = {0.0};
        ant.element_pos.zeros(3, 2);
        // Leave coupling empty
        ant.center_freq = (i == 0) ? 1000.0 : 2000.0;
        vec.push_back(ant);
    }

    auto out = quadriga_lib::apply_port_weights(vec);
    REQUIRE(out.size() == 2);

    // With identity coupling, output has 2 ports, each = the corresponding element's pattern.
    // Entry 0: elem0 = 1 (at az=0), elem1 = 2.
    CHECK(out[0].n_elements() == 2);
    CHECK(std::abs(out[0].e_theta(0, 0, 0).real() - 1.0) < 1e-10); // port 0 = elem 0
    CHECK(std::abs(out[0].e_theta(0, 0, 1).real() - 2.0) < 1e-10); // port 1 = elem 1
}

// ---- Multi-element combination ----

TEST_CASE("Apply port weights, vector - Cross-frequency, multi-element combination")
{
    // 2-elem antenna, coupling [1;1] sums both elements.
    arma::vec freqs = {1000.0, 2000.0};
    auto vec = build_2elem_multi(freqs);

    auto out = quadriga_lib::apply_port_weights(vec);
    REQUIRE(out.size() == 2);

    // Entry 0: s=1 → elem0=1, elem1=2 → sum=3 at az=0
    // Entry 1: s=2 → elem0=2, elem1=4 → sum=6 at az=0
    CHECK(std::abs(out[0].e_theta(0, 0, 0).real() - 3.0) < 1e-10);
    CHECK(std::abs(out[1].e_theta(0, 0, 0).real() - 6.0) < 1e-10);

    // n_ports = 1 → output has 1 element
    CHECK(out[0].n_elements() == 1);
    CHECK(out[1].n_elements() == 1);
}

TEST_CASE("Apply port weights, vector - Multi-port coupling produces multi-element output")
{
    // 2-elem antenna with 2 ports: port 0 = elem0, port 1 = elem1
    double pi = arma::datum::pi;
    arma::vec freqs = {1000.0};
    auto vec = build_2elem_multi(freqs);
    // Replace [1;1] coupling with [[1,0],[0,1]] (2 ports, identity)
    vec[0].port_weights.set_size(2, 2);
    vec[0].port_weights(0, 0) = 1.0;
    vec[0].port_weights(0, 1) = 0.0;
    vec[0].port_weights(1, 0) = 0.0;
    vec[0].port_weights(1, 1) = 1.0;

    auto out = quadriga_lib::apply_port_weights(vec);
    REQUIRE(out.size() == 1);
    CHECK(out[0].n_elements() == 2);                           // 2 ports
    CHECK(std::abs(out[0].e_theta(0, 0, 0).real() - 1.0) < 1e-10); // port 0 = elem 0
    CHECK(std::abs(out[0].e_theta(0, 0, 1).real() - 2.0) < 1e-10); // port 1 = elem 1
}

// ---- Element-position phase shift ----

TEST_CASE("Apply port weights, vector - Single elem at zero pos: result is real (no phase shift)")
{
    // Single element with constant real pattern at zero position.
    // Phase shift should be unity at any frequency.
    arma::vec freqs = {1.0e9, 5.0e9};
    auto vec = build_simple_multi(freqs);

    auto out = quadriga_lib::apply_port_weights(vec);
    REQUIRE(out.size() == 2);
    for (auto &o : out)
    {
        CHECK(arma::all(arma::vectorise(arma::abs(arma::imag(o.e_theta))) < 1e-12));
    }
}

TEST_CASE("Apply port weights, vector - Element position introduces frequency-dependent phase")
{
    // Single-element antenna at x = lambda/4 at 1 GHz → phase shift = -2pi/lambda * (lambda/4) = -pi/2 at az=0.
    // At 1 GHz, lambda = c / 1e9 ≈ 0.2998 m, so x = 0.0749481 m.
    double pi = arma::datum::pi;
    const double C0 = 299792458.0;
    double f0 = 1.0e9;
    double lambda0 = C0 / f0;
    double x_pos = lambda0 / 4.0;

    quadriga_lib::arrayant<double> ant;
    ant.e_theta.ones(1, 1, 1); // Pattern = 1 + 0j at az=0, el=0
    ant.e_phi.zeros(1, 1, 1);
    ant.azimuth_grid = {0.0};
    ant.elevation_grid = {0.0};
    ant.element_pos.set_size(3, 1);
    ant.element_pos(0, 0) = x_pos;
    ant.element_pos(1, 0) = 0.0;
    ant.element_pos(2, 0) = 0.0;
    ant.port_weights.ones(1, 1);
    ant.center_freq = f0;

    std::vector<quadriga_lib::arrayant<double>> vec = {ant};
    auto out = quadriga_lib::apply_port_weights(vec);

    REQUIRE(out.size() == 1);
    // Cross-check against single-freq combine_pattern (also negates dist)
    auto ref = quadriga_lib::apply_port_weights(ant);
    CHECK(std::abs(out[0].e_theta(0, 0, 0).real() - ref.e_theta(0, 0, 0).real()) < 1e-5);
    CHECK(std::abs(out[0].e_theta(0, 0, 0).imag() - ref.e_theta(0, 0, 0).imag()) < 1e-5);

    // Direct check: phase = exp(-j * k * dist), where dist = -(x_pos * cos(el) * cos(az)) = -x_pos at az=el=0
    // So phase = exp(+j * k * x_pos) = exp(+j * pi/2) = (0, +1)
    CHECK(std::abs(out[0].e_theta(0, 0, 0).real() - 0.0) < 1e-5);
    CHECK(std::abs(out[0].e_theta(0, 0, 0).imag() - 1.0) < 1e-5);
}

TEST_CASE("Apply port weights, vector - Doubling frequency doubles the phase shift")
{
    // Same antenna, output at f0 and 2*f0 → phase shift doubles at higher freq.
    const double C0 = 299792458.0;
    double f0 = 1.0e9;
    double lambda0 = C0 / f0;
    double x_pos = lambda0 / 8.0; // phase = -k*(-x) = +k*x → +pi/4 at f0, +pi/2 at 2*f0

    quadriga_lib::arrayant<double> ant;
    ant.e_theta.ones(1, 1, 1);
    ant.e_phi.zeros(1, 1, 1);
    ant.azimuth_grid = {0.0};
    ant.elevation_grid = {0.0};
    ant.element_pos.zeros(3, 1);
    ant.element_pos(0, 0) = x_pos;
    ant.port_weights.ones(1, 1);
    ant.center_freq = f0;

    std::vector<quadriga_lib::arrayant<double>> vec = {ant};
    arma::vec freq_new = {f0, 2.0 * f0};
    auto out = quadriga_lib::apply_port_weights<double>(vec, {}, {}, {}, freq_new);

    REQUIRE(out.size() == 2);

    // At f0: phase = +pi/4 → (cos(pi/4), sin(pi/4)) ≈ (0.7071, 0.7071)
    double rs2 = 1.0 / std::sqrt(2.0);
    CHECK(std::abs(out[0].e_theta(0, 0, 0).real() - rs2) < 1e-5);
    CHECK(std::abs(out[0].e_theta(0, 0, 0).imag() - rs2) < 1e-5);

    // At 2*f0: phase = +pi/2 → (0, 1)
    CHECK(std::abs(out[1].e_theta(0, 0, 0).real() - 0.0) < 1e-5);
    CHECK(std::abs(out[1].e_theta(0, 0, 0).imag() - 1.0) < 1e-5);
}

TEST_CASE("Apply port weights, vector - Negated dist sign matches single-freq combine_pattern")
{
    // The sign of the position phase matches the convention of interpolate_pattern; a position with a
    // non-trivial phase is compared with the single-frequency combine_pattern.
    const double C0 = 299792458.0;
    double f0 = 2.4e9;
    double lambda0 = C0 / f0;

    quadriga_lib::arrayant<double> ant;
    ant.e_theta.ones(1, 1, 1);
    ant.e_phi.zeros(1, 1, 1);
    ant.azimuth_grid = {0.0};
    ant.elevation_grid = {0.0};
    ant.element_pos.set_size(3, 1);
    ant.element_pos(0, 0) = lambda0 * 0.137; // odd value to ensure non-zero/non-cardinal phase
    ant.element_pos(1, 0) = lambda0 * 0.211;
    ant.element_pos(2, 0) = lambda0 * 0.064;
    ant.port_weights.ones(1, 1);
    ant.center_freq = f0;

    std::vector<quadriga_lib::arrayant<double>> vec = {ant};
    auto out = quadriga_lib::apply_port_weights(vec);
    auto ref = quadriga_lib::apply_port_weights(ant);

    REQUIRE(out.size() == 1);
    // A sign error would give a difference of order 1
    CHECK(std::abs(out[0].e_theta(0, 0, 0).real() - ref.e_theta(0, 0, 0).real()) < 1e-5);
    CHECK(std::abs(out[0].e_theta(0, 0, 0).imag() - ref.e_theta(0, 0, 0).imag()) < 1e-5);
}

// ---- Frequency-dependent pattern and coupling ----

TEST_CASE("Apply port weights, vector - GHz antenna with varying pattern and coupling")
{
    arma::vec ghz_freqs = {2.4e9, 2.45e9, 2.5e9};

    std::vector<quadriga_lib::arrayant<double>> vec;
    for (arma::uword i = 0; i < ghz_freqs.n_elem; ++i)
    {
        auto ant = quadriga_lib::generate_antenna<double>("custom", 1.0, NAN, {90.0, 90.0});
        ant.center_freq = ghz_freqs[i];
        double scale = 1.0 + 0.1 * (double)i;
        ant.e_theta *= scale;
        vec.push_back(ant);
    }

    // Query at WiFi channel frequencies — most are between input entries
    arma::vec freq_new = {2.412e9, 2.437e9, 2.462e9, 2.484e9};
    auto out = quadriga_lib::apply_port_weights<double>(vec, {}, {}, {}, freq_new);

    REQUIRE(out.size() == 4);
    for (auto &o : out)
    {
        CHECK(o.is_valid().empty());
        CHECK(o.e_theta.is_finite());
        CHECK(!o.e_theta.has_nan());
    }

    // On-axis gain should be monotonically non-decreasing (scale grows with freq, pattern in-phase)
    arma::uword n_el = out[0].n_elevation();
    arma::uword n_az = out[0].n_azimuth();
    double g0 = std::abs(out[0].e_theta(n_el / 2, n_az / 2, 0).real());
    double g3 = std::abs(out[3].e_theta(n_el / 2, n_az / 2, 0).real());
    CHECK(g3 >= g0 - 1e-9);
}

// ---- Acoustic generate_speaker workflow ----

TEST_CASE("Apply port weights, vector - Single speaker generate_speaker workflow")
{
    arma::vec freqs = {100.0, 500.0, 1000.0, 5000.0, 10000.0};
    auto spk = quadriga_lib::generate_speaker<double>("piston", "hemisphere", 10.0, freqs, {0.05}, {80.0, 12000.0, 12.0, 12.0, 85.0}, {0.15, 0.25});

    // Combine without changing the frequency grid — output should be 1:1 with input
    auto out = quadriga_lib::apply_port_weights(spk);
    REQUIRE(out.size() == spk.size());

    // Each output entry has identity coupling and matches single-freq combine_pattern
    for (arma::uword f = 0; f < spk.size(); ++f)
    {
        auto ref = quadriga_lib::apply_port_weights(spk[f]);
        CHECK(arma::approx_equal(arma::real(out[f].e_theta), arma::real(ref.e_theta), "absdiff", 1e-9));
        CHECK(arma::approx_equal(arma::imag(out[f].e_theta), arma::imag(ref.e_theta), "absdiff", 1e-9));
        CHECK(std::abs(out[f].center_freq - spk[f].center_freq) < 1e-6);
    }
}

TEST_CASE("Apply port weights, vector - 2-way speaker workflow with join_arrays (vector)")
{
    arma::vec entry_freqs = {100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0, 16000.0};
    auto woofer = quadriga_lib::generate_speaker<double>("piston", "hemisphere", 10.0, entry_freqs, {0.083}, {50.0, 3000.0, 12.0, 24.0, 87.0}, {0.20, 0.30});
    auto tweeter = quadriga_lib::generate_speaker<double>("piston", "hemisphere", 10.0, entry_freqs, {0.013}, {1500.0, 20000.0, 24.0, 12.0, 90.0}, {0.20, 0.30});
    auto speaker = quadriga_lib::join_arrays(woofer, tweeter);
    // speaker has 2 elements; default coupling is [[1,0],[0,1]] (2 ports)
    REQUIRE(speaker[0].n_elements() == 2);
    REQUIRE(speaker[0].port_weights.n_cols == 2);

    // Combine at output frequencies that fall inside the input range
    arma::vec freq_new = {150.0, 750.0, 3000.0, 8000.0};
    auto out = quadriga_lib::apply_port_weights<double>(speaker, {}, {}, {}, freq_new);

    REQUIRE(out.size() == 4);
    for (auto &o : out)
    {
        CHECK(o.is_valid().empty());
        CHECK(o.n_elements() == 2); // 2 ports → 2 output "elements"
        CHECK(o.e_theta.is_finite());
        CHECK(!o.e_theta.has_nan());
    }

    // At 150 Hz (within first bracket), woofer (port 0) should dominate over tweeter (port 1)
    arma::uword el_mid = out[0].n_elevation() / 2;
    arma::uword az_mid = out[0].n_azimuth() / 2;
    double w150 = std::sqrt(out[0].e_theta(el_mid, az_mid, 0).real() * out[0].e_theta(el_mid, az_mid, 0).real() +
                            out[0].e_theta(el_mid, az_mid, 0).imag() * out[0].e_theta(el_mid, az_mid, 0).imag());
    double t150 = std::sqrt(out[0].e_theta(el_mid, az_mid, 1).real() * out[0].e_theta(el_mid, az_mid, 1).real() +
                            out[0].e_theta(el_mid, az_mid, 1).imag() * out[0].e_theta(el_mid, az_mid, 1).imag());
    CHECK(w150 > t150 * 5.0);

    // At 8 kHz, tweeter should dominate
    double w8k = std::sqrt(out[3].e_theta(el_mid, az_mid, 0).real() * out[3].e_theta(el_mid, az_mid, 0).real() +
                           out[3].e_theta(el_mid, az_mid, 0).imag() * out[3].e_theta(el_mid, az_mid, 0).imag());
    double t8k = std::sqrt(out[3].e_theta(el_mid, az_mid, 1).real() * out[3].e_theta(el_mid, az_mid, 1).real() +
                           out[3].e_theta(el_mid, az_mid, 1).imag() * out[3].e_theta(el_mid, az_mid, 1).imag());
    CHECK(t8k > w8k * 1.5);
}

// ---- Further cases ----

TEST_CASE("Apply port weights, vector - Dense sweep produces smooth finite output")
{
    arma::vec entry_freqs = {500.0, 1000.0, 2000.0, 5000.0};
    auto vec = build_simple_multi(entry_freqs);

    arma::vec freq_new = arma::linspace(100.0, 10000.0, 50);
    auto out = quadriga_lib::apply_port_weights<double>(vec, {}, {}, {}, freq_new);

    REQUIRE(out.size() == 50);
    for (auto &o : out)
    {
        CHECK(o.e_theta.is_finite());
        CHECK(!o.e_theta.has_nan());
    }

    // At az=0: pattern values are scale=1,2,3,4 (in-phase real). Output should be monotone non-decreasing.
    for (arma::uword i = 1; i < 50; ++i)
        CHECK(out[i].e_theta(0, 0, 0).real() >= out[i - 1].e_theta(0, 0, 0).real() - 1e-9);
}

TEST_CASE("Apply port weights, vector - Input arrayant_vec in unsorted frequency order")
{
    // Build entries in non-sorted order: 2000, 500, 1000
    arma::vec freqs_unsorted = {2000.0, 500.0, 1000.0};
    auto vec = build_simple_multi(freqs_unsorted);

    // Query at sorted output frequencies — should still produce sensible results
    arma::vec freq_new = {500.0, 1000.0, 2000.0};
    auto out = quadriga_lib::apply_port_weights<double>(vec, {}, {}, {}, freq_new);

    REQUIRE(out.size() == 3);
    // Output at f=500 should match vec[1] (which has center_freq=500, scale=2)
    auto ref_500 = quadriga_lib::apply_port_weights(vec[1]);
    CHECK(arma::approx_equal(arma::real(out[0].e_theta), arma::real(ref_500.e_theta), "absdiff", 1e-9));
    // Output at f=2000 should match vec[0] (scale=1)
    auto ref_2000 = quadriga_lib::apply_port_weights(vec[0]);
    CHECK(arma::approx_equal(arma::real(out[2].e_theta), arma::real(ref_2000.e_theta), "absdiff", 1e-9));
}

TEST_CASE("Apply port weights, vector - Single output frequency entry produces single output")
{
    arma::vec entry_freqs = {1000.0, 2000.0, 3000.0};
    auto vec = build_simple_multi(entry_freqs);

    arma::vec freq_new = {1500.0};
    auto out = quadriga_lib::apply_port_weights<double>(vec, {}, {}, {}, freq_new);

    REQUIRE(out.size() == 1);
    CHECK(std::abs(out[0].center_freq - 1500.0) < 1e-6);
}

TEST_CASE("Apply port weights, vector - Float instantiation")
{
    auto ant_f = quadriga_lib::generate_antenna<float>("omni", 1.0);
    ant_f.center_freq = 1.0e9f;
    std::vector<quadriga_lib::arrayant<float>> vec = {ant_f};

    auto out = quadriga_lib::apply_port_weights(vec);
    REQUIRE(out.size() == 1);
    CHECK(out[0].is_valid().empty());
}

TEST_CASE("Apply port weights, vector - Polarimetric pattern preserves V and H")
{
    arma::vec freqs = {1000.0, 2000.0};
    auto vec = build_simple_multi(freqs, true);

    auto out = quadriga_lib::apply_port_weights(vec);
    REQUIRE(out.size() == 2);

    // At entry 0 (scale=1): real(e_theta) at az=0 → 1, real(e_phi) at az=0 → -0.5
    CHECK(std::abs(out[0].e_theta(0, 0, 0).real() - 1.0) < 1e-9);
    CHECK(std::abs(out[0].e_phi(0, 0, 0).real() - (-0.5)) < 1e-9);

    // At entry 1 (scale=2):
    CHECK(std::abs(out[1].e_theta(0, 0, 0).real() - 2.0) < 1e-9);
    CHECK(std::abs(out[1].e_phi(0, 0, 0).real() - (-1.0)) < 1e-9);
}

TEST_CASE("Apply port weights, vector - Custom angular grid resamples pattern correctly")
{
    double pi = arma::datum::pi;
    // Omni antenna with constant pattern 1.0 over the full sphere
    auto base = quadriga_lib::generate_antenna<double>("omni", 1.0);
    base.center_freq = 1.0e9;
    std::vector<quadriga_lib::arrayant<double>> vec = {base};

    arma::vec az_new = {-pi / 2.0, 0.0, pi / 2.0};
    arma::vec el_new = {0.0};
    auto out = quadriga_lib::apply_port_weights(vec, {}, az_new, el_new);

    REQUIRE(out.size() == 1);
    // Omni has constant V-pol on-axis → real(e_theta) ≈ 1 everywhere on equator (within numerical noise)
    for (arma::uword a = 0; a < 3; ++a)
        CHECK(std::abs(out[0].e_theta(0, a, 0).real() - 1.0) < 1e-6);
}

TEST_CASE("Apply port weights, vector - Default freq grid recovers per-entry combine_pattern (multi-element)")
{
    arma::vec freqs = {1.0e9, 2.0e9, 3.0e9};
    auto vec = build_2elem_multi(freqs); // 2 elem, 1 port

    auto out = quadriga_lib::apply_port_weights(vec);
    REQUIRE(out.size() == 3);

    for (arma::uword f = 0; f < 3; ++f)
    {
        auto ref = quadriga_lib::apply_port_weights(vec[f]);
        CHECK(arma::approx_equal(arma::real(out[f].e_theta), arma::real(ref.e_theta), "absdiff", 1e-9));
        CHECK(arma::approx_equal(arma::imag(out[f].e_theta), arma::imag(ref.e_theta), "absdiff", 1e-9));
    }
}

TEST_CASE("Apply port weights, vector - Propagation speed")
{
    // Two omni "speakers" 0.2 m apart at 1 kHz (lambda = 0.344 m in air), summed into one port
    const arma::vec f_1k = {1000.0};
    auto s = quadriga_lib::generate_speaker<double>("omni", "monopole", 10.0, f_1k, {}, {80.0, 12000.0, 12.0, 12.0, 85.0});
    auto two = quadriga_lib::join_arrays(s, s);
    quadriga_lib::set_element_pos(two, arma::mat({{0.0, 0.0}, {-0.1, 0.1}, {0.0, 0.0}}));
    two[0].port_weights = arma::cx_mat(arma::mat(2, 1, arma::fill::ones), arma::mat(2, 1, arma::fill::zeros));

    const arma::uword ie = 9, ia0 = 18, ia90 = 27; // el = 0; az = 0 and 90 deg on the 10 deg grid
    auto amp = [](const quadriga_lib::arrayant<double> &a, arma::uword i, arma::uword j)
    { return std::hypot(a.e_theta(i, j, 0).real(), a.e_theta(i, j, 0).imag()); };

    // Default: speed of light
    auto em = quadriga_lib::apply_port_weights(two);
    REQUIRE(em.size() == 1);
    const double p0 = amp(em[0], ie, ia0);
    CHECK(std::abs(amp(em[0], ie, ia90) / p0 - 1.0) < 1e-6);

    // Speed of sound: |1 + exp(j k d)| = 2 |cos(pi f d / c)| relative to broadside
    const double c = 344.0, ratio = std::abs(std::cos(arma::datum::pi * 1000.0 * 0.2 / c));
    auto ac = quadriga_lib::apply_port_weights<double>(two, {}, {}, {}, {}, c);
    REQUIRE(ac.size() == 1);
    CHECK(std::abs(amp(ac[0], ie, ia0) / p0 - 1.0) < 1e-6);
    CHECK(std::abs(amp(ac[0], ie, ia90) / p0 - ratio) < 1e-6);

    // Same as the single-frequency combine_pattern with the same speed
    auto single = quadriga_lib::apply_port_weights<double>(two[0], {}, {}, {}, c);
    CHECK(arma::approx_equal(arma::real(ac[0].e_theta), arma::real(single.e_theta), "absdiff", 1e-9));
    CHECK(arma::approx_equal(arma::imag(ac[0].e_theta), arma::imag(single.e_theta), "absdiff", 1e-9));

    // With an output frequency grid: the phase follows freq / propagation_speed
    arma::vec f_out = {500.0};
    auto ac500 = quadriga_lib::apply_port_weights<double>(two, {}, {}, {}, f_out, c);
    REQUIRE(ac500.size() == 1);
    CHECK(std::abs(amp(ac500[0], ie, ia90) / amp(ac500[0], ie, ia0) - std::abs(std::cos(arma::datum::pi * 500.0 * 0.2 / c))) < 1e-6);

    // Invalid speeds
    for (double v : {0.0, -344.0, arma::datum::nan, arma::datum::inf})
        CHECK_THROWS_AS(quadriga_lib::apply_port_weights<double>(two, {}, {}, {}, {}, v), std::invalid_argument);
}

TEST_CASE("Apply port weights - Port centers")
{
    // Two ports of 4 coupled columns each, half-wavelength spacing at a wavelength of 1 m
    auto ant = quadriga_lib::generate_antenna<double>("3GPP", 15.0, 299792458.0, {}, {1, 8}, {}, {}, {1, 2});

    // The moved port must give the same plane-wave field as the port at the origin
    auto check_same_field = [](const quadriga_lib::arrayant<double> &centered, const quadriga_lib::arrayant<double> &origin)
    {
        const double k = 2.0 * arma::datum::pi * centered.center_freq / 299792458.0;
        double max_err = 0.0;
        for (arma::uword p = 0; p < centered.n_elements(); ++p)
            for (arma::uword ia = 0; ia < centered.n_azimuth(); ++ia)
                for (arma::uword ie = 0; ie < centered.n_elevation(); ++ie)
                {
                    const double az = centered.azimuth_grid(ia), el = centered.elevation_grid(ie);
                    const double proj = centered.element_pos(0, p) * std::cos(el) * std::cos(az) +
                                        centered.element_pos(1, p) * std::cos(el) * std::sin(az) + centered.element_pos(2, p) * std::sin(el);
                    const std::complex<double> phase = std::polar(1.0, k * proj);
                    const std::complex<double> v(centered.e_theta(ie, ia, p).real(), centered.e_theta(ie, ia, p).imag());
                    const std::complex<double> h(centered.e_phi(ie, ia, p).real(), centered.e_phi(ie, ia, p).imag());
                    max_err = std::max(max_err, std::abs(v * phase - std::complex<double>(origin.e_theta(ie, ia, p).real(), origin.e_theta(ie, ia, p).imag())));
                    max_err = std::max(max_err, std::abs(h * phase - std::complex<double>(origin.e_phi(ie, ia, p).real(), origin.e_phi(ie, ia, p).imag())));
                }
        CHECK(max_err < 1e-9);
    };

    SECTION("Single form")
    {
        auto c = quadriga_lib::apply_port_weights<double>(ant, {"center"}, {}, {}, 299792458.0);
        CHECK(arma::approx_equal(c.element_pos.row(1), arma::rowvec({-1.0, 1.0}), "absdiff", 1e-12));
        CHECK(c.is_valid().empty());
        check_same_field(c, quadriga_lib::apply_port_weights(ant));
        CHECK_THROWS_WITH(quadriga_lib::apply_port_weights<double>(ant, {"nosuchflag"}, {}, {}, 299792458.0),
                          "Input 'flags' has the unknown flag 'nosuchflag'; allowed: 'center'.");
    }

    SECTION("Vector form")
    {
        std::vector<quadriga_lib::arrayant<double>> vec = {ant, ant};
        vec[1].center_freq = 2.0 * ant.center_freq;
        auto c = quadriga_lib::apply_port_weights<double>(vec, {"center"}, {}, {}, {}, 299792458.0);
        auto o = quadriga_lib::apply_port_weights(vec);
        REQUIRE(c.size() == 2);
        CHECK(arma::approx_equal(c[1].element_pos.row(1), arma::rowvec({-1.0, 1.0}), "absdiff", 1e-12));
        check_same_field(c[0], o[0]);
        check_same_field(c[1], o[1]);
    }

    SECTION("Vector form, port weights that change with frequency: one position per port")
    {
        // Per element e and port p, the weight power |w|^2 averaged over the entries sets the position of p for all
        // output frequencies, so that the output is a valid multi-frequency array
        std::vector<quadriga_lib::arrayant<double>> vec = {ant, ant};
        vec[1].center_freq = 2.0 * ant.center_freq;
        const arma::vec taper0 = arma::linspace(1.0, 0.1, 8), taper1 = arma::linspace(0.1, 1.0, 8);
        vec[0].port_weights.each_col() %= arma::conv_to<arma::cx_vec>::from(taper0);
        vec[1].port_weights.each_col() %= arma::conv_to<arma::cx_vec>::from(taper1);

        const arma::mat w = 0.5 * (arma::square(arma::abs(vec[0].port_weights)) + arma::square(arma::abs(vec[1].port_weights)));
        arma::mat expected = ant.element_pos * w;
        expected.each_row() /= arma::sum(w, 0);

        for (const arma::vec &freq_new : {arma::vec(), arma::vec({1.5 * ant.center_freq}), arma::vec({0.5e9, 3.0e9})})
        {
            auto c = quadriga_lib::apply_port_weights<double>(vec, {"center"}, {}, {}, freq_new, 299792458.0);
            for (const auto &e : c)
                CHECK(arma::approx_equal(e.element_pos, expected, "absdiff", 1e-12));
            CHECK(quadriga_lib::is_valid(c).empty());
            CHECK_NOTHROW(quadriga_lib::calc_directivity(c));
            auto o = quadriga_lib::apply_port_weights<double>(vec, {}, {}, {}, freq_new);
            for (size_t f = 0; f < c.size(); ++f)
                check_same_field(c[f], o[f]);
        }
    }

    SECTION("Power weighting, zero-weight port and identity weights")
    {
        auto a = ant;
        a.port_weights.zeros();
        a.port_weights(0, 0) = 1.0, a.port_weights(1, 0) = 2.0; // Powers 1 and 4, port 1 has no weights
        auto c = quadriga_lib::apply_port_weights<double>(a, {"center"}, {}, {}, 299792458.0);
        const double expected = (a.element_pos(1, 0) + 4.0 * a.element_pos(1, 1)) / 5.0;
        CHECK(std::abs(c.element_pos(1, 0) - expected) < 1e-12);
        CHECK(arma::approx_equal(c.element_pos.col(1), arma::vec(3, arma::fill::zeros), "absdiff", 1e-15));

        auto b = ant;
        b.port_weights.reset();
        auto d = quadriga_lib::apply_port_weights<double>(b, {"center"}, {}, {}, 299792458.0);
        CHECK(arma::approx_equal(d.element_pos, ant.element_pos, "absdiff", 1e-12));
        CHECK(arma::approx_equal(arma::real(d.e_theta), arma::real(ant.e_theta), "absdiff", 1e-9));
    }
}

TEST_CASE("Apply port weights - center_freq 0 or NaN gives no position phase, negative and infinite values throw")
{
    // 4 x 1 array with element positions and one port, tilted by 10 degrees
    auto ant = quadriga_lib::generate_antenna<double>("3GPP", 10.0, 3.5e9, {}, {4, 1}, {}, {}, {1}, {{10.0, 0.0}});
    auto a0 = ant, an = ant;
    a0.center_freq = 0.0, an.center_freq = std::numeric_limits<double>::quiet_NaN();

    auto o0 = quadriga_lib::apply_port_weights(a0), on = quadriga_lib::apply_port_weights(an);
    CHECK(on.e_theta.is_finite());
    CHECK(arma::approx_equal(on.e_theta, o0.e_theta, "absdiff", 1e-12));
    CHECK(arma::approx_equal(on.e_phi, o0.e_phi, "absdiff", 1e-12));
    CHECK(std::isnan(on.center_freq));

    // No phase: the port pattern is the weighted sum of the element patterns
    arma::cx_mat sum(ant.n_elevation(), ant.n_azimuth(), arma::fill::zeros);
    for (arma::uword i = 0; i < ant.n_elements(); ++i)
        sum += ant.port_weights(i, 0) * ant.e_theta.slice(i);
    CHECK(arma::approx_equal(o0.e_theta.slice(0), sum, "absdiff", 1e-9));

    for (double bad : {-3.5e9, std::numeric_limits<double>::infinity()})
    {
        auto b = ant;
        b.center_freq = bad;
        CHECK_THROWS_WITH(quadriga_lib::apply_port_weights(b), Catch::Matchers::ContainsSubstring("center_freq"));
        std::vector<quadriga_lib::arrayant<double>> v = {ant, b};
        v[0].center_freq = 1.0e9;
        CHECK_THROWS_WITH(quadriga_lib::apply_port_weights(v), Catch::Matchers::ContainsSubstring("center_freq"));
    }

    // Vector form: one entry may store 0 or NaN; with more than one entry, each center_freq picks the entries to
    // interpolate and must be positive and finite
    std::vector<quadriga_lib::arrayant<double>> v1 = {an};
    auto ov = quadriga_lib::apply_port_weights(v1);
    REQUIRE(ov.size() == 1);
    CHECK(std::isnan(ov[0].center_freq));
    CHECK(arma::approx_equal(ov[0].e_theta, o0.e_theta, "absdiff", 1e-9));
    for (const auto &bad : {a0, an})
    {
        std::vector<quadriga_lib::arrayant<double>> v2 = {ant, bad};
        CHECK_THROWS_WITH(quadriga_lib::apply_port_weights(v2),
                          "Entry 1: Input 'arrayant_vec' must have a positive and finite center_freq when it has more than one entry.");
    }
}
