// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Tests of the channel class and calc_channel_gain: the effective path gain from polmat, with the
// free-space loss of path_length and center_freq, from path_gain and from the coefficients; is_valid consistency
// checks (32-bit count overflow).
// Oracle: FSPL = 32.45 + 20·lg f_GHz + 20·lg d, written out in the test.

#include <catch2/catch_test_macros.hpp>
#include <iostream>

#include "quadriga_lib.hpp"

TEST_CASE("Channel - Effective Path Gain")
{
    quadriga_lib::channel<double> c;
    c.tx_pos = arma::mat(3, 1);
    c.tx_pos(2, 0) = 1.0;

    c.rx_pos = arma::mat(3, 2);
    c.rx_pos(0, 0) = 20.0;
    c.rx_pos(1, 0) = 0.0;
    c.rx_pos(2, 0) = 1.0;
    c.rx_pos(0, 1) = 20.0;
    c.rx_pos(1, 1) = 1.0;
    c.rx_pos(2, 1) = 1.0;

    // Random polarization
    c.polmat.push_back(arma::mat(8, 1, arma::fill::randn));
    c.polmat.push_back(arma::mat(8, 1, arma::fill::randn));

    auto p = quadriga_lib::calc_channel_gain(c);
    arma::vec q1 = c.polmat[0] % c.polmat[0];
    arma::vec q2 = c.polmat[1] % c.polmat[1];
    CHECK(std::abs(arma::sum(q1) - p.at(0)) < 1e-12 * p.at(0)); // Relative: sums of random powers
    CHECK(std::abs(arma::sum(q2) - p.at(1)) < 1e-12 * p.at(1)); // Relative: sums of random powers

    arma::Col<double> l = {1.0};
    c.path_length.push_back(l);
    l = {2.0};
    c.path_length.push_back(l);

    p = quadriga_lib::calc_channel_gain(c);
    double a1 = std::pow(10.0, -3.245);
    double a2 = std::pow(10.0, 0.1 * (-32.45 - 20.0 * std::log10(2.0)));
    CHECK(std::abs(a1 * arma::sum(q1) - p.at(0)) < 1e-12 * p.at(0)); // Relative: sums of random powers
    CHECK(std::abs(a2 * arma::sum(q2) - p.at(1)) < 1e-12 * p.at(1)); // Relative: sums of random powers

    // Set same frequency for all snapshots
    c.center_freq = 10.0e9;

    p = quadriga_lib::calc_channel_gain(c);
    a1 = std::pow(10.0, 0.1 * (-32.45 - 20.0 * std::log10(10.0)));
    a2 = std::pow(10.0, 0.1 * (-32.45 - 20.0 * std::log10(10.0) - 20.0 * std::log10(2.0)));
    CHECK(std::abs(a1 * arma::sum(q1) - p.at(0)) < 1e-14 * p.at(0));
    CHECK(std::abs(a2 * arma::sum(q2) - p.at(1)) < 1e-14 * p.at(1));

    // Different frequencies per snapshot
    c.center_freq = {12.0e9, 20.0e9};

    p = quadriga_lib::calc_channel_gain(c);
    a1 = std::pow(10.0, 0.1 * (-32.45 - 20.0 * std::log10(12.0)));
    a2 = std::pow(10.0, 0.1 * (-32.45 - 20.0 * std::log10(20.0) - 20.0 * std::log10(2.0)));
    CHECK(std::abs(a1 * arma::sum(q1) - p.at(0)) < 1e-14 * p.at(0));
    CHECK(std::abs(a2 * arma::sum(q2) - p.at(1)) < 1e-14 * p.at(1));

    // Set a path gain, this disables FSPL calculation
    l = {0.1};
    c.path_gain.push_back(l);
    l = {0.2};
    c.path_gain.push_back(l);

    p = quadriga_lib::calc_channel_gain(c);
    CHECK(std::abs(0.1 * arma::sum(q1) - p.at(0)) < 1e-12 * p.at(0)); // Relative: sums of random powers
    CHECK(std::abs(0.2 * arma::sum(q2) - p.at(1)) < 1e-12 * p.at(1)); // Relative: sums of random powers

    // Coefficients from get_channels_planar: the same gain without polmat and path_length
    arma::Cube<std::complex<double>> coeff;
    arma::Cube<double> delay;
    auto ant = quadriga_lib::generate_antenna<double>("xpol", 1.0);

    l = {0.0}; // Angles
    quadriga_lib::get_channels_planar(ant, ant,
                                      {0.0, 1.0, 0.0}, {0.0, 0.0, 0.0},
                                      {c.rx_pos(0, 0), c.rx_pos(1, 0), c.rx_pos(2, 0)},
                                      {0.0, 0.0, 0.0}, l, l, l, l,
                                      c.path_gain[0], c.path_length[0], c.polmat[0],
                                      coeff, delay);

    c.coeff.push_back(coeff);
    c.delay.push_back(delay);

    l = {0.1}; // Angles
    quadriga_lib::get_channels_planar(ant, ant,
                                      {0.0, 1.0, 0.0}, {0.0, 0.0, 0.0},
                                      {c.rx_pos(0, 1), c.rx_pos(1,1), c.rx_pos(2, 1)},
                                      {0.0, 0.0, 0.0}, l, l, l, l,
                                      c.path_gain[1], c.path_length[1], c.polmat[1],
                                      coeff, delay);

    c.coeff.push_back(coeff);
    c.delay.push_back(delay);

    c.polmat.clear();
    c.path_length.clear();
    p.reset();

    p = quadriga_lib::calc_channel_gain(c);
    CHECK(std::abs(0.1 * arma::sum(q1) - p.at(0)) < 1e-12 * p.at(0)); // Relative: sums of random powers
    CHECK(std::abs(0.2 * arma::sum(q2) - p.at(1)) < 1e-5 * p.at(1)); // Relative: single-precision antenna interpolation (AVX2)

    CHECK(c.is_valid().empty());
}
TEST_CASE("Channel - calc_channel_gain rejects inputs without a free-space gain")
{
    // Two snapshots with polmat and path_length, no coefficients: the free-space branch
    auto mk = []()
    {
        quadriga_lib::channel<double> c;
        c.tx_pos = arma::mat({0.0, 0.0, 10.0}).t();
        c.rx_pos = arma::mat(3, 2, arma::fill::zeros);
        c.rx_pos(0, 1) = 5.0;
        for (int s = 0; s < 2; ++s)
        {
            arma::mat M(8, 2, arma::fill::zeros);
            M(0, 0) = 1.0, M(6, 0) = -1.0, M(0, 1) = 0.5, M(3, 1) = 0.5;
            c.polmat.push_back(M);
            c.path_length.push_back(arma::vec({100.0 + 100.0 * s, 300.0}));
        }
        c.center_freq = 3.5e9;
        return c;
    };
    REQUIRE_NOTHROW(quadriga_lib::calc_channel_gain(mk()));

    // center_freq sets the loss: positive and finite, also per snapshot
    for (const arma::vec &f : {arma::vec{0.0}, arma::vec{-1.0e9}, arma::vec{arma::datum::nan}, arma::vec{arma::datum::inf},
                               arma::vec{1.0e9, 0.0}})
    {
        auto c = mk();
        c.center_freq = f;
        CHECK_THROWS_AS(quadriga_lib::calc_channel_gain(c), std::invalid_argument);
    }

    // Path lengths: positive and finite
    for (double d : {0.0, -1.0, arma::datum::nan, arma::datum::inf})
    {
        auto c = mk();
        c.path_length[1](0) = d;
        CHECK_THROWS_AS(quadriga_lib::calc_channel_gain(c), std::invalid_argument);
    }

    // With path_gain the free-space gain is not used: center_freq 0 is accepted
    auto c = mk();
    c.center_freq = 0.0;
    c.path_gain = {arma::vec({0.1, 0.2}), arma::vec({0.3, 0.4})};
    arma::vec g = quadriga_lib::calc_channel_gain(c);
    CHECK(std::abs(g(0) - (0.1 * 2.0 + 0.2 * 0.5)) < 1e-14);

    // path_gain is a linear power: finite and >= 0
    for (double pg : {-0.1, arma::datum::nan, arma::datum::inf})
    {
        c.path_gain[1](1) = pg;
        CHECK_THROWS_AS(quadriga_lib::calc_channel_gain(c), std::invalid_argument);
    }

    // With coefficients neither center_freq nor path_gain is used
    c.center_freq = arma::datum::nan;
    for (int s = 0; s < 2; ++s)
    {
        c.coeff.push_back(arma::cx_cube(arma::cube(1, 1, 2, arma::fill::value(0.5)), arma::cube(1, 1, 2, arma::fill::zeros)));
        c.delay.push_back(arma::cube(1, 1, 2, arma::fill::zeros));
    }
    g = quadriga_lib::calc_channel_gain(c);
    CHECK(std::abs(g(1) - 0.5) < 1e-14);
}
TEST_CASE("Channel - Interaction count sum does not wrap at 32 bits")
{
    // The two counts add up to 2^32 + 6; a 32-bit sum would wrap to 6 and accept 6 columns
    const arma::u32_vec n_interact_huge = {0xFFFFFFFFu, 7u};
    const arma::mat coord_6(3, 6, arma::fill::ones);

    quadriga_lib::channel<double> c;
    c.rx_pos = arma::mat(3, 1, arma::fill::zeros);
    c.tx_pos = arma::mat(3, 1, arma::fill::ones);
    c.coeff.push_back(arma::cx_cube(arma::cube(1, 1, 2, arma::fill::ones), arma::cube(1, 1, 2, arma::fill::zeros)));
    c.delay.push_back(arma::cube(1, 1, 2, arma::fill::zeros));
    c.n_interact.push_back(arma::u32_vec{1u, 5u});
    c.interact_coord.push_back(coord_6);
    REQUIRE(c.is_valid().empty());

    // is_valid must report the mismatch
    auto c_huge = c;
    c_huge.n_interact[0] = n_interact_huge;
    CHECK(!c_huge.is_valid().empty());
}

TEST_CASE("Channel - Delays without coefficients")
{
    const std::string msg = "'delay' must be empty or match the number of snapshots.";

    // Three snapshots (moving TX, fixed RX), one path each, delays but no coefficients
    quadriga_lib::channel<double> c;
    c.tx_pos = arma::mat(3, 3, arma::fill::zeros);
    c.rx_pos = arma::mat(3, 1, arma::fill::ones);
    for (int s = 0; s < 3; ++s)
        c.path_gain.push_back(arma::vec(1, arma::fill::ones)), c.delay.push_back(arma::cube(1, 1, 1, arma::fill::zeros));
    REQUIRE(c.is_valid().empty());

    // Delays for the first snapshot only
    auto d = c;
    d.delay = {arma::cube(1, 1, 1, arma::fill::zeros)};
    CHECK(d.is_valid() == msg);

    // The vector is shortened but keeps its capacity, so the dropped entries still look valid
    d = c;
    d.delay.resize(1);
    CHECK(d.is_valid() == msg);

    // Delays are the only per-path member: the path counts come from the delays
    quadriga_lib::channel<double> e;
    e.tx_pos = arma::mat(3, 1, arma::fill::zeros);
    e.rx_pos = arma::mat(3, 2, arma::fill::ones);
    e.delay.push_back(arma::cube(1, 1, 3, arma::fill::zeros));
    e.delay.push_back(arma::cube(1, 1, 2, arma::fill::zeros));
    CHECK(e.is_valid().empty());
    const arma::uvec n_path = e.n_path();
    REQUIRE(n_path.n_elem == 2);
    CHECK(n_path.at(0) == 3);
    CHECK(n_path.at(1) == 2);

    // Interaction coordinates without interaction counts, also when nothing else sets the snapshot count
    quadriga_lib::channel<double> f;
    f.interact_coord.push_back(arma::mat(3, 1, arma::fill::zeros));
    CHECK(f.is_valid() == "'interact_coord' is provided but 'n_interact' is missing.");
    f.tx_pos = arma::mat(3, 1, arma::fill::zeros);
    f.rx_pos = arma::mat(3, 1, arma::fill::ones);
    CHECK(f.is_valid() == "'interact_coord' is provided but 'n_interact' is missing.");
}
