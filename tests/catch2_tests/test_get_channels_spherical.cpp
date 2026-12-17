// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Pins down get_channels_spherical and its vector form: per-element delays, angles, amplitudes and phases
// of spherical waves, TX and RX orientation, antenna coupling, the polarisation matrix M, path_length against the
// TX-FBS-LBS-RX polyline, losfirst, agreement of the AVX2 and generic antenna interpolation, empty and
// invalid inputs. Oracles: closed-form geometry of small layouts with omni and xpol antennas on axis-aligned links.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "quadriga_channel.hpp" // Not quadriga_lib.hpp: checks that this header declares the channel generation functions

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <string>
#include <type_traits>
#include "qd_test_flags.hpp"

TEST_CASE("Get Channels Spherical - Minimal test")
{
    float pi = 3.141592653589793f;

    auto ant = quadriga_lib::generate_antenna<float>("omni", 1.0);
    quadriga_lib::copy_element(ant, 0, {1});
    ant.element_pos(1, 0) = 1.0;
    ant.element_pos(1, 1) = -1.0;
    ant.e_theta.slice(1) *= 2;

    arma::fmat fbs_pos(3, 2); //     FBS @ 11 m height
    fbs_pos(0, 0) = 10.0;     //      |
    fbs_pos(2, 0) = 1.0;      //     10 m
    fbs_pos(1, 1) = 10.0;     //      |           FBS LOS @ x = 10 m
    fbs_pos(2, 1) = 11.0;     //     TX --------------d = 20 m------------------ RX

    arma::fvec path_gain(2), path_length(2);
    path_gain(0) = 1;
    path_gain(1) = 0.25;

    arma::fmat M(8, 2);
    M(0, 0) = 1.0;
    M(0, 1) = 1.0;
    M(6, 0) = -1.0;
    M(6, 1) = -1.0;

    // Shortest path length is automatically obtained from FBS / LBS
    arma::fcube delay, aod, eod, aoa, eoa;
    arma::cx_fcube coeff;

    quadriga_lib::get_channels_spherical<float>(ant, ant,
                                                {0.0, 0.0, 1.0}, {0.0, 0.0, 0.0},
                                                {20.0, 0.0, 1.0}, {0.0, 0.0, 0.0},
                                                fbs_pos, fbs_pos, path_gain, path_length, M,
                                                coeff, delay, 2997924580.0, "absolute", {},
                                                &aod, &eod, &aoa, &eoa);

    aod *= 180.0f / pi;
    eod *= 180.0f / pi;
    aoa *= 180.0f / pi;
    eoa *= 180.0f / pi;

    float alpha = std::atan(2.0 / 20.0) * 180.0f / pi, beta = 90.0f;
    CHECK(std::abs(aod.at(0, 0, 0) - 0.0f) < 1.0e-6f);
    CHECK(std::abs(aod.at(1, 0, 0) + alpha) < 1.0e-6f);
    CHECK(std::abs(aod.at(0, 1, 0) - alpha) < 1.0e-6f);
    CHECK(std::abs(aod.at(1, 1, 0) - 0.0f) < 1.0e-6f);
    CHECK(std::abs(aod.at(0, 0, 1) - beta) < 1.0e-6f);
    CHECK(std::abs(aod.at(1, 0, 1) - beta) < 1.0e-6f);
    CHECK(std::abs(aod.at(0, 1, 1) - beta) < 1.0e-6f);
    CHECK(std::abs(aod.at(1, 1, 1) - beta) < 1.0e-6f);

    alpha = 180.0 - alpha;
    CHECK(std::abs(std::abs(std::cos(aoa.at(0, 0, 0) * pi / 180.0)) - 1.0) < 1.0e-4f);
    CHECK(std::abs(aoa.at(1, 0, 0) - alpha) < 1.0e-4f);
    CHECK(std::abs(aoa.at(0, 1, 0) + alpha) < 1.0e-4f);
    CHECK(std::abs(std::abs(std::cos(aoa.at(1, 1, 0) * pi / 180.0)) - 1.0) < 1.0e-4f);
    alpha = 180.0 - std::atan(9.0 / 20.0) * 180.0f / pi, beta = 180.0 - std::atan(11.0 / 20.0) * 180.0f / pi;
    CHECK(std::abs(aoa.at(0, 0, 1) - alpha) < 1.0e-4f);
    CHECK(std::abs(aoa.at(1, 0, 1) - beta) < 1.0e-4f);
    CHECK(std::abs(aoa.at(0, 1, 1) - alpha) < 1.0e-4f);
    CHECK(std::abs(aoa.at(1, 1, 1) - beta) < 1.0e-4f);

    alpha = std::atan(10.0 / 11.0) * 180.0f / pi, beta = std::atan(10.0 / 9.0) * 180.0f / pi;
    CHECK(std::abs(eod.at(0, 0, 0) - 0.0f) < 1.0e-6f);
    CHECK(std::abs(eod.at(1, 0, 0) - 0.0f) < 1.0e-6f);
    CHECK(std::abs(eod.at(0, 1, 0) - 0.0f) < 1.0e-6f);
    CHECK(std::abs(eod.at(1, 1, 0) - 0.0f) < 1.0e-6f);
    CHECK(std::abs(eod.at(0, 0, 1) - beta) < 1.0e-6f);
    CHECK(std::abs(eod.at(1, 0, 1) - beta) < 1.0e-6f);
    CHECK(std::abs(eod.at(0, 1, 1) - alpha) < 1.0e-6f);
    CHECK(std::abs(eod.at(1, 1, 1) - alpha) < 1.0e-6f);

    alpha = std::atan(10.0 / std::sqrt(9.0 * 9.0 + 20.0 * 20.0)) * 180.0f / pi;
    beta = std::atan(10.0 / std::sqrt(11.0 * 11.0 + 20.0 * 20.0)) * 180.0f / pi;
    CHECK(std::abs(eoa.at(0, 0, 0) - 0.0f) < 1.0e-6f);
    CHECK(std::abs(eoa.at(1, 0, 0) - 0.0f) < 1.0e-6f);
    CHECK(std::abs(eoa.at(0, 1, 0) - 0.0f) < 1.0e-6f);
    CHECK(std::abs(eoa.at(1, 1, 0) - 0.0f) < 1.0e-6f);
    CHECK(std::abs(eoa.at(0, 0, 1) - alpha) < 1.0e-4f);
    CHECK(std::abs(eoa.at(1, 0, 1) - beta) < 1.0e-4f);
    CHECK(std::abs(eoa.at(0, 1, 1) - alpha) < 1.0e-4f);
    CHECK(std::abs(eoa.at(1, 1, 1) - beta) < 1.0e-4f);

    // Amplitude: relaxed tolerance for the AVX2 float interpolation
    arma::fcube amp = arma::abs(coeff);
    CHECK(std::abs(amp.at(0, 0, 0) - 1.0f) < 1.0e-5f);
    CHECK(std::abs(amp.at(1, 0, 0) - 2.0f) < 1.0e-5f);
    CHECK(std::abs(amp.at(0, 1, 0) - 2.0f) < 1.0e-5f);
    CHECK(std::abs(amp.at(1, 1, 0) - 4.0f) < 1.0e-5f);
    CHECK(std::abs(amp.at(0, 0, 1) - 0.5f) < 1.0e-4f);
    CHECK(std::abs(amp.at(1, 0, 1) - 1.0f) < 1.0e-4f);
    CHECK(std::abs(amp.at(0, 1, 1) - 1.0f) < 1.0e-4f);
    CHECK(std::abs(amp.at(1, 1, 1) - 2.0f) < 1.0e-4f);

    float C = 299792458.0;
    float d0 = 20.0, d1 = std::sqrt(20.0 * 20.0 + 2.0 * 2.0);
    float e0 = (std::sqrt(9.0 * 9.0 + 10.0 * 10.0) + std::sqrt(9.0 * 9.0 + 20.0 * 20.0 + 10.0 * 10.0));
    float e1 = (std::sqrt(9.0 * 9.0 + 10.0 * 10.0) + std::sqrt(11.0 * 11.0 + 20.0 * 20.0 + 10.0 * 10.0));
    float e2 = (std::sqrt(11.0 * 11.0 + 10.0 * 10.0) + std::sqrt(9.0 * 9.0 + 20.0 * 20.0 + 10.0 * 10.0));
    float e3 = (std::sqrt(11.0 * 11.0 + 10.0 * 10.0) + std::sqrt(11.0 * 11.0 + 20.0 * 20.0 + 10.0 * 10.0));
    CHECK(std::abs(delay.at(0, 0, 0) - d0 / C) < 1.0e-13f);
    CHECK(std::abs(delay.at(1, 0, 0) - d1 / C) < 1.0e-13f);
    CHECK(std::abs(delay.at(0, 1, 0) - d1 / C) < 1.0e-13f);
    CHECK(std::abs(delay.at(1, 1, 0) - d0 / C) < 1.0e-13f);
    CHECK(std::abs(delay.at(0, 0, 1) - e0 / C) < 1.0e-13f);
    CHECK(std::abs(delay.at(1, 0, 1) - e1 / C) < 1.0e-13f);
    CHECK(std::abs(delay.at(0, 1, 1) - e2 / C) < 1.0e-13f);
    CHECK(std::abs(delay.at(1, 1, 1) - e3 / C) < 1.0e-13f);

    arma::fcube phase = -arma::arg(coeff);
    for (float *val = phase.begin(); val < phase.end(); val++)
        *val = *val < 0.0f ? *val + 2.0f * pi : *val;

    CHECK(std::abs(phase.at(0, 0, 0) - 0.0f) < 1.0e-4f);
    CHECK(std::abs(phase.at(1, 0, 0) - 20.0f * pi * std::fmod(d1, 0.1f)) < 1.0e-3f);
    CHECK(std::abs(phase.at(0, 1, 0) - 20.0f * pi * std::fmod(d1, 0.1f)) < 1.0e-3f);
    CHECK(std::abs(phase.at(1, 1, 0) - 0.0f) < 1.0e-4f);
    CHECK(std::abs(phase.at(0, 0, 1) - 20.0f * pi * std::fmod(e0, 0.1f)) < 1.0e-3f);
    CHECK(std::abs(phase.at(1, 0, 1) - 20.0f * pi * std::fmod(e1, 0.1f)) < 1.0e-3f);
    CHECK(std::abs(phase.at(0, 1, 1) - 20.0f * pi * std::fmod(e2, 0.1f)) < 1.0e-3f);
    CHECK(std::abs(phase.at(1, 1, 1) - 20.0f * pi * std::fmod(e3, 0.1f)) < 1.0e-3f);
}

// Ground reflection (TR 38.901 clause 7.6.8): a path with FBS = LBS at the specular point of the phase centers on the
// ground z = 0 and the length of the image path uses, per element pair, the image of the Tx element: length
// |R_u - T_s'| with T_s' = (x, y, -z), departure towards the image of the Rx element, arrival from T_s'. A bounce on
// z = 0 away from the specular point, or at another length, keeps the FBS-LBS route. Oracle: closed-form image geometry.
TEST_CASE("Get Channels Spherical - Ground reflection uses the image of each Tx element")
{
    const double fc = 3.5e9, c0 = 299792458.0, k0 = 2.0 * arma::datum::pi * fc / c0;
    auto tx = quadriga_lib::generate_antenna<double>("omni", 10.0);
    auto rx = tx;
    quadriga_lib::copy_element(tx, 0, {1, 2});
    tx.element_pos = arma::mat({{0.0, 0.3, -0.2}, {0.4, -0.25, 0.1}, {-0.35, 0.5, 0.2}}).t(); // off-centre, 3D
    quadriga_lib::copy_element(rx, 0, {1});
    rx.element_pos = arma::mat({{0.05, -0.03, 0.04}, {-0.06, 0.02, -0.05}}).t();
    const arma::vec T = {0.0, 0.0, 10.0}, R = {30.0, 8.0, 1.5}, Tm = {T(0), T(1), -T(2)}, z3(3, arma::fill::zeros);
    const double f = T(2) / (T(2) + R(2));
    const arma::vec G = {T(0) + f * (R(0) - T(0)), T(1) + f * (R(1) - T(1)), 0.0};
    const double L_gr = arma::norm(R - Tm);

    // Path 0 the GR path; path 1 a bounce on z = 0 away from the specular point (polyline route)
    const arma::vec B = {12.0, -3.0, 0.0};
    const arma::mat fbs = arma::join_rows(G, B);
    const arma::vec gain = {1.0, 1.0}, len = {L_gr, 0.0};
    arma::mat M(8, 2, arma::fill::zeros);
    M(0, 0) = M(0, 1) = 1.0, M(6, 0) = M(6, 1) = -1.0;
    arma::cx_cube coeff;
    arma::cube delay, aod, eod, aoa, eoa;
    quadriga_lib::get_channels_spherical<double>(tx, rx, T, z3, R, z3, fbs, fbs, gain, len, M, coeff, delay, fc,
                                                 "absolute", {}, &aod, &eod, &aoa, &eoa);
    REQUIRE(arma::size(coeff) == arma::size(2, 3, 2));
    double d_len = 0.0, d_ang = 0.0, d_c = 0.0, d_poly = 0.0;
    auto wrap = [](double a) { return std::remainder(a, 2.0 * arma::datum::pi); };
    for (arma::uword s = 0; s < 3; ++s)
        for (arma::uword u = 0; u < 2; ++u)
        {
            const arma::vec Ts = T + tx.element_pos.col(s), Ru = R + rx.element_pos.col(u);
            const arma::vec Tsm = {Ts(0), Ts(1), -Ts(2)}, Rum = {Ru(0), Ru(1), -Ru(2)};
            const double L = arma::norm(Ru - Tsm);
            const arma::vec dd = Rum - Ts, da = Tsm - Ru; // departure towards the Rx image, arrival from the Tx image
            d_len = std::max(d_len, std::abs(delay(u, s, 0) * c0 - L));
            d_ang = std::max({d_ang, std::abs(wrap(aod(u, s, 0) - std::atan2(dd(1), dd(0)))),
                              std::abs(eod(u, s, 0) - std::asin(dd(2) / L)),
                              std::abs(wrap(aoa(u, s, 0) - std::atan2(da(1), da(0)))),
                              std::abs(eoa(u, s, 0) - std::asin(da(2) / L))});
            d_c = std::max(d_c, std::abs(coeff(u, s, 0) - std::polar(1.0, -k0 * L)));
            const double Lp = arma::norm(B - Ts) + arma::norm(Ru - B); // polyline through the bounce point
            d_poly = std::max(d_poly, std::abs(delay(u, s, 1) * c0 - Lp));
        }
    CHECK(d_len < 1e-9);
    CHECK(d_ang < 1e-12);
    CHECK(d_c < 1e-6);
    CHECK(d_poly < 1e-9);

    // A point at the specular point with a longer path is no ground reflection: the extra length goes into the FBS-LBS
    // segment of the polyline through the point
    arma::cube dl2;
    quadriga_lib::get_channels_spherical<double>(tx, rx, T, z3, R, z3, arma::mat(G), arma::mat(G), arma::vec{1.0},
                                                 arma::vec{L_gr + 2.0}, arma::mat(M.col(0)), coeff, dl2, fc, "absolute");
    double d_long = 0.0;
    for (arma::uword s = 0; s < 3; ++s)
        for (arma::uword u = 0; u < 2; ++u)
        {
            const arma::vec Ts = T + tx.element_pos.col(s), Ru = R + rx.element_pos.col(u);
            d_long = std::max(d_long, std::abs(dl2(u, s, 0) * c0 - (arma::norm(G - Ts) + arma::norm(Ru - G) + 2.0)));
        }
    CHECK(d_long < 1e-9);

    // Tx centre on the ground (z = 0, allowed with ground reflection): the specular point is the Tx centre and the image
    // path as long as the LOS path; path 0 (LOS, first) takes the direct lines, path 1 (GR) the images of the Tx elements
    const arma::vec T0 = {0.0, 0.0, 0.0};
    const double L0 = arma::norm(R - T0);
    const arma::mat F0 = arma::join_rows(0.5 * (T0 + R), T0);
    arma::cube dl0;
    quadriga_lib::get_channels_spherical<double>(tx, rx, T0, z3, R, z3, F0, F0, arma::vec{1.0, 1.0}, arma::vec{L0, L0}, M,
                                                 coeff, dl0, fc, "absolute");
    double d_z0 = 0.0;
    for (arma::uword s = 0; s < 3; ++s)
        for (arma::uword u = 0; u < 2; ++u)
        {
            const arma::vec Ts = T0 + tx.element_pos.col(s), Ru = R + rx.element_pos.col(u);
            d_z0 = std::max({d_z0, std::abs(dl0(u, s, 0) * c0 - arma::norm(Ru - Ts)),
                             std::abs(dl0(u, s, 1) * c0 - arma::norm(Ru - arma::vec{Ts(0), Ts(1), -Ts(2)}))});
        }
    CHECK(d_z0 < 1e-9);
}

TEST_CASE("Get Channels Spherical - Tx rotation")
{
    double pi = 3.141592653589793f;

    auto ant = quadriga_lib::generate_antenna<double>("omni", 1.0);
    quadriga_lib::copy_element(ant, 0, {1});
    ant.element_pos(1, 0) = 15;
    ant.element_pos(1, 1) = -15;
    ant.e_theta.slice(1) *= 2;

    auto probe = quadriga_lib::generate_antenna<double>("xpol", 1.0);

    arma::mat fbs_pos(3, 1);
    fbs_pos(0, 0) = 10.0;
    fbs_pos(2, 0) = 1.0;

    arma::vec path_gain(1), path_length(1);
    path_gain(0) = 1;

    arma::mat M(8, 1);
    M(0, 0) = 1.0;
    M(6, 0) = -1.0;

    // Shortest path length is automatically obtained from FBS / LBS
    arma::cube delay;
    arma::cx_cube coeff;

    quadriga_lib::get_channels_spherical<double>(ant, probe,
                                                 {0.0, 0.0, 1.0}, {-pi / 2.0, 0.0, 0.0},
                                                 {20.0, 0.0, 1.0}, {0.0, 0.0, 0.0},
                                                 fbs_pos, fbs_pos, path_gain, path_length, M,
                                                 coeff, delay, 2997924580.0, {});

    double C = 299792458.0;
    double d0 = std::sqrt(20.0 * 20.0 + 15.0 * 15.0) - 20.0; // relative to LOS-Delay
    CHECK(std::abs(delay.at(0, 0, 0) - d0 / C) < 1.0e-13);
    CHECK(std::abs(delay.at(1, 0, 0) - d0 / C) < 1.0e-13);
    CHECK(std::abs(delay.at(0, 1, 0) - d0 / C) < 1.0e-13);
    CHECK(std::abs(delay.at(1, 1, 0) - d0 / C) < 1.0e-13);

    CHECK(std::abs(coeff.at(0, 0, 0) - 0.0) < 1.0e-6);
    CHECK(std::abs(coeff.at(1, 0, 0) - 1.0) < 1.0e-6);
    CHECK(std::abs(coeff.at(0, 1, 0) - 0.0) < 1.0e-6);
    CHECK(std::abs(coeff.at(1, 1, 0) - 2.0) < 1.0e-6);

    // Bank -pi/2 turns element 0 (y = +15) to z = -15; tilt -pi/2 (an uptilt) turns it to x = +15, toward the RX
    quadriga_lib::get_channels_spherical<double>(ant, probe,
                                                 {0.0, 0.0, 1.0}, {-pi / 2.0, -pi / 2.0, 0.0},
                                                 {20.0, 0.0, 1.0}, {pi / 2.0, 0.0, 0.0},
                                                 fbs_pos, fbs_pos, path_gain, path_length, M,
                                                 coeff, delay, 2997924580.0, {});

    CHECK(std::abs(delay.at(0, 0, 0) + 15.0 / C) < 1.0e-16f);
    CHECK(std::abs(delay.at(1, 0, 0) + 15.0 / C) < 1.0e-16f);
    CHECK(std::abs(delay.at(0, 1, 0) - 15.0 / C) < 1.0e-16f);
    CHECK(std::abs(delay.at(1, 1, 0) - 15.0 / C) < 1.0e-16f);

    CHECK(std::abs(coeff.at(0, 0, 0) + 1.0) < 1.0e-6f);
    CHECK(std::abs(coeff.at(1, 0, 0) - 0.0) < 1.0e-6f);
    CHECK(std::abs(coeff.at(0, 1, 0) + 2.0) < 1.0e-6f);
    CHECK(std::abs(coeff.at(1, 1, 0) - 0.0) < 1.0e-6f);

    quadriga_lib::get_channels_spherical<double>(ant, probe,
                                                 {0.0, 0.0, 1.0}, {0.0, 0.0, pi / 2.0},
                                                 {20.0, 0.0, 1.0}, {0.0, 0.0, 0.0},
                                                 fbs_pos, fbs_pos, path_gain, path_length, M,
                                                 coeff, delay, 2997924580.0, {});

    CHECK(std::abs(delay.at(0, 0, 0) - 15.0 / C) < 1.0e-16f);
    CHECK(std::abs(delay.at(1, 0, 0) - 15.0 / C) < 1.0e-16f);
    CHECK(std::abs(delay.at(0, 1, 0) + 15.0 / C) < 1.0e-16f);
    CHECK(std::abs(delay.at(1, 1, 0) + 15.0 / C) < 1.0e-16f);

    CHECK(std::abs(coeff.at(0, 0, 0) - 1.0) < 1.0e-6f);
    CHECK(std::abs(coeff.at(1, 0, 0) - 0.0) < 1.0e-6f);
    CHECK(std::abs(coeff.at(0, 1, 0) - 2.0) < 1.0e-6f);
    CHECK(std::abs(coeff.at(1, 1, 0) - 0.0) < 1.0e-6f);
}

TEST_CASE("Get Channels Spherical - Fake LOS")
{

    float pi = 3.141592653589793f;

    auto ant = quadriga_lib::generate_antenna<float>("omni", 1.0);

    // LOS-Path and LBS / FBS are reversed

    arma::fmat fbs_pos(3, 2); //     FBS @ 11 m height
    fbs_pos(0, 1) = 10.0;     //      |
    fbs_pos(2, 1) = 1.0;      //     10 m
    fbs_pos(1, 0) = 10.0;     //      |           FBS LOS @ x = 10 m
    fbs_pos(2, 0) = 11.0;     //     TX --------------d = 20 m------------------ RX

    arma::fvec path_gain(2), path_length(2);
    path_gain(1) = 1;
    path_gain(0) = 0.25;

    arma::fmat M(8, 2);
    M(0, 0) = 1.0;
    M(0, 1) = 1.0;
    M(6, 0) = -1.0;
    M(6, 1) = -1.0;

    // Shortest path length is automatically obtained from FBS / LBS
    arma::fcube delay, aod, eod, aoa, eoa;
    arma::cx_fcube coeff;

    quadriga_lib::get_channels_spherical<float>(ant, ant,
                                                {0.0, 0.0, 1.0}, {0.0, 0.0, 0.0},
                                                {20.0, 0.0, 1.0}, {0.0, 0.0, 0.0},
                                                fbs_pos, fbs_pos, path_gain, path_length, M,
                                                coeff, delay, 2997924580.0, {"absolute", "losfirst"}, {},
                                                &aod, &eod, &aoa, &eoa);

    aod *= 180.0f / pi;
    eod *= 180.0f / pi;
    aoa *= 180.0f / pi;
    eoa *= 180.0f / pi;

    REQUIRE(coeff.n_slices == 3);
    REQUIRE(delay.n_slices == 3);
    REQUIRE(aod.n_slices == 3);
    REQUIRE(eod.n_slices == 3);
    REQUIRE(aoa.n_slices == 3);
    REQUIRE(eoa.n_slices == 3);

    CHECK(std::abs(aod.at(0, 0, 0) - 0.0f) < 1.0e-6f);
    CHECK(std::abs(aod.at(0, 0, 1) - 90.0f) < 1.0e-6f);
    CHECK(std::abs(aod.at(0, 0, 2) - 0.0f) < 1.0e-6f);

    float alpha = 180.0 - std::atan(10.0 / 20.0) * 180.0f / pi;
    CHECK(std::abs(std::abs(aoa.at(0, 0, 0)) - 180.0f) < 1.0e-4f);
    CHECK(std::abs(aoa.at(0, 0, 1) - alpha) < 1.0e-4f);
    CHECK(std::abs(std::abs(aoa.at(0, 0, 2)) - 180.0f) < 1.0e-4f);

    CHECK(std::abs(eod.at(0, 0, 0) - 0.0f) < 1.0e-4f);
    CHECK(std::abs(eod.at(0, 0, 1) - 45.0f) < 1.0e-4f);
    CHECK(std::abs(eod.at(0, 0, 2) - 0.0f) < 1.0e-4f);

    alpha = std::atan(10.0 / std::sqrt(10.0 * 10.0 + 20.0 * 20.0)) * 180.0f / pi;
    CHECK(std::abs(eoa.at(0, 0, 0) - 0.0f) < 1.0e-4f);
    CHECK(std::abs(eoa.at(0, 0, 1) - alpha) < 1.0e-4f);
    CHECK(std::abs(eoa.at(0, 0, 2) - 0.0f) < 1.0e-4f);

    arma::fcube amp = arma::abs(coeff);
    CHECK(std::abs(amp.at(0, 0, 0) - 1.0f) < 1.0e-6f);
    CHECK(std::abs(amp.at(0, 0, 1) - 0.5f) < 1.0e-6f);
    CHECK(std::abs(amp.at(0, 0, 2) - 0.0f) < 1.0e-6f);

    float C = 299792458.0;
    float d0 = 20.0;
    float e0 = (std::sqrt(10.0 * 10.0 + 10.0 * 10.0) + std::sqrt(10.0 * 10.0 + 20.0 * 20.0 + 10.0 * 10.0));
    CHECK(std::abs(delay.at(0, 0, 0) - d0 / C) < 1.0e-13f);
    CHECK(std::abs(delay.at(0, 0, 1) - e0 / C) < 1.0e-13f);
    CHECK(std::abs(delay.at(0, 0, 2) - d0 / C) < 1.0e-13f);
}

TEST_CASE("Get Channels Spherical - Coupling")
{
    auto ant = quadriga_lib::generate_antenna<double>("omni", 1.0);
    quadriga_lib::copy_element(ant, 0, {2});
    ant.element_pos(1, 0) = 1.0;
    ant.element_pos(1, 2) = -1.0;

    arma::mat fbs_pos(3, 1);
    fbs_pos(0, 0) = 10.0;
    fbs_pos(2, 0) = 1.0;

    arma::vec path_gain(1), path_length(1);
    path_gain(0) = 1;

    arma::mat M(8, 1);
    M(0, 0) = 1.0;
    M(6, 0) = -1.0;

    // Shortest path length is automatically obtained from FBS / LBS
    arma::cube delay, aod, eod, aoa, eoa;
    arma::cx_cube coeff;

    // Case 1 : No coupling (identity matrix)
    quadriga_lib::get_channels_spherical<double>(ant, ant,
                                                 {0.0, 0.0, 1.0}, {0.0, 0.0, 0.0},
                                                 {20.0, 0.0, 1.0}, {0.0, 0.0, 0.0},
                                                 fbs_pos, fbs_pos, path_gain, path_length, M,
                                                 coeff, delay, 0.0, "losfirst");

    REQUIRE(coeff.n_slices == 2);
    REQUIRE(delay.n_slices == 2);

    // Possible delay offsets
    double da = (std::sqrt(20.0 * 20.0 + 1.0) - 20.0) / 299792458.0;
    double db = (std::sqrt(20.0 * 20.0 + 4.0) - 20.0) / 299792458.0;

    CHECK(arma::abs(coeff.slice(1)).max() < 1e-6);
    arma::mat T(3, 3, arma::fill::zeros);
    T.at(0, 0) = 1.0;
    T.at(0, 2) = 1.0;
    T.at(2, 0) = 1.0;
    T.at(2, 2) = 1.0;
    CHECK(arma::abs(coeff.slice(0) - T).max() < 1e-6);

    T = arma::mat(3, 3, arma::fill::zeros);
    T.at(0, 0) = 0.0;  T.at(0, 1) = da;  T.at(0, 2) = db;
    T.at(1, 0) = da;   T.at(1, 1) = 0.0; T.at(1, 2) = da;
    T.at(2, 0) = db;   T.at(2, 1) = da;  T.at(2, 2) = 0.0;
    CHECK(arma::approx_equal(delay.slice(0), T, "absdiff", 1e-14));
    CHECK(arma::approx_equal(delay.slice(1), T, "absdiff", 1e-14));

    // Case 2: n_ports == n_elements
    ant.port_weights.zeros();
    ant.port_weights.col(0).ones();

    quadriga_lib::get_channels_spherical<double>(ant, ant,
                                                 {0.0, 0.0, 1.0}, {0.0, 0.0, 0.0},
                                                 {20.0, 0.0, 1.0}, {0.0, 0.0, 0.0},
                                                 fbs_pos, fbs_pos, path_gain, path_length, M,
                                                 coeff, delay, 0.0, "absolute", {},
                                                 &aod, &eod, &aoa, &eoa);
    CHECK(coeff.n_slices == 1);
    CHECK(delay.n_slices == 1);

    T.zeros();
    CHECK(arma::approx_equal(eod.slice(0), T, "absdiff", 1e-14));
    CHECK(arma::approx_equal(aod.slice(0), T, "absdiff", 1e-14));
    CHECK(arma::approx_equal(eoa.slice(0), T, "absdiff", 1e-14));

    T.at(0, 0) = 4.0;
    CHECK(arma::abs(coeff.slice(0) - T).max() < 1e-6);

    T.ones();
    CHECK(arma::approx_equal(arma::cos(aoa.slice(0)), -T, "absdiff", 1e-14));

    double dx = (4.0 * da + 2.0 * db) / 9.0 + 20.0 / 299792458.0;
    T = T * dx;
    CHECK(arma::approx_equal(delay.slice(0), T, "absdiff", 1e-14));

    // Case 3: n_ports != n_elements
    delay.zeros();
    ant.port_weights.ones(3, 1);
    ant.port_weights *= 2.0;

    quadriga_lib::get_channels_spherical<double>(ant, ant,
                                                 {0.0, 0.0, 1.0}, {0.0, 0.0, 0.0},
                                                 {20.0, 0.0, 1.0}, {0.0, 0.0, 0.0},
                                                 fbs_pos, fbs_pos, path_gain, path_length, M,
                                                 coeff, delay, 0.0, "absolute", {},
                                                 &aod, &eod, &aoa);

    CHECK(coeff.n_elem == 1);
    CHECK(delay.n_elem == 1);
    CHECK(aod.n_elem == 1);
    CHECK(eod.n_elem == 1);
    CHECK(aoa.n_elem == 1);

    CHECK(std::abs(coeff.at(0, 0, 0) - 16.0) < 1.0e-5);
    CHECK(std::abs(delay.at(0, 0, 0) - dx) < 1.0e-14f);
    CHECK(std::abs(aod.at(0, 0, 0) - 0.0) < 1.0e-14f);
    CHECK(std::abs(eod.at(0, 0, 0) - 0.0) < 1.0e-14f);
    CHECK(std::abs(std::cos(aoa.at(0, 0, 0)) + 1.0) < 1.0e-14f);
}

TEST_CASE("Get Channels Spherical - Error handling: Dimension mismatches")
{
    auto ant = quadriga_lib::generate_antenna<double>("omni", 1.0);

    arma::mat fbs_pos(3, 2, arma::fill::zeros);
    fbs_pos(0, 0) = 10.0;
    fbs_pos(0, 1) = 5.0;
    arma::mat lbs_pos(3, 1, arma::fill::zeros); // Wrong: 1 col vs 2
    lbs_pos(0, 0) = 10.0;
    arma::vec path_gain(2, arma::fill::ones);
    arma::vec path_length(2, arma::fill::zeros);
    arma::mat M(8, 2, arma::fill::zeros);
    M(0, 0) = 1.0;
    M(0, 1) = 1.0;
    arma::cube delay;
    arma::cx_cube coeff;

    // n_path mismatch between fbs_pos (2 cols) and lbs_pos (1 col)
    CHECK_THROWS_AS(
        quadriga_lib::get_channels_spherical<double>(
            ant, ant,
            {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
            {10.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
            fbs_pos, lbs_pos, path_gain, path_length, M,
            coeff, delay),
        std::invalid_argument);

    // Wrong number of rows in fbs_pos
    arma::mat fbs_bad(2, 2, arma::fill::zeros); // 2 rows instead of 3
    arma::mat lbs_ok(3, 2, arma::fill::zeros);
    CHECK_THROWS_AS(
        quadriga_lib::get_channels_spherical<double>(
            ant, ant,
            {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
            {10.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
            fbs_bad, lbs_ok, path_gain, path_length, M,
            coeff, delay),
        std::invalid_argument);

    // Wrong number of rows in M (should be 8)
    arma::mat M_bad(4, 2, arma::fill::zeros);
    CHECK_THROWS_AS(
        quadriga_lib::get_channels_spherical<double>(
            ant, ant,
            {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
            {10.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
            fbs_pos, fbs_pos, path_gain, path_length, M_bad,
            coeff, delay),
        std::invalid_argument);

    // Empty inputs
    arma::mat empty_fbs;
    CHECK_THROWS_AS(
        quadriga_lib::get_channels_spherical<double>(
            ant, ant,
            {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
            {10.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
            empty_fbs, fbs_pos, path_gain, path_length, M,
            coeff, delay),
        std::invalid_argument);

    // n_path mismatch for path_gain
    arma::vec pg_bad(3, arma::fill::ones); // 3 elements vs 2 paths
    CHECK_THROWS_AS(
        quadriga_lib::get_channels_spherical<double>(
            ant, ant,
            {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
            {10.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
            fbs_pos, fbs_pos, pg_bad, path_length, M,
            coeff, delay),
        std::invalid_argument);
}

TEST_CASE("Get Channels Spherical - SISO single path LOS")
{
    // Simplest possible scenario: 1 TX element, 1 RX element, 1 LOS path along x-axis
    auto tx = quadriga_lib::generate_antenna<double>("omni", 1.0);
    auto rx = quadriga_lib::generate_antenna<double>("omni", 1.0);

    double dist = 100.0;

    // FBS = LBS = midpoint (LOS path, fbs=lbs means zero-length bounce)
    arma::mat fbs_pos(3, 1, arma::fill::zeros);
    fbs_pos(0, 0) = dist / 2.0; // Midpoint along x

    arma::vec path_gain(1), path_length(1);
    path_gain(0) = 1.0;
    path_length(0) = dist;

    arma::mat M(8, 1, arma::fill::zeros);
    M(0, 0) = 1.0;  // VV = 1
    M(6, 0) = -1.0; // HH = -1

    arma::cube delay, aod, eod, aoa, eoa;
    arma::cx_cube coeff;

    // No frequency → no phase rotation, absolute delays
    quadriga_lib::get_channels_spherical<double>(
        tx, rx,
        {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
        {dist, 0.0, 0.0}, {0.0, 0.0, 0.0},
        fbs_pos, fbs_pos, path_gain, path_length, M,
        coeff, delay, 0.0, "absolute", {},
        &aod, &eod, &aoa, &eoa);

    // Output shape: [1, 1, 1]
    REQUIRE(coeff.n_rows == 1);
    REQUIRE(coeff.n_cols == 1);
    REQUIRE(coeff.n_slices == 1);

    // With zero frequency, no phase rotation: coeff should be purely real
    CHECK(std::abs(coeff.at(0, 0, 0).imag()) < 1.0e-14);

    // Amplitude should equal sqrt(path_gain) * antenna_response = 1.0
    CHECK(std::abs(std::abs(coeff.at(0, 0, 0)) - 1.0) < 1.0e-6);

    // Absolute delay = distance / speed_of_light
    double C = 299792458.0;
    CHECK(std::abs(delay.at(0, 0, 0) - dist / C) < 1.0e-14);

    // Departure azimuth should be 0 (along +x)
    CHECK(std::abs(aod.at(0, 0, 0) - 0.0) < 1.0e-6);

    // Departure elevation should be 0 (in xy plane)
    CHECK(std::abs(eod.at(0, 0, 0) - 0.0) < 1.0e-6);

    // Arrival azimuth should be +/-pi (coming from -x direction)
    CHECK(std::abs(std::cos(aoa.at(0, 0, 0)) + 1.0) < 1.0e-6);

    // Arrival elevation should be 0
    CHECK(std::abs(eoa.at(0, 0, 0) - 0.0) < 1.0e-6);
}

TEST_CASE("Get Channels Spherical - Zero center frequency disables phase")
{
    auto ant = quadriga_lib::generate_antenna<double>("omni", 1.0);

    arma::mat fbs_pos(3, 1, arma::fill::zeros);
    fbs_pos(0, 0) = 50.0;

    arma::vec path_gain(1), path_length(1);
    path_gain(0) = 1.0;
    path_length(0) = 100.0;

    arma::mat M(8, 1, arma::fill::zeros);
    M(0, 0) = 1.0;
    M(6, 0) = -1.0;

    arma::cube delay;
    arma::cx_cube coeff;

    // center_freq = 0 → phase calculation disabled
    quadriga_lib::get_channels_spherical<double>(
        ant, ant,
        {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
        {100.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
        fbs_pos, fbs_pos, path_gain, path_length, M,
        coeff, delay, 0.0, "absolute");

    // With zero frequency, no phase rotation: the coefficient is real and positive, 1 for omni antennas
    CHECK(std::abs(coeff.at(0, 0, 0) - 1.0) < 1.0e-6);
}

TEST_CASE("Get Channels Spherical - Absolute vs relative delays")
{
    auto ant = quadriga_lib::generate_antenna<double>("omni", 1.0);

    double dist = 50.0;
    arma::mat fbs_pos(3, 1, arma::fill::zeros);
    fbs_pos(0, 0) = dist / 2.0;

    arma::vec path_gain(1), path_length(1);
    path_gain(0) = 1.0;
    path_length(0) = dist;

    arma::mat M(8, 1, arma::fill::zeros);
    M(0, 0) = 1.0;
    M(6, 0) = -1.0;

    arma::cube delay_abs;
    arma::cx_cube coeff_abs;
    arma::cube delay_rel;
    arma::cx_cube coeff_rel;

    double C = 299792458.0;

    // Flag "absolute"
    quadriga_lib::get_channels_spherical<double>(
        ant, ant,
        {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
        {dist, 0.0, 0.0}, {0.0, 0.0, 0.0},
        fbs_pos, fbs_pos, path_gain, path_length, M,
        coeff_abs, delay_abs, 0.0, "absolute");

    // Without the flag "absolute"
    quadriga_lib::get_channels_spherical<double>(
        ant, ant,
        {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
        {dist, 0.0, 0.0}, {0.0, 0.0, 0.0},
        fbs_pos, fbs_pos, path_gain, path_length, M,
        coeff_rel, delay_rel, 0.0, {});

    // Absolute delay for LOS = dist / C
    CHECK(std::abs(delay_abs.at(0, 0, 0) - dist / C) < 1.0e-14);

    // Relative delay for LOS path should be 0 (delay = path_delay - LOS_delay)
    CHECK(std::abs(delay_rel.at(0, 0, 0) - 0.0) < 1.0e-14);

    // Coefficients should be identical regardless of delay mode
    CHECK(std::abs(coeff_abs.at(0, 0, 0) - coeff_rel.at(0, 0, 0)) < 1.0e-14);
}

TEST_CASE("Get Channels Spherical - Optional angle outputs as nullptr")
{
    // Verify the function works when angle outputs are not requested
    auto ant = quadriga_lib::generate_antenna<double>("omni", 1.0);

    arma::mat fbs_pos(3, 1, arma::fill::zeros);
    fbs_pos(0, 0) = 50.0;

    arma::vec path_gain(1, arma::fill::ones);
    arma::vec path_length(1, arma::fill::zeros);
    arma::mat M(8, 1, arma::fill::zeros);
    M(0, 0) = 1.0;
    M(6, 0) = -1.0;

    arma::cube delay;
    arma::cx_cube coeff;

    // No angle outputs at all (default nullptr)
    CHECK_NOTHROW(
        quadriga_lib::get_channels_spherical<double>(
            ant, ant,
            {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
            {100.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
            fbs_pos, fbs_pos, path_gain, path_length, M,
            coeff, delay, 0.0, "absolute"));

    REQUIRE(coeff.n_rows == 1);
    REQUIRE(coeff.n_cols == 1);
    REQUIRE(coeff.n_slices == 1);

    // Only some angle outputs requested
    arma::cube aod, eoa;
    CHECK_NOTHROW(
        quadriga_lib::get_channels_spherical<double>(
            ant, ant,
            {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
            {100.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
            fbs_pos, fbs_pos, path_gain, path_length, M,
            coeff, delay, 0.0, "absolute", {},
            &aod, (arma::Cube<double> *)nullptr, (arma::Cube<double> *)nullptr, &eoa));

    REQUIRE(aod.n_rows == 1);
    REQUIRE(aod.n_cols == 1);
    REQUIRE(aod.n_slices == 1);
    REQUIRE(eoa.n_rows == 1);
    REQUIRE(eoa.n_cols == 1);
    REQUIRE(eoa.n_slices == 1);
}

TEST_CASE("Get Channels Spherical - Multiple NLOS paths, relative delays")
{
    // SISO scenario with 3 paths: 1 LOS + 2 NLOS
    auto ant = quadriga_lib::generate_antenna<double>("omni", 1.0);

    double dist = 100.0;
    double C = 299792458.0;

    // Path 0: LOS (fbs=lbs at midpoint)
    // Path 1: NLOS bounce above
    // Path 2: NLOS bounce to the side
    arma::mat fbs_pos(3, 3, arma::fill::zeros);
    fbs_pos(0, 0) = dist / 2.0; // LOS midpoint
    fbs_pos(0, 1) = dist / 2.0; // NLOS above
    fbs_pos(2, 1) = 30.0;
    fbs_pos(0, 2) = dist / 2.0; // NLOS to the side
    fbs_pos(1, 2) = 40.0;

    arma::vec path_gain(3), path_length(3);
    path_gain(0) = 1.0;
    path_gain(1) = 0.5;
    path_gain(2) = 0.25;
    path_length(0) = dist;
    path_length(1) = 0.0; // Will be calculated from geometry
    path_length(2) = 0.0;

    arma::mat M(8, 3, arma::fill::zeros);
    M(0, 0) = 1.0;  M(6, 0) = -1.0;
    M(0, 1) = 1.0;  M(6, 1) = -1.0;
    M(0, 2) = 1.0;  M(6, 2) = -1.0;

    arma::cube delay;
    arma::cx_cube coeff;

    // Relative delays (without the flag "absolute")
    quadriga_lib::get_channels_spherical<double>(
        ant, ant,
        {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
        {dist, 0.0, 0.0}, {0.0, 0.0, 0.0},
        fbs_pos, fbs_pos, path_gain, path_length, M,
        coeff, delay, 0.0, {});

    REQUIRE(coeff.n_slices == 3);

    // LOS delay should be 0 (relative)
    CHECK(std::abs(delay.at(0, 0, 0) - 0.0) < 1.0e-14);

    // NLOS delays should be > 0 (longer path than LOS)
    CHECK(delay.at(0, 0, 1) > 0.0);
    CHECK(delay.at(0, 0, 2) > 0.0);

    // NLOS delays should match geometry
    // Path 1: TX(0,0,0) -> FBS(50,0,30) -> LBS(50,0,30) -> RX(100,0,0)
    double d1_tx_fbs = std::sqrt(50.0 * 50.0 + 30.0 * 30.0);
    double d1_lbs_rx = d1_tx_fbs; // symmetric
    double d1_total = d1_tx_fbs + d1_lbs_rx;
    CHECK(std::abs(delay.at(0, 0, 1) - (d1_total - dist) / C) < 1.0e-14);

    // Path 2: TX(0,0,0) -> FBS(50,40,0) -> LBS(50,40,0) -> RX(100,0,0)
    double d2_tx_fbs = std::sqrt(50.0 * 50.0 + 40.0 * 40.0);
    double d2_lbs_rx = d2_tx_fbs; // symmetric
    double d2_total = d2_tx_fbs + d2_lbs_rx;
    CHECK(std::abs(delay.at(0, 0, 2) - (d2_total - dist) / C) < 1.0e-14);

    // Amplitude check: sqrt(path_gain)
    arma::cube amp = arma::abs(coeff);
    CHECK(std::abs(amp.at(0, 0, 0) - 1.0) < 1.0e-6);
    CHECK(std::abs(amp.at(0, 0, 1) - std::sqrt(0.5)) < 1.0e-6);
    CHECK(std::abs(amp.at(0, 0, 2) - 0.5) < 1.0e-6);
}

TEST_CASE("Get Channels Spherical - Path gain zero produces zero coefficients")
{
    auto ant = quadriga_lib::generate_antenna<double>("omni", 1.0);

    arma::mat fbs_pos(3, 2, arma::fill::zeros);
    fbs_pos(0, 0) = 50.0; // LOS midpoint
    fbs_pos(0, 1) = 50.0; // NLOS
    fbs_pos(1, 1) = 20.0;

    arma::vec path_gain(2), path_length(2);
    path_gain(0) = 1.0;
    path_gain(1) = 0.0; // Zero gain

    arma::mat M(8, 2, arma::fill::zeros);
    M(0, 0) = 1.0;  M(6, 0) = -1.0;
    M(0, 1) = 1.0;  M(6, 1) = -1.0;

    arma::cube delay;
    arma::cx_cube coeff;

    quadriga_lib::get_channels_spherical<double>(
        ant, ant,
        {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
        {100.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
        fbs_pos, fbs_pos, path_gain, path_length, M,
        coeff, delay, 0.0, "absolute");

    REQUIRE(coeff.n_slices == 2);

    // Path 0 should have non-zero coefficients
    CHECK(std::abs(coeff.at(0, 0, 0)) > 0.0);

    // Path 1 with zero gain should produce zero coefficients
    CHECK(std::abs(coeff.at(0, 0, 1)) < 1.0e-14);
}

TEST_CASE("Get Channels Spherical - Double precision SISO")
{
    // Repeat of the single-path LOS test in double precision to verify template instantiation
    auto tx = quadriga_lib::generate_antenna<double>("omni", 1.0);
    auto rx = quadriga_lib::generate_antenna<double>("omni", 1.0);

    double dist = 200.0;
    double C = 299792458.0;

    arma::mat fbs_pos(3, 1, arma::fill::zeros);
    fbs_pos(0, 0) = dist / 2.0;

    arma::vec path_gain(1), path_length(1);
    path_gain(0) = 1.0;
    path_length(0) = dist;

    arma::mat M(8, 1, arma::fill::zeros);
    M(0, 0) = 1.0;
    M(6, 0) = -1.0;

    arma::cube delay, aod, eod, aoa, eoa;
    arma::cx_cube coeff;

    quadriga_lib::get_channels_spherical<double>(
        tx, rx,
        {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
        {dist, 0.0, 0.0}, {0.0, 0.0, 0.0},
        fbs_pos, fbs_pos, path_gain, path_length, M,
        coeff, delay, 0.0, "absolute", {},
        &aod, &eod, &aoa, &eoa);

    // Double precision — coefficient tolerance relaxed for AVX2 float interpolation
    CHECK(std::abs(coeff.at(0, 0, 0) - 1.0) < 1.0e-6);
    CHECK(std::abs(delay.at(0, 0, 0) - dist / C) < 1.0e-14);
    CHECK(std::abs(aod.at(0, 0, 0) - 0.0) < 1.0e-14);
    CHECK(std::abs(eod.at(0, 0, 0) - 0.0) < 1.0e-14);
    CHECK(std::abs(eoa.at(0, 0, 0) - 0.0) < 1.0e-14);
}

TEST_CASE("Get Channels Spherical - Float precision SISO")
{
    // Same test in float to verify float template instantiation
    auto tx = quadriga_lib::generate_antenna<float>("omni", 1.0);
    auto rx = quadriga_lib::generate_antenna<float>("omni", 1.0);

    float dist = 200.0f;
    float C = 299792458.0f;

    arma::fmat fbs_pos(3, 1, arma::fill::zeros);
    fbs_pos(0, 0) = dist / 2.0f;

    arma::fvec path_gain(1), path_length(1);
    path_gain(0) = 1.0f;
    path_length(0) = dist;

    arma::fmat M(8, 1, arma::fill::zeros);
    M(0, 0) = 1.0f;
    M(6, 0) = -1.0f;

    arma::fcube delay, aod, eod, aoa, eoa;
    arma::cx_fcube coeff;

    quadriga_lib::get_channels_spherical<float>(
        tx, rx,
        {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f},
        {dist, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f},
        fbs_pos, fbs_pos, path_gain, path_length, M,
        coeff, delay, 0.0f, "absolute", {},
        &aod, &eod, &aoa, &eoa);

    // Float precision is looser
    CHECK(std::abs(coeff.at(0, 0, 0) - 1.0f) < 1.0e-6f);
    CHECK(std::abs(delay.at(0, 0, 0) - dist / C) < 1.0e-13f);
    CHECK(std::abs(aod.at(0, 0, 0) - 0.0f) < 1.0e-6f);
    CHECK(std::abs(eod.at(0, 0, 0) - 0.0f) < 1.0e-6f);
    CHECK(std::abs(eoa.at(0, 0, 0) - 0.0f) < 1.0e-6f);
}

TEST_CASE("Get Channels Spherical - Fake LOS with single path")
{
    // With the flag "losfirst", the output should have n_path + 1 slices
    // The fake LOS path (slice 0) should have zero power
    auto ant = quadriga_lib::generate_antenna<double>("omni", 1.0);

    arma::mat fbs_pos(3, 1, arma::fill::zeros);
    fbs_pos(0, 0) = 50.0;
    fbs_pos(1, 0) = 30.0; // Off-axis NLOS path

    arma::vec path_gain(1), path_length(1);
    path_gain(0) = 1.0;
    path_length(0) = 0.0;

    arma::mat M(8, 1, arma::fill::zeros);
    M(0, 0) = 1.0;
    M(6, 0) = -1.0;

    arma::cube delay;
    arma::cx_cube coeff;

    quadriga_lib::get_channels_spherical<double>(
        ant, ant,
        {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
        {100.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
        fbs_pos, fbs_pos, path_gain, path_length, M,
        coeff, delay, 0.0, {"absolute", "losfirst"});

    // Should have 2 slices: fake LOS + 1 real path
    REQUIRE(coeff.n_slices == 2);
    REQUIRE(delay.n_slices == 2);

    // Fake LOS path (slice 0) should have zero amplitude
    CHECK(std::abs(coeff.at(0, 0, 0)) < 1.0e-14);

    // Real path (slice 1) should have non-zero amplitude
    CHECK(std::abs(coeff.at(0, 0, 1)) > 0.0);
}

TEST_CASE("Get Channels Spherical - Vertical path (elevation angles)")
{
    // TX at origin, RX directly above → departure elevation = 90 deg
    auto ant = quadriga_lib::generate_antenna<double>("omni", 1.0);

    double pi = 3.141592653589793;
    double height = 50.0;

    arma::mat fbs_pos(3, 1, arma::fill::zeros);
    fbs_pos(2, 0) = height / 2.0; // Midpoint vertically

    arma::vec path_gain(1, arma::fill::ones);
    arma::vec path_length(1);
    path_length(0) = height;

    arma::mat M(8, 1, arma::fill::zeros);
    M(0, 0) = 1.0;
    M(6, 0) = -1.0;

    arma::cube delay, aod, eod, aoa, eoa;
    arma::cx_cube coeff;

    quadriga_lib::get_channels_spherical<double>(
        ant, ant,
        {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
        {0.0, 0.0, height}, {0.0, 0.0, 0.0},
        fbs_pos, fbs_pos, path_gain, path_length, M,
        coeff, delay, 0.0, "absolute", {},
        &aod, &eod, &aoa, &eoa);

    // Departure elevation should be +90 deg (pi/2)
    CHECK(std::abs(eod.at(0, 0, 0) - pi / 2.0) < 1.0e-6);

    // Arrival elevation should be -90 deg (-pi/2)
    CHECK(std::abs(eoa.at(0, 0, 0) + pi / 2.0) < 1.0e-6);

    // Delay should match vertical distance
    double C = 299792458.0;
    CHECK(std::abs(delay.at(0, 0, 0) - height / C) < 1.0e-14);
}

TEST_CASE("Get Channels Spherical - Diagonal path (non-trivial azimuth + elevation)")
{
    // TX at origin, RX at (100, 100, 0) → AOD should be 45 deg
    auto ant = quadriga_lib::generate_antenna<double>("omni", 1.0);

    double pi = 3.141592653589793;
    double d = 100.0;

    arma::mat fbs_pos(3, 1, arma::fill::zeros);
    fbs_pos(0, 0) = d / 2.0;
    fbs_pos(1, 0) = d / 2.0;

    arma::vec path_gain(1, arma::fill::ones);
    arma::vec path_length(1);
    path_length(0) = std::sqrt(2.0) * d;

    arma::mat M(8, 1, arma::fill::zeros);
    M(0, 0) = 1.0;
    M(6, 0) = -1.0;

    arma::cube delay, aod, eod, aoa, eoa;
    arma::cx_cube coeff;

    quadriga_lib::get_channels_spherical<double>(
        ant, ant,
        {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
        {d, d, 0.0}, {0.0, 0.0, 0.0},
        fbs_pos, fbs_pos, path_gain, path_length, M,
        coeff, delay, 0.0, "absolute", {},
        &aod, &eod, &aoa, &eoa);

    // AOD should be 45 deg = pi/4
    CHECK(std::abs(aod.at(0, 0, 0) - pi / 4.0) < 1.0e-6);

    // EOD should be 0 (path in xy-plane)
    CHECK(std::abs(eod.at(0, 0, 0) - 0.0) < 1.0e-6);

    // AOA should be 180 + 45 = 225 deg = -135 deg = -3*pi/4
    // Or equivalently, atan2(-100, -100)
    double expected_aoa = std::atan2(-d, -d);
    CHECK(std::abs(aoa.at(0, 0, 0) - expected_aoa) < 1.0e-6);

    double C = 299792458.0;
    double dist = std::sqrt(d * d + d * d);
    CHECK(std::abs(delay.at(0, 0, 0) - dist / C) < 1.0e-14);
}

TEST_CASE("Get Channels Spherical - Complex polarization transfer matrix M")
{
    // Test with non-trivial imaginary components in M
    auto ant = quadriga_lib::generate_antenna<double>("omni", 1.0);

    arma::mat fbs_pos(3, 1, arma::fill::zeros);
    fbs_pos(0, 0) = 50.0;

    arma::vec path_gain(1, arma::fill::ones);
    arma::vec path_length(1);
    path_length(0) = 100.0;

    // M has complex VV component: VV = cos(45°) + j*sin(45°)
    arma::mat M(8, 1, arma::fill::zeros);
    double s2 = std::sqrt(2.0) / 2.0;
    M(0, 0) = s2;   // Re(VV)
    M(1, 0) = s2;   // Im(VV)
    M(6, 0) = -s2;  // Re(HH)
    M(7, 0) = -s2;  // Im(HH)

    arma::cube delay;
    arma::cx_cube coeff;

    // Zero frequency: no additional phase from propagation
    quadriga_lib::get_channels_spherical<double>(
        ant, ant,
        {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
        {100.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
        fbs_pos, fbs_pos, path_gain, path_length, M,
        coeff, delay, 0.0, "absolute");

    // Amplitude 1 (|M_VV| = 1, omni antenna); the phase of M_VV (45 deg) is kept even without center_freq
    CHECK(std::abs(coeff.at(0, 0, 0) - std::polar(1.0, 0.25 * arma::datum::pi)) < 1.0e-6);
}

TEST_CASE("Get Channels Spherical - RX rotation")
{
    // Test that rotating the RX antenna affects the channel coefficients
    double pi = 3.141592653589793;

    auto ant = quadriga_lib::generate_antenna<double>("omni", 1.0);
    auto probe = quadriga_lib::generate_antenna<double>("xpol", 1.0);

    arma::mat fbs_pos(3, 1, arma::fill::zeros);
    fbs_pos(0, 0) = 50.0;

    arma::vec path_gain(1, arma::fill::ones);
    arma::vec path_length(1, arma::fill::zeros);
    arma::mat M(8, 1, arma::fill::zeros);
    M(0, 0) = 1.0;
    M(6, 0) = -1.0;

    arma::cube delay_0;
    arma::cx_cube coeff_0;
    arma::cube delay_r;
    arma::cx_cube coeff_r;

    // No RX rotation
    quadriga_lib::get_channels_spherical<double>(
        ant, probe,
        {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
        {100.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
        fbs_pos, fbs_pos, path_gain, path_length, M,
        coeff_0, delay_0, 0.0, {});

    // RX rotated by 90 degrees bank
    quadriga_lib::get_channels_spherical<double>(
        ant, probe,
        {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
        {100.0, 0.0, 0.0}, {pi / 2.0, 0.0, 0.0},
        fbs_pos, fbs_pos, path_gain, path_length, M,
        coeff_r, delay_r, 0.0, {});

    // Delays should be the same (rotation doesn't change path length for point antenna)
    CHECK(std::abs(delay_0.at(0, 0, 0) - delay_r.at(0, 0, 0)) < 1.0e-14);
    CHECK(std::abs(delay_0.at(1, 0, 0) - delay_r.at(1, 0, 0)) < 1.0e-14);

    // Xpol probe has V and H components: rotating by 90° bank should swap them
    // The V-pol element response at 0° bank should correspond to H-pol at 90° bank
    // 90° bank rotation on xpol: V becomes H and vice versa (amplitudes swap)
    CHECK(std::abs(std::abs(coeff_0.at(0, 0, 0)) - std::abs(coeff_r.at(1, 0, 0))) < 1.0e-6);
    CHECK(std::abs(std::abs(coeff_0.at(1, 0, 0)) - std::abs(coeff_r.at(0, 0, 0))) < 1.0e-6);
}

TEST_CASE("Get Channels Spherical - TX along negative x-axis")
{
    // Verify angles when RX is in the -x direction from TX
    auto ant = quadriga_lib::generate_antenna<double>("omni", 1.0);
    double pi = 3.141592653589793;

    arma::mat fbs_pos(3, 1, arma::fill::zeros);
    fbs_pos(0, 0) = -25.0; // Midpoint between TX(0) and RX(-50)

    arma::vec path_gain(1, arma::fill::ones);
    arma::vec path_length(1);
    path_length(0) = 50.0;

    arma::mat M(8, 1, arma::fill::zeros);
    M(0, 0) = 1.0;
    M(6, 0) = -1.0;

    arma::cube delay, aod, eod, aoa, eoa;
    arma::cx_cube coeff;

    quadriga_lib::get_channels_spherical<double>(
        ant, ant,
        {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
        {-50.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
        fbs_pos, fbs_pos, path_gain, path_length, M,
        coeff, delay, 0.0, "absolute", {},
        &aod, &eod, &aoa, &eoa);

    // AOD should be pi (or -pi), pointing toward -x
    CHECK(std::abs(std::cos(aod.at(0, 0, 0)) + 1.0) < 1.0e-6);

    // AOA should be 0, coming from +x direction
    CHECK(std::abs(aoa.at(0, 0, 0) - 0.0) < 1.0e-6);
}

TEST_CASE("Get Channels Spherical - FBS and LBS at different positions")
{
    // Verify delay computation when FBS != LBS (two-bounce scenario)
    auto ant = quadriga_lib::generate_antenna<double>("omni", 1.0);
    double C = 299792458.0;

    // TX at (0,0,0), RX at (100,0,0)
    // FBS at (20,30,0), LBS at (80,30,0)
    arma::mat fbs_pos(3, 1, arma::fill::zeros);
    fbs_pos(0, 0) = 20.0;
    fbs_pos(1, 0) = 30.0;

    arma::mat lbs_pos(3, 1, arma::fill::zeros);
    lbs_pos(0, 0) = 80.0;
    lbs_pos(1, 0) = 30.0;

    double d_tx_fbs = std::sqrt(20.0 * 20.0 + 30.0 * 30.0);
    double d_fbs_lbs = 60.0; // 80 - 20 = 60 along x
    double d_lbs_rx = std::sqrt(20.0 * 20.0 + 30.0 * 30.0);
    double d_shortest = d_tx_fbs + d_fbs_lbs + d_lbs_rx;

    arma::vec path_gain(1, arma::fill::ones);
    arma::vec path_length(1);
    path_length(0) = d_shortest + 10.0; // Longer than shortest

    arma::mat M(8, 1, arma::fill::zeros);
    M(0, 0) = 1.0;
    M(6, 0) = -1.0;

    arma::cube delay, aod, eod, aoa, eoa;
    arma::cx_cube coeff;

    quadriga_lib::get_channels_spherical<double>(
        ant, ant,
        {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
        {100.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
        fbs_pos, lbs_pos, path_gain, path_length, M,
        coeff, delay, 0.0, "absolute", {},
        &aod, &eod, &aoa, &eoa);

    // The NLOS delay follows path_length when it is longer than TX→FBS + FBS→LBS + LBS→RX: the extra
    // length belongs to interactions between FBS and LBS
    CHECK(std::abs(delay.at(0, 0, 0) - path_length(0) / C) < 1.0e-14);

    // AOD should point toward FBS: atan2(30, 20)
    double expected_aod = std::atan2(30.0, 20.0);
    CHECK(std::abs(aod.at(0, 0, 0) - expected_aod) < 1.0e-6);

    // AOA should point from LBS toward RX: atan2(30-0, 80-100) = atan2(30, -20)
    double expected_aoa = std::atan2(30.0, -20.0);
    CHECK(std::abs(aoa.at(0, 0, 0) - expected_aoa) < 1.0e-6);
}

TEST_CASE("Get Channels Spherical - Phase with center frequency")
{
    // Verify that center frequency correctly introduces phase shifts
    auto ant = quadriga_lib::generate_antenna<double>("omni", 1.0);

    double dist = 100.0;
    double C = 299792458.0;
    double fc = 1.0e9; // 1 GHz
    double wavelength = C / fc;

    arma::mat fbs_pos(3, 1, arma::fill::zeros);
    fbs_pos(0, 0) = dist / 2.0;

    arma::vec path_gain(1, arma::fill::ones);
    arma::vec path_length(1);
    path_length(0) = dist;

    arma::mat M(8, 1, arma::fill::zeros);
    M(0, 0) = 1.0;
    M(6, 0) = -1.0;

    arma::cube delay_f;
    arma::cx_cube coeff_f;
    arma::cube delay_0;
    arma::cx_cube coeff_0;

    // With center frequency
    quadriga_lib::get_channels_spherical<double>(
        ant, ant,
        {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
        {dist, 0.0, 0.0}, {0.0, 0.0, 0.0},
        fbs_pos, fbs_pos, path_gain, path_length, M,
        coeff_f, delay_f, fc, "absolute");

    // Without center frequency
    quadriga_lib::get_channels_spherical<double>(
        ant, ant,
        {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
        {dist, 0.0, 0.0}, {0.0, 0.0, 0.0},
        fbs_pos, fbs_pos, path_gain, path_length, M,
        coeff_0, delay_0, 0.0, "absolute");

    // Amplitudes should match
    CHECK(std::abs(std::abs(coeff_f.at(0, 0, 0)) - std::abs(coeff_0.at(0, 0, 0))) < 1.0e-6);

    // Delays should match
    CHECK(std::abs(delay_f.at(0, 0, 0) - delay_0.at(0, 0, 0)) < 1.0e-14);

    // Phase from frequency: wave_number * fmod(distance, wavelength)
    double wave_number = 2.0 * 3.141592653589793 / wavelength;
    double expected_phase = wave_number * std::fmod(dist, wavelength);
    double actual_phase = -std::arg(coeff_f.at(0, 0, 0));

    // Phases should match (mod 2pi)
    double phase_diff = actual_phase - expected_phase;
    double twopi = 2.0 * 3.141592653589793;
    phase_diff = std::fmod(phase_diff + twopi, twopi);
    if (phase_diff > 3.141592653589793)
        phase_diff -= twopi;
    CHECK(std::abs(phase_diff) < 1.0e-6);
}

TEST_CASE("Get Channels Spherical - Output size with MIMO and multiple paths")
{
    // Verify output cube dimensions for 2x3 MIMO with 4 paths
    auto tx = quadriga_lib::generate_antenna<double>("omni", 1.0);
    quadriga_lib::copy_element(tx, 0, {1});
    quadriga_lib::copy_element(tx, 0, {2});
    tx.element_pos(1, 0) = 0.5;
    tx.element_pos(1, 1) = 0.0;
    tx.element_pos(1, 2) = -0.5;

    auto rx = quadriga_lib::generate_antenna<double>("omni", 1.0);
    quadriga_lib::copy_element(rx, 0, {1});
    rx.element_pos(1, 0) = 0.5;
    rx.element_pos(1, 1) = -0.5;

    arma::uword n_path = 4;
    arma::mat fbs_pos(3, n_path, arma::fill::zeros);
    fbs_pos(0, 0) = 50.0;
    fbs_pos(0, 1) = 40.0; fbs_pos(1, 1) = 20.0;
    fbs_pos(0, 2) = 60.0; fbs_pos(2, 2) = 15.0;
    fbs_pos(0, 3) = 30.0; fbs_pos(1, 3) = -10.0;

    arma::vec path_gain(n_path, arma::fill::ones);
    arma::vec path_length(n_path, arma::fill::zeros);

    arma::mat M(8, n_path, arma::fill::zeros);
    for (arma::uword p = 0; p < n_path; ++p)
    {
        M(0, p) = 1.0;
        M(6, p) = -1.0;
    }

    arma::cube delay, aod, eod, aoa, eoa;
    arma::cx_cube coeff;

    // Without fake LOS
    quadriga_lib::get_channels_spherical<double>(
        tx, rx,
        {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
        {100.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
        fbs_pos, fbs_pos, path_gain, path_length, M,
        coeff, delay, 0.0, "absolute", {},
        &aod, &eod, &aoa, &eoa);

    // n_rx=2, n_tx=3, n_path=4
    REQUIRE(coeff.n_rows == 2);
    REQUIRE(coeff.n_cols == 3);
    REQUIRE(coeff.n_slices == n_path);
    REQUIRE(delay.n_rows == 2);
    REQUIRE(delay.n_cols == 3);
    REQUIRE(delay.n_slices == n_path);
    REQUIRE(aod.n_rows == 2);
    REQUIRE(aod.n_cols == 3);
    REQUIRE(aod.n_slices == n_path);
    REQUIRE(eod.n_rows == 2);
    REQUIRE(eod.n_cols == 3);
    REQUIRE(eod.n_slices == n_path);
    REQUIRE(aoa.n_rows == 2);
    REQUIRE(aoa.n_cols == 3);
    REQUIRE(aoa.n_slices == n_path);
    REQUIRE(eoa.n_rows == 2);
    REQUIRE(eoa.n_cols == 3);
    REQUIRE(eoa.n_slices == n_path);

    // With fake LOS
    quadriga_lib::get_channels_spherical<double>(
        tx, rx,
        {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
        {100.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
        fbs_pos, fbs_pos, path_gain, path_length, M,
        coeff, delay, 0.0, {"absolute", "losfirst"}, {},
        &aod, &eod, &aoa, &eoa);

    // n_path + 1 slices with fake LOS
    REQUIRE(coeff.n_slices == n_path + 1);
    REQUIRE(delay.n_slices == n_path + 1);
    REQUIRE(aod.n_slices == n_path + 1);
}

TEST_CASE("Get Channels Spherical - Physical consistency: delays positive and monotonic ordering")
{
    auto ant = quadriga_lib::generate_antenna<double>("omni", 1.0);

    arma::mat fbs_pos(3, 3, arma::fill::zeros);
    fbs_pos(0, 0) = 50.0;
    fbs_pos(0, 1) = 50.0; fbs_pos(1, 1) = 30.0;
    fbs_pos(0, 2) = 50.0; fbs_pos(2, 2) = 40.0;

    arma::vec path_gain(3, arma::fill::ones);
    arma::vec path_length(3, arma::fill::zeros);

    arma::mat M(8, 3, arma::fill::zeros);
    for (arma::uword p = 0; p < 3; ++p)
    {
        M(0, p) = 1.0;
        M(6, p) = -1.0;
    }

    arma::cube delay;
    arma::cx_cube coeff;

    // Absolute delays
    quadriga_lib::get_channels_spherical<double>(
        ant, ant,
        {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
        {100.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
        fbs_pos, fbs_pos, path_gain, path_length, M,
        coeff, delay, 0.0, "absolute");

    // All delays must be positive
    for (arma::uword s = 0; s < delay.n_slices; ++s)
        CHECK(delay.at(0, 0, s) > 0.0);

    // LOS path should have shortest delay
    CHECK(delay.at(0, 0, 0) <= delay.at(0, 0, 1));
    CHECK(delay.at(0, 0, 0) <= delay.at(0, 0, 2));
}

TEST_CASE("Get Channels Spherical - TX/RX at same height, path along y-axis")
{
    // TX and RX separated along y-axis only
    auto ant = quadriga_lib::generate_antenna<double>("omni", 1.0);
    double pi = 3.141592653589793;

    double dist = 80.0;

    arma::mat fbs_pos(3, 1, arma::fill::zeros);
    fbs_pos(1, 0) = dist / 2.0; // midpoint along y

    arma::vec path_gain(1, arma::fill::ones);
    arma::vec path_length(1);
    path_length(0) = dist;

    arma::mat M(8, 1, arma::fill::zeros);
    M(0, 0) = 1.0;
    M(6, 0) = -1.0;

    arma::cube delay, aod, eod, aoa, eoa;
    arma::cx_cube coeff;

    quadriga_lib::get_channels_spherical<double>(
        ant, ant,
        {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
        {0.0, dist, 0.0}, {0.0, 0.0, 0.0},
        fbs_pos, fbs_pos, path_gain, path_length, M,
        coeff, delay, 0.0, "absolute", {},
        &aod, &eod, &aoa, &eoa);

    // AOD should be 90 degrees (pi/2) — pointing along +y
    CHECK(std::abs(aod.at(0, 0, 0) - pi / 2.0) < 1.0e-6);

    // AOA should be -90 degrees (-pi/2) — coming from -y direction
    CHECK(std::abs(aoa.at(0, 0, 0) + pi / 2.0) < 1.0e-6);

    // Elevation should be 0
    CHECK(std::abs(eod.at(0, 0, 0)) < 1.0e-6);
    CHECK(std::abs(eoa.at(0, 0, 0)) < 1.0e-6);
}

TEST_CASE("Get Channels Spherical - Asymmetric TX/RX antennas")
{
    // TX has 2 elements, RX has 1 element → output should be [1, 2, n_path]
    auto tx = quadriga_lib::generate_antenna<double>("omni", 1.0);
    quadriga_lib::copy_element(tx, 0, {1});
    tx.element_pos(1, 0) = 0.5;
    tx.element_pos(1, 1) = -0.5;

    auto rx = quadriga_lib::generate_antenna<double>("omni", 1.0);

    arma::mat fbs_pos(3, 1, arma::fill::zeros);
    fbs_pos(0, 0) = 50.0;

    arma::vec path_gain(1, arma::fill::ones);
    arma::vec path_length(1, arma::fill::zeros);

    arma::mat M(8, 1, arma::fill::zeros);
    M(0, 0) = 1.0;
    M(6, 0) = -1.0;

    arma::cube delay;
    arma::cx_cube coeff;

    quadriga_lib::get_channels_spherical<double>(
        tx, rx,
        {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
        {100.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
        fbs_pos, fbs_pos, path_gain, path_length, M,
        coeff, delay, 0.0, "absolute");

    REQUIRE(coeff.n_rows == 1);
    REQUIRE(coeff.n_cols == 2);
    REQUIRE(coeff.n_slices == 1);
    REQUIRE(delay.n_rows == 1);
    REQUIRE(delay.n_cols == 2);
    REQUIRE(delay.n_slices == 1);
}

TEST_CASE("Get Channels Spherical - Offset TX/RX positions")
{
    // TX and RX not at origin, verify position handling
    auto ant = quadriga_lib::generate_antenna<double>("omni", 1.0);
    double C = 299792458.0;

    double Tx = 10.0, Ty = 20.0, Tz = 5.0;
    double Rx = 110.0, Ry = 20.0, Rz = 5.0;
    double dist = 100.0; // Along x-axis

    arma::mat fbs_pos(3, 1, arma::fill::zeros);
    fbs_pos(0, 0) = (Tx + Rx) / 2.0; // midpoint
    fbs_pos(1, 0) = Ty;
    fbs_pos(2, 0) = Tz;

    arma::vec path_gain(1, arma::fill::ones);
    arma::vec path_length(1);
    path_length(0) = dist;

    arma::mat M(8, 1, arma::fill::zeros);
    M(0, 0) = 1.0;
    M(6, 0) = -1.0;

    arma::cube delay, aod, eod, aoa, eoa;
    arma::cx_cube coeff;

    quadriga_lib::get_channels_spherical<double>(
        ant, ant,
        {Tx, Ty, Tz}, {0.0, 0.0, 0.0},
        {Rx, Ry, Rz}, {0.0, 0.0, 0.0},
        fbs_pos, fbs_pos, path_gain, path_length, M,
        coeff, delay, 0.0, "absolute", {},
        &aod, &eod, &aoa, &eoa);

    // Delay should be dist / C
    CHECK(std::abs(delay.at(0, 0, 0) - dist / C) < 1.0e-14);

    // AOD should be 0 (RX is along +x from TX)
    CHECK(std::abs(aod.at(0, 0, 0) - 0.0) < 1.0e-6);

    // EOD should be 0 (same height)
    CHECK(std::abs(eod.at(0, 0, 0) - 0.0) < 1.0e-6);
}

TEST_CASE("Get Channels Spherical - Cross-polarization transfer via M matrix")
{
    // Test that VH and HV entries in M produce cross-polarization coupling.
    // The xpol antenna has e_phi = 0 at azimuth 0 and pi (boresight/back).
    // We must use an off-axis scatterer so the H-pol (phi) response is non-zero.
    auto probe = quadriga_lib::generate_antenna<double>("xpol", 1.0);

    // Scatterer at (50, 50, 0): AOD = 45 deg, AOA = 135 deg → non-zero e_phi
    arma::mat fbs_pos(3, 1, arma::fill::zeros);
    fbs_pos(0, 0) = 50.0;
    fbs_pos(1, 0) = 50.0;

    arma::vec path_gain(1, arma::fill::ones);
    arma::vec path_length(1, arma::fill::zeros);

    // Case 1: Pure VH cross-polarization only
    arma::mat M_vh(8, 1, arma::fill::zeros);
    M_vh(2, 0) = 1.0; // Re(VH)

    arma::cube delay_vh;
    arma::cx_cube coeff_vh;

    quadriga_lib::get_channels_spherical<double>(
        probe, probe,
        {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
        {100.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
        fbs_pos, fbs_pos, path_gain, path_length, M_vh,
        coeff_vh, delay_vh, 0.0, "absolute");

    REQUIRE(coeff_vh.n_rows == 2);
    REQUIRE(coeff_vh.n_cols == 2);

    // Case 2: Pure VV (no cross-pol)
    arma::mat M_vv(8, 1, arma::fill::zeros);
    M_vv(0, 0) = 1.0; // Re(VV) only

    arma::cube delay_vv;
    arma::cx_cube coeff_vv;

    quadriga_lib::get_channels_spherical<double>(
        probe, probe,
        {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
        {100.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
        fbs_pos, fbs_pos, path_gain, path_length, M_vv,
        coeff_vv, delay_vv, 0.0, "absolute");

    // Compute total power across all MIMO links for each case
    double total_power_vh = arma::accu(arma::square(arma::abs(coeff_vh)));
    double total_power_vv = arma::accu(arma::square(arma::abs(coeff_vv)));

    // Both M configurations should produce non-zero total power
    CHECK(total_power_vh > 1.0e-6);
    CHECK(total_power_vv > 1.0e-6);

    // VV and VH should produce different channel matrices (different polarization coupling)
    CHECK(arma::accu(arma::abs(coeff_vh - coeff_vv)) > 1.0e-6);

    // Case 3: All-zero M should produce zero output
    arma::mat M_zero(8, 1, arma::fill::zeros);
    arma::cube delay_z;
    arma::cx_cube coeff_z;

    quadriga_lib::get_channels_spherical<double>(
        probe, probe,
        {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
        {100.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
        fbs_pos, fbs_pos, path_gain, path_length, M_zero,
        coeff_z, delay_z, 0.0, "absolute");

    CHECK(arma::accu(arma::square(arma::abs(coeff_z))) < 1.0e-14);
}

TEST_CASE("Get Channels Spherical - Large number of paths")
{
    // Stress test with many paths to verify no crashes or memory issues
    auto ant = quadriga_lib::generate_antenna<double>("omni", 1.0);

    arma::uword n_path = 100;
    arma::mat fbs_pos(3, n_path, arma::fill::zeros);
    for (arma::uword p = 0; p < n_path; ++p)
    {
        double angle = 2.0 * 3.141592653589793 * (double)p / (double)n_path;
        fbs_pos(0, p) = 50.0 + 30.0 * std::cos(angle);
        fbs_pos(1, p) = 30.0 * std::sin(angle);
    }

    arma::vec path_gain(n_path);
    arma::vec path_length(n_path, arma::fill::zeros);
    for (arma::uword p = 0; p < n_path; ++p)
        path_gain(p) = 1.0 / (double)(p + 1);

    arma::mat M(8, n_path, arma::fill::zeros);
    for (arma::uword p = 0; p < n_path; ++p)
    {
        M(0, p) = 1.0;
        M(6, p) = -1.0;
    }

    arma::cube delay;
    arma::cx_cube coeff;

    CHECK_NOTHROW(
        quadriga_lib::get_channels_spherical<double>(
            ant, ant,
            {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
            {100.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
            fbs_pos, fbs_pos, path_gain, path_length, M,
            coeff, delay, 1.0e9, "absolute"));

    REQUIRE(coeff.n_slices == n_path);
    REQUIRE(delay.n_slices == n_path);

    // All delays should be positive
    for (arma::uword p = 0; p < n_path; ++p)
        CHECK(delay.at(0, 0, p) > 0.0);
}

TEST_CASE("Get Channels Spherical - Fake LOS swaps true LOS to first slice")
{
    // When the true LOS path is not path 0, losfirst should
    // ensure the real LOS coefficients end up in slice 0
    auto ant = quadriga_lib::generate_antenna<float>("omni", 1.0);

    // Path 0: NLOS (off-axis scatterer)
    // Path 1: true LOS (fbs = lbs at midpoint, path_length ≈ distance)
    arma::fmat fbs_pos(3, 2, arma::fill::zeros);
    fbs_pos(0, 0) = 30.0; fbs_pos(1, 0) = 25.0; // NLOS
    fbs_pos(0, 1) = 50.0;                         // LOS midpoint

    arma::fvec path_gain(2), path_length(2);
    path_gain(0) = 0.5f;
    path_gain(1) = 1.0f;
    path_length(0) = 0.0f;
    path_length(1) = 100.0f;

    arma::fmat M(8, 2, arma::fill::zeros);
    M(0, 0) = 1.0f; M(6, 0) = -1.0f;
    M(0, 1) = 1.0f; M(6, 1) = -1.0f;

    arma::fcube delay;
    arma::cx_fcube coeff;

    quadriga_lib::get_channels_spherical<float>(
        ant, ant,
        {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f},
        {100.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f},
        fbs_pos, fbs_pos, path_gain, path_length, M,
        coeff, delay, 0.0f, {"absolute", "losfirst"});

    // 3 slices: fake LOS (0) + 2 real paths
    REQUIRE(coeff.n_slices == 3);

    // Slice 0 should contain the true LOS path coefficients (swapped to front)
    // The LOS path had path_gain=1.0, so its amplitude should be 1.0
    CHECK(std::abs(std::abs(coeff.at(0, 0, 0)) - 1.0f) < 1.0e-4f);

    // The original slot of the LOS path should now have zero coefficients
    // (output slot 2: input path 1 behind the fake LOS slot)
    CHECK(std::abs(coeff.at(0, 0, 2)) < 1.0e-6f);
}

TEST_CASE("Get Channels Spherical - NLOS delay and phase follow path_length")
{
    // TX (0,0,0), RX (100,0,0); 3-bounce path via (30,40,0), (50,60,0), (70,40,0) as coord2path / qrt_file_read
    // return it: FBS = first, LBS = last interaction, path_length = full length 50 + 2 * 28.284 + 50 = 156.5685 m.
    // The geometric TX-FBS-LBS-RX polyline is only 140 m.
    const double C = 299792458.0, fc = 3.0e9, k = 2.0 * arma::datum::pi * fc / C;
    auto ant = quadriga_lib::generate_antenna<double>("omni", 10.0);

    arma::u32_vec n_interact = {3};
    arma::mat coord = {{30.0, 50.0, 70.0}, {40.0, 60.0, 40.0}, {0.0, 0.0, 0.0}};
    arma::vec len;
    arma::mat fbs, lbs;
    quadriga_lib::coord2path<double>({0, 0, 0}, {100, 0, 0}, n_interact, coord, {}, &len, &fbs, &lbs);
    const double L_true = 100.0 + 40.0 * std::sqrt(2.0);
    REQUIRE(std::abs(len(0) - L_true) < 1e-9);

    arma::vec gain = {1.0};
    arma::mat M = arma::vec({1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0});
    arma::cube dl;
    arma::cx_cube cc;

    // path_length longer than the polyline: delay and phase follow path_length
    for (double L : {L_true, 300.0})
    {
        arma::vec pl = {L};
        quadriga_lib::get_channels_spherical<double>(ant, ant, {0, 0, 0}, {0, 0, 0}, {100, 0, 0}, {0, 0, 0},
                                                     fbs, lbs, gain, pl, M, cc, dl, fc, "absolute");
        CHECK(std::abs(dl(0) * C - L) < 1e-6);
        CHECK(std::abs(cc(0) - std::polar(1.0, -k * L)) < 1e-6);

        // Relative delays subtract the TX-RX distance (100 m)
        quadriga_lib::get_channels_spherical<double>(ant, ant, {0, 0, 0}, {0, 0, 0}, {100, 0, 0}, {0, 0, 0},
                                                     fbs, lbs, gain, pl, M, cc, dl, fc, {});
        CHECK(std::abs(dl(0) * C - (L - 100.0)) < 1e-6);
    }

    // path_length shorter than the polyline (or 0): the polyline length is used
    for (double L : {0.0, 120.0, 140.0})
    {
        arma::vec pl = {L};
        quadriga_lib::get_channels_spherical<double>(ant, ant, {0, 0, 0}, {0, 0, 0}, {100, 0, 0}, {0, 0, 0},
                                                     fbs, lbs, gain, pl, M, cc, dl, fc, "absolute");
        CHECK(std::abs(dl(0) * C - 140.0) < 1e-6);
        CHECK(std::abs(cc(0) - std::polar(1.0, -k * 140.0)) < 1e-6);
    }

    // MIMO: the per-element spherical offsets of the polyline are kept, the phase-centre length is path_length
    auto tx = quadriga_lib::generate_antenna<double>("omni", 10.0);
    quadriga_lib::copy_element(tx, 0, {1});
    tx.element_pos.zeros(3, 2);
    tx.element_pos(1, 0) = -0.3, tx.element_pos(1, 1) = 0.3, tx.element_pos(2, 1) = 0.1;
    auto rx = quadriga_lib::generate_antenna<double>("omni", 10.0);
    quadriga_lib::copy_element(rx, 0, {1});
    quadriga_lib::copy_element(rx, 0, {2});
    rx.element_pos.zeros(3, 3);
    rx.element_pos(0, 0) = 0.2, rx.element_pos(1, 1) = 0.25, rx.element_pos(2, 2) = -0.15;
    tx.port_weights.eye(2, 2);
    rx.port_weights.eye(3, 3);

    arma::vec pl = {L_true};
    quadriga_lib::get_channels_spherical<double>(tx, rx, {0, 0, 0}, {0, 0, 0}, {100, 0, 0}, {0, 0, 0},
                                                 fbs, lbs, gain, pl, M, cc, dl, fc, "absolute");
    REQUIRE(dl.n_rows == 3);
    REQUIRE(dl.n_cols == 2);
    const arma::vec F = fbs.col(0), B = lbs.col(0), T0 = {0.0, 0.0, 0.0}, R0 = {100.0, 0.0, 0.0};
    for (arma::uword t = 0; t < 2; ++t)
        for (arma::uword r = 0; r < 3; ++r)
        {
            arma::vec Tt = T0 + tx.element_pos.col(t), Rr = R0 + rx.element_pos.col(r);
            double expected = L_true + (arma::norm(F - Tt) - arma::norm(F - T0)) + (arma::norm(B - Rr) - arma::norm(B - R0));
            CHECK(std::abs(dl(r, t, 0) * C - expected) < 1e-6);
            CHECK(std::abs(cc(r, t, 0) - std::polar(1.0, -k * expected)) < 1e-6);
        }
}

TEST_CASE("Get Channels Spherical - losfirst layout")
{
    // losfirst always adds one output path; slot 0 holds the LOS path (zero power if none was found);
    // if a LOS path was present, its original slot holds a zero-power path.
    const double C = 299792458.0;
    auto omni = quadriga_lib::generate_antenna<double>("omni", 10.0);
    arma::mat F(3, 3); // TX (0,0,0), RX (50,0,0)
    F.col(0) = arma::vec({20, 20, 0}), F.col(2) = arma::vec({30, -25, 0});
    arma::vec G = {0.5, 1.0, 0.25};
    arma::mat M(8, 3, arma::fill::zeros);
    M.row(0).fill(1.0), M.row(6).fill(-1.0);
    arma::cube dl;
    arma::cx_cube cc;

    // Case 1: LOS path at input index 1 (FBS on the TX-RX line, path_length = 50)
    F.col(1) = arma::vec({25, 0, 0});
    arma::vec PL = {0.0, 50.0, 0.0};
    quadriga_lib::get_channels_spherical<double>(omni, omni, {0, 0, 0}, {0, 0, 0}, {50, 0, 0}, {0, 0, 0}, F, F, G, PL, M,
                                                 cc, dl, 1e9, {"absolute", "losfirst"});
    REQUIRE(cc.n_slices == 4);
    arma::vec p = arma::vectorise(arma::square(arma::abs(cc)));
    CHECK(std::abs(p(0) - 1.0) < 1e-6);  // LOS moved to slot 0
    CHECK(std::abs(p(1) - 0.5) < 1e-6);  // input path 0
    CHECK(p(2) == 0.0);                  // original slot of the LOS path: zero power
    CHECK(std::abs(p(3) - 0.25) < 1e-6); // input path 2
    CHECK(std::abs(dl(0) * C - 50.0) < 1e-6);
    CHECK(std::abs(dl(2) * C - 50.0) < 1e-6);

    // Case 2: no LOS path (input path 1 is NLOS)
    F.col(1) = arma::vec({25, 10, 0});
    quadriga_lib::get_channels_spherical<double>(omni, omni, {0, 0, 0}, {0, 0, 0}, {50, 0, 0}, {0, 0, 0}, F, F, G, PL, M,
                                                 cc, dl, 1e9, {"absolute", "losfirst"});
    REQUIRE(cc.n_slices == 4);
    p = arma::vectorise(arma::square(arma::abs(cc)));
    CHECK(p(0) == 0.0); // zero-power LOS path
    CHECK(std::abs(p(1) - 0.5) < 1e-6);
    CHECK(std::abs(p(2) - 1.0) < 1e-6);
    CHECK(std::abs(p(3) - 0.25) < 1e-6);
    CHECK(std::abs(dl(0) * C - 50.0) < 1e-6);
}

TEST_CASE("Get Channels Spherical - Rows of M follow the Jones convention rx by tx")
{
    // M is the 2x2 Jones matrix (rows = RX polarisation V/H, columns = TX polarisation V/H), column-major,
    // Re/Im interleaved: rows 0-1 = (V rx, V tx), 2-3 = (H rx, V tx), 4-5 = (V rx, H tx), 6-7 = (H rx, H tx)
    auto v = quadriga_lib::generate_antenna<double>("omni", 10.0); // V-pol
    auto h = v;                                                  // H-pol
    std::swap(h.e_theta, h.e_phi);
    arma::mat F = arma::vec({50.0, 20.0, 0.0});
    arma::vec g = {1.0}, L = {0.0};

    auto amp = [&](const quadriga_lib::arrayant<double> &tx, const quadriga_lib::arrayant<double> &rx, int row)
    {
        arma::mat M(8, 1, arma::fill::zeros);
        M(row) = 1.0;
        arma::cube dl;
        arma::cx_cube cc;
        quadriga_lib::get_channels_spherical<double>(tx, rx, {0, 0, 0}, {0, 0, 0}, {100, 0, 0}, {0, 0, 0}, F, F, g, L, M,
                                                     cc, dl, 0.0);
        return std::abs(cc(0));
    };

    // Only the row of the matching (rx, tx) pair couples
    for (int row : {0, 2, 4, 6})
    {
        CHECK(std::abs(amp(v, v, row) - (row == 0 ? 1.0 : 0.0)) < 1e-12);
        CHECK(std::abs(amp(v, h, row) - (row == 2 ? 1.0 : 0.0)) < 1e-12); // TX V, RX H
        CHECK(std::abs(amp(h, v, row) - (row == 4 ? 1.0 : 0.0)) < 1e-12); // TX H, RX V
        CHECK(std::abs(amp(h, h, row) - (row == 6 ? 1.0 : 0.0)) < 1e-12);
    }
}

TEST_CASE("Get Channels Spherical - AVX2 interpolation of a low-amplitude pattern")
{
    if (!quadriga_lib::quadriga_lib_has_AVX2()) // use_kernel = 2 needs the AVX2 kernel
        return;

    // The AVX2 antenna interpolation must not set the result to zero where all corner amplitudes are small
    // (here 1e-9 times a directional pattern); it must agree with the generic interpolation.
    auto tx = quadriga_lib::generate_antenna<double>("custom", 5.0, NAN, {90.0, 90.0});
    const double s = 1e-9, ph = 0.7;
    tx.e_theta *= std::complex<double>(s * std::cos(ph), s * std::sin(ph));
    auto rx = quadriga_lib::generate_antenna<double>("omni", 1.0);

    arma::arma_rng::set_seed(5);
    const arma::uword n_path = 21;
    arma::mat fbs = arma::randu<arma::mat>(3, n_path) * 100.0 - 50.0;
    fbs.row(2) = arma::randu<arma::rowvec>(n_path) * 20.0 - 5.0;
    arma::vec gain(n_path, arma::fill::ones), len(n_path, arma::fill::zeros);
    arma::mat M(8, n_path, arma::fill::zeros);
    M.row(0).fill(1.0), M.row(6).fill(-1.0);

    arma::cube dl_g, dl_v;
    arma::cx_cube cc_v;
    arma::cx_cube cc_g;
    quadriga_lib::get_channels_spherical<double>(tx, rx, {0.0, 0.0, 10.0}, {0.0, 0.0, 0.0}, {30.0, 5.0, 1.5}, {0.0, 0.0, 0.0},
                                                 fbs, fbs, gain, len, M, cc_g, dl_g, 3.5e9, "absolute", {},
                                                 nullptr, nullptr, nullptr, nullptr, 1);
    quadriga_lib::get_channels_spherical<double>(tx, rx, {0.0, 0.0, 10.0}, {0.0, 0.0, 0.0}, {30.0, 5.0, 1.5}, {0.0, 0.0, 0.0},
                                                 fbs, fbs, gain, len, M, cc_v, dl_v, 3.5e9, "absolute", {},
                                                 nullptr, nullptr, nullptr, nullptr, 2);

    const double amax = arma::abs(cc_g).max();
    REQUIRE(amax > 1e-12);
    REQUIRE(amax < 1e-7);
    CHECK(arma::abs(cc_g - cc_v).max() / amax < 1e-4);
}

// AVX2 against the generic kernel with per-element angles (spherical waves), all eight polarization terms (random
// complex polmat) and complex patterns at both ends (V and H non-zero): 4 links (one partial block) and 18 links (full
// blocks and a tail). The last block must not load angles past the end of the matrices (heap over-read, visible only
// in the ASan suite).
template <typename dtype>
static void get_channels_spherical_avx2_tail_check()
{
    auto rx = quadriga_lib::generate_antenna<dtype>("xpol", 10.0);
    rx.e_theta *= std::complex<dtype>(dtype(0.6), dtype(0.8)), rx.e_phi *= std::complex<dtype>(dtype(-0.28), dtype(0.96));
    auto tx_xpol = quadriga_lib::generate_antenna<dtype>("xpol", 10.0);
    tx_xpol.e_phi *= std::complex<dtype>(dtype(0.0), dtype(1.0));
    auto tx_array = quadriga_lib::generate_antenna<dtype>("3gpp", 10.0, 3.0e9, {}, {3, 3}); // 9 elements
    arma::arma_rng::set_seed(17);
    const arma::uword n_path = 100;
    arma::Mat<dtype> fbs = arma::randu<arma::Mat<dtype>>(3, n_path);
    fbs.row(0) += dtype(5.0);
    arma::Col<dtype> gain(n_path, arma::fill::ones), len(n_path);
    for (arma::uword p = 0; p < n_path; ++p)
    {
        const dtype x = fbs(0, p), y = fbs(1, p), z = fbs(2, p); // no arma::norm: the test binary links without BLAS
        len(p) = std::sqrt(x * x + y * y + z * z) + std::sqrt((x - dtype(10)) * (x - dtype(10)) + y * y + z * z) + dtype(0.1);
    }
    const arma::Mat<dtype> M = arma::randn<arma::Mat<dtype>>(8, n_path);

    for (const auto *tx : {&tx_xpol, &tx_array})
    {
        arma::Cube<dtype> dl_g, dl_v;
        arma::Cube<std::complex<dtype>> cc_g, cc_v;
        quadriga_lib::get_channels_spherical<dtype>(*tx, rx, {0, 0, 0}, {0, 0, 0}, {10, 0, 0}, {0, 0, 0},
                                                    fbs, fbs, gain, len, M, cc_g, dl_g, dtype(3e9),
                                                    {}, {}, nullptr, nullptr, nullptr, nullptr, 1);
        quadriga_lib::get_channels_spherical<dtype>(*tx, rx, {0, 0, 0}, {0, 0, 0}, {10, 0, 0}, {0, 0, 0},
                                                    fbs, fbs, gain, len, M, cc_v, dl_v, dtype(3e9),
                                                    {}, {}, nullptr, nullptr, nullptr, nullptr, 2);
        REQUIRE(cc_v.n_elem == cc_g.n_elem);
        REQUIRE(cc_v.n_slices == n_path);
        const dtype amax = arma::abs(cc_g).max();
        REQUIRE(amax > dtype(0));
        CHECK(arma::abs(cc_g - cc_v).max() / amax < dtype(1e-4));
    }
}

TEST_CASE("Get Channels Spherical - AVX2 against generic, full polmat and complex patterns, n_links not a multiple of 8")
{
    if (!quadriga_lib::quadriga_lib_has_AVX2()) // use_kernel = 2 needs the AVX2 kernel
        return;
    get_channels_spherical_avx2_tail_check<float>();
    get_channels_spherical_avx2_tail_check<double>();
}

// Receiver directly above the transmitter: the path leaves and arrives along the zenith and the nadir, the poles of
// both antenna frames. Cross-polarized isotropic radiators at both ends and a polarization-preserving path give a total
// power of 2 (V to V and H to H, 1 each), with the AVX2 kernel as with the generic one.
template <typename dtype>
static void get_channels_spherical_vertical_link_check()
{
    const auto ant = quadriga_lib::generate_antenna<dtype>("xpol", 10.0);
    arma::Mat<dtype> fbs(3, 1, arma::fill::zeros);
    fbs(2) = dtype(5.0);
    const arma::Col<dtype> gain(1, arma::fill::ones), len(1, arma::fill::zeros);
    arma::Mat<dtype> M(8, 1, arma::fill::zeros);
    M(0) = dtype(1.0), M(6) = dtype(1.0);

    arma::Cube<dtype> dl_g, dl_v;
    arma::Cube<std::complex<dtype>> cc_v;
    arma::Cube<std::complex<dtype>> cc_g;
    quadriga_lib::get_channels_spherical<dtype>(ant, ant, {0, 0, 0}, {0, 0, 0}, {0, 0, 10}, {0, 0, 0}, fbs, fbs, gain, len, M,
                                                cc_g, dl_g, dtype(0), {}, {}, nullptr, nullptr, nullptr, nullptr, 1);
    quadriga_lib::get_channels_spherical<dtype>(ant, ant, {0, 0, 0}, {0, 0, 0}, {0, 0, 10}, {0, 0, 0}, fbs, fbs, gain, len, M,
                                                cc_v, dl_v, dtype(0), {}, {}, nullptr, nullptr, nullptr, nullptr, 2);
    REQUIRE(cc_v.n_elem == cc_g.n_elem);
    CHECK(std::abs(arma::accu(arma::square(arma::abs(cc_g))) - dtype(2)) < dtype(1e-5));
    CHECK(std::abs(arma::accu(arma::square(arma::abs(cc_v))) - dtype(2)) < dtype(1e-5));
    CHECK(arma::abs(cc_g - cc_v).max() < dtype(1e-5));
}

TEST_CASE("Get Channels Spherical - AVX2 with the receiver directly above the transmitter")
{
    if (!quadriga_lib::quadriga_lib_has_AVX2()) // use_kernel = 2 needs the AVX2 kernel
        return;
    get_channels_spherical_vertical_link_check<float>();
    get_channels_spherical_vertical_link_check<double>();
}

// use_kernel = 0 runs AVX2 (interpolation and coefficients) where available, else GENERIC
template <typename dtype>
static void get_channels_spherical_auto_kernel_check()
{
    const int expected = quadriga_lib::quadriga_lib_has_AVX2() ? 2 : 1;
    const auto tx = quadriga_lib::generate_antenna<dtype>("3GPP", 1.0, 3.5e9, {}, {2, 2});
    const auto rx = quadriga_lib::generate_antenna<dtype>("xpol", 10.0);
    arma::Mat<dtype> fbs = {{10, -20, 30}, {15, 25, -5}, {2, 8, 1}};
    const arma::Col<dtype> gain = {1.0, 0.5, 0.25}, len(3, arma::fill::zeros);
    arma::Mat<dtype> M(8, 3, arma::fill::zeros);
    M.row(0).ones(), M.row(6).fill(dtype(-1.0));

    arma::Cube<std::complex<dtype>> c0, c1;
    arma::Cube<dtype> d0, d1;
    quadriga_lib::get_channels_spherical<dtype>(tx, rx, {0, 0, 25}, {0, 0, 0}, {30, 20, 1.5}, {0, 0, 0}, fbs, fbs, gain, len, M,
                                                c0, d0, 3.5e9, {}, {}, nullptr, nullptr, nullptr, nullptr, 0);
    quadriga_lib::get_channels_spherical<dtype>(tx, rx, {0, 0, 25}, {0, 0, 0}, {30, 20, 1.5}, {0, 0, 0}, fbs, fbs, gain, len, M,
                                                c1, d1, 3.5e9, {}, {}, nullptr, nullptr, nullptr, nullptr, expected);
    REQUIRE(c0.n_elem == c1.n_elem);
    CHECK(arma::abs(c0 - c1).max() == dtype(0));
}

TEST_CASE("Get Channels Spherical - auto runs AVX2 where available, else GENERIC")
{
    get_channels_spherical_auto_kernel_check<float>();
    get_channels_spherical_auto_kernel_check<double>();
}

TEST_CASE("Get Channels Spherical - 0 paths with losfirst")
{
    // The output holds exactly the zero-power LOS path; its delays and angles per antenna pair equal those of a real
    // LOS path with the same geometry (which is moved to slot 0); without losfirst, the outputs are empty
    const double C = 299792458.0;
    auto tx = quadriga_lib::generate_antenna<double>("omni", 10.0);
    quadriga_lib::copy_element(tx, 0, {1});
    tx.element_pos = {{0.3, -0.2}, {0.1, 0.4}, {0.0, 0.2}};
    auto rx = tx;
    rx.port_weights = arma::cx_mat(arma::vec({1.0, 0.5}), arma::vec({0.0, 0.2})); // 2 elements, 1 port

    const double Tx = 1, Ty = 2, Tz = 3, Rx = 11, Ry = -3, Rz = 5;
    const double dx = Rx - Tx, dy = Ry - Ty, dz = Rz - Tz, dist = std::sqrt(dx * dx + dy * dy + dz * dz);
    arma::mat f0(3, 0), M0(8, 0), fL = {0.5 * (Tx + Rx), 0.5 * (Ty + Ry), 0.5 * (Tz + Rz)};
    fL = fL.t();
    arma::mat M = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0};
    M = M.t();
    arma::vec e, gain = {1.0}, len = {dist};

    for (bool abs_delays : {true, false})
    {
        arma::cube dl, ad, ed, aa, ea, dlL, adL, edL, aaL, eaL;
        arma::cx_cube ccL;
        arma::cx_cube cc;
        quadriga_lib::get_channels_spherical<double>(tx, rx, {Tx, Ty, Tz}, {0, 0, 0.3}, {Rx, Ry, Rz}, {0, 0, -0.2},
                                                     f0, f0, e, e, M0, cc, dl, 3e9, qdt_flags({{"absolute", abs_delays}, {"losfirst", true}}), {},
                                                     &ad, &ed, &aa, &ea);
        quadriga_lib::get_channels_spherical<double>(tx, rx, {Tx, Ty, Tz}, {0, 0, 0.3}, {Rx, Ry, Rz}, {0, 0, -0.2},
                                                     fL, fL, gain, len, M, ccL, dlL, 3e9, qdt_flags({{"absolute", abs_delays}, {"losfirst", true}}), {},
                                                     &adL, &edL, &aaL, &eaL);
        REQUIRE(cc.n_rows == 1);
        REQUIRE(cc.n_cols == 2);
        REQUIRE(cc.n_slices == 1);
        REQUIRE(ea.n_slices == 1);
        CHECK(arma::abs(cc).max() == 0.0);
        CHECK(arma::approx_equal(dl.slice(0), dlL.slice(0), "absdiff", 1e-18));
        CHECK(arma::approx_equal(ad.slice(0), adL.slice(0), "absdiff", 1e-14));
        CHECK(arma::approx_equal(ed.slice(0), edL.slice(0), "absdiff", 1e-14));
        CHECK(arma::approx_equal(aa.slice(0), aaL.slice(0), "absdiff", 1e-14));
        CHECK(arma::approx_equal(ea.slice(0), eaL.slice(0), "absdiff", 1e-14));
        if (abs_delays)
            CHECK(std::abs(arma::mean(arma::vectorise(dl)) * C - dist) < 0.5);
        else
            CHECK(std::abs(arma::mean(arma::vectorise(dl)) * C) < 0.5);
    }

    // Single-element antennas: delay = TX-RX distance / c, or 0 for relative delays
    auto omni = quadriga_lib::generate_antenna<double>("omni", 10.0);
    arma::cube dl;
    arma::cx_cube cc;
    quadriga_lib::get_channels_spherical<double>(omni, omni, {0, 0, 0}, {0, 0, 0}, {10, 0, 0}, {0, 0, 0},
                                                 f0, f0, e, e, M0, cc, dl, 1e9, {"absolute", "losfirst"});
    REQUIRE(dl.n_elem == 1);
    CHECK(std::abs(dl(0) - 10.0 / C) < 1e-20);
    CHECK(cc(0) == 0.0);
    quadriga_lib::get_channels_spherical<double>(omni, omni, {0, 0, 0}, {0, 0, 0}, {10, 0, 0}, {0, 0, 0},
                                                 f0, f0, e, e, M0, cc, dl, 1e9, "losfirst");
    CHECK(dl(0) == 0.0);
    quadriga_lib::get_channels_spherical<double>(omni, omni, {0, 0, 0}, {0, 0, 0}, {10, 0, 0}, {0, 0, 0},
                                                 f0, f0, e, e, M0, cc, dl, 1e9, "absolute");
    CHECK(dl.n_slices == 0); // without losfirst: empty outputs
}

TEST_CASE("Get Channels Spherical - 0 paths without losfirst")
{
    // Empty outputs of size [n_rx_ports, n_tx_ports, 0], also into outputs that held data before
    auto tx = quadriga_lib::generate_antenna<double>("omni", 10.0);
    quadriga_lib::copy_element(tx, 0, {1});
    auto rx = tx;
    rx.port_weights = arma::cx_mat(arma::vec({1.0, 0.5}), arma::vec({0.0, 0.2})); // 2 elements, 1 port
    arma::vec e;
    arma::mat f0(3, 0), fx, M0(8, 0), Mx; // also 0x0 inputs
    arma::cx_cube cc(2, 2, 5, arma::fill::ones);
    arma::cube dl, ad, ed, aa(1, 1, 1), ea;
    for (int k = 0; k < 2; ++k)
    {
        const arma::mat *F = (k == 0) ? &f0 : &fx, *M = (k == 0) ? &M0 : &Mx;
        quadriga_lib::get_channels_spherical<double>(tx, rx, {0, 0, 0}, {0, 0, 0}, {10, 0, 0}, {0, 0, 0},
                                                     *F, *F, e, e, *M, cc, dl, 1e9, "absolute", {}, &ad, &ed, &aa, &ea);
        CHECK(cc.n_rows == 1);
        CHECK(cc.n_cols == 2);
        CHECK(cc.n_slices == 0);
        for (const arma::cube *c : {&dl, &ad, &ed, &aa, &ea})
        {
            CHECK(c->n_rows == 1);
            CHECK(c->n_cols == 2);
            CHECK(c->n_slices == 0);
        }
    }
    // Partly missing path data remains an error
    arma::vec one = {1.0};
    CHECK_THROWS_AS(quadriga_lib::get_channels_spherical<double>(tx, rx, {0, 0, 0}, {0, 0, 0}, {10, 0, 0}, {0, 0, 0},
                                                                 f0, f0, one, e, M0, cc, dl, 1e9, "absolute"),
                    std::invalid_argument);
}

TEST_CASE("Get Channels Spherical - outputs that alias inputs")
{
    auto ant = quadriga_lib::generate_antenna<double>("omni", 10.0);
    arma::mat fbs = arma::mat({10.0, 5.0, 1.0}).t(), M = arma::mat({1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0}).t();
    arma::vec gain = {1.0}, length = {0.0};
    arma::cx_cube cc;
    arma::cube dl, aod, eod, aoa, eoa;
    auto call = [&](arma::cx_cube *c, arma::cube *d, arma::cube *a1, arma::cube *a2,
                    const arma::mat *M_in)
    {
        quadriga_lib::get_channels_spherical<double>(ant, ant, {0, 0, 1}, {0, 0, 0}, {20, 0, 1}, {0, 0, 0},
                                                     fbs, fbs, gain, length, *M_in, *c, *d, 1e9, {}, {},
                                                     a1, &eod, &aoa, a2);
    };
    CHECK_NOTHROW(call(&cc, &dl, &aod, &eoa, &M));

    SECTION("Two outputs are the same object")
    {
        CHECK_THROWS_AS(call(&cc, &dl, &dl, &eoa, &M), std::invalid_argument);
        CHECK_THROWS_AS(call(&cc, &dl, &aod, &aod, &M), std::invalid_argument);
    }
    SECTION("Output shares memory with an input")
    {
        arma::cx_cube cc_on_M(reinterpret_cast<std::complex<double> *>(M.memptr()), 1, 1, 4, false, true);
        CHECK_THROWS_AS(call(&cc_on_M, &dl, &aod, &eoa, &M), std::invalid_argument);
    }
}

TEST_CASE("Get Channels Spherical - non-finite TX or RX position or orientation throws")
{
    auto ant = quadriga_lib::generate_antenna<double>("omni", 1.0);
    arma::mat fbs = arma::vec({5.0, 5.0, 0.0});
    arma::vec gain = {1.0}, length = {15.0};
    arma::mat M = arma::vec({1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0});
    arma::mat fbs_0, M_0;
    arma::vec gain_0, length_0;
    arma::cube dl;
    arma::cx_cube cc;

    // Pose values Tx, Ty, Tz, Tb, Tt, Th, Rx, Ry, Rz, Rb, Rt, Rh; the baseline is a valid link
    auto call = [&](const arma::vec &v, bool no_paths)
    {
        quadriga_lib::get_channels_spherical<double>(ant, ant, {v(0), v(1), v(2)}, {v(3), v(4), v(5)},
                                                     {v(6), v(7), v(8)}, {v(9), v(10), v(11)},
                                                     *(no_paths ? &fbs_0 : &fbs), *(no_paths ? &fbs_0 : &fbs),
                                                     *(no_paths ? &gain_0 : &gain), *(no_paths ? &length_0 : &length),
                                                     *(no_paths ? &M_0 : &M), cc, dl, 3.5e9, {"absolute", "losfirst"});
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

template <typename dtype>
static void check_fake_los_slot_far_rx(dtype ry)
{
    // TX at the origin, RX at (0, ry, 0), six NLOS paths via a scatterer at (5, 5, 0). The squared TX-RX
    // distance overflows, so the distance is inf. Slot 0 still holds the LOS direction: departure along +y,
    // arrival from -y, both horizontal.
    auto ant = quadriga_lib::generate_antenna<dtype>("omni", 1.0);
    const arma::uword n = 6;
    arma::Mat<dtype> fbs = arma::repmat(arma::Mat<dtype>({5.0, 5.0, 0.0}).t(), 1, n);
    arma::Mat<dtype> M = arma::repmat(arma::Mat<dtype>({1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0}).t(), 1, n);
    arma::Col<dtype> gain(n, arma::fill::ones), length(n, arma::fill::value(15.0));
    arma::Cube<dtype> dl, aod, eod, aoa, eoa;
    arma::Cube<std::complex<dtype>> cc;
    quadriga_lib::get_channels_spherical<dtype>(ant, ant, {0, 0, 0}, {0, 0, 0}, {0, ry, 0}, {0, 0, 0},
                                                fbs, fbs, gain, length, M, cc, dl,
                                                (dtype)3.5e9, {"absolute", "losfirst"}, {}, &aod, &eod, &aoa, &eoa);
    REQUIRE(aod.n_slices == n + 1);
    const double half_pi = 1.5707963267948966;
    CHECK(std::abs((double)aod(0) - half_pi) < 1e-6);
    CHECK(std::abs((double)aoa(0) + half_pi) < 1e-6);
    CHECK(eod(0) == (dtype)0);
    CHECK(eoa(0) == (dtype)0);
    CHECK(std::abs((double)aod(1) - 0.25 * 3.141592653589793) < 1e-6); // Slot 1 is the first NLOS path
}

TEST_CASE("Get Channels Spherical - fake LOS slot when the TX-RX distance overflows")
{
    check_fake_los_slot_far_rx<float>(1.0e20f); // squared distance above the float range
    check_fake_los_slot_far_rx<double>(1.0e200);
}

TEST_CASE("get_channels_spherical - a positive tilt points down (3GPP TR 38.901)")
{
    // The TX is 10 m above the RX and 10 m away: the RX is 45 degree below the TX. A beam along x reaches the other
    // end only when turned toward it: TX tilt +pi/4 (down); RX heading pi and tilt -pi/4 (up).
    const double q = arma::datum::pi / 4.0;
    const auto beam = quadriga_lib::generate_antenna<double>("custom", 5.0, NAN, {40.0, 40.0});
    const auto omni = quadriga_lib::generate_antenna<double>("omni", 5.0);
    const arma::mat pos(arma::vec{5.0, 0.0, 5.0}); // A scatterer on the LOS
    const arma::vec gain = {1.0}, length = {0.0};
    arma::mat M(8, 1, arma::fill::zeros);
    M(0, 0) = 1.0, M(6, 0) = -1.0;
    auto power = [&](const quadriga_lib::arrayant<double> &tx, const quadriga_lib::arrayant<double> &rx, double Tt, double Rt)
    {
        arma::cube dl;
        arma::cx_cube cc;
        quadriga_lib::get_channels_spherical<double>(tx, rx, {0.0, 0.0, 10.0}, {0.0, Tt, 0.0}, {10.0, 0.0, 0.0}, {0.0, Rt, arma::datum::pi},
                                                     pos, pos, gain, length, M, cc, dl);
        return arma::accu(arma::square(arma::abs(cc)));
    };
    CHECK(power(beam, omni, q, 0.0) > 100.0 * power(beam, omni, -q, 0.0));
    CHECK(power(omni, beam, 0.0, -q) > 100.0 * power(omni, beam, 0.0, q));
}

TEST_CASE("Get Channels Spherical - Position and orientation shapes")
{
    // Positions and orientations: [3, 1] and [1, 3] give the same result; other sizes throw before any output is written
    auto ant = quadriga_lib::generate_antenna<double>("omni", 1.0);
    const arma::mat fbs = arma::mat({10.0, 5.0, 1.0}).t(), M = arma::mat({1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0}).t();
    const arma::vec gain = {1.0}, length = {0.0};
    const arma::mat col[4] = {arma::vec{0.0, 0.0, 1.0}, arma::vec{0.1, 0.2, 0.3}, arma::vec{20.0, 0.0, 1.0}, arma::vec{0.0, -0.1, 0.5}};
    const char *name[4] = {"tx_pos", "tx_orientation", "rx_pos", "rx_orientation"};
    auto run = [&](const arma::mat *p, arma::cx_cube &cc, arma::cube &dl)
    { quadriga_lib::get_channels_spherical(ant, ant, p[0], p[1], p[2], p[3], fbs, fbs, gain, length, M, cc, dl, 1e9); };

    arma::cx_cube cc, cc_row;
    arma::cube dl, dl_row;
    const arma::mat row[4] = {col[0].t(), col[1].t(), col[2].t(), col[3].t()};
    run(col, cc, dl), run(row, cc_row, dl_row);
    CHECK(arma::approx_equal(cc, cc_row, "absdiff", 0.0));
    CHECK(arma::approx_equal(dl, dl_row, "absdiff", 0.0));

    const arma::mat bad[] = {arma::mat(2, 1, arma::fill::zeros), arma::mat(4, 1, arma::fill::zeros), arma::mat(),
                             arma::mat(3, 3, arma::fill::zeros)};
    for (int k = 0; k < 4; ++k)
        for (const arma::mat &b : bad)
        {
            arma::mat p[4] = {col[0], col[1], col[2], col[3]};
            p[k] = b;
            arma::cx_cube c_cx = cc;
            arma::cube d = dl;
            CHECK_THROWS_WITH(run(p, c_cx, d), Catch::Matchers::ContainsSubstring("Input '" + std::string(name[k]) + "' must have 3 elements"));
            CHECK(arma::approx_equal(c_cx, cc, "absdiff", 0.0));
            CHECK(arma::approx_equal(d, dl, "absdiff", 0.0));
        }
}

TEST_CASE("Get Channels Spherical - center_freq: NaN is 0, negative and Inf throw")
{
    // center_freq: 0 or NaN (no delay phase) and positive values are accepted; negative and infinite values throw
    // before any output is written; path gains are linear powers, finite and >= 0
    auto ant = quadriga_lib::generate_antenna<double>("omni", 1.0);
    const arma::mat fbs = arma::mat({10.0, 5.0, 1.0}).t(), M = arma::mat({1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0}).t();
    const arma::vec gain = {1.0}, length = {0.0};
    const arma::mat tx = arma::vec{0.0, 0.0, 1.0}, rx = arma::vec{20.0, 0.0, 1.0}, o = arma::vec{0.0, 0.0, 0.0};
    auto run = [&](double fc, arma::cx_cube &cc, arma::cube &dl)
    { quadriga_lib::get_channels_spherical(ant, ant, tx, o, rx, o, fbs, fbs, gain, length, M, cc, dl, fc); };
    arma::cx_cube cc;
    arma::cube dl;
    CHECK_THROWS_WITH(quadriga_lib::get_channels_spherical(ant, ant, tx, o, rx, o, fbs, fbs, gain, length, M, cc, dl, 0.0, "bogus"),
                      "Input 'flags' has the unknown flag 'bogus'; allowed: 'absolute', 'losfirst'.");
    run(0.0, cc, dl);
    arma::cx_cube c_nan;
    arma::cube d_nan;
    run(arma::datum::nan, c_nan, d_nan);
    CHECK(arma::approx_equal(c_nan, cc, "absdiff", 1e-12));
    CHECK(arma::approx_equal(d_nan, dl, "absdiff", 1e-18));
    run(1.0e9, cc, dl);
    for (double fc : {-1.0e9, -1.0, -arma::datum::inf, arma::datum::inf})
    {
        arma::cx_cube c_cx = cc;
        arma::cube d = dl;
        CHECK_THROWS_WITH(run(fc, c_cx, d), "Input 'center_freq' must be finite and >= 0, or NaN (no delay phase).");
        CHECK(arma::approx_equal(c_cx, cc, "absdiff", 0.0));
        CHECK(arma::approx_equal(d, dl, "absdiff", 0.0));
    }
    for (double v : {-1.0, arma::datum::nan, arma::datum::inf})
        CHECK_THROWS_WITH(quadriga_lib::get_channels_spherical(ant, ant, tx, o, rx, o, fbs, fbs, arma::vec{v}, length, M, cc, dl),
                          "Input 'path_gain' must be finite and >= 0.");
    std::vector<arma::mat> vf = {fbs}, vm = {M};
    std::vector<arma::vec> vg = {gain}, vl = {length};
    std::vector<arma::cube> vd;
    std::vector<arma::cx_cube> vc;
    // Vector form: checked once before the snapshots (no "Snapshot" prefix), also without snapshots
    CHECK_THROWS_WITH(quadriga_lib::get_channels_spherical(ant, ant, tx, o, rx, o, vf, vf, vg, vl, vm, vc, vd, -1.0), "Input 'center_freq' must be finite and >= 0, or NaN (no delay phase).");
    const std::vector<arma::vec> ev;
    const std::vector<arma::mat> em;
    CHECK_THROWS_WITH(quadriga_lib::get_channels_spherical(ant, ant, tx, o, rx, o, em, em, ev, ev, em, vc, vd, -1.0),
                      "Input 'center_freq' must be finite and >= 0, or NaN (no delay phase).");
}

TEST_CASE("Get Channels Spherical - vec form equals single calls")
{
    // 40 snapshots (enough for the parallel region), shared or per-snapshot positions, snapshots without paths
    auto tx = quadriga_lib::generate_antenna<double>("omni", 10.0);
    quadriga_lib::copy_element(tx, 0, {1});
    tx.element_pos = {{0.3, -0.2}, {0.1, 0.4}, {0.0, 0.2}};
    tx.e_phi.slice(1) += 0.5;
    auto rx = tx;
    rx.port_weights = arma::cx_mat(arma::vec({1.0, 0.5}), arma::vec({0.0, 0.2})); // 2 elements, 1 port

    const arma::uword n_snap = 40;
    arma::arma_rng::set_seed(7);
    std::vector<arma::mat> fbs(n_snap), lbs(n_snap), M(n_snap);
    std::vector<arma::vec> gain(n_snap), len(n_snap);
    for (arma::uword s = 0; s < n_snap; ++s)
    {
        const arma::uword n_path = (s % 7 == 3) ? 0 : 1 + s % 5;
        fbs[s] = arma::randu<arma::mat>(3, n_path) * 50.0 - 25.0;
        lbs[s] = arma::randu<arma::mat>(3, n_path) * 50.0 - 25.0;
        M[s] = arma::randn<arma::mat>(8, n_path);
        gain[s] = arma::randu<arma::vec>(n_path);
        len[s] = arma::zeros<arma::vec>(n_path);
    }
    const arma::mat tx_pos = arma::randu<arma::mat>(3, n_snap) * 10.0, tx_ori = arma::randu<arma::mat>(3, n_snap);
    const arma::mat rx_pos = arma::randu<arma::mat>(3, n_snap) * 10.0 + 30.0, rx_ori = arma::randu<arma::mat>(3, 1);

    for (bool fake_los : {false, true})
        for (bool shared : {false, true})
        {
            const arma::mat Tp = shared ? arma::mat(tx_pos.col(0)) : tx_pos;
            std::vector<arma::cube> dl, ad, ed, aa, ea;
            std::vector<arma::cx_cube> cc;
            quadriga_lib::get_channels_spherical<double>(tx, rx, Tp, tx_ori, rx_pos, rx_ori, fbs, lbs, gain, len, M,
                                                         cc, dl, 3.5e9, qdt_flags({{"losfirst", fake_los}}), {}, &ad, &ed, &aa, &ea);
            REQUIRE(cc.size() == n_snap);
            REQUIRE(ea.size() == n_snap);

            for (arma::uword s = 0; s < n_snap; ++s)
            {
                arma::cube r_dl, r_ad, r_ed, r_aa, r_ea;
                arma::cx_cube r_cc;
                quadriga_lib::get_channels_spherical<double>(tx, rx, Tp.col(shared ? 0 : s), tx_ori.col(s), rx_pos.col(s), rx_ori,
                                                             fbs[s], lbs[s], gain[s], len[s], M[s], r_cc, r_dl,
                                                             3.5e9, qdt_flags({{"losfirst", fake_los}}), {}, &r_ad, &r_ed, &r_aa, &r_ea);
                REQUIRE(arma::size(cc[s]) == arma::size(r_cc));
                CHECK(arma::approx_equal(cc[s], r_cc, "absdiff", 1e-12));
                CHECK(arma::approx_equal(dl[s], r_dl, "absdiff", 1e-18));
                CHECK(arma::approx_equal(ad[s], r_ad, "absdiff", 1e-12));
                CHECK(arma::approx_equal(ed[s], r_ed, "absdiff", 1e-12));
                CHECK(arma::approx_equal(aa[s], r_aa, "absdiff", 1e-12));
                CHECK(arma::approx_equal(ea[s], r_ea, "absdiff", 1e-12));
            }
        }

    // Float, without angles; output entries of the right size are written in place
    auto txf = quadriga_lib::generate_antenna<float>("omni", 10.0);
    std::vector<arma::fmat> fbs_f = {arma::fmat({1.0f, 2.0f, 3.0f}).t()}, M_f = {arma::fmat({1, 0, 0, 0, 0, 0, -1, 0}).t()};
    std::vector<arma::fvec> gain_f = {arma::fvec({1.0f})}, len_f = {arma::fvec({0.0f})};
    std::vector<arma::cx_fcube> cc(1, arma::cx_fcube(1, 1, 1));
    std::vector<arma::fcube> dl;
    const std::complex<float> *p = cc[0].memptr();
    quadriga_lib::get_channels_spherical<float>(txf, txf, arma::fmat({0.0f, 0.0f, 0.0f}).t(), arma::fmat(3, 1, arma::fill::zeros),
                                                    arma::fmat({10.0f, 0.0f, 0.0f}).t(), arma::fmat(3, 1, arma::fill::zeros),
                                                    fbs_f, fbs_f, gain_f, len_f, M_f, cc, dl, 1e9f);
    CHECK(cc[0].memptr() == p);
    CHECK(dl.size() == 1);
    CHECK(std::abs(dl[0](0) * 299792458.0f - (std::sqrt(14.0f) + std::sqrt(94.0f) - 10.0f)) < 1e-4f); // relative to LOS
    CHECK(std::abs(cc[0](0)) > 0.0f);

    // No snapshots: empty outputs
    std::vector<arma::fmat> e_m;
    std::vector<arma::fvec> e_v;
    quadriga_lib::get_channels_spherical<float>(txf, txf, arma::fmat(3, 1, arma::fill::zeros), arma::fmat(3, 1, arma::fill::zeros),
                                                    arma::fmat(3, 1, arma::fill::ones), arma::fmat(3, 1, arma::fill::zeros),
                                                    e_m, e_m, e_v, e_v, e_m, cc, dl);
    CHECK(cc.empty());
    CHECK(dl.empty());
}

TEST_CASE("Get Channels Spherical - vec form errors")
{
    auto ant = quadriga_lib::generate_antenna<double>("omni", 10.0);
    std::vector<arma::mat> fbs(3, arma::mat(3, 1, arma::fill::ones)), M(3, arma::mat(8, 1, arma::fill::ones));
    std::vector<arma::vec> gain(3, arma::vec({1.0})), len(3, arma::vec({0.0}));
    const arma::mat p1(3, 1, arma::fill::zeros), p3(3, 3, arma::fill::zeros), p2(3, 2, arma::fill::zeros), r1 = arma::mat({10.0, 0.0, 0.0}).t();
    std::vector<arma::cx_cube> cc;
    std::vector<arma::cube> dl;
    using Catch::Matchers::ContainsSubstring;

    auto bad_len = gain;
    bad_len.pop_back();
    CHECK_THROWS_WITH(quadriga_lib::get_channels_spherical<double>(ant, ant, p1, p1, r1, p1, fbs, fbs, bad_len, len, M, cc, dl),
                      ContainsSubstring("must have the same length"));
    CHECK_THROWS_WITH(quadriga_lib::get_channels_spherical<double>(ant, ant, p2, p1, r1, p1, fbs, fbs, gain, len, M, cc, dl),
                      ContainsSubstring("1 or 'n_snap' columns"));
    CHECK_THROWS_WITH(quadriga_lib::get_channels_spherical<double>(ant, ant, p1, p1, arma::mat(2, 1), p1, fbs, fbs, gain, len, M, cc, dl),
                      ContainsSubstring("must have 3 rows"));
    CHECK_THROWS_WITH(quadriga_lib::get_channels_spherical<double>(ant, ant, p1, p1, r1, p1, fbs, fbs, gain, len, M, cc, dl, 0.0, {"losfirst", "bogus"}),
                      "Input 'flags' has the unknown flag 'bogus'; allowed: 'absolute', 'losfirst'.");
    CHECK_NOTHROW(quadriga_lib::get_channels_spherical<double>(ant, ant, p3, p1, r1, p1, fbs, fbs, gain, len, M, cc, dl));

    // Invalid antennas and kernels throw without a snapshot prefix, also without snapshots
    std::vector<arma::mat> e_m;
    std::vector<arma::vec> e_v;
    auto bad = ant;
    bad.e_theta.reset();
    CHECK_THROWS_WITH(quadriga_lib::get_channels_spherical<double>(bad, ant, p1, p1, r1, p1, e_m, e_m, e_v, e_v, e_m, cc, dl),
                      ContainsSubstring("Input 'tx_array' is not valid: ") && !ContainsSubstring("Snapshot"));
    CHECK_THROWS_WITH(quadriga_lib::get_channels_spherical<double>(ant, bad, p1, p1, r1, p1, fbs, fbs, gain, len, M, cc, dl),
                      ContainsSubstring("Input 'rx_array' is not valid: ") && !ContainsSubstring("Snapshot"));
    CHECK_THROWS_AS(quadriga_lib::get_channels_spherical<double>(ant, ant, p1, p1, r1, p1, e_m, e_m, e_v, e_v, e_m, cc, dl,
                                                                 0.0, {}, {}, nullptr, nullptr, nullptr, nullptr, 7),
                    std::invalid_argument);

    // Errors of the single call name the lowest failing snapshot, also from the parallel region (40 snapshots)
    fbs.resize(40, fbs[0]), M.resize(40, M[0]), gain.resize(40, gain[0]), len.resize(40, len[0]);
    M[23] = arma::mat(7, 1, arma::fill::ones), M[5] = M[23];
    CHECK_THROWS_WITH(quadriga_lib::get_channels_spherical<double>(ant, ant, p1, p1, r1, p1, fbs, fbs, gain, len, M, cc, dl),
                      ContainsSubstring("Snapshot 5: ") && ContainsSubstring("'polmat' must have 8 rows"));
    CHECK_THROWS_AS(quadriga_lib::get_channels_spherical<double>(ant, ant, p1, p1, r1, p1, fbs, fbs, gain, len, M, cc, dl),
                    std::invalid_argument);
}

TEST_CASE("Get Channels Spherical - float finds the LOS path at 2, 5 and 20 km")
{
    // A LOS path given as an NLOS path on the Tx-Rx line goes to slot 0 with losfirst; in float, the lengths
    // carry rounding errors of about 1e-7 of the distance, more than 0.1 mm beyond about 1 km
    auto iso = quadriga_lib::generate_antenna<float>("omni", 10.0, 3.5e9);
    const arma::fmat M = arma::fmat({1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, -1.0f, 0.0f}).t();
    const arma::fvec g = {1.0f};
    const arma::vec o = {0.0, 0.0, 0.0};
    for (double D : {2000.0, 5000.0, 20000.0})
    {
        int n_found = 0;
        for (int k = 0; k < 20; ++k)
        {
            const arma::vec tp = {0.0, 0.0, 25.0}, rp = {D * std::cos(0.3 * k), D * std::sin(0.3 * k), 1.5 + 0.1 * k};
            arma::cx_fcube co;
            arma::fcube dl;
            arma::fmat fbs(3, 1);
            fbs.col(0) = arma::conv_to<arma::fvec>::from(tp + 0.37 * (rp - tp));
            const arma::fvec len = {0.0f};
            quadriga_lib::get_channels_spherical<float>(iso, iso, tp, o, rp, o, fbs, fbs, g, len, M, co, dl, 3.5e9, "losfirst");
            n_found += std::abs(co(0, 0, 0)) > 0.5f ? 1 : 0;
        }
        CHECK(n_found == 20);
    }
}

TEST_CASE("Get Channels Spherical - only the closest path within the LOS tolerance is the LOS path")
{
    // float at 5 km: the LOS tolerance is 8 float epsilons of the distance (4.8 mm). A path over a scatterer 2.7 m beside
    // the Tx-Rx line (3 mm longer) is listed before the LOS path; it keeps its own direction, and the LOS path uses the
    // direct line. A path 0.1 m longer than the distance is never the LOS path; double keeps 0.1 mm at 20 km.
    auto iso = quadriga_lib::generate_antenna<float>("omni", 10.0, 3.5e9);
    const arma::fmat M = arma::fmat({1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, -1.0f, 0.0f}).t();
    const arma::vec o = {0.0, 0.0, 0.0}, tp = {0.0, 0.0, 25.0}, rp = {5000.0, 0.0, 25.0};
    arma::fmat fbs = {{2500.0f, 2500.0f}, {2.74f, 0.0f}, {25.0f, 25.0f}};
    const arma::fvec g = {1.0f, 1.0f}, len = {0.0f, 0.0f};
    const arma::fmat M2 = arma::join_rows(M, M);
    arma::cx_fcube co;
    arma::fcube dl, aod;
    quadriga_lib::get_channels_spherical<float>(iso, iso, tp, o, rp, o, fbs, fbs, g, len, M2, co, dl, 3.5e9, {}, {}, &aod);
    CHECK(std::abs(aod(0, 0, 0) - std::atan2(2.74f, 2500.0f)) < 1e-5f); // the scatterer, not the direct line
    CHECK(std::abs(aod(0, 0, 1)) < 1e-6f);                                // the LOS path

    // A path 0.1 m longer than the distance at 2 km is not the LOS path (float)
    auto run_fake = [&](const auto &ant, double D, double excess)
    {
        using T = std::decay_t<decltype(ant.center_freq)>;
        const arma::vec r = {D, 0.0, 25.0};
        arma::Mat<T> f(3, 1);
        f(0, 0) = T(0.5 * D), f(1, 0) = T(0.0), f(2, 0) = T(25.0);
        const arma::Col<T> g1 = {T(1.0)}, l1 = {T(D + excess)};
        const arma::Mat<T> M1 = arma::conv_to<arma::Mat<T>>::from(M);
        arma::Cube<std::complex<T>> c;
        arma::Cube<T> d;
        quadriga_lib::get_channels_spherical<T>(ant, ant, tp, o, r, o, f, f, g1, l1, M1, c, d, 3.5e9, "losfirst");
        return std::abs(c(0, 0, 0)); // slot 0: power of the LOS path
    };
    CHECK(run_fake(iso, 2000.0, 0.1) == 0.0f);
    CHECK(run_fake(iso, 2000.0, 0.0) > 0.5f);
    auto iso_d = quadriga_lib::generate_antenna<double>("omni", 10.0, 3.5e9);
    CHECK(run_fake(iso_d, 20000.0, 2.0e-4) == 0.0); // double: 0.1 mm also at 20 km
    CHECK(run_fake(iso_d, 20000.0, 5.0e-5) > 0.5);

    // A float overflow of center_freq throws
    CHECK_THROWS_WITH(quadriga_lib::get_channels_spherical<float>(iso, iso, tp, o, rp, o, fbs, fbs, g, len, M2, co, dl, 1.0e39),
                      "Input 'center_freq' must be finite and >= 0, or NaN (no delay phase).");
}

// tx_element_gain: as in get_channels_planar; drift-type paths with scatterers
TEST_CASE("get_channels_spherical - tx_element_gain scales the elements before the port weights")
{
    const double fc = 3.5e9, lam = 299792458.0 / fc;
    auto el = quadriga_lib::generate_antenna<double>("omni", 10.0);
    quadriga_lib::copy_element(el, 0, {1, 2, 3});
    el.element_pos.zeros(3, 4);
    for (arma::uword e = 0; e < 4; ++e)
        el.element_pos(1, e) = 0.5 * lam * (double)e - 0.75 * lam;
    auto ports = el;
    ports.port_weights.zeros(4, 2);
    ports.port_weights(0, 0) = 0.6, ports.port_weights(1, 0) = arma::cx_double(0.0, 0.8);
    ports.port_weights(2, 1) = 0.5, ports.port_weights(3, 1) = arma::cx_double(-0.5, 0.5);
    const auto rx = quadriga_lib::generate_antenna<double>("omni", 10.0);
    const arma::mat fbs = arma::mat({{20.0, 30.0, 5.0}, {40.0, -20.0, 8.0}}).t(), lbs = arma::mat({{50.0, 10.0, 3.0}, {60.0, -5.0, 2.0}}).t();
    const arma::vec gain = {0.5, 0.3}, len = {0.0, 0.0};
    arma::mat M(8, 2, arma::fill::zeros);
    M.row(0).fill(1.0), M.row(6).fill(-1.0);
    arma::cx_mat G(4, 2);
    for (arma::uword i = 0; i < 8; ++i)
        G(i) = std::polar(0.25 + 0.09 * (double)i, -0.4 * (double)i);
    const arma::vec tx = {0.0, 0.0, 10.0}, rxp = {70.0, 0.0, 1.5}, o = {0.0, 0.0, 0.0};
    arma::cx_cube ce, cp;
    arma::cube de, dp;
    quadriga_lib::get_channels_spherical<double>(el, rx, tx, o, rxp, o, fbs, lbs, gain, len, M, ce, de, fc);
    quadriga_lib::get_channels_spherical<double>(ports, rx, tx, o, rxp, o, fbs, lbs, gain, len, M, cp, dp, fc, {}, G);
    double d_c = 0.0, d_d = 0.0;
    for (arma::uword j = 0; j < 2; ++j)
        for (arma::uword p = 0; p < 2; ++p)
        {
            std::complex<double> c = 0.0;
            double wd = 0.0, ws = 0.0;
            for (arma::uword e = 0; e < 4; ++e)
            {
                const std::complex<double> w = ports.port_weights(e, p);
                c += w * G(e, j) * ce(0, e, j);
                wd += std::norm(w) * std::norm(G(e, j)) * de(0, e, j), ws += std::norm(w) * std::norm(G(e, j));
            }
            d_c = std::max(d_c, std::abs(cp(0, p, j) - c));
            d_d = std::max(d_d, std::abs(dp(0, p, j) - wd / ws) * 1e9);
        }
    CHECK(d_c < 1e-12);
    CHECK(d_d < 1e-9);
    // A LOS path (third, scatterers on the direct line) with losfirst: slot 0 holds it with its gains; its own
    // slot 3 keeps its delays (weighted with the same gains) and zero coefficients
    {
        const arma::mat fbs3 = arma::join_rows(fbs, arma::vec{35.0, 0.0, 5.75}), lbs3 = arma::join_rows(lbs, arma::vec{35.0, 0.0, 5.75});
        const arma::vec gain3 = {0.5, 0.3, 1.0}, len3 = {0.0, 0.0, 0.0};
        arma::mat M3(8, 3, arma::fill::zeros);
        M3.row(0).fill(1.0), M3.row(6).fill(-1.0);
        arma::cx_mat G3(4, 3);
        for (arma::uword i = 0; i < 12; ++i)
            G3(i) = std::polar(0.25 + 0.06 * (double)i, 0.5 * (double)i);
        arma::cx_cube ce3, cp3;
        arma::cube de3, dp3;
        quadriga_lib::get_channels_spherical<double>(el, rx, tx, o, rxp, o, fbs3, lbs3, gain3, len3, M3, ce3, de3, fc, "losfirst");
        quadriga_lib::get_channels_spherical<double>(ports, rx, tx, o, rxp, o, fbs3, lbs3, gain3, len3, M3, cp3, dp3, fc, "losfirst", G3);
        REQUIRE(cp3.n_slices == 4);
        double e_c = 0.0, e_d = 0.0;
        for (arma::uword j = 0; j < 4; ++j)
        {
            // slot 3 keeps the delays of the LOS path (only its coefficients move to slot 0)
            const long long i = (j == 0 || j == 3) ? 2LL : (long long)j - 1;
            for (arma::uword p = 0; p < 2; ++p)
            {
                std::complex<double> c = 0.0;
                double wd = 0.0, ws = 0.0;
                for (arma::uword e = 0; e < 4; ++e)
                {
                    const std::complex<double> w = ports.port_weights(e, p), g = (i >= 0) ? G3(e, (arma::uword)i) : 1.0;
                    c += w * g * ce3(0, e, j);
                    wd += std::norm(w) * std::norm(g) * de3(0, e, j), ws += std::norm(w) * std::norm(g);
                }
                e_c = std::max(e_c, std::abs(cp3(0, p, j) - c));
                e_d = std::max(e_d, std::abs(dp3(0, p, j) - wd / ws) * 1e9);
            }
        }
        CHECK(e_c < 1e-12);
        CHECK(e_d < 1e-9);
    }
    arma::cx_cube c;
    arma::cube d;
    CHECK_THROWS_AS(quadriga_lib::get_channels_spherical<double>(ports, rx, tx, o, rxp, o, fbs, lbs, gain, len, M, c, d, fc, {}, arma::cx_mat(4, 3, arma::fill::ones)), std::invalid_argument);
}
