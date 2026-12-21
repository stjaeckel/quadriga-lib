// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Tests of get_channels_ieee_indoor (IEEE TGn / TGac / TGah / TGax indoor models): sizes, positions and orientations,
// LOS and NLOS steering with offset angles, power-delay profiles and RMS delay spreads, Doppler (station, environment,
// moving vehicle), uplink-downlink reciprocity, wall and floor losses, several APs (chan_ind, gain_dB, serving AP),
// flags, placement, seeds, validation.
// Oracles: the tap tables and angles of the TGn/TGac documents (IEEE 802.11-09/0308r12, 802.11-09/0569r0), the
// analytic TGn bell Doppler spectrum, get_channels_spherical for the Doppler sign, and the TGax floor-loss formula
// of IEEE 802.11-14/0882r4.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_exception.hpp>
#include <limits>
#include "ieee_channel_model_functions.hpp"
#include "quadriga_lib.hpp"
#include "qd_test_arrayant.hpp"

static arma::mat calc_Doppler_profile(quadriga_lib::channel<double> chan, double update_interval, double BW = 100e6)
{
    // ----- Doppler axis ------------------------------------------------------
    arma::uword w = chan.n_snap();
    double Delta_t = update_interval;

    arma::vec Doppler_axis_Hz(w);
    for (arma::uword i = 0; i < w; ++i)
    {
        double x = static_cast<double>(i) / static_cast<double>(w) - 0.5;
        Doppler_axis_Hz(i) = x / Delta_t;
    }

    // ----- Delay–Doppler spectrum via 2D IFFT --------------------------------
    arma::vec pilot_grid = arma::regspace<arma::vec>(0.0, 0.01, 1.0);

    arma::cx_cube hmat;
    arma::cx_mat H(pilot_grid.n_elem, w);

    for (arma::uword i = 0; i < w; ++i)
    {
        quadriga_lib::freq_response<double>(
            chan.coeff[i],
            chan.delay[i],
            pilot_grid,
            BW,
            hmat);
        H.col(i) = arma::vectorise(hmat);
    }

    // Delay: IFFT over frequency (rows). Doppler: FFT over time (columns), so that a coefficient
    // that rotates as exp(+j 2 pi f t) (approaching scatterer) appears at +f. Scaled like ifft2.
    arma::cx_mat G = arma::ifft(H);
    G = arma::cx_mat(arma::fft(arma::cx_mat(G.st())).st()) / double(w);

    // fftshift along Doppler (columns)
    {
        arma::uword N = G.n_cols;
        arma::uword p = N / 2;

        arma::cx_mat tmp(G.n_rows, N);
        tmp.cols(0, N - p - 1) = G.cols(p, N - 1);
        tmp.cols(N - p, N - 1) = G.cols(0, p - 1);
        G = tmp;
    }

    arma::mat P = arma::square(arma::abs(G)); // power
    return P;
}

// Sub-paths of one LOS link from the model tables (internal helpers), the AP facing east, the STA facing west
static void ieee_link_paths(const std::string &type, double fc, double tap_spacing, arma::mat &pow, arma::vec &delay)
{
    const qd_ieee_model mdl = qd_ieee_model_init(type, fc, tap_spacing, NAN, NAN, NAN, NAN, NAN, NAN);
    std::mt19937_64 rng(1);
    arma::mat aod, aoa;
    arma::cube M;
    qd_ieee_link_paths(mdl, rng, 20, true, 0.0, 180.0, 0.0, 0.0, 1.0, aod, aoa, pow, delay, M);
}

TEST_CASE("IEEE Chan - A + 1user + Xpol")
{
    auto ant = quadriga_lib::generate_antenna<double>("xpol", 1.0);
    auto chan = quadriga_lib::get_channels_ieee_indoor(ant, ant, "A");

    REQUIRE(chan.size() == 1);
    REQUIRE(chan[0].n_tx() == 2);
    REQUIRE(chan[0].n_rx() == 2);
    REQUIRE(arma::all(chan[0].n_path() == arma::uvec{2}));
    REQUIRE(chan[0].n_snap() == 1);
    REQUIRE(chan[0].path_gain[0].n_elem == 2);

    CHECK(chan[0].center_freq[0] == 5.25e9);

    // Both paths should have equal power at KF = 0 dB
    CHECK(std::abs(chan[0].path_gain[0][0] - chan[0].path_gain[0][1]) < 1e-20);

    // Tx should be at the origin, facing east
    CHECK(arma::all(chan[0].tx_pos.col(0) == arma::vec{0.0, 0.0, 0.0}));
    CHECK(arma::all(chan[0].tx_orientation.col(0) == arma::vec{0.0, 0.0, 0.0}));

    // Rx 4.99 m from the Tx at the cluster-1 AoD of model A (45°, TGac B.3.2), facing west, so that it sees the Tx at
    // the cluster-1 AoA (45°)
    const double c45 = 4.99 * std::sqrt(0.5);
    CHECK(arma::all(arma::abs(chan[0].rx_pos.col(0) - arma::vec{c45, c45, 0.0}) < 1e-12));
    CHECK(std::abs(chan[0].rx_orientation(0, 0)) + std::abs(chan[0].rx_orientation(1, 0)) == 0.0);
    CHECK(std::abs(std::remainder(chan[0].rx_orientation(2, 0) - 3.141592653589793, 2.0 * 3.141592653589793)) < 1e-12);

    // LOS steering matrix: the cross-polar entries are 10 dB below the co-polar ones (TGn eq. (31))
    const auto &H = chan[0].coeff[0];
    CHECK(std::abs(std::norm(H[1]) / std::norm(H[0]) - 0.1) < 1e-10);
    CHECK(std::abs(std::norm(H[2]) / std::norm(H[3]) - 0.1) < 1e-10);

    // Main diagonal elements should have equal power
    CHECK(std::abs(std::norm(H[0]) - std::norm(H[3])) < 1e-12 * std::norm(H[0]));
}

TEST_CASE("IEEE Chan - A + 2user + Steering")
{
    // Generate a probe antenna with 10° steps
    auto ant = quadriga_lib::generate_antenna("custom", 1.0, NAN, {6.0, 10.0});
    quadriga_lib::copy_element(ant, 0, arma::regspace<arma::uvec>(1, 35));
    for (int i = 1; i < 36; ++i)
        qd_rotate(ant, 0.0, 0.0, double(i) * arma::datum::pi / 18.0, 0, i); // 10 degree steps

    auto chan = quadriga_lib::get_channels_ieee_indoor(ant, ant, "A", 2.4e9, 2);

    REQUIRE(chan.size() == 2);
    for (const auto &c : chan)
    {
        REQUIRE(c.n_tx() == ant.n_elements());
        REQUIRE(c.n_rx() == ant.n_elements());
        REQUIRE(arma::all(c.n_path() == arma::uvec{2}));
        REQUIRE(c.n_snap() == 1);
        CHECK(c.center_freq[0] == 2.4e9);
    }

    // Placed STAs (TGac B.3.2): 4.99 m from the AP at the cluster-1 AoD of model A (45°) plus the TGac AoD LOS offset,
    // seeing the AP at the cluster-1 AoA (45°) plus the TGac AoA LOS offset
    auto check_pos = [&](const quadriga_lib::channel<double> &c, double aod_deg, double aoa_deg)
    {
        const double aod_rad = aod_deg * 1.745329251994330e-02;
        CHECK(arma::all(arma::abs(c.rx_pos.col(0) - arma::vec{4.99 * std::cos(aod_rad), 4.99 * std::sin(aod_rad), 0.0}) < 1e-5));
        CHECK(std::abs(std::remainder(aod_deg - aoa_deg + 180.0 - c.rx_orientation[2] * 57.29577951308232, 360.0)) < 1e-4);
    };
    check_pos(chan[0], 45.0 - 78.0189, 45.0 - 135.3011);  // Offsets from TGac doc. IEEE 802.11-09/0308r12, MATLAB code
    check_pos(chan[1], 45.0 - 142.9707, 45.0 + 115.1550);

    // LOS steering: the Tx sees the Rx at -33.0° (element 33 at 330°), the Rx sees the Tx at -90.3° (element 27)
    arma::mat S = arma::square(arma::abs(chan[0].coeff[0].slice(0)));
    CHECK(arma::index_max(arma::vec(arma::sum(S, 0).t())) == 33ULL);
    CHECK(arma::index_max(arma::vec(arma::sum(S, 1))) == 27ULL);

    // STAs at given positions with given angles: both at 1.99 m in the direction 100°, heading 180° (they see the AP
    // at 100°), NLOS offsets of 100°
    const double a100 = 100.0 * arma::datum::pi / 180.0;
    const arma::mat sta_pos = {{1.99 * std::cos(a100), 1.99 * std::cos(a100)}, {1.99 * std::sin(a100), 1.99 * std::sin(a100)}};
    auto run = [&](double aod_nlos, double aoa_nlos)
    {
        const arma::mat angles = {{180.0, 180.0}, {aod_nlos, aod_nlos}, {aoa_nlos, aoa_nlos}};
        return quadriga_lib::get_channels_ieee_indoor(ant, ant, "A", 2.4e9, 0, 11, {}, 10e-9, 100, {}, {}, {}, {}, sta_pos,
                                                      {}, angles);
    };
    chan = run(100.0, 100.0);
    REQUIRE(chan.size() == 2);
    for (const auto &c : chan)
    {
        CHECK(arma::all(arma::abs(c.rx_pos.col(0) - arma::vec{sta_pos(0, 0), sta_pos(1, 0), 0.0}) < 1e-12));
        CHECK(std::abs(std::remainder(c.rx_orientation[2] - arma::datum::pi, 2.0 * arma::datum::pi)) < 1e-12);

        // LOS steering angles: 100° at both ends
        S = arma::square(arma::abs(c.coeff[0].slice(0)));
        CHECK(arma::index_max(arma::vec(arma::sum(S, 0).t())) == 10ULL);
        CHECK(arma::index_max(arma::vec(arma::sum(S, 1))) == 10ULL);
    }

    // The NLOS offsets rotate the NLOS angles: with the same seed, 90° more AoD (AoA) offset shifts the NLOS power seen
    // by the Tx (Rx) probe by 9 elements; the LOS path is unchanged
    auto ref = run(100.0, 100.0)[0], tx = run(190.0, 100.0)[0], rx = run(100.0, 190.0)[0];
    CHECK(arma::approx_equal(tx.coeff[0].slice(0), ref.coeff[0].slice(0), "absdiff", 1e-12 * arma::abs(ref.coeff[0].slice(0)).max()));
    const arma::mat S_ref = arma::square(arma::abs(ref.coeff[0].slice(1)));
    const arma::vec r_tx = arma::sum(S_ref, 0).t(), r_rx = arma::sum(S_ref, 1);
    const arma::vec s_tx = arma::sum(arma::mat(arma::square(arma::abs(tx.coeff[0].slice(1)))), 0).t();
    const arma::vec s_rx = arma::sum(arma::mat(arma::square(arma::abs(rx.coeff[0].slice(1)))), 1);
    CHECK(arma::approx_equal(s_tx, arma::shift(r_tx, 9), "absdiff", 0.01 * r_tx.max()));
    CHECK(arma::approx_equal(s_rx, arma::shift(r_rx, 9), "absdiff", 0.01 * r_rx.max()));
    CHECK(arma::index_max(r_tx) >= 12ULL); // NLOS cluster near 145° (45° of model A + 100°), 40° angular spread
    CHECK(arma::index_max(r_tx) <= 17ULL);
}

TEST_CASE("IEEE Chan - B + 3user + Floors and Distances")
{
    // STAs 4, 8 and 2 m east of the AP, the third one floor up (3 m higher); LOS path without cross-polar power
    const arma::mat sta_pos = {{4.0, 8.0, 2.0}, {0.0, 0.0, 0.0}};
    const arma::vec n_floors = {0.0, 0.0, 1.0};

    auto ant = quadriga_lib::generate_antenna<double>("ula", 30.0, 2.4e9, {}, {1, 4}, {0.5});
    auto chan = quadriga_lib::get_channels_ieee_indoor(ant, ant, "B", ant.center_freq, 0, -1, {}, 10e-9, 20, n_floors, {},
                                                       {}, {}, sta_pos, {}, {}, {NAN, NAN, INFINITY});

    auto linear_2_dB = [](double x)
    { return 10.0 * std::log10(x); };

    REQUIRE(chan.size() == 3);

    CHECK(chan[0].n_tx() == ant.n_elements());
    CHECK(chan[0].n_rx() == ant.n_elements());
    CHECK(arma::all(chan[0].n_path() == arma::uvec{13}));
    CHECK(chan[0].n_snap() == 1);
    CHECK(chan[0].path_gain[0].n_elem == 13); // LOS

    CHECK(arma::all(chan[1].n_path() == arma::uvec{12}));
    CHECK(chan[1].path_gain[0].n_elem == 12); // No LOS due to dist > d_BP

    CHECK(arma::all(chan[2].n_path() == arma::uvec{12}));
    CHECK(chan[2].path_gain[0].n_elem == 12); // No LOS due to n_floor = 1

    // Check relative path gains
    auto p = chan[0].path_gain[0];
    p /= (2.0 * p[0]);        // Normalize
    p.transform(linear_2_dB); // to dB

    CHECK(std::abs(p[0] + 3.01) < 0.01);  // LOS steering path
    CHECK(std::abs(p[1] + 3.01) < 0.01);  // p = 1, c = 1
    CHECK(std::abs(p[2] + 5.40) < 0.01);  // p = 2, c = 1
    CHECK(std::abs(p[3] + 10.8) < 0.01);  // p = 3, c = 1
    CHECK(std::abs(p[4] + 3.20) < 0.01);  // p = 3, c = 2
    CHECK(std::abs(p[5] + 16.2) < 0.01);  // p = 4, c = 1
    CHECK(std::abs(p[6] + 6.30) < 0.01);  // p = 4, c = 2
    CHECK(std::abs(p[7] + 21.7) < 0.01);  // p = 5, c = 1
    CHECK(std::abs(p[8] + 9.40) < 0.01);  // p = 5, c = 2
    CHECK(std::abs(p[9] + 12.5) < 0.01);  // p = 6, c = 2
    CHECK(std::abs(p[10] + 15.6) < 0.01); // p = 7, c = 2
    CHECK(std::abs(p[11] + 18.7) < 0.01); // p = 8, c = 2
    CHECK(std::abs(p[12] + 21.8) < 0.01); // p = 9, c = 2

    p = chan[1].path_gain[0];
    p /= p[0]; // Normalize
    p.transform(linear_2_dB);

    CHECK(std::abs(p[0] + 0.00) < 0.01); // p = 1, c = 1
    CHECK(std::abs(p[1] + 5.40) < 0.01); // p = 2, c = 1
    CHECK(std::abs(p[2] + 10.8) < 0.01); // p = 3, c = 1
    CHECK(std::abs(p[3] + 3.20) < 0.01); // p = 3, c = 2

    p = chan[2].path_gain[0];
    p /= p[0]; // Normalize
    p.transform(linear_2_dB);

    CHECK(std::abs(p[0] + 0.00) < 0.01); // p = 1, c = 1
    CHECK(std::abs(p[1] + 5.40) < 0.01); // p = 2, c = 1
    CHECK(std::abs(p[2] + 10.8) < 0.01); // p = 3, c = 1
    CHECK(std::abs(p[3] + 3.20) < 0.01); // p = 3, c = 2

    // Check LOS steering matrix (should only contain phasors multiplied by path gain)
    arma::mat A = arma::abs(chan[0].coeff[0].slice(0));
    A /= std::sqrt(chan[0].path_gain[0][0]);

    CHECK(arma::all(arma::abs(arma::vectorise(A) - 1.0) < 1e-12));

    auto d = arma::mat(chan[0].delay[0].memptr(), 4 * 4, 13);
    d *= 1e9;

    CHECK(arma::all(arma::abs(d.col(0) - 0.0) < 1.5));
    CHECK(arma::all(arma::abs(d.col(1) - 0.0) < 1.5));
    CHECK(arma::all(arma::abs(d.col(2) - 10.0) < 1.5));
    CHECK(arma::all(arma::abs(d.col(3) - 20.0) < 1.5));
    CHECK(arma::all(arma::abs(d.col(4) - 20.0) < 1.5));
    CHECK(arma::all(arma::abs(d.col(5) - 30.0) < 1.5));
    CHECK(arma::all(arma::abs(d.col(6) - 30.0) < 1.5));
    CHECK(arma::all(arma::abs(d.col(7) - 40.0) < 1.5));
    CHECK(arma::all(arma::abs(d.col(8) - 40.0) < 1.5));
    CHECK(arma::all(arma::abs(d.col(9) - 50.0) < 1.5));
    CHECK(arma::all(arma::abs(d.col(10) - 60.0) < 1.5));
    CHECK(arma::all(arma::abs(d.col(11) - 70.0) < 1.5));
    CHECK(arma::all(arma::abs(d.col(12) - 80.0) < 1.5));

    d = arma::mat(chan[1].delay[0].memptr(), 4 * 4, 12);
    d *= 1e9;

    CHECK(arma::all(arma::abs(d.col(0) - 0.0) < 1.5));
    CHECK(arma::all(arma::abs(d.col(1) - 10.0) < 1.5));
    CHECK(arma::all(arma::abs(d.col(2) - 20.0) < 1.5));
    CHECK(arma::all(arma::abs(d.col(3) - 20.0) < 1.5));
    CHECK(arma::all(arma::abs(d.col(4) - 30.0) < 1.5));
    CHECK(arma::all(arma::abs(d.col(5) - 30.0) < 1.5));
    CHECK(arma::all(arma::abs(d.col(6) - 40.0) < 1.5));
    CHECK(arma::all(arma::abs(d.col(7) - 40.0) < 1.5));
    CHECK(arma::all(arma::abs(d.col(8) - 50.0) < 1.5));
    CHECK(arma::all(arma::abs(d.col(9) - 60.0) < 1.5));
    CHECK(arma::all(arma::abs(d.col(10) - 70.0) < 1.5));
    CHECK(arma::all(arma::abs(d.col(11) - 80.0) < 1.5));

    // A floor puts the station 3 m higher
    CHECK(chan[0].rx_pos[2] == 0.0);
    CHECK(chan[1].rx_pos[2] == 0.0);
    CHECK(chan[2].rx_pos[2] == 3.0);
}

TEST_CASE("IEEE Chan - A + Doppler Shift")
{
    double fGHz = 2.4;
    double tap_spacing_ns = 10.0;
    double observation_time_s = 10.0;
    double update_interval = 0.0025;
    double speed_station_kmh = 50.0;

    auto ant = quadriga_lib::generate_antenna<double>("omni", 30.0);

    // STA 4.99 m east of the AP, heading 180° (towards the AP), no environment motion
    auto chan = quadriga_lib::get_channels_ieee_indoor(ant, ant, "A", fGHz * 1e9, 0, -1, {}, tap_spacing_ns / 1e9, 20, {},
                                                       {}, {observation_time_s, update_interval},
                                                       {speed_station_kmh / 3.6, 0.0}, {{4.99}, {0.0}}, {}, {180.0});

    arma::uword w = chan[0].n_snap();
    double Delta_t = update_interval; // snapshot spacing

    arma::vec Doppler_axis_Hz(w);
    for (arma::uword i = 0; i < w; ++i)
    {
        double x = static_cast<double>(i) / static_cast<double>(w) - 0.5;
        Doppler_axis_Hz(i) = x / Delta_t;
    }

    arma::vec pilot_grid = arma::regspace<arma::vec>(0.0, 0.01, 1.0);
    double BW = 100e6;

    arma::cx_cube hmat;
    arma::cx_mat H(pilot_grid.n_elem, w);
    for (arma::uword i = 0; i < w; ++i)
    {
        quadriga_lib::freq_response<double>(chan[0].coeff[i], chan[0].delay[i], pilot_grid, BW, hmat);
        H.col(i) = arma::vectorise(hmat);
    }

    arma::cx_mat G = arma::ifft2(H); // 2D IFFT
    {                                // FFTshift
        arma::uword N = G.n_cols;
        arma::uword p = N / 2;

        arma::cx_mat tmp(G.n_rows, N);
        tmp.cols(0, N - p - 1) = G.cols(p, N - 1);
        tmp.cols(N - p, N - 1) = G.cols(0, p - 1);

        G = tmp;
    }

    arma::mat P = arma::square(arma::abs(G)); // power
    arma::rowvec DS_lin = arma::sum(P, 0);    // sum over delay (rows)
    arma::vec DS_dB = 10.0 * arma::log10(DS_lin.t() + 1e-12);

    REQUIRE(DS_dB.n_elem == static_cast<arma::uword>(w));
    REQUIRE(Doppler_axis_Hz.n_elem == static_cast<arma::uword>(w));

    // The spectrum peak lies at the Doppler shift of the station speed
    arma::uword idx_max;
    DS_dB.max(idx_max);
    double f_at_max = Doppler_axis_Hz(idx_max);

    double v = speed_station_kmh / 3.6;
    double c0 = 3.0e8;
    double fc = fGHz * 1.0e9;
    double fD_expected = v / c0 * fc;

    REQUIRE(std::abs(std::abs(f_at_max) - fD_expected) < 5.0); // loose check
}

TEST_CASE("IEEE Chan - C + TGn Bell Doppler integrated shape")
{
    // Static STA, TGn environment speed: power fractions of the bell spectrum S(f) = 1 / (1 + 9 (f / f_d)^2) within
    // +-f_d and +-2 f_d, averaged over 8 realizations. Measured over 30 realizations: R1 0.807 +- 0.081, R2 0.927 +- 0.053
    // (per realization); the draws are truncated at 5 f_d, which raises R2 by about 0.03 above the analytic value.
    double fGHz = 2.4;
    double observation_time_s = 20.0;
    double update_interval = 0.01; // 100 Hz sampling -> 0.05 Hz resolution
    double speed_env_kmh = 1.2;    // TGn environmental speed

    auto ant = quadriga_lib::generate_antenna<double>("omni", 30.0);

    arma::vec DS_lin;
    for (arma::sword seed = 1234; seed < 1242; ++seed)
    {
        auto chan = quadriga_lib::get_channels_ieee_indoor(ant, ant, "C", fGHz * 1e9, 1, seed, {}, 10e-9, 100, {}, {},
                                                           {observation_time_s, update_interval}, {0.0, speed_env_kmh / 3.6});
        arma::vec D = arma::sum(calc_Doppler_profile(chan[0], update_interval), 0).t();
        REQUIRE(arma::accu(D) > 0.0);
        D /= arma::accu(D); // Normalise so that integral over all f is 1
        if (DS_lin.is_empty())
            DS_lin.zeros(D.n_elem);
        DS_lin += D / 8.0;
    }

    // ----- Doppler axis ------------------------------------------------------
    arma::uword w = DS_lin.n_elem;
    arma::vec Doppler_axis_Hz(w);
    for (arma::uword i = 0; i < w; ++i)
        Doppler_axis_Hz(i) = (static_cast<double>(i) / static_cast<double>(w) - 0.5) / update_interval;

    // ----- Analytic TGn fractions R(F) ---------------------------------------
    double lambda = 3.0e8 / (fGHz * 1e9);
    double f_d = speed_env_kmh / 3.6 / lambda; // Doppler spread
    auto R_analytic = [&](double F)
    { return (2.0 / 3.141592653589793) * std::atan(3.0 * F / f_d); };

    // ----- Empirical fractions R_sim(F) from the discrete spectrum ------------
    auto R_sim = [&](double F)
    { return arma::accu(DS_lin.elem(arma::find(arma::abs(Doppler_axis_Hz) <= F))); };

    double R1_sim = R_sim(f_d), R2_sim = R_sim(2.0 * f_d);
    CHECK(std::abs(R1_sim - R_analytic(f_d)) < 0.10);       // ~0.80; 3 std of the mean of 8 + bias of the window
    CHECK(std::abs(R2_sim - R_analytic(2.0 * f_d)) < 0.10); // ~0.89; 3 std of the mean of 8 + truncation bias

    // Also check monotonicity and sanity
    CHECK(R1_sim > 0.5);    // at least half the power within ±f_d
    CHECK(R2_sim > R1_sim); // more power within ±2f_d than within ±f_d
    CHECK(R2_sim < 1.0);    // not all power concentrated near DC
}

TEST_CASE("IEEE Chan - B + TGac Channel interpolation")
{
    arma::mat pow;
    arma::vec delay;
    ieee_link_paths("C", 2.4e9, 5e-9, pow, delay);

    // Check IEEE 802.11-09/0569r0
    arma::vec delay_ns = delay * 1e9;
    CHECK(delay_ns.n_elem == 35ULL);
    arma::vec T = {0, 0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 60, 65, 65, 70, 70, 75, 75, 80, 80, 85, 85, 90, 90, 95, 110, 115, 140, 145, 170, 175, 200};
    CHECK(arma::approx_equal(delay_ns, T, "absdiff", 1e-6));

    arma::vec power_linear = arma::sum(pow, 0).t();

    auto linear_2_dB = [](double x)
    { return 10.0 * std::log10(x); };

    power_linear.transform(linear_2_dB);
    power_linear -= power_linear[0] + 3.0103; // KF = 0 dB for first tap

    T = {3.01, 3.01, 1.05, 2.1, 3.2, 4.3, 5.4, 6.5, 7.55, 8.6, 9.7, 10.8, 11.9, 13.0,
         5.0, 14.1, 6.1, 15.2, 7.2, 16.25, 8.25, 17.3, 9.3, 18.4, 10.4, 19.5, 11.5,
         12.05, 13.7, 14.05, 15.8, 16.17, 18.0, 18.37, 20.2};
    CHECK(arma::approx_equal(power_linear, -T, "absdiff", 0.01));
}

TEST_CASE("IEEE Chan - TGn and TGac delay spread")
{
    arma::mat pow;
    arma::vec delay;

    auto linear_2_dB = [](double x)
    { return 10.0 * std::log10(x); };

    auto rms_delay_spread = [](const arma::vec &delay_ns, const arma::vec &power_linear)
    {
        const arma::uword n = delay_ns.n_elem;
        if (power_linear.n_elem != n)
            throw std::invalid_argument("size mismatch");

        const double *d = delay_ns.memptr();
        const double *p = power_linear.memptr();

        double P = 0.0;
        for (arma::uword i = 0; i < n; ++i)
            P += p[i];
        if (!(P > 0.0))
            return 0.0;

        double sum1 = 0.0; // sum(p * d)
        double sum2 = 0.0; // sum(p * d^2)
        for (arma::uword i = 0; i < n; ++i)
        {
            const double di = d[i];
            const double pi = p[i];
            sum1 += pi * di;
            sum2 += pi * di * di;
        }

        const double mean = sum1 / P;
        const double mean_sq = sum2 / P;

        double var = mean_sq - mean * mean;
        if (var < 0.0)
            var = 0.0; // guard tiny negative from rounding
        return std::sqrt(var);
    };

    double drms;
    arma::vec power_linear, pow_log, delay_ns, T;

    // TGn, model B
    ieee_link_paths("B", 2.4e9, 10e-9, pow, delay);
    delay_ns = delay * 1e9;
    power_linear = arma::sum(pow, 0).t();
    drms = rms_delay_spread(delay_ns, power_linear);
    CHECK(std::abs(drms - 15.648) < 0.1);

    pow_log = power_linear;
    pow_log[1] += pow_log[0];
    pow_log = pow_log.tail(pow_log.n_elem - 1);
    pow_log.transform(linear_2_dB);
    pow_log -= pow_log[0];

    T = {0, 10, 20, 20, 30, 30, 40, 40, 50, 60, 70, 80};
    CHECK(arma::approx_equal(delay_ns.tail(delay_ns.n_elem - 1), T, "absdiff", 0.01));

    T = {0, 5.4, 10.8, 3.2, 16.2, 6.3, 21.7, 9.4, 12.5, 15.6, 18.7, 21.8};
    CHECK(arma::approx_equal(pow_log, -T, "absdiff", 0.01));

    // TGn, model C
    ieee_link_paths("C", 2.4e9, 10e-9, pow, delay);
    delay_ns = delay * 1e9;
    power_linear = arma::sum(pow, 0).t();
    drms = rms_delay_spread(delay_ns, power_linear);
    CHECK(std::abs(drms - 33.433) < 0.1);

    pow_log = power_linear;
    pow_log[1] += pow_log[0];
    pow_log = pow_log.tail(pow_log.n_elem - 1);
    pow_log.transform(linear_2_dB);
    pow_log -= pow_log[0];

    T = {0, 10, 20, 30, 40, 50, 60, 60, 70, 70, 80, 80, 90, 90, 110, 140, 170, 200};
    CHECK(arma::approx_equal(delay_ns.tail(delay_ns.n_elem - 1), T, "absdiff", 0.01));

    T = {0, 2.1, 4.3, 6.5, 8.6, 10.8, 13.0, 5.0, 15.2, 7.2, 17.3, 9.3, 19.5, 11.5, 13.7, 15.8, 18.0, 20.2};
    CHECK(arma::approx_equal(pow_log, -T, "absdiff", 0.01));

    // TGn, model D
    ieee_link_paths("D", 2.4e9, 10e-9, pow, delay);
    delay_ns = delay * 1e9;
    power_linear = arma::sum(pow, 0).t();
    drms = rms_delay_spread(delay_ns, power_linear);
    CHECK(std::abs(drms - 49.953) < 0.25);

    pow_log = power_linear;
    pow_log[1] += pow_log[0];
    pow_log = pow_log.tail(pow_log.n_elem - 1);
    pow_log.transform(linear_2_dB);
    pow_log -= pow_log[0];

    T = {0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 110, 110, 140, 140, 170, 170, 200, 200, 240, 240, 240, 290, 290, 290, 340, 340, 390};
    CHECK(arma::approx_equal(delay_ns.tail(delay_ns.n_elem - 1), T, "absdiff", 0.01));

    T = {0, 0.9, 1.7, 2.6, 3.5, 4.3, 5.2, 6.1, 6.9, 7.8, 9.0, 6.6, 11.1, 9.5, 13.7, 12.1, 16.3, 14.7, 19.3, 17.4, 18.8, 23.2, 21.9, 23.2, 25.5, 25.2, 26.7};
    CHECK(arma::approx_equal(pow_log, -T, "absdiff", 0.01));

    // TGn, model E
    ieee_link_paths("E", 2.4e9, 10e-9, pow, delay);
    delay_ns = delay * 1e9;
    power_linear = arma::sum(pow, 0).t();
    drms = rms_delay_spread(delay_ns, power_linear);
    CHECK(std::abs(drms - 98.99) < 0.1);

    pow_log = power_linear;
    pow_log[1] += pow_log[0];
    pow_log = pow_log.tail(pow_log.n_elem - 1);
    pow_log.transform(linear_2_dB);
    pow_log -= pow_log[0] + 2.6;

    T = {0, 10, 20, 30, 50, 50, 80, 80, 110, 110, 140, 140, 180, 180, 180, 230, 230, 230, 280, 280, 280, 330,
         330, 330, 380, 380, 380, 430, 430, 430, 490, 490, 490, 490, 560, 560, 640, 730};
    CHECK(arma::approx_equal(delay_ns.tail(delay_ns.n_elem - 1), T, "absdiff", 0.01));

    T = {2.6, 3.0, 3.5, 3.9, 4.5, 1.8, 5.6, 3.2, 6.9, 4.5, 8.2, 5.8, 9.8, 7.1, 7.9, 11.7, 9.9, 9.6, 13.9, 10.3,
         14.2, 16.1, 14.3, 13.8, 18.3, 14.7, 18.6, 20.5, 18.7, 18.1, 22.9, 19.9, 22.8, 20.6, 22.4, 20.5, 20.7, 24.6};
    CHECK(arma::approx_equal(pow_log, -T, "absdiff", 0.01));

    // TGn, model F
    ieee_link_paths("F", 2.4e9, 10e-9, pow, delay);
    delay_ns = delay * 1e9;
    power_linear = arma::sum(pow, 0).t();
    drms = rms_delay_spread(delay_ns, power_linear);
    CHECK(std::abs(drms - 148.92) < 0.15);

    pow_log = power_linear;
    pow_log[1] += pow_log[0];
    pow_log = pow_log.tail(pow_log.n_elem - 1);
    pow_log.transform(linear_2_dB);
    pow_log -= pow_log[0] + 3.3;

    T = {0, 10, 20, 30, 50, 50, 80, 80, 110, 110, 140, 140, 180, 180, 180, 230, 230, 230, 280, 280, 280, 330, 330, 330,
         400, 400, 400, 400, 490, 490, 490, 490, 600, 600, 600, 600, 600, 730, 730, 880, 1050};
    CHECK(arma::approx_equal(delay_ns.tail(delay_ns.n_elem - 1), T, "absdiff", 0.01));

    T = {3.3, 3.6, 3.9, 4.2, 4.6, 1.8, 5.3, 2.8, 6.2, 3.5, 7.1, 4.4, 8.2, 5.3, 5.7, 9.5, 7.4, 6.7, 11, 7, 10.4, 12.5, 10.3, 9.6,
         14.3, 10.4, 14.1, 8.8, 16.7, 13.8, 12.7, 13.3, 19.9, 15.7, 18.5, 18.7, 12.9, 19.9, 14.2, 16.3, 21.2};
    CHECK(arma::approx_equal(pow_log, -T, "absdiff", 0.01));

    // TGac, model B
    ieee_link_paths("B", 2.4e9, 5e-9, pow, delay);
    delay_ns = delay * 1e9;
    power_linear = arma::sum(pow, 0).t();
    drms = rms_delay_spread(delay_ns, power_linear);
    CHECK(std::abs(drms - 15.933) < 0.1);

    // TGac, model C
    ieee_link_paths("C", 2.4e9, 5e-9, pow, delay);
    delay_ns = delay * 1e9;
    power_linear = arma::sum(pow, 0).t();
    drms = rms_delay_spread(delay_ns, power_linear);
    CHECK(std::abs(drms - 33.278) < 0.1);

    // TGac, model D
    ieee_link_paths("D", 2.4e9, 5e-9, pow, delay);
    delay_ns = delay * 1e9;
    power_linear = arma::sum(pow, 0).t();
    drms = rms_delay_spread(delay_ns, power_linear);
    CHECK(std::abs(drms - 49.402) < 0.25);

    // TGac, model E
    ieee_link_paths("E", 2.4e9, 5e-9, pow, delay);
    delay_ns = delay * 1e9;
    power_linear = arma::sum(pow, 0).t();
    drms = rms_delay_spread(delay_ns, power_linear);
    CHECK(std::abs(drms - 97.249) < 0.1);

    // TGac, model F
    ieee_link_paths("F", 2.4e9, 5e-9, pow, delay);
    delay_ns = delay * 1e9;
    power_linear = arma::sum(pow, 0).t();
    drms = rms_delay_spread(delay_ns, power_linear);
    CHECK(std::abs(drms - 142.14) < 0.1);
}

TEST_CASE("IEEE Chan - Doppler from moving vehicle")
{
    double fGHz = 2.4;
    double tap_spacing_ns = 10;
    double observation_time_s = 2.0;
    double update_interval = 0.004;    // 250 Hz sampling -> 0.5 Hz resolution
    double speed_station_kmh = 0.0;  // TGn: stations static
    double speed_env_kmh = 0.0;      // TGn environmental speed
    double speed_vehicle_kmh = 40.0; // moving vehicle of model F

    auto ant = quadriga_lib::generate_antenna<double>("omni", 30.0);

    auto chan = quadriga_lib::get_channels_ieee_indoor(ant, ant, "F", fGHz * 1e9, 1, 1234, {}, tap_spacing_ns / 1e9, 100, {},
                                                       {}, {observation_time_s, update_interval},
                                                       {speed_station_kmh / 3.6, speed_env_kmh / 3.6, speed_vehicle_kmh / 3.6});

    auto P = calc_Doppler_profile(chan[0], update_interval);

    arma::vec DS_lin = arma::sum(P, 0).t(); // sum over delay
    const arma::uword w = DS_lin.n_elem;
    auto f_bin = [&](arma::uword i)
    { return (double(i) / double(w) - 0.5) / update_interval; };

    // Static STA and environment: the peak lies at 0 Hz (within one bin)
    CHECK(std::abs(f_bin(DS_lin.index_max())) < 1.0 / (double(w) * update_interval));

    // The spike of the moving vehicle at +89 Hz (40 km/h at 2.4 GHz, approaching), none at -89 Hz. Measured over 30
    // realizations: spike share of the total power 0.028 +- 0.016 (min. 0.0028), mirror / spike below 1e-3.
    const double f_spike = speed_vehicle_kmh / 3.6 / (299792458.0 / (fGHz * 1e9));
    double spike = 0.0, mirror = 0.0;
    for (arma::uword i = 0; i < w; ++i)
    {
        spike += std::abs(f_bin(i) - f_spike) < 0.15 * f_spike ? DS_lin(i) : 0.0;
        mirror += std::abs(f_bin(i) + f_spike) < 0.15 * f_spike ? DS_lin(i) : 0.0;
    }
    CHECK(spike > 1e-3 * arma::accu(DS_lin));
    CHECK(mirror < 1e-2 * spike);
}

TEST_CASE("IEEE Chan - Reciprocity")
{
    // The uplink is the plain transpose of the downlink for every snapshot and path: the reciprocal channel in
    // the baseband convention of the library (as get_channels_spherical with TX and RX swapped). A moving
    // station gives the same Doppler shift in both directions; a conjugate transpose would reverse it.
    double fc = 2.4e9;
    auto ant_AP = quadriga_lib::generate_antenna<double>("ula", 1.0, fc, {}, {1, 4}, {0.5});
    auto ant_STA = quadriga_lib::generate_antenna<double>("ula", 1.0, fc, {}, {1, 2}, {0.7});

    arma::vec pilot_grid = arma::regspace<arma::vec>(-0.5, 0.01, 0.5);

    for (std::string type : {"B", "F"})
    {
        auto chan_down = quadriga_lib::get_channels_ieee_indoor(ant_AP, ant_STA, type, fc, 2, 1234, {}, 5e-9, 100, {}, {},
                                                                {0.02, 0.004}, {5.0 / 3.6, 1.2 / 3.6, 40.0 / 3.6});
        auto chan_up = quadriga_lib::get_channels_ieee_indoor(ant_AP, ant_STA, type, fc, 2, 1234, "uplink", 5e-9, 100, {}, {},
                                                              {0.02, 0.004}, {5.0 / 3.6, 1.2 / 3.6, 40.0 / 3.6});
        REQUIRE(chan_down.size() == 2);
        REQUIRE(chan_up.size() == 2);

        for (size_t u = 0; u < 2; ++u)
        {
            const auto &dl = chan_down[u];
            const auto &ul = chan_up[u];

            REQUIRE(dl.n_rx() == 2);
            REQUIRE(dl.n_tx() == 4);
            REQUIRE(ul.n_rx() == 4);
            REQUIRE(ul.n_tx() == 2);
            REQUIRE(dl.n_snap() == 6);
            REQUIRE(ul.n_snap() == 6);

            // Positions and orientations are swapped; the moving station is the transmitter in the uplink
            CHECK(arma::approx_equal(ul.tx_pos, dl.rx_pos, "absdiff", 0.0));
            CHECK(arma::approx_equal(ul.rx_pos, dl.tx_pos, "absdiff", 0.0));
            CHECK(arma::approx_equal(ul.tx_orientation, dl.rx_orientation, "absdiff", 0.0));
            CHECK(arma::approx_equal(ul.rx_orientation, dl.tx_orientation, "absdiff", 0.0));
            CHECK(ul.tx_pos.n_cols == 6);

            double max_err = 0.0, max_err_conj = 0.0, max_err_f = 0.0, max_h = 0.0;
            for (arma::uword s = 0; s < 6; ++s)
            {
                REQUIRE(ul.n_path()[s] == dl.n_path()[s]);
                CHECK(arma::approx_equal(ul.path_gain[s], dl.path_gain[s], "absdiff", 0.0));

                for (arma::uword k = 0; k < dl.n_path()[s]; ++k)
                {
                    arma::cx_mat Hdl = dl.coeff[s].slice(k), Hul = ul.coeff[s].slice(k);
                    arma::mat Ddl = dl.delay[s].slice(k), Dul = ul.delay[s].slice(k);

                    max_err = std::max(max_err, arma::abs(Hul.st() - Hdl).max());
                    max_err = std::max(max_err, arma::abs(Dul.t() - Ddl).max());
                    max_err_conj = std::max(max_err_conj, arma::abs(Hul.t() - Hdl).max()); // conjugate transpose
                }

                // Frequency domain: H_up(f) = H_down(f)^T at every frequency, within single precision (the DFT
                // computes sin / cos and sums in float)
                arma::cx_cube hmat_down, hmat_up;
                quadriga_lib::freq_response<double>(dl.coeff[s], dl.delay[s],
                                                             pilot_grid, 100e6, hmat_down);
                quadriga_lib::freq_response<double>(ul.coeff[s], ul.delay[s],
                                                             pilot_grid, 100e6, hmat_up);
                REQUIRE(hmat_up.n_slices == hmat_down.n_slices);
                for (arma::uword f = 0; f < hmat_down.n_slices; ++f)
                    max_err_f = std::max(max_err_f, arma::abs(hmat_up.slice(f) - hmat_down.slice(f).st()).max());
                max_h = std::max(max_h, arma::abs(hmat_down).max());
            }
            CHECK(max_err < 1e-12);
            CHECK(max_err_f < 1e-5 * max_h);
            CHECK(max_err_conj > 1e-6); // the coefficients are complex, so a conjugate would differ
        }
    }
}

TEST_CASE("IEEE Chan - B + Wall loss")
{
    // Wall loss is a deterministic additive term in the path loss. With a fixed seed and otherwise identical inputs,
    // walls don't change path structure or RNG draws, so the SF realisation is identical and the total power ratio
    // in dB equals -n_walls * wall_loss_dB exactly (per STA).

    auto ant = quadriga_lib::generate_antenna<double>("omni", 30.0);
    arma::sword seed = 42;
    auto run = [&](const arma::mat &sta_pos, const quadriga_lib::double_mat &n_walls, double wall_loss_dB)
    {
        return quadriga_lib::get_channels_ieee_indoor(ant, ant, "B", 5.25e9, 0, seed, {}, 10e-9, 20, {}, n_walls, {}, {},
                                                      sta_pos, {}, {}, {NAN, NAN, NAN, NAN, NAN, NAN, wall_loss_dB});
    };

    // ---- Single STA, default wall_loss_dB = 5.0 ------------------------------
    const arma::mat pos1 = arma::vec{3.0, 0.0};
    auto chan_ref = run(pos1, {0.0}, NAN);
    auto chan_w3 = run(pos1, {3.0}, NAN);
    REQUIRE(arma::all(chan_ref[0].n_path() == chan_w3[0].n_path()));

    double P_ref = arma::accu(chan_ref[0].path_gain[0]);
    double P_w3 = arma::accu(chan_w3[0].path_gain[0]);
    CHECK(std::abs(10.0 * std::log10(P_w3 / P_ref) + 15.0) < 1e-10); // -3 * 5 dB

    // ---- Single STA, custom wall_loss_dB = 7.0 (alternative TGax value) -----
    auto chan_w2_7 = run(pos1, {2.0}, 7.0);
    REQUIRE(arma::all(chan_ref[0].n_path() == chan_w2_7[0].n_path()));
    double P_w2_7 = arma::accu(chan_w2_7[0].path_gain[0]);
    CHECK(std::abs(10.0 * std::log10(P_w2_7 / P_ref) + 14.0) < 1e-10); // -2 * 7 dB

    // ---- Per-STA n_walls vector ----------------------------------------------
    const arma::mat pos3 = {{3.0, 3.0, 3.0}, {0.0, 0.0, 0.0}};
    auto chan3_ref = run(pos3, {0.0, 0.0, 0.0}, 5.0);
    auto chan3_w = run(pos3, {1.0, 2.0, 3.0}, 5.0);

    REQUIRE(chan3_ref.size() == 3);
    for (arma::uword u = 0; u < 3; ++u)
    {
        REQUIRE(arma::all(chan3_ref[u].n_path() == chan3_w[u].n_path()));
        double pr = arma::accu(chan3_ref[u].path_gain[0]);
        double pw = arma::accu(chan3_w[u].path_gain[0]);
        double expected = -static_cast<double>(u + 1) * 5.0; // 1, 2, 3 walls
        CHECK(std::abs(10.0 * std::log10(pw / pr) - expected) < 1e-10);
    }
}

TEST_CASE("IEEE Chan - B + TGax floor loss formula")
{
    // For TGax (CarrierFreq >= 1 GHz) the per-floor penetration loss is
    //   FL(n) = 18.3 * n^((n+2)/(n+1) - 0.46)   [dB], for n_floors >= 1
    // (See IEEE 802.11-14/0882r4, Section 3.1.1.) Comparing two runs that both
    // have n_floors > 0 ensures both lose the LOS path, so the path structure
    // and SF realisation are identical at a fixed seed; the total power ratio
    // is then determined purely by the floor-loss term.

    auto ant = quadriga_lib::generate_antenna<double>("omni", 30.0);
    arma::sword seed = 7;

    auto FL = [](double n)
    {
        return 18.3 * std::pow(n, (n + 2.0) / (n + 1.0) - 0.46);
    };

    // The STA at a fixed height, so that floors do not change the distance
    auto run = [&](arma::uword nf)
    {
        return quadriga_lib::get_channels_ieee_indoor(ant, ant, "B", 5.25e9, 0, seed, {}, 10e-9, 20, double(nf), {}, {}, {},
                                                      {{3.0}, {0.0}, {0.0}});
    };

    auto chan1 = run(1);
    double P1 = arma::accu(chan1[0].path_gain[0]);

    for (arma::uword nf : {2u, 3u, 4u})
    {
        auto chan_n = run(nf);
        REQUIRE(arma::all(chan_n[0].n_path() == chan1[0].n_path()));
        double Pn = arma::accu(chan_n[0].path_gain[0]);
        double expected = -(FL(static_cast<double>(nf)) - FL(1.0));
        CHECK(std::abs(10.0 * std::log10(Pn / P1) - expected) < 1e-10);
    }
}
TEST_CASE("IEEE Chan - Doppler sign of a moving station matches get_channels_spherical")
{
    // A station moving along the track given in rx_pos (downlink) or tx_pos (uplink) must see the same phase
    // evolution as the deterministic channel of get_channels_spherical along that track: approaching the AP
    // shortens the path, the coefficient (proportional to exp(-j k d)) rotates as exp(+j 2 pi f_D t), f_D > 0.
    // The uplink (reciprocal channel) has the same Doppler shift as the downlink.

    double fc = 2.4e9, v_kmh = 5.0, dt = 1.0e-3;
    auto ap = quadriga_lib::generate_antenna<double>("ula", 1.0, fc, {}, {1, 2}, {0.5});
    auto sta = quadriga_lib::generate_antenna<double>("ula", 1.0, fc, {}, {1, 2}, {0.5});

    // One STA 50 m from the AP in the direction 30 deg, heading 160 deg: it sees the AP at 50 deg, i.e. it heads 50 deg
    // off the direction to the AP
    const double a30 = 30.0 * arma::datum::pi / 180.0;
    const arma::mat sta_pos = arma::vec{50.0 * std::cos(a30), 50.0 * std::sin(a30)};
    arma::mat M_los = arma::vec({1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0});

    double fD = v_kmh / 3.6 / (299792458.0 / fc) * std::cos(50.0 * arma::datum::pi / 180.0);
    double step_expected = 2.0 * arma::datum::pi * fD * dt; // > 0, approaching

    for (bool uplink : {false, true})
    {
        // Model A, LOS by flag, with a large K-factor: path 0 is the LOS path
        auto chan = quadriga_lib::get_channels_ieee_indoor(ap, sta, "A", fc, 0, 11, uplink ? quadriga_lib::flag_list{"los", "uplink"} : quadriga_lib::flag_list{"los"},
                                                           10e-9, 20, {}, {}, {0.01, dt}, {v_kmh / 3.6, 0.0}, sta_pos, {},
                                                           {160.0}, {60.0});
        const auto &c = chan[0];
        REQUIRE(c.n_snap() == 11);

        arma::mat track = uplink ? c.tx_pos : c.rx_pos;
        arma::vec o_sta = uplink ? c.tx_orientation.col(0) : c.rx_orientation.col(0);
        REQUIRE(track.n_cols == 11);

        std::vector<arma::cx_mat> H_ieee, H_sph;
        for (arma::uword s = 0; s < 11; ++s)
        {
            arma::vec p = track.col(s);
            arma::mat sc = 0.5 * p;
            arma::vec pg = {1.0}, pl = {std::sqrt(p(0) * p(0) + p(1) * p(1) + p(2) * p(2))};
            arma::cube dly;
            arma::cx_cube coeff_sph;
            if (uplink)
                quadriga_lib::get_channels_spherical<double>(sta, ap, {p(0), p(1), p(2)}, {o_sta(0), o_sta(1), o_sta(2)},
                                                             {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, sc, sc, pg, pl, M_los,
                                                             coeff_sph, dly, fc);
            else
                quadriga_lib::get_channels_spherical<double>(ap, sta, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                                             {p(0), p(1), p(2)}, {o_sta(0), o_sta(1), o_sta(2)},
                                                             sc, sc, pg, pl, M_los, coeff_sph, dly, fc);
            H_sph.push_back(coeff_sph.slice(0));
            H_ieee.push_back(c.coeff[s].slice(0));
        }

        // Phase evolution relative to the first snapshot, per MIMO sub-link
        double max_err = 0.0;
        for (arma::uword s = 1; s < 11; ++s)
        {
            arma::cx_mat R_ieee = H_ieee[s] / H_ieee[0];
            arma::cx_mat R_sph = H_sph[s] / H_sph[0];
            max_err = std::max(max_err, arma::abs(R_ieee - R_sph).max());
        }
        CHECK(max_err < 1.0e-3);

        double step = std::arg(H_ieee[1](0, 0) / H_ieee[0](0, 0));
        CHECK(std::abs(step - step_expected) < 1.0e-6);
    }
}

TEST_CASE("IEEE Chan - Floors add attenuation, not delay")
{
    // n_floors adds floor penetration loss (and the TGah shadow fading below 1 GHz) but no extra delay: the station
    // is placed 3 m per floor above the AP, and the same 3-D distance is used for the path lengths and the
    // relative delays, so the first tap stays at 0 for any number of floors.
    auto omni = quadriga_lib::generate_antenna<double>("omni", 10.0);
    arma::vec T = {0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0};

    for (double fc : {5.25e9, 0.9e9})
    {
        auto run = [&](arma::uword nf) // STA 5 m east, 3 m higher per floor; no shadow fading
        {
            return quadriga_lib::get_channels_ieee_indoor(omni, omni, "B", fc, 0, 7, {}, 10e-9, 20, double(nf), {}, {}, {},
                                                          {{5.0}, {0.0}}, {}, {}, {NAN, NAN, NAN, 0.0, 0.0});
        };
        auto ref = run(0);
        REQUIRE(ref[0].n_path()[0] == 12);

        for (arma::uword nf = 1; nf <= 4; ++nf)
        {
            auto ch = run(nf);
            REQUIRE(ch[0].n_path()[0] == 12);

            CHECK(std::abs(ch[0].delay[0](0, 0, 0)) < 1.0e-15);
            arma::vec d = arma::vectorise(ch[0].delay[0]);
            CHECK(arma::approx_equal(d, arma::vectorise(ref[0].delay[0]), "absdiff", 1.0e-18));

            arma::vec du = arma::unique(d) * 1.0e9;
            REQUIRE(du.n_elem == T.n_elem);
            CHECK(arma::approx_equal(du, T, "absdiff", 1.0e-6));

            CHECK(ch[0].rx_pos(2, 0) == 3.0 * double(nf));

            // Floors attenuate
            CHECK(arma::accu(ch[0].path_gain[0]) < arma::accu(ref[0].path_gain[0]));
        }
    }
}

TEST_CASE("IEEE Chan - Number of paths does not depend on distance, floors and walls")
{
    // Zero-power taps are removed from the normalised power-delay profile, before path loss and shadow fading,
    // so the number of paths (and the delay spread) does not depend on the link budget.
    auto omni = quadriga_lib::generate_antenna<double>("omni", 10.0);

    for (double fc : {5.25e9, 0.9e9})
        for (double d : {10.0, 30.0, 40.0, 60.0, 100.0, 300.0})
            for (arma::uword nf : {0, 2, 4})
                for (arma::uword nw : {0, 6})
                {
                    std::vector<quadriga_lib::channel<double>> ch;
                    REQUIRE_NOTHROW(ch = quadriga_lib::get_channels_ieee_indoor(omni, omni, "F", fc, 0, 7, {}, 10e-9, 20, double(nf),
                                                                                double(nw), {}, {0.0, NAN, 0.0}, {{d}, {0.0}},
                                                                                {}, {}, {NAN, NAN, NAN, 0.0, 0.0}));
                    arma::uword n_expected = (d < 30.0 && nf == 0) ? 42 : 41; // LOS only below dBP on the same floor
                    CHECK(ch[0].n_path()[0] == n_expected);
                    CHECK(ch[0].coeff[0].is_finite());
                    CHECK(arma::all(ch[0].path_gain[0] > 0.0));
                }
}

TEST_CASE("IEEE Chan - Override rules")
{
    // NaN in modelpar selects the model default. kf_dB, xpr_nlos_dB and xpr_los_dB accept every other value, +-Inf
    // included. The SF spreads must otherwise be finite and >= 0, d_bp finite and > 0 (a zero breakpoint gives log10(0)).
    auto omni = quadriga_lib::generate_antenna<double>("omni", 10.0);
    const double nan = arma::datum::nan, inf = arma::datum::inf;
    auto run = [&](double kf_dB, double xpr_dB, double sf_los, double sf_nlos, double dbp, double xpr_los_dB = NAN)
    {
        return quadriga_lib::get_channels_ieee_indoor(omni, omni, "B", 5.25e9, 0, 7, {}, 10e-9, 20, {}, {}, {}, {},
                                                      {{8.0}, {0.0}}, {}, {}, {kf_dB, xpr_dB, xpr_los_dB, sf_los, sf_nlos, dbp});
    };

    for (double v : {-1.0, inf, -inf})
    {
        INFO("v " << v);
        CHECK_THROWS_AS(run(nan, nan, v, nan, nan), std::invalid_argument);
        CHECK_THROWS_AS(run(nan, nan, nan, v, nan), std::invalid_argument);
        CHECK_THROWS_AS(run(nan, nan, nan, nan, v), std::invalid_argument);
    }
    CHECK_THROWS_AS(run(nan, nan, nan, nan, 0.0), std::invalid_argument);
    CHECK_NOTHROW(run(nan, nan, 0.0, 0.0, nan));

    for (double v : {-1.0, 0.0, -60.0, 60.0, inf, -inf})
    {
        INFO("v " << v);
        std::vector<quadriga_lib::channel<double>> ch;
        REQUIRE_NOTHROW(ch = run(v, nan, nan, nan, nan));
        CHECK(ch[0].coeff[0].is_finite());
        REQUIRE_NOTHROW(ch = run(nan, v, nan, nan, nan));
        CHECK(ch[0].coeff[0].is_finite());
        REQUIRE_NOTHROW(ch = run(nan, nan, nan, nan, nan, v));
        CHECK(ch[0].coeff[0].is_finite());
    }

    // NaN equals the model default (model B: XPR 10 lg 2 = 3.01 dB, LOS XPR 10 dB, breakpoint 5 m); the XPR passes
    // through dB, so the coefficients agree within rounding
    auto ch_nan = run(nan, nan, nan, nan, nan), ch_def = run(nan, 10.0 * std::log10(2.0), nan, nan, 5.0, 10.0);
    const double scale = arma::abs(ch_nan[0].coeff[0]).max();
    CHECK(arma::approx_equal(ch_nan[0].coeff[0], ch_def[0].coeff[0], "absdiff", 1e-12 * scale));
}

TEST_CASE("IEEE Chan - Infinite and extreme K-factor and XPR in dB")
{
    // kf_dB = -Inf gives the LOS path no power and Inf the first NLOS tap; that path is left out, and the tap power
    // goes to the other one. +-4000 dB overflow or underflow to the same linear values. xpr_nlos_dB = Inf gives no
    // cross-polar power, -Inf only cross-polar power. All give finite coefficients, delays and path gains.
    // STA 3 m from the AP: LOS in all models.
    auto xpol = quadriga_lib::generate_antenna<double>("xpol", 10.0);
    const double nan = arma::datum::nan, inf = arma::datum::inf;
    struct row
    {
        const char *m;
        arma::uword n_los;
    };
    for (const row &t : {row{"A", 2}, row{"B", 13}, row{"D", 28}, row{"F", 42}})
        for (double obs : {0.0, 0.01})
        {
            INFO("model " << t.m << ", observation_time " << obs);
            const arma::uword n_snap = obs == 0.0 ? 1 : 11;
            auto run = [&](double kf_dB, double xpr_dB)
            {
                return quadriga_lib::get_channels_ieee_indoor(xpol, xpol, t.m, 5.25e9, 0, 7, {}, 10e-9, 20, {}, {}, {obs, 1e-3},
                                                              {3.0 / 3.6}, {{3.0}, {0.0}}, {}, {}, {kf_dB, xpr_dB})[0];
            };
            auto check = [&](const quadriga_lib::channel<double> &c, arma::uword n_path)
            {
                REQUIRE(c.n_snap() == n_snap);
                for (arma::uword s = 0; s < n_snap; ++s)
                {
                    CHECK(c.coeff[s].n_slices == n_path);
                    CHECK(c.delay[s].n_slices == n_path);
                    CHECK(c.path_gain[s].n_elem == n_path);
                    CHECK(c.coeff[s].is_finite());
                    CHECK(c.delay[s].is_finite());
                    CHECK(c.path_gain[s].is_finite());
                    CHECK(arma::all(c.path_gain[s] > 0.0)); // no path without power is left
                }
            };

            const auto ref = run(nan, nan);
            check(ref, t.n_los);
            for (double kf_dB : {-inf, -4000.0, 4000.0, inf})
            {
                INFO("kf_dB " << kf_dB);
                const auto c = run(kf_dB, nan);
                check(c, t.n_los - 1);

                // Path 0 holds the whole first tap; the other paths are unchanged
                if (obs == 0.0)
                {
                    const arma::vec &g = c.path_gain[0], &g0 = ref.path_gain[0];
                    CHECK(std::abs(g(0) / (g0(0) + g0(1)) - 1.0) < 1e-12);
                    if (t.n_los > 2)
                        CHECK(arma::approx_equal(g.tail(t.n_los - 2), g0.tail(t.n_los - 2), "reldiff", 1e-12));
                }

                // Path 0 is the LOS path for K = Inf (cross-polar power 10 dB below the co-polar one, the default LOS
                // XPR), an NLOS tap for K = 0
                const arma::cx_mat H = c.coeff[0].slice(0);
                const double co = std::norm(H(0, 0)) + std::norm(H(1, 1)), cross = std::norm(H(1, 0)) + std::norm(H(0, 1));
                if (kf_dB > 0.0)
                    CHECK(std::abs(cross / co - 0.1) < 1e-10);
                else
                    CHECK(cross > 1e-6 * co);
            }
            for (double xpr_dB : {-inf, -4000.0, 4000.0, inf})
            {
                INFO("xpr_nlos_dB " << xpr_dB);
                check(run(nan, xpr_dB), t.n_los);
            }

            // Finite values: a path is removed only when its power is practically zero (about 140 dB below the rest)
            for (double kf_dB : {-100.0, 100.0})
                check(run(kf_dB, nan), t.n_los);
            for (double kf_dB : {-200.0, 200.0})
                check(run(kf_dB, nan), t.n_los - 1);

            // Values beyond the double range act like the matching infinity
            for (double s : {-1.0, 1.0})
            {
                const auto a = run(s * 4000.0, s * 4000.0), b = run(s * inf, s * inf);
                for (arma::uword i = 0; i < n_snap; ++i)
                    CHECK(arma::approx_equal(a.coeff[i], b.coeff[i], "absdiff", 1e-12 * arma::abs(b.coeff[i]).max()));
            }
        }
}

TEST_CASE("IEEE Chan - Infinite K-factor and XPR with tap interpolation and several users")
{
    // TGac: 2.5 ns tap spacing, two STAs (the second beyond the breakpoint, LOS by flag); infinite values give finite
    // channels
    auto xpol = quadriga_lib::generate_antenna<double>("xpol", 10.0);
    const double inf = arma::datum::inf;
    for (double v : {-inf, inf})
    {
        INFO("v " << v);
        auto ch = quadriga_lib::get_channels_ieee_indoor(xpol, xpol, "D", 5.25e9, 0, 7, "los", 2.5e-9, 20, {}, {},
                                                         {0.003, 1e-3}, {3.0 / 3.6}, {{3.0, 40.0}, {0.0, 0.0}}, {}, {}, {v, v});
        REQUIRE(ch.size() == 2);
        for (const auto &c : ch)
            for (arma::uword s = 0; s < c.n_snap(); ++s)
            {
                CHECK(c.coeff[s].is_finite());
                CHECK(c.delay[s].is_finite());
                CHECK(c.path_gain[s].is_finite());
                CHECK(arma::all(c.path_gain[s] > 0.0));
            }
        CHECK(ch[0].n_path()[0] == ch[1].n_path()[0]); // both STAs LOS: the same paths
    }
}

TEST_CASE("IEEE Chan - Non-finite observation time and update interval")
{
    auto omni = quadriga_lib::generate_antenna<double>("omni", 10.0);
    auto run = [&](const arma::vec &time_grid)
    {
        return quadriga_lib::get_channels_ieee_indoor(omni, omni, "A", 5.25e9, 1, -1, {}, 10e-9, 20, {}, {}, time_grid);
    };

    CHECK_THROWS_AS(run({INFINITY, 1e-3}), std::invalid_argument);
    CHECK_THROWS_AS(run({NAN, 1e-3}), std::invalid_argument);
    CHECK_THROWS_AS(run({0.1, INFINITY}), std::invalid_argument);
    CHECK_THROWS_AS(run({0.1, NAN}), std::invalid_argument);
    CHECK_THROWS_AS(run({1.0e30, 1e-3}), std::invalid_argument); // snapshot count not representable
    CHECK_THROWS_AS(run({-1.0, 1e-3}), std::invalid_argument);
    CHECK_THROWS_AS(run({0.1, 0.0}), std::invalid_argument);
    CHECK_THROWS_WITH(run({0.1, 1e-3, 1.0}), "Input 'time_grid' must have at most 2 entries: [observation_time, update_interval].");

    CHECK(run({})[0].n_snap() == 1);
    CHECK(run({0.0, 1e-3})[0].n_snap() == 1);
    CHECK(run({0.01, 1e-3})[0].n_snap() == 11);
    CHECK(run({0.01})[0].n_snap() == 11); // default update interval 1 ms
}

TEST_CASE("IEEE Chan - Tap spacing 10 ns / 2^k and non-finite carrier frequency, distance and speeds")
{
    // A tap spacing that is not 10 ns / 2^k (e.g. 7 ns) throws; so do NaN and Inf carrier frequency and STA position, and
    // infinite speeds (NaN in doppler selects the default)
    auto omni = quadriga_lib::generate_antenna<double>("omni", 10.0);
    auto run = [&](double fc, double tap, double dist, double v_sta, double v_env)
    {
        return quadriga_lib::get_channels_ieee_indoor(omni, omni, "B", fc, 0, 7, {}, tap, 20, {}, {}, {}, {v_sta, v_env},
                                                      {{dist}, {0.0}});
    };
    const double fc = 5.25e9, d = 3.0;

    for (double tap : {7.0e-9, 12.0e-9, 4.0e-9, 3.0e-9, 5.000001e-9, 0.0, -10.0e-9, (double)NAN, (double)INFINITY, 1.0e-300})
    {
        INFO("tap " << tap);
        CHECK_THROWS_AS(run(fc, tap, d, 0.0, 0.3), std::invalid_argument);
    }
    for (int k = 0; k <= 6; ++k)
    {
        INFO("k " << k);
        const double tap = 10.0e-9 / std::pow(2.0, k);
        CHECK_NOTHROW(run(fc, tap, d, 0.0, 0.3));
        CHECK_NOTHROW(run(fc, tap * (1.0 + 5e-10), d, 0.0, 0.3)); // within the relative tolerance 1e-9
    }

    for (double bad : {(double)NAN, (double)INFINITY, -(double)INFINITY})
    {
        INFO("bad " << bad);
        CHECK_THROWS_AS(run(bad, 10e-9, d, 0.0, 0.3), std::invalid_argument);
        CHECK_THROWS_AS(run(fc, 10e-9, bad, 0.0, 0.3), std::invalid_argument);
        if (std::isnan(bad))
        {
            CHECK_NOTHROW(run(fc, 10e-9, d, bad, 0.3));
            CHECK_NOTHROW(run(fc, 10e-9, d, 0.0, bad));
        }
        else
        {
            CHECK_THROWS_AS(run(fc, 10e-9, d, bad, 0.3), std::invalid_argument);
            CHECK_THROWS_AS(run(fc, 10e-9, d, 0.0, bad), std::invalid_argument);
        }
    }
}

TEST_CASE("IEEE Chan - The largest seed is valid and reproducible")
{
    auto ant = quadriga_lib::generate_antenna<double>("omni", 30.0);
    const arma::sword s_max = std::numeric_limits<arma::sword>::max();
    auto run = [&]()
    { return quadriga_lib::get_channels_ieee_indoor(ant, ant, "B", 5.25e9, 1, s_max); };
    auto a = run(), b = run();
    CHECK(arma::approx_equal(a[0].coeff[0], b[0].coeff[0], "absdiff", 0.0));
}

TEST_CASE("IEEE Chan - The snapshot mean of the path gain is the model power")
{
    // Same seed with 1 and 100 snapshots: the model power (path gain without antennas) does not depend on the
    // number of snapshots, so the mean over the snapshots of the summed path gain is the same in both runs
    auto omni = quadriga_lib::generate_antenna<double>("omni");
    auto mean_gain = [&](double observation_time, arma::uword n_snap)
    {
        auto ch = quadriga_lib::get_channels_ieee_indoor(omni, omni, "B", 5.25e9, 1, 42, {}, 10e-9, 20, {}, {},
                                                         {observation_time, 1e-3}, {}, {}, {}, {}, {NAN, NAN, NAN, 0.0, 0.0});
        REQUIRE(ch[0].path_gain.size() == n_snap);
        double pg = 0.0;
        for (const auto &g : ch[0].path_gain)
            pg += arma::accu(g);
        return pg / (double)n_snap;
    };
    const double pg_1 = mean_gain(0.0, 1), pg_100 = mean_gain(99e-3, 100);
    CHECK(pg_1 > 0.0);
    CHECK(std::abs(pg_100 - pg_1) < 1e-6 * pg_1);
}

TEST_CASE("IEEE Chan - Several APs: order, names, chan_ind and gain_dB")
{
    // Two APs 3 m high, three STAs at given positions (z = that of AP 1). With "all": all APs of STA 1, then those of
    // STA 2, ...; by default one channel per STA to its serving AP, the row maximum of gain_dB
    auto omni = quadriga_lib::generate_antenna<double>("omni");
    const arma::mat AP = {{-10.0, 10.0}, {0.0, 0.0}, {3.0, 3.0}};
    const arma::mat STA = {{-8.0, 9.0, 1.0}, {1.0, -2.0, 3.0}};
    auto run = [&](const quadriga_lib::flag_list &flags, arma::mat *g, arma::umat *ci)
    {
        return quadriga_lib::get_channels_ieee_indoor(omni, omni, "D", 5.25e9, 0, 3, flags, 10e-9, 20, {}, {}, {}, {}, STA,
                                                      AP, {}, {}, g, ci);
    };

    arma::mat g;
    arma::umat ci;
    auto ch = run("all", &g, &ci);
    REQUIRE(ch.size() == 6);
    REQUIRE(g.n_rows == 3);
    REQUIRE(g.n_cols == 2);
    REQUIRE(ci.n_rows == 5);
    REQUIRE(ci.n_cols == 6);
    CHECK(g.is_finite());
    for (arma::uword s = 0; s < 3; ++s)
        for (arma::uword a = 0; a < 2; ++a)
        {
            const arma::uword c = s * 2 + a;
            CHECK(ch[c].name == "AP" + std::to_string(a + 1) + "_STA" + std::to_string(s + 1));
            CHECK(ci(0, c) == a);
            CHECK(ci(1, c) == s);
            CHECK(ci(2, c) == 0);
            CHECK(ci(3, c) == s * 2 + a);
            CHECK(ci(4, c) == g.row(s).index_max());
            CHECK(arma::approx_equal(ch[c].tx_pos.col(0), AP.col(a), "absdiff", 0.0));
            CHECK(arma::approx_equal(ch[c].rx_pos.col(0), arma::vec{STA(0, s), STA(1, s), 3.0}, "absdiff", 0.0));
        }

    // Default: the serving AP only; the same seed gives the same gain_dB
    arma::mat g1;
    arma::umat ci1;
    auto ch1 = run({}, &g1, &ci1);
    REQUIRE(ch1.size() == 3);
    CHECK(arma::approx_equal(g1, g, "absdiff", 0.0));
    REQUIRE(ci1.n_cols == 3);
    for (arma::uword s = 0; s < 3; ++s)
    {
        const arma::uword a = g.row(s).index_max();
        CHECK(ci1(0, s) == a);
        CHECK(ci1(1, s) == s);
        CHECK(ci1(4, s) == a);
        CHECK(ch1[s].name == "AP" + std::to_string(a + 1) + "_STA" + std::to_string(s + 1));
    }

    // Uplink: reversed names, chan_ind and gain_dB keep the downlink meaning
    arma::mat gu;
    arma::umat ciu;
    auto chu = run({"all", "uplink"}, &gu, &ciu);
    REQUIRE(chu.size() == 6);
    CHECK(chu[3].name == "STA2_AP2");
    CHECK(arma::all(arma::vectorise(ciu == ci)));
    CHECK(arma::approx_equal(gu, g, "absdiff", 0.0));

    // The result feeds calc_capacity: one slice per serving channel
    const arma::cube rate = quadriga_lib::calc_capacity<double>(ch, arma::vec{0.0, 0.5}, 20e6, {}, ci);
    CHECK(rate.n_rows == 2);
    CHECK(rate.n_cols == 1);
    CHECK(rate.n_slices == 3);
    CHECK(rate.is_finite());
    CHECK(arma::all(arma::vectorise(rate) > 0.0));

    // Seeds: the same seed reproduces, another one differs
    auto ch2 = run("all", nullptr, nullptr);
    for (arma::uword c = 0; c < 6; ++c)
        CHECK(arma::approx_equal(ch2[c].coeff[0], ch[c].coeff[0], "absdiff", 0.0));
    arma::mat g4;
    quadriga_lib::get_channels_ieee_indoor(omni, omni, "D", 5.25e9, 0, 4, "all", 10e-9, 20, {}, {}, {}, {}, STA, AP, {}, {}, &g4);
    CHECK(arma::abs(g4 - g).max() > 1e-3);
}

TEST_CASE("IEEE Chan - gain_dB: path loss, shadow fading and antenna gain")
{
    // With omni arrays and no shadow fading, gain_dB is minus the path loss of TGn eq. (1) at the 3D distance, and the
    // summed path gain of a channel is 10^(gain_dB / 10)
    auto omni = quadriga_lib::generate_antenna<double>("omni");
    const double fc = 5.25e9;
    auto pl = [&](double d, double dbp)
    {
        const double pl0 = 20.0 * std::log10(4.0 * arma::datum::pi * fc / 299792458.0);
        return d < dbp ? pl0 + 20.0 * std::log10(d) : pl0 + 20.0 * std::log10(dbp) + 35.0 * std::log10(d / dbp);
    };

    // Model B (breakpoint 5 m): 3 m, 4 m horizontally and 3 m up (5 m), 12 m and 40 m
    const arma::mat STA = {{3.0, 4.0, 12.0, 40.0}, {0.0, 0.0, 0.0, 0.0}, {0.0, 3.0, 0.0, 0.0}};
    const arma::vec d = {3.0, 5.0, 12.0, 40.0};
    auto run = [&](const arma::vec &modelpar, const arma::vec &n_floors, const arma::vec &n_walls, arma::mat &g,
                   const quadriga_lib::arrayant<double> &ap = quadriga_lib::arrayant<double>())
    {
        return quadriga_lib::get_channels_ieee_indoor(ap.e_theta.n_elem ? ap : omni, omni, "B", fc, 0, 5, {}, 10e-9, 20,
                                                      n_floors, n_walls, {}, {}, STA, {}, {}, modelpar, &g);
    };
    const double nan = arma::datum::nan;
    arma::mat g, g2;
    auto ch = run({nan, nan, nan, 0.0, 0.0}, {}, {}, g);
    REQUIRE(g.n_rows == 4);
    REQUIRE(g.n_cols == 1);
    for (arma::uword i = 0; i < 4; ++i)
    {
        CHECK(std::abs(g(i, 0) + pl(d(i), 5.0)) < 1e-6); // single-precision antenna gain
        CHECK(std::abs(arma::accu(ch[i].path_gain[0]) / std::pow(10.0, 0.1 * g(i, 0)) - 1.0) < 1e-6);
    }

    // d_bp changes the slope: 20 m
    run({nan, nan, nan, 0.0, 0.0, 20.0}, {}, {}, g2);
    for (arma::uword i = 0; i < 4; ++i)
        CHECK(std::abs(g2(i, 0) + pl(d(i), 20.0)) < 1e-6);

    // Walls and floors as one value for all and per STA (z given, so floors do not change the distance); above 1 GHz
    // the TGax floor loss 18.3 n^((n + 2) / (n + 1) - 0.46)
    run({nan, nan, nan, 0.0, 0.0, nan, 7.0}, {}, {2.0}, g2);
    CHECK(arma::approx_equal(g2, g - 14.0, "absdiff", 1e-9));
    run({nan, nan, nan, 0.0, 0.0}, {0.0, 1.0, 0.0, 2.0}, {}, g2);
    const arma::vec fl = {0.0, 18.3, 0.0, 18.3 * std::pow(2.0, 4.0 / 3.0 - 0.46)};
    CHECK(arma::approx_equal(g2, g - fl, "absdiff", 1e-9));

    // A directional AP array adds its pattern gain toward the STA: all STAs lie east of the AP, on its boresight in the
    // 2D model (zero elevation)
    auto dir = quadriga_lib::generate_antenna<double>("custom", 1.0, NAN, {60.0, 60.0});
    const arma::uvec i0 = arma::find(arma::abs(dir.azimuth_grid) < 1e-9), j0 = arma::find(arma::abs(dir.elevation_grid) < 1e-9);
    REQUIRE(i0.n_elem == 1);
    REQUIRE(j0.n_elem == 1);
    const double gain0 = 10.0 * std::log10(std::norm(dir.e_theta(j0(0), i0(0), 0)));
    CHECK(gain0 > 5.0);
    run({nan, nan, nan, 0.0, 0.0}, {}, {}, g2, dir);
    CHECK(arma::approx_equal(g2 - g, arma::vec(4, arma::fill::value(gain0)), "absdiff", 1e-6));
}

TEST_CASE("IEEE Chan - Flags los, nlos and nolinkgain")
{
    // Model B (breakpoint 5 m): 3 m is LOS (13 paths), 20 m NLOS (12 paths); the flags force the LOS state, the shadow
    // fading follows it. The same seed gives the same standard normal draw Z: SF = 1 dB * Z (LOS), 2 dB * Z (NLOS).
    auto omni = quadriga_lib::generate_antenna<double>("omni");
    const double fc = 5.25e9, pl0 = 20.0 * std::log10(4.0 * arma::datum::pi * fc / 299792458.0);
    auto run = [&](double d, double nf, const quadriga_lib::flag_list &flags, double &sf)
    {
        arma::mat g;
        auto c = quadriga_lib::get_channels_ieee_indoor(omni, omni, "B", fc, 0, 9, flags, 10e-9, 20, nf, {}, {}, {},
                                                        {{d}, {0.0}, {0.0}}, {}, {}, {NAN, NAN, NAN, 1.0, 2.0}, &g)[0];
        const double pl = d < 5.0 ? pl0 + 20.0 * std::log10(d) : pl0 + 20.0 * std::log10(5.0) + 35.0 * std::log10(d / 5.0);
        sf = g(0, 0) + pl + (nf > 0.0 ? 18.3 : 0.0);
        return c.n_path()[0];
    };
    double z, sf;
    CHECK(run(3.0, 0.0, {}, z) == 13);
    REQUIRE(std::abs(z) > 1e-3);
    CHECK(run(3.0, 0.0, "nlos", sf) == 12);
    CHECK(std::abs(sf - 2.0 * z) < 1e-6); // gain_dB: single-precision antenna gain
    CHECK(run(20.0, 0.0, {}, sf) == 12);
    CHECK(std::abs(sf - 2.0 * z) < 1e-6); // gain_dB: single-precision antenna gain
    CHECK(run(20.0, 0.0, "los", sf) == 13); // also beyond the breakpoint
    CHECK(std::abs(sf - z) < 1e-6);
    CHECK(run(3.0, 1.0, {}, sf) == 12); // another floor above 1 GHz: NLOS
    CHECK(std::abs(sf - 2.0 * z) < 1e-6); // gain_dB: single-precision antenna gain
    CHECK(run(3.0, 1.0, "los", sf) == 13);
    CHECK(std::abs(sf - z) < 1e-6);
    CHECK_THROWS_WITH(run(3.0, 0.0, {"los", "nlos"}, sf), "Input 'flags' cannot have both 'los' and 'nlos'.");

    // nolinkgain: the channel without path loss and shadow fading (model power 1), gain_dB keeps them
    arma::mat g1, g2;
    auto a = quadriga_lib::get_channels_ieee_indoor(omni, omni, "D", fc, 1, 4, {}, 10e-9, 20, {}, {}, {}, {}, {}, {}, {}, {}, &g1)[0];
    auto b = quadriga_lib::get_channels_ieee_indoor(omni, omni, "D", fc, 1, 4, "nolinkgain", 10e-9, 20, {}, {}, {}, {}, {}, {},
                                                    {}, {}, &g2)[0];
    CHECK(arma::approx_equal(g1, g2, "absdiff", 0.0));
    CHECK(g1(0, 0) < -50.0);
    CHECK(std::abs(arma::accu(b.path_gain[0]) - 1.0) < 1e-10);
    const arma::cx_cube scaled = a.coeff[0] * std::pow(10.0, -0.05 * g1(0, 0));
    CHECK(arma::approx_equal(scaled, b.coeff[0], "absdiff", 1e-6 * arma::abs(b.coeff[0]).max()));
}

TEST_CASE("IEEE Chan - Placement: n_sta per AP, sta_pos first, headings")
{
    // Two APs 1 m high, one STA at a given position and 2 placed STAs per AP: STA 1 (given), STAs 2 and 3 at AP 1,
    // STAs 4 and 5 at AP 2, 4.99 m from their AP in the direction of the cluster-1 AoD plus the TGac AoD LOS offset
    auto omni = quadriga_lib::generate_antenna<double>("omni");
    const arma::mat AP = {{0.0, 30.0}, {0.0, 0.0}, {1.0, 1.0}};
    arma::mat g;
    auto ch = quadriga_lib::get_channels_ieee_indoor(omni, omni, "B", 5.25e9, 2, 1, "all", 10e-9, 20, {}, {}, {}, {},
                                                     {{5.0}, {5.0}}, AP, {}, {}, &g);
    REQUIRE(ch.size() == 10);
    REQUIRE(g.n_rows == 5);
    CHECK(arma::approx_equal(ch[0].rx_pos.col(0), arma::vec{5.0, 5.0, 1.0}, "absdiff", 0.0));
    const arma::mat off = qd_ieee_tgac_offsets(5);
    const double deg = arma::datum::pi / 180.0;
    for (arma::uword s = 1; s < 5; ++s)
    {
        const arma::uword a = s < 3 ? 0 : 1;
        const arma::vec p = ch[s * 2].rx_pos.col(0) - AP.col(a);
        CHECK(std::abs(arma::norm(p) - 4.99) < 1e-12);
        CHECK(std::abs(p(2)) < 1e-12);
        CHECK(std::abs(std::remainder(std::atan2(p(1), p(0)) / deg - 225.1 - off(0, s), 360.0)) < 1e-9);
        CHECK(std::abs(std::remainder(ch[s * 2].rx_orientation(2, 0) / deg - (225.1 + off(0, s) + 180.0 - 4.3 - off(2, s)), 360.0)) < 1e-9);
    }

    // Headings of STAs at given positions (one STA: no TGac offsets): by default the STA sees its nearest AP at the
    // cluster-1 AoA (4.3° in model B); a given heading sets rx_orientation, NaN keeps the default
    auto heading = [&](const quadriga_lib::double_mat &ap_pos, const quadriga_lib::double_mat &angles)
    {
        auto c = quadriga_lib::get_channels_ieee_indoor(omni, omni, "B", 5.25e9, 0, 1, {}, 10e-9, 20, {}, {}, {}, {},
                                                        {{15.0}, {5.0}}, ap_pos, angles)[0];
        return c.rx_orientation(2, 0) / deg;
    };
    const arma::mat AP2 = {{0.0, 20.0}, {0.0, 0.0}};
    CHECK(std::abs(std::remainder(heading({}, {}) - (std::atan2(5.0, 15.0) / deg + 180.0 - 4.3), 360.0)) < 1e-9);
    CHECK(std::abs(std::remainder(heading(AP2, {}) - (135.0 + 180.0 - 4.3), 360.0)) < 1e-9); // AP 2 is nearest
    CHECK(std::abs(std::remainder(heading(AP2, {{NAN}, {NAN}, {NAN}}) - (135.0 + 180.0 - 4.3), 360.0)) < 1e-9);
    CHECK(std::abs(heading(AP2, {30.0}) - 30.0) < 1e-12);
}

TEST_CASE("IEEE Chan - time_grid and doppler entries")
{
    // speed_sta moves the STA by speed * t along its heading
    auto omni = quadriga_lib::generate_antenna<double>("omni");
    auto c = quadriga_lib::get_channels_ieee_indoor(omni, omni, "B", 5.25e9, 1, 1, {}, 10e-9, 20, {}, {}, {0.01, 2e-3}, {2.0})[0];
    REQUIRE(c.n_snap() == 6);
    const double h = c.rx_orientation(2, 0);
    for (arma::uword s = 0; s < 6; ++s)
    {
        const double t = 2e-3 * double(s);
        CHECK(arma::approx_equal(c.rx_pos.col(s) - c.rx_pos.col(0), arma::vec{2.0 * t * std::cos(h), 2.0 * t * std::sin(h), 0.0},
                                 "absdiff", 1e-12));
    }

    // Without STA and environment motion a channel is static, except for the fluorescent light of models D and E
    // (mains_freq) and the vehicle reflection of model F (speed_vehicle); relative change per path over 20 ms
    auto change = [&](const char *m, const arma::vec &doppler)
    {
        auto c = quadriga_lib::get_channels_ieee_indoor(omni, omni, m, 5.25e9, 1, 2, {}, 10e-9, 20, {}, {}, {0.02, 1e-3}, doppler)[0];
        double r = 0.0;
        for (arma::uword p = 0; p < c.coeff[0].n_slices; ++p)
            for (arma::uword s = 1; s < c.n_snap(); ++s)
                r = std::max(r, std::abs(c.coeff[s](0, 0, p) - c.coeff[0](0, 0, p)) / std::abs(c.coeff[0](0, 0, p)));
        return r;
    };
    const double nan = arma::datum::nan;
    CHECK(change("B", {0.0, 0.0}) < 1e-12);
    CHECK(change("B", {0.0, nan}) > 1e-3); // TGn environment speed
    CHECK(change("D", {0.0, 0.0, nan, 0.0}) < 1e-12);
    CHECK(change("D", {0.0, 0.0}) > 1e-3); // 50 Hz mains
    CHECK(change("D", {0.0, 0.0, nan, 60.0}) > 1e-3);
    CHECK(change("F", {0.0, 0.0, 0.0}) < 1e-12);
    CHECK(change("F", {0.0, 0.0}) > 1e-3); // 40 km/h vehicle
}

TEST_CASE("IEEE Chan - modelpar reaches the model")
{
    // kf_dB: LOS : first NLOS tap; xpr_nlos_dB and xpr_los_dB = Inf: no cross-polar power on the NLOS and LOS paths,
    // xpr_los_dB = 0: equal co- and cross-polar power on the LOS path. d_bp, wall_loss_dB, sf_los_dB and sf_nlos_dB:
    // see the tests of gain_dB and the flags.
    auto xpol = quadriga_lib::generate_antenna<double>("xpol");
    const double nan = arma::datum::nan, inf = arma::datum::inf;
    auto run = [&](const arma::vec &modelpar)
    {
        return quadriga_lib::get_channels_ieee_indoor(xpol, xpol, "B", 5.25e9, 1, 3, {}, 10e-9, 20, {}, {}, {}, {}, {}, {}, {},
                                                      modelpar)[0];
    };
    auto c = run({7.0});
    CHECK(std::abs(c.path_gain[0](0) / c.path_gain[0](1) - std::pow(10.0, 0.7)) < 1e-10);

    auto xpr = [](const arma::cx_mat &H)
    { return (std::norm(H(1, 0)) + std::norm(H(0, 1))) / (std::norm(H(0, 0)) + std::norm(H(1, 1))); };
    c = run({nan, inf, inf});
    for (arma::uword p = 0; p < c.coeff[0].n_slices; ++p)
        CHECK(xpr(c.coeff[0].slice(p)) < 1e-20);
    c = run({nan, nan, 0.0});
    CHECK(std::abs(xpr(c.coeff[0].slice(0)) - 1.0) < 1e-10);
    CHECK(xpr(c.coeff[0].slice(1)) > 1e-3);
}

TEST_CASE("IEEE Chan - n_floors and n_walls per link")
{
    // [n_sta_total, n_ap] matrices: each link gets its own walls and floors (no shadow fading, z given)
    auto omni = quadriga_lib::generate_antenna<double>("omni");
    const double nan = arma::datum::nan;
    const arma::mat AP = {{0.0, 20.0}, {0.0, 0.0}, {0.0, 0.0}}, STA = {{3.0, 15.0}, {1.0, 2.0}, {0.0, 0.0}};
    auto run = [&](const quadriga_lib::double_mat &n_floors, const quadriga_lib::double_mat &n_walls)
    {
        arma::mat g;
        quadriga_lib::get_channels_ieee_indoor(omni, omni, "B", 5.25e9, 0, 1, {}, 10e-9, 20, n_floors, n_walls, {}, {}, STA,
                                               AP, {}, {nan, nan, nan, 0.0, 0.0}, &g);
        return g;
    };
    const arma::mat g0 = run({}, {});
    const arma::mat W = {{1.0, 3.0}, {2.0, 0.0}}, F = {{0.0, 1.0}, {2.0, 0.0}};
    CHECK(arma::approx_equal(run({}, W), g0 - 5.0 * W, "absdiff", 1e-9));
    arma::mat fl(2, 2);
    for (arma::uword i = 0; i < 4; ++i)
        fl(i) = F(i) == 0.0 ? 0.0 : 18.3 * std::pow(F(i), (F(i) + 2.0) / (F(i) + 1.0) - 0.46);
    CHECK(arma::approx_equal(run(F, {}), g0 - fl, "absdiff", 1e-9));
}

TEST_CASE("IEEE Chan - Input validation of the new inputs")
{
    auto omni = quadriga_lib::generate_antenna<double>("omni");
    const double nan = arma::datum::nan, inf = arma::datum::inf;
    auto run = [&](arma::uword n_sta, const quadriga_lib::flag_list &flags, const quadriga_lib::double_mat &n_floors,
                   const quadriga_lib::double_mat &n_walls, const quadriga_lib::double_list &doppler,
                   const quadriga_lib::double_mat &sta_pos, const quadriga_lib::double_mat &ap_pos,
                   const quadriga_lib::double_mat &angles, const quadriga_lib::double_list &modelpar)
    {
        return quadriga_lib::get_channels_ieee_indoor(omni, omni, "B", 5.25e9, n_sta, 1, flags, 10e-9, 20, n_floors, n_walls,
                                                      {}, doppler, sta_pos, ap_pos, angles, modelpar);
    };
    const arma::mat P = {{3.0, 4.0}, {0.0, 1.0}}, A2 = {{0.0, 20.0}, {0.0, 0.0}};
    CHECK_NOTHROW(run(1, {"all", "uplink", "los", "nolinkgain"}, {}, {}, {}, P, A2, {}, {}));

    // Flags, STA count
    CHECK_THROWS_WITH(run(1, "foo", {}, {}, {}, {}, {}, {}, {}),
                      "Input 'flags' has the unknown flag 'foo'; allowed: 'all', 'uplink', 'los', 'nlos', 'nolinkgain'.");
    CHECK_THROWS_WITH(run(0, {}, {}, {}, {}, {}, {}, {}, {}), "Inputs 'n_sta' and 'sta_pos' give no STA.");
    CHECK_THROWS_WITH(quadriga_lib::get_channels_ieee_indoor(omni, omni, "B", 5.25e9, 1, 1, {}, 10e-9, 0), "Input 'n_subpath' cannot be 0.");

    // n_floors and n_walls: 1, n_sta_total (here 2 + 2 placed) or [n_sta_total, n_ap] entries, whole numbers
    CHECK_NOTHROW(run(1, {}, arma::mat(4, 2, arma::fill::ones), arma::vec(4, arma::fill::ones), {}, P, A2, {}, {}));
    CHECK_THROWS_WITH(run(1, {}, arma::mat(2, 2, arma::fill::zeros), {}, {}, P, A2, {}, {}),
                      "Input 'n_floors' must have 1, n_sta_total or [n_sta_total, n_ap] entries.");
    CHECK_THROWS_WITH(run(1, {}, arma::mat{5.0}, {}, {}, P, {}, {}, {}), "Input 'n_floors' must hold whole numbers from 0 to 4.");
    CHECK_THROWS_WITH(run(1, {}, arma::mat{1.5}, {}, {}, P, {}, {}, {}), "Input 'n_floors' must hold whole numbers from 0 to 4.");
    CHECK_THROWS_WITH(run(1, {}, arma::mat{nan}, {}, {}, P, {}, {}, {}), "Input 'n_floors' must hold whole numbers from 0 to 4.");
    CHECK_THROWS_WITH(run(1, {}, {}, arma::mat{-1.0}, {}, P, {}, {}, {}),
                      "Input 'n_walls' must hold whole numbers >= 0.");
    CHECK_THROWS_WITH(run(1, {}, {}, arma::mat{inf}, {}, P, {}, {}, {}),
                      "Input 'n_walls' must hold whole numbers >= 0.");

    // doppler
    CHECK_THROWS_WITH(run(1, {}, {}, {}, {0.0, 0.0, 0.0, 0.0, 0.0}, {}, {}, {}, {}),
                      "Input 'doppler' must have at most 4 entries: [speed_sta, speed_env, speed_vehicle, mains_freq].");
    CHECK_THROWS_WITH(run(1, {}, {}, {}, {inf}, {}, {}, {}, {}), "Input 'doppler' must hold a finite value for 'speed_sta'.");
    CHECK_NOTHROW(run(1, {}, {}, {}, {-1.0}, {}, {}, {}, {})); // moving backwards
    CHECK_THROWS_WITH(run(1, {}, {}, {}, {0.0, -1.0}, {}, {}, {}, {}), "Input 'doppler' must hold a finite value >= 0 for 'speed_env'.");
    CHECK_THROWS_WITH(run(1, {}, {}, {}, {0.0, 0.0, -inf}, {}, {}, {}, {}),
                      "Input 'doppler' must hold a finite value >= 0 for 'speed_vehicle'.");
    CHECK_THROWS_WITH(run(1, {}, {}, {}, {0.0, 0.0, 0.0, -1.0}, {}, {}, {}, {}),
                      "Input 'doppler' must hold a finite value >= 0 for 'mains_freq'.");

    // modelpar
    CHECK_THROWS_WITH(run(1, {}, {}, {}, {}, {}, {}, {}, arma::vec(8, arma::fill::value(nan))),
                      "Input 'modelpar' must have at most 7 entries: [kf_dB, xpr_nlos_dB, xpr_los_dB, sf_los_dB, sf_nlos_dB, d_bp, wall_loss_dB].");
    CHECK_THROWS_WITH(run(1, {}, {}, {}, {}, {}, {}, {}, {nan, nan, nan, -1.0}),
                      "Input 'modelpar' must hold NaN (model default) or a finite value >= 0 for 'sf_los_dB'.");
    CHECK_THROWS_WITH(run(1, {}, {}, {}, {}, {}, {}, {}, {nan, nan, nan, nan, inf}),
                      "Input 'modelpar' must hold NaN (model default) or a finite value >= 0 for 'sf_nlos_dB'.");
    CHECK_THROWS_WITH(run(1, {}, {}, {}, {}, {}, {}, {}, {nan, nan, nan, nan, nan, 0.0}),
                      "Input 'modelpar' must hold NaN (model default) or a finite value > 0 for 'd_bp'.");
    CHECK_THROWS_WITH(run(1, {}, {}, {}, {}, {}, {}, {}, {nan, nan, nan, nan, nan, nan, inf}),
                      "Input 'modelpar' must hold NaN (model default) or a finite value for 'wall_loss_dB'.");

    // Positions
    CHECK_THROWS_WITH(run(1, {}, {}, {}, {}, {}, arma::mat(4, 1, arma::fill::zeros), {}, {}), "Input 'ap_pos' must have 2 or 3 rows.");
    CHECK_THROWS_WITH(run(1, {}, {}, {}, {}, {}, {{0.0}, {nan}}, {}, {}), "Input 'ap_pos' must have finite x and y.");
    CHECK_THROWS_WITH(run(0, {}, {}, {}, {}, arma::mat(1, 2, arma::fill::ones), {}, {}, {}), "Input 'sta_pos' must have 2 or 3 rows.");
    CHECK_THROWS_WITH(run(0, {}, {}, {}, {}, {{inf}, {0.0}}, {}, {}, {}), "Input 'sta_pos' must have finite x and y.");
    CHECK_THROWS_WITH(run(0, {}, {}, {}, {}, {{nan}, {0.0}}, {}, {}, {}), "Input 'sta_pos' must have finite x and y.");
    CHECK_THROWS_WITH(run(0, {}, {}, {}, {}, {{3.0}, {0.0}, {inf}}, {}, {}, {}), "Input 'sta_pos' must have a finite or NaN z.");
    CHECK_NOTHROW(run(0, {}, {}, {}, {}, {{3.0}, {0.0}, {nan}}, {}, {}, {}));
    CHECK_THROWS_WITH(run(0, {}, {}, {}, {}, {{20.0}, {0.0}}, A2, {}, {}), "STA 1 is within 1e-4 m of AP 2.");

    // sta_angles_deg
    CHECK_THROWS_WITH(run(0, {}, {}, {}, {}, P, {}, arma::mat(4, 2, arma::fill::zeros), {}),
                      "Input 'sta_angles_deg' must have 1 to 3 rows and one column per column of 'sta_pos'.");
    CHECK_THROWS_WITH(run(0, {}, {}, {}, {}, P, {}, arma::mat(1, 3, arma::fill::zeros), {}),
                      "Input 'sta_angles_deg' must have 1 to 3 rows and one column per column of 'sta_pos'.");
    CHECK_THROWS_WITH(run(0, {}, {}, {}, {}, P, {}, {{0.0, -inf}}, {}), "Input 'sta_angles_deg' must be finite or NaN.");
    CHECK_NOTHROW(run(0, {}, {}, {}, {}, P, {}, {{nan, 10.0}, {nan, nan}}, {}));
}

TEST_CASE("IEEE Chan - TGn: default LOS direction from the cluster-1 angles")
{
    // TGac B.3.2 (and the TGn script): the LOS steering matrix uses the angles of the first tap of cluster 1; model B:
    // AoD 225.1 deg, AoA 4.3 deg. The STA lies 4.99 m from the AP in the AoD direction and sees the AP at the AoA.
    auto omni = quadriga_lib::generate_antenna<double>("omni");
    auto c = quadriga_lib::get_channels_ieee_indoor(omni, omni, "B")[0];
    const double deg = arma::datum::pi / 180.0;
    const arma::vec p = c.rx_pos.col(0) - c.tx_pos.col(0);
    CHECK(std::abs(arma::norm(p.head(2)) - 4.99) < 1e-9);
    CHECK(std::abs(std::remainder(std::atan2(p(1), p(0)) - 225.1 * deg, 2.0 * arma::datum::pi)) < 1e-9);
    const double aoa = std::atan2(-p(1), -p(0)) - c.rx_orientation(2, 0); // AP direction in the STA frame
    CHECK(std::abs(std::remainder(aoa - 4.3 * deg, 2.0 * arma::datum::pi)) < 1e-9);
}

TEST_CASE("IEEE Chan - TGn: LOS path with 10 dB cross-polarization")
{
    // TGn eq. (31): the fixed LOS matrix has an XPD of 10 dB. With K = Inf the first path is the LOS path alone.
    auto xpol = quadriga_lib::generate_antenna<double>("xpol");
    for (arma::sword seed : {1, 2, 3})
    {
        auto c = quadriga_lib::get_channels_ieee_indoor(xpol, xpol, "D", 5.25e9, 1, seed, {}, 10e-9, 20, {}, {}, {}, {},
                                                        {}, {}, {}, {arma::datum::inf})[0];
        const arma::cx_mat H = c.coeff[0].slice(0);
        const double co = std::norm(H(0, 0)) + std::norm(H(1, 1)), cross = std::norm(H(1, 0)) + std::norm(H(0, 1));
        CHECK(std::abs(cross / co - 0.1) < 1e-10);
    }
}

TEST_CASE("IEEE Chan - Fluorescent light: the modulated taps")
{
    // TGn: model D modulates cluster 2 at 140, 200 and 290 ns, model E cluster 1 at 20, 50 and 110 ns; with tap
    // interpolation (TGac) the interpolated taps of these clusters that follow are modulated as well. Without STA,
    // environment and vehicle Doppler, exactly these paths change over the snapshots. The paths of one delay are in
    // cluster order, so a cluster sits at the number of clusters before it with power at that tap.
    auto omni = quadriga_lib::generate_antenna<double>("omni");
    auto check = [&](const std::string &type, double tap_spacing, arma::uword cluster, const arma::vec &delays_ns)
    {
        const qd_ieee_model mdl = qd_ieee_model_init(type, 5.25e9, tap_spacing, NAN, NAN, NAN, NAN, NAN, NAN);
        std::vector<std::pair<long long, arma::uword>> expected; // Delay in 0.1 ns, position in the delay group
        for (const double d : delays_ns)
        {
            const arma::uvec i = arma::find(arma::abs(mdl.delay_ns - d) < 1e-6);
            REQUIRE(i.n_elem == 1);
            for (arma::uword j = 0; j < mdl.bw_factor; ++j)
            {
                const arma::uword tap = i(0) + j;
                REQUIRE(std::abs(mdl.delay_ns(tap) - d - double(j) * tap_spacing * 1e9) < 1e-6);
                REQUIRE(mdl.power_clst_dB(cluster, tap) > -200.0);
                arma::uword pos = 0;
                for (arma::uword c = 0; c < cluster; ++c)
                    pos += mdl.power_clst_dB(c, tap) > -200.0 ? 1 : 0;
                expected.emplace_back(std::llround(mdl.delay_ns(tap) * 10.0), pos);
            }
        }

        auto c = quadriga_lib::get_channels_ieee_indoor(omni, omni, type, 5.25e9, 1, 1, {}, tap_spacing, 20, {}, {},
                                                        {0.01, 1e-3}, {0.0, 0.0, 0.0})[0];
        std::vector<std::pair<long long, arma::uword>> modulated;
        long long d_prev = -1;
        arma::uword pos = 0;
        for (arma::uword p = 0; p < c.coeff[0].n_slices; ++p)
        {
            const long long d = std::llround(c.delay[0](0, 0, p) * 1e10);
            pos = d == d_prev ? pos + 1 : 0;
            d_prev = d;
            double r = 0.0;
            for (arma::uword s = 1; s < c.n_snap(); ++s)
                r = std::max(r, std::abs(c.coeff[s](0, 0, p) - c.coeff[0](0, 0, p)) / std::abs(c.coeff[0](0, 0, p)));
            CHECK((r < 1e-12 || r > 1e-6));
            if (r > 1e-6)
                modulated.emplace_back(d, pos);
        }
        std::sort(expected.begin(), expected.end());
        CHECK(modulated == expected);
    };
    check("D", 10e-9, 1, {140.0, 200.0, 290.0});
    check("D", 5e-9, 1, {140.0, 200.0, 290.0});
    check("E", 10e-9, 0, {20.0, 50.0, 110.0});
    check("E", 5e-9, 0, {20.0, 50.0, 110.0});
}

TEST_CASE("IEEE Chan - Fluorescent light: mains frequency")
{
    // The modulation of a fluorescent tap has its strongest line at twice the mains frequency (TGn: 2, 6 and 10 times
    // f_m at 0, -15 and -20 dB); default 50 Hz. 200 ms at 0.2 ms: 5 Hz resolution.
    auto omni = quadriga_lib::generate_antenna<double>("omni");
    auto peak = [&](const arma::vec &doppler)
    {
        auto c = quadriga_lib::get_channels_ieee_indoor(omni, omni, "D", 5.25e9, 1, 1, {}, 10e-9, 20, {}, {},
                                                        {0.2, 2e-4}, doppler)[0];
        const arma::uword n_snap = c.n_snap(), n_path = c.coeff[0].n_slices;
        arma::uword p_mod = n_path;
        for (arma::uword p = 0; p < n_path && p_mod == n_path; ++p)
            if (std::abs(c.coeff[1](0, 0, p) - c.coeff[0](0, 0, p)) > 1e-6 * std::abs(c.coeff[0](0, 0, p)))
                p_mod = p;
        REQUIRE(p_mod < n_path);
        arma::cx_vec x(n_snap);
        for (arma::uword s = 0; s < n_snap; ++s)
            x(s) = c.coeff[s](0, 0, p_mod);
        x = x / arma::mean(x) - 1.0;
        double f_peak = 0.0, a_peak = 0.0;
        for (double f = 5.0; f < 2500.0; f += 5.0)
        {
            std::complex<double> a = 0.0;
            for (arma::uword s = 0; s < n_snap; ++s)
                a += x(s) * std::polar(1.0, -2.0 * arma::datum::pi * f * 2e-4 * double(s));
            if (std::abs(a) > a_peak)
                a_peak = std::abs(a), f_peak = f;
        }
        return f_peak;
    };
    CHECK(std::abs(peak({0.0, 0.0, 0.0}) - 100.0) <= 5.0);
    CHECK(std::abs(peak({0.0, 0.0, 0.0, 60.0}) - 120.0) <= 5.0);
}

TEST_CASE("IEEE Chan - gain_dB: STA ports averaged and the first AP port with non-zero weights")
{
    // The LOS path of a vertically polarized AP reaches only the V element of an xpol STA: averaged over the two STA
    // ports, 3 dB below an omni STA. An AP array whose port 0 has zero weights uses port 1 (here the V element; port 2,
    // the H element, gives no power into an omni STA).
    auto omni = quadriga_lib::generate_antenna<double>("omni");
    auto xpol = quadriga_lib::generate_antenna<double>("xpol");
    const arma::mat STA = {{3.0, -6.0}, {1.0, 2.0}, {1.0, 0.0}};
    auto gain = [&](const quadriga_lib::arrayant<double> &ap, const quadriga_lib::arrayant<double> &sta)
    {
        arma::mat g;
        quadriga_lib::get_channels_ieee_indoor(ap, sta, "B", 5.25e9, 0, 1, {}, 10e-9, 20, {}, {}, {}, {}, STA, {}, {}, {}, &g);
        return g;
    };
    CHECK(arma::approx_equal(gain(omni, omni) - gain(omni, xpol), arma::vec(2, arma::fill::value(10.0 * std::log10(2.0))),
                             "absdiff", 1e-5)); // single precision: 1e-6 relative in linear power

    auto ap = xpol;
    ap.port_weights = arma::cx_mat(arma::mat{{0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}, arma::mat(2, 3, arma::fill::zeros));
    const arma::mat g = gain(ap, omni);
    CHECK(g.is_finite());
    CHECK(arma::approx_equal(g, gain(xpol, omni), "absdiff", 1e-5));
}

TEST_CASE("IEEE Chan - Heights: NaN z of sta_pos and ap_pos and positions as rows")
{
    // A NaN z of sta_pos is 3 m per floor above the first AP, also when another AP is nearer; a NaN z of ap_pos is 0.
    // One position may be given as [1, 3].
    auto omni = quadriga_lib::generate_antenna<double>("omni");
    const double nan = arma::datum::nan;
    const arma::mat AP = {{0.0, 20.0}, {0.0, 0.0}, {2.0, 5.0}};
    auto ch = quadriga_lib::get_channels_ieee_indoor(omni, omni, "B", 5.25e9, 0, 1, "all", 10e-9, 20, 1.0, {}, {}, {},
                                                     {{18.0}, {0.0}, {nan}}, AP);
    REQUIRE(ch.size() == 2);
    CHECK(ch[0].rx_pos(2, 0) == 5.0);

    ch = quadriga_lib::get_channels_ieee_indoor(omni, omni, "B", 5.25e9, 0, 1, {}, 10e-9, 20, {}, {}, {}, {},
                                                {{3.0}, {1.0}, {nan}}, {{-1.0}, {0.0}, {nan}});
    CHECK(ch[0].tx_pos(2, 0) == 0.0);
    CHECK(ch[0].rx_pos(2, 0) == 0.0);

    auto a = quadriga_lib::get_channels_ieee_indoor(omni, omni, "B", 5.25e9, 0, 1, {}, 10e-9, 20, {}, {}, {}, {},
                                                    arma::mat{{3.0, 4.0, 1.0}}, arma::mat{{-1.0, 0.0, 2.0}})[0];
    auto b = quadriga_lib::get_channels_ieee_indoor(omni, omni, "B", 5.25e9, 0, 1, {}, 10e-9, 20, {}, {}, {}, {},
                                                    {{3.0}, {4.0}, {1.0}}, {{-1.0}, {0.0}, {2.0}})[0];
    CHECK(arma::approx_equal(a.rx_pos, arma::vec{3.0, 4.0, 1.0}, "absdiff", 0.0));
    CHECK(arma::approx_equal(a.tx_pos, arma::vec{-1.0, 0.0, 2.0}, "absdiff", 0.0));
    CHECK(arma::approx_equal(a.coeff[0], b.coeff[0], "absdiff", 0.0));
}

TEST_CASE("IEEE Chan - Placed STAs: floors of their own AP")
{
    // n_floors as [n_sta_total, n_ap]: a placed STA is 3 m higher per floor between it and its own AP
    auto omni = quadriga_lib::generate_antenna<double>("omni");
    const arma::mat AP = {{0.0, 30.0}, {0.0, 0.0}, {1.0, 2.0}};
    auto ch = quadriga_lib::get_channels_ieee_indoor(omni, omni, "B", 5.25e9, 1, 1, "all", 10e-9, 20,
                                                     arma::mat{{1.0, 2.0}, {3.0, 4.0}}, {}, {}, {}, {}, AP);
    REQUIRE(ch.size() == 4);
    CHECK(std::abs(ch[0].rx_pos(2, 0) - 4.0) < 1e-12);  // STA 1 at AP 1, 1 floor
    CHECK(std::abs(ch[2].rx_pos(2, 0) - 14.0) < 1e-12); // STA 2 at AP 2, 4 floors
}

TEST_CASE("IEEE Chan - Default headings of several STAs at given positions")
{
    // Each STA sees its nearest AP at the cluster-1 AoA (4.3 deg in model B) plus the TGac AoA LOS offset of its number
    auto omni = quadriga_lib::generate_antenna<double>("omni");
    const arma::mat AP = {{0.0, 20.0}, {0.0, 0.0}}, STA = {{3.0, 15.0, 8.0}, {4.0, 5.0, -6.0}};
    auto ch = quadriga_lib::get_channels_ieee_indoor(omni, omni, "B", 5.25e9, 0, 1, {}, 10e-9, 20, {}, {}, {}, {}, STA, AP);
    REQUIRE(ch.size() == 3);
    const arma::mat off = qd_ieee_tgac_offsets(3);
    const double deg = arma::datum::pi / 180.0;
    for (arma::uword s = 0; s < 3; ++s)
    {
        const arma::uword a = std::hypot(STA(0, s), STA(1, s)) < std::hypot(STA(0, s) - 20.0, STA(1, s)) ? 0 : 1;
        const double aod = std::atan2(STA(1, s) - AP(1, a), STA(0, s) - AP(0, a)) / deg;
        CHECK(std::abs(off(2, s)) > 1.0);
        CHECK(std::abs(std::remainder(ch[s].rx_orientation(2, 0) / deg - (aod + 180.0 - 4.3 - off(2, s)), 360.0)) < 1e-9);
    }
}

TEST_CASE("IEEE Chan - A link's channel does not depend on 'all' and on other APs")
{
    // Each link has its own random streams: the serving channel of a STA with "all" equals the channel of the default
    // call, and a STA's channel to an AP stays the same when another AP is added
    auto xpol = quadriga_lib::generate_antenna<double>("xpol");
    const arma::mat AP = {{-10.0, 10.0}, {0.0, 0.0}, {3.0, 3.0}}, AP3 = {{-10.0, 10.0, 40.0}, {0.0, 0.0, 0.0}, {3.0, 3.0, 3.0}};
    const arma::mat STA = {{-8.0, 9.0, 1.0}, {1.0, -2.0, 3.0}};
    auto run = [&](const quadriga_lib::flag_list &flags, const arma::mat &ap, arma::umat &ci)
    {
        return quadriga_lib::get_channels_ieee_indoor(xpol, xpol, "D", 5.25e9, 0, 7, flags, 10e-9, 20, {}, {}, {0.005}, {}, STA,
                                                      ap, {}, {}, nullptr, &ci);
    };
    auto same = [](const quadriga_lib::channel<double> &x, const quadriga_lib::channel<double> &y)
    {
        bool ok = x.name == y.name && x.n_snap() == y.n_snap();
        for (arma::uword s = 0; ok && s < x.n_snap(); ++s)
            ok = arma::approx_equal(x.coeff[s], y.coeff[s], "absdiff", 0.0) && arma::approx_equal(x.delay[s], y.delay[s], "absdiff", 0.0) &&
                 arma::approx_equal(x.path_gain[s], y.path_gain[s], "absdiff", 0.0);
        return ok;
    };
    arma::umat ci, ci1, ci3;
    auto ch = run("all", AP, ci), ch1 = run({}, AP, ci1), ch3 = run("all", AP3, ci3);
    REQUIRE(ch.size() == 6);
    REQUIRE(ch1.size() == 3);
    REQUIRE(ch3.size() == 9);
    arma::uword n_serving = 0;
    for (arma::uword c = 0; c < ch.size(); ++c)
        if (ci(0, c) == ci(4, c))
        {
            CHECK(same(ch[c], ch1[ci(1, c)]));
            ++n_serving;
        }
    CHECK(n_serving == 3);
    for (arma::uword c3 = 0; c3 < ch3.size(); ++c3)
        if (ci3(0, c3) < 2)
            CHECK(same(ch3[c3], ch[ci3(1, c3) * 2 + ci3(0, c3)]));
}
TEST_CASE("IEEE Chan - Each link draws its own shadow fading")
{
    // A STA between two APs at the same distance: equal path loss, so different gains come only from independent
    // shadow fading draws of the two links
    auto omni = quadriga_lib::generate_antenna<double>("omni");
    const arma::mat AP = {{-5.0, 5.0}, {0.0, 0.0}}, STA(2, 1, arma::fill::zeros);
    for (arma::sword seed : {1, 2, 3})
    {
        arma::mat g;
        quadriga_lib::get_channels_ieee_indoor(omni, omni, "B", 5.25e9, 0, seed, "all", 10e-9, 20, {}, {}, {}, {}, STA, AP,
                                               {}, {}, &g);
        CHECK(std::abs(g(0, 0) - g(0, 1)) > 1e-3);
    }
}

TEST_CASE("IEEE Chan - The two cross-polar entries of the LOS path have independent phases")
{
    // TGn eq. (31): e^{j phi_12} and e^{j phi_21} are separate random phases; with isotropic dual-polarized arrays their
    // phase difference changes from seed to seed
    auto xpol = quadriga_lib::generate_antenna<double>("xpol");
    arma::vec d(5);
    for (arma::sword seed = 1; seed <= 5; ++seed)
    {
        auto c = quadriga_lib::get_channels_ieee_indoor(xpol, xpol, "D", 5.25e9, 1, seed, "los", 10e-9, 20, {}, {}, {}, {},
                                                        {}, {}, {}, {arma::datum::inf})[0];
        const arma::cx_mat H = c.coeff[0].slice(0); // LOS path alone (K = Inf)
        d(seed - 1) = std::arg(H(1, 0) * std::conj(H(0, 1)));
    }
    CHECK(d.max() - d.min() > 0.1);
}

TEST_CASE("IEEE Chan - TGn: co-polarized links carry the path gain on average, taps fade")
{
    // TGn eq. (3), (31), TGac clause 6: each tap is Rayleigh-faded with the table power as its mean; the co-polarized
    // entries carry the tap power, the cross-polarized ones the tap power over the XPR (2 for NLOS), and the four
    // entries fade independently. Model B at 20 m (NLOS), single snapshots, 200 seeds; the pooled ratios have a
    // standard error of about 0.02, a single tap power a relative spread of 1 (exponential distribution).
    auto xpol = quadriga_lib::generate_antenna<double>("xpol");
    double co = 0.0, cross = 0.0, pg = 0.0, corr_re = 0.0, corr_im = 0.0, n_corr = 0.0;
    arma::vec p1(200); // Power of the first tap at V-V over its path gain
    for (int seed = 1; seed <= 200; ++seed)
    {
        auto c = quadriga_lib::get_channels_ieee_indoor(xpol, xpol, "B", 5.25e9, 1, seed, {}, 10e-9, 20, {}, {}, {}, {},
                                                        {{20.0}, {0.0}})[0];
        for (arma::uword p = 0; p < c.coeff[0].n_slices; ++p)
        {
            const arma::cx_mat H = c.coeff[0].slice(p);
            co += 0.5 * (std::norm(H(0, 0)) + std::norm(H(1, 1)));
            cross += 0.5 * (std::norm(H(1, 0)) + std::norm(H(0, 1)));
            pg += c.path_gain[0](p);
            const std::complex<double> r = H(0, 0) * std::conj(H(1, 1)) / std::sqrt(std::norm(H(0, 0)) * std::norm(H(1, 1)));
            corr_re += r.real(), corr_im += r.imag(), n_corr += 1.0;
        }
        p1(seed - 1) = std::norm(c.coeff[0](0, 0, 0)) / c.path_gain[0](0);
    }
    CHECK(std::abs(co / pg - 1.0) < 0.1);
    CHECK(std::abs(cross / pg - 0.5) < 0.05);
    CHECK(std::abs(std::complex<double>(corr_re, corr_im)) / n_corr < 0.1); // V-V and H-H uncorrelated
    CHECK(std::abs(arma::mean(p1) - 1.0) < 0.25);
    CHECK(arma::stddev(p1) > 0.6); // the tap power fades from snapshot to snapshot (before: 0)
}

TEST_CASE("IEEE Chan - TGn: the LOS path has no environment Doppler")
{
    // TGn clause 4.7.1: the component at f = 0 is the K-factor part; the LOS path stays constant without STA motion
    auto omni = quadriga_lib::generate_antenna<double>("omni");
    for (arma::sword seed : {1, 2, 3})
    {
        auto c = quadriga_lib::get_channels_ieee_indoor(omni, omni, "D", 5.25e9, 1, seed, {}, 10e-9, 20, {}, {},
                                                        {0.05, 1e-3}, {0.0, NAN, NAN, 0.0}, {}, {}, {}, {arma::datum::inf})[0];
        const std::complex<double> h0 = c.coeff[0](0, 0, 0);
        double dev = 0.0;
        for (const auto &cf : c.coeff)
            dev = std::max(dev, std::abs(cf(0, 0, 0) - h0));
        CHECK(dev < 1e-10 * std::abs(h0));
    }
}

TEST_CASE("IEEE Chan - TGn: power share of the vehicle spike in model F")
{
    // TGn eq. (24) with B = 0.5, evaluated at the TGn environment speed of 1.2 km/h: the spike holds
    // r / (1 + r) of the tap power, r = 0.5 (v_vehicle / 300) / (1.2 km/h / 3) = 1/6 at 40 km/h, i.e. 14.3 %.
    // Measured as the share of the Doppler spectrum of tap 3 (20 ns) within 15 % of the spike frequency; one
    // realization spreads by about 0.035 (20 sub-paths, 2 s), the mean over 12 by about 0.01.
    auto omni = quadriga_lib::generate_antenna<double>("omni");
    const double fc = 5.25e9, dt = 0.5e-3, f_spike = 40.0 / 3.6 / (299792458.0 / fc);
    double share = 0.0;
    const int n_seed = 12;
    for (int seed = 1; seed <= n_seed; ++seed)
    {
        auto c = quadriga_lib::get_channels_ieee_indoor(omni, omni, "F", fc, 1, seed, {}, 10e-9, 20, {}, {},
                                                        {2.0 - dt, dt}, {}, {{40.0}, {0.0}})[0];
        const arma::vec d = arma::vectorise(c.delay[0]);
        const arma::uvec i3 = arma::find(arma::abs(d - d.min() - 20e-9) < 1e-12);
        REQUIRE(i3.n_elem == 1);
        const arma::uword n = c.n_snap();
        arma::cx_vec x(n);
        for (arma::uword s = 0; s < n; ++s)
            x(s) = c.coeff[s](0, 0, i3(0));
        const arma::vec S = arma::square(arma::abs(arma::fft(x)));
        double in = 0.0;
        for (arma::uword k = 0; k < n; ++k)
        {
            const double f = (k < n / 2 ? double(k) : double(k) - double(n)) / (double(n) * dt);
            if (std::abs(f - f_spike) < 0.15 * f_spike)
                in += S(k);
        }
        share += in / arma::accu(S) / n_seed;
    }
    CHECK(share > 0.10);
    CHECK(share < 0.20);
}

TEST_CASE("IEEE Chan - Model F with one sub-path has no vehicle spike")
{
    // The spike needs a split of the tap into vehicle and static sub-paths: with one sub-path per tap there is none
    auto omni = quadriga_lib::generate_antenna<double>("omni");
    const double fc = 5.25e9, dt = 0.5e-3, f_spike = 40.0 / 3.6 / (299792458.0 / fc);
    auto c = quadriga_lib::get_channels_ieee_indoor(omni, omni, "F", fc, 1, 1, {}, 10e-9, 1, {}, {}, {0.5 - dt, dt}, {},
                                                    {{40.0}, {0.0}})[0];
    const arma::vec d = arma::vectorise(c.delay[0]);
    const arma::uvec i3 = arma::find(arma::abs(d - d.min() - 20e-9) < 1e-12);
    REQUIRE(i3.n_elem == 1);
    const arma::uword n = c.n_snap();
    arma::cx_vec x(n);
    for (arma::uword s = 0; s < n; ++s)
        x(s) = c.coeff[s](0, 0, i3(0));
    const arma::vec S = arma::square(arma::abs(arma::fft(x)));
    double in = 0.0;
    for (arma::uword k = 0; k < n; ++k)
    {
        const double f = (k < n / 2 ? double(k) : double(k) - double(n)) / (double(n) * dt);
        if (std::abs(f - f_spike) < 0.15 * f_spike)
            in += S(k);
    }
    CHECK(in / arma::accu(S) < 0.01);
}
