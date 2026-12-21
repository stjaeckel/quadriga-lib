// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Tests of get_channels_irs and combine_irs_coord. get_channels_irs: path loss, IRS array
// gain and delays on TX-IRS-RX geometries with closed-form path lengths, empty segments, input shapes, aliasing,
// the tilt convention, a separate RX-side IRS array, and AVX2 against GENERIC. combine_irs_coord: the merged
// coordinate list with reversed segments and inactive paths.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include "quadriga_lib.hpp"
#include "qd_test_flags.hpp"

TEST_CASE("Get Channels IRS - Path loss test")
{
    auto ant = quadriga_lib::generate_antenna<float>("omni", 1.0);

    arma::fmat fbs_pos_1(3, 2); //     FBS @ 11 m height
    fbs_pos_1(0, 0) = 10.0;     //      |
    fbs_pos_1(2, 0) = 1.0;      //     10 m
    fbs_pos_1(1, 1) = 10.0;     //      |           FBS LOS @ x = 10 m
    fbs_pos_1(2, 1) = 11.0;     //     TX --------------d = 20 m------------------ IRS

    arma::fmat fbs_pos_2(3, 2); //     IRS -------------d = 20 m------------------ RX
    fbs_pos_2(0, 0) = 30.0;     //                  FBS LOS @ x = 20 m             |
    fbs_pos_2(2, 0) = 1.0;      //                                                20 m
    fbs_pos_2(0, 1) = 40.0;     //                                                 |
    fbs_pos_2(1, 1) = -20.0;    //                                                FBS
    fbs_pos_2(2, 1) = 1.0;

    // Shortest path length is automatically obtained from FBS / LBS
    arma::fvec path_gain = {0.2, 0.1};
    arma::fvec path_length(2);

    arma::fmat M(8, 2);
    M(0, 0) = 1.0;
    M(0, 1) = 1.0;
    M(6, 0) = -1.0;
    M(6, 1) = -1.0;

    arma::cx_fcube coeff;
    arma::fcube delay;

    quadriga_lib::get_channels_irs<float>(ant, ant, ant,
                                          {0.0, 0.0, 1.0}, {0.0, 0.0, 0.0},
                                          {40.0, 0.0, 1.0}, {0.0, 0.0, 0.0},
                                          {20.0, 0.0, 1.0}, {0.0, 0.0, 0.0},
                                          fbs_pos_1, fbs_pos_1, path_gain, path_length, M,
                                          fbs_pos_2, fbs_pos_2, path_gain, path_length, M,
                                          coeff, delay);

    // Phase calculation is disabled for f = 0: real coefficients
    // IRS has no gain (omni)
    // Amplitude should be A = sqrt(G1) * sqrt(G2) = sqrt( G1 * G2 )

    CHECK(std::abs(coeff.at(0, 0, 0) - 0.2f) < 1.0e-6f);
    CHECK(std::abs(coeff.at(0, 0, 1) - 0.1414213562373095f) < 1.0e-6f);
    CHECK(std::abs(coeff.at(0, 0, 2) - 0.1414213562373095f) < 1.0e-6f);
    CHECK(std::abs(coeff.at(0, 0, 3) - 0.1f) < 1.0e-6f);

    // Check delays
    float C = 299792458.0;
    float d_TX_IRS_RX = 40.0;
    float d_TX_IRS = 20.0;
    float d_IRS_RX = 20.0;
    float d_TX_FBS1_IRS = std::sqrt(10.0 * 10.0 + 10.0 * 10.0) + std::sqrt(10.0 * 10.0 + 20.0 * 20.0 + 10.0 * 10.0);
    float d_IRS_FBS2_RX = std::sqrt(20.0 * 20.0 + 20.0 * 20.0) + 20.0;

    float d1 = d_TX_IRS + d_IRS_FBS2_RX - d_TX_IRS_RX;
    float d2 = d_TX_FBS1_IRS + d_IRS_RX - d_TX_IRS_RX;
    float d3 = d_TX_FBS1_IRS + d_IRS_FBS2_RX - d_TX_IRS_RX;

    CHECK(std::abs(delay.at(0, 0, 0)) < 1.0e-13f);
    CHECK(std::abs(delay.at(0, 0, 1) - d1 / C) < 1.0e-13f);
    CHECK(std::abs(delay.at(0, 0, 2) - d2 / C) < 1.0e-13f);
    CHECK(std::abs(delay.at(0, 0, 3) - d3 / C) < 1.0e-13f);
}

TEST_CASE("Get Channels IRS - Minimal test")
{
    double lambda = 0.1;
    double C = 299792458.0;
    double f0 = C / lambda;

    auto ant = quadriga_lib::generate_antenna<double>("omni", 1.0);

    quadriga_lib::copy_element(ant, 0, {1});
    quadriga_lib::copy_element(ant, 0, {2});
    ant.element_pos(1, 0) = lambda * 0.5;
    ant.element_pos(1, 2) = -lambda * 0.5;

    // Gain in broadside direction: 4.77 dBi, factor 3
    auto irs = ant;
    irs.port_weights.ones(3, 2);
    irs.port_weights.col(1).zeros();

    arma::mat fbs_pos_1(3, 2); //     FBS @ 11 m height
    fbs_pos_1(0, 0) = 10.0;    //      |
    fbs_pos_1(2, 0) = 1.0;     //     10 m
    fbs_pos_1(1, 1) = 10.0;    //      |           FBS LOS @ x = 10 m
    fbs_pos_1(2, 1) = 11.0;    //     TX --------------d = 20 m------------------ IRS

    arma::mat fbs_pos_2(3, 2); //     IRS -------------d = 20 m------------------ RX
    fbs_pos_2(0, 0) = 30.0;    //                  FBS LOS @ x = 20 m             |
    fbs_pos_2(2, 0) = 1.0;     //                                                20 m
    fbs_pos_2(0, 1) = 40.0;    //                                                 |
    fbs_pos_2(1, 1) = -20.0;   //                                                FBS
    fbs_pos_2(2, 1) = 1.0;

    // Shortest path length is automatically obtained from FBS / LBS
    arma::vec path_gain = {0.2, 0.1};
    arma::vec path_length(2);

    arma::mat M(8, 2);
    M(0, 0) = 1.0;
    M(0, 1) = 1.0;
    M(6, 0) = -1.0;
    M(6, 1) = -1.0;

    arma::cx_cube coeff;
    arma::cube delay, aod, eod, aoa, eoa;

    std::vector<bool> keep = {true}; // An old mask is replaced
    quadriga_lib::get_channels_irs<double>(ant, ant, irs,
                                           {0.0, 0.0, 1.0}, {0.0, 0.0, 0.0},
                                           {40.0, 0.0, 1.0}, {0.0, 0.0, 0.0},
                                           {20.0, 0.0, 1.0}, {0.0, 0.0, 0.0},
                                           fbs_pos_1, fbs_pos_1, path_gain, path_length, M,
                                           fbs_pos_2, fbs_pos_2, path_gain, path_length, M,
                                           coeff, delay, 0, -6.0, f0, "absolute", &aod, &eod, &aoa, &eoa,
                                           {}, {}, &keep);

    // First path: 0.2 path gain times 3, the in-phase sum of the 3 IRS elements (each reflects once); the other
    // pairs are below -6 dB (measured -30.0, -13.0 and -13.2 dB). The element offsets of lambda / 2 add a small
    // spherical-wave phase (measured |c - 0.6| = 0.008), so the magnitude has the tight bound
    CHECK(arma::abs(arma::abs(coeff.slice(0)) - 0.6).max() < 1e-3);
    CHECK(arma::abs(coeff.slice(0) - 0.6).max() < 0.05);
    CHECK(arma::abs(delay.slice(0) - 40.0 / C).max() < 1e-6);

    CHECK(coeff.n_elem == 3 * 3);
    CHECK(delay.n_elem == 3 * 3);
    CHECK(aod.n_elem == 3 * 3);
    CHECK(eod.n_elem == 3 * 3);
    CHECK(aoa.n_elem == 3 * 3);
    CHECK(eoa.n_elem == 3 * 3);

    CHECK(keep.size() == 4);
    CHECK(keep[0]);
    CHECK(!keep[1]);
    CHECK(!keep[2]);
    CHECK(!keep[3]);

    // Second codebook contains only zeros - should create no paths
    quadriga_lib::get_channels_irs<double>(ant, ant, irs,
                                           {0.0, 0.0, 1.0}, {0.0, 0.0, 0.0},
                                           {40.0, 0.0, 1.0}, {0.0, 0.0, 0.0},
                                           {20.0, 0.0, 1.0}, {0.0, 0.0, 0.0},
                                           fbs_pos_1, fbs_pos_1, path_gain, path_length, M,
                                           fbs_pos_2, fbs_pos_2, path_gain, path_length, M,
                                           coeff, delay, 1, -6.0, f0, "absolute", &aod, &eod, &aoa, &eoa);

    CHECK(coeff.n_elem == 0);
    CHECK(delay.n_elem == 0);
    CHECK(aod.n_elem == 0);
    CHECK(eod.n_elem == 0);
    CHECK(aoa.n_elem == 0);
    CHECK(eoa.n_elem == 0);
}

TEST_CASE("Tools - Combine IRS Coord")
{
    double Ix = 10.0, Iy = 10.0, Iz = 0.0;

    arma::u32_vec n_interact_1 = {2, 0};
    arma::mat interact_coord_1 = {{2.0, 8.0}, {2.0, 2.0}, {2.0, 2.0}};

    arma::u32_vec n_interact_2 = {0, 2};
    arma::mat interact_coord_2 = {{12.0, 12.0}, {2.0, 8.0}, {-2.0, -2.0}};

    arma::u32_vec n_interact;
    arma::mat interact_coord;

    std::vector active_path(3, true);
    REQUIRE_THROWS_AS(quadriga_lib::combine_irs_coord({Ix, Iy, Iz},
                                                      n_interact_1, interact_coord_1, n_interact_2, interact_coord_2,
                                                      n_interact, interact_coord, {"reverse1", "reverse2"}, active_path),
                      std::invalid_argument);
    CHECK_THROWS_WITH(quadriga_lib::combine_irs_coord({Ix, Iy, Iz}, n_interact_1, interact_coord_1, n_interact_2, interact_coord_2,
                                                      n_interact, interact_coord, "bogus"),
                      "Input 'flags' has the unknown flag 'bogus'; allowed: 'reverse1', 'reverse2'.");

    active_path = std::vector(4, true);
    quadriga_lib::combine_irs_coord({Ix, Iy, Iz},
                                    n_interact_1, interact_coord_1, n_interact_2, interact_coord_2,
                                    n_interact, interact_coord);

    CHECK(n_interact.n_elem == 4);
    CHECK(n_interact(0) == 3);
    CHECK(n_interact(1) == 5);
    CHECK(n_interact(2) == 1);
    CHECK(n_interact(3) == 3);

    arma::mat T = {{2, 8, 10, 2, 8, 10, 12, 12, 10, 10, 12, 12},
                   {2, 2, 10, 2, 2, 10, 2, 8, 10, 10, 2, 8},
                   {2, 2, 0, 2, 2, 0, -2, -2, 0, 0, -2, -2}};
    CHECK(arma::approx_equal(interact_coord, T, "absdiff", 1e-14));

    // Reverse first segment
    quadriga_lib::combine_irs_coord({Ix, Iy, Iz},
                                    n_interact_1, interact_coord_1, n_interact_2, interact_coord_2,
                                    n_interact, interact_coord, "reverse1");

    T = {{8, 2, 10, 8, 2, 10, 12, 12, 10, 10, 12, 12},
         {2, 2, 10, 2, 2, 10, 2, 8, 10, 10, 2, 8},
         {2, 2, 0, 2, 2, 0, -2, -2, 0, 0, -2, -2}};
    CHECK(arma::approx_equal(interact_coord, T, "absdiff", 1e-14));

    // Reverse both segments
    quadriga_lib::combine_irs_coord({Ix, Iy, Iz},
                                    n_interact_1, interact_coord_1, n_interact_2, interact_coord_2,
                                    n_interact, interact_coord, {"reverse1", "reverse2"});

    T = {{8, 2, 10, 8, 2, 10, 12, 12, 10, 10, 12, 12},
         {2, 2, 10, 2, 2, 10, 8, 2, 10, 10, 8, 2},
         {2, 2, 0, 2, 2, 0, -2, -2, 0, 0, -2, -2}};
    CHECK(arma::approx_equal(interact_coord, T, "absdiff", 1e-14));

    // Disable first path
    active_path[0] = false;
    quadriga_lib::combine_irs_coord({Ix, Iy, Iz},
                                    n_interact_1, interact_coord_1, n_interact_2, interact_coord_2,
                                    n_interact, interact_coord, "reverse2", active_path);

    CHECK(n_interact.n_elem == 3);
    CHECK(n_interact(0) == 5);
    CHECK(n_interact(1) == 1);
    CHECK(n_interact(2) == 3);

    T = {{2, 8, 10, 12, 12, 10, 10, 12, 12},
         {2, 2, 10, 8, 2, 10, 10, 8, 2},
         {2, 2, 0, -2, -2, 0, 0, -2, -2}};
    CHECK(arma::approx_equal(interact_coord, T, "absdiff", 1e-14));

    // Disable paths 1 and 3 as well
    active_path[1] = false;
    active_path[3] = false;
    quadriga_lib::combine_irs_coord({Ix, Iy, Iz},
                                    n_interact_1, interact_coord_1, n_interact_2, interact_coord_2,
                                    n_interact, interact_coord, {}, active_path);

    CHECK(n_interact.n_elem == 1);
    CHECK(n_interact(0) == 1);

    T = {10, 10, 0};
    CHECK(arma::approx_equal(interact_coord, T.t(), "absdiff", 1e-14));
}

TEST_CASE("Tools - Combine IRS Coord inactive")
{
    // n_path_1 = 1, n_path_2 = 3; active_path skips the middle path (index 1), whose 2 coordinates
    // in interact_coord_2 (n_interact_2 = [1, 2, 1]) must still advance the read offset for path 2

    float Ix = 1.0f, Iy = 2.0f, Iz = 3.0f;

    arma::u32_vec n_interact_1 = {1};
    arma::Mat<float> interact_coord_1(3, 1, arma::fill::zeros);
    interact_coord_1(0, 0) = 10.0f;
    interact_coord_1(1, 0) = 11.0f;
    interact_coord_1(2, 0) = 12.0f;

    arma::u32_vec n_interact_2 = {1, 2, 1};
    arma::Mat<float> interact_coord_2(3, 4, arma::fill::zeros);
    interact_coord_2(0, 0) = 20.0f;
    interact_coord_2(1, 0) = 21.0f;
    interact_coord_2(2, 0) = 22.0f;
    interact_coord_2(0, 1) = 30.0f;
    interact_coord_2(1, 1) = 31.0f;
    interact_coord_2(2, 1) = 32.0f;
    interact_coord_2(0, 2) = 33.0f;
    interact_coord_2(1, 2) = 34.0f;
    interact_coord_2(2, 2) = 35.0f;
    interact_coord_2(0, 3) = 40.0f;
    interact_coord_2(1, 3) = 41.0f;
    interact_coord_2(2, 3) = 42.0f;

    std::vector<bool> active_path = {true, false, true};

    arma::u32_vec n_interact;
    arma::Mat<float> interact_coord;

    quadriga_lib::combine_irs_coord({Ix, Iy, Iz},
                                    n_interact_1, interact_coord_1,
                                    n_interact_2, interact_coord_2,
                                    n_interact, interact_coord,
                                    {}, active_path);

    // Two active paths, each with 3 interaction points: seg1 + IRS + seg2
    REQUIRE(n_interact.n_elem == 2);
    CHECK(n_interact(0) == 3);
    CHECK(n_interact(1) == 3);

    REQUIRE(interact_coord.n_cols == 6);

    // Path 0: seg1[0] → IRS → seg2[0]
    CHECK(interact_coord(0, 0) == 10.0f);
    CHECK(interact_coord(1, 0) == 11.0f);
    CHECK(interact_coord(2, 0) == 12.0f);
    CHECK(interact_coord(0, 1) == Ix);
    CHECK(interact_coord(1, 1) == Iy);
    CHECK(interact_coord(2, 1) == Iz);
    CHECK(interact_coord(0, 2) == 20.0f);
    CHECK(interact_coord(1, 2) == 21.0f);
    CHECK(interact_coord(2, 2) == 22.0f);

    // Path 1: seg1[0] → IRS → seg2[2]  (seg2 path index 2, col 3 in interact_coord_2)
    // An offset not advanced past the inactive path would read col 1 ([30,31,32]) instead of col 3 ([40,41,42])
    CHECK(interact_coord(0, 3) == 10.0f);
    CHECK(interact_coord(1, 3) == 11.0f);
    CHECK(interact_coord(2, 3) == 12.0f);
    CHECK(interact_coord(0, 4) == Ix);
    CHECK(interact_coord(1, 4) == Iy);
    CHECK(interact_coord(2, 4) == Iz);
    CHECK(interact_coord(0, 5) == 40.0f);
    CHECK(interact_coord(1, 5) == 41.0f);
    CHECK(interact_coord(2, 5) == 42.0f);
}

TEST_CASE("Get Channels IRS - Delay is the sum of both segment path lengths")
{
    // TX (0,0,0) -> IRS (50,0,0) -> RX (100,0,0); one NLOS path per segment whose path_length exceeds the
    // TX-FBS-LBS-IRS (IRS-FBS-LBS-RX) polyline. The IRS has one element and a single unit codebook entry.
    const double C = 299792458.0, fc = 3.0e9, k = 2.0 * arma::datum::pi * fc / C;
    auto ant = quadriga_lib::generate_antenna<double>("omni", 10.0);
    auto irs = ant;
    irs.port_weights.ones(1, 1);

    arma::mat f1 = arma::vec({20.0, 15.0, 0.0}), l1 = arma::vec({35.0, 15.0, 0.0});
    arma::mat f2 = arma::vec({60.0, -10.0, 0.0}), l2 = arma::vec({85.0, -10.0, 0.0});
    const double poly_1 = 25.0 + 15.0 + std::sqrt(15.0 * 15.0 + 15.0 * 15.0);
    const double poly_2 = std::sqrt(10.0 * 10.0 + 10.0 * 10.0) + 25.0 + std::sqrt(15.0 * 15.0 + 10.0 * 10.0);

    arma::vec g = {1.0};
    arma::mat M = arma::vec({1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0});
    arma::cx_cube cc;
    arma::cube dl;

    for (double extra : {0.0, 7.5})
    {
        arma::vec pl1 = {extra > 0.0 ? poly_1 + extra : 0.0}, pl2 = {extra > 0.0 ? poly_2 + 2.0 * extra : 0.0};
        const double L = poly_1 + poly_2 + 3.0 * extra;
        quadriga_lib::get_channels_irs<double>(ant, ant, irs,
                                               {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                               {100.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                               {50.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                               f1, l1, g, pl1, M, f2, l2, g, pl2, M,
                                               cc, dl, 0, -200.0, fc, "absolute");
        REQUIRE(dl.n_slices == 1);
        CHECK(std::abs(dl(0) * C - L) < 1e-6);
        CHECK(std::abs(cc(0) / std::abs(cc(0)) - std::polar(1.0, -k * L)) < 1e-6);
    }
}

TEST_CASE("Tools - Combine IRS Coord - shapes of interact_coord_1 / _2 are checked")
{
    // Throws std::invalid_argument whose message names the input
    auto throws_naming = [](const arma::u32_vec &n1, const arma::mat &c1, const arma::u32_vec &n2, const arma::mat &c2,
                            const std::string &name)
    {
        arma::u32_vec no;
        arma::mat out;
        bool thrown = false;
        try
        {
            quadriga_lib::combine_irs_coord<double>({0.0, 0.0, 0.0}, n1, c1, n2, c2, no, out);
        }
        catch (const std::invalid_argument &e)
        {
            thrown = std::string(e.what()).find(name) != std::string::npos;
            INFO(e.what());
            CHECK(thrown);
        }
        catch (...)
        {
        }
        return thrown;
    };

    arma::u32_vec n10 = {10}, n1 = {1}, n0 = {0}, n23 = {2, 3};
    arma::mat c3x10(3, 10, arma::fill::ones), c3x1(3, 1, arma::fill::ones), c3x5(3, 5, arma::fill::ones);

    CHECK(throws_naming(n10, arma::mat(2, 10, arma::fill::ones), n1, c3x1, "interact_coord_1"));
    CHECK(throws_naming(n10, arma::mat(3, 9, arma::fill::ones), n1, c3x1, "interact_coord_1"));
    CHECK(throws_naming(n10, arma::mat(4, 10, arma::fill::ones), n1, c3x1, "interact_coord_1"));
    CHECK(throws_naming(n10, c3x10, n1, arma::mat(2, 1, arma::fill::ones), "interact_coord_2"));
    CHECK(throws_naming(n10, c3x10, n23, arma::mat(3, 4, arma::fill::ones), "interact_coord_2"));
    CHECK(throws_naming(n0, c3x1, n1, c3x1, "interact_coord_1"));

    // Valid shapes, including no interactions with an empty coordinate matrix
    arma::u32_vec no;
    arma::mat out;
    quadriga_lib::combine_irs_coord<double>({0.0, 0.0, 0.0}, n10, c3x10, n23, c3x5, no, out);
    CHECK(out.n_cols == 2 * (10 + 1) + 2 + 3);
    arma::mat empty;
    quadriga_lib::combine_irs_coord<double>({0.0, 0.0, 0.0}, n0, empty, n1, c3x1, no, out);
    CHECK(no.n_elem == 1);
    CHECK(out.n_cols == 2);
}

TEST_CASE("Get Channels IRS - A segment without paths gives empty outputs")
{
    // get_channels_spherical returns empty segment outputs, so the IRS channel is [n_rx_ports, n_tx_ports, 0]
    auto ant = quadriga_lib::generate_antenna<double>("omni", 10.0);
    quadriga_lib::copy_element(ant, 0, {1});
    auto irs = ant;
    irs.port_weights = arma::cx_mat(2, 2, arma::fill::eye);
    arma::mat fb = {5.0, 0.0, 1.0}, f0(3, 0), M = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0}, M0(8, 0);
    fb = fb.t(), M = M.t();
    arma::vec g = {1.0}, l = {12.0}, e;
    arma::cx_cube cc;
    arma::cube dl, ad, ed, aa, ea;
    for (int seg = 1; seg <= 2; ++seg)
    {
        const bool s1 = seg == 1;
        std::vector<bool> keep;
        quadriga_lib::get_channels_irs<double>(ant, ant, irs, {0, 0, 0}, {0, 0, 0}, {10, 0, 0}, {0, 0, 0}, {5, 5, 0}, {0, 0, 0},
                                               *(s1 ? &f0 : &fb), *(s1 ? &f0 : &fb), *(s1 ? &e : &g), *(s1 ? &e : &l), *(s1 ? &M0 : &M),
                                               *(s1 ? &fb : &f0), *(s1 ? &fb : &f0), *(s1 ? &g : &e), *(s1 ? &l : &e), *(s1 ? &M : &M0),
                                               cc, dl, 0, -140.0, 1e9, {}, &ad, &ed, &aa, &ea, {}, {}, &keep);
        CHECK(keep.empty());
        CHECK(arma::size(cc) == arma::size(2, 2, 0));
        for (const arma::cube *c : {&dl, &ad, &ed, &aa, &ea})
            CHECK(arma::size(*c) == arma::size(2, 2, 0));
    }
}

TEST_CASE("combine_irs_coord - outputs that alias inputs")
{
    arma::u32_vec n1 = {1, 0}, n2 = {1}, n_interact;
    arma::mat c1 = arma::vec({1.0, 2.0, 3.0}), c2 = arma::vec({4.0, 5.0, 6.0}), coord;
    CHECK_NOTHROW(quadriga_lib::combine_irs_coord({0.0, 0.0, 0.0}, n1, c1, n2, c2, n_interact, coord));

    arma::u32_vec m1 = n1, m2 = n2;
    arma::mat d1 = c1, d2 = c2;
    CHECK_THROWS_AS(quadriga_lib::combine_irs_coord({0.0, 0.0, 0.0}, m1, c1, n2, c2, m1, coord), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::combine_irs_coord({0.0, 0.0, 0.0}, n1, c1, m2, c2, m2, coord), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::combine_irs_coord({0.0, 0.0, 0.0}, n1, d1, n2, c2, n_interact, d1), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::combine_irs_coord({0.0, 0.0, 0.0}, n1, c1, n2, d2, n_interact, d2), std::invalid_argument);
    CHECK(arma::all(m1 == n1));
    CHECK(arma::approx_equal(d1, c1, "absdiff", 0.0));

    arma::mat view(d2.memptr(), 3, 1, false, true);
    CHECK_THROWS_AS(quadriga_lib::combine_irs_coord({0.0, 0.0, 0.0}, n1, c1, n2, d2, n_interact, view), std::invalid_argument);
}

TEST_CASE("Get Channels IRS - outputs that alias inputs")
{
    auto ant = quadriga_lib::generate_antenna<double>("omni", 10.0);
    auto irs = ant;
    irs.port_weights = arma::cx_mat(1, 1, arma::fill::ones);
    arma::mat fb = arma::mat({5.0, 0.0, 1.0}).t(), M = arma::mat({1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0}).t();
    arma::vec g = {1.0}, l = {12.0};
    arma::cx_cube cc;
    arma::cube dl, ad, ed, aa, ea;
    auto call = [&](arma::cx_cube *c, arma::cube *a1, arma::cube *a2, const arma::mat *M_1)
    {
        quadriga_lib::get_channels_irs<double>(ant, ant, irs, {0, 0, 0}, {0, 0, 0}, {10, 0, 0}, {0, 0, 0}, {5, 5, 0}, {0, 0, 0},
                                               fb, fb, g, l, *M_1, fb, fb, g, l, M,
                                               *c, dl, 0, -140.0, 1e9, {}, a1, &ed, &aa, a2);
    };
    CHECK_NOTHROW(call(&cc, &ad, &ea, &M));

    SECTION("Two outputs are the same object")
    {
        CHECK_THROWS_AS(call(&cc, &ad, &ad, &M), std::invalid_argument);
    }
    SECTION("Output shares memory with an input")
    {
        arma::cube M_cube(8, 1, 1);
        arma::mat M_on_ea(M_cube.memptr(), 8, 1, false, true);
        M_on_ea = M;
        CHECK_THROWS_AS(call(&cc, &ad, &M_cube, &M_on_ea), std::invalid_argument);
    }
}

TEST_CASE("get_channels_irs - a positive tilt points down (3GPP TR 38.901)")
{
    // TX 10 m above the IRS and 10 m away on the -x side, the RX 10 m below it (or level with it); the IRS faces them
    // (heading pi). A beam along x reaches the other end only when turned toward it: TX tilt +pi/4 (down), RX tilt
    // -pi/4 (up, heading 0 toward the IRS), IRS tilt -pi/4 (up, toward the TX; the level RX is 45 degree off either way).
    const double q = arma::datum::pi / 4.0, pi = arma::datum::pi;
    const auto beam = quadriga_lib::generate_antenna<double>("custom", 5.0, NAN, {40.0, 40.0});
    const auto omni = quadriga_lib::generate_antenna<double>("omni", 5.0);
    const arma::mat pos_1(arma::vec{5.0, 0.0, 5.0}); // A scatterer on the LOS of the TX-IRS segment
    const arma::vec gain = {1.0}, length = {0.0};
    arma::mat M(8, 1, arma::fill::zeros);
    M(0, 0) = 1.0, M(6, 0) = -1.0;
    auto power = [&](const quadriga_lib::arrayant<double> &tx, const quadriga_lib::arrayant<double> &rx,
                     const quadriga_lib::arrayant<double> &irs, double Tt, double Rt, double It, double Rz)
    {
        const arma::mat pos_2(arma::vec{5.0, 0.0, 0.5 * Rz}); // A scatterer on the LOS of the IRS-RX segment
        arma::cx_cube cc;
        arma::cube dl;
        quadriga_lib::get_channels_irs<double>(tx, rx, irs, {0.0, 0.0, 10.0}, {0.0, Tt, 0.0}, {0.0, 0.0, Rz}, {0.0, Rt, 0.0},
                                               {10.0, 0.0, 0.0}, {0.0, It, pi}, pos_1, pos_1, gain, length, M,
                                               pos_2, pos_2, gain, length, M, cc, dl);
        return arma::accu(arma::square(arma::abs(cc)));
    };
    CHECK(power(beam, omni, omni, q, 0.0, 0.0, -10.0) > 100.0 * power(beam, omni, omni, -q, 0.0, 0.0, -10.0));
    CHECK(power(omni, beam, omni, 0.0, -q, 0.0, -10.0) > 100.0 * power(omni, beam, omni, 0.0, q, 0.0, -10.0));
    CHECK(power(omni, omni, beam, 0.0, 0.0, -q, 0.0) > 100.0 * power(omni, omni, beam, 0.0, 0.0, q, 0.0));
}

TEST_CASE("Get Channels IRS - Position and orientation shapes")
{
    // Positions and orientations: [3, 1] and [1, 3] give the same result; other sizes throw before any output is written
    auto ant = quadriga_lib::generate_antenna<double>("omni", 10.0);
    auto irs = ant;
    irs.port_weights = arma::cx_mat(1, 1, arma::fill::ones);
    const arma::mat fb = arma::mat({5.0, 0.0, 1.0}).t(), M = arma::mat({1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0}).t();
    const arma::vec g = {1.0}, l = {0.0};
    const arma::mat col[6] = {arma::vec{0.0, 0.0, 1.0}, arma::vec{0.1, 0.2, 0.3}, arma::vec{10.0, 0.0, 1.0},
                              arma::vec{0.0, -0.1, 0.5}, arma::vec{5.0, 5.0, 1.0}, arma::vec{0.0, 0.0, -1.5}};
    const char *name[6] = {"tx_pos", "tx_orientation", "rx_pos", "rx_orientation", "irs_pos", "irs_orientation"};
    auto run = [&](const arma::mat *p, arma::cx_cube &cc, arma::cube &dl)
    {
        quadriga_lib::get_channels_irs(ant, ant, irs, p[0], p[1], p[2], p[3], p[4], p[5], fb, fb, g, l, M, fb, fb, g, l, M,
                                       cc, dl, 0, -140.0, 1e9);
    };

    arma::cx_cube cc, cc_row;
    arma::cube dl, dl_row;
    const arma::mat row[6] = {col[0].t(), col[1].t(), col[2].t(), col[3].t(), col[4].t(), col[5].t()};
    run(col, cc, dl), run(row, cc_row, dl_row);
    CHECK(cc.n_slices == 1);
    CHECK(arma::approx_equal(cc, cc_row, "absdiff", 0.0));
    CHECK(arma::approx_equal(dl, dl_row, "absdiff", 0.0));

    const arma::mat bad[] = {arma::mat(2, 1, arma::fill::zeros), arma::mat(4, 1, arma::fill::zeros), arma::mat(),
                             arma::mat(3, 3, arma::fill::zeros)};
    for (int k = 0; k < 6; ++k)
        for (const arma::mat &b : bad)
        {
            arma::mat p[6] = {col[0], col[1], col[2], col[3], col[4], col[5]};
            p[k] = b;
            arma::cx_cube c_cx = cc;
            arma::cube d = dl;
            CHECK_THROWS_WITH(run(p, c_cx, d), Catch::Matchers::ContainsSubstring("Input '" + std::string(name[k]) + "' must have 3 elements"));
            CHECK(arma::approx_equal(c_cx, cc, "absdiff", 0.0));
            CHECK(arma::approx_equal(d, dl, "absdiff", 0.0));
        }
}

TEST_CASE("Get Channels IRS - center_freq: NaN is 0, negative and Inf throw")
{
    // center_freq: 0 or NaN (no delay phase) and positive values are accepted; negative and infinite values throw
    // before any output is written
    auto ant = quadriga_lib::generate_antenna<double>("omni", 10.0);
    auto irs = ant;
    irs.port_weights = arma::cx_mat(1, 1, arma::fill::ones);
    const arma::mat fb = arma::mat({5.0, 0.0, 1.0}).t(), M = arma::mat({1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0}).t();
    const arma::vec g = {1.0}, l = {0.0};
    const arma::mat tx = arma::vec{0.0, 0.0, 1.0}, rx = arma::vec{10.0, 0.0, 1.0}, ip = arma::vec{5.0, 5.0, 1.0},
                    o = arma::vec{0.0, 0.0, 0.0};
    auto run = [&](double fc, arma::cx_cube &cc, arma::cube &dl)
    { quadriga_lib::get_channels_irs(ant, ant, irs, tx, o, rx, o, ip, o, fb, fb, g, l, M, fb, fb, g, l, M, cc, dl, 0, -140.0, fc); };
    arma::cx_cube cc;
    arma::cube dl;
    CHECK_THROWS_WITH(quadriga_lib::get_channels_irs(ant, ant, irs, tx, o, rx, o, ip, o, fb, fb, g, l, M, fb, fb, g, l, M, cc, dl, 0, -140.0, 0.0, "bogus"),
                      "Input 'flags' has the unknown flag 'bogus'; allowed: 'absolute'.");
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
}

TEST_CASE("Get Channels IRS - Port weights with 0 rows, path gains below 0 and a NaN threshold throw")
{
    // Port weights of size [0, n] hold no IRS weights (as an empty matrix); path gains are linear powers
    auto ant = quadriga_lib::generate_antenna<double>("omni", 10.0);
    auto irs = ant;
    irs.port_weights = arma::cx_mat(1, 1, arma::fill::ones);
    const arma::mat fb = arma::mat({5.0, 0.0, 1.0}).t(), M = arma::mat({1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0}).t();
    const arma::vec g = {1.0}, l = {0.0};
    const arma::mat tx = arma::vec{0.0, 0.0, 1.0}, rx = arma::vec{10.0, 0.0, 1.0}, ip = arma::vec{5.0, 5.0, 1.0},
                    o = arma::vec{0.0, 0.0, 0.0};
    arma::cx_cube cc;
    arma::cube dl;
    auto run = [&](const quadriga_lib::arrayant<double> &irs_in, const arma::vec &g1, const arma::vec &g2)
    { quadriga_lib::get_channels_irs(ant, ant, irs_in, tx, o, rx, o, ip, o, fb, fb, g1, l, M, fb, fb, g2, l, M, cc, dl); };
    REQUIRE_NOTHROW(run(irs, g, g));

    auto irs_0 = irs;
    irs_0.port_weights.set_size(0, 2);
    CHECK_THROWS_WITH(run(irs_0, g, g), "Input 'irs_array' must have port weights holding the IRS weights (phase shifts) of the elements.");

    for (double v : {-1.0, arma::datum::nan, arma::datum::inf})
    {
        CHECK_THROWS_WITH(run(irs, arma::vec{v}, g), "Input 'path_gain_1' must be finite and >= 0.");
        CHECK_THROWS_WITH(run(irs, g, arma::vec{v}), "Input 'path_gain_2' must be finite and >= 0.");
    }

    // threshold_dB: NaN throws; -Inf keeps all path pairs
    CHECK_THROWS_WITH(quadriga_lib::get_channels_irs(ant, ant, irs, tx, o, rx, o, ip, o, fb, fb, g, l, M, fb, fb, g, l, M, cc, dl, 0,
                                                     arma::datum::nan),
                      "Input 'threshold_dB' must not be NaN.");
    quadriga_lib::get_channels_irs(ant, ant, irs, tx, o, rx, o, ip, o, fb, fb, g, l, M, fb, fb, g, l, M, cc, dl, 0, -arma::datum::inf);
    CHECK(cc.n_slices == 1);
}

TEST_CASE("Get Channels IRS - Empty element_pos of any shape")
{
    // An empty element_pos ([0, n] as well as [0, 0]) places all IRS elements at the phase centre;
    // it is valid and gives the result of the explicit zeros
    auto ant = quadriga_lib::generate_antenna<double>("omni", 10.0);
    auto irs = quadriga_lib::generate_antenna<double>("ula", 10.0, 3.5e9, {}, {1, 4}, {0.5});
    irs.port_weights.ones(4, 3), irs.port_weights(1, 2) = -1.0;
    irs.element_pos.zeros(3, 4);
    const arma::mat fb1 = arma::mat({5.0, 5.0, 7.0}).t(), fb2 = arma::mat({15.0, 5.0, 3.0}).t();
    const arma::mat M = arma::mat({1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0}).t();
    const arma::vec g = {1.0}, l = {0.0};
    auto run = [&](const quadriga_lib::arrayant<double> &irs_1, const quadriga_lib::arrayant<double> &irs_2, arma::cx_cube &cc)
    {
        arma::cube dl;
        quadriga_lib::get_channels_irs<double>(ant, ant, irs_1, {0, 0, 10}, {0, 0, 0}, {20, 0, 1.5}, {0, 0, 0}, {10, 10, 5}, {0, 0, 0},
                                               fb1, fb1, g, l, M, fb2, fb2, g, l, M, cc, dl, 2, -140.0, 3.5e9, {},
                                               nullptr, nullptr, nullptr, nullptr, irs_2);
    };
    arma::cx_cube c_ref, c;
    run(irs, {}, c_ref);
    REQUIRE(c_ref.n_slices == 1);

    for (int k = 0; k < 2; ++k)
    {
        auto e = irs;
        if (k == 0) e.element_pos.set_size(0, 4);
        if (k == 1) e.element_pos.reset();
        REQUIRE(e.is_valid().empty());
        run(e, {}, c);
        CHECK(arma::approx_equal(c, c_ref, "absdiff", 0.0));
        run(irs, e, c);
        CHECK(arma::approx_equal(c, c_ref, "absdiff", 0.0));
    }
}

TEST_CASE("Get Channels IRS - A second IRS array leaves the first one unchanged")
{
    // irs_array_2 gives the patterns of the RX-facing side only; the weights and element positions come from irs_array,
    // its own are ignored. Both arrays are inputs and keep their data, so a repeated call gives the same result, and the
    // second array may use another angle grid.
    auto ant = quadriga_lib::generate_antenna<double>("omni", 10.0);
    auto irs = quadriga_lib::generate_antenna<double>("ula", 10.0, 3.5e9, {}, {1, 4}, {0.5});
    irs.port_weights.ones(4, 3);
    auto irs2 = irs;
    irs2.e_theta *= 0.5;
    const quadriga_lib::arrayant<double> irs_copy = irs, irs2_copy = irs2;
    const arma::mat fb1 = arma::mat({5.0, 5.0, 7.0}).t(), fb2 = arma::mat({15.0, 5.0, 3.0}).t();
    const arma::mat M = arma::mat({1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0}).t();
    const arma::vec g = {1.0}, l = {0.0};
    auto run = [&](const quadriga_lib::arrayant<double> &irs_2, arma::cx_cube &cc)
    {
        arma::cube dl;
        quadriga_lib::get_channels_irs<double>(ant, ant, irs, {0, 0, 10}, {0, 0, 0}, {20, 0, 1.5}, {0, 0, 0}, {10, 10, 5}, {0, 0, 0},
                                               fb1, fb1, g, l, M, fb2, fb2, g, l, M, cc, dl, 1, -140.0, 3.5e9, {},
                                               nullptr, nullptr, nullptr, nullptr, irs_2);
    };
    arma::cx_cube c_0, c_1, c_2;
    run({}, c_0), run(irs2, c_1), run(irs2, c_2);
    REQUIRE(c_1.n_slices == 1);
    CHECK(arma::approx_equal(c_1, 0.5 * c_0, "absdiff", 1e-14)); // Vertically polarized: e_theta scales the channel
    CHECK(arma::approx_equal(c_1, c_2, "absdiff", 0.0));
    for (const auto *p : {&irs, &irs2})
    {
        const auto &c = (p == &irs) ? irs_copy : irs2_copy;
        CHECK(arma::approx_equal(p->e_theta, c.e_theta, "absdiff", 0.0));
        CHECK(arma::approx_equal(p->element_pos, c.element_pos, "absdiff", 0.0));
        CHECK(arma::approx_equal(p->port_weights, c.port_weights, "absdiff", 0.0));
    }

    // The coupling and element positions of irs_array_2 are ignored: empty or other values give the same result
    auto irs_e = irs2, irs_w = irs2;
    irs_e.port_weights.reset(), irs_e.element_pos.reset();
    irs_w.port_weights *= 3.0, irs_w.port_weights(1, 1).imag(0.5), irs_w.element_pos.fill(0.1);
    for (const auto *a : {&irs_e, &irs_w})
    {
        arma::cx_cube c_e;
        run(*a, c_e);
        CHECK(arma::approx_equal(c_e, c_1, "absdiff", 0.0));
    }

    // The same second IRS on a 5 degree grid
    auto irs3 = quadriga_lib::generate_antenna<double>("ula", 5.0, 3.5e9, {}, {1, 4}, {0.5});
    irs3.e_theta *= 0.5, irs3.port_weights = irs.port_weights, irs3.element_pos = irs.element_pos;
    arma::cx_cube c_3;
    REQUIRE_NOTHROW(run(irs3, c_3));
    CHECK(arma::approx_equal(c_3, c_1, "absdiff", 1e-6));
}

TEST_CASE("Get Channels IRS - Each element reflects once")
{
    // The cascade H = B diag(w) A: the per-element channels A (TX -> IRS elements) and B (IRS elements -> RX) from
    // get_channels_spherical with identity IRS coupling, the weights w applied once; delays and angles are the
    // |w|^2-weighted means over the elements (angles from the mean unit direction vector)
    const double fc = 3.5e9;
    const auto tx = quadriga_lib::generate_antenna<double>("xpol", 10.0);
    const auto rx = quadriga_lib::generate_antenna<double>("ula", 10.0, fc, {}, {1, 2}, {0.5});
    auto irs = quadriga_lib::generate_antenna<double>("ula", 10.0, fc, {}, {1, 4}, {0.5});
    const arma::cx_vec w = {{0.8, 0.3}, {-0.2, 1.1}, {0.5, -0.7}, {1.0, 0.0}};
    irs.port_weights = w;
    auto ide = irs;
    ide.port_weights.eye(4, 4);

    const arma::mat tp = {0.0, 0.0, 10.0}, to = {0.0, 0.0, 0.0}, rp = {40.0, 5.0, 1.5}, ro = {0.0, 0.0, 0.3};
    const arma::mat ip = {20.0, -10.0, 5.0}, io = {0.0, 0.2, 1.7};
    const arma::mat f1 = {{10.0, 15.0}, {-5.0, 3.0}, {7.5, 2.0}}, f2 = {{30.0, 28.0}, {-2.5, 4.0}, {3.25, 1.0}};
    const arma::vec g1 = {1.0, 0.5}, g2 = {0.8, 0.3}, l = {0.0, 0.0};
    const arma::mat M1 = {{1.0, 0.2}, {0.0, 0.1}, {0.1, 0.3}, {0.0, 0.0}, {0.0, -0.2}, {0.1, 0.0}, {-1.0, 0.8}, {0.0, 0.2}};
    const arma::mat M2 = {{0.9, 0.5}, {0.1, 0.0}, {0.0, 0.2}, {0.2, 0.1}, {0.3, 0.0}, {0.0, -0.1}, {-0.7, 1.0}, {0.1, 0.0}};

    arma::cx_cube A, B;
    arma::cube a_dl, a_az, a_el, b_dl, b_az, b_el;
    quadriga_lib::get_channels_spherical<double>(tx, ide, tp, to, ip, io, f1, f1, g1, l, M1, A, a_dl, fc, "absolute", {}, &a_az, &a_el);
    quadriga_lib::get_channels_spherical<double>(ide, rx, ip, io, rp, ro, f2, f2, g2, l, M2, B, b_dl, fc, "absolute", {},
                                                 nullptr, nullptr, &b_az, &b_el);

    arma::cx_cube cc;
    arma::cube dl, aod, eod, aoa, eoa;
    quadriga_lib::get_channels_irs<double>(tx, rx, irs, tp, to, rp, ro, ip, io, f1, f1, g1, l, M1, f2, f2, g2, l, M2,
                                           cc, dl, 0, -300.0, fc, "absolute", &aod, &eod, &aoa, &eoa);
    REQUIRE(cc.n_slices == 4);

    // Reference by explicit loops (the test binary links no BLAS)
    arma::vec p(4);
    for (arma::uword k = 0; k < 4; ++k)
        p(k) = std::norm(w(k));
    p /= p(0) + p(1) + p(2) + p(3);
    const arma::uword n_tx = 2, n_rx = 2, n_irs = 4;
    auto dir = [](double az, double el, double wk, double *v)
    { v[0] += wk * std::cos(el) * std::cos(az), v[1] += wk * std::cos(el) * std::sin(az), v[2] += wk * std::sin(el); };
    double h_max = 0.0, h_err = 0.0, d_err = 0.0, a_err = 0.0;
    for (arma::uword i1 = 0; i1 < 2; ++i1)
        for (arma::uword i2 = 0; i2 < 2; ++i2)
        {
            const arma::uword s = i1 * 2 + i2;
            for (arma::uword t = 0; t < n_tx; ++t)
                for (arma::uword r = 0; r < n_rx; ++r)
                {
                    std::complex<double> h = 0.0;
                    double d = 0.0, v1[3] = {0.0, 0.0, 0.0}, v2[3] = {0.0, 0.0, 0.0};
                    for (arma::uword k = 0; k < n_irs; ++k)
                    {
                        h += B(r, k, i2) * w(k) * A(k, t, i1);
                        d += p(k) * (a_dl(k, t, i1) + b_dl(r, k, i2));
                        dir(a_az(k, t, i1), a_el(k, t, i1), p(k), v1), dir(b_az(r, k, i2), b_el(r, k, i2), p(k), v2);
                    }
                    h_max = std::max(h_max, std::abs(h));
                    h_err = std::max(h_err, std::abs(cc(r, t, s) - h));
                    d_err = std::max(d_err, std::abs(dl(r, t, s) - d));
                    const double ang[4] = {std::atan2(v1[1], v1[0]), std::atan2(v1[2], std::hypot(v1[0], v1[1])),
                                           std::atan2(v2[1], v2[0]), std::atan2(v2[2], std::hypot(v2[0], v2[1]))};
                    const double out[4] = {aod(r, t, s), eod(r, t, s), aoa(r, t, s), eoa(r, t, s)};
                    for (int j = 0; j < 4; ++j)
                        a_err = std::max(a_err, std::abs(out[j] - ang[j]));
                }
        }
    CHECK(h_err < 1e-12 * h_max);
    CHECK(d_err < 1e-15);
    CHECK(a_err < 1e-12);

    // One element: the weight phase appears once (30 degree, not 60), at f = 0 without the delay phase
    auto omni = quadriga_lib::generate_antenna<double>("omni", 10.0);
    auto one = omni;
    one.port_weights = arma::cx_mat(1, 1, arma::fill::value(std::polar(1.0, arma::datum::pi / 6.0)));
    const arma::mat fs1 = arma::mat({10.0, 0.0, 1.0}).t(), fs2 = arma::mat({30.0, 0.0, 1.0}).t();
    const arma::mat MS = arma::mat({1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0}).t();
    const arma::vec gs = {1.0}, ls = {0.0};
    quadriga_lib::get_channels_irs<double>(omni, omni, one, {0, 0, 1}, {0, 0, 0}, {40, 0, 1}, {0, 0, 0}, {20, 0, 1}, {0, 0, 0},
                                           fs1, fs1, gs, ls, MS, fs2, fs2, gs, ls, MS, cc, dl);
    REQUIRE(cc.n_elem == 1);
    CHECK(std::abs(std::arg(cc(0)) - arma::datum::pi / 6.0) < 1e-12);
}

TEST_CASE("Get Channels IRS - AVX2 in both segments agrees with GENERIC, auto is AVX2 where available")
{
    // The kernel reaches both segments: AVX2 agrees with GENERIC; auto selects AVX2 where available, else GENERIC
    // (identical results); invalid values throw
    const auto tx = quadriga_lib::generate_antenna<double>("custom", 5.0, NAN, {90.0, 90.0});
    const auto rx = quadriga_lib::generate_antenna<double>("xpol", 10.0);
    auto irs = quadriga_lib::generate_antenna<double>("omni", 10.0);
    quadriga_lib::copy_element(irs, 0, {1, 2});
    irs.element_pos(1, 0) = 0.05, irs.element_pos(1, 2) = -0.05;
    irs.port_weights.ones(3, 1);
    const arma::mat f1 = arma::randu<arma::mat>(3, 4) * 20.0, f2 = arma::randu<arma::mat>(3, 3) * 20.0 + 20.0;
    const arma::vec g1(4, arma::fill::ones), g2(3, arma::fill::ones), l1(4, arma::fill::zeros), l2(3, arma::fill::zeros);
    const arma::mat M1 = arma::randn<arma::mat>(8, 4), M2 = arma::randn<arma::mat>(8, 3);

    arma::cx_cube cc[3];
    arma::cube dl[3];
    const bool avx2 = quadriga_lib::quadriga_lib_has_AVX2();
    for (int k : {0, 1, 2})
    {
        if (k == 2 && !avx2)
        {
            CHECK_THROWS_AS(quadriga_lib::get_channels_irs<double>(tx, rx, irs, {0, 0, 1}, {0, 0, 0}, {40, 0, 1}, {0, 0, 0}, {20, 0, 1}, {0, 0, 0},
                                                                   f1, f1, g1, l1, M1, f2, f2, g2, l2, M2, cc[k], dl[k], 0, -200.0,
                                                                   3e9, {}, nullptr, nullptr, nullptr, nullptr, {}, {}, nullptr, k),
                            std::invalid_argument);
            continue;
        }
        quadriga_lib::get_channels_irs<double>(tx, rx, irs, {0, 0, 1}, {0, 0, 0}, {40, 0, 1}, {0, 0, 0}, {20, 0, 1}, {0, 0, 0},
                                               f1, f1, g1, l1, M1, f2, f2, g2, l2, M2, cc[k], dl[k], 0, -200.0,
                                               3e9, {}, nullptr, nullptr, nullptr, nullptr, {}, {}, nullptr, k);
    }
    REQUIRE(cc[1].n_slices == 12);
    CHECK(arma::approx_equal(cc[0], cc[avx2 ? 2 : 1], "absdiff", 0.0));
    if (avx2)
    {
        CHECK(arma::abs(cc[2] - cc[1]).max() < 1e-5 * arma::abs(cc[1]).max());
        CHECK(arma::approx_equal(dl[2], dl[1], "absdiff", 1e-12));
    }
    CHECK_THROWS_AS(quadriga_lib::get_channels_irs<double>(tx, rx, irs, {0, 0, 1}, {0, 0, 0}, {40, 0, 1}, {0, 0, 0}, {20, 0, 1}, {0, 0, 0},
                                                           f1, f1, g1, l1, M1, f2, f2, g2, l2, M2, cc[0], dl[0], 0, -200.0,
                                                           3e9, {}, nullptr, nullptr, nullptr, nullptr, {}, {}, nullptr, 3),
                    std::invalid_argument);
}

// Link over an IRS at 'ip' with orientation 'io', 's1' and 's2' are the bounce
// positions nearest to the IRS (the midpoints of the segments for LOS paths). Returns the coefficients of codebook entry i
// [n_rx, n_tx] and in 'best' the sum of the magnitudes of the element reflections, the maximum for phase-only weights
static arma::cx_mat irs_link(const quadriga_lib::arrayant<double> &irs, arma::uword i, const quadriga_lib::arrayant<double> &end,
                             const arma::vec &tp, const arma::vec &rp, const arma::vec &ip, const arma::vec &io,
                             const arma::vec &s1, const arma::vec &s2, double fc, arma::mat &best)
{
    const arma::mat f1(s1), f2(s2), z(3, 1, arma::fill::zeros), T(tp), R(rp), I(ip), O(io);
    const arma::mat Mp = arma::mat({1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0}).t();
    const arma::vec g = {1.0}, l = {0.0};
    arma::cx_cube A, B, cc;
    arma::cube dl;
    auto ide = irs;
    ide.port_weights.reset();
    quadriga_lib::get_channels_spherical<double>(end, ide, T, z, I, O, f1, f1, g, l, Mp, A, dl, fc);
    quadriga_lib::get_channels_spherical<double>(ide, end, I, O, R, z, f2, f2, g, l, Mp, B, dl, fc);
    best.zeros(B.n_rows, A.n_cols);
    for (arma::uword t = 0; t < A.n_cols; ++t)
        for (arma::uword r = 0; r < B.n_rows; ++r)
            for (arma::uword k = 0; k < A.n_rows; ++k)
                best(r, t) += std::abs(A(k, t, 0)) * std::abs(B(r, k, 0));
    quadriga_lib::get_channels_irs<double>(end, end, irs, T, z, R, z, I, O, f1, f1, g, l, Mp, f2, f2, g, l, Mp, cc, dl, i, -400.0, fc);
    return cc.slice(0);
}

TEST_CASE("generate_irs - the weights align the reflections of all elements")
{
    // The link equals the sum of the magnitudes of the element reflections for far, near and mixed ends, for an IRS moved and
    // rotated about all axes, and for NLOS segments, where the end is the bounce next to the IRS. The planar weights of the
    // near ends and the weights for the Tx position behind a bounce must miss the optimum, so that the cases test the position.
    const double fc = 28e9, deg = arma::datum::pi / 180.0;
    const arma::vec ip = {10.0, -5.0, 3.0}, io = {0.2, -0.3, 0.6};
    arma::cube R;
    quadriga_lib::calc_rotation_matrix<double>(arma::cube(io.memptr(), 3, 1, 1), R);
    auto local = [&](double tilt, double pan) -> arma::vec
    { return {std::cos(tilt * deg) * std::cos(pan * deg), std::cos(tilt * deg) * std::sin(pan * deg), -std::sin(tilt * deg)}; };
    auto global = [&](double d, double tilt, double pan) // Point at the distance d in a direction of the IRS frame
    {
        const arma::vec u = local(tilt, pan);
        arma::vec x = ip;
        for (arma::uword i = 0; i < 3; ++i)
            for (arma::uword j = 0; j < 3; ++j)
                x(i) += d * R(i + 3 * j) * u(j);
        return x;
    };
    const auto iso = quadriga_lib::generate_antenna<double>("iso", 10.0, fc);
    const arma::mat t = {{5.0, -30.0}}, r = {{-10.0, 25.0}}, none;
    auto make = [&](const arma::mat &tp, const arma::mat &rp, const arma::mat &st, const arma::mat &sr)
    {
        const bool scene = !tp.is_empty() || !rp.is_empty();
        return quadriga_lib::generate_irs<double>(5.0, fc, {}, {12, 12}, {}, {}, tp, rp, scene ? arma::mat(ip) : none, scene ? arma::mat(io) : none, {}, st, sr);
    };
    auto ratio = [&](const quadriga_lib::arrayant<double> &irs, const arma::vec &tp, const arma::vec &rp, const arma::vec &s1, const arma::vec &s2)
    {
        arma::mat best;
        return std::abs(irs_link(irs, 0, iso, tp, rp, ip, io, s1, s2, fc, best)(0, 0)) / best(0, 0);
    };
    const arma::vec near_t = global(0.3, 5.0, -30.0), near_r = global(0.4, -10.0, 25.0);
    const arma::vec far_t = global(2000.0, 5.0, -30.0), far_r = global(2000.0, -10.0, 25.0);
    auto mid = [&](const arma::vec &x) { return arma::vec(0.5 * (x + ip)); };

    CHECK(ratio(make(far_t, far_r, none, none), far_t, far_r, mid(far_t), mid(far_r)) > 1.0 - 1e-6);
    CHECK(ratio(make(none, none, t, r), far_t, far_r, mid(far_t), mid(far_r)) > 1.0 - 1e-6);
    CHECK(ratio(make(near_t, near_r, none, none), near_t, near_r, mid(near_t), mid(near_r)) > 1.0 - 1e-6);
    CHECK(ratio(make(none, near_r, t, none), far_t, near_r, mid(far_t), mid(near_r)) > 1.0 - 1e-6);
    CHECK(ratio(make(near_t, none, none, r), near_t, far_r, mid(near_t), mid(far_r)) > 1.0 - 1e-6);
    CHECK(ratio(make(none, none, t, r), near_t, near_r, mid(near_t), mid(near_r)) < 0.9);

    // Directions and distant positions give the same weights, also the sum of two directions beyond a single beam
    const arma::mat t2 = {{-10.0, 60.0}}, r2 = {{-20.0, 50.0}};
    const auto w_dir = make(none, none, t2, r2), w_pos = make(global(1e7, -10.0, 60.0), global(1e7, -20.0, 50.0), none, none);
    CHECK(arma::abs(w_dir.port_weights - w_pos.port_weights).max() < 1e-6);
    const arma::vec t2_g = global(2000.0, -10.0, 60.0), r2_g = global(2000.0, -20.0, 50.0);
    CHECK(ratio(w_dir, t2_g, r2_g, mid(t2_g), mid(r2_g)) > 1.0 - 1e-6);

    // NLOS: one bounce in each segment
    const arma::vec s1 = global(0.5, 5.0, -20.0), s2 = global(0.6, 0.0, 40.0), tx = global(30.0, 0.0, -50.0), rx = global(20.0, -10.0, 25.0);
    CHECK(ratio(make(s1, s2, none, none), tx, rx, s1, s2) > 1.0 - 1e-6);
    CHECK(ratio(make(tx, s2, none, none), tx, rx, s1, s2) < 0.5);
    CHECK(ratio(make(s1, rx, none, none), tx, rx, s1, s2) < 0.5);
}

TEST_CASE("generate_irs - the reflection at 0 dB is that of a metal plate of the same area")
{
    // Normal incidence, unit path gains, all reflections in phase: the link power is (4 pi A / lambda^2)^2 for a perfectly
    // conducting plate of area A, here 8 x 8 wavelengths, whatever the number of elements; the gain of the surface adds to it.
    const double fc = 28e9;
    const arma::vec tp = {5000.0, 0.0, 0.0}, z(3, arma::fill::zeros);
    const auto iso = quadriga_lib::generate_antenna<double>("iso", 10.0, fc);
    const double plate = 4.0 * arma::datum::pi * 64.0;
    for (double d : {0.5, 0.25})
    {
        const arma::uword n = arma::uword(std::lround(8.0 / d));
        const auto irs = quadriga_lib::generate_irs<double>(10.0, fc, {}, {n, n}, {d}, {}, {}, {}, {}, {}, {0.0, -3.0}, {0.0}, {0.0});
        for (arma::uword i = 0; i < 2; ++i)
        {
            arma::mat best;
            const double h = std::abs(irs_link(irs, i, iso, tp, tp, z, z, 0.5 * tp, 0.5 * tp, fc, best)(0, 0));
            CHECK(std::abs(h / (plate * (i == 0 ? 1.0 : std::pow(10.0, -0.15))) - 1.0) < 1e-4);
        }
    }

    // Panels: the plate has the area that the panels cover together (touching, with gaps, half and fully overlapping,
    // interleaved without coinciding elements). Sparse cells reflect less, with the directivity of the element also at
    // a seam that is narrower than the cells
    struct item
    {
        arma::uvec panel;
        arma::vec spacing;
        double area; // Covered area in square wavelengths, 0: not capped
    };
    const double directivity = std::pow(arma::abs(quadriga_lib::generate_antenna<double>("custom", 10.0, fc, {120.0, 120.0}).e_theta).max(), 2.0);
    const std::vector<item> items = {
        {{8, 8, 1, 2}, {0.5, 0.5, 4.0, 4.0}, 32.0}, {{8, 8, 2, 1}, {0.5, 0.5, 5.0, 4.0}, 32.0}, // Touching, gap of 1
        {{8, 8, 1, 2}, {0.5, 0.5, 4.0, 2.0}, 24.0}, {{8, 8, 2, 2}, {0.5, 0.5, 0.0, 0.0}, 16.0}, // Half, four fully overlapping
        {{16, 8, 1, 2}, {0.5, 0.5, 8.0, 0.25}, 34.0}, {{16, 8, 1, 2}, {0.5, 1.0, 8.0, 0.5}, 68.0}, // Interleaved along y
        {{8, 8, 2, 2}, {1.0, 1.0, 0.5, 0.5}, 72.25}, {{4, 2, 3, 1}, {0.5, 0.5, 1.0, 1.0}, 4.0}, // Along both axes, three along z
        {{8, 8, 1, 2}, {0.7, 0.7, 5.6, 5.3}, 0.0}};
    for (const item &it : items)
    {
        arma::mat best;
        const auto irs = quadriga_lib::generate_irs<double>(10.0, fc, {}, it.panel, it.spacing, {}, {}, {}, {}, {}, {}, {0.0}, {0.0});
        const double h = std::abs(irs_link(irs, 0, iso, tp, tp, z, z, 0.5 * tp, 0.5 * tp, fc, best)(0, 0));
        const double ref = it.area > 0.0 ? 4.0 * arma::datum::pi * it.area : double(irs.n_elements()) * directivity;
        INFO("panel " << it.panel.t() << "spacing " << it.spacing.t());
        CHECK(std::abs(h / ref - 1.0) < 2e-4);
    }

    // Each incident polarization, for both polarization models
    const auto xp = quadriga_lib::generate_antenna<double>("xpol", 10.0, fc);
    for (const arma::uvec &pol : {arma::uvec{2, 1}, arma::uvec{3, 1}, arma::uvec{3, 2}})
    {
        arma::mat best;
        const auto irs = quadriga_lib::generate_irs<double>(5.0, fc, {}, {16, 16}, {0.5}, pol, {}, {}, {}, {}, {}, {0.0}, {0.0});
        const arma::cx_mat h = irs_link(irs, 0, xp, tp, tp, z, z, 0.5 * tp, 0.5 * tp, fc, best);
        CHECK(std::abs(std::abs(h(0, 0)) / plate - 1.0) < 1e-4);
        CHECK(std::abs(std::abs(h(1, 1)) / plate - 1.0) < 1e-4);
    }
}

TEST_CASE("generate_irs - codebook entries, polarizations and gain of a link")
{
    // Entry i serves Rx i, for one Tx; both polarizations of the element pairs reflect; -6 dB gain lowers the link power
    // by 6 dB (applied once). Element pairs of +/-45 degree fields reflect without depolarization
    const double fc = 3.5e9, d = 2000.0, deg = arma::datum::pi / 180.0;
    auto dir = [&](double az) { return arma::vec{d * std::cos(az * deg), d * std::sin(az * deg), 0.0}; };
    const arma::vec tp = dir(-40.0), z(3, arma::fill::zeros);
    const auto xp = quadriga_lib::generate_antenna<double>("xpol", 10.0, fc);
    const arma::mat rp = arma::join_rows(dir(20.0), dir(50.0));
    for (const arma::uvec &pol : {arma::uvec{2, 2}, arma::uvec{3, 2}})
    {
        const auto irs = quadriga_lib::generate_irs<double>(5.0, fc, {}, {4, 4}, {}, pol, tp, rp, z, z, {0.0, -6.0});
        REQUIRE(irs.n_elements() == 32);
        REQUIRE(irs.n_ports() == 2);
        for (arma::uword i = 0; i < 2; ++i)
        {
            arma::mat best, best_v;
            const arma::vec r = rp.col(i);
            const arma::cx_mat h = irs_link(irs, i, xp, tp, r, z, z, 0.5 * tp, 0.5 * r, fc, best);
            const auto v = quadriga_lib::generate_irs<double>(5.0, fc, {}, {4, 4}, {}, {}, tp, r, z, z);
            irs_link(v, 0, xp, tp, r, z, z, 0.5 * tp, 0.5 * r, fc, best_v);
            const double ref = best_v(0, 0) * (i == 0 ? 1.0 : std::pow(10.0, -0.3));
            CHECK(std::abs(std::abs(h(0, 0)) / ref - 1.0) < 1e-6);
            CHECK(std::abs(std::abs(h(1, 1)) / ref - 1.0) < 1e-6);
            CHECK(std::abs(h(0, 1)) + std::abs(h(1, 0)) < 1e-6 * ref);
        }
    }
}
