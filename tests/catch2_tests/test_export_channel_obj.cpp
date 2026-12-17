// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// path_to_tube and export_channel_obj: the export runs for the minimal ray-tracing channel (positions,
// polarization matrix, interaction coordinates) with all optional arguments, rejects incomplete channels and
// invalid arguments, and skips paths with non-finite coordinates or no extent beyond the tube.
// Oracles: the written gain equals calc_channel_gain; written vertices equal the path points (polyline) or lie at
// the tube radius (first ring); color indices lie in [0, 63].

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <cmath>
#include <fstream>
#include <iostream>
#include <iterator>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

#include "quadriga_lib.hpp"

TEST_CASE("Tools - Path 2 Tube")
{
    arma::mat path = {{1.0, 10.0, 10.0, 12.0},
                      {0.0, 0.0, 10.0, 0.0},
                      {0.0, 0.0, 0.0, 0.0}};

    arma::mat vert;
    arma::umat faces;
    quadriga_lib::path_to_tube(path, 0.1, 3, &vert, &faces);
}

TEST_CASE("Tools - Path 2 Tube Short segments")
{
    arma::fmat path = {{1.0, 1.0, 1.0, 10.0, 10.0, 12.0, 12.001},
                       {0.0, 0.0, 0.001, 5.0, 5.0, 0.0, 0.0},
                       {0.0, 0.0, 0.0, 1.0, 1.001, 0.0, 0.0}};

    arma::fmat vert;
    arma::umat faces;
    quadriga_lib::path_to_tube(path, 0.1f, 4, &vert, &faces);

    CHECK(vert.n_cols == 12ULL);
}

TEST_CASE("Channel - OBJ Export")
{
    quadriga_lib::channel<double> c;

    REQUIRE_THROWS_AS(quadriga_lib::export_channel_obj("test_chan.obj", c), std::invalid_argument);

    // Single transmitter
    c.tx_pos = {0.0, 0.0, 1.0};
    c.tx_pos = c.tx_pos.t();

    // 2 snapshots
    c.rx_pos = {{20.0, 3.2},
                {0.0, 1.0},
                {1.0, 1.0}};

    REQUIRE_THROWS_AS(quadriga_lib::export_channel_obj("test_chan.obj", c), std::invalid_argument);

    // 2 Paths: LOS and 1 single-bounce
    arma::u32_vec n_interact = {0, 1};
    c.n_interact.push_back(n_interact);
    c.n_interact.push_back(n_interact);

    arma::mat interact_coord = {0.0, 10.0, 1.0};
    c.interact_coord.push_back(interact_coord.t());
    c.interact_coord.push_back(interact_coord.t());

    REQUIRE_THROWS_AS(quadriga_lib::export_channel_obj("test_chan.obj", c), std::invalid_argument);

    arma::mat M(8, 2);
    M(0, 0) = 1.0;
    M(0, 1) = 0.1;
    M(6, 0) = -1.0;
    M(6, 1) = -0.1;
    c.polmat.push_back(M);
    c.polmat.push_back(M);

    c.center_freq = 1.0e9;

    // This is the minimum data required from the RT simulation:
    // - TX and RX positions, Polarization Matrix and Path interaction coordinates
    quadriga_lib::export_channel_obj("test_chan.obj", c);
    quadriga_lib::export_channel_obj("test_chan.obj", c, 1);
    quadriga_lib::export_channel_obj("test_chan.obj", c, 0, -50.0);
    quadriga_lib::export_channel_obj("test_chan.obj", c, 0, -50.0, -82.6);
    REQUIRE_THROWS_AS(quadriga_lib::export_channel_obj("test_no_such_dir_chan/test_chan.obj", c), std::runtime_error);

    REQUIRE_THROWS_AS(quadriga_lib::export_channel_obj("test_chan.obj", c, 0, -50.0, -82.6, "bla"), std::invalid_argument);

    quadriga_lib::export_channel_obj("test_chan.obj", c, 0, -50.0, -82.6, "turbo");
    const arma::uvec i_snap = {1, 0, 0, 1};
    quadriga_lib::export_channel_obj("test_chan.obj", c, 0, -50.0, -82.6, "jet", i_snap, 0.5, 0.2, 12);

    // Names with leading zeros, colours and the path table with 6 decimals
    auto slurp = [](const char *fn)
    {
        std::ifstream f(fn);
        return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    };
    const std::string obj = slurp("test_chan.obj"), mtl = slurp("test_chan.mtl");
    INFO(obj.substr(0, 600));
    CHECK(obj.find("\n# Snapshot 1\n") != std::string::npos);
    CHECK(obj.find("\no QuaDRiGa_path_s0001_p0000\n") != std::string::npos);
    CHECK(std::regex_search(obj, std::regex("\n# 0000 +[0-9]+\\.[0-9]{6} +-?[0-9]+\\.[0-9]{6} +[0-9]+\n")));
    CHECK(std::regex_search(obj, std::regex("\nusemtl QuaDRiGa_PATH_jet_[0-9]{2}\n")));
    const std::regex usemtl("\nusemtl ([^\n]*)\n"); // every material that is used is defined
    size_t n_usemtl = 0;
    for (auto it = std::sregex_iterator(obj.begin(), obj.end(), usemtl); it != std::sregex_iterator(); ++it, ++n_usemtl)
        CHECK(mtl.find("\nnewmtl " + (*it)[1].str() + "\n") != std::string::npos);
    CHECK(n_usemtl > 0);
    CHECK(mtl.find("\nnewmtl QuaDRiGa_PATH_jet_00\nKd ") != std::string::npos);
    const std::regex kd_line("\nKd ([^\n]*)\n"), kd_text("[01]\\.[0-9]{6} [01]\\.[0-9]{6} [01]\\.[0-9]{6}");
    size_t n_kd = 0;
    for (auto it = std::sregex_iterator(mtl.begin(), mtl.end(), kd_line); it != std::sregex_iterator(); ++it, ++n_kd)
        CHECK(std::regex_match((*it)[1].str(), kd_text)); // every colour with 6 decimals
    CHECK(n_kd == 64);

    std::remove("test_chan.obj");
    std::remove("test_chan.mtl");
}
TEST_CASE("Channel - OBJ Export skips paths with non-finite coordinates")
{
    quadriga_lib::channel<double> c;
    c.tx_pos = arma::mat({0.0, 0.0, 1.0}).t();
    c.rx_pos = arma::mat({20.0, 0.0, 1.0}).t();
    c.center_freq = 1.0e9;

    // 2 paths: LOS and a single-bounce path with a NaN interaction point
    c.n_interact.push_back(arma::u32_vec({0, 1}));
    c.interact_coord.push_back(arma::mat({arma::datum::nan, 10.0, 1.0}).t());
    c.coeff.push_back(arma::cx_cube(arma::cube(1, 1, 2, arma::fill::value(1.0e-3)), arma::cube(1, 1, 2, arma::fill::zeros)));
    c.delay.push_back(arma::cube(1, 1, 2, arma::fill::value(1.0e-7)));

    // The gain range must be positive
    REQUIRE_THROWS_AS(quadriga_lib::export_channel_obj("test_chan_nonfinite.obj", c, 0, -100.0, -100.0), std::invalid_argument);
    REQUIRE_THROWS_AS(quadriga_lib::export_channel_obj("test_chan_nonfinite.obj", c, 0, -100.0, -60.0), std::invalid_argument);

    quadriga_lib::export_channel_obj("test_chan_nonfinite.obj", c, 0, 0.0, -100.0);

    std::ifstream file("test_chan_nonfinite.obj");
    REQUIRE(file.is_open());
    std::string line;
    int n_obj = 0, n_nan = 0;
    while (std::getline(file, line))
    {
        if (line.rfind("o QuaDRiGa_path", 0) == 0)
            ++n_obj;
        if (line.rfind("#", 0) != 0 && line.find("nan") != std::string::npos) // the comment table also lists skipped paths
            ++n_nan;
    }
    file.close();
    std::remove("test_chan_nonfinite.obj");
    std::remove("test_chan_nonfinite.mtl");

    CHECK(n_obj == 1);
    CHECK(n_nan == 0);
}

// Lines of a text file
static std::vector<std::string> read_lines(const std::string &fn)
{
    std::vector<std::string> lines;
    std::ifstream in(fn);
    std::string line;
    while (std::getline(in, line))
        lines.push_back(line);
    return lines;
}

// Single-bounce path of the given start x (TX, interaction point, RX), normalized polmat, linear path_gain 1e-14
static quadriga_lib::channel<double> one_path_channel(double x)
{
    quadriga_lib::channel<double> c;
    c.center_freq = 1.0e9;
    c.tx_pos = arma::mat({x, 20.0, 30.0}).t();
    c.rx_pos = arma::mat({x + 100.0, 20.0, 30.0}).t();
    c.n_interact.push_back(arma::u32_vec({1}));
    c.interact_coord.push_back(arma::mat({x + 50.0, 60.0, 30.0}).t());
    arma::mat pm(8, 1, arma::fill::zeros);
    pm(0, 0) = 1.0, pm(6, 0) = 1.0; // column power 1, as qrt_file_read with normalize_polmat
    c.polmat.push_back(pm);
    c.path_gain.push_back(arma::vec({1.0e-14}));
    c.path_length.push_back(arma::vec({2.0 * std::sqrt(50.0 * 50.0 + 40.0 * 40.0)}));
    return c;
}

TEST_CASE("Channel - OBJ Export gain from polmat follows calc_channel_gain")
{
    auto c = one_path_channel(0.0);
    const double gain_dB = 10.0 * std::log10(quadriga_lib::calc_channel_gain(c)(0)); // -137 dB

    quadriga_lib::export_channel_obj("test_chan_gain.obj", c, 0, -60.0, -200.0);
    double written = NAN;
    for (const auto &line : read_lines("test_chan_gain.obj"))
        if (line.rfind("# 0000", 0) == 0)
        {
            std::istringstream ss(line.substr(6));
            double length = 0.0;
            ss >> length >> written;
        }
    CHECK(std::abs(written - gain_dB) < 1.0e-3); // the table has 6 decimals

    // Without path_gain the free-space gain needs a positive, finite center_freq; with path_gain it is not used
    auto d = c;
    d.path_gain.clear();
    for (double f : {0.0, -1.0e9, (double)NAN, (double)INFINITY})
    {
        d.center_freq = f;
        CHECK_THROWS_AS(quadriga_lib::export_channel_obj("test_chan_gain.obj", d), std::invalid_argument);
    }
    c.center_freq = 0.0;
    CHECK_NOTHROW(quadriga_lib::export_channel_obj("test_chan_gain.obj", c));

    // path_gain is a linear power
    for (double g : {-1.0e-14, (double)NAN})
    {
        c.path_gain[0](0) = g;
        CHECK_THROWS_AS(quadriga_lib::export_channel_obj("test_chan_gain.obj", c), std::invalid_argument);
    }

    // Two snapshots: the second one is checked too
    auto c2 = one_path_channel(0.0);
    c2.rx_pos = arma::join_rows(c2.rx_pos, c2.rx_pos);
    c2.n_interact.push_back(c2.n_interact[0]), c2.interact_coord.push_back(c2.interact_coord[0]);
    c2.polmat.push_back(c2.polmat[0]), c2.path_length.push_back(c2.path_length[0]);
    c2.path_gain.push_back(arma::vec({-1.0e-14}));
    CHECK_THROWS_AS(quadriga_lib::export_channel_obj("test_chan_gain.obj", c2), std::invalid_argument);
    c2.path_gain.clear();
    c2.center_freq = arma::vec({1.0e9, 0.0});
    CHECK_THROWS_AS(quadriga_lib::export_channel_obj("test_chan_gain.obj", c2), std::invalid_argument);
    CHECK_NOTHROW(quadriga_lib::export_channel_obj("test_chan_gain.obj", c2, 0, -60.0, -200.0, "jet", {0}));

    // With coefficients neither center_freq nor path_gain is used
    auto c3 = one_path_channel(0.0);
    c3.center_freq = (double)NAN;
    c3.path_gain[0](0) = -1.0;
    c3.coeff.push_back(arma::cx_cube(arma::cube(1, 1, 1, arma::fill::value(1.0e-4)), arma::cube(1, 1, 1, arma::fill::zeros)));
    c3.delay.push_back(arma::cube(1, 1, 1, arma::fill::zeros));
    CHECK_NOTHROW(quadriga_lib::export_channel_obj("test_chan_gain.obj", c3));

    // Tube radii must be finite and not negative
    for (double r : {-0.01, (double)NAN, (double)INFINITY})
    {
        CHECK_THROWS_AS(quadriga_lib::export_channel_obj("test_chan_gain.obj", c2, 0, -60.0, -200.0, "jet", {0}, r), std::invalid_argument);
        CHECK_THROWS_AS(quadriga_lib::export_channel_obj("test_chan_gain.obj", c2, 0, -60.0, -200.0, "jet", {0}, 0.05, r), std::invalid_argument);
    }

    std::remove("test_chan_gain.obj");
    std::remove("test_chan_gain.mtl");
}

TEST_CASE("Channel - OBJ Export writes vertices that read back in single precision")
{
    for (double x : {12345.678, 123456.789})
    {
        INFO("x = " << x);
        const double tol = 1.2e-7 * (x + 100.0); // a float's unit in the last place at the largest coordinate
        auto c = one_path_channel(x);
        const arma::mat path = {{x, x + 50.0, x + 100.0}, {20.0, 60.0, 20.0}, {30.0, 30.0, 30.0}};

        auto vertices = [](const std::string &fn)
        {
            std::vector<arma::vec> v;
            for (const auto &line : read_lines(fn))
                if (line.rfind("v ", 0) == 0)
                {
                    std::istringstream ss(line.substr(2));
                    arma::vec p(3);
                    ss >> p(0) >> p(1) >> p(2);
                    v.push_back(p);
                }
            return v;
        };

        // Radius 0: the path is written as a polyline through its points
        quadriga_lib::export_channel_obj("test_chan_prec.obj", c, 0, -60.0, -200.0, "jet", {}, 0.0, 0.0);
        auto v = vertices("test_chan_prec.obj");
        REQUIRE(v.size() == 3);
        for (arma::uword i = 0; i < 3; ++i)
            CHECK(arma::max(arma::abs(v[i] - path.col(i))) < tol);

        // Tube of radius 0.05 m: the first ring lies at the radius around the TX, orthogonal to the first segment
        quadriga_lib::export_channel_obj("test_chan_prec.obj", c, 0, -60.0, -200.0, "jet", {}, 0.05, 0.05, 5);
        v = vertices("test_chan_prec.obj");
        REQUIRE(v.size() >= 5);
        const arma::vec dir = arma::normalise(path.col(1) - path.col(0));
        for (arma::uword e = 0; e < 5; ++e)
        {
            const arma::vec d = v[e] - path.col(0);
            CHECK(std::abs(arma::norm(d) - 0.05) < tol);
            CHECK(std::abs(arma::dot(d, dir)) < tol);
        }

        // Without a minimum radius, the gain sets radius and color linearly within [gain_min_dB, gain_max_dB]
        const double t = (10.0 * std::log10(quadriga_lib::calc_channel_gain(c)(0)) + 200.0) / 140.0; // about 0.45
        quadriga_lib::export_channel_obj("test_chan_prec.obj", c, 0, -60.0, -200.0, "jet", {}, 0.05, 0.0, 5);
        v = vertices("test_chan_prec.obj");
        REQUIRE(v.size() >= 5);
        CHECK(std::abs(arma::norm(v[0] - path.col(0)) - 0.05 * t) < tol);
        int i_color = -1;
        for (const auto &line : read_lines("test_chan_prec.obj"))
            if (line.rfind("usemtl QuaDRiGa_PATH_jet_", 0) == 0)
                i_color = std::stoi(line.substr(25));
        CHECK(i_color == (int)std::lround(63.0 * t));
    }
    std::remove("test_chan_prec.obj");
    std::remove("test_chan_prec.mtl");
}

TEST_CASE("Channel - OBJ Export color index stays in range for an infinite path power")
{
    // Float channel with a path power that overflows float (+Inf dB) and a gain range whose float difference overflows
    quadriga_lib::channel<float> c;
    c.center_freq = 1.0e9f;
    c.tx_pos = arma::fmat({0.0f, 0.0f, 10.0f}).t();
    c.rx_pos = arma::fmat({100.0f, 0.0f, 1.5f}).t();
    c.n_interact.push_back(arma::u32_vec({1}));
    c.interact_coord.push_back(arma::fmat({50.0f, 20.0f, 5.0f}).t());
    arma::fmat pm(8, 1, arma::fill::zeros);
    pm(0, 0) = 1.0e30f, pm(6, 0) = 1.0e30f;
    c.polmat.push_back(pm);
    c.path_length.push_back(arma::fvec({110.0f}));

    quadriga_lib::export_channel_obj("test_chan_inf.obj", c, 0, 3.0e38, -3.0e38);
    int n_obj = 0, n_mtl = 0;
    for (const auto &line : read_lines("test_chan_inf.obj"))
    {
        if (line.rfind("o QuaDRiGa_path", 0) == 0)
            ++n_obj;
        if (line.rfind("usemtl QuaDRiGa_PATH_jet_", 0) == 0)
        {
            ++n_mtl;
            const int i_color = std::stoi(line.substr(25));
            CHECK(i_color >= 0);
            CHECK(i_color <= 63);
            CHECK(i_color == 63); // +Inf dB lies above gain_max_dB: the last color
        }
    }
    CHECK(n_obj == 1);
    CHECK(n_mtl == 1);
    std::remove("test_chan_inf.obj");
    std::remove("test_chan_inf.mtl");
}

TEST_CASE("Channel - OBJ Export leaves out paths that fit inside the tube radius")
{
    // RX at the TX position: the LOS path has length 0 and cannot be drawn as a tube; the bounce path is written
    quadriga_lib::channel<double> c;
    c.center_freq = 1.0e9;
    c.tx_pos = arma::mat({0.0, 0.0, 10.0}).t();
    c.rx_pos = c.tx_pos;
    c.n_interact.push_back(arma::u32_vec({0, 1}));
    c.interact_coord.push_back(arma::mat({10.0, 0.0, 10.0}).t());
    arma::mat pm(8, 2, arma::fill::zeros);
    pm(0, 0) = 1.0, pm(6, 0) = 1.0, pm(0, 1) = 1.0, pm(6, 1) = 1.0;
    c.polmat.push_back(pm);
    c.path_gain.push_back(arma::vec({1.0e-6, 1.0e-8}));

    REQUIRE_NOTHROW(quadriga_lib::export_channel_obj("test_chan_short.obj", c, 0, -40.0, -120.0));
    int n_obj = 0;
    for (const auto &line : read_lines("test_chan_short.obj"))
        if (line.rfind("o QuaDRiGa_path", 0) == 0)
            ++n_obj;
    CHECK(n_obj == 1);

    // max_paths counts only the drawn paths: the strongest path (LOS) is left out, the next one is written
    REQUIRE_NOTHROW(quadriga_lib::export_channel_obj("test_chan_short.obj", c, 1, -40.0, -120.0));
    n_obj = 0;
    for (const auto &line : read_lines("test_chan_short.obj"))
        if (line.rfind("o QuaDRiGa_path", 0) == 0)
            ++n_obj;
    CHECK(n_obj == 1);

    // RX 1.5 tube radii from the TX: the LOS path is shorter than the tube is wide and left out
    c.rx_pos(0, 0) = 0.075;
    REQUIRE_NOTHROW(quadriga_lib::export_channel_obj("test_chan_short.obj", c, 0, -40.0, -120.0, "jet", {}, 0.05, 0.05));
    n_obj = 0;
    for (const auto &line : read_lines("test_chan_short.obj"))
        if (line.rfind("o QuaDRiGa_path", 0) == 0)
            ++n_obj;
    CHECK(n_obj == 1);
    std::remove("test_chan_short.obj");
    std::remove("test_chan_short.mtl");
}

TEST_CASE("Channel - OBJ Export leaves out paths with a NaN power")
{
    // A NaN in polmat gives a NaN path power: that path is left out, the other one is written
    quadriga_lib::channel<double> c;
    c.center_freq = 1.0e9;
    c.tx_pos = arma::mat({0.0, 0.0, 10.0}).t();
    c.rx_pos = arma::mat({100.0, 0.0, 10.0}).t();
    c.n_interact.push_back(arma::u32_vec({0, 1}));
    c.interact_coord.push_back(arma::mat({50.0, 20.0, 10.0}).t());
    arma::mat pm(8, 2, arma::fill::zeros);
    pm(0, 0) = 1.0, pm(6, 0) = 1.0, pm(0, 1) = arma::datum::nan, pm(6, 1) = 1.0;
    c.polmat.push_back(pm);

    REQUIRE_NOTHROW(quadriga_lib::export_channel_obj("test_chan_nan.obj", c));
    int n_obj = 0;
    for (const auto &line : read_lines("test_chan_nan.obj"))
        if (line.rfind("o QuaDRiGa_path", 0) == 0)
            ++n_obj;
    CHECK(n_obj == 1);
    std::remove("test_chan_nan.obj");
    std::remove("test_chan_nan.mtl");
}

// A position beyond the range of a float is an error that names the input, before any file is written
TEST_CASE("Channel - OBJ Export with a position beyond single precision is an error")
{
    auto c = one_path_channel(10.0);
    c.rx_pos(0, 0) = 1e39;
    std::remove("test_chan_range.obj"), std::remove("test_chan_range.mtl");
    CHECK_THROWS_WITH(quadriga_lib::export_channel_obj("test_chan_range.obj", c),
                      Catch::Matchers::ContainsSubstring("Input 'chan' has a value (1e39) beyond the range of single precision"));
    CHECK(!std::ifstream("test_chan_range.obj").good());
    CHECK(!std::ifstream("test_chan_range.mtl").good());
}
