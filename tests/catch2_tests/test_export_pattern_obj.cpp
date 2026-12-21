// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Pins down export_pattern_obj: input validation (file extension, folder, non-finite range, radius and field
// values, all-zero pattern) and the structure of the written OBJ file (finite vertices, each vertex written once,
// face indices in range), and the shape of an omni pattern (a sphere around the element position). Other rendered shapes
// are not compared against an oracle.

#include <catch2/catch_test_macros.hpp>

#include "quadriga_lib.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <regex>
#include <set>
#include <string>
#include <vector>

TEST_CASE("Arrayant OBJ Export")
{
    auto ant = quadriga_lib::generate_antenna<float>("3GPP", 1.0, NAN, {}, {1, 2});
    CHECK(ant.name == "3gpp");
    ant.name = "g_pp";

    REQUIRE_THROWS_AS(quadriga_lib::export_pattern_obj("testantenna.obx", ant), std::invalid_argument);
    REQUIRE_THROWS_AS(quadriga_lib::export_pattern_obj<float>("testantenna.obj", ant, {}, 0.0), std::invalid_argument);
    REQUIRE_THROWS_AS(quadriga_lib::export_pattern_obj("test_no_such_dir_ant/testantenna.obj", ant), std::runtime_error);

    // Non-finite range or radius would give NaN or Inf vertex coordinates
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    REQUIRE_THROWS_AS(quadriga_lib::export_pattern_obj<float>("testantenna.obj", ant, {}, inf), std::invalid_argument);
    REQUIRE_THROWS_AS(quadriga_lib::export_pattern_obj<float>("testantenna.obj", ant, {}, nan), std::invalid_argument);
    REQUIRE_THROWS_AS(quadriga_lib::export_pattern_obj<float>("testantenna.obj", ant, {}, 30.0, "jet", nan), std::invalid_argument);
    REQUIRE_THROWS_AS(quadriga_lib::export_pattern_obj<float>("testantenna.obj", ant, {}, 30.0, "jet", inf), std::invalid_argument);

    // Non-finite field values; the throw comes before any file is written
    std::remove("testantenna.mtl");
    for (float v : {nan, inf})
    {
        auto b = ant;
        b.e_phi(b.n_elevation() / 2, b.n_azimuth() / 2, 0) = v; // A grid point the export samples
        REQUIRE_THROWS_AS(quadriga_lib::export_pattern_obj<float>("testantenna.obj", b), std::invalid_argument);
        CHECK(!std::ifstream("testantenna.mtl").good());
    }

    quadriga_lib::export_pattern_obj<float>("testantenna.obj", ant, {}, 30.0, "jet", 0.4, 4);

    // An all-zero pattern has no shape to draw
    auto z = quadriga_lib::generate_antenna<float>("omni", 10.0f);
    z.e_theta.zeros();
    REQUIRE_THROWS_AS(quadriga_lib::export_pattern_obj("testantenna.obj", z), std::invalid_argument);

    std::remove("testantenna.obj");
    std::remove("testantenna.mtl");
}

// An omni pattern is drawn as a sphere: every vertex lies at the object radius from the element position (float text)
TEST_CASE("Arrayant OBJ Export - an omni pattern is a sphere around the element position")
{
    auto ant = quadriga_lib::generate_antenna<double>("omni", 10.0);
    ant.element_pos = arma::mat({1.5, -2.0, 0.25}).t();
    quadriga_lib::export_pattern_obj<double>("test_pattern_sphere.obj", ant, {}, 30.0, "jet", 0.5, 2);
    std::ifstream f("test_pattern_sphere.obj");
    REQUIRE(f.is_open());
    size_t n = 0;
    double max_err = 0.0;
    std::string line;
    while (std::getline(f, line))
        if (line.rfind("v ", 0) == 0)
        {
            double x = 0.0, y = 0.0, z = 0.0;
            REQUIRE(std::sscanf(line.c_str(), "v %lf %lf %lf", &x, &y, &z) == 3);
            const double r = std::sqrt((x - 1.5) * (x - 1.5) + (y + 2.0) * (y + 2.0) + (z - 0.25) * (z - 0.25));
            max_err = std::max(max_err, std::abs(r - 0.5));
            ++n;
        }
    f.close();
    std::ifstream fo("test_pattern_sphere.obj"), fm("test_pattern_sphere.mtl");
    const std::string obj((std::istreambuf_iterator<char>(fo)), std::istreambuf_iterator<char>());
    const std::string mtl((std::istreambuf_iterator<char>(fm)), std::istreambuf_iterator<char>());
    fo.close(), fm.close();
    std::remove("test_pattern_sphere.obj");
    std::remove("test_pattern_sphere.mtl");
    CHECK(n == 42); // icosphere with 2 subdivisions: 10 * 2^2 + 2 vertices
    CHECK(max_err < 1e-6); // float text: 9 significant digits
    CHECK(obj.find("\no QuaDRiGa_ANT_" + ant.name + "_000\n") != std::string::npos); // names with leading zeros
    CHECK(obj.find("\nusemtl QuaDRiGa_ANT_jet_") != std::string::npos);
    CHECK(mtl.find("\nnewmtl QuaDRiGa_ANT_jet_00\nKd ") != std::string::npos);
    const std::regex kd_line("\nKd ([^\n]*)\n"), kd_text("[01]\\.[0-9]{6} [01]\\.[0-9]{6} [01]\\.[0-9]{6}");
    size_t n_kd = 0;
    for (auto it = std::sregex_iterator(mtl.begin(), mtl.end(), kd_line); it != std::sregex_iterator(); ++it, ++n_kd)
        CHECK(std::regex_match((*it)[1].str(), kd_text)); // every colour with 6 decimals
    CHECK(n_kd == 64);
}

// A subnormal directivity range and a pattern whose peak power is subnormal must not overflow the scale factors to Inf
TEST_CASE("Arrayant OBJ Export - tiny range and tiny pattern give finite vertices")
{
    auto vertices_finite = [](const std::string &fn)
    {
        std::ifstream f(fn);
        REQUIRE(f.is_open());
        size_t n = 0;
        std::string line;
        while (std::getline(f, line))
            if (line.rfind("v ", 0) == 0)
            {
                double x = 0.0, y = 0.0, z = 0.0;
                REQUIRE(std::sscanf(line.c_str(), "v %lf %lf %lf", &x, &y, &z) == 3);
                if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
                    return false;
                ++n;
            }
        return n > 0;
    };

    auto ant = quadriga_lib::generate_antenna<double>("dipole", 10.0);
    quadriga_lib::export_pattern_obj("testantenna_tiny.obj", ant, {}, std::numeric_limits<double>::denorm_min(), "jet", 1.0, 2);
    CHECK(vertices_finite("testantenna_tiny.obj"));

    ant.e_theta *= 1.0e-160, ant.e_phi *= 1.0e-160;
    quadriga_lib::export_pattern_obj("testantenna_tiny.obj", ant, {}, 30.0, "jet", 1.0, 2);
    CHECK(vertices_finite("testantenna_tiny.obj"));
    std::remove("testantenna_tiny.obj"), std::remove("testantenna_tiny.mtl");
}

TEST_CASE("Arrayant OBJ Export - every vertex is written once per element")
{
    // Each vertex is written once, not again for every face that uses it
    auto ant = quadriga_lib::generate_antenna<double>("omni", 1.0);
    quadriga_lib::copy_element(ant, 0, {1}); // two elements
    ant.element_pos(0, 1) = 2.0;
    quadriga_lib::export_pattern_obj("testantenna_unique.obj", ant, {}, 30.0, "jet", 0.4, 3);

    std::ifstream f("testantenna_unique.obj");
    REQUIRE(f.is_open());
    std::vector<std::vector<std::string>> verts; // per object
    std::vector<size_t> max_index;               // largest face index per object
    size_t n_vert_total = 0, n_faces = 0;
    std::string line;
    while (std::getline(f, line))
    {
        if (line.rfind("o ", 0) == 0)
            verts.emplace_back(), max_index.push_back(0);
        else if (line.rfind("v ", 0) == 0)
        {
            REQUIRE(!verts.empty());
            verts.back().push_back(line);
            ++n_vert_total;
        }
        else if (line.rfind("f ", 0) == 0)
        {
            REQUIRE(!verts.empty());
            ++n_faces;
            size_t a = 0, b = 0, c = 0;
            REQUIRE(std::sscanf(line.c_str(), "f %zu %zu %zu", &a, &b, &c) == 3);
            size_t m = std::max(a, std::max(b, c));
            max_index.back() = std::max(max_index.back(), m);
        }
    }
    f.close();
    REQUIRE(verts.size() == 2);
    CHECK(n_faces > 0);
    size_t n_before = 0;
    for (size_t o = 0; o < verts.size(); ++o)
    {
        std::set<std::string> uniq(verts[o].begin(), verts[o].end());
        CHECK(uniq.size() == verts[o].size()); // no vertex written twice
        CHECK(max_index[o] == n_before + verts[o].size()); // every written vertex is used by a face
        n_before += verts[o].size();
    }
    CHECK(n_before == n_vert_total);

    std::remove("testantenna_unique.obj");
    std::remove("testantenna_unique.mtl");
}

TEST_CASE("Arrayant OBJ Export - vertices shared by neighbouring faces are written once")
{
    // Number of 'v' and 'f' lines at icosphere_n_div = 8 (1280 faces): an omni pattern keeps all 642 distinct
    // icosphere vertices; a 60 x 60 degree beam shown over 30 dB collapses the directions below the range into the
    // centre, so faces there are dropped and nearby vertices merge (merge distance 1 mm at a radius of 1 m)
    auto count = [](const std::string &fn, size_t &n_v, size_t &n_f)
    {
        std::ifstream f(fn);
        std::string line;
        n_v = 0, n_f = 0;
        while (std::getline(f, line))
            n_v += line.rfind("v ", 0) == 0, n_f += line.rfind("f ", 0) == 0;
    };
    size_t n_v = 0, n_f = 0;
    auto omni = quadriga_lib::generate_antenna<double>("omni");
    quadriga_lib::export_pattern_obj("test_vf.obj", omni, {}, 30.0, "jet", 1.0, 8);
    count("test_vf.obj", n_v, n_f);
    CHECK(n_v == 642);
    CHECK(n_f == 1280);

    auto beam = quadriga_lib::generate_antenna<double>("custom", 5.0, 3.5e9, {60.0, 60.0});
    quadriga_lib::export_pattern_obj("test_vf.obj", beam, {}, 30.0, "jet", 1.0, 8);
    count("test_vf.obj", n_v, n_f);
    CHECK(n_v == 294);
    CHECK(n_f == 584);

    // A short dipole has nulls at the poles: vertices near them lie within the merge distance of the centre, also
    // across the cells of the merge grid
    auto dipole = quadriga_lib::generate_antenna<double>("dipole", 5.0);
    quadriga_lib::export_pattern_obj("test_vf.obj", dipole, {}, 30.0, "jet", 1.0, 16);
    count("test_vf.obj", n_v, n_f);
    CHECK(n_v == 2561);
    CHECK(n_f == 5120);

    // Each element is a separate object with its own vertices
    auto xpol = quadriga_lib::generate_antenna<double>("xpol", 10.0);
    quadriga_lib::export_pattern_obj("test_vf.obj", xpol, {}, 30.0, "jet", 1.0, 8);
    count("test_vf.obj", n_v, n_f);
    CHECK(n_v == 2 * 642);
    CHECK(n_f == 2 * 1280);

    std::remove("test_vf.obj");
    std::remove("test_vf.mtl");
}
