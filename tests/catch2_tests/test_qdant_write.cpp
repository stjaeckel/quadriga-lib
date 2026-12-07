// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// File output of qdant_write, checked by reading back with qdant_read: round trips of single- and multi-element
// arrays, IDs and layouts when appending and overwriting, accuracy of low-level and very large pattern data,
// single-precision accuracy of positions and coupling, locale-independent number text, namespace prefixes.
// Each case writes its own file in the working folder and removes it.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "quadriga_lib.hpp"
#include "quadriga_tools.hpp"

#include <iostream>
#include <fstream>
#include <sstream>
#include <iterator>
#include <string>
#include <clocale>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>

TEST_CASE("Arrayant writing to QDANT file - Minimal test")
{
    std::remove("test.qdant");

    float pi = arma::datum::pi;

    quadriga_lib::arrayant<float> ant;
    ant.azimuth_grid = {-0.75f * pi, 0.0f, 0.75f * pi, pi};
    ant.elevation_grid = {-0.45f * pi, 0.0f, 0.45f * pi};

    arma::mat A = arma::linspace(1.0, 12.0, 12);
    A.reshape(3, 4);

    arma::fcube B;
    B.zeros(3, 4, 1);
    B.slice(0) = arma::conv_to<arma::fmat>::from(A);

    ant.e_theta = arma::cx_fcube(B * 0.5f, B * 0.002f);
    ant.e_phi = arma::cx_fcube(-B, -B * 0.001f);

    arma::fmat C = {1.0f, 2.0f, 4.0f};
    ant.element_pos = C.t();

    ant.port_weights = arma::cx_fmat(1, 1, arma::fill::value(std::complex<float>(1.0f, 0.1f)));
    ant.center_freq = 2.0e9f;
    ant.name = "name";

    unsigned id = quadriga_lib::qdant_write("test.qdant", ant);
    CHECK(id == 1);

    auto antI = quadriga_lib::qdant_read<float>("test.qdant", {1})[0];

    CHECK(arma::approx_equal(antI.azimuth_grid, ant.azimuth_grid, "absdiff", 1e-6));
    CHECK(arma::approx_equal(antI.elevation_grid, ant.elevation_grid, "absdiff", 1e-6));
    CHECK(arma::approx_equal(antI.e_theta, ant.e_theta, "absdiff", 1e-4));
    CHECK(arma::approx_equal(antI.e_phi, ant.e_phi, "absdiff", 1e-4));
    CHECK(arma::approx_equal(antI.element_pos, ant.element_pos, "absdiff", 1e-6));
    CHECK(arma::approx_equal(antI.port_weights, ant.port_weights, "absdiff", 1e-4));
    CHECK(std::abs(antI.center_freq - ant.center_freq) < 0.1f);
    CHECK(antI.name == ant.name);

    std::remove("test.qdant");
}

TEST_CASE("Arrayant writing/reading from QDANT file - Multi-Element Array")
{
    double pi = arma::datum::pi;

    quadriga_lib::arrayant<double> ant;
    ant.name = "bla";
    ant.elevation_grid = arma::linspace<arma::vec>(-90.0, 90.0, 5) * pi / 180.0;
    ant.azimuth_grid = {-pi, 0.0f, 0.5f * pi};

    ant.e_theta.set_size(5, 3, 2), ant.e_phi.set_size(5, 3, 2);
    ant.e_theta.slice(0).fill(std::complex<double>(1.0, 2.0));
    ant.e_phi.slice(0).fill(std::complex<double>(3.0, 4.0));
    ant.e_theta.slice(1).fill(std::complex<double>(5.0, 6.0));
    ant.e_phi.slice(1).fill(std::complex<double>(7.0, 8.0));

    arma::mat A = arma::reshape(arma::linspace<arma::vec>(1.0, 6.0, 6), 2, 3);
    arma::mat B = arma::reshape(arma::linspace<arma::vec>(2.0, 7.0, 6), 2, 3);
    ant.port_weights = arma::cx_mat(A, B);

    unsigned id = quadriga_lib::qdant_write("test2.qdant", ant);
    CHECK(id == 1);

    auto x = quadriga_lib::qdant_read<double>("test2.qdant", {1})[0];
    CHECK(arma::approx_equal(x.e_theta, ant.e_theta, "absdiff", 1e-5));
    CHECK(arma::approx_equal(x.e_phi, ant.e_phi, "absdiff", 2e-5));
    CHECK(arma::approx_equal(x.port_weights, ant.port_weights, "absdiff", 1e-5));

    std::remove("test2.qdant");
}

TEST_CASE("Arrayant writing to QDANT file - Complex test")
{
    std::ofstream f;
    f.open("test.qdant");
    f << "<qdant><arrayant>" << std::endl;
    f << "<name>bla</name>" << std::endl;
    f << "<ElevationGrid>-90 -45 0 45 90</ElevationGrid>" << std::endl;
    f << "<AzimuthGrid>-180 0 90</AzimuthGrid>" << std::endl;
    f << "<EthetaMag>1 2 3 4 5 6 7 8 9 10 11 12 13 14 15</EthetaMag>" << std::endl;
    f << "</arrayant></qdant>" << std::endl;
    f.close();

    double pi = arma::datum::pi;

    quadriga_lib::arrayant<double> ant;
    ant.azimuth_grid = {-0.75 * pi, 0.0, 0.75 * pi, pi};
    ant.elevation_grid = {-0.45 * pi, 0.0, 0.45 * pi};

    arma::mat A = arma::linspace(1.0, 12.0, 12);
    A.reshape(3, 4);

    arma::cube B;
    B.zeros(3, 4, 1);
    B.slice(0) = A;

    ant.e_theta = arma::cx_cube(B * 0.5, B * 0.002);
    ant.e_phi = arma::cx_cube(-B, -B * 0.001);

    arma::mat C = {1.0, 2.0, 4.0};
    ant.element_pos = C.t();

    ant.port_weights = arma::cx_mat(arma::mat({1.0}), arma::mat({0.1}));
    ant.center_freq = 2.0e9;
    ant.name = "name";

    // Append new antenna
    unsigned id = quadriga_lib::qdant_write("test.qdant", ant);

    CHECK(id == 2);

    arma::Mat<unsigned> layout, layout2;

    auto antI = quadriga_lib::qdant_read<float>("test.qdant", {1}, &layout2)[0];

    CHECK(antI.name == "bla");

    antI = quadriga_lib::qdant_read<float>("test.qdant", {2})[0];
    CHECK(antI.name == "name");

    layout = {1, 2};
    CHECK(arma::all(arma::vectorise(layout2 - layout) == 0));

    id = quadriga_lib::qdant_write("test.qdant", ant, 112);
    CHECK(id == 112);

    // Layout can only contain valid entries (error expected)
    layout = {{1, 2, 112}, {112, 112, 6}};
    REQUIRE_THROWS_AS(quadriga_lib::qdant_write("test.qdant", ant, 5, layout), std::invalid_argument);

    // A file that cannot be written (the folder does not exist)
    REQUIRE_THROWS_AS(quadriga_lib::qdant_write("test_no_such_dir_qdant/test.qdant", ant), std::runtime_error);

    id = quadriga_lib::qdant_write("test.qdant", ant, 6, layout);
    CHECK(id == 6);

    antI = quadriga_lib::qdant_read<float>("test.qdant", {6}, &layout2)[0];

    CHECK(arma::all(arma::vectorise(layout2 - layout) == 0));

    std::remove("test.qdant");
}

// Largest absolute difference relative to the largest absolute value of the reference (real or complex)
template <typename T>
static double qdant_rel_err(const arma::Cube<T> &ref, const arma::Cube<T> &x)
{
    if (arma::size(ref) != arma::size(x))
        return INFINITY;
    return (double)arma::abs(ref - x).max() / std::max((double)arma::abs(ref).max(), 1e-300);
}

template <typename T>
static double qdant_rel_err(const arma::Mat<T> &ref, const arma::Mat<T> &x)
{
    return qdant_rel_err(arma::Cube<T>(ref.memptr(), ref.n_rows, ref.n_cols, 1), arma::Cube<T>(x.memptr(), x.n_rows, x.n_cols, 1));
}

// Largest error of the complex field (both components) relative to the peak of the element, over all elements
template <typename T>
static double qdant_err_element(const quadriga_lib::arrayant<T> &ref, const quadriga_lib::arrayant<T> &x)
{
    if (arma::size(ref.e_theta) != arma::size(x.e_theta))
        return INFINITY;
    double err = 0.0;
    for (arma::uword e = 0; e < ref.n_elements(); ++e)
    {
        const arma::cx_mat rt = arma::conv_to<arma::cx_mat>::from(ref.e_theta.slice(e)), rp = arma::conv_to<arma::cx_mat>::from(ref.e_phi.slice(e));
        const arma::cx_mat xt = arma::conv_to<arma::cx_mat>::from(x.e_theta.slice(e)), xp = arma::conv_to<arma::cx_mat>::from(x.e_phi.slice(e));
        double peak = std::max(arma::abs(rt).max(), arma::abs(rp).max());
        if (peak == 0.0)
            continue;
        arma::mat dt = arma::abs(xt - rt), dp = arma::abs(xp - rp);
        for (arma::uword i = 0; i < dt.n_elem; ++i)
            err = std::max(err, std::max(dt(i), dp(i)) / peak);
    }
    return err;
}

// The file is accurate to 6e-8 of the element peak; an element at a low level is quantized relative to its own peak
TEST_CASE("Arrayant writing to QDANT file - Port weight signs and phases")
{
    const std::string fn = "test_qdant_port_weight_phase.qdant";
    auto read_text = [&]()
    {
        std::ifstream in(fn);
        return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    };

    // A negative real weight is a phase of 180 degrees
    auto ant = quadriga_lib::generate_antenna<double>("xpol", 30.0);
    ant.port_weights = arma::cx_mat(arma::mat({{1.0, 0.0}, {0.0, -1.0}}), arma::mat(2, 2, arma::fill::zeros));
    std::remove(fn.c_str());
    quadriga_lib::qdant_write(fn, ant);
    CHECK(read_text().find("port_weights_phase") != std::string::npos);
    auto back = quadriga_lib::qdant_read<double>(fn)[0];
    CHECK(arma::approx_equal(back.port_weights, ant.port_weights, "absdiff", 1e-6));

    // Weights with phase 0 write no phase node; the reader fills zeros
    ant.port_weights = arma::cx_mat(arma::mat({{0.5, 0.0}, {0.0, 2.0}}), arma::mat(2, 2, arma::fill::zeros));
    std::remove(fn.c_str());
    quadriga_lib::qdant_write(fn, ant);
    CHECK(read_text().find("port_weights_phase") == std::string::npos);
    back = quadriga_lib::qdant_read<double>(fn)[0];
    CHECK(arma::approx_equal(back.port_weights, ant.port_weights, "absdiff", 1e-6));
    std::remove(fn.c_str());
}

TEST_CASE("Arrayant writing to QDANT file - Low-level pattern data is kept")
{
    const std::string fn = "test_qdant_low_level.qdant";

    for (double scale : {1e-6, 1e-12, 1e-30})
    {
        std::remove(fn.c_str());
        auto a = quadriga_lib::generate_antenna<double>("custom", 10.0, NAN, {90.0, 90.0, 10.0});
        a.e_theta *= scale;
        quadriga_lib::qdant_write(fn, a);
        auto b = quadriga_lib::qdant_read<double>(fn, {1})[0];
        CHECK(qdant_err_element(a, b) < 1.2e-7);
        CHECK(arma::abs(b.e_theta).max() > 0.5 * scale);
    }

    // One sample at about -110 dB (about -120 dB below the peak) and one exact zero in a normal pattern
    {
        std::remove(fn.c_str());
        auto a = quadriga_lib::generate_antenna<double>("custom", 10.0, NAN, {90.0, 90.0, 10.0});
        a.e_theta(1, 0, 0) = 3e-6;
        a.e_theta(2, 0, 0) = 0.0;
        quadriga_lib::qdant_write(fn, a);
        auto b = quadriga_lib::qdant_read<double>(fn, {1})[0];
        CHECK(qdant_err_element(a, b) < 1.2e-7);
        CHECK(std::abs(b.e_theta(1, 0, 0) / 3e-6 - 1.0) < 0.06); // kept, with at most 0.5 dB rounding
        CHECK(b.e_theta(2, 0, 0) == 0.0);
    }

    // Element 2 of 3 is zero everywhere, element 3 is at -200 dB (accurate relative to its own peak)
    {
        std::remove(fn.c_str());
        auto a = quadriga_lib::generate_antenna<double>("custom", 10.0, NAN, {90.0, 90.0, 10.0});
        quadriga_lib::copy_element(a, 0, arma::uvec{1, 2});
        a.e_theta.slice(1).zeros(), a.e_phi.slice(1).zeros();
        a.e_theta.slice(2) *= 1e-10;
        quadriga_lib::qdant_write(fn, a);
        auto b = quadriga_lib::qdant_read<double>(fn, {1})[0];
        REQUIRE(b.n_elements() == 3);
        CHECK(arma::abs(b.e_theta.slice(1)).max() == 0.0);
        CHECK(qdant_err_element(a, b) < 1.2e-7);
        CHECK(arma::abs(b.e_theta.slice(2)).max() > 0.5e-10);
    }

    // Float pattern at 1e-20 (power 1e-40 is below the smallest normal float); the float reader parses the dB values
    // (about -400) as float, whose resolution there is 3e-5 dB, i.e. 2e-6 of the amplitude
    {
        std::remove(fn.c_str());
        auto a = quadriga_lib::generate_antenna<float>("custom", 10.0f, NAN, {90.0f, 90.0f, 10.0});
        a.e_theta *= 1e-20f;
        quadriga_lib::qdant_write(fn, a);
        auto b = quadriga_lib::qdant_read<float>(fn, {1})[0];
        CHECK(qdant_err_element(a, b) < 1e-5);
    }

    std::remove(fn.c_str());
}

// The file has single-precision-equivalent accuracy: positions and coupling (magnitude, phase) as floats, pattern
// samples within 6e-8 of the element peak
TEST_CASE("Arrayant writing to QDANT file - Single-precision accuracy of positions, coupling and pattern")
{
    const std::string fn = "test_qdant_precision.qdant";
    arma::arma_rng::set_seed(38);

    // Double: 3 elements, 2 ports, random polarimetric pattern (peak about +10 dB)
    {
        std::remove(fn.c_str());
        quadriga_lib::arrayant<double> a;
        a.name = "precision";
        a.azimuth_grid = arma::linspace<arma::vec>(-arma::datum::pi, arma::datum::pi * 0.9, 20);
        a.elevation_grid = arma::linspace<arma::vec>(-arma::datum::pi / 2.0, arma::datum::pi / 2.0, 7);
        a.e_theta.randn(7, 20, 3), a.e_phi.randn(7, 20, 3);
        a.e_phi.slice(2) *= 1e-6, a.e_theta.slice(2) *= 1e-6;
        a.element_pos.randn(3, 3);
        a.element_pos(0, 1) = 123.456789, a.element_pos(1, 1) = 0.000123456789;
        a.port_weights.randn(3, 2);
        a.port_weights(0, 0).real(0.123456789);
        a.center_freq = 3.456789012e9;
        quadriga_lib::qdant_write(fn, a);

        auto b = quadriga_lib::qdant_read<double>(fn, {1})[0];

        // Positions exact as float: the value read back rounds to the same float
        arma::fmat pos_float = arma::conv_to<arma::fmat>::from(a.element_pos);
        CHECK(arma::approx_equal(arma::conv_to<arma::fmat>::from(b.element_pos), pos_float, "absdiff", 0.0f));
        CHECK((float)b.element_pos(0, 1) == 123.456789f);
        CHECK(std::abs(b.element_pos(1, 1) / 0.000123456789 - 1.0) < 1e-7);

        // Coupling from float magnitude and phase: each entry within 3e-7 of its magnitude
        CHECK(arma::max(arma::vectorise(arma::abs(b.port_weights - a.port_weights) / arma::abs(a.port_weights))) < 3e-7);

        // Pattern within 1.2e-7 of the element peak (float epsilon), also for the element at -120 dB; samples far
        // below the peak are not accurate to 1.2e-7 of their own amplitude
        CHECK(qdant_err_element(a, b) < 1.2e-7);
        CHECK(std::abs(b.center_freq - a.center_freq) <= 1.2e-7 * a.center_freq); // single precision
    }

    // Float: positions exact; the pattern error includes the float arithmetic of the reader
    {
        std::remove(fn.c_str());
        quadriga_lib::arrayant<float> a;
        a.azimuth_grid = arma::linspace<arma::fvec>(-arma::fdatum::pi, arma::fdatum::pi * 0.9f, 20);
        a.elevation_grid = arma::linspace<arma::fvec>(-arma::fdatum::pi / 2.0f, arma::fdatum::pi / 2.0f, 7);
        a.e_theta.randn(7, 20, 2), a.e_phi.randn(7, 20, 2);
        a.element_pos.randn(3, 2);
        a.element_pos(0, 1) = 123.456789f;
        a.port_weights.randn(2, 2);
        quadriga_lib::qdant_write(fn, a);

        auto b = quadriga_lib::qdant_read<float>(fn, {1})[0];
        CHECK(arma::approx_equal(b.element_pos, a.element_pos, "absdiff", 0.0f));
        CHECK(qdant_rel_err(a.port_weights, b.port_weights) < 1e-6);
        CHECK(qdant_err_element(a, b) < 1e-6);
    }

    std::remove(fn.c_str());
}

// Number text of the writer: the shortest text that reads back as the same float, in fixed or engineering notation,
// whichever is shorter (exponent a multiple of 3, without '+' and leading zeros), -0 as 0, '.' as decimal point also
// when the C locale uses a comma
TEST_CASE("Arrayant writing to QDANT file - Number text and locale")
{
    const std::string fn = "test_qdant_numtext.qdant", fn_loc = "test_qdant_numtext_locale.qdant";
    auto read_text = [](const std::string &f)
    {
        std::ifstream in(f, std::ios::binary);
        return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    };

    auto a = quadriga_lib::generate_antenna<double>("omni", 10.0);
    quadriga_lib::copy_element(a, 0, {1, 2});
    a.element_pos = {{1200.0, 0.0001, 2.5e-7}, {-0.0, 1e-5, 1e15}, {123456.0, 0.1, 16777216.0}};
    a.azimuth_grid(1) = -169.875 * arma::datum::pi / 180.0; // grids with 0.001 degree
    std::remove(fn.c_str());
    quadriga_lib::qdant_write(fn, a);
    const std::string txt = read_text(fn);
    CHECK(txt.find("<element_pos>1200,0,123456 0.0001,10e-6,0.1 250e-9,1e15,16777216</element_pos>") != std::string::npos);
    CHECK(txt.find(">-180 -169.875 -160 -150 ") != std::string::npos);

    // A locale with a decimal comma (if one is installed) must not change a single byte
    const std::string old_locale = std::setlocale(LC_NUMERIC, nullptr);
    const char *comma_locale = nullptr;
    for (const char *l : {"de_DE.UTF-8", "de_DE.utf8", "de_DE", "fr_FR.UTF-8", "fr_FR.utf8", "ru_RU.UTF-8"})
        if (std::setlocale(LC_NUMERIC, l) != nullptr && std::string(std::localeconv()->decimal_point) == ",")
        {
            comma_locale = l;
            break;
        }
    if (comma_locale != nullptr)
    {
        std::remove(fn_loc.c_str());
        quadriga_lib::qdant_write(fn_loc, a);
        std::setlocale(LC_NUMERIC, old_locale.c_str());
        INFO("locale " << comma_locale);
        CHECK(read_text(fn_loc) == txt);
        std::remove(fn_loc.c_str());
    }
    else
    {
        std::setlocale(LC_NUMERIC, old_locale.c_str());
        std::remove(fn.c_str()); // SKIP leaves the test case at once
        SKIP("No locale with a decimal comma installed; the locale part was skipped.");
    }
    std::remove(fn.c_str());
}

// A float is read directly from its text, not through a double: 7.038531e-26 (the shortest text of the float 0x15ae43fd)
// rounds twice through a double and gives the neighbouring float
TEST_CASE("Arrayant writing to QDANT file - Float values read back without double rounding")
{
    const std::string fn = "test_qdant_float_text.qdant";
    std::remove(fn.c_str());
    const std::uint32_t u = 0x15ae43fdU;
    float x;
    std::memcpy(&x, &u, sizeof(x));
    auto a = quadriga_lib::generate_antenna<float>("omni", 30.0);
    a.element_pos = arma::fmat({x, -x, 1.0f}).t();
    quadriga_lib::qdant_write(fn, a);
    const auto b = quadriga_lib::qdant_read<float>(fn, {1})[0];
    std::remove(fn.c_str());
    std::uint32_t v0, v1;
    std::memcpy(&v0, &b.element_pos(0, 0), sizeof(v0));
    std::memcpy(&v1, &b.element_pos(1, 0), sizeof(v1));
    CHECK(v0 == u);
    CHECK(v1 == (u | 0x80000000U));
}

// A value beyond the range of a float is an error that names it, before the file is written
TEST_CASE("Arrayant writing to QDANT file - A value beyond single precision is an error")
{
    const std::string fn = "test_qdant_range.qdant";
    std::remove(fn.c_str());
    auto a = quadriga_lib::generate_antenna<double>("omni", 30.0);
    a.element_pos = arma::mat({1e39, 0.0, 0.0}).t();
    CHECK_THROWS_WITH(quadriga_lib::qdant_write(fn, a), Catch::Matchers::ContainsSubstring("Input 'element_pos' has a value (1e39)"));
    a.element_pos.zeros(), a.center_freq = 1e-50;
    CHECK_THROWS_WITH(quadriga_lib::qdant_write(fn, a), Catch::Matchers::ContainsSubstring("Input 'center_freq' has a value (1e-50)"));
    CHECK(!std::filesystem::exists(fn));
}

// Documented behaviour: a write without a layout replaces the layout in the file by all IDs in file order
TEST_CASE("Arrayant writing to QDANT file - A write without layout resets the layout")
{
    const std::string fn = "test_qdant_layout_reset.qdant";
    std::remove(fn.c_str());

    auto a = quadriga_lib::generate_antenna<double>("omni", 30.0);
    quadriga_lib::qdant_write(fn, a, 1), quadriga_lib::qdant_write(fn, a, 2), quadriga_lib::qdant_write(fn, a, 3);
    arma::u32_mat L = {{1, 2}, {3, 3}};
    quadriga_lib::qdant_write(fn, a, 3, L);

    arma::u32_mat L1;
    quadriga_lib::qdant_read<double>(fn, {1}, &L1);
    REQUIRE(arma::size(L1) == arma::size(L));
    CHECK(arma::all(arma::vectorise(L1 == L)));

    // Append without layout
    CHECK(quadriga_lib::qdant_write(fn, a) == 4);
    quadriga_lib::qdant_read<double>(fn, {1}, &L1);
    arma::u32_mat L_reset = {{1, 2, 3, 4}};
    REQUIRE(arma::size(L1) == arma::size(L_reset));
    CHECK(arma::all(arma::vectorise(L1 == L_reset)));

    // Overwriting an entry without layout also resets a custom layout
    quadriga_lib::qdant_write(fn, a, 4, L);
    quadriga_lib::qdant_write(fn, a, 2);
    quadriga_lib::qdant_read<double>(fn, {1}, &L1);
    REQUIRE(arma::size(L1) == arma::size(L_reset));
    CHECK(arma::all(arma::vectorise(L1 == L_reset)));

    std::remove(fn.c_str());
}

TEST_CASE("Arrayant writing to QDANT file - append to a file with a namespace prefix")
{
    // A file whose root declares a prefix (xmlns:xx) has prefixed node names; an appended or overwritten entry must
    // use the same prefix, or it cannot be read back
    const std::string fn = "test_qdant_prefix.qdant";
    std::remove(fn.c_str());
    {
        std::ofstream f(fn);
        f << "<?xml version=\"1.0\" encoding=\"UTF-8\"?><qdant xmlns:xx=\"http://www.quadriga-channel-model.de\">\n"
          << "<xx:arrayant id=\"1\">\n<xx:name>first</xx:name>\n"
          << "<xx:ElevationGrid>-90 0 90</xx:ElevationGrid>\n<xx:AzimuthGrid>-180 0 90</xx:AzimuthGrid>\n"
          << "<xx:EthetaMag>0 0 0 0 0 0 0 0 0</xx:EthetaMag>\n</xx:arrayant></qdant>\n";
    }

    auto ant = quadriga_lib::generate_antenna<double>("xpol", 10.0);
    ant.name = "second";
    unsigned id = quadriga_lib::qdant_write(fn, ant); // appended with ID 2
    CHECK(id == 2);

    auto first = quadriga_lib::qdant_read<double>(fn, {1})[0];
    CHECK(first.name == "first");
    auto second = quadriga_lib::qdant_read<double>(fn, {2})[0];
    CHECK(second.name == "second");
    CHECK(second.e_theta.n_slices == 2);
    CHECK(arma::approx_equal(second.e_theta, ant.e_theta, "absdiff", 1e-6));
    CHECK(arma::approx_equal(second.e_phi, ant.e_phi, "absdiff", 1e-6));
    CHECK(arma::approx_equal(second.azimuth_grid, ant.azimuth_grid, "absdiff", 1e-6));

    // Overwrite entry 1 in place
    ant.name = "replaced";
    CHECK(quadriga_lib::qdant_write(fn, ant, 1) == 1);
    CHECK(quadriga_lib::qdant_read<double>(fn, {1})[0].name == "replaced");
    CHECK(quadriga_lib::qdant_read<double>(fn, {2})[0].name == "second");

    // Every node in the file carries the prefix
    std::ifstream f(fn);
    std::string txt((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    CHECK(txt.find("<name>") == std::string::npos);
    CHECK(txt.find("<arrayant") == std::string::npos);
    CHECK(txt.find("<e_theta_mag") == std::string::npos);
    std::remove(fn.c_str());
}

// IDs are unsigned 32-bit numbers in the file: every value up to 4294967295 is written and read back, and an append
// that would need a larger ID is an error
TEST_CASE("Arrayant writing to QDANT file - IDs up to 4294967295")
{
    const std::string fn = "test_qdant_large_id.qdant";
    std::remove(fn.c_str());
    auto ant = quadriga_lib::generate_antenna<double>("omni", 30.0);

    // An ID above 2^31 - 1 into a new file
    ant.name = "big";
    CHECK(quadriga_lib::qdant_write(fn, ant, 3000000000u) == 3000000000u);
    CHECK(quadriga_lib::qdant_read<double>(fn, {3000000000u})[0].name == "big");
    std::remove(fn.c_str());

    // 2^31 - 1, then appends: the next IDs are 2^31 and 2^31 + 1, and the file stays readable and writable
    CHECK(quadriga_lib::qdant_write(fn, ant, 2147483647u) == 2147483647u);
    CHECK(quadriga_lib::qdant_write(fn, ant) == 2147483648u);
    arma::u32_mat L;
    CHECK(quadriga_lib::qdant_read<double>(fn, {}, &L).size() == 2);
    arma::u32_mat L_ref = {{2147483647u, 2147483648u}};
    REQUIRE(arma::size(L) == arma::size(L_ref));
    CHECK(arma::all(arma::vectorise(L == L_ref)));
    CHECK(quadriga_lib::qdant_write(fn, ant) == 2147483649u);
    CHECK(quadriga_lib::qdant_read<double>(fn).size() == 3);

    // An append reaches the largest ID, which can be replaced, but no ID follows it; the failed append changes nothing
    CHECK(quadriga_lib::qdant_write(fn, ant, 4294967294u) == 4294967294u);
    ant.name = "last";
    CHECK(quadriga_lib::qdant_write(fn, ant) == 4294967295u);
    CHECK(quadriga_lib::qdant_read<double>(fn, {4294967295u})[0].name == "last");
    auto file_text = [&]()
    {
        std::ifstream f(fn);
        return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    };
    const std::string before = file_text();
    CHECK_THROWS_AS(quadriga_lib::qdant_write(fn, ant), std::runtime_error);
    CHECK(file_text() == before);
    ant.name = "replaced";
    CHECK(quadriga_lib::qdant_write(fn, ant, 4294967295u) == 4294967295u);
    CHECK(quadriga_lib::qdant_read<double>(fn, {4294967295u})[0].name == "replaced");
    CHECK(quadriga_lib::qdant_read<double>(fn).size() == 5);
    std::remove(fn.c_str());
}

// The reader takes a first entry without "id" attribute as ID 1; writing ID 1 replaces that entry
TEST_CASE("Arrayant writing to QDANT file - ID 1 replaces a first entry without ID")
{
    const std::string fn = "test_qdant_no_id.qdant";
    {
        std::ofstream f(fn);
        f << "<qdant>\n<arrayant>\n<name>old</name>\n<elevation_grid>-90 0 90</elevation_grid>\n"
          << "<azimuth_grid>-180 0 180</azimuth_grid>\n<e_theta_mag>0 0 0 0 0 0 0 0 0</e_theta_mag>\n</arrayant>\n</qdant>\n";
    }
    auto ant = quadriga_lib::generate_antenna<double>("omni", 90.0);
    ant.name = "new";
    CHECK(quadriga_lib::qdant_write(fn, ant, 1) == 1);

    arma::u32_mat L;
    auto all = quadriga_lib::qdant_read<double>(fn, {}, &L);
    REQUIRE(all.size() == 1);
    CHECK(all[0].name == "new");
    CHECK(L.n_elem == 1);
    CHECK(L(0) == 1);

    // The replaced entry keeps its place without ID; an append after it gets ID 2
    CHECK(quadriga_lib::qdant_write(fn, ant) == 2);
    CHECK(quadriga_lib::qdant_read<double>(fn).size() == 2);
    {
        std::ifstream f(fn);
        std::string txt((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        CHECK(txt.find("<arrayant>") != std::string::npos);
        CHECK(txt.find("id=\"1\"") == std::string::npos);
    }

    // A first entry with its own ID is not ID 1: writing ID 1 appends
    {
        std::ofstream f(fn);
        f << "<qdant>\n<arrayant id=\"5\">\n<name>old</name>\n<elevation_grid>-90 0 90</elevation_grid>\n"
          << "<azimuth_grid>-180 0 180</azimuth_grid>\n<e_theta_mag>0 0 0 0 0 0 0 0 0</e_theta_mag>\n</arrayant>\n</qdant>\n";
    }
    CHECK(quadriga_lib::qdant_write(fn, ant, 1) == 1);
    CHECK(quadriga_lib::qdant_read<double>(fn, {5})[0].name == "old");
    CHECK(quadriga_lib::qdant_read<double>(fn).size() == 2);
    std::remove(fn.c_str());
}

TEST_CASE("Arrayant writing to QDANT file - Field values with power above the double range")
{
    // |E|^2 overflows double for amplitudes above about 1e154; the written dB values must stay finite
    const std::string fn = "test_qdant_large.qdant";
    std::remove(fn.c_str());
    auto a = quadriga_lib::generate_antenna<double>("custom", 30.0, NAN, {90.0, 90.0});
    a.e_theta *= 1.0e160;
    a.e_phi = a.e_theta * std::complex<double>(0.0, 0.5);
    quadriga_lib::qdant_write(fn, a, 1);
    auto b = quadriga_lib::qdant_read<double>(fn, {1})[0];
    std::remove(fn.c_str());
    REQUIRE(b.e_theta.is_finite());
    CHECK(arma::approx_equal(b.e_theta * 1.0e-160, a.e_theta * 1.0e-160, "absdiff", 1.0e-6));
    CHECK(arma::approx_equal(b.e_phi * 1.0e-160, a.e_phi * 1.0e-160, "absdiff", 1.0e-6));
}

// ---------------------------------------------------------------------------------------------------------------------
// Tests of quadriga_lib::qdant_write and qdant_read of all entries: round trips of multi-frequency speaker
// models and other arrayants, the layout output, overwriting, agreement with qdant_read per entry, and errors.
// QDANT is XML text, so values round-trip only to the printed precision (tolerances tol_d and tol_f).

// QDANT is XML text, so roundtrip precision is limited by text formatting.
// Use a tolerance that accounts for this.
static const double tol_d = 1.0e-5;
static const float tol_f = 1.0e-4f;

TEST_CASE("QDANT vector - Write/Read roundtrip with speaker model")
{
    std::string fn = "test_speaker_roundtrip.qdant";

    // Generate a small speaker model: 5 frequencies, coarse grid
    arma::vec freqs = {100.0, 500.0, 1000.0, 5000.0, 10000.0};
    auto spk = quadriga_lib::generate_speaker<double>("piston", 0.05, 80.0, 12000.0,
                                                       12.0, 12.0, 85.0, "hemisphere",
                                                       0.0, 0.0, 0.0, 0.15, 0.25, freqs, 10.0);
    REQUIRE(spk.size() == 5);

    REQUIRE_NOTHROW(quadriga_lib::qdant_write(fn, spk));
    CHECK(std::filesystem::exists(fn));

    arma::u32_mat layout;
    auto spk_read = quadriga_lib::qdant_read<double>(fn, {}, &layout);

    REQUIRE(spk_read.size() == spk.size());

    // Layout should be [n_freq, 1] with entries 1...n_freq
    REQUIRE(layout.n_rows == 5);
    REQUIRE(layout.n_cols == 1);
    for (arma::uword i = 0; i < 5; ++i)
        CHECK(layout(i, 0) == (unsigned)(i + 1));

    for (size_t i = 0; i < spk.size(); ++i)
    {
        INFO("Frequency index: " << i);

        // Grid sizes must match exactly
        CHECK(spk_read[i].n_azimuth() == spk[i].n_azimuth());
        CHECK(spk_read[i].n_elevation() == spk[i].n_elevation());
        CHECK(spk_read[i].n_elements() == spk[i].n_elements());
        CHECK(spk_read[i].n_ports() == spk[i].n_ports());

        CHECK(std::abs(spk_read[i].center_freq - spk[i].center_freq) < tol_d);

        CHECK(spk_read[i].name == spk[i].name);

        CHECK(arma::approx_equal(spk_read[i].e_theta, spk[i].e_theta, "absdiff", tol_d));
        CHECK(arma::approx_equal(spk_read[i].e_phi, spk[i].e_phi, "absdiff", tol_d));

        CHECK(arma::approx_equal(spk_read[i].azimuth_grid, spk[i].azimuth_grid, "absdiff", tol_d));
        CHECK(arma::approx_equal(spk_read[i].elevation_grid, spk[i].elevation_grid, "absdiff", tol_d));

        CHECK(arma::approx_equal(spk_read[i].element_pos, spk[i].element_pos, "absdiff", tol_d));

        CHECK(arma::approx_equal(spk_read[i].port_weights, spk[i].port_weights, "absdiff", tol_d));
    }

    std::filesystem::remove(fn);
}

TEST_CASE("QDANT vector - Single entry roundtrip")
{
    std::string fn = "test_speaker_single.qdant";

    arma::vec freqs = {1000.0};
    auto spk = quadriga_lib::generate_speaker<double>("omni", 0.05, 80.0, 12000.0,
                                                       12.0, 12.0, 85.0, "monopole",
                                                       0.0, 0.0, 0.0, 0.15, 0.25, freqs, 10.0);
    REQUIRE(spk.size() == 1);

    quadriga_lib::qdant_write(fn, spk);

    arma::u32_mat layout;
    auto spk_read = quadriga_lib::qdant_read<double>(fn, {}, &layout);

    REQUIRE(spk_read.size() == 1);
    REQUIRE(layout.n_rows == 1);
    REQUIRE(layout.n_cols == 1);
    CHECK(layout(0, 0) == 1);

    CHECK(std::abs(spk_read[0].center_freq - 1000.0) < tol_d);
    CHECK(arma::approx_equal(spk_read[0].e_theta, spk[0].e_theta, "absdiff", tol_d));

    std::filesystem::remove(fn);
}

TEST_CASE("QDANT vector - Float template roundtrip")
{
    std::string fn = "test_speaker_float.qdant";

    arma::fvec freqs = {200.0f, 2000.0f};
    auto spk = quadriga_lib::generate_speaker<float>("horn", 0.05f, 80.0f, 12000.0f,
                                                      12.0f, 12.0f, 85.0f, "monopole",
                                                      0.0f, 0.0f, 0.0f, 0.15f, 0.25f, freqs, 10.0f);
    REQUIRE(spk.size() == 2);

    quadriga_lib::qdant_write(fn, spk);
    auto spk_read = quadriga_lib::qdant_read<float>(fn);

    REQUIRE(spk_read.size() == 2);

    for (size_t i = 0; i < spk.size(); ++i)
    {
        CHECK(std::abs(spk_read[i].center_freq - spk[i].center_freq) < tol_f);
        CHECK(arma::approx_equal(spk_read[i].e_theta, spk[i].e_theta, "absdiff", tol_f));
    }

    std::filesystem::remove(fn);
}

TEST_CASE("QDANT vector - an existing file is not overwritten")
{
    std::string fn = "test_speaker_overwrite.qdant";

    // Write a 3-entry file
    arma::vec freqs3 = {100.0, 500.0, 1000.0};
    auto spk3 = quadriga_lib::generate_speaker<double>("omni", 0.05, 80.0, 12000.0,
                                                        12.0, 12.0, 85.0, "monopole",
                                                        0.0, 0.0, 0.0, 0.15, 0.25, freqs3, 10.0);
    quadriga_lib::qdant_write(fn, spk3);

    auto read3 = quadriga_lib::qdant_read<double>(fn);
    REQUIRE(read3.size() == 3);

    // Writing a 2-entry vector to the existing file throws and leaves the file unchanged
    arma::vec freqs2 = {2000.0, 8000.0};
    auto spk2 = quadriga_lib::generate_speaker<double>("omni", 0.05, 80.0, 12000.0,
                                                        12.0, 12.0, 85.0, "monopole",
                                                        0.0, 0.0, 0.0, 0.15, 0.25, freqs2, 10.0);
    CHECK_THROWS_AS(quadriga_lib::qdant_write(fn, spk2), std::runtime_error);

    auto read2 = quadriga_lib::qdant_read<double>(fn);
    REQUIRE(read2.size() == 3);
    CHECK(std::abs(read2[0].center_freq - 100.0) < tol_d);
    CHECK(std::abs(read2[2].center_freq - 1000.0) < tol_d);

    std::filesystem::remove(fn);
}

TEST_CASE("QDANT vector - All driver/radiation types survive roundtrip")
{
    std::string fn = "test_speaker_all_types.qdant";

    std::vector<std::string> drivers = {"piston", "horn", "omni"};
    std::vector<std::string> radiations = {"monopole", "hemisphere", "dipole", "cardioid"};
    arma::vec freqs = {500.0, 2000.0};

    for (const auto &drv : drivers)
    {
        for (const auto &rad : radiations)
        {
            INFO("driver=" << drv << " radiation=" << rad);

            auto spk = quadriga_lib::generate_speaker<double>(drv, 0.05, 80.0, 12000.0,
                                                               12.0, 12.0, 85.0, rad,
                                                               0.0, 0.0, 0.0, 0.15, 0.25, freqs, 10.0);

            quadriga_lib::qdant_write(fn, spk);
            auto spk_read = quadriga_lib::qdant_read<double>(fn);

            REQUIRE(spk_read.size() == spk.size());

            for (size_t i = 0; i < spk.size(); ++i)
            {
                CHECK(arma::approx_equal(spk_read[i].e_theta, spk[i].e_theta, "absdiff", tol_d));
            }

            std::filesystem::remove(fn);
        }
    }
}

TEST_CASE("QDANT vector - Roundtrip preserves frequency ordering")
{
    std::string fn = "test_speaker_ordering.qdant";

    // Non-uniform frequency spacing
    arma::vec freqs = {63.0, 250.0, 1000.0, 4000.0, 16000.0};
    auto spk = quadriga_lib::generate_speaker<double>("piston", 0.05, 30.0, 20000.0,
                                                       12.0, 12.0, 85.0, "hemisphere",
                                                       0.0, 0.0, 0.0, 0.15, 0.25, freqs, 10.0);

    quadriga_lib::qdant_write(fn, spk);
    auto spk_read = quadriga_lib::qdant_read<double>(fn);

    REQUIRE(spk_read.size() == 5);

    // Frequencies should come back in the same order
    for (size_t i = 0; i < 5; ++i)
        CHECK(std::abs(spk_read[i].center_freq - freqs[i]) < tol_d);

    std::filesystem::remove(fn);
}

TEST_CASE("QDANT vector - Read of single IDs matches the read of all entries")
{
    std::string fn = "test_speaker_compat.qdant";

    arma::vec freqs = {100.0, 1000.0, 10000.0};
    auto spk = quadriga_lib::generate_speaker<double>("piston", 0.05, 80.0, 12000.0,
                                                       12.0, 12.0, 85.0, "hemisphere",
                                                       0.0, 0.0, 0.0, 0.15, 0.25, freqs, 10.0);

    quadriga_lib::qdant_write(fn, spk);

    // Read individual entries by ID
    for (size_t i = 0; i < spk.size(); ++i)
    {
        unsigned id = (unsigned)(i + 1);
        auto ant = quadriga_lib::qdant_read<double>(fn, {id})[0];

        CHECK(std::abs(ant.center_freq - spk[i].center_freq) < tol_d);
        CHECK(arma::approx_equal(ant.e_theta, spk[i].e_theta, "absdiff", tol_d));
        CHECK(ant.name == spk[i].name);
    }

    // Compare: the read of all entries should match the individual reads
    auto spk_multi = quadriga_lib::qdant_read<double>(fn);
    REQUIRE(spk_multi.size() == 3);

    for (size_t i = 0; i < 3; ++i)
    {
        auto ant_single = quadriga_lib::qdant_read<double>(fn, {i + 1})[0];
        CHECK(arma::approx_equal(spk_multi[i].e_theta, ant_single.e_theta, "absdiff", 1e-12));
        CHECK(std::abs(spk_multi[i].center_freq - ant_single.center_freq) < 1e-12);
    }

    std::filesystem::remove(fn);
}

TEST_CASE("QDANT vector - Write with auto-generated frequencies")
{
    std::string fn = "test_speaker_auto_freq.qdant";

    // Use default (auto third-octave) frequency generation
    auto spk = quadriga_lib::generate_speaker<double>("piston", 0.05, 200.0, 8000.0,
                                                       12.0, 12.0, 85.0, "hemisphere");
    CHECK(spk.size() > 5); // Should have many third-octave bands

    quadriga_lib::qdant_write(fn, spk);
    auto spk_read = quadriga_lib::qdant_read<double>(fn);

    REQUIRE(spk_read.size() == spk.size());

    // Spot-check first and last entries
    CHECK(std::abs(spk_read.front().center_freq - spk.front().center_freq) <= 1.2e-7 * spk.front().center_freq);
    CHECK(std::abs(spk_read.back().center_freq - spk.back().center_freq) <= 1.2e-7 * spk.back().center_freq);
    CHECK(arma::approx_equal(spk_read.front().e_theta, spk.front().e_theta, "absdiff", tol_d));
    CHECK(arma::approx_equal(spk_read.back().e_theta, spk.back().e_theta, "absdiff", tol_d));

    std::filesystem::remove(fn);
}

TEST_CASE("QDANT vector - Write empty vector throws")
{
    std::string fn = "test_speaker_empty.qdant";
    std::vector<quadriga_lib::arrayant<double>> empty_vec;

    REQUIRE_THROWS_AS(quadriga_lib::qdant_write(fn, empty_vec), std::invalid_argument);

    CHECK(!std::filesystem::exists(fn));
}

TEST_CASE("QDANT vector - Write empty filename throws")
{
    arma::vec freqs = {1000.0};
    auto spk = quadriga_lib::generate_speaker<double>("omni", 0.05, 80.0, 12000.0,
                                                       12.0, 12.0, 85.0, "monopole",
                                                       0.0, 0.0, 0.0, 0.15, 0.25, freqs, 10.0);

    REQUIRE_THROWS_AS(quadriga_lib::qdant_write("", spk), std::runtime_error);
}

TEST_CASE("QDANT vector - Read empty filename throws")
{
    REQUIRE_THROWS_AS(quadriga_lib::qdant_read<double>(""), std::runtime_error);
}

TEST_CASE("QDANT vector - Read non-existent file throws")
{
    REQUIRE_THROWS_AS(quadriga_lib::qdant_read<double>("does_not_exist_12345.qdant"), std::runtime_error);
}

TEST_CASE("QDANT vector - Read without layout pointer")
{
    std::string fn = "test_speaker_no_layout.qdant";

    arma::vec freqs = {500.0, 2000.0};
    auto spk = quadriga_lib::generate_speaker<double>("omni", 0.05, 80.0, 12000.0,
                                                       12.0, 12.0, 85.0, "monopole",
                                                       0.0, 0.0, 0.0, 0.15, 0.25, freqs, 10.0);

    quadriga_lib::qdant_write(fn, spk);

    // Read without requesting layout (nullptr default)
    auto spk_read = quadriga_lib::qdant_read<double>(fn);

    REQUIRE(spk_read.size() == 2);
    CHECK(std::abs(spk_read[0].center_freq - 500.0) < tol_d);
    CHECK(std::abs(spk_read[1].center_freq - 2000.0) < tol_d);

    std::filesystem::remove(fn);
}

TEST_CASE("QDANT vector - Non-speaker arrayant roundtrip")
{
    // Verify that write/read_multi works with any arrayant, not just speaker models
    std::string fn = "test_generic_multi.qdant";

    std::vector<quadriga_lib::arrayant<double>> vec;

    auto omni = quadriga_lib::generate_antenna<double>("omni", 10.0);
    omni.center_freq = 1000.0;
    vec.push_back(omni);

    auto dipole = quadriga_lib::generate_antenna<double>("dipole", 10.0);
    dipole.center_freq = 2000.0;
    vec.push_back(dipole);

    auto hw = quadriga_lib::generate_antenna<double>("half-wave-dipole", 10.0);
    hw.center_freq = 3000.0;
    vec.push_back(hw);

    quadriga_lib::qdant_write(fn, vec);
    auto vec_read = quadriga_lib::qdant_read<double>(fn);

    REQUIRE(vec_read.size() == 3);

    CHECK(vec_read[0].name == "iso");
    CHECK(vec_read[1].name == "dipole");
    CHECK(vec_read[2].name == "half-wave-dipole");

    CHECK(std::abs(vec_read[0].center_freq - 1000.0) < tol_d);
    CHECK(std::abs(vec_read[1].center_freq - 2000.0) < tol_d);
    CHECK(std::abs(vec_read[2].center_freq - 3000.0) < tol_d);

    CHECK(arma::approx_equal(vec_read[0].e_theta, omni.e_theta, "absdiff", tol_d));
    CHECK(arma::approx_equal(vec_read[1].e_theta, dipole.e_theta, "absdiff", tol_d));
    CHECK(arma::approx_equal(vec_read[2].e_theta, hw.e_theta, "absdiff", tol_d));

    std::filesystem::remove(fn);
}

TEST_CASE("QDANT vector - Large number of entries")
{
    std::string fn = "test_speaker_many.qdant";

    // Generate many frequency samples via auto third-octave over a wide range
    auto spk = quadriga_lib::generate_speaker<double>("omni", 0.05, 30.0, 16000.0,
                                                       12.0, 12.0, 85.0, "monopole",
                                                       0.0, 0.0, 0.0, 0.15, 0.25, {}, 10.0);

    CHECK(spk.size() >= 20); // Expect ~28 third-octave bands

    quadriga_lib::qdant_write(fn, spk);

    arma::u32_mat layout;
    auto spk_read = quadriga_lib::qdant_read<double>(fn, {}, &layout);

    REQUIRE(spk_read.size() == spk.size());
    REQUIRE(layout.n_rows == (arma::uword)spk.size());
    REQUIRE(layout.n_cols == 1);

    for (arma::uword i = 0; i < layout.n_rows; ++i)
        CHECK(layout(i, 0) == (unsigned)(i + 1));

    // Spot-check middle entry
    size_t mid = spk.size() / 2;
    CHECK(std::abs(spk_read[mid].center_freq - spk[mid].center_freq) <= 1.2e-7 * spk[mid].center_freq);
    CHECK(arma::approx_equal(spk_read[mid].e_theta, spk[mid].e_theta, "absdiff", tol_d));

    std::filesystem::remove(fn);
}

TEST_CASE("QDANT vector - Invalid entry keeps existing file")
{
    // Validation must happen before an existing file is removed
    std::string fn = "test_qdant_multi_invalid_keep.qdant";
    auto a = quadriga_lib::generate_antenna<double>("omni", 10.0);
    quadriga_lib::qdant_write(fn, a);
    REQUIRE(std::filesystem::exists(fn));
    auto size_before = std::filesystem::file_size(fn);

    std::vector<quadriga_lib::arrayant<double>> vec(2, a);
    vec[1].e_theta.reset(); // invalid entry
    REQUIRE_THROWS_AS(quadriga_lib::qdant_write(fn, vec), std::invalid_argument);

    REQUIRE(std::filesystem::exists(fn));
    CHECK(std::filesystem::file_size(fn) == size_before);
    auto b = quadriga_lib::qdant_read<double>(fn, {1})[0];
    CHECK(arma::approx_equal(b.e_theta, a.e_theta, "absdiff", 1e-6));

    std::filesystem::remove(fn);
}

TEST_CASE("QDANT tags - Writer uses current names, earlier names stay readable")
{
    const std::string fn = "test_qdant_tag_names.qdant";
    std::remove(fn.c_str());
    auto ant = quadriga_lib::generate_antenna<double>("xpol", 30.0); // Non-default values in every tag
    ant.center_freq = 2.6e9;
    ant.element_pos = arma::mat({{0.0, 0.1}, {0.0, 0.0}, {0.0, 0.0}});
    ant.e_theta *= std::complex<double>(1.0, 0.5);
    ant.e_phi *= std::complex<double>(1.0, -0.5);
    ant.port_weights = arma::cx_mat(arma::mat({{0.5, 0.5}, {0.5, -0.5}}), arma::mat({{0.0, 0.5}, {0.5, 0.0}}));
    quadriga_lib::qdant_write(fn, ant);

    std::ifstream in(fn);
    std::stringstream buffer;
    buffer << in.rdbuf();
    in.close();
    const std::string text_new = buffer.str();

    const char *tags[][2] = {{"CenterFrequency", "center_freq"},
                             {"NoElements", "n_elements"},
                             {"ElementPosition", "element_pos"},
                             {"ElevationGrid", "elevation_grid"},
                             {"AzimuthGrid", "azimuth_grid"},
                             {"CouplingAbs", "port_weights_abs"},
                             {"CouplingPhase", "port_weights_phase"},
                             {"EthetaMag", "e_theta_mag"},
                             {"EthetaPhase", "e_theta_phase"},
                             {"EphiMag", "e_phi_mag"},
                             {"EphiPhase", "e_phi_phase"}};
    std::string text_old = text_new;
    for (const auto &tag : tags)
    {
        CHECK(text_new.find(std::string("<") + tag[1]) != std::string::npos);
        CHECK(text_new.find(std::string("<") + tag[0]) == std::string::npos);
        for (const std::string prefix : {"<", "</"})
        {
            const std::string from = prefix + tag[1], to = prefix + tag[0];
            for (size_t pos = text_old.find(from); pos != std::string::npos; pos = text_old.find(from, pos + to.size()))
                text_old.replace(pos, from.size(), to);
        }
    }
    const auto write_text = [&](const std::string &text)
    {
        std::ofstream out(fn, std::ios::trunc);
        out << text;
    };

    // The same values under the earlier names
    const auto a = quadriga_lib::qdant_read<double>(fn, {1})[0];
    write_text(text_old);
    const auto b = quadriga_lib::qdant_read<double>(fn, {1})[0];
    CHECK(a.center_freq == 2.6e9);
    CHECK(b.center_freq == 2.6e9);
    CHECK(arma::approx_equal(a.elevation_grid, b.elevation_grid, "absdiff", 0.0));
    CHECK(arma::approx_equal(a.azimuth_grid, b.azimuth_grid, "absdiff", 0.0));
    CHECK(arma::approx_equal(a.e_theta, b.e_theta, "absdiff", 0.0));
    CHECK(arma::approx_equal(a.e_phi, b.e_phi, "absdiff", 0.0));
    CHECK(arma::approx_equal(b.e_theta, ant.e_theta, "absdiff", 1e-6));
    CHECK(arma::approx_equal(b.e_phi, ant.e_phi, "absdiff", 1e-6));
    CHECK(arma::approx_equal(a.element_pos, b.element_pos, "absdiff", 0.0));
    CHECK(arma::approx_equal(b.element_pos, ant.element_pos, "absdiff", 1e-6));
    CHECK(arma::approx_equal(a.port_weights, b.port_weights, "absdiff", 0.0));
    CHECK(arma::approx_equal(a.port_weights, ant.port_weights, "absdiff", 1e-6));

    // Updating a file with earlier names keeps its other entries readable
    write_text(text_old);
    auto ant2 = ant;
    ant2.center_freq = 3.5e9;
    quadriga_lib::qdant_write(fn, ant2, 2);
    const auto c = quadriga_lib::qdant_read<double>(fn, {1, 2});
    REQUIRE(c.size() == 2);
    CHECK(c[0].center_freq == 2.6e9);
    CHECK(c[1].center_freq == 3.5e9);
    CHECK(arma::approx_equal(c[0].port_weights, a.port_weights, "absdiff", 0.0));

    // Both names of one tag in an entry are an error
    std::string text_both = text_new;
    text_both.insert(text_both.find("</arrayant>"), "<CenterFrequency>1e9</CenterFrequency>");
    write_text(text_both);
    CHECK_THROWS_WITH(quadriga_lib::qdant_read<double>(fn), Catch::Matchers::ContainsSubstring("both 'center_freq'"));
    std::remove(fn.c_str());
}
