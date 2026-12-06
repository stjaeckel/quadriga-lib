// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// The text file formats (QDANT, OBJ with its MTL and material CSV, Mitsuba XML, the OBJ files of export_pattern_obj and
// export_channel_obj) write
// and read numbers with '.' as decimal point, also when the program runs with a decimal-comma locale (C locale and
// global C++ locale).
// Oracle: the written values and number texts; a locale-dependent conversion writes "0,5" or reads "0.5" as 0.

#include <catch2/catch_test_macros.hpp>
#include "quadriga_lib.hpp"

#include <clocale>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <locale>
#include <sstream>
#include <string>

TEST_CASE("File formats - numbers do not depend on the locale")
{
    struct locale_guard // restores both locales, also when a check throws
    {
        std::string c_name = std::setlocale(LC_ALL, nullptr);
        std::locale cpp_locale;
        ~locale_guard()
        {
            std::setlocale(LC_ALL, c_name.c_str());
            std::locale::global(cpp_locale);
        }
    };
    auto text = [](const std::string &fn)
    {
        std::ifstream in(fn); // text mode: the "\r\n" line ends of text-mode writers on Windows read as "\n"
        std::stringstream ss;
        ss << in.rdbuf();
        return ss.str();
    };
    auto has = [](const std::string &txt, const std::string &part) { return txt.find(part) != std::string::npos; };

    // QDANT: element positions, a fractional frequency and a 2.5 degree grid
    auto ant = quadriga_lib::generate_antenna<double>("omni", 2.5);
    ant.element_pos = arma::mat({0.25, -0.5, 1.5}).t();
    ant.center_freq = 3500000000.25;

    // OBJ: 334 faces with 1002 vertices (face indices above 999), materials with a .mtl and a .csv
    const arma::uword n_face = 334;
    arma::mat vert_list(3 * n_face, 3);
    for (arma::uword i = 0; i < 3 * n_face; ++i)
        vert_list(i, 0) = 0.25 * (double)i - 100.5, vert_list(i, 1) = 1.25 + (double)(i % 3), vert_list(i, 2) = -2.5;
    arma::umat face_ind = arma::reshape(arma::regspace<arma::uvec>(0, 3 * n_face - 1), 3, n_face).t();
    arma::uvec mtl_ind(n_face, arma::fill::ones);
    arma::mat bsdf(1, 17, arma::fill::value(0.25));
    bsdf(0, 6) = 1.5; // index of refraction
    std::unordered_map<std::string, std::vector<double>> prop = {{"a", {1.5}}, {"att", {2.25}}};
    arma::fmat mesh_f = {{0.1f, 0.2f, 0.3f, 1.1f, 0.2f, 0.3f, 0.1f, 1.2f, 0.3f}};

    // Channel OBJ: LOS and a single-bounce path with fractional coordinates
    quadriga_lib::channel<double> chan;
    chan.center_freq = 1.0e9;
    chan.tx_pos = arma::mat({0.5, 0.0, 1.0}).t();
    chan.rx_pos = arma::mat({20.25, 0.0, 1.0}).t();
    chan.n_interact.push_back(arma::u32_vec({0, 1}));
    chan.interact_coord.push_back(arma::mat({10.5, 2.25, 1.0}).t());
    chan.coeff.push_back(arma::cx_cube(arma::cube(1, 1, 2, arma::fill::value(1.0e-3)), arma::cube(1, 1, 2, arma::fill::zeros)));
    chan.delay.push_back(arma::cube(1, 1, 2, arma::fill::value(1.0e-7)));

    std::string used, decimal_point, txt_qdant, txt_obj, txt_obj_f, txt_mtl, txt_csv, txt_xml, txt_pat, txt_pat_mtl;
    std::string txt_chan, txt_chan_mtl;
    arma::mat mesh_in, bsdf_in;
    arma::fmat mesh_in_f;
    std::unordered_map<std::string, std::vector<double>> prop_in;
    quadriga_lib::arrayant<double> ant_in;
    {
        locale_guard guard;
        for (const char *name : {"de_DE.UTF-8", "de_DE.utf8", "en_DK.UTF-8", "en_DK.utf8", "German_Germany.1252"})
        {
            try
            {
                std::locale loc(name);
                if (std::setlocale(LC_ALL, name) == nullptr)
                    continue;
                std::locale::global(loc);
                used = name, decimal_point = std::localeconv()->decimal_point;
                break;
            }
            catch (const std::runtime_error &)
            {
            }
        }
        if (!used.empty())
        {
            std::remove("test_locale.qdant");
            quadriga_lib::qdant_write("test_locale.qdant", ant);
            txt_qdant = text("test_locale.qdant");
            ant_in = quadriga_lib::qdant_read<double>("test_locale.qdant", {1})[0];

            quadriga_lib::obj_file_write<double>("test_locale.obj", arma::mat(), arma::uvec(), mtl_ind, {}, {"wall"},
                                                 nullptr, nullptr, vert_list, face_ind, bsdf, 0.001, arma::uvec(),
                                                 {"wall"}, prop);
            txt_obj = text("test_locale.obj"), txt_mtl = text("test_locale.mtl"), txt_csv = text("test_locale.csv");
            quadriga_lib::obj_file_read<double>("test_locale.obj", &mesh_in, nullptr, nullptr, nullptr, nullptr, nullptr,
                                                nullptr, &bsdf_in, "test_locale.csv", nullptr, nullptr, &prop_in);

            quadriga_lib::obj_file_write<float>("test_locale_f.obj", mesh_f);
            txt_obj_f = text("test_locale_f.obj");
            quadriga_lib::obj_file_read<float>("test_locale_f.obj", &mesh_in_f);

            quadriga_lib::mitsuba_xml_file_write<double>("test_locale.xml", vert_list, face_ind, arma::uvec(n_face, arma::fill::zeros),
                                                         mtl_ind, {"obj"}, {"mat"}, bsdf);
            txt_xml = text("test_locale.xml");

            quadriga_lib::export_pattern_obj("test_locale_pat.obj", ant);
            txt_pat = text("test_locale_pat.obj"), txt_pat_mtl = text("test_locale_pat.mtl");

            quadriga_lib::export_channel_obj("test_locale_chan.obj", chan, 0, 0.0, -100.0);
            txt_chan = text("test_locale_chan.obj"), txt_chan_mtl = text("test_locale_chan.mtl");
        }
    }
    for (const char *f : {"test_locale.qdant", "test_locale.obj", "test_locale.mtl", "test_locale.csv", "test_locale_f.obj", "test_locale.xml",
                          "test_locale_pat.obj", "test_locale_pat.mtl", "test_locale_chan.obj", "test_locale_chan.mtl"})
        std::remove(f);
    std::filesystem::remove_all("test_locale_meshes");
    if (used.empty())
        SKIP("no locale with a decimal comma is installed");
    INFO("locale " << used);
    REQUIRE(decimal_point == ","); // the test needs a locale with a decimal comma

    CHECK(has(txt_qdant, "<center_freq>3500000000.25</center_freq>"));
    CHECK(has(txt_qdant, "<element_pos>0.25,-0.5,1.5</element_pos>"));
    CHECK(has(txt_qdant, "-87.5 -85 -82.5"));
    CHECK(ant_in.center_freq == ant.center_freq);
    CHECK(arma::approx_equal(ant_in.element_pos, ant.element_pos, "absdiff", 0.0));
    CHECK(arma::approx_equal(ant_in.elevation_grid, ant.elevation_grid, "absdiff", 1e-9));
    CHECK(arma::approx_equal(ant_in.azimuth_grid, ant.azimuth_grid, "absdiff", 1e-9));

    CHECK(has(txt_obj, "\nv -100.5 1.25 -2.5\n"));
    CHECK(has(txt_obj, "\nf 1000 1001 1002\n"));
    CHECK(has(txt_mtl, "\nKd 0.25 0.25 0.25\n"));
    CHECK(has(txt_mtl, "\nNi 1.5\n"));
    CHECK(has(txt_csv, "\nwall,1.5,"));
    REQUIRE(mesh_in.n_rows == n_face);
    CHECK(mesh_in(n_face - 1, 0) == vert_list(3 * n_face - 3, 0));
    CHECK(mesh_in(0, 4) == 2.25);
    REQUIRE(bsdf_in.n_rows == 1);
    CHECK(bsdf_in(0, 0) == 0.25);
    CHECK(bsdf_in(0, 6) == 1.5);
    CHECK(prop_in.at("a").at(0) == 1.5);
    CHECK(prop_in.at("att").at(0) == 2.25);

    CHECK(has(txt_obj_f, "\nv 0.1 0.2 0.3\n")); // float data in the fewest digits that read back as the same float
    CHECK(arma::approx_equal(mesh_in_f, mesh_f, "absdiff", 0.0f));

    CHECK(has(txt_xml, "name=\"base_color\" value=\"0.25,0.25,0.25\""));
    CHECK(has(txt_xml, "name=\"roughness\" value=\"0.25\""));
    CHECK(has(txt_xml, "name=\"eta\" value=\"1.5\""));
    CHECK(has(txt_xml, "name=\"metallic\" value=\"0.25\""));
    CHECK(!has(txt_xml, "0,25"));

    auto line_of = [](const std::string &txt, const std::string &start) // first line that begins with 'start'
    {
        const size_t p = txt.find("\n" + start);
        return p == std::string::npos ? std::string() : txt.substr(p + 1, txt.find('\n', p + 1) - p - 1);
    };
    const std::string pat_v = line_of(txt_pat, "v "), pat_kd = line_of(txt_pat_mtl, "Kd ");
    INFO(pat_v << " / " << pat_kd);
    CHECK((!pat_v.empty() && pat_v.find(',') == std::string::npos && pat_v.find('.') != std::string::npos));
    CHECK((!pat_kd.empty() && pat_kd.find(',') == std::string::npos && pat_kd.find('.') != std::string::npos));

    const std::string chan_v = line_of(txt_chan, "v "), chan_kd = line_of(txt_chan_mtl, "Kd "), chan_c = line_of(txt_chan, "# 0000");
    INFO(chan_v << " / " << chan_kd << " / " << chan_c);
    CHECK((!chan_v.empty() && chan_v.find(',') == std::string::npos && chan_v.find('.') != std::string::npos));
    CHECK((!chan_c.empty() && chan_c.find(',') == std::string::npos && chan_c.find('.') != std::string::npos));
    CHECK((!chan_kd.empty() && chan_kd.find(',') == std::string::npos && chan_kd.find('.') != std::string::npos));
}
