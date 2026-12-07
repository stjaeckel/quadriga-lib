// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// obj_file_read on hand-written OBJ, MTL and CSV files (fixture: the 2x2x2 cube, 12 faces): geometry outputs with
// 0-based face and object indices, materials resolved against the built-in or a custom CSV table (csv_ind 1-based,
// 0 = no material; absent columns default to a = 1, fRef = 1, others 0), Blender name suffixes, strict mode, line
// endings, relative and invalid face indices, malformed vertex lines, and aliasing outputs.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "quadriga_tools.hpp"

#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <unordered_map>
#include <array>
#include <utility>
#include <cmath>
#include <cstdio>

static inline bool my_fancy_cube(std::string fn, std::string mtl_name = "", std::string mtl_name2 = "")
{
    std::ofstream file(fn);

    if (file.is_open())
    {
        file << "# A very nice, but useless comment ;-)\n";
        file << "o Cube\n";
        file << "v 1.0 1.0 1.0\n";
        file << "v 1.0 1.0 -1.0\n";
        file << "v 1.0 -1.0 1.0\n";
        file << "v 1.0 -1.0 -1.0\n";
        file << "v -1.0 1.0 1.0\n";
        file << "v -1.0 1.0 -1.0\n";
        file << "v -1.0 -1.0 1.0\n";
        file << "v -1.0 -1.0 -1.0\n";
        file << "s 0\n";
        if (!mtl_name.empty())
            file << "usemtl " << mtl_name << "\n";
        file << "f 5 3 1\n";
        file << "f 3 8 4\n";
        file << "f 7 6 8\n";
        file << "f 2 8 6\n";
        if (!mtl_name2.empty())
            file << "usemtl " << mtl_name2 << "\n";
        file << "f 1 4 2\n";
        file << "f 5 2 6\n";
        file << "f 5 7 3\n";
        file << "f 3 7 8\n";
        file << "f 7 5 6\n";
        file << "f 2 4 8\n";
        file << "f 1 3 4\n";
        file << "f 5 1 2\n";
        file.close();
        return true;
    }
    return false;
}

// Map helpers: csv_prop maps column name -> per-material value vector (length n_csv).

// Read the property value for material index iM from column 'key'.
// Returns the per-column default when the column is absent (mirrors consumer behavior).
static inline double prop_at(const std::unordered_map<std::string, std::vector<double>> &p,
                             const std::string &key, arma::uword iM, double def)
{
    auto it = p.find(key);
    if (it == p.end() || it->second.empty())
        return def;
    return it->second[iM];
}

// Check the standard EM columns for material index iM against an expected
// {a,b,c,d,att,attB,alpha,alphaB,fRef} row, applying the documented defaults
// (a=1, fRef=1, everything else 0) for any column not present in the map.
static inline bool em_row_matches(const std::unordered_map<std::string, std::vector<double>> &p,
                                  arma::uword iM, const std::array<double, 9> &e, double tol = 1e-14)
{
    const std::array<std::pair<const char *, double>, 9> cols = {{{"a", 1.0}, {"b", 0.0}, {"c", 0.0}, {"d", 0.0}, {"att", 0.0}, {"attB", 0.0}, {"alpha", 0.0}, {"alphaB", 0.0}, {"fRef", 1.0}}};
    for (size_t k = 0; k < 9; ++k)
        if (std::abs(prop_at(p, cols[k].first, iM, cols[k].second) - e[k]) > tol)
            return false;
    return true;
}

TEST_CASE("Test OBJ File Read - Simple test")
{
    REQUIRE(my_fancy_cube("cube.obj"));

    auto n_faces = quadriga_lib::obj_file_read<double>("cube.obj");
    CHECK(n_faces == 12ULL);

    arma::mat mesh, vert_list;
    arma::umat face_ind;
    arma::uvec obj_ind, mtl_ind, csv_ind;
    std::vector<std::string> obj_names, mtl_names, csv_names;
    std::unordered_map<std::string, std::vector<double>> csv_prop;

    // Read file (geometry + .mtl side + csv side from the default table)
    quadriga_lib::obj_file_read<double>("cube.obj", &mesh, &vert_list, &face_ind, &obj_ind, &obj_names,
                                        &mtl_ind, &mtl_names, nullptr,
                                        "", &csv_ind, &csv_names, &csv_prop);

    arma::mat vert_list_correct = {
        {1.0, 1.0, 1.0},
        {1.0, 1.0, -1.0},
        {1.0, -1.0, 1.0},
        {1.0, -1.0, -1.0},
        {-1.0, 1.0, 1.0},
        {-1.0, 1.0, -1.0},
        {-1.0, -1.0, 1.0},
        {-1.0, -1.0, -1.0}};

    arma::umat face_ind_correct = {
        {5, 3, 1},
        {3, 8, 4},
        {7, 6, 8},
        {2, 8, 6},
        {1, 4, 2},
        {5, 2, 6},
        {5, 7, 3},
        {3, 7, 8},
        {7, 5, 6},
        {2, 4, 8},
        {1, 3, 4},
        {5, 1, 2}};

    face_ind_correct -= 1;
    auto face_ind_correct_u32 = arma::conv_to<arma::umat>::from(face_ind_correct);

    arma::mat mesh_correct = arma::join_rows(
        vert_list_correct.rows(face_ind_correct.col(0)),
        vert_list_correct.rows(face_ind_correct.col(1)),
        vert_list_correct.rows(face_ind_correct.col(2)));

    CHECK(mesh.n_rows == 12);
    CHECK(mesh.n_cols == 9);

    CHECK(vert_list.n_rows == 8);
    CHECK(vert_list.n_cols == 3);

    CHECK(face_ind.n_rows == 12);
    CHECK(face_ind.n_cols == 3);

    CHECK(obj_ind.n_rows == 12);
    CHECK(mtl_ind.n_rows == 12);
    CHECK(csv_ind.n_rows == 12);

    CHECK(obj_names.size() == 1);

    // No usemtl in the file -> .mtl side empty (no material assigned), csv side is the full default table
    CHECK(mtl_names.size() == 0);

    CHECK(csv_names.size() > 1);     // full default table returned
    CHECK(csv_names[0] == "vacuum"); // vacuum is the first table entry
    CHECK(csv_prop.count("a") == 1); // table has at least the 'a' column

    CHECK(arma::approx_equal(vert_list, vert_list_correct, "absdiff", 1e-14));
    CHECK(arma::approx_equal(face_ind, face_ind_correct_u32, "absdiff", 1e-14));
    CHECK(arma::approx_equal(mesh, mesh_correct, "absdiff", 1e-14));

    // No materials referenced -> all faces are index 0 (no material)
    CHECK(arma::all(obj_ind == 0U)); // single object, 0-based
    CHECK(arma::all(mtl_ind == 0U));
    CHECK(arma::all(csv_ind == 0U));
    CHECK(obj_names[0] == "Cube");

    // Vacuum at csv row 0 is transparent
    CHECK(em_row_matches(csv_prop, 0, {1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0}));

    std::remove("cube.obj");
}

TEST_CASE("Test OBJ File Read - Default-table materials")
{
    arma::uvec csv_ind;
    std::vector<std::string> mtl_names, csv_names;
    std::unordered_map<std::string, std::vector<double>> csv_prop;

    // Single material from the built-in table
    REQUIRE(my_fancy_cube("cube.obj", "air"));
    quadriga_lib::obj_file_read<double>("cube.obj", nullptr, nullptr, nullptr, nullptr, nullptr,
                                        nullptr, &mtl_names, nullptr,
                                        "", &csv_ind, &csv_names, &csv_prop);

    // .mtl side records the raw usemtl name
    CHECK(mtl_names.size() == 1);
    CHECK(mtl_names[0] == "air");
    // csv side resolves every face to the 'air' row of the table
    CHECK(em_row_matches(csv_prop, csv_ind(0) - 1, {1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0}));
    CHECK(arma::all(csv_ind == csv_ind(0)));

    // Two distinct materials, first four faces vs. the rest
    REQUIRE(my_fancy_cube("cube.obj", "itu_concrete", "itu_wood"));
    quadriga_lib::obj_file_read<double>("cube.obj", nullptr, nullptr, nullptr, nullptr, nullptr,
                                        nullptr, &mtl_names, nullptr,
                                        "", &csv_ind, &csv_names, &csv_prop);

    CHECK(mtl_names.size() == 2);
    CHECK(mtl_names[0] == "itu_concrete");
    CHECK(mtl_names[1] == "itu_wood");

    CHECK(em_row_matches(csv_prop, csv_ind(0) - 1, {5.24, 0.0, 0.0462, 0.7822, 0.0, 0.0, 0.0, 0.0, 1.0}));
    CHECK(em_row_matches(csv_prop, csv_ind(4) - 1, {1.99, 0.0, 0.0047, 1.0718, 0.0, 0.0, 0.0, 0.0, 1.0}));
    CHECK(csv_ind(0) != csv_ind(4)); // different table rows

    // Blender duplicate suffix ".NNN" is stripped for the csv lookup,
    // but the raw name is preserved in mtl_names (for the .mtl/bsdf match)
    REQUIRE(my_fancy_cube("cube.obj", "itu_brick.001", "itu_metal.shiny.001"));
    quadriga_lib::obj_file_read<double>("cube.obj", nullptr, nullptr, nullptr, nullptr, nullptr,
                                        nullptr, &mtl_names, nullptr,
                                        "", &csv_ind, &csv_names, &csv_prop);

    CHECK(mtl_names[0] == "itu_brick.001");
    CHECK(mtl_names[1] == "itu_metal.shiny.001"); // everything after the first dot is stripped

    CHECK(em_row_matches(csv_prop, csv_ind(0) - 1, {3.91, 0.0, 0.0238, 0.16, 0.0, 0.0, 0.0, 0.0, 1.0}));
    CHECK(em_row_matches(csv_prop, csv_ind(4) - 1, {1.0, 0.0, 1.0e7, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0}));

    std::remove("cube.obj");
}

TEST_CASE("Test OBJ File Read - Unknown materials and strict flag")
{
    arma::uvec csv_ind;
    std::vector<std::string> mtl_names, csv_names;
    std::unordered_map<std::string, std::vector<double>> csv_prop;

    // Material not in the table, non-strict -> index 0 (no material)
    REQUIRE(my_fancy_cube("cube.obj", "not_a_real_material"));
    quadriga_lib::obj_file_read<double>("cube.obj", nullptr, nullptr, nullptr, nullptr, nullptr,
                                        nullptr, &mtl_names, nullptr,
                                        "", &csv_ind, &csv_names, &csv_prop, {});

    CHECK(mtl_names[0] == "not_a_real_material"); // raw name still recorded on the .mtl side
    CHECK(csv_ind(0) == 0U);                      // unmatched, non-strict -> 0 (no material)

    // Same scene, strict -> throws because the material is absent from the table
    REQUIRE(my_fancy_cube("cube.obj", "not_a_real_material"));
    CHECK_THROWS_AS(quadriga_lib::obj_file_read<double>("cube.obj", nullptr, nullptr, nullptr, nullptr, nullptr,
                                                        nullptr, &mtl_names, nullptr,
                                                        "", &csv_ind, &csv_names, &csv_prop, "strictmtl"),
                    std::runtime_error);
    CHECK_THROWS_WITH(quadriga_lib::obj_file_read<double>("cube.obj", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                                          nullptr, nullptr, "", nullptr, nullptr, nullptr, "bogus"),
                      "Input 'flags' has the unknown flag 'bogus'; allowed: 'strictmtl'.");

    std::remove("cube.obj");
}

TEST_CASE("Test OBJ File Read - Table-only (empty fn_obj)")
{
    arma::uvec csv_ind;
    std::vector<std::string> csv_names;
    std::unordered_map<std::string, std::vector<double>> csv_prop;

    // Empty fn_obj + empty fn_csv -> full built-in default table, no geometry
    arma::uword n = quadriga_lib::obj_file_read<double>("", nullptr, nullptr, nullptr, nullptr, nullptr,
                                                        nullptr, nullptr, nullptr,
                                                        "", &csv_ind, &csv_names, &csv_prop);
    CHECK(n == 0ULL);
    CHECK(csv_ind.is_empty());   // no faces
    CHECK(csv_names.size() > 1); // full table
    CHECK(csv_names[0] == "vacuum");
    CHECK(em_row_matches(csv_prop, 0, {1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0}));

    // Every present column has the same length as csv_names
    for (const auto &kv : csv_prop)
        CHECK(kv.second.size() == csv_names.size());
}

// The built-in table and the shipped file data/materials_rf.csv list the same materials in the same order with the
// same values, so that a material index means the same with and without the file
TEST_CASE("Test OBJ File Read - Built-in table equals data/materials_rf.csv")
{
    std::vector<std::string> names_builtin, names_file;
    std::unordered_map<std::string, std::vector<double>> prop_builtin, prop_file;
    quadriga_lib::obj_file_read<double>("", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                        "", nullptr, &names_builtin, &prop_builtin);
    quadriga_lib::obj_file_read<double>("", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                        "data/materials_rf.csv", nullptr, &names_file, &prop_file);
    CHECK(names_builtin == names_file);
    REQUIRE(prop_builtin.size() == prop_file.size());
    for (const auto &kv : prop_builtin)
    {
        REQUIRE(prop_file.count(kv.first) == 1);
        const auto &v = prop_file.at(kv.first);
        REQUIRE(v.size() == kv.second.size());
        for (size_t i = 0; i < v.size(); ++i)
            CHECK(std::abs(v[i] - kv.second[i]) <= 1e-12 * std::max(1.0, std::abs(v[i])));
    }
}

TEST_CASE("Test OBJ File Read - Custom material CSV")
{
    arma::uvec csv_ind;
    std::vector<std::string> mtl_names, csv_names;
    std::unordered_map<std::string, std::vector<double>> csv_prop;

    // Basic custom materials
    {
        std::ofstream csv_file("custom_materials.csv");
        REQUIRE(csv_file.is_open());

        csv_file << "name,a,b,c,d,att\n";
        csv_file << "air,1.0,0.0,0.0,0.0,0.0\n"; // air at table row 0
        csv_file << "custom_material_1,2.5,0.0,0.001,0.5,5.0\n";
        csv_file << "custom_material_2,4.0,-0.1,0.05,1.2,10.0\n";
        csv_file.close();

        REQUIRE(my_fancy_cube("cube.obj", "custom_material_1", "custom_material_2"));

        quadriga_lib::obj_file_read<double>("cube.obj", nullptr, nullptr, nullptr, nullptr, nullptr,
                                            nullptr, &mtl_names, nullptr,
                                            "custom_materials.csv", &csv_ind, &csv_names, &csv_prop);

        CHECK(em_row_matches(csv_prop, csv_ind(0) - 1, {2.5, 0.0, 0.001, 0.5, 5.0, 0.0, 0.0, 0.0, 1.0}));
        CHECK(mtl_names[0] == "custom_material_1");

        CHECK(em_row_matches(csv_prop, csv_ind(4) - 1, {4.0, -0.1, 0.05, 1.2, 10.0, 0.0, 0.0, 0.0, 1.0}));
        CHECK(mtl_names[1] == "custom_material_2");

        CHECK(csv_ind(0) != csv_ind(4));

        std::remove("cube.obj");
        std::remove("custom_materials.csv");
    }

    // Jumbled column order (key-by-name, so order is irrelevant)
    {
        std::ofstream csv_file("custom_materials.csv");
        REQUIRE(csv_file.is_open());

        csv_file << "att,d,c,b,a,name\n";
        csv_file << "0.0,0.0,0.0,0.0,1.0,air\n";
        csv_file << "5.0,0.5,0.001,0.0,2.5,custom_material_1\n";
        csv_file << "10.0,1.2,0.05,-0.1,4.0,custom_material_2\n";
        csv_file.close();

        REQUIRE(my_fancy_cube("cube.obj", "custom_material_1", "custom_material_2"));

        quadriga_lib::obj_file_read<double>("cube.obj", nullptr, nullptr, nullptr, nullptr, nullptr,
                                            nullptr, &mtl_names, nullptr,
                                            "custom_materials.csv", &csv_ind, &csv_names, &csv_prop);

        CHECK(em_row_matches(csv_prop, csv_ind(0) - 1, {2.5, 0.0, 0.001, 0.5, 5.0, 0.0, 0.0, 0.0, 1.0}));
        CHECK(em_row_matches(csv_prop, csv_ind(4) - 1, {4.0, -0.1, 0.05, 1.2, 10.0, 0.0, 0.0, 0.0, 1.0}));

        std::remove("cube.obj");
        std::remove("custom_materials.csv");
    }

    // Missing 'name' column -> error (name is the mandatory join key)
    {
        std::ofstream csv_file("custom_materials.csv");
        REQUIRE(csv_file.is_open());

        csv_file << "a,b,c,d,att\n";
        csv_file << "2.5,0.0,0.001,0.5,5.0\n";
        csv_file.close();

        REQUIRE(my_fancy_cube("cube.obj", "custom_material_1"));

        CHECK_THROWS_AS(quadriga_lib::obj_file_read<double>("cube.obj", nullptr, nullptr, nullptr, nullptr, nullptr,
                                                            nullptr, &mtl_names, nullptr,
                                                            "custom_materials.csv", &csv_ind, &csv_names, &csv_prop),
                        std::runtime_error);

        std::remove("cube.obj");
        std::remove("custom_materials.csv");
    }

    // CSV with only name+a; all other columns absent -> consumer defaults
    {
        std::ofstream csv_file("custom_materials.csv");
        REQUIRE(csv_file.is_open());

        csv_file << "name,a\n";
        csv_file << "air,1.0\n";
        csv_file << "custom_material_1,2.5\n";
        csv_file.close();

        REQUIRE(my_fancy_cube("cube.obj", "custom_material_1"));

        quadriga_lib::obj_file_read<double>("cube.obj", nullptr, nullptr, nullptr, nullptr, nullptr,
                                            nullptr, &mtl_names, nullptr,
                                            "custom_materials.csv", &csv_ind, &csv_names, &csv_prop);

        // Only 'a' is present in the map; b..alphaB default to 0, fRef defaults to 1
        CHECK(csv_prop.count("a") == 1);
        CHECK(csv_prop.count("c") == 0);
        CHECK(em_row_matches(csv_prop, csv_ind(0) - 1, {2.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0}));

        std::remove("cube.obj");
        std::remove("custom_materials.csv");
    }

    // Duplicate material names -> error
    {
        std::ofstream csv_file("custom_materials.csv");
        REQUIRE(csv_file.is_open());

        csv_file << "name,a,b,c,d,att\n";
        csv_file << "custom_material_1,2.5,0.0,0.001,0.5,5.0\n";
        csv_file << "custom_material_1,4.0,-0.1,0.05,1.2,10.0\n";
        csv_file.close();

        REQUIRE(my_fancy_cube("cube.obj", "custom_material_1"));

        CHECK_THROWS_AS(quadriga_lib::obj_file_read<double>("cube.obj", nullptr, nullptr, nullptr, nullptr, nullptr,
                                                            nullptr, &mtl_names, nullptr,
                                                            "custom_materials.csv", &csv_ind, &csv_names, &csv_prop),
                        std::runtime_error);

        std::remove("cube.obj");
        std::remove("custom_materials.csv");
    }

    // Non-existent CSV file -> error
    {
        REQUIRE(my_fancy_cube("cube.obj", "custom_material_1"));

        CHECK_THROWS_AS(quadriga_lib::obj_file_read<double>("cube.obj", nullptr, nullptr, nullptr, nullptr, nullptr,
                                                            nullptr, &mtl_names, nullptr,
                                                            "nonexistent.csv", &csv_ind, &csv_names, &csv_prop),
                        std::runtime_error);

        std::remove("cube.obj");
    }

    // Frequency-dependent columns populated
    {
        std::ofstream csv_file("custom_materials.csv");
        REQUIRE(csv_file.is_open());

        csv_file << "name,a,b,c,d,att,attB,alpha,fRef,alphaB\n";
        csv_file << "air,1.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0,0.0\n";
        csv_file << "lossy_wall,4.5,0.1,0.02,0.8,3.0,0.2,0.5,2.4,0.15\n";
        csv_file.close();

        REQUIRE(my_fancy_cube("cube.obj", "lossy_wall"));

        quadriga_lib::obj_file_read<double>("cube.obj", nullptr, nullptr, nullptr, nullptr, nullptr,
                                            nullptr, &mtl_names, nullptr,
                                            "custom_materials.csv", &csv_ind, &csv_names, &csv_prop);

        CHECK(em_row_matches(csv_prop, csv_ind(0) - 1, {4.5, 0.1, 0.02, 0.8, 3.0, 0.2, 0.5, 0.15, 2.4}));

        std::remove("cube.obj");
        std::remove("custom_materials.csv");
    }

    // Subset of optional columns; unspecified ones take defaults
    {
        std::ofstream csv_file("custom_materials.csv");
        REQUIRE(csv_file.is_open());

        // fRef given but attB/alpha/alphaB absent -> consumer defaults
        csv_file << "name,a,c,fRef\n";
        csv_file << "air,1.0,0.0,1.0\n";
        csv_file << "partial,3.0,0.01,5.0\n";
        csv_file.close();

        REQUIRE(my_fancy_cube("cube.obj", "partial"));

        quadriga_lib::obj_file_read<double>("cube.obj", nullptr, nullptr, nullptr, nullptr, nullptr,
                                            nullptr, &mtl_names, nullptr,
                                            "custom_materials.csv", &csv_ind, &csv_names, &csv_prop);

        CHECK(em_row_matches(csv_prop, csv_ind(0) - 1, {3.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0}));

        std::remove("cube.obj");
        std::remove("custom_materials.csv");
    }

    // Empty cells in optional columns parse as 0
    {
        std::ofstream csv_file("custom_materials.csv");
        REQUIRE(csv_file.is_open());

        csv_file << "name,a,b,c,d,att,attB,alpha,alphaB,fRef\n";
        csv_file << "air,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0\n";
        csv_file << "sparse,2.0,,0.005,,1.5,,,,\n";
        csv_file.close();

        REQUIRE(my_fancy_cube("cube.obj", "sparse"));

        quadriga_lib::obj_file_read<double>("cube.obj", nullptr, nullptr, nullptr, nullptr, nullptr,
                                            nullptr, &mtl_names, nullptr,
                                            "custom_materials.csv", &csv_ind, &csv_names, &csv_prop);

        // Empty cells are 0; fRef cell is empty here so it parses as 0 (cell present but blank)
        CHECK(em_row_matches(csv_prop, csv_ind(0) - 1, {2.0, 0.0, 0.005, 0.0, 1.5, 0.0, 0.0, 0.0, 0.0}));

        std::remove("cube.obj");
        std::remove("custom_materials.csv");
    }
}
// Write a text file byte by byte (binary mode keeps "\r\n" as given)
static inline void write_text_file(const std::string &fn, const std::string &content)
{
    std::ofstream f(fn, std::ios::binary);
    f << content;
}

// Read an OBJ file with one combination of requested outputs (0 = none, 1-10 = one output each, 11 = all)
static inline arma::uword read_obj_combo(const std::string &fn, int k)
{
    arma::mat mesh, vert, bsdf;
    arma::umat face;
    arma::uvec obj, mtl, csv;
    std::vector<std::string> on, mn, cn;
    bool all = (k == 11);
    return quadriga_lib::obj_file_read<double>(fn, (all || k == 1) ? &mesh : nullptr, (all || k == 2) ? &vert : nullptr,
                                               (all || k == 3) ? &face : nullptr, (all || k == 4) ? &obj : nullptr,
                                               (all || k == 5) ? &on : nullptr, (all || k == 6) ? &mtl : nullptr,
                                               (all || k == 7) ? &mn : nullptr, (all || k == 8) ? &bsdf : nullptr, "",
                                               (all || k == 9) ? &csv : nullptr, (all || k == 10) ? &cn : nullptr);
}

TEST_CASE("Test OBJ File Read - CRLF line endings in the OBJ / MTL / CSV files")
{
    write_text_file("crlf.obj", "mtllib crlf.mtl\r\no a\r\nv 0 0 0\r\nv 1 0 0\r\nv 0 1 0\r\nusemtl red\r\nf 1 2 3\r\n"
                                "o b\r\nv 0 0 1\r\nv 1 0 1\r\nv 0 1 1\r\nusemtl blue\r\nf 4 5 6\r\n");
    write_text_file("crlf.mtl", "# comment\r\nnewmtl red\r\nKd 1 0 0\r\nd 0.5\r\n\r\nnewmtl blue \r\nKd 0 0 1\r\n");
    write_text_file("crlf.csv", "name,a,b\r\nred,2.0,0.5\r\nblue,3.0,0\r\n");

    arma::mat mesh, bsdf;
    arma::umat face;
    arma::uvec obj, mtl, csv;
    std::vector<std::string> on, mn, cn;
    std::unordered_map<std::string, std::vector<double>> prop;
    arma::uword n = quadriga_lib::obj_file_read<double>("crlf.obj", &mesh, nullptr, &face, &obj, &on, &mtl, &mn, &bsdf,
                                                        "crlf.csv", &csv, &cn, &prop, "strictmtl");
    CHECK(n == 2);
    CHECK(on == std::vector<std::string>{"a", "b"});
    CHECK(mn == std::vector<std::string>{"red", "blue"});
    CHECK(arma::all(mtl == arma::uvec({1, 2})));
    CHECK(arma::all(arma::vectorise(face) == arma::uvec({0, 3, 1, 4, 2, 5})));
    REQUIRE(bsdf.n_rows == 2);
    REQUIRE(bsdf.n_cols == 17);
    CHECK(arma::approx_equal(bsdf.row(0).cols(0, 3), arma::rowvec({1.0, 0.0, 0.0, 0.5}), "absdiff", 1e-12));
    CHECK(arma::approx_equal(bsdf.row(1).cols(0, 3), arma::rowvec({0.0, 0.0, 1.0, 1.0}), "absdiff", 1e-12));
    CHECK(cn == std::vector<std::string>{"red", "blue"});
    CHECK(arma::all(csv == arma::uvec({1, 2})));
    REQUIRE(prop.count("a") == 1);
    CHECK(prop["a"] == std::vector<double>{2.0, 3.0});

    std::remove("crlf.obj");
    std::remove("crlf.mtl");
    std::remove("crlf.csv");
}

TEST_CASE("Test OBJ File Read - Indented .mtl statements")
{
    write_text_file("indent.obj", "mtllib indent.mtl\no a\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl red\nf 1 2 3\n"
                                  "usemtl blue\nf 1 3 2\n");
    write_text_file("indent.mtl", "# indented statements\nnewmtl red\n    Kd 1 0 0\n\td 0.5\n  newmtl blue\n  Kd 0 0 1\n");

    arma::mat bsdf;
    std::vector<std::string> mn;
    quadriga_lib::obj_file_read<double>("indent.obj", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &mn, &bsdf);
    CHECK(mn == std::vector<std::string>{"red", "blue"});
    REQUIRE(bsdf.n_rows == 2);
    CHECK(arma::approx_equal(bsdf.row(0).cols(0, 3), arma::rowvec({1.0, 0.0, 0.0, 0.5}), "absdiff", 1e-12));
    CHECK(arma::approx_equal(bsdf.row(1).cols(0, 3), arma::rowvec({0.0, 0.0, 1.0, 1.0}), "absdiff", 1e-12));

    std::remove("indent.obj");
    std::remove("indent.mtl");
}

TEST_CASE("Test OBJ File Read - A colour with one value is grey")
{
    // MTL format: "Kd r" without g and b means g = b = r (same for Ke)
    write_text_file("grey.obj", "mtllib grey.mtl\no a\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl grey\nf 1 2 3\n");
    write_text_file("grey.mtl", "newmtl grey\nKd 0.5\nKe 0.25\n");

    arma::mat bsdf;
    quadriga_lib::obj_file_read<double>("grey.obj", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &bsdf);
    REQUIRE(bsdf.n_rows == 1);
    CHECK(arma::approx_equal(bsdf.row(0).cols(0, 2), arma::rowvec({0.5, 0.5, 0.5}), "absdiff", 0.0));
    CHECK(arma::approx_equal(bsdf.row(0).cols(8, 10), arma::rowvec({0.25, 0.25, 0.25}), "absdiff", 0.0));

    std::remove("grey.obj");
    std::remove("grey.mtl");
}

TEST_CASE("Test OBJ File Read - CSV cells must be one finite number")
{
    std::vector<std::string> cn;
    std::unordered_map<std::string, std::vector<double>> prop;
    for (const std::string cell : {"1.5x", "nan", "inf", "-inf", "NaN", "1.5 2", "0x"})
    {
        write_text_file("cells.csv", "name,a\nred," + cell + "\n");
        std::string msg;
        try
        {
            quadriga_lib::obj_file_read<double>("", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                                "cells.csv", nullptr, &cn, &prop);
        }
        catch (const std::runtime_error &e)
        {
            msg = e.what();
        }
        INFO("cell '" << cell << "'");
        CHECK(msg.find("column 'a' is not numeric") != std::string::npos);
    }
    for (const std::pair<std::string, double> ok : {std::pair<std::string, double>{" 2.5 ", 2.5}, {"1e3", 1000.0},
                                                    {"-0.5", -0.5}, {"", 0.0}})
    {
        write_text_file("cells.csv", "name,a\nred," + ok.first + "\n");
        quadriga_lib::obj_file_read<double>("", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                            "cells.csv", nullptr, &cn, &prop);
        INFO("cell '" << ok.first << "'");
        REQUIRE(prop.count("a") == 1);
        CHECK(prop["a"] == std::vector<double>{ok.second});
    }
    std::remove("cells.csv");
}

TEST_CASE("Test OBJ File Read - Relative (negative) face indices")
{
    // -1 is the last vertex defined before the face line; mixed with absolute indices and v/vt/vn references
    write_text_file("rel.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\nf -3 -2 -1\nv 0 0 1\nv 1 0 1\nv 0 1 1\nf -3 -2 -1\n"
                               "f -1 -2 -6\nf 4/1/1 -5/2/2 6//3\nf -6/-1 -5/-2 -4/-3\n");
    arma::umat F_expected = {{0, 1, 2}, {3, 4, 5}, {5, 4, 0}, {3, 1, 5}, {0, 1, 2}};

    for (int k = 0; k <= 11; ++k)
        CHECK(read_obj_combo("rel.obj", k) == 5);

    arma::mat mesh, vert;
    arma::umat face;
    quadriga_lib::obj_file_read<double>("rel.obj", &mesh, &vert, &face);
    CHECK(arma::all(arma::vectorise(face) == arma::vectorise(F_expected)));
    REQUIRE(mesh.n_rows == 5);
    for (arma::uword f = 0; f < 5; ++f)
        for (arma::uword c = 0; c < 3; ++c)
            CHECK(arma::approx_equal(mesh.row(f).cols(3 * c, 3 * c + 2), vert.row(F_expected(f, c)), "absdiff", 0.0));

    // Only face_ind requested
    arma::umat face2;
    quadriga_lib::obj_file_read<double>("rel.obj", nullptr, nullptr, &face2);
    CHECK(arma::all(arma::vectorise(face2) == arma::vectorise(F_expected)));

    std::remove("rel.obj");
}

TEST_CASE("Test OBJ File Read - Invalid face indices and quads throw for every output combination")
{
    const std::string V3 = "o x\nv 0 0 0\nv 1 0 0\nv 0 1 0\n";
    const std::vector<std::string> bad = {
        V3 + "f 1 2 99\n",                          // beyond the vertex count
        V3 + "f 1 2 0\n",                           // index 0
        V3 + "f -4 -2 -1\n",                        // relative index before the first vertex
        V3 + "f 1 2 4\nv 1 1 1\n",                  // vertex 4 is defined only after the face
        V3 + "f 1/1/1 2/2/2 9/9/9\n",               // beyond the vertex count, slash format
        V3 + "f 1 2 3\nf 1 2 18446744073709551615\n", // 2^64 - 1
        V3 + "f 1 2 99999999999999999999999\n",     // beyond the 64-bit range
        V3 + "v 1 1 0\nf 1 2 3 4\n",                // quad
        V3 + "f 1 2\n"};                            // fewer than 3 indices

    for (size_t i = 0; i < bad.size(); ++i)
    {
        write_text_file("bad.obj", bad[i]);
        for (int k = 0; k <= 11; ++k)
        {
            INFO("file " << i << ", output combination " << k);
            CHECK_THROWS_AS(read_obj_combo("bad.obj", k), std::runtime_error);
        }
    }
    std::remove("bad.obj");
}

TEST_CASE("Test OBJ File Read - 'usemtl (null)' marks faces without material")
{
    write_text_file("nullmtl.obj", "o x\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl (null)\nf 1 2 3\nusemtl itu_wood\nf 1 2 3\n"
                                   "usemtl (null)\nf 1 2 3\nf 1 2 3\nusemtl itu_glass\nf 1 2 3\n");
    arma::uvec mtl, csv;
    std::vector<std::string> mn, cn;
    arma::mat bsdf;
    quadriga_lib::obj_file_read<double>("nullmtl.obj", nullptr, nullptr, nullptr, nullptr, nullptr, &mtl, &mn, &bsdf, "",
                                        &csv, &cn, nullptr, "strictmtl");
    CHECK(arma::all(mtl == arma::uvec({0, 1, 0, 0, 2})));
    CHECK(mn == std::vector<std::string>{"itu_wood", "itu_glass"});
    CHECK(bsdf.n_rows == 0); // no .mtl file
    REQUIRE(csv.n_elem == 5);
    CHECK(csv(0) == 0);
    CHECK(cn[csv(1) - 1] == "itu_wood");
    CHECK(csv(2) == 0);
    CHECK(csv(3) == 0);
    CHECK(cn[csv(4) - 1] == "itu_glass");
    std::remove("nullmtl.obj");
}

TEST_CASE("obj_file_read - outputs that alias each other")
{
    const std::string fn = "tests/data/test_scene.obj";
    arma::mat mesh, vert_list, bsdf;
    arma::umat face_ind;
    arma::uvec obj_ind, mtl_ind;
    std::vector<std::string> obj_names, mtl_names;
    CHECK_NOTHROW(quadriga_lib::obj_file_read<double>(fn, &mesh, &vert_list, &face_ind, &obj_ind, &obj_names, &mtl_ind, &mtl_names, &bsdf));

    CHECK_THROWS_AS(quadriga_lib::obj_file_read<double>(fn, &mesh, &mesh), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::obj_file_read<double>(fn, &mesh, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &mesh), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::obj_file_read<double>(fn, nullptr, nullptr, nullptr, &obj_ind, nullptr, &obj_ind), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::obj_file_read<double>(fn, nullptr, nullptr, &face_ind, &obj_ind, &obj_names, &mtl_ind, &obj_names), std::invalid_argument);

    arma::uvec view(face_ind.memptr(), 1, false, true);
    CHECK_THROWS_AS(quadriga_lib::obj_file_read<double>(fn, nullptr, nullptr, &face_ind, &view), std::invalid_argument);
}

TEST_CASE("Test OBJ File Read - Malformed vertex lines")
{
    const std::string fn = "test_obj_bad_vertex.obj";
    auto error_of = [&](const std::string &body, bool any_output)
    {
        {
            std::ofstream f(fn);
            f << body;
        }
        arma::mat mesh;
        try
        {
            quadriga_lib::obj_file_read<double>(fn, any_output ? &mesh : nullptr);
        }
        catch (const std::runtime_error &e)
        {
            return std::string(e.what());
        }
        return std::string();
    };

    // A vertex needs three numbers; the error names the line, also when no output is requested
    for (bool any_output : {true, false})
    {
        CHECK(error_of("v 1 2\nv 0 1 0\nv 0 0 1\nf 1 2 3\n", any_output).find("line 1:") != std::string::npos);
        CHECK(error_of("v 1 0 0\nv 0 1 0\nv 0 0 1\nv  abc 1 1\nf 1 2 4\n", any_output).find("line 4:") != std::string::npos);
        CHECK(error_of("v 1 0 0\nv 0 1 0\nv 0 0 1e\nf 1 2 3\n", any_output).find("line 3:") != std::string::npos);
        CHECK(error_of("v 1 0 0\nv \nv 0 1 0\nv 0 0 1\nf 1 3 4\n", any_output).find("line 2:") != std::string::npos);
        CHECK(error_of("v 1 0 0\nv 0 NaN 0\nv 0 0 1\nf 1 2 3\n", any_output).empty()); // NaN is a number in the file
        CHECK(error_of("v 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 2 3\nf \n", any_output).find("line 5:") != std::string::npos);
    }

    // Tabs separate like blanks, statements may be indented; values after the third (w, colours) are ignored
    {
        std::ofstream f(fn);
        f << "v\t1 0 0\n v 0\t2.5 0 1\n\tv 0 0 1 0.5 0.5 0.5\n  f\t1 2 3\n";
    }
    arma::mat mesh;
    REQUIRE(quadriga_lib::obj_file_read<double>(fn, &mesh) == 1);
    CHECK(arma::approx_equal(mesh, arma::mat({{1.0, 0.0, 0.0, 0.0, 2.5, 0.0, 0.0, 0.0, 1.0}}), "absdiff", 0.0));
    std::remove(fn.c_str());
}

TEST_CASE("Test OBJ File Read - A file with vertices but no faces")
{
    // A point cloud: vert_list holds all vertex positions in the file, the face outputs are empty
    const std::string fn = "test_obj_vertices_only.obj";
    {
        std::ofstream f(fn);
        f << "o points\nv 1 2 3\nv 4 5 6.5\n";
    }
    arma::mat mesh, vert_list;
    arma::umat face_ind;
    arma::uvec obj_ind;
    std::vector<std::string> obj_names;
    CHECK(quadriga_lib::obj_file_read<double>(fn, &mesh, &vert_list, &face_ind, &obj_ind, &obj_names) == 0);
    CHECK(arma::approx_equal(vert_list, arma::mat({{1.0, 2.0, 3.0}, {4.0, 5.0, 6.5}}), "absdiff", 0.0));
    CHECK((mesh.n_rows == 0 && mesh.n_cols == 9));
    CHECK((face_ind.n_rows == 0 && face_ind.n_cols == 3));
    CHECK(obj_ind.n_elem == 0);
    CHECK(obj_names == std::vector<std::string>{"points"});
    std::remove(fn.c_str());
}
