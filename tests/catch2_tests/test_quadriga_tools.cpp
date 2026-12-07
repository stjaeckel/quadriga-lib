// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Pins down the geometry helpers of quadriga_tools.hpp: interp_2D, interp_1D, icosphere, subdivide_triangles, the
// segmentation and splitting of meshes and point clouds, subdivide_rays, coord2path, combine_irs_coord and
// calc_rotation_matrix, with their size limits, outputs that alias inputs and position shapes.
// Oracles: hand-computed values for small exact-by-construction inputs (the default cube, axis-aligned paths).

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "quadriga_tools.hpp"
#include "quadriga_math.hpp"

#include <iostream>
#include <string>

TEST_CASE("Quadriga tools - 2D Interpolation")
{
    arma::cube I(2, 3, 2);
    I.slice(0) = {{1.0, 0.0, -2.0}, {1.0, 0.0, -2.0}};
    I.slice(1) = {{2.0, 2.0, 2.0}, {4.0, 4.0, 4.0}};

    arma::vec x = {0.0, 1.5, 2.0}, xo;
    arma::vec y = {10.0, 20.0}, yo;
    arma::cube T, O;

    // Interpolation at the same sample points should create identical output
    quadriga_lib::interp_2D(x, y, I, x, y, O);
    CHECK(arma::approx_equal(I, O, "absdiff", 1e-13));

    // Regular interpolation, y-values out of bound
    xo = {0.75, 1.875};
    yo = {0.0, 100.0};
    quadriga_lib::interp_2D(x, y, I, xo, yo, O);
    T.set_size(2, 2, 2);
    T.slice(0) = {{0.5, -1.5}, {0.5, -1.5}};
    T.slice(1) = {{2.0, 2.0}, {4.0, 4.0}};
    CHECK(arma::approx_equal(T, O, "absdiff", 1e-13));

    // Edge-Case : co-located x-variables
    I.set_size(1, 4, 1);
    I.slice(0) = {{0.0, 1.0, 2.0, 3.0}};
    x = {0.0, 1.0, 1.0, 2.0}, y = {0.0}, xo = {0.9, 1.0, 1.1}, yo = {-1.0, 1.0};
    quadriga_lib::interp_2D(x, y, I, xo, yo, O);
    T.set_size(2, 3, 1);
    T.slice(0) = {{0.9, 2.0, 2.1}, {0.9, 2.0, 2.1}};
    CHECK(arma::approx_equal(T, O, "absdiff", 1e-13));

    // Reverse order
    x = {3.0, 2.0, 1.0, 0.0}, y = {0.0}, xo = {2.5, 2.1, 2.0, 1.9}, yo = {0.0};
    quadriga_lib::interp_2D(x, y, I, xo, yo, O);
    T.set_size(1, 4, 1);
    T.slice(0) = {{0.5, 0.9, 1.0, 1.1}};
    CHECK(arma::approx_equal(T, O, "absdiff", 1e-13));
}

TEST_CASE("Quadriga tools - 2D Interpolation example")
{
    arma::cube input(5, 5, 2, arma::fill::randu); // example input data
    arma::vec xi = arma::linspace(0, 4, 5);
    arma::vec yi = arma::linspace(0, 4, 5);
    arma::vec xo = arma::linspace(0, 4, 10);
    arma::vec yo = arma::linspace(0, 4, 10);

    arma::cube output;
    quadriga_lib::interp_2D(xi, yi, input, xo, yo, output);
}

TEST_CASE("Quadriga tools - 1D Interpolation")
{
    arma::fmat I = {{1.0f, 0.0f, -2.0f}, {2.0f, 3.0f, 4.0f}};
    arma::fvec x = {0.0f, 1.5f, 2.0f}, xo;
    arma::fmat T, O;
    I = I.t();

    // Interpolation at the same sample points should create identical output
    quadriga_lib::interp_1D(x, I, x, O);
    CHECK(arma::approx_equal(I, O, "absdiff", 1e-6));

    // Regular interpolation, y-values out of bound
    xo = {0.75f, 1.875f};
    quadriga_lib::interp_1D(x, I, xo, O);
    T = {{0.5f, 2.5f}, {-1.5f, 3.75f}};
    CHECK(arma::approx_equal(T, O, "absdiff", 1e-6));
}

TEST_CASE("Quadriga tools - 1D Interpolation example")
{
    arma::vec input = arma::linspace(0, 1, 5);
    arma::vec xi = arma::linspace(0, 4, 5);
    arma::vec xo = arma::linspace(0, 4, 10);

    arma::mat output;
    quadriga_lib::interp_1D(xi, input, xo, output);
}

TEST_CASE("Quadriga tools - Icosphere")
{
    arma::fmat center, vert, direction;
    arma::fvec length;

    // Number of subdivisions cannot be zero
    REQUIRE_THROWS_AS(quadriga_lib::icosphere<float>(0, 1.0, center), std::invalid_argument);
    REQUIRE_THROWS_WITH(quadriga_lib::icosphere<float>(1, 1.0, center, nullptr, nullptr, nullptr, "nosuchflag"),
                        "Input 'flags' has the unknown flag 'nosuchflag'; allowed: 'xyz'.");

    size_t n = quadriga_lib::icosphere<float>(1, 1.0, center);
    CHECK(n == 20);

    n = quadriga_lib::icosphere<float>(1, 1.0, center, &length);
    arma::fvec sumRow = arma::sqrt(sum(arma::abs(pow(center, 2)), 1));
    CHECK(arma::approx_equal(length, sumRow, "absdiff", 2e-7));

    n = quadriga_lib::icosphere<float>(2, 1.0, center, &length);
    CHECK(n == 80);
    sumRow = arma::sqrt(sum(arma::abs(pow(center, 2)), 1));
    CHECK(arma::approx_equal(length, sumRow, "absdiff", 2e-7));

    n = quadriga_lib::icosphere<float>(2, 1.0, center, &length, &vert);
    arma::fvec squaredSum = arma::sum(arma::square(arma::abs(center + vert.cols(0, 2))), 1);
    auto test = arma::fvec(80, arma::fill::ones);
    CHECK(arma::approx_equal(squaredSum, test, "absdiff", 2e-7));

    squaredSum = sum(arma::square(arma::abs(center + vert.cols(3, 5))), 1);
    CHECK(arma::approx_equal(squaredSum, test, "absdiff", 2e-7));

    squaredSum = sum(arma::square(arma::abs(center + vert.cols(6, 8))), 1);
    CHECK(arma::approx_equal(squaredSum, test, "absdiff", 2e-7));

    n = quadriga_lib::icosphere<float>(2, 2.0, center, &length, &vert, &direction);
    CHECK(direction.n_rows == 80);
    CHECK(direction.n_cols == 6);

    test = 4.0 * test;
    squaredSum = sum(arma::square(arma::abs(center + vert.cols(6, 8))), 1);
    CHECK(arma::approx_equal(squaredSum, test, "absdiff", 5e-7));

    bool allElementsWithinRange = arma::all(arma::vectorise(arma::abs(direction)) <= arma::datum::pi);
    CHECK(allElementsWithinRange);

    quadriga_lib::icosphere<float>(2, 2.0, center, &length, &vert, &direction, "xyz");
    test.ones(80);

    arma::fvec x = direction.col(0) % direction.col(0) +
                   direction.col(1) % direction.col(1) +
                   direction.col(2) % direction.col(2);

    CHECK(arma::approx_equal(x, test, "absdiff", 2e-7));

    x = direction.col(3) % direction.col(3) +
        direction.col(4) % direction.col(4) +
        direction.col(5) % direction.col(5);

    CHECK(arma::approx_equal(x, test, "absdiff", 2e-7));

    x = direction.col(6) % direction.col(6) +
        direction.col(7) % direction.col(7) +
        direction.col(8) % direction.col(8);

    CHECK(arma::approx_equal(x, test, "absdiff", 2e-7));
}

TEST_CASE("Quadriga tools - Mesh Segmentation")
{
    // Default cube
    arma::fmat cube = {{-1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0},      //  1 Top NorthEast
                       {1.0, -1.0, 1.0, -1.0, -1.0, -1.0, 1.0, -1.0, -1.0},  //  2 South Lower
                       {-1.0, -1.0, 1.0, -1.0, 1.0, -1.0, -1.0, -1.0, -1.0}, //  3 West Lower
                       {1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 1.0, -1.0},  //  4 Bottom NorthWest
                       {1.0, 1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0},     //  5 East Lower
                       {-1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0},    //  6 North Lower
                       {-1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0},    //  7 Top SouthWest
                       {1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0, -1.0, -1.0},  //  8 South Upper
                       {-1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0},   //  9 West Upper
                       {1.0, 1.0, -1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0},  // 10 Bottom SouthEast
                       {1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0},     // 11 East Upper
                       {-1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0}};     // 12 North Upper

    // Per-face 0-based material index (each face its own material, to test reordering)
    arma::uvec mtl_ind = arma::regspace<arma::uvec>(0, 11);
    arma::fmat cube_sub = cube;
    arma::uvec mtl_ind_sub;
    quadriga_lib::subdivide_triangles(3, cube, cube_sub, mtl_ind, &mtl_ind_sub);
    // Case 1 - Mesh size is already below threshold, test padding
    arma::fmat cube_re;
    arma::uvec mtl_ind_re;
    arma::u32_vec cube_index, mesh_ind;
    auto n_sub = quadriga_lib::triangle_mesh_segmentation(cube_sub, cube_re, cube_index, 1024, 8,
                                                          mtl_ind_sub, &mtl_ind_re, &mesh_ind);

    CHECK(n_sub == 1);
    CHECK(cube_re.n_rows == 112);    // Multiple of 8
    CHECK(mtl_ind_re.n_elem == 112); // Multiple of 8
    CHECK(cube_index.n_elem == 1);
    CHECK(cube_index.at(0) == 0);

    arma::fmat T(4, 9);
    CHECK(arma::approx_equal(cube_re.submat(0, 0, 107, 8), cube_sub, "absdiff", 1e-14));
    CHECK(arma::approx_equal(cube_re.submat(108, 0, 111, 8), T, "absdiff", 1e-14));

    CHECK(arma::all(mtl_ind_re.subvec(0, 107) == mtl_ind_sub));
    arma::uvec Z(4, arma::fill::zeros);
    CHECK(arma::all(mtl_ind_re.subvec(108, 111) == Z));
    auto U = arma::regspace<arma::u32_vec>(1, 108);
    CHECK(arma::all(mesh_ind.subvec(0, 107) == U));

    U.zeros(4);
    CHECK(arma::all(mesh_ind.subvec(108, 111) == U));

    // Case 2 - Subdivide, no padding
    n_sub = quadriga_lib::triangle_mesh_segmentation(cube_sub, cube_re, cube_index, 64, 1,
                                                     mtl_ind_sub, &mtl_ind_re, &mesh_ind);
    CHECK(n_sub == 3);
    CHECK(cube_re.n_rows == 108);
    CHECK(mtl_ind_re.n_elem == 108);
    CHECK(cube_index.n_elem == n_sub);
    CHECK(cube_index.at(0) == 0);

    CHECK(!mesh_ind.is_sorted());
    U = arma::regspace<arma::u32_vec>(1, 108);
    CHECK(arma::all(arma::sort(mesh_ind) == U));

    auto I = arma::conv_to<arma::uvec>::from(mesh_ind - 1);
    CHECK(arma::approx_equal(cube_re, cube_sub.rows(I), "absdiff", 1e-14));
    CHECK(arma::all(mtl_ind_re == mtl_ind_sub.elem(I)));
}

// Splits a 4-face mesh (two faces near x = 0, two near x = 10) along x, with an extra 10th column of value 'extra'
// (or without it), and checks that only the first 9 columns are used and copied
template <typename dtype>
static void check_mesh_split_extra_column(bool add_column, dtype extra)
{
    arma::Mat<dtype> mesh = {{0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0},
                             {0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0},
                             {10.0, 0.0, 0.0, 11.0, 0.0, 0.0, 10.0, 1.0, 0.0},
                             {10.0, 0.0, 1.0, 11.0, 0.0, 1.0, 10.0, 1.0, 1.0}};
    const arma::Mat<dtype> faces = mesh;
    if (add_column)
        mesh.insert_cols(9, arma::Col<dtype>(4, arma::fill::value(extra)));

    arma::Mat<dtype> A, B;
    arma::Col<int> split_ind;
    int axis = quadriga_lib::triangle_mesh_split<dtype>(mesh, A, B, 1, &split_ind);

    REQUIRE(axis == 1);
    REQUIRE(A.n_rows == 2);
    REQUIRE(A.n_cols == 9);
    REQUIRE(B.n_rows == 2);
    REQUIRE(B.n_cols == 9);
    CHECK(arma::approx_equal(A, faces.rows(0, 1), "absdiff", (dtype)0));
    CHECK(arma::approx_equal(B, faces.rows(2, 3), "absdiff", (dtype)0));
    CHECK(arma::all(split_ind == arma::Col<int>({1, 1, 2, 2})));
}

TEST_CASE("Quadriga tools - Mesh split ignores columns after the 9th")
{
    check_mesh_split_extra_column<double>(false, 0.0);
    check_mesh_split_extra_column<double>(true, 0.0);   // extra column does not move any face
    check_mesh_split_extra_column<double>(true, 100.0); // extra column would move all faces to B
    check_mesh_split_extra_column<float>(false, 0.0f);
    check_mesh_split_extra_column<float>(true, 0.0f);
    check_mesh_split_extra_column<float>(true, 100.0f);
}

TEST_CASE("Quadriga tools - Point Cloud Segmentation")
{
    arma::fmat points(4, 3);
    points.col(0) = arma::regspace<arma::fvec>(0.0f, 0.1f, 0.3f);
    points = repmat(points, 2, 1);
    points.submat(4, 0, 7, 0) += 40.0f;
    points = repmat(points, 2, 1);
    points.submat(0, 1, 7, 1) -= 50.0f;
    points.submat(8, 1, 15, 1) += 50.0f;
    points.col(2) += 1.0f;

    arma::fmat aabb;
    aabb = quadriga_lib::point_cloud_aabb(points);

    arma::fmat T;
    T = {{0.0f, 40.3f, -50.0f, 50.0f, 1.0f, 1.0f}};
    CHECK(arma::approx_equal(aabb, T, "absdiff", 1e-14));

    arma::fmat pointsA, pointsB;
    arma::s32_vec split_ind;

    // Split along longest axis
    int res = quadriga_lib::point_cloud_split(points, pointsA, pointsB, 0, &split_ind);

    CHECK(res == 2);
    CHECK(arma::approx_equal(pointsA, points.submat(0, 0, 7, 2), "absdiff", 1e-14));
    CHECK(arma::approx_equal(pointsB, points.submat(8, 0, 15, 2), "absdiff", 1e-14));
    CHECK(split_ind.n_elem == 16);
    CHECK(split_ind.at(0) == 1);
    CHECK(split_ind.at(8) == 2);

    arma::fmat pointsR;
    arma::u32_vec sub_cloud_ind, forward_ind, reverse_ind;

    points.col(1) *= 0.1f;

    size_t n_sub = quadriga_lib::point_cloud_segmentation(points, pointsR, sub_cloud_ind, 4, 5,
                                                          &forward_ind, &reverse_ind);

    arma::u32_vec I;
    I = {0, 5, 10, 15};
    CHECK(arma::all(sub_cloud_ind == I));

    CHECK(arma::approx_equal(pointsR.submat(0, 0, 3, 2), points.submat(0, 0, 3, 2), "absdiff", 1e-14));
    T = {{0.15f, -5.0f, 1.0f}};
    CHECK(arma::approx_equal(pointsR.submat(4, 0, 4, 2), T, "absdiff", 1e-14));
    CHECK(arma::approx_equal(pointsR.submat(5, 0, 8, 2), points.submat(8, 0, 11, 2), "absdiff", 1e-14));
    T = {{0.15f, 5.0f, 1.0f}};
    CHECK(arma::approx_equal(pointsR.submat(9, 0, 9, 2), T, "absdiff", 1e-14));
    CHECK(arma::approx_equal(pointsR.submat(10, 0, 13, 2), points.submat(4, 0, 7, 2), "absdiff", 1e-14));
    T = {{40.15f, -5.0f, 1.0f}};
    CHECK(arma::approx_equal(pointsR.submat(14, 0, 14, 2), T, "absdiff", 1e-14));
    CHECK(arma::approx_equal(pointsR.submat(15, 0, 18, 2), points.submat(12, 0, 15, 2), "absdiff", 1e-14));
    T = {{40.15f, 5.0f, 1.0f}};
    CHECK(arma::approx_equal(pointsR.submat(19, 0, 19, 2), T, "absdiff", 1e-14));

    I = {1, 2, 3, 4, 0, 9, 10, 11, 12, 0, 5, 6, 7, 8, 0, 13, 14, 15, 16, 0};
    CHECK(arma::all(forward_ind == I));

    I = {0, 1, 2, 3, 10, 11, 12, 13, 5, 6, 7, 8, 15, 16, 17, 18};
    CHECK(arma::all(reverse_ind == I));

    // Test AABB of sub-clouds
    aabb = quadriga_lib::point_cloud_aabb(pointsR, sub_cloud_ind);

    T = {{0.0f, 0.3f, -5.0f, -5.0f, 1.0f, 1.0f},
         {0.0f, 0.3f, 5.0f, 5.0f, 1.0f, 1.0f},
         {40.0f, 40.3f, -5.0f, -5.0f, 1.0f, 1.0f},
         {40.0f, 40.3f, 5.0f, 5.0f, 1.0f, 1.0f}};

    CHECK(arma::approx_equal(aabb, T, "absdiff", 1e-14));
}

TEST_CASE("Quadriga tools - Subdivide Rays")
{
    arma::Mat<float> orig;
    arma::Mat<float> trivec;
    arma::Mat<float> tridir;

    quadriga_lib::icosphere<float>(2, 2.0, orig, nullptr, &trivec, &tridir);

    arma::Mat<float> origN;
    arma::Mat<float> trivecN;
    arma::Mat<float> tridirN;

    // No index given
    auto n_rayN = quadriga_lib::subdivide_rays<float>(orig, trivec, tridir, {}, &origN, &trivecN, &tridirN);
    CHECK(n_rayN == 4 * orig.n_rows);

    // Empty index
    arma::u32_vec index;
    n_rayN = quadriga_lib::subdivide_rays<float>(orig, trivec, tridir, {}, &origN, &trivecN, &tridirN, nullptr, index);
    CHECK(n_rayN == 4 * orig.n_rows);

    // Select two beams
    index = {2, 1};
    n_rayN = quadriga_lib::subdivide_rays<float>(orig, trivec, tridir, {}, &origN, &trivecN, &tridirN, nullptr, index);
    CHECK(n_rayN == 8);

    // Check for directions that are equal (beam 1)
    CHECK(tridir(2, 0) == tridirN(0, 0));
    CHECK(tridir(2, 1) == tridirN(0, 1));
    CHECK(tridir(2, 2) == tridirN(3, 2));
    CHECK(tridir(2, 3) == tridirN(3, 3));
    CHECK(tridir(2, 4) == tridirN(2, 4));
    CHECK(tridir(2, 5) == tridirN(2, 5));

    // Check for directions that are equal (beam 2)
    CHECK(tridir(1, 0) == tridirN(4, 0));
    CHECK(tridir(1, 1) == tridirN(4, 1));
    CHECK(tridir(1, 2) == tridirN(7, 2));
    CHECK(tridir(1, 3) == tridirN(7, 3));
    CHECK(tridir(1, 4) == tridirN(6, 4));
    CHECK(tridir(1, 5) == tridirN(6, 5));

    // Check corner points
    CHECK(arma::approx_equal(orig.row(2) + trivec.submat(2, 0, 2, 2), origN.row(0) + trivecN.submat(0, 0, 0, 2), "absdiff", 1e-6));
    CHECK(arma::approx_equal(orig.row(2) + trivec.submat(2, 3, 2, 5), origN.row(3) + trivecN.submat(3, 3, 3, 5), "absdiff", 1e-6));
    CHECK(arma::approx_equal(orig.row(2) + trivec.submat(2, 6, 2, 8), origN.row(2) + trivecN.submat(2, 6, 2, 8), "absdiff", 1e-6));

    CHECK(arma::approx_equal(orig.row(1) + trivec.submat(1, 0, 1, 2), origN.row(4) + trivecN.submat(4, 0, 4, 2), "absdiff", 1e-6));
    CHECK(arma::approx_equal(orig.row(1) + trivec.submat(1, 3, 1, 5), origN.row(7) + trivecN.submat(7, 3, 7, 5), "absdiff", 1e-6));
    CHECK(arma::approx_equal(orig.row(1) + trivec.submat(1, 6, 1, 8), origN.row(6) + trivecN.submat(6, 6, 6, 8), "absdiff", 1e-6));

    arma::fmat dest = 2.0f * orig;
    arma::fmat destN;

    index = {0};
    n_rayN = quadriga_lib::subdivide_rays<float>(orig, trivec, tridir, dest, &origN, &trivecN, &tridirN, &destN, index);

    CHECK(n_rayN == 4);
    CHECK_THROWS_WITH(quadriga_lib::subdivide_rays<float>(orig, trivec, tridir, dest, &origN, &trivecN, &tridirN, &destN, index, "bogus"),
                      "Input 'flags' has the unknown flag 'bogus'; allowed: 'transpose'.");
}

TEST_CASE("Quadriga tools - Coord 2 Path")
{
    double Tx = 0.0, Ty = 0.0, Tz = 0.0;
    double Rx = 10.0, Ry = 10.0, Rz = 10.0;

    arma::u32_vec n_interact = {0};
    arma::mat interact_coord(3, 0);

    arma::vec path_length;
    arma::mat fbs_pos, lbs_pos, path_angles;
    std::vector<arma::mat> path_coord;

    // Forward LOS path
    quadriga_lib::coord2path({Tx, Ty, Tz}, {Rx, Ry, Rz}, n_interact, interact_coord,
                             &path_length, &fbs_pos, &lbs_pos, &path_angles, &path_coord);

    arma::mat M = {5.0, 5.0, 5.0};
    CHECK(arma::approx_equal(fbs_pos, M.t(), "absdiff", 1e-14));
    CHECK(arma::approx_equal(lbs_pos, M.t(), "absdiff", 1e-14));

    M = {10.0 * std::sqrt(3.0)};
    CHECK(arma::approx_equal(path_length, M.col(0), "absdiff", 1e-14));

    double pi = 3.141592653589793;
    double el = std::asin(1.0 / std::sqrt(3.0));
    M = {0.25 * pi, el, -0.75 * pi, -el};
    CHECK(arma::approx_equal(path_angles, M, "absdiff", 1e-14));

    M = {{0.0, 10.0}, {0.0, 10.0}, {0.0, 10.0}};
    CHECK(arma::approx_equal(path_coord[0], M, "absdiff", 1e-14));

    // Reverse LOS path
    quadriga_lib::coord2path({Tx, Ty, Tz}, {Rx, Ry, Rz}, n_interact, interact_coord,
                             &path_length, &fbs_pos, &lbs_pos, &path_angles, &path_coord, "reverse");

    M = {5.0, 5.0, 5.0};
    CHECK(arma::approx_equal(fbs_pos, M.t(), "absdiff", 1e-14));
    CHECK(arma::approx_equal(lbs_pos, M.t(), "absdiff", 1e-14));

    M = {10.0 * std::sqrt(3.0)};
    CHECK(arma::approx_equal(path_length, M.col(0), "absdiff", 1e-14));

    M = {-0.75 * pi, -el, 0.25 * pi, el};
    CHECK(arma::approx_equal(path_angles, M, "absdiff", 1e-14));

    // Forward path
    Rx = 10.0, Ry = 0.0, Rz = 0.0;
    n_interact = {2};
    interact_coord = {{2.0, 8.0}, {2.0, 2.0}, {2.0, 2.0}};

    M = {{10.0, 0.0}, {10.0, 0.0}, {10.0, 0.0}};
    CHECK(arma::approx_equal(path_coord[0], M, "absdiff", 1e-14));

    quadriga_lib::coord2path({Tx, Ty, Tz}, {Rx, Ry, Rz}, n_interact, interact_coord,
                             &path_length, &fbs_pos, &lbs_pos, &path_angles, &path_coord);

    M = {2.0, 2.0, 2.0};
    CHECK(arma::approx_equal(fbs_pos, M.t(), "absdiff", 1e-14));

    M = {8.0, 2.0, 2.0};
    CHECK(arma::approx_equal(lbs_pos, M.t(), "absdiff", 1e-14));

    M = {6.0 + 4.0 * std::sqrt(3.0)};
    CHECK(arma::approx_equal(path_length, M.col(0), "absdiff", 1e-14));

    M = {0.25 * pi, el, 0.75 * pi, el};
    CHECK(arma::approx_equal(path_angles, M, "absdiff", 1e-14));

    M = {{0.0, 2.0, 8.0, 10.0}, {0.0, 2.0, 2.0, 0.0}, {0.0, 2.0, 2.0, 0.0}};
    CHECK(arma::approx_equal(path_coord[0], M, "absdiff", 1e-14));

    // Reverse path

    quadriga_lib::coord2path({Tx, Ty, Tz}, {Rx, Ry, Rz}, n_interact, interact_coord,
                             &path_length, &fbs_pos, &lbs_pos, &path_angles, &path_coord, "reverse");

    M = {8.0, 2.0, 2.0};
    CHECK(arma::approx_equal(fbs_pos, M.t(), "absdiff", 1e-14));

    M = {2.0, 2.0, 2.0};
    CHECK(arma::approx_equal(lbs_pos, M.t(), "absdiff", 1e-14));

    M = {6.0 + 4.0 * std::sqrt(3.0)};
    CHECK(arma::approx_equal(path_length, M.col(0), "absdiff", 1e-14));

    M = {0.75 * pi, el, 0.25 * pi, el};
    CHECK(arma::approx_equal(path_angles, M, "absdiff", 1e-14));

    M = {{10.0, 8.0, 2.0, 0.0}, {0.0, 2.0, 2.0, 0.0}, {0.0, 2.0, 2.0, 0.0}};
    CHECK(arma::approx_equal(path_coord[0], M, "absdiff", 1e-14));
}

TEST_CASE("Quadriga tools - coord2path interaction count sum does not wrap at 32 bits")
{
    // The two counts add up to 2^32 + 6; a 32-bit sum would wrap to 6 and accept 6 columns
    arma::u32_vec n_interact = {0xFFFFFFFFu, 7u};
    arma::mat interact_coord(3, 6, arma::fill::ones);
    arma::vec path_length;
    arma::mat fbs_pos, lbs_pos, path_angles;
    std::vector<arma::mat> path_coord;

    CHECK_THROWS_AS(quadriga_lib::coord2path({0.0, 0.0, 0.0}, {10.0, 0.0, 0.0}, n_interact, interact_coord,
                                             &path_length, &fbs_pos, &lbs_pos, &path_angles, &path_coord),
                    std::invalid_argument);
}

TEST_CASE("Quadriga tools - Rotation matrix")
{
    arma::mat ori(3, 2);
    ori.col(0) = {0.0, 0.0, 1.5708}; // bank, tilt, head
    ori.col(1) = {0.1, 0.2, 0.3};
    arma::cube R;
    quadriga_lib::calc_rotation_matrix(arma::cube(ori.memptr(), 3, 2, 1, false, true), R);
    CHECK(R.n_rows == 9);
    CHECK(R.n_cols == 2);
    CHECK(R.n_slices == 1);

    // The transpose swaps rows and columns of each 3x3 matrix
    arma::cube Rt;
    quadriga_lib::calc_rotation_matrix(arma::cube(ori.memptr(), 3, 2, 1, false, true), Rt, "transpose");
    CHECK(arma::approx_equal(arma::reshape(Rt.slice(0).col(1), 3, 3), arma::reshape(R.slice(0).col(1), 3, 3).t(), "absdiff", 1e-14));

    // Single precision, the output is written in place when it has the right size
    arma::fcube Rf(9, 1, 1, arma::fill::zeros);
    const float *p_Rf = Rf.memptr();
    quadriga_lib::calc_rotation_matrix(arma::fcube(arma::fvec{0.0f, 0.0f, 1.5708f}.memptr(), 3, 1, 1), Rf);
    CHECK(Rf.memptr() == p_Rf);
    CHECK(std::abs(Rf(1, 0, 0) - 1.0f) < 1e-4f); // x-axis turned onto y

    // The output cannot be the input
    arma::cube O(3, 1, 1, arma::fill::zeros);
    CHECK_THROWS_AS(quadriga_lib::calc_rotation_matrix(O, O), std::invalid_argument);
    CHECK_THROWS_WITH(quadriga_lib::calc_rotation_matrix(arma::cube(ori.memptr(), 3, 2, 1, false, true), Rt, "nosuchflag"),
                      "Input 'flags' has the unknown flag 'nosuchflag'; allowed: 'transpose'.");
}

TEST_CASE("Quadriga tools - coord2path example")
{
    arma::u32_vec n_interact = {0, 1};
    arma::mat interact(3, 1);
    interact.col(0) = {5.0, 0.0, 2.0};

    arma::vec lengths;
    arma::mat fbs, lbs;
    arma::mat angles;
    std::vector<arma::mat> coords;

    quadriga_lib::coord2path<double>(
        {0.0, 0.0, 0.0},  {// TX at origin
        10.0, 0.0, 0.0}, // RX at x = 10 m
        n_interact, interact, &lengths, &fbs, &lbs, &angles, &coords, "reverse");

    arma::mat T = {{10, 0}, {0, 0}, {0, 0}};
    CHECK(arma::approx_equal(coords[0], T, "absdiff", 1e-12));

    T = {{10, 5, 0}, {0, 0, 0}, {0, 2, 0}};
    CHECK(arma::approx_equal(coords[1], T, "absdiff", 1e-12));
}

TEST_CASE("Quadriga tools - Point cloud split of identical points")
{
    // A failed split returns a negative value, leaves the outputs unchanged, and does not leak
    arma::mat points(1000, 3, arma::fill::ones);
    arma::mat pointsA = {{1.0, 2.0, 3.0}}, pointsB = {{4.0, 5.0, 6.0}};
    arma::mat A0 = pointsA, B0 = pointsB;

    int res = quadriga_lib::point_cloud_split(points, pointsA, pointsB);
    CHECK(res < 0);
    CHECK(arma::approx_equal(pointsA, A0, "absdiff", 0.0));
    CHECK(arma::approx_equal(pointsB, B0, "absdiff", 0.0));

    for (int axis = 1; axis <= 3; ++axis)
        CHECK(quadriga_lib::point_cloud_split(points, pointsA, pointsB, axis) == -axis);
}

TEST_CASE("Quadriga tools - Subdivision count too large")
{
    // n_div^2 wraps to 0 in 64 bits for n_div = 2^32; the output count must be checked before any allocation
    arma::mat t = {{0, 0, 0, 1, 0, 0, 0, 1, 0}}, out;
    CHECK_THROWS_AS(quadriga_lib::subdivide_triangles(1ULL << 32, t, out), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::subdivide_triangles(arma::uword(-1), t, out), std::invalid_argument);
    CHECK(out.n_elem == 0);

    // 2^60 * 9 values fit into 64 bits but not into memory: an allocation error, no crash
    CHECK_THROWS(quadriga_lib::subdivide_triangles(1ULL << 30, t, out));

    arma::mat center;
    CHECK_THROWS_AS(quadriga_lib::icosphere<double>(1ULL << 32, 1.0, center), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::icosphere<double>(arma::uword(-1), 1.0, center), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::icosphere<double>(1ULL << 29, 1.0, center), std::invalid_argument); // 20 * 2^58 * 9
    CHECK(center.n_elem == 0);

    CHECK_THROWS_AS(quadriga_lib::cube<double>({1.0}, {}, {}, 1ULL << 32), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::plane<double>({1.0}, {}, {}, 1ULL << 32), std::invalid_argument);
}

TEST_CASE("subdivide_triangles - outputs that alias inputs")
{
    arma::mat t = {{0, 0, 0, 1, 0, 0, 0, 1, 0}, {1, 2, 3, 4, 5, 7, -1, 0, 2}}, out;
    arma::uvec mtl = {3, 5}, mtl_out;
    CHECK_NOTHROW(quadriga_lib::subdivide_triangles(3, t, out, mtl, &mtl_out));

    // An output that is its own input is rejected before anything is written
    arma::mat t2 = t;
    arma::uvec mtl2 = mtl;
    CHECK_THROWS_AS(quadriga_lib::subdivide_triangles(3, t2, t2, mtl, &mtl_out), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::subdivide_triangles(3, t, out, mtl2, &mtl2), std::invalid_argument);
    CHECK(arma::approx_equal(t2, t, "absdiff", 0.0));
    CHECK(arma::all(mtl2 == mtl));
    CHECK_THROWS_WITH(quadriga_lib::subdivide_triangles(3, arma::mat(), out), "Input 'triangles_in' cannot be empty.");

    // n_div = 1 keeps the size, an output on the memory of the input is rejected as well
    arma::mat view(t2.memptr(), t2.n_rows, t2.n_cols, false, true);
    CHECK_THROWS_AS(quadriga_lib::subdivide_triangles(1, t2, view, mtl, &mtl_out), std::invalid_argument);

    // An invalid material list leaves the output untouched
    out.set_size(1, 1);
    out(0, 0) = 9.0;
    arma::uvec bad = {1, 2, 3};
    CHECK_THROWS_AS(quadriga_lib::subdivide_triangles(2, t, out, bad, &mtl_out), std::invalid_argument);
    CHECK(out.n_elem == 1);
}

TEST_CASE("Quadriga tools - Icosphere radius must be finite and positive")
{
    arma::mat center;
    for (double r : {0.0, -1.0, (double)NAN, (double)INFINITY})
    {
        INFO("radius = " << r);
        CHECK_THROWS_AS(quadriga_lib::icosphere<double>(1, r, center), std::invalid_argument);
    }
    arma::fmat center_f;
    CHECK_THROWS_AS(quadriga_lib::icosphere<float>(1, 0.0f, center_f), std::invalid_argument);
    CHECK(quadriga_lib::icosphere<double>(1, 1e-3, center) == 20);
}

TEST_CASE("triangle_mesh_split - outputs that alias inputs")
{
    arma::mat mesh = {{0, 0, 0, 1, 0, 0, 0, 1, 0}, {10, 0, 0, 11, 0, 0, 10, 1, 0}}, A, B;
    arma::Col<int> split_ind;
    CHECK_NOTHROW(quadriga_lib::triangle_mesh_split(mesh, A, B, 1, &split_ind));

    arma::mat m = mesh;
    CHECK_THROWS_AS(quadriga_lib::triangle_mesh_split(m, m, B, 1, &split_ind), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::triangle_mesh_split(m, A, m, 1, &split_ind), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::triangle_mesh_split(m, A, A, 1, &split_ind), std::invalid_argument);
    CHECK(arma::approx_equal(m, mesh, "absdiff", 0.0));

    arma::mat view(m.memptr(), 1, 9, false, true);
    CHECK_THROWS_AS(quadriga_lib::triangle_mesh_split(m, view, B, 1), std::invalid_argument);
}

TEST_CASE("point_cloud_split - outputs that alias inputs")
{
    arma::mat points = {{0, 0, 0}, {1, 0, 0}, {10, 0, 0}}, A, B;
    arma::Col<int> split_ind;
    CHECK_NOTHROW(quadriga_lib::point_cloud_split(points, A, B, 1, &split_ind));

    arma::mat p = points;
    CHECK_THROWS_AS(quadriga_lib::point_cloud_split(p, p, B, 1, &split_ind), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::point_cloud_split(p, A, p, 1, &split_ind), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::point_cloud_split(p, A, A, 1, &split_ind), std::invalid_argument);
    CHECK(arma::approx_equal(p, points, "absdiff", 0.0));

    arma::mat view(p.memptr(), 2, 3, false, true);
    CHECK_THROWS_AS(quadriga_lib::point_cloud_split(p, A, view, 1), std::invalid_argument);
}

TEST_CASE("Quadriga tools - mtl_ind_out is empty without mtl_ind")
{
    arma::mat mesh = quadriga_lib::cube<double>(), mesh_out, triangles_out;
    arma::u32_vec sub_mesh_ind;
    arma::uvec mtl_out = {7, 7, 7};
    quadriga_lib::triangle_mesh_segmentation<double>(mesh, mesh_out, sub_mesh_ind, 4, 1, arma::uvec(), &mtl_out);
    CHECK(mtl_out.n_elem == 0);

    mtl_out = {7, 7};
    quadriga_lib::subdivide_triangles<double>(2, mesh, triangles_out, arma::uvec(), &mtl_out);
    CHECK(mtl_out.n_elem == 0);
}

TEST_CASE("triangle_mesh_segmentation - outputs that alias inputs")
{
    arma::mat mesh = {{0, 0, 0, 1, 0, 0, 0, 1, 0}, {10, 0, 0, 11, 0, 0, 10, 1, 0}, {20, 0, 0, 21, 0, 0, 20, 1, 0}}, meshR;
    arma::u32_vec sub_mesh_ind, mesh_ind;
    arma::uvec mtl = {1, 2, 3}, mtl_out;
    CHECK_NOTHROW(quadriga_lib::triangle_mesh_segmentation(mesh, meshR, sub_mesh_ind, 1, 2, mtl, &mtl_out, &mesh_ind));

    arma::mat m = mesh;
    arma::uvec mt = mtl;
    CHECK_THROWS_AS(quadriga_lib::triangle_mesh_segmentation(m, m, sub_mesh_ind, 1, 2, mtl, &mtl_out), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::triangle_mesh_segmentation(mesh, meshR, sub_mesh_ind, 1, 2, mt, &mt), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::triangle_mesh_segmentation(mesh, meshR, sub_mesh_ind, 1, 2, mtl, &mtl_out, &sub_mesh_ind), std::invalid_argument);
    CHECK(arma::approx_equal(m, mesh, "absdiff", 0.0));
    CHECK(arma::all(mt == mtl));
}

TEST_CASE("point_cloud_segmentation - outputs that alias inputs")
{
    arma::mat points = {{0, 0, 0}, {10, 0, 0}, {20, 0, 0}}, pointsR;
    arma::u32_vec sub_cloud_ind, fwd, rev;
    CHECK_NOTHROW(quadriga_lib::point_cloud_segmentation(points, pointsR, sub_cloud_ind, 1, 2, &fwd, &rev));

    arma::mat p = points;
    CHECK_THROWS_AS(quadriga_lib::point_cloud_segmentation(p, p, sub_cloud_ind, 1, 2), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::point_cloud_segmentation(points, pointsR, sub_cloud_ind, 1, 2, &sub_cloud_ind), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::point_cloud_segmentation(points, pointsR, sub_cloud_ind, 1, 2, &fwd, &fwd), std::invalid_argument);
    CHECK(arma::approx_equal(p, points, "absdiff", 0.0));
}

TEST_CASE("coord2path - outputs that alias inputs")
{
    arma::u32_vec n_interact = {1, 1};
    arma::mat coord = {{1.0, 2.0}, {1.0, 2.0}, {0.0, 1.0}}, c;
    arma::vec path_length;
    arma::mat fbs, lbs, angles;
    std::vector<arma::mat> path_coord;
    CHECK_NOTHROW(quadriga_lib::coord2path({0.0, 0.0, 0.0}, {10.0, 0.0, 0.0}, n_interact, coord, &path_length, &fbs, &lbs, &angles, &path_coord));
    CHECK_THROWS_WITH(quadriga_lib::coord2path({0.0, 0.0, 0.0}, {10.0, 0.0, 0.0}, n_interact, coord, &path_length, &fbs, &lbs, &angles, &path_coord, "bogus"),
                      "Input 'flags' has the unknown flag 'bogus'; allowed: 'reverse'.");

    c = coord;
    CHECK_THROWS_AS(quadriga_lib::coord2path({0.0, 0.0, 0.0}, {10.0, 0.0, 0.0}, n_interact, c, &path_length, &c), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::coord2path({0.0, 0.0, 0.0}, {10.0, 0.0, 0.0}, n_interact, c, &path_length, (arma::mat *)nullptr, (arma::mat *)nullptr, &c), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::coord2path({0.0, 0.0, 0.0}, {10.0, 0.0, 0.0}, n_interact, c, &path_length, &fbs, &fbs), std::invalid_argument);
    CHECK(arma::approx_equal(c, coord, "absdiff", 0.0));

    // The input is an element of the output vector
    std::vector<arma::mat> pc(2);
    pc[0] = coord;
    CHECK_THROWS_AS(quadriga_lib::coord2path({0.0, 0.0, 0.0}, {10.0, 0.0, 0.0}, n_interact, pc[0], (arma::vec *)nullptr, (arma::mat *)nullptr, (arma::mat *)nullptr, (arma::mat *)nullptr, &pc), std::invalid_argument);

    arma::vec view(c.memptr(), 2, false, true);
    CHECK_THROWS_AS(quadriga_lib::coord2path({0.0, 0.0, 0.0}, {10.0, 0.0, 0.0}, n_interact, c, &view), std::invalid_argument);
}

TEST_CASE("subdivide_rays - outputs that alias inputs")
{
    arma::mat orig = {{0.0, 0.0, 0.0}};
    arma::mat trivec = {{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}};
    arma::mat tridir = {{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}};
    arma::mat dest = {{5.0, 5.0, 5.0}};
    arma::mat origN, trivecN, tridirN, destN;
    CHECK_NOTHROW(quadriga_lib::subdivide_rays(orig, trivec, tridir, dest, &origN, &trivecN, &tridirN, &destN));

    arma::mat o = orig, tv = trivec, td = tridir, d = dest;
    CHECK_THROWS_AS(quadriga_lib::subdivide_rays(o, trivec, tridir, dest, &o), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::subdivide_rays(orig, tv, tridir, dest, &origN, &tv), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::subdivide_rays(orig, trivec, td, dest, &origN, &trivecN, &td), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::subdivide_rays(orig, trivec, tridir, d, &origN, &trivecN, &tridirN, &d), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::subdivide_rays(orig, trivec, tridir, dest, &origN, &trivecN, &trivecN), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::subdivide_rays(orig, trivec, tridir, dest, &origN, &trivecN, &tridirN, &origN), std::invalid_argument);
    CHECK(arma::approx_equal(o, orig, "absdiff", 0.0));
    CHECK(arma::approx_equal(d, dest, "absdiff", 0.0));

    arma::mat view(tv.memptr(), 4, 2, false, true);
    CHECK_THROWS_AS(quadriga_lib::subdivide_rays(orig, tv, tridir, {}, &view), std::invalid_argument);
}

TEST_CASE("icosphere - outputs that alias inputs")
{
    arma::mat center, vert, direction;
    arma::vec length;
    CHECK_NOTHROW(quadriga_lib::icosphere<double>(1, 1.0, center, &length, &vert, &direction));
    CHECK_THROWS_AS(quadriga_lib::icosphere<double>(1, 1.0, center, &length, &center), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::icosphere<double>(1, 1.0, center, &length, &vert, &vert), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::icosphere<double>(1, 1.0, center, nullptr, nullptr, &center), std::invalid_argument);
}

TEST_CASE("calc_rotation_matrix - heading, tilt and bank are right-handed (3GPP TR 38.901)")
{
    // Right-handed rotations as in TR 38.901 (bearing, downtilt, slant): heading turns x toward y, a positive tilt
    // turns x down, bank turns y toward z
    const double a = 0.3, c = std::cos(a), s = std::sin(a);
    auto R = [](double b, double t, double h)
    {
        arma::vec o = {b, t, h};
        arma::cube rot;
        quadriga_lib::calc_rotation_matrix(arma::cube(o.memptr(), 3, 1, 1, false, true), rot);
        return arma::mat(arma::reshape(rot.slice(0), 3, 3));
    };
    CHECK(arma::approx_equal(R(0.0, 0.0, a).col(0), arma::vec{c, s, 0.0}, "absdiff", 1e-14));
    CHECK(arma::approx_equal(R(0.0, a, 0.0).col(0), arma::vec{c, 0.0, -s}, "absdiff", 1e-14));
    CHECK(arma::approx_equal(R(a, 0.0, 0.0).col(1), arma::vec{0.0, c, s}, "absdiff", 1e-14));
}

TEST_CASE("Quadriga tools - coord2path and combine_irs_coord position shapes")
{
    // Positions: [3, 1] and [1, 3] give the same result; other sizes throw before any output is written
    using Catch::Matchers::ContainsSubstring;
    const arma::mat bad[] = {arma::mat(2, 1, arma::fill::zeros), arma::mat(4, 1, arma::fill::zeros), arma::mat(),
                             arma::mat(3, 3, arma::fill::zeros)};
    const arma::u32_vec n_interact = {1, 0};
    const arma::mat coord = arma::mat({4.0, 3.0, 2.0}).t();
    const arma::mat tx = arma::vec{0.0, 0.0, 1.0}, rx = arma::vec{10.0, 0.0, 1.0};

    arma::vec len, len_row;
    arma::mat fbs, fbs_row, ang, ang_row;
    quadriga_lib::coord2path<double>(tx, rx, n_interact, coord, &len, &fbs, nullptr, &ang);
    quadriga_lib::coord2path<double>(arma::mat(tx.t()), arma::mat(rx.t()), n_interact, coord, &len_row, &fbs_row, nullptr, &ang_row);
    CHECK(arma::approx_equal(len, len_row, "absdiff", 0.0));
    CHECK(arma::approx_equal(fbs, fbs_row, "absdiff", 0.0));
    CHECK(arma::approx_equal(ang, ang_row, "absdiff", 0.0));
    for (const arma::mat &b : bad)
    {
        arma::vec l = len;
        CHECK_THROWS_WITH(quadriga_lib::coord2path(b, rx, n_interact, coord, &l), ContainsSubstring("Input 'tx_pos' must have 3 elements"));
        CHECK_THROWS_WITH(quadriga_lib::coord2path(tx, b, n_interact, coord, &l), ContainsSubstring("Input 'rx_pos' must have 3 elements"));
        CHECK(arma::approx_equal(l, len, "absdiff", 0.0));
    }

    const arma::u32_vec n1 = {1}, n2 = {0};
    const arma::mat c1 = coord, c2(3, 0), irs = arma::vec{5.0, 5.0, 1.0};
    arma::u32_vec n_out, n_out_row;
    arma::mat c_out, c_out_row;
    quadriga_lib::combine_irs_coord(irs, n1, c1, n2, c2, n_out, c_out);
    quadriga_lib::combine_irs_coord(arma::mat(irs.t()), n1, c1, n2, c2, n_out_row, c_out_row);
    CHECK(arma::all(n_out == n_out_row));
    CHECK(arma::approx_equal(c_out, c_out_row, "absdiff", 0.0));
    for (const arma::mat &b : bad)
    {
        arma::mat c = c_out;
        CHECK_THROWS_WITH(quadriga_lib::combine_irs_coord(b, n1, c1, n2, c2, n_out, c), ContainsSubstring("Input 'irs_pos' must have 3 elements"));
        CHECK(arma::approx_equal(c, c_out, "absdiff", 0.0));
    }
}
