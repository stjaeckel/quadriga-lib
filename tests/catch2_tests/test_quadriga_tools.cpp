// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Pins down the geometry helpers of quadriga_tools.hpp: interp_2D, interp_1D, icosphere, subdivide_triangles, the
// segmentation of meshes and point clouds, subdivide_rays, coord2path, combine_irs_coord and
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
    arma::fmat center, trivec, tridir;
    arma::fvec length;

    // Number of subdivisions cannot be zero
    REQUIRE_THROWS_AS(quadriga_lib::icosphere<float>(0, 1.0), std::invalid_argument);
    REQUIRE_THROWS_WITH(quadriga_lib::icosphere<float>(1, 1.0, "nosuchflag"),
                        "Input 'flags' has the unknown flag 'nosuchflag'; allowed: 'xyz'.");

    // Defaults: n_div = 1, radius = 1, double
    arma::mat mesh_default = quadriga_lib::icosphere();
    CHECK(mesh_default.n_rows == 20);
    CHECK(mesh_default.n_cols == 9);

    arma::fmat mesh = quadriga_lib::icosphere<float>(1, 1.0, {}, &center, &length);
    CHECK(mesh.n_rows == 20);
    arma::fvec sumRow = arma::sqrt(sum(arma::abs(pow(center, 2)), 1));
    CHECK(arma::approx_equal(length, sumRow, "absdiff", 2e-7));

    mesh = quadriga_lib::icosphere<float>(2, 1.0, {}, &center, &length);
    CHECK(mesh.n_rows == 80);
    sumRow = arma::sqrt(sum(arma::abs(pow(center, 2)), 1));
    CHECK(arma::approx_equal(length, sumRow, "absdiff", 2e-7));

    mesh = quadriga_lib::icosphere<float>(2, 1.0, {}, &center, &length, &trivec);
    arma::fvec squaredSum = arma::sum(arma::square(arma::abs(center + trivec.cols(0, 2))), 1);
    auto test = arma::fvec(80, arma::fill::ones);
    CHECK(arma::approx_equal(squaredSum, test, "absdiff", 2e-7));

    squaredSum = sum(arma::square(arma::abs(center + trivec.cols(3, 5))), 1);
    CHECK(arma::approx_equal(squaredSum, test, "absdiff", 2e-7));

    squaredSum = sum(arma::square(arma::abs(center + trivec.cols(6, 8))), 1);
    CHECK(arma::approx_equal(squaredSum, test, "absdiff", 2e-7));

    mesh = quadriga_lib::icosphere<float>(2, 2.0, {}, &center, &length, &trivec, &tridir);
    CHECK(tridir.n_rows == 80);
    CHECK(tridir.n_cols == 6);

    test = 4.0 * test;
    squaredSum = sum(arma::square(arma::abs(center + trivec.cols(6, 8))), 1);
    CHECK(arma::approx_equal(squaredSum, test, "absdiff", 5e-7));

    bool allElementsWithinRange = arma::all(arma::vectorise(arma::abs(tridir)) <= arma::datum::pi);
    CHECK(allElementsWithinRange);

    quadriga_lib::icosphere<float>(2, 2.0, "xyz", &center, &length, &trivec, &tridir);
    test.ones(80);

    arma::fvec x = tridir.col(0) % tridir.col(0) +
                   tridir.col(1) % tridir.col(1) +
                   tridir.col(2) % tridir.col(2);

    CHECK(arma::approx_equal(x, test, "absdiff", 2e-7));

    x = tridir.col(3) % tridir.col(3) +
        tridir.col(4) % tridir.col(4) +
        tridir.col(5) % tridir.col(5);

    CHECK(arma::approx_equal(x, test, "absdiff", 2e-7));

    x = tridir.col(6) % tridir.col(6) +
        tridir.col(7) % tridir.col(7) +
        tridir.col(8) % tridir.col(8);

    CHECK(arma::approx_equal(x, test, "absdiff", 2e-7));
}

// The returned mesh holds the absolute vertex coordinates: every vertex lies on the sphere, the face normal (cross
// product in vertex order) points away from the origin, the mesh minus the face center gives trivec, and the norm of
// center gives length. Oracles: the radius and the geometry of a convex polyhedron around the origin.
template <typename dtype>
static void check_icosphere_mesh(arma::uword n_div, double radius, double rel_tol)
{
    arma::Mat<dtype> center, trivec;
    arma::Col<dtype> length;
    arma::Mat<dtype> mesh = quadriga_lib::icosphere<dtype>(n_div, radius, {}, &center, &length, &trivec);
    const arma::uword n_faces = 20 * n_div * n_div;
    REQUIRE(mesh.n_rows == n_faces);
    REQUIRE(mesh.n_cols == 9);

    const arma::mat M = arma::conv_to<arma::mat>::from(mesh);
    double max_radius_err = 0.0, min_normal_dot = 1.0;
    for (arma::uword i = 0; i < n_faces; ++i)
    {
        for (arma::uword v = 0; v < 3; ++v)
        {
            const double r = std::sqrt(M(i, 3 * v) * M(i, 3 * v) + M(i, 3 * v + 1) * M(i, 3 * v + 1) + M(i, 3 * v + 2) * M(i, 3 * v + 2));
            max_radius_err = std::max(max_radius_err, std::abs(r - radius) / radius);
        }
        const arma::vec3 v1 = {M(i, 0), M(i, 1), M(i, 2)}, v2 = {M(i, 3), M(i, 4), M(i, 5)}, v3 = {M(i, 6), M(i, 7), M(i, 8)};
        const arma::vec3 n = arma::normalise(arma::cross(v2 - v1, v3 - v1));
        const arma::vec3 centroid = (v1 + v2 + v3) / 3.0;
        min_normal_dot = std::min(min_normal_dot, arma::dot(n, arma::normalise(centroid)));
    }
    CHECK(max_radius_err < rel_tol);
    CHECK(min_normal_dot > 0.9); // outward; faces of an icosphere are nearly perpendicular to the radius

    // mesh - [center, center, center] = trivec, within the rounding of dtype at the scale of the radius
    arma::Mat<dtype> diff = mesh - arma::join_rows(center, center, center);
    CHECK(arma::approx_equal(diff, trivec, "absdiff", dtype(rel_tol * radius)));

    // length = norm of center
    arma::Col<dtype> norm_center = arma::sqrt(arma::sum(arma::square(center), 1));
    CHECK(arma::approx_equal(length, norm_center, "absdiff", dtype(rel_tol * radius)));
}

TEST_CASE("icosphere - returned mesh lies on the sphere with outward faces")
{
    check_icosphere_mesh<double>(1, 1.0, 1e-12);
    check_icosphere_mesh<double>(3, 2.5, 1e-12);
    check_icosphere_mesh<float>(1, 1.0, 1e-6);
    check_icosphere_mesh<float>(3, 2.5, 1e-6);

    // All outputs requested together or the mesh alone give the same mesh
    arma::mat center, trivec, tridir;
    arma::vec length;
    arma::mat mesh_all = quadriga_lib::icosphere<double>(2, 1.5, "xyz", &center, &length, &trivec, &tridir);
    arma::mat mesh_alone = quadriga_lib::icosphere<double>(2, 1.5);
    CHECK(arma::approx_equal(mesh_all, mesh_alone, "absdiff", 1e-12));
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
    arma::uvec mtl_ind_sub;
    arma::fmat cube_sub = quadriga_lib::subdivide_triangles(cube, 3, mtl_ind, &mtl_ind_sub);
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

    arma::fmat pointsR;
    arma::u32_vec sub_cloud_ind, forward_ind, reverse_ind;

    // One split, along the longest axis (y, 100 m): the points at y = -50 m first, then those at y = 50 m
    size_t n_sub = quadriga_lib::point_cloud_segmentation(points, pointsR, sub_cloud_ind, 8);
    CHECK(n_sub == 2);
    CHECK(arma::all(sub_cloud_ind == arma::u32_vec({0, 8})));
    CHECK(arma::approx_equal(pointsR, points, "absdiff", 1e-14));

    points.col(1) *= 0.1f;

    n_sub = quadriga_lib::point_cloud_segmentation(points, pointsR, sub_cloud_ind, 4, 5,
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

    quadriga_lib::icosphere<float>(2, 2.0, {}, &orig, nullptr, &trivec, &tridir);

    arma::Mat<float> origN;
    arma::Mat<float> trivecN;
    arma::Mat<float> tridirN;

    // No index given
    auto n_rayN = quadriga_lib::subdivide_rays<float>(orig, trivec, tridir, {}, {}, &origN, &trivecN, &tridirN);
    CHECK(n_rayN == 4 * orig.n_rows);

    // Empty index
    arma::u32_vec index;
    n_rayN = quadriga_lib::subdivide_rays<float>(orig, trivec, tridir, {}, {}, &origN, &trivecN, &tridirN, nullptr, index);
    CHECK(n_rayN == 4 * orig.n_rows);

    // Select two beams
    index = {2, 1};
    n_rayN = quadriga_lib::subdivide_rays<float>(orig, trivec, tridir, {}, {}, &origN, &trivecN, &tridirN, nullptr, index);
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
    n_rayN = quadriga_lib::subdivide_rays<float>(orig, trivec, tridir, {}, dest, &origN, &trivecN, &tridirN, &destN, index);

    CHECK(n_rayN == 4);
    CHECK_THROWS_WITH(quadriga_lib::subdivide_rays<float>(orig, trivec, tridir, "bogus", dest, &origN, &trivecN, &tridirN, &destN, index),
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
                             {}, &path_length, &fbs_pos, &lbs_pos, &path_angles, &path_coord);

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
                             "reverse", &path_length, &fbs_pos, &lbs_pos, &path_angles, &path_coord);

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
                             {}, &path_length, &fbs_pos, &lbs_pos, &path_angles, &path_coord);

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
                             "reverse", &path_length, &fbs_pos, &lbs_pos, &path_angles, &path_coord);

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
                                             {}, &path_length, &fbs_pos, &lbs_pos, &path_angles, &path_coord),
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
        n_interact, interact, "reverse", &lengths, &fbs, &lbs, &angles, &coords);

    arma::mat T = {{10, 0}, {0, 0}, {0, 0}};
    CHECK(arma::approx_equal(coords[0], T, "absdiff", 1e-12));

    T = {{10, 5, 0}, {0, 0, 0}, {0, 2, 0}};
    CHECK(arma::approx_equal(coords[1], T, "absdiff", 1e-12));
}

TEST_CASE("point_cloud_segmentation - identical points stay in one sub-cloud")
{
    // No plane separates the 1000 identical points, so their sub-cloud stays larger than 'target_size'
    arma::mat points(1000, 3, arma::fill::ones), points_out;
    arma::u32_vec sub_cloud_ind, forward_ind;
    CHECK(quadriga_lib::point_cloud_segmentation(points, points_out, sub_cloud_ind, 10, 1, &forward_ind) == 1);
    CHECK(arma::all(sub_cloud_ind == arma::u32_vec({0})));
    CHECK(arma::approx_equal(points_out, points, "absdiff", 0.0));
    CHECK(arma::all(forward_ind == arma::regspace<arma::u32_vec>(1, 1000)));

    // With 1000 others at x = 2 m, the first split separates the two groups
    const arma::mat both = arma::join_cols(points, arma::join_rows(2.0 * arma::ones(1000), arma::ones(1000, 2)));
    CHECK(quadriga_lib::point_cloud_segmentation(both, points_out, sub_cloud_ind, 10) == 2);
    CHECK(arma::all(sub_cloud_ind == arma::u32_vec({0, 1000})));
    CHECK(arma::approx_equal(points_out, both, "absdiff", 0.0));
}

TEST_CASE("triangle_mesh_segmentation - faces that cross a split plane stay whole and no face is lost")
{
    // 200 triangles, 5 m wide and 1 m apart along x: every plane x = const inside the mesh crosses some of them
    arma::mat mesh(200, 9), mesh_out;
    for (arma::uword i = 0; i < mesh.n_rows; ++i)
    {
        const double x = (double)((i * 77) % 200); // shuffled order
        mesh.row(i) = arma::rowvec({x, 0.0, 0.0, x + 5.0, 0.0, 0.0, x, 1.0, 0.1 * x});
    }
    arma::u32_vec sub_mesh_ind, mesh_ind;
    const arma::uword n_sub = quadriga_lib::triangle_mesh_segmentation(mesh, mesh_out, sub_mesh_ind, 16, 8, {}, nullptr, &mesh_ind);
    CHECK(n_sub >= 13); // at most 16 faces each
    REQUIRE(mesh_out.n_cols == 9);
    REQUIRE(mesh_ind.n_elem == mesh_out.n_rows);

    const arma::uvec rows = arma::find(mesh_ind); // without padding
    const arma::uvec in_mesh = arma::conv_to<arma::uvec>::from(mesh_ind.elem(rows)) - 1;
    REQUIRE(rows.n_elem == mesh.n_rows);
    CHECK(arma::all(arma::sort(in_mesh) == arma::regspace<arma::uvec>(0, 199))); // each face once
    CHECK(arma::approx_equal(mesh_out.rows(rows), mesh.rows(in_mesh), "absdiff", 0.0));
}

TEST_CASE("Quadriga tools - Subdivision count too large")
{
    // n_div^2 wraps to 0 in 64 bits for n_div = 2^32; the output count must be checked before any allocation
    arma::mat t = {{0, 0, 0, 1, 0, 0, 0, 1, 0}};
    CHECK_THROWS_AS(quadriga_lib::subdivide_triangles(t, 1ULL << 32), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::subdivide_triangles(t, arma::uword(-1)), std::invalid_argument);

    // 2^60 * 9 values fit into 64 bits but not into memory: an allocation error, no crash
    CHECK_THROWS(quadriga_lib::subdivide_triangles(t, 1ULL << 30));

    arma::mat center;
    CHECK_THROWS_AS(quadriga_lib::icosphere<double>(1ULL << 32, 1.0, {}, &center), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::icosphere<double>(arma::uword(-1), 1.0, {}, &center), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::icosphere<double>(1ULL << 29, 1.0, {}, &center), std::invalid_argument); // 20 * 2^58 * 9
    CHECK(center.n_elem == 0);

    CHECK_THROWS_AS(quadriga_lib::cube<double>({1.0}, {}, {}, 1ULL << 32), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::plane<double>({1.0}, {}, {}, 1ULL << 32), std::invalid_argument);
}

TEST_CASE("subdivide_triangles - outputs that alias inputs")
{
    arma::mat t = {{0, 0, 0, 1, 0, 0, 0, 1, 0}, {1, 2, 3, 4, 5, 7, -1, 0, 2}};
    arma::uvec mtl = {3, 5}, mtl_out;
    CHECK_NOTHROW(quadriga_lib::subdivide_triangles(t, 3, mtl, &mtl_out));

    // A material output that is its own input is rejected before anything is written
    arma::uvec mtl2 = mtl;
    CHECK_THROWS_AS(quadriga_lib::subdivide_triangles(t, 3, mtl2, &mtl2), std::invalid_argument);
    CHECK(arma::all(mtl2 == mtl));
    CHECK_THROWS_WITH(quadriga_lib::subdivide_triangles(arma::mat(), 3), "Input 'mesh' cannot be empty.");
    CHECK_THROWS_WITH(quadriga_lib::subdivide_triangles(t, 0), "Input 'n_div' cannot be 0.");

    // An invalid material list leaves the material output untouched
    mtl_out = {9};
    arma::uvec bad = {1, 2, 3};
    CHECK_THROWS_AS(quadriga_lib::subdivide_triangles(t, 2, bad, &mtl_out), std::invalid_argument);
    CHECK(mtl_out.n_elem == 1);
}

// The subdivided mesh covers the input exactly: n_div^2 triangles per input triangle, the same total area per input
// triangle (closed form |(v2 - v1) x (v3 - v1)| / 2), and the material of the parent repeated for its children.
// Oracle: the triangle area formula.
template <typename dtype>
static void check_subdivide_triangles_area(arma::uword n_div, double tol)
{
    arma::Mat<dtype> mesh = {{0, 0, 0, 2, 0, 0, 0, 3, 0},           // right triangle in the xy-plane, area 3
                             {1, 2, 3, 4, 5, 7, -1, 0, 2},          // general triangle
                             {0, 0, 1, 0, 1, 1, 0, 0, 4}};          // triangle in the yz-plane, area 1.5
    arma::uvec mtl = {4, 0, 2}, mtl_out;
    arma::Mat<dtype> out = quadriga_lib::subdivide_triangles(mesh, n_div, mtl, &mtl_out);
    const arma::uword n_sub = n_div * n_div;
    REQUIRE(out.n_rows == mesh.n_rows * n_sub);
    REQUIRE(out.n_cols == 9);
    REQUIRE(mtl_out.n_elem == out.n_rows);

    auto area = [](const arma::rowvec &r)
    {
        const arma::vec3 a = {r(3) - r(0), r(4) - r(1), r(5) - r(2)}, b = {r(6) - r(0), r(7) - r(1), r(8) - r(2)};
        return 0.5 * arma::norm(arma::cross(a, b));
    };
    const arma::mat M = arma::conv_to<arma::mat>::from(mesh), O = arma::conv_to<arma::mat>::from(out);
    for (arma::uword i = 0; i < M.n_rows; ++i)
    {
        INFO("triangle " << i << ", n_div " << n_div);
        const double a_in = area(M.row(i));
        double a_out = 0.0;
        for (arma::uword k = 0; k < n_sub; ++k)
        {
            const arma::uword j = i * n_sub + k;
            a_out += area(O.row(j));
            CHECK(mtl_out(j) == mtl(i));
        }
        CHECK(std::abs(a_out - a_in) < tol * a_in);
    }
}

TEST_CASE("subdivide_triangles - the subdivided mesh has the area of the input")
{
    check_subdivide_triangles_area<double>(1, 1e-12);
    check_subdivide_triangles_area<double>(3, 1e-12);
    check_subdivide_triangles_area<float>(4, 1e-5);

    // The material output is empty without material input, and not requested it does not change the mesh
    arma::mat mesh = quadriga_lib::cube<double>();
    arma::uvec mtl_out;
    arma::mat a = quadriga_lib::subdivide_triangles(mesh, 2, {}, &mtl_out), b = quadriga_lib::subdivide_triangles(mesh, 2);
    CHECK(mtl_out.n_elem == 0);
    CHECK(arma::approx_equal(a, b, "absdiff", 1e-12));
}

TEST_CASE("Quadriga tools - Icosphere radius must be finite and positive")
{
    arma::mat center;
    for (double r : {0.0, -1.0, (double)NAN, (double)INFINITY})
    {
        INFO("radius = " << r);
        CHECK_THROWS_AS(quadriga_lib::icosphere<double>(1, r, {}, &center), std::invalid_argument);
    }
    arma::fmat center_f;
    CHECK_THROWS_AS(quadriga_lib::icosphere<float>(1, 0.0f, {}, &center_f), std::invalid_argument);
    CHECK(quadriga_lib::icosphere<double>(1, 1e-3, {}, &center).n_rows == 20);
}

TEST_CASE("Quadriga tools - mtl_ind_out is empty without mtl_ind")
{
    arma::mat mesh = quadriga_lib::cube<double>(), mesh_out, triangles_out;
    arma::u32_vec sub_mesh_ind;
    arma::uvec mtl_out = {7, 7, 7};
    quadriga_lib::triangle_mesh_segmentation<double>(mesh, mesh_out, sub_mesh_ind, 4, 1, arma::uvec(), &mtl_out);
    CHECK(mtl_out.n_elem == 0);

    mtl_out = {7, 7};
    triangles_out = quadriga_lib::subdivide_triangles<double>(mesh, 2, {}, &mtl_out);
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
    CHECK_NOTHROW(quadriga_lib::coord2path({0.0, 0.0, 0.0}, {10.0, 0.0, 0.0}, n_interact, coord, {}, &path_length, &fbs, &lbs, &angles, &path_coord));
    CHECK_THROWS_WITH(quadriga_lib::coord2path({0.0, 0.0, 0.0}, {10.0, 0.0, 0.0}, n_interact, coord, "bogus", &path_length, &fbs, &lbs, &angles, &path_coord),
                      "Input 'flags' has the unknown flag 'bogus'; allowed: 'reverse'.");

    c = coord;
    CHECK_THROWS_AS(quadriga_lib::coord2path({0.0, 0.0, 0.0}, {10.0, 0.0, 0.0}, n_interact, c, {}, &path_length, &c), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::coord2path({0.0, 0.0, 0.0}, {10.0, 0.0, 0.0}, n_interact, c, {}, &path_length, (arma::mat *)nullptr, (arma::mat *)nullptr, &c), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::coord2path({0.0, 0.0, 0.0}, {10.0, 0.0, 0.0}, n_interact, c, {}, &path_length, &fbs, &fbs), std::invalid_argument);
    CHECK(arma::approx_equal(c, coord, "absdiff", 0.0));

    // The input is an element of the output vector
    std::vector<arma::mat> pc(2);
    pc[0] = coord;
    CHECK_THROWS_AS(quadriga_lib::coord2path({0.0, 0.0, 0.0}, {10.0, 0.0, 0.0}, n_interact, pc[0], {}, (arma::vec *)nullptr, (arma::mat *)nullptr, (arma::mat *)nullptr, (arma::mat *)nullptr, &pc), std::invalid_argument);

    arma::vec view(c.memptr(), 2, false, true);
    CHECK_THROWS_AS(quadriga_lib::coord2path({0.0, 0.0, 0.0}, {10.0, 0.0, 0.0}, n_interact, c, {}, &view), std::invalid_argument);
}

TEST_CASE("subdivide_rays - outputs that alias inputs")
{
    arma::mat orig = {{0.0, 0.0, 0.0}};
    arma::mat trivec = {{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}};
    arma::mat tridir = {{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}};
    arma::mat dest = {{5.0, 5.0, 5.0}};
    arma::mat origN, trivecN, tridirN, destN;
    CHECK_NOTHROW(quadriga_lib::subdivide_rays(orig, trivec, tridir, {}, dest, &origN, &trivecN, &tridirN, &destN));

    arma::mat o = orig, tv = trivec, td = tridir, d = dest;
    CHECK_THROWS_AS(quadriga_lib::subdivide_rays(o, trivec, tridir, {}, dest, &o), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::subdivide_rays(orig, tv, tridir, {}, dest, &origN, &tv), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::subdivide_rays(orig, trivec, td, {}, dest, &origN, &trivecN, &td), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::subdivide_rays(orig, trivec, tridir, {}, d, &origN, &trivecN, &tridirN, &d), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::subdivide_rays(orig, trivec, tridir, {}, dest, &origN, &trivecN, &trivecN), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::subdivide_rays(orig, trivec, tridir, {}, dest, &origN, &trivecN, &tridirN, &origN), std::invalid_argument);
    CHECK(arma::approx_equal(o, orig, "absdiff", 0.0));
    CHECK(arma::approx_equal(d, dest, "absdiff", 0.0));

    arma::mat view(tv.memptr(), 4, 2, false, true);
    CHECK_THROWS_AS(quadriga_lib::subdivide_rays(orig, tv, tridir, {}, {}, &view), std::invalid_argument);
}

TEST_CASE("icosphere - outputs that alias inputs")
{
    arma::mat center, vert, direction;
    arma::vec length;
    CHECK_NOTHROW(quadriga_lib::icosphere<double>(1, 1.0, {}, &center, &length, &vert, &direction));
    CHECK_THROWS_AS(quadriga_lib::icosphere<double>(1, 1.0, {}, &center, &length, &center), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::icosphere<double>(1, 1.0, {}, &center, &length, &vert, &vert), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::icosphere<double>(1, 1.0, {}, &center, nullptr, nullptr, &center), std::invalid_argument);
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
    quadriga_lib::coord2path<double>(tx, rx, n_interact, coord, {}, &len, &fbs, nullptr, &ang);
    quadriga_lib::coord2path<double>(arma::mat(tx.t()), arma::mat(rx.t()), n_interact, coord, {}, &len_row, &fbs_row, nullptr, &ang_row);
    CHECK(arma::approx_equal(len, len_row, "absdiff", 0.0));
    CHECK(arma::approx_equal(fbs, fbs_row, "absdiff", 0.0));
    CHECK(arma::approx_equal(ang, ang_row, "absdiff", 0.0));
    for (const arma::mat &b : bad)
    {
        arma::vec l = len;
        CHECK_THROWS_WITH(quadriga_lib::coord2path(b, rx, n_interact, coord, {}, &l), ContainsSubstring("Input 'tx_pos' must have 3 elements"));
        CHECK_THROWS_WITH(quadriga_lib::coord2path(tx, b, n_interact, coord, {}, &l), ContainsSubstring("Input 'rx_pos' must have 3 elements"));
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
