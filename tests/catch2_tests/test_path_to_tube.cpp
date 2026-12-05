// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Tests of quadriga_lib::path_to_tube: the tube rings at straight, nearly straight and reversed path points,
// the finiteness of the mesh, and the rejection of non-finite inputs and of outputs that alias inputs.
// Oracle: each ring vertex lies at the tube radius from its path point, in the plane orthogonal to the path
// direction (distance and projection in scalar double math).

#include <catch2/catch_test_macros.hpp>

#include "quadriga_tools.hpp"

#include <cmath>

// Distance of each vertex of ring r (n_edges vertices) from point c, and its projection onto the direction d
static void check_ring(const arma::mat &vert, arma::uword r, arma::uword n_edges, const arma::vec &c, const arma::vec &d,
                       double radius, double tol = 1e-9)
{
    arma::vec dn = d / std::sqrt(d(0) * d(0) + d(1) * d(1) + d(2) * d(2));
    for (arma::uword e = 0; e < n_edges; ++e)
    {
        arma::vec v = vert.col(r * n_edges + e) - c;
        double len = std::sqrt(v(0) * v(0) + v(1) * v(1) + v(2) * v(2));
        double proj = v(0) * dn(0) + v(1) * dn(1) + v(2) * dn(2);
        INFO("ring " << r << ", edge " << e);
        CHECK(std::abs(len - radius) < tol);
        CHECK(std::abs(proj) < tol);
    }
}

TEST_CASE("path_to_tube - straight, nearly straight and reversed paths give finite meshes")
{
    const arma::uword n_edges = 4;
    const double radius = 0.5;
    arma::mat vert, vA, vB;
    arma::umat faces, fA, fB;

    // 3 collinear points along x: same vertices as the two 2-point segments
    arma::mat pc = {{0.0, 10.0, 20.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
    quadriga_lib::path_to_tube<double>(pc, vert, faces, radius, n_edges);
    REQUIRE(vert.n_cols == 3 * n_edges);
    REQUIRE(faces.n_cols == 2 * n_edges);
    CHECK(vert.is_finite());
    arma::mat pA = pc.cols(0, 1), pB = pc.cols(1, 2);
    quadriga_lib::path_to_tube<double>(pA, vA, fA, radius, n_edges);
    quadriga_lib::path_to_tube<double>(pB, vB, fB, radius, n_edges);
    CHECK(arma::approx_equal(vert.cols(0, 2 * n_edges - 1), vA, "absdiff", 1e-12));
    CHECK(arma::approx_equal(vert.cols(2 * n_edges, 3 * n_edges - 1), vB.cols(n_edges, 2 * n_edges - 1), "absdiff", 1e-12));

    // 5 collinear points in an oblique direction, and float precision
    arma::vec d = {1.0, 2.0, 3.0};
    arma::mat po(3, 5);
    for (arma::uword i = 0; i < 5; ++i)
        po.col(i) = arma::vec({1.0, -2.0, 0.5}) + (double)i * 3.0 * d;
    quadriga_lib::path_to_tube<double>(po, vert, faces, radius, n_edges);
    REQUIRE(vert.n_cols == 5 * n_edges);
    CHECK(vert.is_finite());
    for (arma::uword r = 0; r < 5; ++r)
        check_ring(vert, r, n_edges, po.col(r), d, radius);
    arma::fmat pof = arma::conv_to<arma::fmat>::from(po), vf;
    quadriga_lib::path_to_tube<float>(pof, vf, faces, (float)radius, n_edges);
    CHECK(vf.is_finite());

    // A bend of 1e-9 rad at the middle point (the ring there is projected onto the bisecting plane by
    // ray_triangle_intersect, which computes in single precision)
    arma::mat pn = {{0.0, 10.0, 20.0}, {0.0, 0.0, 10.0 * std::sin(1e-9)}, {0.0, 0.0, 0.0}};
    quadriga_lib::path_to_tube<double>(pn, vert, faces, radius, n_edges);
    CHECK(vert.is_finite());
    for (arma::uword r = 0; r < 3; ++r)
        check_ring(vert, r, n_edges, pn.col(r), arma::vec({1.0, 0.0, 0.0}), radius, 1e-6);

    // Reversed path (180 deg turn): the split inserts an extra ring at the turning point
    arma::mat pr = {{0.0, 10.0, 0.0}, {1.0, 1.0, 1.0}, {2.0, 2.0, 2.0}};
    quadriga_lib::path_to_tube<double>(pr, vert, faces, radius, n_edges);
    REQUIRE(vert.n_cols == 4 * n_edges);
    CHECK(vert.is_finite());
    check_ring(vert, 0, n_edges, pr.col(0), arma::vec({1.0, 0.0, 0.0}), radius);
    check_ring(vert, 1, n_edges, pr.col(1), arma::vec({1.0, 0.0, 0.0}), radius);
    check_ring(vert, 2, n_edges, pr.col(1), arma::vec({1.0, 0.0, 0.0}), radius);
    check_ring(vert, 3, n_edges, pr.col(2), arma::vec({1.0, 0.0, 0.0}), radius);

    // Reversal followed by a straight continuation and a normal bend
    arma::mat pm = {{0.0, 10.0, 5.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0, 8.0}, {0.0, 0.0, 0.0, 0.0, 0.0}};
    quadriga_lib::path_to_tube<double>(pm, vert, faces, radius, n_edges);
    CHECK(vert.is_finite());
}

TEST_CASE("path_to_tube - non-finite coordinates or radius throw")
{
    arma::mat vert;
    arma::umat faces;
    const double nan = arma::datum::nan, inf = arma::datum::inf;

    // NaN point after 5 long segments (the merged path no longer fits into in-object storage)
    arma::mat p1 = {{0.0, 1.0, 2.0, 3.0, 4.0, 5.0, nan, 6.0}, {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
    CHECK_THROWS_AS(quadriga_lib::path_to_tube<double>(p1, vert, faces, 0.1, 4), std::invalid_argument);

    // Short path, merged path stored inside the matrix object
    arma::mat p2 = {{0.0, 1.0, 2.0, 3.0, 4.0, nan, 5.0}, {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
    CHECK_THROWS_AS(quadriga_lib::path_to_tube<double>(p2, vert, faces, 0.1, 4), std::invalid_argument);

    // Two neighbouring points at +inf in the same coordinate (inf - inf = NaN)
    arma::fmat p3 = {{0.0f, 1.0f, (float)inf, (float)inf, 2.0f}, {0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
    arma::fmat vf;
    CHECK_THROWS_AS(quadriga_lib::path_to_tube<float>(p3, vf, faces, 0.1f, 4), std::invalid_argument);

    // Non-finite radius
    arma::mat p4 = {{0.0, 1.0, 2.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
    CHECK_THROWS_AS(quadriga_lib::path_to_tube<double>(p4, vert, faces, nan, 4), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::path_to_tube<double>(p4, vert, faces, inf, 4), std::invalid_argument);
}

TEST_CASE("path_to_tube - outputs that alias inputs")
{
    arma::mat path = {{0.0, 1.0, 2.0}, {0.0, 0.0, 1.0}, {0.0, 0.0, 0.0}}, vert;
    arma::umat faces;
    CHECK_NOTHROW(quadriga_lib::path_to_tube(path, vert, faces, 0.1));

    arma::mat p = path;
    CHECK_THROWS_AS(quadriga_lib::path_to_tube(p, p, faces, 0.1), std::invalid_argument);
    CHECK(arma::approx_equal(p, path, "absdiff", 0.0));

    arma::mat view(p.memptr(), 3, 1, false, true);
    CHECK_THROWS_AS(quadriga_lib::path_to_tube(p, view, faces, 0.1), std::invalid_argument);
}

TEST_CASE("path_to_tube - finely sampled paths keep their extent")
{
    // 11 points from x = 0 to 15 m, 1.5 m apart, radius 1 m: each step is shorter than the merge distance (2 radii),
    // the tube still runs from the first to the last point
    const arma::uword n_edges = 5;
    arma::mat path(3, 11, arma::fill::zeros);
    path.row(0) = arma::linspace<arma::rowvec>(0.0, 15.0, 11);
    arma::mat vert;
    arma::umat faces;
    REQUIRE_NOTHROW(quadriga_lib::path_to_tube(path, vert, faces, 1.0, n_edges));

    REQUIRE(vert.n_cols % n_edges == 0);
    const arma::uword n_ring = vert.n_cols / n_edges;
    REQUIRE(n_ring >= 2);
    CHECK(faces.n_cols == (n_ring - 1) * n_edges);
    CHECK(faces.max() < vert.n_cols);
    double x_last = -1.0;
    for (arma::uword r = 0; r < n_ring; ++r)
    {
        const arma::vec c = arma::mean(vert.cols(r * n_edges, r * n_edges + n_edges - 1), 1);
        INFO("ring " << r);
        CHECK(std::abs(c(1)) < 1e-9);
        CHECK(std::abs(c(2)) < 1e-9);
        CHECK(c(0) > x_last);
        x_last = c(0);
        if (r == 0)
            CHECK(std::abs(c(0)) < 1e-9);
        check_ring(vert, r, n_edges, c, {1.0, 0.0, 0.0}, 1.0);
    }
    CHECK(std::abs(x_last - 15.0) < 1e-9);

    // 0 to 13.5 m: the end point lies within 2 radii of the last kept point (12 m) and replaces it
    path = arma::mat(3, 10, arma::fill::zeros);
    path.row(0) = arma::linspace<arma::rowvec>(0.0, 13.5, 10);
    quadriga_lib::path_to_tube(path, vert, faces, 1.0, n_edges);
    const arma::vec c_end = arma::mean(vert.cols(vert.n_cols - n_edges, vert.n_cols - 1), 1);
    CHECK(std::abs(c_end(0) - 13.5) < 1e-9);

    // An exactly repeated point is merged: the same mesh as without it
    const arma::mat p2 = {{0.0, 5.0, 5.0, 10.0}, {0.0, 0.0, 0.0, 3.0}, {0.0, 0.0, 0.0, 0.0}};
    const arma::mat p1 = {{0.0, 5.0, 10.0}, {0.0, 0.0, 3.0}, {0.0, 0.0, 0.0}};
    arma::mat v1, v2;
    arma::umat f1, f2;
    quadriga_lib::path_to_tube(p1, v1, f1, 0.5, n_edges);
    quadriga_lib::path_to_tube(p2, v2, f2, 0.5, n_edges);
    REQUIRE(v1.n_cols == v2.n_cols);
    CHECK(arma::approx_equal(v1, v2, "absdiff", 1e-12));
    CHECK(arma::all(arma::vectorise(f1 == f2)));
}
