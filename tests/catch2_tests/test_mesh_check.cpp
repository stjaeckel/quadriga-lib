// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Pins down mesh_check: which pairs of objects overlap and which only touch, the size and position of an overlap, sheets,
// open and inside-out objects, the order of the findings, and results that do not depend on the thread count

#include <catch2/catch_test_macros.hpp>

#include "quadriga_lib.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <set>

#ifdef _OPENMP
#include <omp.h>
#endif

using arma::mat;
using arma::uvec;

using quadriga_lib::mesh_check;

// Joins objects to one mesh; the object IDs are id0, id0 + 1, ...
static mat join(const std::vector<mat> &objects, uvec &obj_ind, arma::uword id0 = 0)
{
    mat mesh(0, 9);
    obj_ind.reset();
    for (const mat &M : objects)
    {
        mesh = arma::join_cols(mesh, M);
        obj_ind = arma::join_cols(obj_ind, uvec(M.n_rows, arma::fill::value(id0++)));
    }
    return mesh;
}

// True if A and B overlap; other findings, such as open sheets, are ignored
static bool flagged(const mat &A, const mat &B, double tolerance = 0.0005)
{
    uvec obj;
    const mat mesh = join({A, B}, obj);
    const auto f = mesh_check(mesh, obj, {}, {}, tolerance);
    return std::any_of(f.begin(), f.end(), [](const auto &x) { return x.type == "overlap"; });
}

static mat flip(mat M) // Reverse the normals
{
    M.swap_cols(3, 6), M.swap_cols(4, 7), M.swap_cols(5, 8);
    return M;
}

// Box with half sizes h, rotated about x, centred at c
static mat box(const arma::vec &h, const arma::vec &c, double rot_x = 0.0)
{
    return quadriga_lib::cube<double>(h, {rot_x, 0.0, 0.0}, c);
}

// Move M up so that its lowest vertex is at z = z0 exactly
static mat put_on(mat M, double z0)
{
    M.cols(uvec{2, 5, 8}) += z0 - M.cols(uvec{2, 5, 8}).min();
    return M;
}

// Zero-area triangle in the plane x = const
static mat zero_area(const mat &M, double x)
{
    return arma::join_cols(M, arma::rowvec{x, -0.5, -0.5, x, 0.0, 0.0, x, 0.5, 0.5});
}

// Cylinder along z with n segments, rotated by phase segments; the caps are triangle fans around one corner
static mat cylinder(double r, double z0, double z1, int n, double phase = 0.0, bool caps = true)
{
    const auto P = [&](int i, double z)
    {
        const double a = 2.0 * arma::datum::pi * (i + phase) / n;
        return arma::rowvec{r * std::cos(a), r * std::sin(a), z};
    };
    mat M(0, 9);
    for (int i = 0; i < n; ++i)
    {
        M = arma::join_cols(M, arma::join_rows(P(i, z0), P(i + 1, z0), P(i + 1, z1)), arma::join_rows(P(i, z0), P(i + 1, z1), P(i, z1)));
        if (caps && i > 0 && i < n - 1)
            M = arma::join_cols(M, arma::join_rows(P(0, z1), P(i, z1), P(i + 1, z1)), arma::join_rows(P(0, z0), P(i + 1, z0), P(i, z0)));
    }
    return M;
}

TEST_CASE("mesh_check - Contacts and overlaps of two objects")
{
    const mat A = box({0.5, 0.5, 0.5}, {0, 0, 0}); // Unit cube
    const mat sheet_up = quadriga_lib::plane<double>({0.5, 0.5}, {0, 0, 0}, {0, 0, 0.5});
    const mat sheet_dn = quadriga_lib::plane<double>({0.5, 0.5}, {arma::datum::pi, 0, 0}, {0, 0, 0.5});
    const mat diag = box({0.5, 0.5, 0.5}, {0.3, 0.3, 0.3});
    const mat side = box({0.5, 0.5, 0.5}, {1, 0, 0});

    // The unit cube with a 0.8 mm triangle in one corner of its top face
    const double z = 0.5, e = 0.0008;
    mat A_small = A.rows(arma::find(arma::min(A.cols(uvec{2, 5, 8}), 1) < 0.4999));
    A_small = arma::join_cols(A_small, mat{{-0.5, -0.5, z, -0.5 + e, -0.5, z, -0.5, -0.5 + e, z},
                                           {-0.5 + e, -0.5, z, 0.5, -0.5, z, 0.5, 0.5, z},
                                           {-0.5 + e, -0.5, z, 0.5, 0.5, z, -0.5, -0.5 + e, z},
                                           {-0.5, -0.5 + e, z, 0.5, 0.5, z, -0.5, 0.5, z}});

    CHECK_FALSE(flagged(A, sheet_up));       // Sheet on the top face, same normal
    CHECK_FALSE(flagged(A, sheet_dn));       // The same sheet, flipped
    CHECK_FALSE(flagged(sheet_up, sheet_up)); // Two identical sheets
    CHECK_FALSE(flagged(A, put_on(box({0.2, 0.2, 0.2}, {0.1, 0, 0}, arma::datum::pi / 4), 0.5))); // Standing on an edge
    CHECK_FALSE(flagged(A_small, side));     // Glued, the small triangle is 1 m away from the contact
    CHECK(flagged(A, box({0.1, 0.1, 0.1}, {0, 0, 0}))); // Contained
    CHECK(flagged(A, diag));
    CHECK(flagged(zero_area(A, 0.5), zero_area(diag, 0.8)));
    CHECK_FALSE(flagged(A, side)); // Glued
}

TEST_CASE("mesh_check - Contacts and overlaps of larger and rotated objects")
{
    const mat A = box({1, 1, 1}, {0, 0, 0});
    CHECK(flagged(A, A));                                            // Duplicate
    CHECK(flagged(A, quadriga_lib::cube<double>({1.0}, {}, {}, 2))); // Duplicate with other triangles
    CHECK(flagged(A, box({1, 1, 1}, {1, 0, 0})));                    // Flush side faces
    CHECK(flagged(A, box({1, 1, 1}, {1, 0.5, 0})));
    CHECK(flagged(A, box({3, 0.2, 0.2}, {0, 0, 0}))); // Beam through the cube
    CHECK(flagged(flip(A), box({1, 1, 1}, {1, 1, 1})));
    CHECK_FALSE(flagged(flip(A), box({1, 1, 1}, {2, 0, 0})));

    // Touching faces that are shifted or of different size
    CHECK_FALSE(flagged(A, box({1, 1, 1}, {2, 1, 0})));
    CHECK_FALSE(flagged(A, box({1, 1, 1}, {2, 1, 1})));
    CHECK_FALSE(flagged(A, box({1, 2, 2}, {2, 0, 0})));
    CHECK_FALSE(flagged(A, box({1, 3, 1.5}, {2, 0.5, -0.25})));

    // Cylinders whose caps have long and narrow faces: touching, overlapping by twice the tolerance, with flush caps, the
    // same cylinder with other faces
    const mat C = cylinder(0.1, 0, 0.2, 48);
    CHECK_FALSE(flagged(C, cylinder(0.1, 0.2, 0.4, 48, 12)));
    CHECK_FALSE(flagged(C, cylinder(0.07, 0.2, 0.4, 31, 0.3)));
    CHECK(flagged(C, cylinder(0.1, 0.199, 0.4, 48, 12)));
    CHECK(flagged(C, cylinder(0.07, 0.1, 0.2, 31, 0.3)));
    CHECK(flagged(C, cylinder(0.1, 0, 0.2, 48, 12)));

    // Tetrahedron with one corner in the centre of the cube; the other corners are on the planes of its faces or 0.05 off
    for (double off : {0.0, 0.05})
    {
        const arma::rowvec P0 = {0, 0, 0}, P1 = {3, 1 + off, 0.2}, P2 = {3, -1 - off, -1.5}, P3 = {3, 2.5, 1 + off};
        const mat B = arma::join_cols(arma::join_rows(P0, P1, P2), arma::join_rows(P0, P2, P3),
                                      arma::join_rows(P0, P3, P1), arma::join_rows(P1, P3, P2));
        CHECK(flagged(A, B));
    }

    // Finely divided cubes, rotated so that their bounding boxes overlap; the second one touches or overlaps the first
    for (double depth : {0.0, 0.01})
    {
        mat B = arma::join_cols(quadriga_lib::cube<double>({0.5}, {}, {}, 10),
                                quadriga_lib::cube<double>({0.5}, {}, {1.0 - depth, 0.0123, 0.0077}, 10));
        const mat B0 = B;
        for (arma::uword k = 0; k < 9; k += 3) // 30 degrees about z
        {
            B.col(k) = std::sqrt(0.75) * B0.col(k) - 0.5 * B0.col(k + 1);
            B.col(k + 1) = 0.5 * B0.col(k) + std::sqrt(0.75) * B0.col(k + 1);
        }
        CHECK(flagged(B.head_rows(B.n_rows / 2), B.tail_rows(B.n_rows / 2)) == (depth > 0.0));
    }
}

TEST_CASE("mesh_check - Size and position of an overlap")
{
    // Two unit cubes share a layer of the given depth. The largest ball in the layer touches both of its faces.
    const mat A = box({0.5, 0.5, 0.5}, {0, 0, 0});
    for (double depth : {0.0004, 0.001, 0.1})
    {
        INFO("depth " << depth);
        uvec obj;
        const mat mesh = join({A, box({0.5, 0.5, 0.5}, {1.0 - depth, 0.25, 0.25})}, obj, 7);
        const auto f = mesh_check(mesh, obj);
        REQUIRE(f.size() == (depth < 0.0005 ? 0u : 1u));
        if (f.empty())
            continue;
        CHECK(f[0].type == "overlap");
        CHECK(arma::all(f[0].obj == uvec{7, 8}));
        CHECK(f[0].size > 0.95 * depth); // The search ends near the middle of the layer
        CHECK(f[0].size < depth + 1.0e-12);
        REQUIRE(f[0].pos.n_elem == 3);
        const arma::vec r = f[0].pos;
        CHECK(std::abs(r[0] - (0.5 - 0.5 * depth)) < 0.05 * depth);
        CHECK((r[1] > -0.25 && r[1] < 0.5 && r[2] > -0.25 && r[2] < 0.5));

        // float data
        const auto ff = mesh_check(arma::conv_to<arma::fmat>::from(mesh), obj);
        REQUIRE(ff.size() == 1);
        CHECK(std::abs(ff[0].size - f[0].size) < 0.05 * depth);

        CHECK(mesh_check(mesh, obj, {}, {}, 1.1 * depth).empty()); // Too thin for a larger ball
    }
}

TEST_CASE("mesh_check - Sheets")
{
    // A cube in a closed box: an overlap of two solids, allowed if the box is a sheet
    const mat A = box({0.2, 0.2, 0.2}, {0, 0, 0}), B = box({0.5, 0.5, 0.5}, {0, 0, 0});
    uvec obj;
    const mat mesh = join({A, B}, obj);
    const uvec mtl = obj + 1;
    CHECK(mesh_check(mesh, obj).size() == 1);
    CHECK(mesh_check(mesh, obj, mtl, {{"thk", {0.0, 0.01}}}).empty());
    CHECK(mesh_check(mesh, obj, mtl, {{"thk", {0.0, 0.0}}}).size() == 1);
    CHECK(mesh_check(mesh, obj, mtl, {{"a", {1.0, 1.0}}}).size() == 1); // No thk column

    uvec mixed = mtl; // One face of the box without a material: a solid
    mixed(mixed.n_elem - 1) = 0;
    CHECK(mesh_check(mesh, obj, mixed, {{"thk", {0.0, 0.01}}}).size() == 1);

    // An open sheet is not an open solid
    const mat S = quadriga_lib::plane<double>();
    const uvec obj_s(S.n_rows, arma::fill::zeros), mtl_s(S.n_rows, arma::fill::ones);
    const auto f = mesh_check(S, obj_s);
    REQUIRE(f.size() == 1);
    CHECK(f[0].type == "open");
    CHECK(mesh_check(S, obj_s, mtl_s, {{"thk", {0.01}}}).empty());
}

TEST_CASE("mesh_check - Co-located sheets")
{
    // Unit sheets in planes z = const, shifted in x; all three materials are sheets, the fourth is a solid
    const std::unordered_map<std::string, std::vector<double>> prop = {{"thk", {0.01, 0.02, 0.03, 0.0}}};
    const auto S = [](double z, double x = 0.0, arma::uword n_div = 1)
    { return quadriga_lib::plane<double>({0.5, 0.5}, {}, {x, 0, z}, n_div); };
    const auto run = [&](const std::vector<mat> &objects, uvec mtl = {})
    {
        uvec obj, mtl_ind;
        const mat mesh = join(objects, obj, 10);
        for (arma::uword i : obj)
            mtl_ind = arma::join_cols(mtl_ind, uvec{mtl.is_empty() ? 1 : mtl.at(i - 10)});
        return mesh_check(mesh, obj, mtl_ind, prop);
    };
    const auto is_stack = [](const std::vector<quadriga_lib::mesh_finding> &f, const uvec &ids)
    {
        return f.size() == 1 && f[0].type == "sheets" && f[0].size == 0.0 && f[0].pos.n_elem == 3 &&
               arma::approx_equal(f[0].obj, ids, "absdiff", 0);
    };
    const uvec ids = {10, 11, 12};

    // Three sheets at one place: also copies of one material, flipped, other triangles and with gaps
    CHECK(is_stack(run({S(0), S(0), S(0)}), ids));
    CHECK(is_stack(run({S(0), S(0), S(0)}, {1, 2, 3}), ids));
    CHECK(is_stack(run({S(0), flip(S(0)), S(0, 0, 7)}), ids));
    CHECK(is_stack(run({S(0.0003), S(0.0006), S(0)}), ids));
    CHECK(run({S(0), S(0)}).empty());
    CHECK(run({S(0), S(0), S(0.0011)}).empty()); // Only two are within 1 mm
    CHECK(run({S(0), S(0.0006), S(0.0012)}).empty());

    // Copies of finely divided sheets, with faces that are narrower than 1 mm
    const mat tube = cylinder(0.05, 0, 1, 360, 0, false);
    CHECK(is_stack(run({tube, tube, tube}), ids));
    CHECK(run({tube, tube}).empty());

    // Shared area of all three: a 0.1 m wide strip, 0.5 mm, only edges
    const auto f = run({S(0), S(0, 0.5), S(0, 0.9)});
    REQUIRE(is_stack(f, ids));
    CHECK((f[0].pos.at(0) > 0.4 && f[0].pos.at(0) < 0.5 && std::abs(f[0].pos.at(1)) < 0.5));
    CHECK(run({S(0), S(0, 0.5), S(0, 0.9995)}).empty());
    CHECK(run({S(0), S(0, 0.5), S(0, 1.0)}).empty());
    CHECK(run({S(0), S(0, 1.0), S(0, 2.0)}).empty()); // Side by side

    // All sheets at one place are one finding, separate places are separate findings
    CHECK(is_stack(run({S(0), S(0), S(0), S(0)}), {10, 11, 12, 13}));
    CHECK(is_stack(run(std::vector<mat>(30, S(0, 0, 3))), arma::regspace<uvec>(10, 39)));
    const auto f2 = run({S(0), S(5), S(0), S(5), S(0), S(5)});
    REQUIRE(f2.size() == 2);
    CHECK(arma::approx_equal(f2[0].obj, uvec{10, 12, 14}, "absdiff", 0));
    CHECK(arma::approx_equal(f2[1].obj, uvec{11, 13, 15}, "absdiff", 0));

    // Groups of three that have a sheet in common are one finding, in any order of the objects; pos is in one of them
    SECTION("Connected groups")
    {
        const std::vector<mat> chain = {S(0), S(0, 0.2), S(0, 0.9), S(0, 1.6), S(0, 1.7)}; // 0, 1, 2 and 2, 3, 4
        const uvec all = {10, 11, 12, 13, 14};
        const auto g = run(chain);
        REQUIRE(is_stack(g, all));
        const double x = g[0].pos.at(0);
        CHECK(((x > 0.4 && x < 0.5) || (x > 1.2 && x < 1.4)));
        CHECK(is_stack(run({chain[2], chain[4], chain[0], chain[3], chain[1]}), all));
        CHECK(is_stack(run({chain[0], chain[1], chain[2], chain[3]}), ids)); // 13 is only in a group of two
    }

    // Sheets on a 5 cm grid, at heights of up to 0.8 mm: the groups do not depend on the order of the objects
    SECTION("Order of the objects")
    {
        std::mt19937 gen(4); // The sequence of raw numbers is the same on all platforms
        const auto draw = [&](unsigned n)
        { return double(gen() % n); };
        std::vector<mat> sheets;
        for (int i = 0; i < 40; ++i)
        {
            const double lx = 0.15 + 0.05 * draw(4), ly = 0.15 + 0.05 * draw(4);
            const double x = 0.05 * draw(40), y = 0.05 * draw(40), z = 0.0002 * draw(5);
            sheets.push_back(quadriga_lib::plane<double>({lx, ly}, {}, {x, y, z}));
        }
        std::vector<arma::uword> order(sheets.size());
        for (size_t i = 0; i < order.size(); ++i)
            order[i] = i;
        std::set<std::set<arma::uword>> ref;
        for (int rep = 0; rep < 6; ++rep)
        {
            std::vector<mat> objects;
            for (arma::uword i : order)
                objects.push_back(sheets[i]);
            std::set<std::set<arma::uword>> groups;
            for (const auto &g : run(objects))
            {
                std::set<arma::uword> group;
                for (arma::uword id : g.obj)
                    group.insert(order[id - 10]);
                groups.insert(group);
            }
            if (rep == 0)
                ref = groups;
            CHECK(ref.size() == 3);
            CHECK(groups == ref);
            for (size_t i = order.size() - 1; i > 0; --i) // Another order
                std::swap(order[i], order[gen() % (i + 1)]);
        }
    }

    // Two copies and a 10 m sheet that crosses them at a small angle: only the strip in which all are within 1 mm counts
    SECTION("Tilted sheets")
    {
        for (double deg : {0.05, 0.2, 0.5, 1.0})
        {
            INFO("tilt " << deg);
            const double tilt = deg * arma::datum::pi / 180.0;
            const mat L = quadriga_lib::plane<double>({5.0}), T = quadriga_lib::plane<double>({5.0}, {0, tilt, 0});
            const auto g = run({L, L, T});
            CHECK(is_stack(g, ids) == (deg < 0.8)); // Not parallel enough above 0.8 degrees
            CHECK(is_stack(run({T, L, L}), ids) == (deg < 0.8));
            if (!g.empty())
                CHECK(std::abs(g[0].pos.at(0)) * std::tan(tilt) < 0.001);
        }
    }
    CHECK(is_stack(run({S(0), S(0.0005), S(0.00099)}), ids));
    CHECK(run({S(0), S(0.0005), S(0.00101)}).empty());
    for (double z : {0.0, 0.1, 1.0, 10.0, 100.0}) // Exactly 1 mm, which counts as more in the ray tracer
        CHECK(run({S(z), S(z + 0.0005), S(z + 0.001)}).empty());

    // Two sheets with wide faces overlap by 0.5 mm below a sheet with narrow faces: a stack in any order
    SECTION("Wide and narrow faces")
    {
        const mat W1 = S(0), W2 = S(0, 0.9995);
        mat N(0, 9); // 200 columns of 5 mm
        for (int i = 0; i < 200; ++i)
            N = arma::join_cols(N, quadriga_lib::plane<double>({0.0025, 0.5}, {}, {0.0025 + 0.005 * i, 0, 0}));
        const mat objects[3] = {W1, W2, N};
        const int order[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
        for (const auto &o : order)
            CHECK(is_stack(run({objects[o[0]], objects[o[1]], objects[o[2]]}), ids));
    }

    // Two sheets overlap slightly at a seam, e.g. after rounding, below a third one. A very narrow face along the seam
    // does not make this a stack.
    SECTION("Narrow faces at a seam")
    {
        const auto rect = [](double x0, double x1)
        { return mat{{x0, -0.5, 0, x1, -0.5, 0, x1, 0.5, 0}, {x0, -0.5, 0, x1, 0.5, 0, x0, 0.5, 0}}; };
        for (double overlap : {1.0e-6, 4.0e-6, 5.0e-5})
            for (double w : {2.0e-6, 2.0e-5, 2.0e-4})
            {
                INFO("overlap " << overlap << ", width of the narrow face " << w);
                const mat A = rect(-1, overlap), B = arma::join_cols(rect(0, w), rect(w, 1)), C = rect(-1, 1);
                CHECK(run({A, B, C}).empty());
                CHECK(run({C, A, B}).empty());
                CHECK(run({B, C, A}).empty());
            }
    }

    // The 1 mm limit holds for each pair of the three sheets. Rotated, so that the bounding boxes do not separate them.
    SECTION("Distances of rotated sheets")
    {
        const auto tilted = [](double z) // At the height z above a plane that is rotated about x and y
        {
            const mat T = quadriga_lib::plane<double>({0.5}, {0.5, 0.6, 0.0});
            const arma::rowvec n = arma::normalise(arma::cross(T(0, arma::span(3, 5)) - T(0, arma::span(0, 2)),
                                                               T(0, arma::span(6, 8)) - T(0, arma::span(0, 2))));
            return mat(T + z * arma::repmat(n, T.n_rows, 3));
        };
        const double z[6][3] = {{0, 6, 12}, {0, 12, 6}, {6, 0, 12}, {6, 12, 0}, {12, 0, 6}, {12, 6, 0}};
        for (const auto &x : z)
        {
            CHECK(run({tilted(1e-4 * x[0]), tilted(1e-4 * x[1]), tilted(1e-4 * x[2])}).empty());
            CHECK(is_stack(run({tilted(0.5e-4 * x[0]), tilted(0.5e-4 * x[1]), tilted(0.5e-4 * x[2])}), ids));
        }
    }

    // A box with a sheet as its top; its other faces are solid. Only the top takes part in a stack.
    SECTION("Mixed objects")
    {
        const mat B = box({0.5, 0.5, 0.5}, {0, 0, -0.5});
        uvec mtl_box(B.n_rows, arma::fill::value(4));
        mtl_box.elem(arma::find(arma::min(B.cols(uvec{2, 5, 8}), 1) > -1.0e-9)).fill(1);
        REQUIRE(arma::accu(mtl_box == 1) == 2);
        for (arma::uword pos : {0, 1, 2}) // Position of the box in the list of objects
            for (double z_sheet : {0.0, -1.0})
            {
                mat mesh(0, 9);
                uvec obj, mtl;
                for (arma::uword i = 0; i < 3; ++i)
                {
                    const mat M = (i == pos) ? B : S(z_sheet);
                    mesh = arma::join_cols(mesh, M);
                    obj = arma::join_cols(obj, uvec(M.n_rows, arma::fill::value(10 + i)));
                    mtl = arma::join_cols(mtl, (i == pos) ? mtl_box : uvec(M.n_rows, arma::fill::ones));
                }
                const auto g = mesh_check(mesh, obj, mtl, prop);
                CHECK((z_sheet == 0.0 ? is_stack(g, ids) : g.empty()));
            }
    }

    // A sheet between two touching boxes: three layers if the boxes are sheets, one if they are solids
    const mat A = box({0.5, 0.5, 0.5}, {0, 0, -0.5}), B = box({0.5, 0.5, 0.5}, {0, 0, 0.5});
    CHECK(run({A, B}).empty());
    CHECK(is_stack(run({A, B, S(0)}), ids));
    CHECK(run({A, B, S(0)}, {4, 4, 1}).empty());
    CHECK(run({A, S(0), S(0)}, {4, 1, 1}).empty()); // Two sheets on a solid

    // float data
    uvec obj;
    const mat mesh = join({S(0), S(0), S(0)}, obj, 10);
    CHECK(is_stack(mesh_check(arma::conv_to<arma::fmat>::from(mesh), obj, uvec(obj.n_elem, arma::fill::ones), {{"thk", {0.01f}}}), ids));
}

TEST_CASE("mesh_check - Open and inside-out objects")
{
    const mat A = box({0.5, 0.5, 0.5}, {3, -2, 1});
    const mat top = A.rows(arma::find(arma::min(A.cols(uvec{2, 5, 8}), 1) > 1.4999));
    const mat no_top = A.rows(arma::find(arma::min(A.cols(uvec{2, 5, 8}), 1) < 1.4999));
    const mat tube = no_top.rows(arma::find(arma::max(no_top.cols(uvec{2, 5, 8}), 1) > 0.5001));
    REQUIRE((top.n_rows == 2 && no_top.n_rows == 10 && tube.n_rows == 8));
    const auto check = [](const mat &M)
    {
        const auto f = mesh_check(M, uvec(M.n_rows, arma::fill::value(5)));
        if (f.empty())
            return std::string();
        CHECK(f.size() == 1);
        CHECK(f[0].obj.n_elem == 1);
        CHECK(f[0].obj.at(0) == 5);
        CHECK(f[0].pos.n_elem == 3);
        CHECK(f[0].size == 0.0);
        return f[0].type;
    };

    CHECK(check(A) == "");
    CHECK(check(no_top) == "open");
    CHECK(check(tube) == "open"); // The area vectors of the two holes cancel
    CHECK(check(flip(A)) == "inside_out");
    CHECK(check(flip(no_top)) == "open");

    mat hole = quadriga_lib::cube<double>({0.5}, {}, {}, 50); // One triangle of 2 cm is missing
    hole.shed_row(1234);
    CHECK(check(hole) == "open");

    // T-junctions: the top is split into two halves, the side faces are not
    const mat split = {{2.5, -2.5, 1.5, 3, -2.5, 1.5, 3, -1.5, 1.5},
                       {2.5, -2.5, 1.5, 3, -1.5, 1.5, 2.5, -1.5, 1.5},
                       {3, -2.5, 1.5, 3.5, -2.5, 1.5, 3.5, -1.5, 1.5},
                       {3, -2.5, 1.5, 3.5, -1.5, 1.5, 3, -1.5, 1.5}};
    CHECK(check(arma::join_cols(no_top, split)) == "");

    // T-junctions in float data: rounding moves the corners off the edges of the neighbours, here by up to 4 um along 10 m
    {
        mat M(0, 9);
        for (int ax = 0; ax < 3; ++ax)
            for (double side : {-5.0, 5.0})
                for (int i = 0; i < 7; ++i) // Each face of the cube is split into strips
                {
                    const double a = -5.0 + 10.0 * i / 7.0, b = -5.0 + 10.0 * (i + 1) / 7.0;
                    mat V = {{a, -5, side}, {b, -5, side}, {b, 5, side}, {a, 5, side}};
                    if (side < 0.0)
                        V.swap_rows(1, 3);
                    V = arma::shift(V, ax, 1); // Cyclic, keeps the direction of the normal
                    M = arma::join_cols(M, arma::join_rows(V.row(0), V.row(1), V.row(2)), arma::join_rows(V.row(0), V.row(2), V.row(3)));
                }
        const mat M0 = M;
        for (arma::uword k = 0; k < 9; k += 3) // Rotate about z and x, then move
        {
            const arma::vec x = 0.8 * M0.col(k) - 0.6 * M0.col(k + 1), y = 0.6 * M0.col(k) + 0.8 * M0.col(k + 1);
            M.col(k) = x + 100.0;
            M.col(k + 1) = 0.28 * y - 0.96 * M0.col(k + 2) + 100.0;
            M.col(k + 2) = 0.96 * y + 0.28 * M0.col(k + 2) + 100.0;
        }
        const uvec obj(M.n_rows, arma::fill::zeros);
        const arma::fmat Mf = arma::conv_to<arma::fmat>::from(M);
        CHECK(mesh_check(M, obj).empty());
        CHECK(mesh_check(Mf, obj).empty());
        const auto f = mesh_check(Mf.tail_rows(M.n_rows - 1).eval(), obj.tail(M.n_rows - 1).eval()); // One triangle missing
        REQUIRE(f.size() == 1);
        CHECK(f[0].type == "open");
    }

    // Cavity: the inner surface points the other way
    CHECK(check(arma::join_cols(A, flip(box({0.2, 0.2, 0.2}, {3, -2, 1})))) == "");
    CHECK_FALSE(flagged(arma::join_cols(A, flip(box({0.2, 0.2, 0.2}, {3, -2, 1}))), box({0.1, 0.1, 0.1}, {3, -2, 1})));

    // Flat bodies have no volume, only rounding makes it negative; small open faces are below the limit for open areas
    for (double a : {0.1, 0.7, 1.3, 2.9})
    {
        const mat S = quadriga_lib::plane<double>({0.5}, {a, 2.0 * a, 3.0 * a}, {a, 10.0 * a, -7.0});
        CHECK(check(arma::join_cols(S, flip(S))) == "");
        CHECK(check(flip(arma::join_cols(S, flip(S)))) == "");
        CHECK(check(quadriga_lib::plane<double>({0.0011}, {a, 2.0 * a, 3.0 * a}, {a, 10.0 * a, -7.0})) == "");
    }
    CHECK(check(flip(box({5, 5, 0.00005}, {3, -2, 1}, 0.4))) == "inside_out"); // A thin plate
    CHECK(check(flip(box({0.0005, 0.0005, 0.0005}, {3, -2, 1}, 0.4))) == "inside_out");

    // A very long and thin spike counts for the integrals, although its faces are ignored otherwise
    mat spike = A;
    const arma::rowvec p = {3.5, -1.5, 1.5};
    for (arma::uword i = 0; i < spike.n_rows; ++i)
        for (arma::uword k = 0; k < 9; k += 3)
            if (arma::abs(spike.row(i).cols(k, k + 2) - p).max() < 1.0e-9)
                spike(i, k + 2) = 1.0e10;
    CHECK(check(spike) == "");
}

TEST_CASE("mesh_check - Order of the findings and number of threads")
{
    // Overlapping cubes with depths of 0.1, 0.3 and 0.2, an open and an inside-out cube, three sheets; 13 objects run in parallel
    std::vector<mat> objects;
    for (double depth : {0.1, 0.3, 0.2})
    {
        const double y = 10.0 * double(objects.size());
        objects.push_back(box({0.5, 0.5, 0.5}, {0, y, 0}));
        objects.push_back(box({0.5, 0.5, 0.5}, {1.0 - depth, y, 0}));
    }
    objects.push_back(flip(box({0.5, 0.5, 0.5}, {0, 0, 10})));
    objects.push_back(box({0.5, 0.5, 0.5}, {0, 0, 20}).eval().head_rows(10));
    objects.push_back(box({0.5, 0.5, 0.5}, {0, 0, 30}));
    objects.push_back(box({0.5, 0.5, 0.5}, {0, 0, 40}));
    for (int i = 0; i < 3; ++i) // Three sheets at one place
        objects.push_back(quadriga_lib::plane<double>({0.5}, {}, {0, 0, 50}));
    uvec obj;
    const mat mesh = join(objects, obj, 100);

    const uvec mtl = arma::conv_to<uvec>::from(obj >= 110) + 1; // Material 2 is a sheet

    const std::vector<std::string> type = {"open", "inside_out", "overlap", "overlap", "overlap", "sheets"};
    const std::vector<uvec> ids = {{107}, {106}, {102, 103}, {104, 105}, {100, 101}, {110, 111, 112}};
#ifdef _OPENMP
    const int n_threads = omp_get_max_threads();
#endif
    for (int nt : {1, 4})
    {
        INFO("threads " << nt);
#ifdef _OPENMP
        omp_set_num_threads(nt);
#endif
        const auto f = mesh_check(mesh, obj, mtl, {{"thk", {0.0, 0.01}}});
        CHECK(f.size() == type.size());
        for (size_t i = 0; i < std::min(f.size(), type.size()); ++i)
        {
            CHECK(f[i].type == type[i]);
            CHECK(arma::approx_equal(f[i].obj, ids[i], "absdiff", 0));
        }
    }
#ifdef _OPENMP
    omp_set_num_threads(n_threads);
#endif

    // An object that overlaps two others gives two findings
    const mat mesh3 = join({box({2, 1, 1}, {0, 0, 0}), box({0.5, 0.5, 0.5}, {2, 0, 0}), box({0.5, 0.5, 0.5}, {-2, 0, 0})}, obj);
    const auto f = mesh_check(mesh3, obj);
    REQUIRE(f.size() == 2);
    CHECK((f[0].obj.at(0) == 0 && f[1].obj.at(0) == 0));
    CHECK(f[0].obj.at(1) + f[1].obj.at(1) == 3);
}

TEST_CASE("mesh_check - input validation")
{
    const mat A = box({0.5, 0.5, 0.5}, {0, 0, 0});
    const uvec obj(12, arma::fill::zeros), mtl(12, arma::fill::ones);
    const std::unordered_map<std::string, std::vector<double>> prop = {{"thk", {0.0}}};
    const double nan = std::numeric_limits<double>::quiet_NaN(), inf = std::numeric_limits<double>::infinity();

    CHECK(mesh_check(A, obj, mtl, prop).empty());
    CHECK(mesh_check(mat(0, 9), uvec()).empty());
    CHECK(mesh_check(mat(), uvec(), {}, prop).empty());
    CHECK(mesh_check(mat(2, 9, arma::fill::ones), uvec{0, 1}).empty()); // Only zero-area faces

    CHECK_THROWS_AS(mesh_check(mat(12, 8, arma::fill::zeros), obj), std::invalid_argument);
    CHECK_THROWS_AS(mesh_check(mat(12, 0), obj), std::invalid_argument);
    CHECK_THROWS_AS(mesh_check(A, uvec(11, arma::fill::zeros)), std::invalid_argument);
    CHECK_THROWS_AS(mesh_check(mat(A * 1.0e13), obj), std::invalid_argument);
    for (double x : {-0.01, nan, inf})
        CHECK_THROWS_AS(mesh_check(A, obj, mtl, {{"thk", {x}}}), std::invalid_argument);
    CHECK_THROWS_AS(mesh_check(A, obj, uvec(12, arma::fill::value(2)), {{"a", {1.0}}}), std::invalid_argument);
    CHECK_THROWS_AS(mesh_check(A, obj, mtl), std::invalid_argument);
    CHECK_THROWS_AS(mesh_check(A, obj, {}, prop), std::invalid_argument);
    CHECK_THROWS_AS(mesh_check(A, obj, uvec(11, arma::fill::ones), prop), std::invalid_argument);
    CHECK_THROWS_AS(mesh_check(A, obj, uvec(12, arma::fill::value(2)), prop), std::invalid_argument);
    for (double x : {0.0, -0.1, nan, inf})
        CHECK_THROWS_AS(mesh_check(A, obj, {}, {}, x), std::invalid_argument);
    for (double x : {nan, inf})
    {
        mat M = A;
        M(3, 4) = x;
        CHECK_THROWS_AS(mesh_check(M, obj), std::invalid_argument);
    }
}
