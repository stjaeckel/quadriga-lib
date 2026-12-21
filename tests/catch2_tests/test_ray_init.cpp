// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// ray_init: icosphere ray count, output shapes and initial ray state, geometry invariants (unit directions,
// destinations at max_path_length, full-sphere coverage) and the launch sphere radius: 1 cm by default, at most
// 0.8 times the distance to the nearest mesh face or receive point, unchanged by sub-mesh acceleration.
// Fixtures: launch point at the origin; the 2x2x2 cube centred at (3,0,0) has its nearest face at 2 m.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include "quadriga_lib.hpp"
#include "qd_test_flags.hpp"

#include <cmath>
#include <vector>

namespace
{
    // Per-row distance from each row of M [n, 3] to point O
    arma::fvec dist_from(const arma::fmat &M, const arma::frowvec &O)
    {
        arma::fmat D = M.each_row() - O;
        return arma::sqrt(arma::sum(D % D, 1));
    }

    // Per-row Euclidean norm of a [n, 3] matrix
    arma::fvec row_norms(const arma::fmat &M)
    {
        return arma::sqrt(arma::sum(M % M, 1));
    }

    // Build a [n, 3] point matrix from a list of coordinates
    arma::fmat make_points(const std::vector<std::array<float, 3>> &pts)
    {
        arma::fmat P(pts.size(), 3, arma::fill::none);
        for (arma::uword i = 0; i < (arma::uword)pts.size(); ++i)
            P(i, 0) = pts[i][0], P(i, 1) = pts[i][1], P(i, 2) = pts[i][2];
        return P;
    }

    // Run ray_init at a fixed launch point of (0,0,0) and report the observed launch sphere size.
    // The icosphere places origins at face centroids, which lie slightly inside the sphere of
    // radius r0, so this returns a fixed fraction of r0 rather than r0 itself. Comparing two runs
    // with the same n_ray_target cancels that fraction exactly.
    float launch_radius(arma::uword n_ray_target, float max_path_length,
                        const arma::fmat &mesh, const arma::fmat &points,
                        const arma::u32_vec &sub_mesh_ind = arma::u32_vec(),
                        const arma::fmat &aabb = arma::fmat())
    {
        arma::fmat orig;
        arma::uword n = quadriga_lib::ray_init(n_ray_target, 1, {0.0f, 0.0f, 0.0f}, max_path_length,
                                               {}, &orig, nullptr, nullptr,
                                               nullptr, nullptr, nullptr, nullptr, nullptr,
                                               nullptr, nullptr, mesh, sub_mesh_ind, aabb, points);
        REQUIRE(orig.n_rows == n);
        return row_norms(orig).max();
    }

    // A mesh large enough that triangle_mesh_segmentation produces more than one sub-mesh:
    // a grid of cubes in the x-y plane, none of them nearer than the reference cube at x = 3
    arma::fmat cube_grid()
    {
        arma::fmat M;
        for (int ix = 0; ix < 4; ++ix)
            for (int iy = -2; iy <= 2; ++iy)
            {
                arma::fmat c = quadriga_lib::cube<float>({}, {}, {3.0f + 6.0f * (float)ix, 6.0f * (float)iy, 0.0f});
                M = M.n_rows ? arma::join_vert(M, c) : c;
            }
        return M;
    }
}

TEST_CASE("ray_init - Ray count quantization")
{
    // n_ray = 20 * round(sqrt(n_ray_target / 20))^2, clamped to a minimum of one division (20 rays)
    struct Case
    {
        arma::uword target;
        arma::uword expected;
    };
    std::vector<Case> cases = {{0, 20}, {20, 20}, {80, 80}, {500, 500}, {1000, 980}};

    for (const auto &c : cases)
    {
        arma::fmat orig;
        arma::uword n = quadriga_lib::ray_init(c.target, 1, {0.0f, 0.0f, 0.0f}, 5.0f,
                                               {}, &orig, nullptr, nullptr,
                                               nullptr, nullptr, nullptr, nullptr, nullptr,
                                               nullptr, nullptr, {}, {}, {}, {});
        CHECK(n == c.expected);
        CHECK(orig.n_rows == c.expected);
    }
}

TEST_CASE("ray_init - Output shapes")
{
    const arma::uword n_freq = 4;

    arma::fmat orig, dest, trivec, tridir, acc_dist;
    arma::fcube path_dir;
    arma::Col<short> mtl_prev, mtl_current, mtl_buffer;
    std::vector<quadriga_lib::path> paths;

    arma::uword n = quadriga_lib::ray_init(500, n_freq, {0.0f, 0.0f, 0.0f}, 5.0f,
                                           {}, &orig, &dest, &trivec,
                                           &tridir, &mtl_prev, &mtl_current, &mtl_buffer, &path_dir,
                                           &acc_dist, &paths, {}, {}, {}, {});

    REQUIRE(n == 500);

    CHECK((orig.n_rows == n && orig.n_cols == 3));
    CHECK((dest.n_rows == n && dest.n_cols == 3));
    CHECK((path_dir.n_rows == n && path_dir.n_cols == 3 && path_dir.n_slices == n_freq));
    CHECK((trivec.n_rows == n && trivec.n_cols == 9));
    CHECK((tridir.n_rows == n && tridir.n_cols == 9));
    CHECK(paths.size() == n);

    // Material-state words: length n_ray, all zero (outside air, no flags)
    REQUIRE(mtl_prev.n_elem == n);
    REQUIRE(mtl_current.n_elem == n);
    REQUIRE(mtl_buffer.n_elem == n);
    CHECK(arma::all(mtl_prev == 0));
    CHECK(arma::all(mtl_current == 0));
    CHECK(arma::all(mtl_buffer == 0));

    // acc_dist encodes the ray_state_update contract: [n_ray, 1+n_freq], col 0 geometric (shared),
    // col 1+f refracted at frequency f
    REQUIRE(acc_dist.n_rows == n);
    CHECK(acc_dist.n_cols == 1 + n_freq);
    CHECK(arma::accu(arma::abs(acc_dist)) == 0.0f);

    // A launched ray is outside a medium, so every frequency starts from the same geometric
    // direction. Slice 0 is written by the ray loop and the rest are replicated from it.
    for (arma::uword f = 1; f < n_freq; ++f)
    {
        INFO("slice " << f);
        CHECK(arma::approx_equal(path_dir.slice(f), path_dir.slice(0), "absdiff", 0.0f));
    }
}

TEST_CASE("ray_init - Geometry invariants (no mesh)")
{
    const arma::frowvec O = {10.0f, 20.0f, 30.0f};
    const float maxpath = 5.0f;

    arma::fmat orig, dest;
    arma::fcube path_dir;
    arma::uword n = quadriga_lib::ray_init(500, 1, {O(0), O(1), O(2)}, maxpath,
                                           {}, &orig, &dest, nullptr,
                                           nullptr, nullptr, nullptr, nullptr, &path_dir,
                                           nullptr, nullptr, {}, {}, {}, {});
    REQUIRE(n == 500);

    // Destinations lie at max_path_length from O
    arma::fvec dd = dist_from(dest, O);
    CHECK(arma::approx_equal(dd, arma::fvec(n, arma::fill::value(maxpath)), "absdiff", 1e-3f));

    // path_dir_prev holds unit vectors
    const arma::fmat &dir0 = path_dir.slice(0);
    arma::fvec dn = row_norms(dir0);
    CHECK(arma::approx_equal(dn, arma::fvec(n, arma::fill::ones), "absdiff", 1e-4f));

    // Origin and destination directions are consistent with path_dir_prev
    arma::fmat od = orig.each_row() - O;
    arma::fvec r0 = row_norms(od); // launch sphere radius per ray
    od.each_col() /= r0;
    CHECK(arma::approx_equal(od, dir0, "absdiff", 1e-3f));

    arma::fmat dsd = (dest.each_row() - O) / maxpath;
    CHECK(arma::approx_equal(dsd, dir0, "absdiff", 1e-3f));

    // Full-sphere coverage: directions span both extremes on every axis
    for (arma::uword c = 0; c < 3; ++c)
    {
        CHECK(dir0.col(c).max() > 0.9f);
        CHECK(dir0.col(c).min() < -0.9f);
    }
}

TEST_CASE("ray_init - max_path_length floor")
{
    // A non-positive path length is floored to 0.01 m
    arma::fmat orig, dest, trivec;
    arma::uword n = quadriga_lib::ray_init(80, 1, {0.0f, 0.0f, 0.0f}, 0.0f,
                                           {}, &orig, &dest, &trivec,
                                           nullptr, nullptr, nullptr, nullptr, nullptr,
                                           nullptr, nullptr, {}, {}, {}, {});
    REQUIRE(n == 80);

    arma::fvec dd = dist_from(dest, arma::frowvec{0.0f, 0.0f, 0.0f});
    CHECK(arma::approx_equal(dd, arma::fvec(n, arma::fill::value(0.01f)), "absdiff", 1e-5f));

    // Origins sit inside the 1 cm launch sphere, the wavefront vertices (origin + trivec) on it
    arma::fvec r0 = dist_from(orig, arma::frowvec{0.0f, 0.0f, 0.0f});
    CHECK(r0.max() <= 0.01f + 1e-6f);
    CHECK(r0.min() > 0.0f);
    for (arma::uword v = 0; v < 3; ++v)
    {
        arma::fvec rv = dist_from(orig + trivec.cols(3 * v, 3 * v + 2), arma::frowvec{0.0f, 0.0f, 0.0f});
        CHECK(arma::approx_equal(rv, arma::fvec(n, arma::fill::value(0.01f)), "absdiff", 1e-8f));
    }
}

TEST_CASE("ray_init - Path initialization")
{
    const arma::uword n_freq = 10;

    auto run = [&](bool scalar_mode)
    {
        arma::fmat orig;
        std::vector<quadriga_lib::path> paths;
        arma::uword n = quadriga_lib::ray_init(80, n_freq, {0.0f, 0.0f, 0.0f}, 5.0f,
                                               qdt_flags({{"scalar", scalar_mode}}), &orig, nullptr, nullptr,
                                               nullptr, nullptr, nullptr, nullptr, nullptr,
                                               nullptr, &paths, {}, {}, {}, {});
        REQUIRE(n == 80);
        REQUIRE(paths.size() == n);

        // Path length is initialized to the launch sphere radius (launch point at the origin)
        arma::fvec r0 = row_norms(orig);
        for (arma::uword i = 0; i < n; ++i)
        {
            CHECK(paths[i].n_seg() == 0);
            CHECK(paths[i].n_freq() == n_freq);
            CHECK(paths[i].is_scalar() == scalar_mode);
            CHECK(std::abs(paths[i].length() - r0(i)) < 1e-5f);
        }
    };

    SECTION("EM layout") { run(false); }
    SECTION("SCALAR layout") { run(true); }
}

TEST_CASE("ray_init - Optional (NULL) outputs")
{
    // Request only the origin
    arma::fmat orig;
    arma::uword n = quadriga_lib::ray_init(80, 4, {1.0f, 2.0f, 3.0f}, 5.0f,
                                           {}, &orig, nullptr, nullptr,
                                           nullptr, nullptr, nullptr, nullptr, nullptr,
                                           nullptr, nullptr, {}, {}, {}, {});
    REQUIRE(n == 80);
    REQUIRE((orig.n_rows == 80 && orig.n_cols == 3));

    // Request nothing but the ray count
    arma::uword m = quadriga_lib::ray_init(80, 4, {0.0f, 0.0f, 0.0f}, 5.0f,
                                           {}, nullptr, nullptr, nullptr,
                                           nullptr, nullptr, nullptr, nullptr, nullptr,
                                           nullptr, nullptr, {}, {}, {}, {});
    CHECK(m == 80);
}

TEST_CASE("ray_init - Error cases")
{
    // Zero frequencies
    CHECK_THROWS_AS(quadriga_lib::ray_init(80, 0, {0.0f, 0.0f, 0.0f}, 5.0f,
                                           {}, nullptr, nullptr, nullptr,
                                           nullptr, nullptr, nullptr, nullptr, nullptr,
                                           nullptr, nullptr, {}, {}, {}, {}),
                    std::invalid_argument);

    // Mesh with the wrong number of columns
    arma::fmat bad_mesh(5, 8, arma::fill::zeros);
    CHECK_THROWS_AS(quadriga_lib::ray_init(80, 1, {0.0f, 0.0f, 0.0f}, 5.0f,
                                           {}, nullptr, nullptr, nullptr,
                                           nullptr, nullptr, nullptr, nullptr, nullptr,
                                           nullptr, nullptr, bad_mesh, {}, {}, {}),
                    std::invalid_argument);

    // Points with the wrong number of columns
    arma::fmat bad_points(4, 2, arma::fill::zeros);
    CHECK_THROWS_AS(quadriga_lib::ray_init(80, 1, {0.0f, 0.0f, 0.0f}, 5.0f,
                                           {}, nullptr, nullptr, nullptr,
                                           nullptr, nullptr, nullptr, nullptr, nullptr,
                                           nullptr, nullptr, {}, {}, {}, bad_points),
                    std::invalid_argument);

    // An empty point matrix is treated as absent, not as an error
    arma::fmat empty_points(0, 3, arma::fill::zeros);
    CHECK_NOTHROW(quadriga_lib::ray_init(80, 1, {0.0f, 0.0f, 0.0f}, 5.0f,
                                         {}, nullptr, nullptr, nullptr,
                                         nullptr, nullptr, nullptr, nullptr, nullptr,
                                         nullptr, nullptr, {}, {}, {}, empty_points));

    // Unknown flag
    CHECK_THROWS_WITH(quadriga_lib::ray_init(80, 1, {0.0f, 0.0f, 0.0f}, 5.0f,
                                             "bogus", nullptr, nullptr, nullptr,
                                             nullptr, nullptr, nullptr, nullptr, nullptr,
                                             nullptr, nullptr, {}, {}, {}, {}),
                      "Input 'flags' has the unknown flag 'bogus'; allowed: 'scalar'.");
}

TEST_CASE("ray_init - Launch sphere sizing with mesh")
{
    const float maxpath = 10.0f;
    const float h = 2.0f; // nearest obstacle face at 2 m from the origin
    arma::fmat mesh = quadriga_lib::cube<float>({}, {}, {3.0f, 0.0f, 0.0f});

    arma::fmat orig, dest;
    arma::fcube path_dir;
    arma::uword n = quadriga_lib::ray_init(180, 1, {0.0f, 0.0f, 0.0f}, maxpath,
                                           {}, &orig, &dest, nullptr,
                                           nullptr, nullptr, nullptr, nullptr, &path_dir, nullptr,
                                           nullptr, mesh, {}, {}, {});
    REQUIRE(n == 180);

    // Launch sphere radius, read back from the origins (launch point at the coordinate origin)
    const arma::frowvec O = {0.0f, 0.0f, 0.0f};
    arma::fvec r0 = dist_from(orig, O);

    // Launch sphere never exceeds 0.8 * nearest hit distance (inradius <= r0). Holds regardless
    // of intersect semantics.
    CHECK(r0.max() <= 0.8f * h + 1e-3f);
    CHECK(r0.min() > 0.0f);

    // Auto-sizing should enlarge the sphere well beyond the 1 cm default. This assumes the probe
    // registers hits (double-sided ray-triangle intersection); if it fails, check culling/winding.
    CHECK(r0.max() > 0.1f);

    // Core invariants still hold with a mesh present
    CHECK(arma::approx_equal(row_norms(path_dir.slice(0)), arma::fvec(n, arma::fill::ones), "absdiff", 1e-4f));
    arma::fvec dd = dist_from(dest, O);
    CHECK(arma::approx_equal(dd, arma::fvec(n, arma::fill::value(maxpath)), "absdiff", 1e-3f));
}

TEST_CASE("ray_init - Launch sphere sizing with points only")
{
    const float maxpath = 10.0f;

    // A single receive point at 2 m caps the launch sphere at 0.8 * 2 m
    arma::fmat P = make_points({{2.0f, 0.0f, 0.0f}});
    float r_2m = launch_radius(180, maxpath, {}, P);

    CHECK(r_2m <= 0.8f * 2.0f + 1e-3f);
    CHECK(r_2m > 0.1f); // clearly above the 1 cm default

    // The receive point must never fall inside the launch sphere
    CHECK(r_2m < 2.0f);

    // Doubling the distance doubles the radius: the icosphere centroid factor is identical for
    // both runs, so the ratio is exact up to float rounding
    arma::fmat P4 = make_points({{0.0f, 4.0f, 0.0f}});
    float r_4m = launch_radius(180, maxpath, {}, P4);
    CHECK(std::abs(r_4m / r_2m - 2.0f) < 1e-3f);

    // Only the nearest point matters, and direction is irrelevant
    arma::fmat P_many = make_points({{0.0f, 0.0f, -7.0f}, {2.0f, 0.0f, 0.0f}, {5.0f, 5.0f, 5.0f}});
    float r_many = launch_radius(180, maxpath, {}, P_many);
    CHECK(std::abs(r_many - r_2m) < 1e-4f);
}

TEST_CASE("ray_init - Nearest of mesh and points wins")
{
    const float maxpath = 10.0f;
    arma::fmat mesh = quadriga_lib::cube<float>({}, {}, {3.0f, 0.0f, 0.0f}); // nearest face at 2 m

    float r_mesh_only = launch_radius(180, maxpath, mesh, {});

    // A receive point closer than the mesh takes over the sizing
    arma::fmat P_near = make_points({{-1.0f, 0.0f, 0.0f}}); // 1 m, half the mesh distance
    float r_point_wins = launch_radius(180, maxpath, mesh, P_near);
    CHECK(std::abs(r_point_wins / r_mesh_only - 0.5f) < 1e-3f);

    // A receive point farther than the mesh leaves the mesh-derived radius untouched
    arma::fmat P_far = make_points({{0.0f, -5.0f, 0.0f}});
    float r_mesh_wins = launch_radius(180, maxpath, mesh, P_far);
    CHECK(std::abs(r_mesh_wins - r_mesh_only) < 1e-4f);

    // Neither source is allowed to place an obstacle or a receiver inside the sphere
    CHECK(r_point_wins < 1.0f);
    CHECK(r_mesh_wins < 2.0f);
}

TEST_CASE("ray_init - Launch sphere fallback and clamp with points")
{
    // Every receive point beyond max_path_length falls back to the 1 cm default
    const float maxpath = 5.0f;
    arma::fmat P_far = make_points({{20.0f, 0.0f, 0.0f}, {0.0f, 0.0f, -30.0f}});
    float r_fallback = launch_radius(80, maxpath, {}, P_far);
    CHECK(r_fallback <= 0.01f + 1e-6f);
    CHECK(r_fallback > 0.0f);

    // A receive point that would produce a sub-centimeter radius is clamped to 0.01 m
    arma::fmat P_close = make_points({{0.005f, 0.0f, 0.0f}});
    float r_clamped = launch_radius(80, maxpath, {}, P_close);
    CHECK(std::abs(r_clamped - r_fallback) < 1e-6f); // both sit at the 1 cm floor
}

TEST_CASE("ray_init - Points do not disturb the other outputs")
{
    const arma::frowvec O = {5.0f, -3.0f, 1.0f};
    const float maxpath = 8.0f;

    arma::fmat P = make_points({{5.0f, -3.0f, 4.0f}}); // 3 m above the launch point

    const arma::uword n_freq = 2;

    arma::fmat orig, dest, trivec, tridir, acc_dist;
    arma::fcube path_dir;
    arma::Col<short> mtl_prev, mtl_current, mtl_buffer;
    std::vector<quadriga_lib::path> paths;

    arma::uword n = quadriga_lib::ray_init(180, n_freq, {O(0), O(1), O(2)}, maxpath,
                                           {}, &orig, &dest, &trivec,
                                           &tridir, &mtl_prev, &mtl_current, &mtl_buffer, &path_dir,
                                           &acc_dist, &paths, {}, {}, {}, P);
    REQUIRE(n == 180);

    // Destinations still sit at max_path_length, directions are still unit length
    arma::fvec dd = dist_from(dest, O);
    CHECK(arma::approx_equal(dd, arma::fvec(n, arma::fill::value(maxpath)), "absdiff", 1e-3f));
    CHECK(arma::approx_equal(row_norms(path_dir.slice(0)), arma::fvec(n, arma::fill::ones), "absdiff", 1e-4f));
    CHECK(arma::approx_equal(path_dir.slice(1), path_dir.slice(0), "absdiff", 0.0f));

    // The enlarged launch sphere is reflected in the seeded path length
    arma::fvec r0 = dist_from(orig, O);
    CHECK(r0.max() > 0.1f);
    CHECK(r0.max() < 3.0f); // the receive point stays outside
    for (arma::uword i = 0; i < n; ++i)
        CHECK(std::abs(paths[i].length() - r0(i)) < 1e-4f);

    // State words and accumulators are unaffected
    CHECK(arma::all(mtl_current == 0));
    CHECK((acc_dist.n_rows == n && acc_dist.n_cols == 1 + n_freq));
    CHECK(arma::accu(arma::abs(acc_dist)) == 0.0f);
}
TEST_CASE("ray_init - Sub-mesh acceleration does not change the launch sphere")
{
    // sub_mesh_ind and aabb only speed up the probe. The radius they produce must be bit-identical
    // to the unpartitioned run, otherwise the acceleration is dropping faces.
    const float maxpath = 40.0f;
    arma::fmat mesh = cube_grid();

    arma::fmat mesh_seg;
    arma::u32_vec smi;
    quadriga_lib::triangle_mesh_segmentation<float>(mesh, mesh_seg, smi, 64, 8);
    REQUIRE(smi.n_elem > 1); // a single sub-mesh would make the comparison vacuous

    arma::fmat boxes;
    boxes = quadriga_lib::triangle_mesh_aabb<float>(mesh_seg, smi);
    REQUIRE(boxes.n_rows == smi.n_elem);
    REQUIRE(boxes.n_cols == 6);

    const float r_plain = launch_radius(180, maxpath, mesh_seg, {});
    const float r_smi = launch_radius(180, maxpath, mesh_seg, {}, smi);
    const float r_full = launch_radius(180, maxpath, mesh_seg, {}, smi, boxes);

    CHECK(r_plain > 0.1f); // the probe must register hits, or all three are the 1 cm default
    CHECK(r_smi == r_plain);
    CHECK(r_full == r_plain);

    // The nearest face of the grid is still the one at x = 2, so the known bound holds
    CHECK(r_full <= 0.8f * 2.0f + 1e-3f);
}

TEST_CASE("ray_init - Sub-mesh acceleration alongside receive points")
{
    // The point scan and the accelerated probe feed one shared minimum; whichever is nearer wins
    const float maxpath = 40.0f;
    arma::fmat mesh = cube_grid();

    arma::fmat mesh_seg;
    arma::u32_vec smi;
    quadriga_lib::triangle_mesh_segmentation<float>(mesh, mesh_seg, smi, 64, 8);
    arma::fmat boxes;
    boxes = quadriga_lib::triangle_mesh_aabb<float>(mesh_seg, smi);

    const float r_mesh = launch_radius(180, maxpath, mesh_seg, {}, smi, boxes);

    // A receive point at 1 m, closer than the nearest face at 2 m, halves the radius
    arma::fmat P_near = make_points({{0.0f, 1.0f, 0.0f}});
    const float r_near = launch_radius(180, maxpath, mesh_seg, P_near, smi, boxes);
    CHECK(std::abs(r_near / r_mesh - 0.5f) < 1e-3f);

    // A receive point beyond the mesh leaves the mesh-derived radius untouched
    arma::fmat P_far = make_points({{0.0f, 0.0f, 12.0f}});
    const float r_far = launch_radius(180, maxpath, mesh_seg, P_far, smi, boxes);
    CHECK(r_far == r_mesh);
}

TEST_CASE("ray_init - Sub-mesh and aabb error cases")
{
    arma::fmat mesh = quadriga_lib::cube<float>({}, {}, {3.0f, 0.0f, 0.0f});
    const arma::uword n_face = mesh.n_rows;

    auto call = [&](const arma::u32_vec &smi, const arma::fmat &box)
    {
        return quadriga_lib::ray_init(80, 1, {0.0f, 0.0f, 0.0f}, 10.0f,
                                      {}, nullptr, nullptr, nullptr,
                                      nullptr, nullptr, nullptr, nullptr, nullptr,
                                      nullptr, nullptr, mesh, smi, box, {});
    };

    SECTION("valid baseline")
    {
        arma::u32_vec smi = {0u, 6u};
        arma::fmat box(2, 6, arma::fill::zeros);
        box.col(1).ones(), box.col(3).ones(), box.col(5).ones();
        CHECK_NOTHROW(call(smi, box));
        CHECK_NOTHROW(call(smi, {})); // boxes are optional, not computed internally
        CHECK_NOTHROW(call({}, {}));
    }

    SECTION("sub_mesh_ind must start at 0")
    {
        arma::u32_vec smi = {1u, 6u};
        CHECK_THROWS_AS(call(smi, {}), std::invalid_argument);
    }

    SECTION("sub_mesh_ind must be strictly increasing")
    {
        arma::u32_vec bad = {0u, 6u, 6u};
        CHECK_THROWS_AS(call(bad, {}), std::invalid_argument);

        arma::u32_vec desc = {0u, 8u, 4u};
        CHECK_THROWS_AS(call(desc, {}), std::invalid_argument);
    }

    SECTION("sub_mesh_ind cannot exceed the face count")
    {
        arma::u32_vec smi = {0u, (unsigned)n_face};
        CHECK_THROWS_AS(call(smi, {}), std::invalid_argument);
    }

    SECTION("aabb requires sub_mesh_ind")
    {
        arma::fmat box(1, 6, arma::fill::zeros);
        CHECK_THROWS_AS(call({}, box), std::invalid_argument);
    }

    SECTION("aabb shape must match the partition")
    {
        arma::u32_vec smi = {0u, 6u};

        arma::fmat rows(3, 6, arma::fill::zeros); // three boxes, two sub-meshes
        CHECK_THROWS_AS(call(smi, rows), std::invalid_argument);

        arma::fmat cols(2, 5, arma::fill::zeros); // five columns, not six
        CHECK_THROWS_AS(call(smi, cols), std::invalid_argument);
    }

    SECTION("both are ignored without a mesh")
    {
        // Nothing to probe, so the acceleration inputs are dropped rather than validated
        arma::u32_vec bad = {7u, 3u};
        arma::fmat box(9, 4, arma::fill::zeros);
        CHECK_NOTHROW(quadriga_lib::ray_init(80, 1, {0.0f, 0.0f, 0.0f}, 10.0f,
                                             {}, nullptr, nullptr, nullptr,
                                             nullptr, nullptr, nullptr, nullptr, nullptr,
                                             nullptr, nullptr, {}, bad, box, {}));
    }
}

TEST_CASE("ray_init - Outputs that alias inputs")
{
    arma::fmat mesh = quadriga_lib::cube<float>({}, {}, {3.0f, 0.0f, 0.0f});
    arma::fmat orig, dest, trivec, tridir, acc_dist;
    arma::Col<short> prev, cur, buf;

    auto call = [&](arma::fmat *o, arma::fmat *d, arma::fmat *tv, arma::fmat *td, arma::Col<short> *p, arma::Col<short> *c)
    {
        return quadriga_lib::ray_init(80, 1, {0.0f, 0.0f, 0.0f}, 10.0f, {}, o, d, tv, td, p, c, &buf, nullptr,
                                      &acc_dist, nullptr, mesh, {}, {}, {});
    };
    CHECK_NOTHROW(call(&orig, &dest, &trivec, &tridir, &prev, &cur));

    // Two outputs are the same object
    CHECK_THROWS_AS(call(&orig, &orig, &trivec, &tridir, &prev, &cur), std::invalid_argument);
    CHECK_THROWS_AS(call(&orig, &dest, &trivec, &trivec, &prev, &cur), std::invalid_argument);
    CHECK_THROWS_AS(call(&orig, &dest, &trivec, &tridir, &prev, &prev), std::invalid_argument);

    // An output is the mesh
    CHECK_THROWS_AS(call(&orig, &mesh, &trivec, &tridir, &prev, &cur), std::invalid_argument);
}

TEST_CASE("ray_init and ray_progress - Origin position shape")
{
    // orig_pos: [3, 1] and [1, 3] give the same rays; other sizes throw before any output is written
    const arma::fmat bad[] = {arma::fmat(2, 1, arma::fill::zeros), arma::fmat(4, 1, arma::fill::zeros), arma::fmat(),
                              arma::fmat(3, 3, arma::fill::zeros)};
    const arma::fmat o = arma::fvec{1.0f, 2.0f, 3.0f};
    arma::fmat orig, dest, orig_row, dest_row;
    const arma::uword n = quadriga_lib::ray_init(100, 1, o, 5.0f, {}, &orig, &dest);
    const arma::uword n_row = quadriga_lib::ray_init(100, 1, arma::fmat(o.t()), 5.0f, {}, &orig_row, &dest_row);
    CHECK(n == n_row);
    CHECK(arma::approx_equal(orig, orig_row, "absdiff", 0.0f));
    CHECK(arma::approx_equal(dest, dest_row, "absdiff", 0.0f));

    const arma::fmat mesh;
    const arma::uvec mtl_ind;
    const std::unordered_map<std::string, std::vector<float>> mtl_prop;
    const arma::fvec center_freq = {1.0e9f};
    arma::Col<short> prev, cur, buf;
    arma::fcube path_dir;
    arma::fmat acc_dist;
    std::vector<quadriga_lib::path> paths;
    for (const arma::fmat &b : bad)
    {
        arma::fmat d = dest;
        CHECK_THROWS_WITH(quadriga_lib::ray_init(100, 1, b, 5.0f, {}, &orig, &d), Catch::Matchers::ContainsSubstring("Input 'orig_pos' must have 3 elements"));
        CHECK(arma::approx_equal(d, dest, "absdiff", 0.0f));
        CHECK_THROWS_WITH(quadriga_lib::ray_progress(mesh, mtl_ind, mtl_prop, center_freq, b, orig, d, prev, cur, buf, path_dir, acc_dist, paths, "refract", nullptr, nullptr, {}, {}, 20, 10, 10, 2, -140.0f, 3.0f, 0.15f),
                          Catch::Matchers::ContainsSubstring("Input 'orig_pos' must have 3 elements"));
        CHECK(arma::approx_equal(d, dest, "absdiff", 0.0f));
    }
}

TEST_CASE("ray_init - More than 127 frequencies")
{
    // The path layout holds 1 to 127 frequencies; the other outputs have no such limit
    arma::fmat orig(1, 3, arma::fill::value(7.0f)), dest = orig, acc;
    arma::fcube pd;
    std::vector<quadriga_lib::path> paths;
    CHECK_THROWS_WITH(quadriga_lib::ray_init(200, 128, {0.0f, 0.0f, 0.0f}, 100.0f, {}, &orig, &dest, nullptr, nullptr,
                                             nullptr, nullptr, nullptr, &pd, &acc, &paths),
                      Catch::Matchers::ContainsSubstring("n_freq"));
    CHECK(paths.empty()); // nothing written
    CHECK(orig.n_rows == 1);
    CHECK(dest(0, 2) == 7.0f);

    CHECK(quadriga_lib::ray_init(200, 128, {0.0f, 0.0f, 0.0f}, 100.0f, {}, &orig, &dest, nullptr, nullptr, nullptr,
                                 nullptr, nullptr, &pd, &acc) == 180);
    CHECK(pd.n_slices == 128);
    CHECK(acc.n_cols == 129);

    CHECK(quadriga_lib::ray_init(200, 127, {0.0f, 0.0f, 0.0f}, 100.0f, {}, nullptr, nullptr, nullptr, nullptr,
                                 nullptr, nullptr, nullptr, nullptr, nullptr, &paths) == 180);
    CHECK(paths[179].n_freq() == 127);
}
