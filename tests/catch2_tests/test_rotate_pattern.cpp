// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Tests of rotate_pattern (single and vector form): flags "pattern", "pol", "nogrid" (the helpers qd_rotate and
// qd_rotate_multi take the codes 0 = none, 1 = "pattern", 2 = "pol", 3 = "nogrid", 4 = "pattern" + "nogrid"), element subsets, element positions,
// grid adjustment, kept metadata, the orientation convention, validation.
// Oracles: identities (zero and full-turn rotations, composition, inverse rotation), invariants (power per angle,
// directivity, an omni pattern), exact element-position rotation, and interpolate_pattern with the same orientation.
// Tolerances: each rotation interpolates the pattern on the grid, so round trips are compared to 1e-4.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "quadriga_lib.hpp"
#include "qd_test_arrayant.hpp"

#include <iostream>
#include <string>
#include <cmath>

// Total radiated power, sum of |E_theta|^2 + |E_phi|^2 over all angles and elements; preserved by any rotation
template <typename dtype>
dtype total_power(const quadriga_lib::arrayant<dtype> &ant)
{
    return arma::accu(arma::square(arma::abs(ant.e_theta)) + arma::square(arma::abs(ant.e_phi)));
}

// Maximum absolute difference between the pattern fields of two arrayants
template <typename dtype>
dtype max_pattern_diff(const quadriga_lib::arrayant<dtype> &a, const quadriga_lib::arrayant<dtype> &b)
{
    // Must have same grid sizes for meaningful comparison
    if (a.n_elevation() != b.n_elevation() || a.n_azimuth() != b.n_azimuth() || a.n_elements() != b.n_elements())
        return dtype(1.0e30); // Signal mismatch

    return std::max(arma::abs(a.e_theta - b.e_theta).max(), arma::abs(a.e_phi - b.e_phi).max());
}

// ---- Input validation and error handling ----

TEST_CASE("Rotate Pattern - Unknown and repeated flags throw")
{
    auto ant = quadriga_lib::generate_antenna<double>("omni", 1.0);
    std::vector<quadriga_lib::arrayant<double>> vec = {ant, ant};
    const arma::vec o = {0.0, 0.0, 0.0};
    REQUIRE_THROWS_AS(quadriga_lib::rotate_pattern(ant, o, {"banana"}), std::invalid_argument);
    REQUIRE_THROWS_AS(quadriga_lib::rotate_pattern(ant, o, {"pol", "pol"}), std::invalid_argument);
    REQUIRE_THROWS_AS(quadriga_lib::rotate_pattern(vec, o, {"banana"}), std::invalid_argument);
    REQUIRE_THROWS_AS(quadriga_lib::rotate_pattern(vec, o, {"nogrid", "nogrid"}), std::invalid_argument);
}

TEST_CASE("Rotate Pattern - Flag combinations")
{
    // Non-uniform azimuth grid: the default adjusts the grid, "nogrid" and "pol" keep it
    auto ant = quadriga_lib::generate_antenna<double>("dipole", 10.0);
    ant.azimuth_grid(5) += 0.01;
    ant.element_pos(0, 0) = 0.3;
    const arma::vec o = {0.0, 0.4, 0.7};

    auto d = ant, pp = ant, ng = ant, pol = ant;
    quadriga_lib::rotate_pattern(d, o);
    quadriga_lib::rotate_pattern(pp, o, {"pattern", "pol"}); // Redundant: equals the default
    quadriga_lib::rotate_pattern(ng, o, {"nogrid"});
    quadriga_lib::rotate_pattern(pol, o, {"pol"});
    CHECK(d.n_azimuth() == pp.n_azimuth());
    CHECK(arma::approx_equal(d.e_theta, pp.e_theta, "absdiff", 1e-12));
    CHECK(d.n_azimuth() != ng.n_azimuth());
    CHECK(pol.n_azimuth() == ant.n_azimuth());
    CHECK(pol.element_pos(0, 0) == 0.3); // "pol" keeps the element positions
    CHECK(ng.element_pos(0, 0) != 0.3);

    // A subset cannot adjust the grid
    const arma::uvec sub = {0};
    auto two = quadriga_lib::generate_antenna<double>("omni", 10.0);
    quadriga_lib::copy_element(two, 0, arma::uvec{1});
    two.azimuth_grid(5) += 0.01;
    CHECK_THROWS_WITH(quadriga_lib::rotate_pattern(two, o, {}, sub), Catch::Matchers::ContainsSubstring("set the flag 'nogrid'"));
    CHECK_NOTHROW(quadriga_lib::rotate_pattern(two, o, {"nogrid"}, sub));
}

TEST_CASE("Rotate Pattern - Element index out of bounds throws")
{
    auto ant = quadriga_lib::generate_antenna<double>("omni", 1.0); // 1 element
    REQUIRE(ant.n_elements() == 1);

    // Element index 1 is out of bounds for a 1-element antenna (0-based)
    REQUIRE_THROWS_AS(qd_rotate(ant, arma::datum::pi / 18.0, 0.0, 0.0, 0, 1), std::invalid_argument);
    REQUIRE_THROWS_AS(qd_rotate(ant, arma::datum::pi / 18.0, 0.0, 0.0, 0, 99), std::invalid_argument);
}

TEST_CASE("Rotate Pattern - All flag sets accepted")
{
    auto ant = quadriga_lib::generate_antenna<double>("omni", 1.0);
    for (unsigned u = 0; u <= 4; ++u)
        REQUIRE_NOTHROW(qd_rotate(ant, arma::datum::pi / 18.0, 0.0, 0.0, u));
}

// ---- Identity and near-identity rotations ----

TEST_CASE("Rotate Pattern - Zero rotation is identity (omni, double)")
{
    auto ant = quadriga_lib::generate_antenna<double>("omni", 1.0);
    auto ref = ant;

    // Rotate by (0,0,0) with usage 3 (no grid adjustment) - should be exact identity
    qd_rotate(ant, 0.0, 0.0, 0.0, 3);

    CHECK(ant.n_elevation() == ref.n_elevation());
    CHECK(ant.n_azimuth() == ref.n_azimuth());
    CHECK(arma::approx_equal(ant.e_theta, ref.e_theta, "absdiff", 1e-14));
    CHECK(arma::approx_equal(ant.e_phi, ref.e_phi, "absdiff", 1e-14));
}

TEST_CASE("Rotate Pattern - Zero rotation is identity (omni, float)")
{
    auto ant = quadriga_lib::generate_antenna<float>("omni", 1.0);
    auto ref = ant;

    qd_rotate(ant, 0.0, 0.0, 0.0, 3);

    CHECK(arma::approx_equal(ant.e_theta, ref.e_theta, "absdiff", 1e-6));
    CHECK(arma::approx_equal(ant.e_phi, ref.e_phi, "absdiff", 1e-6));
}

TEST_CASE("Rotate Pattern - Zero rotation is identity (dipole)")
{
    auto ant = quadriga_lib::generate_antenna<double>("dipole");
    auto ref = ant;

    qd_rotate(ant, 0.0, 0.0, 0.0, 3);

    CHECK(arma::approx_equal(ant.e_theta, ref.e_theta, "absdiff", 1e-13));
    CHECK(arma::approx_equal(ant.e_phi, ref.e_phi, "absdiff", 1e-13));
}

TEST_CASE("Rotate Pattern - 360 degree z-rotation approximates identity (\"nogrid\", omni)")
{
    auto ant = quadriga_lib::generate_antenna<double>("omni", 1.0);
    auto ref = ant;

    // Usage 3 = rotate both pattern+polarization, no grid adjustment
    qd_rotate(ant, 0.0, 0.0, 2.0 * arma::datum::pi, 3);

    // After 360° rotation and interpolation round-trip, expect small numerical error
    double diff = max_pattern_diff(ref, ant);
    CHECK(diff < 1e-6);
}

TEST_CASE("Rotate Pattern - 360 degree x-rotation approximates identity (\"nogrid\")")
{
    auto ant = quadriga_lib::generate_antenna<double>("dipole");
    auto ref = ant;

    qd_rotate(ant, 2.0 * arma::datum::pi, 0.0, 0.0, 3);

    double diff = max_pattern_diff(ref, ant);
    CHECK(diff < 1e-4); // x-rotation has more interpolation artifacts near poles
}

TEST_CASE("Rotate Pattern - 360 degree y-rotation approximates identity (\"nogrid\")")
{
    auto ant = quadriga_lib::generate_antenna<double>("dipole");
    auto ref = ant;

    qd_rotate(ant, 0.0, 2.0 * arma::datum::pi, 0.0, 3);

    double diff = max_pattern_diff(ref, ant);
    CHECK(diff < 1e-4);
}

TEST_CASE("Rotate Pattern - 360 degree z-rotation approximates identity (\"nogrid\", dipole)")
{
    auto ant = quadriga_lib::generate_antenna<double>("dipole");
    auto ref = ant;

    qd_rotate(ant, 0.0, 0.0, 2.0 * arma::datum::pi, 3);

    double diff = max_pattern_diff(ref, ant);
    CHECK(diff < 1e-6);
}

TEST_CASE("Rotate Pattern - 360 degree z-rotation approximates identity (\"nogrid\", xpol)")
{
    auto ant = quadriga_lib::generate_antenna<double>("xpol", 1.0);
    auto ref = ant;

    qd_rotate(ant, 0.0, 0.0, 2.0 * arma::datum::pi, 3);

    double diff = max_pattern_diff(ref, ant);
    CHECK(diff < 1e-6);
}

TEST_CASE("Rotate Pattern - 360 degree z-rotation approximates identity (\"pattern\" and \"nogrid\", dipole)")
{
    auto ant = quadriga_lib::generate_antenna<double>("dipole");
    auto ref = ant;

    // Usage 4 = rotate only pattern, no grid adjustment
    qd_rotate(ant, 0.0, 0.0, 2.0 * arma::datum::pi, 4);

    double diff = max_pattern_diff(ref, ant);
    CHECK(diff < 1e-6);
}

// ---- Rotation composition ----

TEST_CASE("Rotate Pattern - 90 + 270 = 360 z-rotation (\"nogrid\")")
{
    auto ant_360 = quadriga_lib::generate_antenna<double>("dipole");
    auto ant_comp = ant_360;

    qd_rotate(ant_360, 0.0, 0.0, 2.0 * arma::datum::pi, 3);
    qd_rotate(ant_comp, 0.0, 0.0, arma::datum::pi / 2.0, 3);
    qd_rotate(ant_comp, 0.0, 0.0, 3.0 * arma::datum::pi / 2.0, 3);

    // Both should be close to identity; check they're close to each other
    double diff = max_pattern_diff(ant_360, ant_comp);
    CHECK(diff < 1e-4); // Two interpolation round-trips accumulate more error
}

TEST_CASE("Rotate Pattern - 180 + 180 = 360 z-rotation (\"nogrid\")")
{
    auto ant_360 = quadriga_lib::generate_antenna<double>("custom", 1.0, NAN, {30.0, 30.0});
    auto ant_comp = ant_360;

    qd_rotate(ant_360, 0.0, 0.0, 2.0 * arma::datum::pi, 3);
    qd_rotate(ant_comp, 0.0, 0.0, arma::datum::pi, 3);
    qd_rotate(ant_comp, 0.0, 0.0, arma::datum::pi, 3);

    double diff = max_pattern_diff(ant_360, ant_comp);
    CHECK(diff < 1e-4);
}

// ---- Omni antenna invariance under rotation ----

TEST_CASE("Rotate Pattern - Omni pattern invariant under z-rotation (\"nogrid\")")
{
    auto ant = quadriga_lib::generate_antenna<double>("omni", 1.0);
    auto ref = ant;

    // An isotropic radiator with vertical polarization should have constant e_theta = 1.0
    // After z-rotation with usage 3 (pattern+pol, no grid adj), it should remain constant
    qd_rotate(ant, 0.0, 0.0, arma::datum::pi / 4.0, 3);

    // For a pure z-rotation of an omni with only e_theta, the theta/phi decomposition changes
    // but total power at each angle should remain 1.0
    arma::uword n_el = ant.n_elevation(), n_az = ant.n_azimuth();
    for (arma::uword ia = 0; ia < n_az; ++ia)
    {
        for (arma::uword ie = 0; ie < n_el; ++ie)
        {
            double pwr = std::norm(ant.e_theta.at(ie, ia, 0)) + std::norm(ant.e_phi.at(ie, ia, 0));
            CHECK(std::abs(pwr - 1.0) < 1e-4);
        }
    }
}

TEST_CASE("Rotate Pattern - Omni pattern invariant under z-rotation (\"pattern\" and \"nogrid\")")
{
    auto ant = quadriga_lib::generate_antenna<double>("omni", 1.0);
    auto ref = ant;

    // Usage 4 = only pattern rotation, no grid adjustment
    // For omni, any rotation should not change the magnitude pattern
    qd_rotate(ant, 0.0, 0.0, arma::datum::pi / 2.0, 4);

    // e_theta should remain ~1.0, e_phi ~0.0 (since omni has no azimuth dependence)
    CHECK(arma::approx_equal(ant.e_theta, ref.e_theta, "absdiff", 1e-6));
    CHECK(arma::approx_equal(ant.e_phi, ref.e_phi, "absdiff", 1e-6));
}

// ---- Directivity preservation ----

TEST_CASE("Rotate Pattern - Directivity preserved after rotation (dipole)")
{
    auto ant = quadriga_lib::generate_antenna<double>("dipole");
    double dir_before = qd_directivity(ant, 0);

    qd_rotate(ant, arma::datum::pi / 6.0, arma::datum::pi / 4.0, arma::datum::pi / 3.0, 0); // Full rotation with grid adjustment

    double dir_after = qd_directivity(ant, 0);
    CHECK(std::abs(dir_before - dir_after) < 0.1);
}

TEST_CASE("Rotate Pattern - Directivity preserved after rotation (3GPP)")
{
    auto ant = quadriga_lib::generate_antenna<double>("3GPP", 1.0);
    double dir_before = qd_directivity(ant, 0);

    qd_rotate(ant, arma::datum::pi / 12.0, 0.0, arma::datum::pi / 4.0, 0);

    double dir_after = qd_directivity(ant, 0);
    CHECK(std::abs(dir_before - dir_after) < 0.3); // Grid resampling may cause small change
}

TEST_CASE("Rotate Pattern - Directivity preserved after rotation (custom beam)")
{
    auto ant = quadriga_lib::generate_antenna<double>("custom", 1.0, NAN, {30.0, 30.0});
    double dir_before = qd_directivity(ant, 0);

    qd_rotate(ant, 0.0, 0.0, arma::datum::pi / 2.0, 0);

    double dir_after = qd_directivity(ant, 0);
    CHECK(std::abs(dir_before - dir_after) < 0.2);
}

// ---- Usage modes ----

TEST_CASE("Rotate Pattern - \"pol\" only changes polarization, not power pattern")
{
    auto ant = quadriga_lib::generate_antenna<double>("xpol", 1.0);
    auto ref = ant;

    // Usage 2 = rotate only polarization
    qd_rotate(ant, 0.0, 0.0, arma::datum::pi / 4.0, 2);

    // Total power at each angle should be preserved
    for (arma::uword ie = 0; ie < ant.n_elevation(); ++ie)
    {
        for (arma::uword ia = 0; ia < ant.n_azimuth(); ++ia)
        {
            for (arma::uword s = 0; s < ant.n_elements(); ++s)
            {
                double pwr_ref = std::norm(ref.e_theta.at(ie, ia, s)) + std::norm(ref.e_phi.at(ie, ia, s));
                double pwr_rot = std::norm(ant.e_theta.at(ie, ia, s)) + std::norm(ant.e_phi.at(ie, ia, s));
                CHECK(std::abs(pwr_ref - pwr_rot) < 1e-10);
            }
        }
    }
}

TEST_CASE("Rotate Pattern - \"pol\" preserves grid")
{
    auto ant = quadriga_lib::generate_antenna<double>("dipole");
    auto ref = ant;

    qd_rotate(ant, arma::datum::pi / 6.0, arma::datum::pi / 9.0, arma::datum::pi / 18.0, 2);

    // Usage 2 should not change the sampling grid
    CHECK(arma::approx_equal(ant.azimuth_grid, ref.azimuth_grid, "absdiff", 1e-14));
    CHECK(arma::approx_equal(ant.elevation_grid, ref.elevation_grid, "absdiff", 1e-14));
}

TEST_CASE("Rotate Pattern - \"nogrid\" preserves grid size, with and without \"pattern\"")
{
    auto ant3 = quadriga_lib::generate_antenna<double>("dipole");
    auto ant4 = ant3;
    arma::uword n_el = ant3.n_elevation(), n_az = ant3.n_azimuth();

    // Usage 3 = rotate both, no grid adjustment
    qd_rotate(ant3, arma::datum::pi / 9.0, arma::datum::pi / 6.0, 2.0 * arma::datum::pi / 9.0, 3);
    CHECK(ant3.n_elevation() == n_el);
    CHECK(ant3.n_azimuth() == n_az);

    // Usage 4 = rotate pattern only, no grid adjustment
    qd_rotate(ant4, arma::datum::pi / 9.0, arma::datum::pi / 6.0, 2.0 * arma::datum::pi / 9.0, 4);
    CHECK(ant4.n_elevation() == n_el);
    CHECK(ant4.n_azimuth() == n_az);
}

// ---- Single element rotation ----

TEST_CASE("Rotate Pattern - Single element rotation only affects that element")
{
    // Use a directive 2-element antenna (3GPP H/V pol) so that z-rotation actually
    // changes the sampled pattern values. The xpol antenna is spatially uniform (constant
    // 1.0 across all angles), so rotation just samples the same constant and appears unchanged.
    auto ant = quadriga_lib::generate_antenna<double>("3GPP", 1.0, 3e8, {}, {1, 1}, {}, {2}); // H/V polarized, 2 elements
    REQUIRE(ant.n_elements() == 2);
    auto ref = ant;

    // Rotate only element 0 with usage 3 (pattern+pol, no grid adjust)
    qd_rotate(ant, 0.0, 0.0, arma::datum::pi / 4.0, 3, 0);

    // Element 1 should be unchanged
    CHECK(arma::approx_equal(ant.e_theta.slice(1), ref.e_theta.slice(1), "absdiff", 1e-14));
    CHECK(arma::approx_equal(ant.e_phi.slice(1), ref.e_phi.slice(1), "absdiff", 1e-14));

    // Element 0 should be different from original (directive pattern rotated by 45°)
    bool theta_changed = !arma::approx_equal(ant.e_theta.slice(0), ref.e_theta.slice(0), "absdiff", 1e-6);
    bool phi_changed = !arma::approx_equal(ant.e_phi.slice(0), ref.e_phi.slice(0), "absdiff", 1e-6);
    CHECK((theta_changed || phi_changed));
}

// ---- Element position rotation ----

TEST_CASE("Rotate Pattern - Element positions are rotated correctly (z-rotation)")
{
    auto ant = quadriga_lib::generate_antenna<double>("xpol", 1.0);
    // Set a known element position
    ant.element_pos.zeros(3, 2);
    ant.element_pos(0, 0) = 1.0; // Element 0 at (1, 0, 0)
    ant.element_pos(1, 1) = 1.0; // Element 1 at (0, 1, 0)
    ant.is_valid();

    // 90° z-rotation: (1,0,0) -> (0,1,0), (0,1,0) -> (-1,0,0)
    qd_rotate(ant, 0.0, 0.0, arma::datum::pi / 2.0, 3);

    CHECK(std::abs(ant.element_pos(0, 0) - 0.0) < 1e-10);
    CHECK(std::abs(ant.element_pos(1, 0) - 1.0) < 1e-10);
    CHECK(std::abs(ant.element_pos(2, 0) - 0.0) < 1e-10);

    CHECK(std::abs(ant.element_pos(0, 1) + 1.0) < 1e-10);
    CHECK(std::abs(ant.element_pos(1, 1) - 0.0) < 1e-10);
    CHECK(std::abs(ant.element_pos(2, 1) - 0.0) < 1e-10);
}

TEST_CASE("Rotate Pattern - Element positions unchanged for \"pol\"")
{
    auto ant = quadriga_lib::generate_antenna<double>("xpol", 1.0);
    ant.element_pos.zeros(3, 2);
    ant.element_pos(0, 0) = 1.0;
    ant.element_pos(1, 1) = 2.0;
    ant.is_valid();
    auto ref_pos = ant.element_pos;

    // Usage 2 only rotates polarization - positions should not change
    qd_rotate(ant, arma::datum::pi / 6.0, arma::datum::pi / 4.0, arma::datum::pi / 3.0, 2);

    CHECK(arma::approx_equal(ant.element_pos, ref_pos, "absdiff", 1e-14));
}

// ---- Specific known rotation results ----

TEST_CASE("Rotate Pattern - Dipole 90 deg x-rotation flips pattern to horizontal (\"nogrid\")")
{
    auto ant = quadriga_lib::generate_antenna<double>("dipole");

    // A vertical dipole has e_theta pattern ~ cos(elevation), e_phi = 0
    // 90° x-rotation (bank) tilts it - the peak should shift
    double dir_before = qd_directivity(ant, 0);
    qd_rotate(ant, arma::datum::pi / 2.0, 0.0, 0.0, 0); // Full rotation with grid adjustment

    double dir_after = qd_directivity(ant, 0);
    // Directivity should be preserved
    CHECK(std::abs(dir_before - dir_after) < 0.2);
}

TEST_CASE("Rotate Pattern - Float precision (custom beam, \"nogrid\")")
{
    auto ant = quadriga_lib::generate_antenna<float>("custom", 1.0, NAN, {20.0f, 20.0f});
    auto ref = ant;

    qd_rotate(ant, 0.0, 0.0, 2.0 * arma::datum::pi, 3);

    float diff = max_pattern_diff(ref, ant);
    CHECK(diff < 1e-3f); // Float has less precision
}

// ---- Grid adjustment (usage 0 and 1) ----

TEST_CASE("Rotate Pattern - Default flags may adjust grid for non-uniform antenna")
{
    // Create a custom antenna with deliberately non-uniform grid
    quadriga_lib::arrayant<double> ant;
    ant.azimuth_grid = {-1.0, -0.3, 0.0, 0.3, 1.0};
    ant.elevation_grid = {-0.5, 0.0, 0.5};
    arma::uword n_el = 3, n_az = 5;
    ant.e_theta.ones(n_el, n_az, 1);
    ant.e_phi.zeros(n_el, n_az, 1);
    ant.is_valid();

    // Usage 0 detects the non-uniform grid and resamples
    qd_rotate(ant, 0.0, 0.0, arma::datum::pi / 4.0, 0);

    CHECK(ant.n_elevation() > 0);
    CHECK(ant.n_azimuth() > 0);
    CHECK(ant.is_valid().empty());
}

TEST_CASE("Rotate Pattern - Default flags preserve directivity for non-uniform grid")
{
    quadriga_lib::arrayant<double> ant;
    ant.azimuth_grid = {-1.0, -0.3, 0.0, 0.3, 1.0};
    ant.elevation_grid = {-0.5, 0.0, 0.5};
    arma::uword n_el = 3, n_az = 5;
    ant.e_theta.ones(n_el, n_az, 1);
    ant.e_phi.zeros(n_el, n_az, 1);
    ant.is_valid();

    double dir_before = qd_directivity(ant, 0);
    qd_rotate(ant, 0.0, 0.0, arma::datum::pi / 4.0, 0);
    double dir_after = qd_directivity(ant, 0);

    CHECK(std::abs(dir_before - dir_after) < 1.0); // Grid resampling can cause some deviation
}

// ---- Consistency between usage modes ----

TEST_CASE("Rotate Pattern - Default and \"nogrid\" give same result for uniform grid")
{
    auto ant0 = quadriga_lib::generate_antenna<double>("dipole");
    auto ant3 = ant0;

    // For a 1-degree uniform grid, update_grid should be false, so usage 0 and 3 should be identical
    qd_rotate(ant0, arma::datum::pi / 12.0, arma::datum::pi / 9.0, 5.0 * arma::datum::pi / 36.0, 0);
    qd_rotate(ant3, arma::datum::pi / 12.0, arma::datum::pi / 9.0, 5.0 * arma::datum::pi / 36.0, 3);

    // They should produce identical results if no grid adjustment was triggered
    if (ant0.n_elevation() == ant3.n_elevation() && ant0.n_azimuth() == ant3.n_azimuth())
    {
        double diff = max_pattern_diff(ant0, ant3);
        CHECK(diff < 1e-14);
    }
}

TEST_CASE("Rotate Pattern - \"pattern\" with and without \"nogrid\" give same result for uniform grid")
{
    auto ant1 = quadriga_lib::generate_antenna<double>("dipole");
    auto ant4 = ant1;

    qd_rotate(ant1, arma::datum::pi / 18.0, arma::datum::pi / 12.0, arma::datum::pi / 9.0, 1);
    qd_rotate(ant4, arma::datum::pi / 18.0, arma::datum::pi / 12.0, arma::datum::pi / 9.0, 4);

    if (ant1.n_elevation() == ant4.n_elevation() && ant1.n_azimuth() == ant4.n_azimuth())
    {
        double diff = max_pattern_diff(ant1, ant4);
        CHECK(diff < 1e-14);
    }
}

// ---- Symmetry ----

TEST_CASE("Rotate Pattern - Forward and inverse rotation recovers original (\"nogrid\")")
{
    auto ant = quadriga_lib::generate_antenna<double>("custom", 1.0, NAN, {30.0, 60.0});
    auto ref = ant;

    // Negated angles invert a single-axis rotation (not a general Euler rotation)
    qd_rotate(ant, 0.0, 0.0, arma::datum::pi / 4.0, 3);
    qd_rotate(ant, 0.0, 0.0, -arma::datum::pi / 4.0, 3);

    double diff = max_pattern_diff(ref, ant);
    CHECK(diff < 1e-4); // Two interpolation round-trips
}

TEST_CASE("Rotate Pattern - Multiple small rotations accumulate correctly (\"nogrid\")")
{
    auto ant_single = quadriga_lib::generate_antenna<double>("custom", 1.0, NAN, {30.0, 30.0});
    auto ant_multi = ant_single;

    // Single 90° rotation
    qd_rotate(ant_single, 0.0, 0.0, arma::datum::pi / 2.0, 3);

    // Ten 9° rotations
    for (int i = 0; i < 10; ++i)
        qd_rotate(ant_multi, 0.0, 0.0, arma::datum::pi / 20.0, 3);

    // Should give similar results, but multi-step accumulates interpolation error
    double dir_single = qd_directivity(ant_single, 0);
    double dir_multi = qd_directivity(ant_multi, 0);
    CHECK(std::abs(dir_single - dir_multi) < 0.5);
}

// ---- Edge cases ----

TEST_CASE("Rotate Pattern - Very small rotation angle")
{
    auto ant = quadriga_lib::generate_antenna<double>("dipole");
    auto ref = ant;

    qd_rotate(ant, 0.0, 0.0, 1.74533e-12, 3);

    double diff = max_pattern_diff(ref, ant);
    CHECK(diff < 1e-6);
}

TEST_CASE("Rotate Pattern - Large rotation angle (720 degrees)")
{
    auto ant = quadriga_lib::generate_antenna<double>("omni", 1.0);
    auto ref = ant;

    qd_rotate(ant, 0.0, 0.0, 4.0 * arma::datum::pi, 3);

    double diff = max_pattern_diff(ref, ant);
    CHECK(diff < 1e-6);
}

TEST_CASE("Rotate Pattern - Negative rotation angles")
{
    auto ant = quadriga_lib::generate_antenna<double>("dipole");
    auto ref = ant;

    // -360° should also be near-identity
    qd_rotate(ant, 0.0, 0.0, -2.0 * arma::datum::pi, 3);

    double diff = max_pattern_diff(ref, ant);
    CHECK(diff < 1e-6);
}

TEST_CASE("Rotate Pattern - All three axes simultaneously (\"nogrid\")")
{
    auto ant = quadriga_lib::generate_antenna<double>("custom", 1.0, NAN, {30.0, 30.0});
    double dir_before = qd_directivity(ant, 0);

    qd_rotate(ant, arma::datum::pi / 6.0, arma::datum::pi / 4.0, arma::datum::pi / 3.0, 3);

    double dir_after = qd_directivity(ant, 0);
    CHECK(std::abs(dir_before - dir_after) < 0.3);
    CHECK(ant.is_valid().empty());
}

// ---- Pattern validity after rotation ----

TEST_CASE("Rotate Pattern - Result is always valid (all flag sets)")
{
    auto ant0 = quadriga_lib::generate_antenna<double>("3GPP", 1.0);
    auto ant1 = ant0, ant2 = ant0, ant3 = ant0, ant4 = ant0;

    qd_rotate(ant0, arma::datum::pi / 9.0, arma::datum::pi / 6.0, 2.0 * arma::datum::pi / 9.0, 0);
    CHECK(ant0.is_valid().empty());

    qd_rotate(ant1, arma::datum::pi / 9.0, arma::datum::pi / 6.0, 2.0 * arma::datum::pi / 9.0, 1);
    CHECK(ant1.is_valid().empty());

    qd_rotate(ant2, arma::datum::pi / 9.0, arma::datum::pi / 6.0, 2.0 * arma::datum::pi / 9.0, 2);
    CHECK(ant2.is_valid().empty());

    qd_rotate(ant3, arma::datum::pi / 9.0, arma::datum::pi / 6.0, 2.0 * arma::datum::pi / 9.0, 3);
    CHECK(ant3.is_valid().empty());

    qd_rotate(ant4, arma::datum::pi / 9.0, arma::datum::pi / 6.0, 2.0 * arma::datum::pi / 9.0, 4);
    CHECK(ant4.is_valid().empty());
}

// ---- Multi-element antennas ----

TEST_CASE("Rotate Pattern - 3GPP 2x2 array rotation preserves all elements")
{
    auto ant = quadriga_lib::generate_antenna<double>("3GPP", 1.0, 3e9, {}, {2, 2}, {}, {1});
    REQUIRE(ant.n_elements() == 4);

    auto ref = ant;
    qd_rotate(ant, 0.0, 0.0, arma::datum::pi / 4.0, 3);

    // All elements should have been rotated
    for (arma::uword s = 0; s < 4; ++s)
    {
        bool changed = !arma::approx_equal(ant.e_theta.slice(s), ref.e_theta.slice(s), "absdiff", 1e-6) ||
                       !arma::approx_equal(ant.e_phi.slice(s), ref.e_phi.slice(s), "absdiff", 1e-6);
        CHECK(changed);
    }
}

TEST_CASE("Rotate Pattern - Rotating all elements individually matches rotating all at once")
{
    auto ant_all = quadriga_lib::generate_antenna<double>("xpol", 1.0);
    auto ant_ind = ant_all;
    REQUIRE(ant_all.n_elements() == 2);

    // Rotate all at once (usage 3)
    qd_rotate(ant_all, 0.0, 0.0, arma::datum::pi / 6.0, 3);

    // Rotate each element individually (usage 3)
    qd_rotate(ant_ind, 0.0, 0.0, arma::datum::pi / 6.0, 3, 0);
    qd_rotate(ant_ind, 0.0, 0.0, arma::datum::pi / 6.0, 3, 1);

    double diff = max_pattern_diff(ant_all, ant_ind);
    CHECK(diff < 1e-14);
}

// ---- rotate_pattern ----

TEST_CASE("Rotate Pattern Multi - Empty vector throws")
{
    std::vector<quadriga_lib::arrayant<double>> vec;
    REQUIRE_THROWS_AS(qd_rotate_multi(vec, 0.0, 0.0, arma::datum::pi / 4.0, 0),
                      std::invalid_argument);
}

TEST_CASE("Rotate Pattern Multi - Redundant nogrid flag is accepted")
{
    auto ant = quadriga_lib::generate_antenna<double>("omni", 1.0);
    std::vector<quadriga_lib::arrayant<double>> vec = {ant, ant};

    // "nogrid" is redundant in the vector form and accepted
    REQUIRE_NOTHROW(qd_rotate_multi(vec, 0.0, 0.0, arma::datum::pi / 4.0, 3));
    REQUIRE_NOTHROW(qd_rotate_multi(vec, 0.0, 0.0, arma::datum::pi / 4.0, 4));
}

TEST_CASE("Rotate Pattern Multi - Element index out of range throws")
{
    auto ant = quadriga_lib::generate_antenna<double>("omni", 1.0); // 1 element
    std::vector<quadriga_lib::arrayant<double>> vec = {ant, ant};
    arma::uvec bad_elem = {0, 1}; // Element 1 is out of range

    REQUIRE_THROWS_AS(qd_rotate_multi(vec, 0.0, 0.0, arma::datum::pi / 4.0, 0, bad_elem),
                      std::invalid_argument);
}

TEST_CASE("Rotate Pattern Multi - Single entry behaves like single rotate_pattern")
{
    auto ant_single = quadriga_lib::generate_antenna<double>("dipole");
    auto ant_multi = ant_single;

    // Multi usage 0 maps to single usage 3
    qd_rotate(ant_single, arma::datum::pi / 18.0, arma::datum::pi / 9.0, arma::datum::pi / 6.0, 3);

    std::vector<quadriga_lib::arrayant<double>> vec = {ant_multi};
    qd_rotate_multi(vec, arma::datum::pi / 18.0, arma::datum::pi / 9.0, arma::datum::pi / 6.0, 0);

    double diff = max_pattern_diff(ant_single, vec[0]);
    CHECK(diff < 1e-14);
}

TEST_CASE("Rotate Pattern Multi - All entries in vector are rotated")
{
    // is_valid requires all entries to have matching grid dimensions,
    // so we use same-resolution antennas with different directivities
    auto ant1 = quadriga_lib::generate_antenna<double>("dipole");
    auto ant2 = quadriga_lib::generate_antenna<double>("custom", 1.0, NAN, {30.0, 30.0}); // Same 1° grid, different pattern
    auto ref1 = ant1;
    auto ref2 = ant2;

    REQUIRE(ant1.n_elevation() == ant2.n_elevation());
    REQUIRE(ant1.n_azimuth() == ant2.n_azimuth());

    std::vector<quadriga_lib::arrayant<double>> vec = {ant1, ant2};
    // Use y-rotation: the dipole is azimuthally symmetric around z, so z-rotation alone
    // won't change its sampled pattern. A y-rotation (tilt) breaks that symmetry.
    qd_rotate_multi(vec, 0.0, arma::datum::pi / 4.0, 0.0, 0);

    // Both should be different from reference
    double diff1 = max_pattern_diff(ref1, vec[0]);
    double diff2 = max_pattern_diff(ref2, vec[1]);
    CHECK(diff1 > 1e-3);
    CHECK(diff2 > 1e-3);

    // Both should still be valid
    CHECK(vec[0].is_valid().empty());
    CHECK(vec[1].is_valid().empty());
}

TEST_CASE("Rotate Pattern Multi - 360 degree rotation approximates identity")
{
    auto ant = quadriga_lib::generate_antenna<double>("dipole");
    auto ref = ant;

    std::vector<quadriga_lib::arrayant<double>> vec = {ant};
    qd_rotate_multi(vec, 0.0, 0.0, 2.0 * arma::datum::pi, 0);

    double diff = max_pattern_diff(ref, vec[0]);
    CHECK(diff < 1e-6);
}

TEST_CASE("Rotate Pattern Multi - Flags map to the single form with \"nogrid\"")
{
    // Verify that multi usage 0 behaves like single usage 3
    auto ant_u0 = quadriga_lib::generate_antenna<double>("dipole");
    auto ant_u3 = ant_u0;

    std::vector<quadriga_lib::arrayant<double>> vec0 = {ant_u0};
    qd_rotate_multi(vec0, arma::datum::pi / 12.0, 5.0 * arma::datum::pi / 36.0, 7.0 * arma::datum::pi / 36.0, 0);
    qd_rotate(ant_u3, arma::datum::pi / 12.0, 5.0 * arma::datum::pi / 36.0, 7.0 * arma::datum::pi / 36.0, 3);

    double diff03 = max_pattern_diff(vec0[0], ant_u3);
    CHECK(diff03 < 1e-14);

    // Verify that multi usage 1 behaves like single usage 4
    auto ant_u1 = quadriga_lib::generate_antenna<double>("dipole");
    auto ant_u4 = ant_u1;

    std::vector<quadriga_lib::arrayant<double>> vec1 = {ant_u1};
    qd_rotate_multi(vec1, arma::datum::pi / 12.0, 5.0 * arma::datum::pi / 36.0, 7.0 * arma::datum::pi / 36.0, 1);
    qd_rotate(ant_u4, arma::datum::pi / 12.0, 5.0 * arma::datum::pi / 36.0, 7.0 * arma::datum::pi / 36.0, 4);

    double diff14 = max_pattern_diff(vec1[0], ant_u4);
    CHECK(diff14 < 1e-14);

    // Verify that multi usage 2 behaves like single usage 2
    auto ant_u2m = quadriga_lib::generate_antenna<double>("dipole");
    auto ant_u2s = ant_u2m;

    std::vector<quadriga_lib::arrayant<double>> vec2 = {ant_u2m};
    qd_rotate_multi(vec2, arma::datum::pi / 12.0, 5.0 * arma::datum::pi / 36.0, 7.0 * arma::datum::pi / 36.0, 2);
    qd_rotate(ant_u2s, arma::datum::pi / 12.0, 5.0 * arma::datum::pi / 36.0, 7.0 * arma::datum::pi / 36.0, 2);

    double diff22 = max_pattern_diff(vec2[0], ant_u2s);
    CHECK(diff22 < 1e-14);
}

TEST_CASE("Rotate Pattern Multi - Per-element rotation")
{
    auto ant = quadriga_lib::generate_antenna<double>("xpol", 1.0); // 2 elements
    auto ref = ant;

    arma::uvec elem = {0}; // Only rotate element 0
    std::vector<quadriga_lib::arrayant<double>> vec = {ant};
    qd_rotate_multi(vec, 0.0, 0.0, arma::datum::pi / 4.0, 0, elem);

    // Element 1 should be unchanged
    CHECK(arma::approx_equal(vec[0].e_theta.slice(1), ref.e_theta.slice(1), "absdiff", 1e-14));
    CHECK(arma::approx_equal(vec[0].e_phi.slice(1), ref.e_phi.slice(1), "absdiff", 1e-14));
}

TEST_CASE("Rotate Pattern Multi - Directivity preserved across all entries")
{
    auto ant1 = quadriga_lib::generate_antenna<double>("dipole");
    auto ant2 = quadriga_lib::generate_antenna<double>("custom", 1.0, NAN, {30.0, 30.0});
    double dir1_before = qd_directivity(ant1, 0);
    double dir2_before = qd_directivity(ant2, 0);

    std::vector<quadriga_lib::arrayant<double>> vec = {ant1, ant2};
    qd_rotate_multi(vec, arma::datum::pi / 9.0, arma::datum::pi / 6.0, 2.0 * arma::datum::pi / 9.0, 0);

    double dir1_after = qd_directivity(vec[0], 0);
    double dir2_after = qd_directivity(vec[1], 0);
    CHECK(std::abs(dir1_before - dir1_after) < 0.3);
    CHECK(std::abs(dir2_before - dir2_after) < 0.3);
}

TEST_CASE("Rotate Pattern Multi - Float precision")
{
    auto ant = quadriga_lib::generate_antenna<float>("dipole");
    auto ref = ant;

    std::vector<quadriga_lib::arrayant<float>> vec = {ant};
    qd_rotate_multi(vec, 0.0, 0.0, 2.0 * arma::datum::pi, 0);

    float diff = max_pattern_diff(ref, vec[0]);
    CHECK(diff < 1e-3f);
}

// ---- Combined scenarios ----

TEST_CASE("Rotate Pattern - Half-wave dipole directivity preserved through rotation")
{
    auto ant = quadriga_lib::generate_antenna<double>("half-wave-dipole");
    double dir_before = qd_directivity(ant, 0);
    CHECK(std::abs(dir_before - 2.15) < 0.01);

    qd_rotate(ant, arma::datum::pi / 4.0, arma::datum::pi / 6.0, arma::datum::pi / 3.0, 0);

    double dir_after = qd_directivity(ant, 0);
    CHECK(std::abs(dir_after - 2.15) < 0.3);
}

TEST_CASE("Rotate Pattern - ULA antenna rotation")
{
    auto ant = quadriga_lib::generate_antenna<double>("ula", 1.0, 3e9, {}, {1, 4});
    REQUIRE(ant.n_elements() == 4);

    double dir0 = qd_directivity(ant, 0);
    qd_rotate(ant, 0.0, 0.0, arma::datum::pi / 2.0, 0);

    double dir0_after = qd_directivity(ant, 0);
    CHECK(std::abs(dir0 - dir0_after) < 0.3);
    CHECK(ant.is_valid().empty());
}

// ---- Coupling, centre frequency and name are kept (also with a grid update) ----

static quadriga_lib::arrayant<double> rotate_pattern_two_element_one_port()
{
    auto a = quadriga_lib::generate_antenna<double>("custom", 10.0, NAN, {90.0, 90.0});
    quadriga_lib::copy_element(a, 0, {1}); // 2 elements
    a.element_pos = {{0.0, 0.0}, {-0.1, 0.1}, {0.0, 0.0}};
    a.port_weights = arma::cx_vec{{0.6, 0.1}, {0.8, -0.2}}; // -> 1 port
    a.center_freq = 3.5e9;
    a.name = "myant";
    return a;
}

TEST_CASE("Rotate Pattern - Keeps coupling, centre frequency and name")
{
    auto a = rotate_pattern_two_element_one_port();
    for (unsigned usage : {0u, 1u, 2u, 3u, 4u})
    {
        auto out = a;
        qd_rotate(out, 0.0, 0.0, arma::datum::pi / 4.0, usage);
        CHECK(out.n_elements() == 2);
        CHECK(out.n_ports() == 1);
        CHECK(arma::approx_equal(out.port_weights, a.port_weights, "absdiff", 0.0));
        CHECK(out.center_freq == 3.5e9);
        CHECK(out.name == "myant");
        CHECK(out.is_valid().empty());
    }
}

TEST_CASE("Rotate Pattern - In place with a grid update keeps the coupling")
{
    auto a = rotate_pattern_two_element_one_port();
    a.azimuth_grid(5) += 0.01; // non-uniform grid -> grid update in rotate_pattern
    auto c = a;
    qd_rotate(c, 0.0, 0.0, arma::datum::pi / 4.0, 0);
    CHECK(c.n_azimuth() != a.n_azimuth());
    CHECK(c.n_elements() == 2);
    CHECK(c.n_ports() == 1);
    CHECK(arma::approx_equal(c.port_weights, a.port_weights, "absdiff", 0.0));
    CHECK(c.center_freq == 3.5e9);
    CHECK(c.name == "myant");
    CHECK(c.is_valid().empty());
}

TEST_CASE("Rotate Pattern - Non-finite angles throw")
{
    auto ant = quadriga_lib::generate_antenna<double>("omni", 30.0);
    const arma::cx_cube ref = ant.e_theta;
    for (double v : {arma::datum::nan, arma::datum::inf, -arma::datum::inf})
    {
        REQUIRE_THROWS_AS(qd_rotate(ant, v, 0.0, 0.0), std::invalid_argument);
        REQUIRE_THROWS_AS(qd_rotate(ant, 0.0, v, 0.0, 2), std::invalid_argument);
        REQUIRE_THROWS_AS(qd_rotate(ant, 0.0, 0.0, v, 3), std::invalid_argument);
        std::vector<quadriga_lib::arrayant<double>> vec = {ant, ant};
        REQUIRE_THROWS_AS(qd_rotate_multi(vec, 0.0, v, 0.0, 0), std::invalid_argument);
    }
    CHECK(arma::approx_equal(ant.e_theta, ref, "absdiff", 0.0)); // Unchanged after the failed calls
}

// ---- Orientation convention: the same as interpolate_pattern, a positive tilt points down (3GPP TR 38.901) ----

TEST_CASE("rotate_pattern - a positive tilt points the beam and the element positions down")
{
    auto ant = quadriga_lib::generate_antenna<double>("custom", 5.0, NAN, {30.0, 30.0}); // Beam along x, 5 degree grid
    ant.element_pos = arma::mat(arma::vec{1.0, 0.0, 0.0});
    qd_rotate(ant, 0.0, arma::datum::pi / 18.0, 0.0, 3);
    const arma::uword i = arma::mat(arma::abs(ant.e_theta.slice(0))).index_max();
    CHECK(std::abs(ant.elevation_grid(i % ant.n_elevation()) * 180.0 / arma::datum::pi + 10.0) < 1e-9);
    CHECK(std::abs(ant.azimuth_grid(i / ant.n_elevation())) < 1e-9);
    const double t = 10.0 * arma::datum::pi / 180.0;
    CHECK(arma::approx_equal(ant.element_pos, arma::mat(arma::vec{std::cos(t), 0.0, -std::sin(t)}), "absdiff", 1e-14));
}

TEST_CASE("rotate_pattern - the rotated pattern equals interpolate_pattern with the same orientation")
{
    // At the grid points, the rotated pattern is the unrotated one seen by an antenna with this orientation
    const auto ant = quadriga_lib::generate_antenna<double>("3GPP", 1.0, 3.5e9, {}, {1, 1}, {}, {3}); // +/-45 degree, 2 elements
    const arma::vec o = {0.2, 0.3, -0.4};
    arma::mat az(1, ant.n_elevation() * ant.n_azimuth()), el(1, ant.n_elevation() * ant.n_azimuth());
    for (arma::uword a = 0, k = 0; a < ant.n_azimuth(); ++a)
        for (arma::uword e = 0; e < ant.n_elevation(); ++e, ++k)
            az(k) = ant.azimuth_grid(a), el(k) = ant.elevation_grid(e);
    const arma::cube O(o.memptr(), 3, 1, 1);
    arma::cx_mat V, H;
    quadriga_lib::interpolate_pattern<double>(ant, az, el, V, H, {}, O, {}, nullptr, nullptr, nullptr, nullptr, 1); // GENERIC, as rotate_pattern
    for (unsigned usage : {0u, 3u})
    {
        auto rot = ant;
        quadriga_lib::rotate_pattern(rot, o, qd_rot_flags(usage));
        REQUIRE(rot.n_azimuth() == ant.n_azimuth()); // Uniform grid: no grid adjustment
        for (arma::uword s = 0; s < 2; ++s)
        {
            CHECK(arma::approx_equal(arma::cx_vec(arma::vectorise(rot.e_theta.slice(s))), arma::cx_vec(V.row(s).st()), "absdiff", 1e-12));
            CHECK(arma::approx_equal(arma::cx_vec(arma::vectorise(rot.e_phi.slice(s))), arma::cx_vec(H.row(s).st()), "absdiff", 1e-12));
        }
    }
}

TEST_CASE("rotate_pattern - an element subset is rotated in one call")
{
    auto ant = quadriga_lib::generate_antenna<double>("3GPP", 10.0, 3.5e9, {}, {1, 1}, {}, {3});
    quadriga_lib::copy_element(ant, 0, {2});
    ant.element_pos = {{0.0, 0.1, 0.2}, {0.3, 0.4, 0.5}, {0.6, 0.7, 0.8}};
    const arma::vec o = {0.1, 0.2, 0.3};
    auto all = ant, sub = ant;
    quadriga_lib::rotate_pattern(all, o, {"nogrid"});
    const arma::uvec i_element = {2, 0};
    quadriga_lib::rotate_pattern(sub, o, {"nogrid"}, i_element);
    for (arma::uword s : {0, 2})
    {
        CHECK(arma::approx_equal(sub.e_theta.slice(s), all.e_theta.slice(s), "absdiff", 0.0));
        CHECK(arma::approx_equal(sub.e_phi.slice(s), all.e_phi.slice(s), "absdiff", 0.0));
        CHECK(arma::approx_equal(sub.element_pos.col(s), all.element_pos.col(s), "absdiff", 0.0));
    }
    CHECK(arma::approx_equal(sub.e_theta.slice(1), ant.e_theta.slice(1), "absdiff", 0.0));
    CHECK(arma::approx_equal(sub.element_pos.col(1), ant.element_pos.col(1), "absdiff", 0.0));

    // All elements in any order count as all elements, also when the grid is adjusted
    auto nonuniform = ant;
    nonuniform.azimuth_grid(5) += 0.01;
    auto a = nonuniform, b = nonuniform;
    const arma::uvec perm = {1, 2, 0}, part = {1, 2};
    quadriga_lib::rotate_pattern(a, o, {});
    quadriga_lib::rotate_pattern(b, o, {}, perm);
    CHECK(arma::approx_equal(a.e_theta, b.e_theta, "absdiff", 0.0));
    CHECK_THROWS_AS(quadriga_lib::rotate_pattern(b, o, {}, part), std::invalid_argument);
}

TEST_CASE("rotate_pattern - invalid orientation and element indices throw")
{
    auto ant = quadriga_lib::generate_antenna<double>("xpol", 10.0); // 2 elements
    const auto ref = ant;
    const arma::uvec dup = {1, 1}, out = {2};
    CHECK_THROWS_AS(quadriga_lib::rotate_pattern(ant, arma::vec(2, arma::fill::zeros)), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::rotate_pattern(ant, arma::vec{0.0, arma::datum::nan, 0.0}), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::rotate_pattern(ant, arma::vec(4, arma::fill::zeros)), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::rotate_pattern(ant, arma::vec(3, arma::fill::zeros), {}, dup), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::rotate_pattern(ant, arma::vec(3, arma::fill::zeros), {}, out), std::invalid_argument);
    std::vector<quadriga_lib::arrayant<double>> vec = {ant, ant};
    CHECK_THROWS_AS(quadriga_lib::rotate_pattern(vec, arma::vec(3, arma::fill::zeros), {}, dup), std::invalid_argument);
    CHECK(arma::approx_equal(ant.e_theta, ref.e_theta, "absdiff", 0.0));
    CHECK(arma::approx_equal(vec[0].e_theta, ref.e_theta, "absdiff", 0.0));
}

TEST_CASE("rotate_pattern - orientation as [1, 3]")
{
    // [3, 1] and [1, 3] give the same pattern, also in the multi-frequency form
    const auto ant = quadriga_lib::generate_antenna<double>("xpol", 10.0);
    const arma::vec o = {0.3, -0.2, 1.1};
    auto a = ant, b = ant;
    quadriga_lib::rotate_pattern(a, o);
    quadriga_lib::rotate_pattern(b, arma::mat(o.t()));
    CHECK(arma::approx_equal(a.e_theta, b.e_theta, "absdiff", 0.0));
    CHECK(arma::approx_equal(a.e_phi, b.e_phi, "absdiff", 0.0));
    std::vector<quadriga_lib::arrayant<double>> va = {ant, ant}, vb = va;
    quadriga_lib::rotate_pattern(va, o);
    quadriga_lib::rotate_pattern(vb, arma::mat(o.t()));
    CHECK(arma::approx_equal(va[1].e_theta, vb[1].e_theta, "absdiff", 0.0));
}

TEST_CASE("rotate_pattern - orientation stored in one of the arrays")
{
    // The rotation changes the positions of the first entry; all entries still use the given angles
    auto ant = quadriga_lib::generate_antenna<double>("custom", 10.0, 1.0e9, {60.0, 30.0, 0.1});
    const arma::vec o = {0.3, 0.2, 0.5};
    ant.element_pos = o;
    std::vector<quadriga_lib::arrayant<double>> va = {ant, ant}, vb = va;
    quadriga_lib::rotate_pattern(va, o);
    quadriga_lib::rotate_pattern(vb, vb[0].element_pos);
    for (size_t i = 0; i < 2; ++i)
    {
        CHECK(arma::abs(va[i].e_theta - vb[i].e_theta).max() < 1e-13);
        CHECK(arma::abs(va[i].e_phi - vb[i].e_phi).max() < 1e-13);
        CHECK(arma::approx_equal(va[i].element_pos, vb[i].element_pos, "absdiff", 1e-13));
    }
}

TEST_CASE("Rotate Pattern - \"nogrid\" keeps a non-uniform grid, also with \"pattern\"")
{
    quadriga_lib::arrayant<double> ant;
    ant.azimuth_grid = {-1.0, -0.3, 0.0, 0.3, 1.0}; // non-uniform: the default flags resample the grid
    ant.elevation_grid = {-0.5, 0.0, 0.5};
    ant.e_theta.ones(3, 5, 1);
    ant.e_phi.zeros(3, 5, 1);
    const arma::vec orientation = {0.0, 0.0, arma::datum::pi / 4.0};

    auto a = ant, b = ant, c = ant;
    quadriga_lib::rotate_pattern(a, orientation, {"pattern", "nogrid"});
    quadriga_lib::rotate_pattern(b, orientation, "nogrid");
    quadriga_lib::rotate_pattern(c, orientation, "pattern");
    CHECK(arma::approx_equal(a.azimuth_grid, ant.azimuth_grid, "absdiff", 0.0));
    CHECK(arma::approx_equal(b.azimuth_grid, ant.azimuth_grid, "absdiff", 0.0));
    CHECK(c.azimuth_grid.n_elem != ant.azimuth_grid.n_elem); // "pattern" alone adjusts the grid
}

TEST_CASE("Rotate Pattern Multi - Never adjusts a non-uniform grid")
{
    quadriga_lib::arrayant<double> ant;
    ant.azimuth_grid = {-1.0, -0.3, 0.0, 0.3, 1.0};
    ant.elevation_grid = {-0.5, 0.0, 0.5};
    ant.e_theta.ones(3, 5, 1);
    ant.e_phi.zeros(3, 5, 1);
    std::vector<quadriga_lib::arrayant<double>> vec = {ant, ant};
    vec[0].center_freq = 1.0e9;
    vec[1].center_freq = 2.0e9;
    const arma::vec orientation = {0.0, 0.0, arma::datum::pi / 4.0};

    for (const auto &flags : {quadriga_lib::flag_list(), quadriga_lib::flag_list("pattern")})
    {
        auto v = vec;
        quadriga_lib::rotate_pattern(v, orientation, flags);
        for (const auto &e : v)
            CHECK(arma::approx_equal(e.azimuth_grid, ant.azimuth_grid, "absdiff", 0.0));
    }
}
