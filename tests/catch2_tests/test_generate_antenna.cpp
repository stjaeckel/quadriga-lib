// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Antenna array generators: grid sizes, field values at the main lobe and directivities (short dipole 1.76 dBi,
// half-wave dipole 2.15 dBi, stored values for the custom pattern); the half-wave dipole pattern as a closed form.
// TR 38.901 panel arrays (generate_antenna types 3GPP, ula) against closed forms written
// independently of the library's loop: the Table 7.3-1 shape, Model-1 (eq. 7.3-3) and Model-2 (eq. 7.3-4/7.3-5), the
// element positions and the sub-array weights of eq. 7.3-1 for the calibration configurations of Tables 7.8-2, 7.8-2A,
// 7.8-6A and 7.8-6C; the grip loss of the handheld UT against Table 7.6.14.2-2 typed from the TR; the kept elements
// against the combined ports; the beam directions of tilt and pan; the fill rules
// of the tuples (exact) and the input validation; the weights, gain and inputs of generate_irs (its links are in
// test_get_channels_irs.cpp).

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "quadriga_lib.hpp"
#include "qd_test_arrayant.hpp"
#include "qd_test_flags.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <iostream>
#include <limits>
#include <string>

static const double qd_nan = std::numeric_limits<double>::quiet_NaN(), qd_inf = std::numeric_limits<double>::infinity();
using cxd = std::complex<double>;

// One beam (or another single column) as a matrix [n, 1]
static arma::mat column(const arma::vec &v)
{
    return arma::mat(v);
}

// TR 38.901 Table 7.3-1 power pattern in dB at azimuth az and elevation el in degree; c = [phi_3dB, theta_3dB, SLA_V, A_max]
static double tr_pattern_dB(double az, double el, const double *c)
{
    const double theta = 90.0 - el; // Zenith angle
    const double A_V = -std::min(12.0 * std::pow((theta - 90.0) / c[1], 2.0), c[2]);
    const double A_H = -std::min(12.0 * std::pow(az / c[0], 2.0), c[3]);
    return -std::min(-(A_V + A_H), c[3]);
}

// Largest difference of all pattern, position and coupling members (exact comparisons use 0)
template <typename dtype>
static double max_diff(const quadriga_lib::arrayant<dtype> &a, const quadriga_lib::arrayant<dtype> &b)
{
    if (arma::size(a.e_theta) != arma::size(b.e_theta) || arma::size(a.port_weights) != arma::size(b.port_weights) ||
        arma::size(a.element_pos) != arma::size(b.element_pos) || a.azimuth_grid.n_elem != b.azimuth_grid.n_elem)
        return qd_inf;
    return std::max({(double)arma::abs(a.e_theta - b.e_theta).max(), (double)arma::abs(a.e_phi - b.e_phi).max(),
                     (double)arma::abs(a.element_pos - b.element_pos).max(), (double)arma::abs(a.port_weights - b.port_weights).max(),
                     (double)arma::abs(a.azimuth_grid - b.azimuth_grid).max(),
                     std::abs((double)a.center_freq - (double)b.center_freq)});
}

// Expected element positions [3, n_el] and coupling [n_el, n_ports] of a panel array from the element index
// e = p + P (m + M (n + N (mg + Mg ng))): TR 38.901 eq. 7.3-1 per sub-array of K = M / M_P vertical elements (1-based
// index k, theta_etilt = 90 deg + tilt), and w = exp(-j 2 pi (l - (L+1)/2) d_H sin(theta_etilt) sin(pan)) over L = N / N_P
// horizontal elements; the common phase of a port is moved to the sub-array centre
struct panel_layout
{
    arma::uword M, N, Mg, Ng, MP, NP, P;
    double dV, dH, dgV, dgH;
    arma::mat steer; // [Mg Ng, 2] in degree, one beam per panel
};

static void expected_layout(const panel_layout &c, double lambda, arma::mat &pos, arma::cx_mat &cpl)
{
    const arma::uword n_el = c.P * c.M * c.N * c.Mg * c.Ng, K = c.M / c.MP, L = c.N / c.NP;
    const double deg = arma::datum::pi / 180.0;
    pos.zeros(3, n_el), cpl.zeros(n_el, n_el / (K * L));
    for (arma::uword e = 0; e < n_el; ++e)
    {
        arma::uword r = e;
        const arma::uword p = r % c.P;
        r /= c.P;
        const arma::uword m = r % c.M;
        r /= c.M;
        const arma::uword n = r % c.N;
        r /= c.N;
        const arma::uword mg = r % c.Mg, ng = r / c.Mg, panel = mg + c.Mg * ng;
        pos(1, e) = (double(n) * c.dH - 0.5 * double(c.N - 1) * c.dH + double(ng) * c.dgH - 0.5 * double(c.Ng - 1) * c.dgH) * lambda;
        pos(2, e) = (double(m) * c.dV - 0.5 * double(c.M - 1) * c.dV + double(mg) * c.dgV - 0.5 * double(c.Mg - 1) * c.dgV) * lambda;
        const double k = double(m % K + 1), l = double(n % L + 1);
        const double theta_etilt = (90.0 + c.steer(panel, 0)) * deg, pan = c.steer(panel, 1) * deg;
        const double phase = -2.0 * arma::datum::pi * ((k - 0.5 * double(K + 1)) * c.dV * std::cos(theta_etilt) +
                                                       (l - 0.5 * double(L + 1)) * c.dH * std::sin(theta_etilt) * std::sin(pan));
        const arma::uword port = p + c.P * (m / K + c.MP * (n / L + c.NP * panel));
        cpl(e, port) = std::polar(1.0 / std::sqrt(double(K * L)), phase);
    }
}

// Peak (elevation, azimuth) in degree of the power of element i
template <typename dtype>
static void peak_direction(const quadriga_lib::arrayant<dtype> &a, arma::uword i, double &el, double &az)
{
    const arma::Mat<dtype> pw = arma::square(arma::abs(a.e_theta.slice(i))) + arma::square(arma::abs(a.e_phi.slice(i)));
    const arma::uword k = pw.index_max();
    el = double(a.elevation_grid(k % a.n_elevation())) * 180.0 / arma::datum::pi;
    az = double(a.azimuth_grid(k / a.n_elevation())) * 180.0 / arma::datum::pi;
}

TEST_CASE("Generate Arrayant - Minimal test iso")
{
    auto ant = quadriga_lib::generate_antenna<float>("iso", 1.0);
    CHECK(ant.name == "iso");
    CHECK(ant.n_elevation() == 181);
    CHECK(ant.n_azimuth() == 361);

    const arma::cx_fmat Z(181, 361, arma::fill::zeros), O(181, 361, arma::fill::ones);
    CHECK(arma::approx_equal(ant.e_theta.slice(0), O, "absdiff", 1e-7));
    CHECK(arma::approx_equal(ant.e_phi.slice(0), Z, "absdiff", 1e-7));

    auto ant2 = quadriga_lib::generate_antenna<double>("omni", 10.0); // Alias of iso, same name
    CHECK(ant2.name == "iso");
    CHECK(ant2.n_elevation() == 19);
    CHECK(ant2.n_azimuth() == 37);
}

TEST_CASE("Generate Arrayant - Minimal test xpol")
{
    auto ant = quadriga_lib::generate_antenna<float>("xpol", 1.0);
    CHECK(ant.name == "xpol");
    CHECK(ant.n_elevation() == 181);
    CHECK(ant.n_azimuth() == 361);
    CHECK(ant.n_elements() == 2);

    const arma::cx_fmat Z(181, 361, arma::fill::zeros), O(181, 361, arma::fill::ones);
    CHECK(arma::approx_equal(ant.e_theta.slice(0), O, "absdiff", 1e-7));
    CHECK(arma::approx_equal(ant.e_theta.slice(1), Z, "absdiff", 1e-7));
    CHECK(arma::approx_equal(ant.e_phi.slice(0), Z, "absdiff", 1e-7));
    CHECK(arma::approx_equal(ant.e_phi.slice(1), O, "absdiff", 1e-7));

    auto ant2 = quadriga_lib::generate_antenna<double>("xpol", 10.0);
    CHECK(ant2.n_elevation() == 19);
    CHECK(ant2.n_azimuth() == 37);
}

TEST_CASE("Generate Arrayant - Minimal test dipole")
{
    auto ant = quadriga_lib::generate_antenna<float>("dipole");
    float directivity = qd_directivity(ant, 0);
    CHECK(std::abs(directivity - 1.760964f) < 0.0001f);
    REQUIRE_THROWS_AS(qd_directivity(ant, 1), std::invalid_argument);

    auto ant2 = quadriga_lib::generate_antenna<double>("dipole", 5.0);
    CHECK(ant2.n_elevation() == 37);
    CHECK(ant2.n_azimuth() == 73);
    double directivity2 = qd_directivity(ant2, 0);
    CHECK(std::abs(directivity2 - 1.760964) < 0.01f);
}

TEST_CASE("Generate Arrayant - Minimal test Half-wave dipole")
{
    auto ant = quadriga_lib::generate_antenna<float>("half-wave-dipole");
    float directivity = qd_directivity(ant, 0);
    CHECK(std::abs(directivity - 2.15f) < 0.001f);

    auto ant2 = quadriga_lib::generate_antenna<double>("half-wave-dipole", 5.0);
    CHECK(ant2.n_elevation() == 37);
    CHECK(ant2.n_azimuth() == 73);
    double directivity2 = qd_directivity(ant2, 0);
    CHECK(std::abs(directivity2 - 2.15) < 0.01f);
}

TEST_CASE("Generate Arrayant - Custom")
{
    auto ant = quadriga_lib::generate_antenna<float>("custom", 1.0, NAN, {10.0, 10.0});
    float directivity = qd_directivity(ant, 0);
    CHECK(std::abs(directivity - 25.627f) < 0.001f);

    auto ant2 = quadriga_lib::generate_antenna<double>("custom", 5.0, NAN, {10.0, 10.0});
    CHECK(ant2.n_elevation() == 37);
    CHECK(ant2.n_azimuth() == 73);
    double directivity2 = qd_directivity(ant2, 0);
    CHECK(std::abs(directivity2 - 25.62) < 0.01f);
}

TEST_CASE("generate_antenna 3GPP - the element follows the Table 7.3-1 shape, also with other constants")
{
    // Field = 10^((G_max + A_dB) / 20) of Table 7.3-1 (real, positive) at every grid point: the default constants, those of
    // Table 7.3-2 (handheld UT), others with theta_3dB != phi_3dB and A_max != SLA_V, and infinite entries; float equals double
    const double c_def[5] = {65.0, 65.0, 30.0, 30.0, 8.0}, c_ut[5] = {125.0, 125.0, 22.5, 22.5, 5.3}, c_x[5] = {50.0, 80.0, 25.0, 35.0, 6.0};
    const double c_inf[5] = {qd_inf, 80.0, qd_inf, qd_inf, 6.0}, c_inf2[5] = {50.0, qd_inf, 25.0, 35.0, 6.0}; // Inf: no taper, no limit
    const double rad2deg = 180.0 / arma::datum::pi;
    for (const double *c : {c_def, c_ut, c_x, c_inf, c_inf2})
    {
        const arma::vec element = (c == c_def) ? arma::vec() : arma::vec(c, 5);
        const auto d = quadriga_lib::generate_antenna<double>("3GPP", 5.0, 3.5e9, element);
        const auto f = quadriga_lib::generate_antenna<float>("3GPP", 5.0, 3.5e9, element);
        REQUIRE(d.n_elements() == 1);
        REQUIRE(d.n_azimuth() == 73);
        REQUIRE(d.n_elevation() == 37);
        double d_rel = 0.0;
        for (arma::uword j = 0; j < d.n_azimuth(); ++j)
            for (arma::uword i = 0; i < d.n_elevation(); ++i)
            {
                const double expected = c[4] + tr_pattern_dB(d.azimuth_grid(j) * rad2deg, d.elevation_grid(i) * rad2deg, c);
                d_rel = std::max(d_rel, std::abs(d.e_theta(i, j, 0) / std::pow(10.0, 0.05 * expected) - 1.0));
            }
        INFO("phi_3dB = " << c[0]);
        CHECK(d_rel < 1.2e-11); // 1e-10 dB
        CHECK(arma::abs(d.e_phi).max() == 0.0);
        CHECK(arma::abs(arma::conv_to<arma::cx_cube>::from(f.e_theta) - d.e_theta).max() < 1e-5);
    }
}

TEST_CASE("generate_antenna 3GPP - G_max NaN sets the peak gain to the directivity")
{
    // The default element has its peak at G_max = 8 dBi, below its directivity of 9.83 dBi; NaN normalizes the peak to
    // the directivity (the directivity on the 1 degree grid, so 0.01 dB)
    const auto a = quadriga_lib::generate_antenna<double>("3GPP", 1.0);
    CHECK(std::abs(20.0 * std::log10(arma::abs(a.e_theta).max()) - 8.0) < 1e-12);
    CHECK(std::abs(qd_directivity(a, 0) - 9.83) < 0.01);
    for (const arma::vec &element : {arma::vec{65.0, 65.0, 30.0, 30.0, qd_nan}, arma::vec{125.0, qd_nan, 22.5, qd_nan, qd_nan}})
    {
        const auto b = quadriga_lib::generate_antenna<double>("3GPP", 1.0, 3.5e9, element);
        CHECK(std::abs(20.0 * std::log10(arma::abs(b.e_theta).max()) - qd_directivity(b, 0)) < 0.01);
    }
}

TEST_CASE("generate_antenna 3GPP - turned polarizations follow TR 38.901 Model-1, also on the rotation axis")
{
    // pol = 2 and 3 turn the vertical TR element by the slant zeta (0 and 90 degree; +45 and -45 degree) about its
    // boresight. TR 38.901 eq. 7.3-3 with the angles of eq. 7.1-7 (alpha = beta = 0, gamma = zeta), theta the zenith angle:
    // cos(theta'') = cos(zeta) cos(theta) - sin(zeta) sin(phi) sin(theta),
    // phi'' = arg(sin(theta) cos(phi) + j (sin(zeta) cos(theta) + cos(zeta) sin(phi) sin(theta))),
    // F_theta = sqrt(A''(theta'', phi'')) cos(psi), F_phi = sqrt(A''(theta'', phi'')) sin(psi), with cos(psi) and sin(psi)
    // of eq. 7.3-3a/b (their denominator is sin(theta'')) and A'' the Table 7.3-1 element with G_max = 8 dBi.
    // Off the axis the turned element is resampled from the 1 degree grid. Within 20 dB of the peak no min() of
    // Table 7.3-1 is active and sqrt(A) = exp(-a x^2) in each element angle x in degree (|x| <= 84), a = 0.6 ln(10) / 65^2;
    // linear interpolation over h = 1 degree errs by at most h^2 / 8 |4 a^2 x^2 - 2 a| <= 3e-4 of |F| per direction, so
    // the field error stays below 1e-3 of |F| (0.009 dB). On the axis (theta'' = 0 or 180 degree, on the grid) the
    // polarization is not rotated: phi'' makes the local theta unit vector equal to the global one, F_phi = 0 (rounding
    // only). zeta = 0 is the vertical element without resampling; float equals double everywhere.
    const double deg = arma::datum::pi / 180.0, c_tr[4] = {65.0, 65.0, 30.0, 30.0};
    auto F = [&](double th2, double ph2) // sqrt(A'') at the turned angles in rad
    { return std::pow(10.0, 0.05 * (8.0 + tr_pattern_dB(ph2 / deg, 90.0 - th2 / deg, c_tr))); };
    const auto v = quadriga_lib::generate_antenna<double>("3GPP", 1.0, 3.5e9);
    const double peak = arma::abs(v.e_theta).max();
    for (arma::uword pol : {2ULL, 3ULL})
    {
        const auto d = quadriga_lib::generate_antenna<double>("3GPP", 1.0, 3.5e9, {}, {}, {}, {pol});
        const auto f = quadriga_lib::generate_antenna<float>("3GPP", 1.0, 3.5e9, {}, {}, {}, {pol});
        REQUIRE(d.n_elements() == 2);
        const double zeta[2] = {pol == 2 ? 0.0 : 45.0 * deg, pol == 2 ? 90.0 * deg : -45.0 * deg};
        double d_off = 0.0, d_axis = 0.0, d_float = 0.0;
        arma::uword n_off = 0, n_axis = 0;
        for (arma::uword s = 0; s < 2; ++s)
            for (arma::uword j = 0; j < d.n_azimuth(); ++j)
                for (arma::uword i = 0; i < d.n_elevation(); ++i)
                {
                    const double th = 0.5 * arma::datum::pi - d.elevation_grid(i), ph = d.azimuth_grid(j);
                    const double cz = std::cos(zeta[s]), sz = std::sin(zeta[s]);
                    const double x2 = std::sin(th) * std::cos(ph), y2 = sz * std::cos(th) + cz * std::sin(ph) * std::sin(th);
                    const double z2 = cz * std::cos(th) - sz * std::sin(ph) * std::sin(th), w = std::sqrt(x2 * x2 + y2 * y2);
                    if (w < 1e-9) // Axis: the global theta unit vector in the turned frame, (ex, ey, 0), is the local one
                    {
                        const double ex = std::cos(th) * std::cos(ph), ey = cz * std::cos(th) * std::sin(ph) - sz * std::sin(th);
                        const double A = F(z2 > 0.0 ? 0.0 : arma::datum::pi, std::atan2(z2 * ey, z2 * ex));
                        d_axis = std::max({d_axis, std::abs(d.e_theta(i, j, s) - A), std::abs(d.e_phi(i, j, s))});
                        ++n_axis;
                    }
                    else if (const double A = F(std::atan2(w, z2), std::atan2(y2, x2)); A >= 0.1 * peak) // Within 20 dB
                    {
                        const double Ft = A * (cz * std::sin(th) + sz * std::sin(ph) * std::cos(th)) / w, Fp = A * sz * std::cos(ph) / w;
                        d_off = std::max(d_off, std::hypot(std::abs(d.e_theta(i, j, s) - Ft), std::abs(d.e_phi(i, j, s) - Fp)) / A);
                        ++n_off;
                    }
                    d_float = std::max({d_float, std::abs(cxd(f.e_theta(i, j, s)) - d.e_theta(i, j, s)), std::abs(cxd(f.e_phi(i, j, s)) - d.e_phi(i, j, s))});
                }
        INFO("pol = " << pol << ", " << n_off << " points off the axis, " << n_axis << " on it");
        CHECK(n_axis == (pol == 2 ? 2 * d.n_azimuth() + 2 : 4)); // zeta = 0: the grid poles
        CHECK(d_off < 1e-3);
        CHECK(d_axis < 1e-12 * peak);
        CHECK(d_float < 1e-5); // Single-precision field tolerance
        CHECK(arma::abs(arma::imag(d.e_theta)).max() + arma::abs(arma::imag(d.e_phi)).max() == 0.0);
    }
    const auto d = quadriga_lib::generate_antenna<double>("3GPP", 1.0, 3.5e9, {}, {}, {}, {2});
    CHECK(arma::approx_equal(d.e_theta.slice(0), v.e_theta.slice(0), "absdiff", 0.0));
    CHECK(arma::abs(d.e_phi.slice(0)).max() == 0.0);
}

TEST_CASE("generate_antenna 3GPP - Model-2 follows eq. 7.3-4 and 7.3-5")
{
    // F_theta = sqrt(A') cos(zeta), F_phi = sqrt(A') sin(zeta) with A' = |F_theta|^2 + |F_phi|^2 of the element: on the
    // TR element sqrt(A') is the vertical element (pol 1 with zeta = 0, pol 2 with 0 and 90, pol 3 with +45 and -45 degree)
    const auto v = quadriga_lib::generate_antenna<double>("3GPP", 5.0, 3.5e9);
    const double s = std::sqrt(0.5), peak = arma::abs(v.e_theta).max();
    const double cz[3][2] = {{1.0, 0.0}, {1.0, 0.0}, {s, s}}, sz[3][2] = {{0.0, 0.0}, {0.0, 1.0}, {s, -s}};
    for (arma::uword pol = 1; pol <= 3; ++pol)
    {
        const auto a = quadriga_lib::generate_antenna<double>("3GPP", 5.0, 3.5e9, {}, {}, {}, {pol, 2});
        REQUIRE(a.n_elements() == (pol == 1 ? 1 : 2));
        for (arma::uword i = 0; i < a.n_elements(); ++i)
        {
            INFO("pol = " << pol << ", element " << i);
            CHECK(arma::approx_equal(a.e_theta.slice(i), v.e_theta.slice(0) * cz[pol - 1][i], "absdiff", 1e-12 * peak));
            CHECK(arma::approx_equal(a.e_phi.slice(i), v.e_theta.slice(0) * sz[pol - 1][i], "absdiff", 1e-12 * peak));
        }
    }

    // A one-element pattern with a phi component and a phase (|F|^2 = 1): Model-2 replaces its polarization, Model-1
    // with pol = 1 uses it as given
    auto p = quadriga_lib::generate_antenna<double>("omni", 10.0);
    p.e_theta.fill(std::complex<double>(0.36, 0.48)), p.e_phi.fill(std::complex<double>(0.0, 0.8));
    const auto m2 = quadriga_lib::generate_antenna<double>("3GPP", 1.0, 3.5e9, {}, {}, {}, {3, 2}, {}, {}, {}, {}, 0, p);
    REQUIRE(m2.n_elements() == 2);
    CHECK(arma::abs(m2.e_theta - s).max() < 1e-12);
    CHECK(arma::abs(m2.e_phi.slice(0) - s).max() < 1e-12);
    CHECK(arma::abs(m2.e_phi.slice(1) + s).max() < 1e-12);
    const auto m1 = quadriga_lib::generate_antenna<double>("3GPP", 1.0, 3.5e9, {}, {}, {}, {1, 1}, {}, {}, {}, {}, 0, p);
    p.center_freq = 3.5e9;
    CHECK(max_diff(m1, p) == 0.0);
}

TEST_CASE("generate_antenna 3GPP - TR 38.901 calibration configurations: counts, positions and sub-array weights")
{
    // (M, N, P, Mg, Ng; M_P, N_P) of Tables 7.8-2 (config 1: one port per polarization and panel; config 2: one port per
    // element), 7.8-2A (configs 3, 4), 7.8-6A (UMi configs 1, 2 and the indoor config with 3 columns per port) and 7.8-6C;
    // Model-2, +/-45 degree slants for P = 2, the downtilt 12 degree (theta_etilt = 102 degree) of Table 7.8-6A. The
    // element and port counts are the TR products P M N Mg Ng and P M_P N_P Mg Ng; res 30 degree, as only the structure is
    // checked. Positions and weights against expected_layout (eq. 7.3-1 per sub-array).
    struct cfg
    {
        const char *name;
        arma::uvec panel, ports;
        arma::vec spacing;
        arma::mat steer;
        double fc;
        panel_layout lay;
        arma::uword n_el, n_port;
    };
    const arma::mat t12 = {{12.0, 0.0}};
    const std::vector<cfg> cfgs = {
        {"7.8-2 config 1", {4, 4, 1, 2}, {1, 1}, {0.5, 0.5, 2.5, 2.5}, {12.0}, 30e9, {4, 4, 1, 2, 1, 1, 2, 0.5, 0.5, 2.5, 2.5, {{12.0, 0.0}, {12.0, 0.0}}}, 64, 4},
        {"7.8-2 config 2", {2, 2}, {}, {0.5}, {}, 30e9, {2, 2, 1, 1, 2, 2, 1, 0.5, 0.5, 0.0, 0.0, {{0.0, 0.0}}}, 4, 4},
        {"7.8-2A config 3", {8, 16}, {8, 16}, {0.5}, {}, 7e9, {8, 16, 1, 1, 8, 16, 2, 0.5, 0.5, 0.0, 0.0, {{0.0, 0.0}}}, 256, 256},
        {"7.8-2A config 4", {64, 16}, {16, 16}, {0.5}, {12.0}, 7e9, {64, 16, 1, 1, 16, 16, 2, 0.5, 0.5, 0.0, 0.0, t12}, 2048, 512},
        {"7.8-6A config 1", {24, 32}, {8, 32}, {0.7, 0.5}, {12.0}, 7e9, {24, 32, 1, 1, 8, 32, 2, 0.7, 0.5, 0.0, 0.0, t12}, 1536, 512},
        {"7.8-6A config 2", {64, 16}, {8, 16}, {0.5}, {12.0}, 15e9, {64, 16, 1, 1, 8, 16, 2, 0.5, 0.5, 0.0, 0.0, t12}, 2048, 256},
        {"7.8-6A indoor", {8, 24}, {8, 8}, {0.5}, {{0.0, 20.0}}, 7e9, {8, 24, 1, 1, 8, 8, 2, 0.5, 0.5, 0.0, 0.0, {{0.0, 20.0}}}, 384, 128},
        {"7.8-6C", {8, 16}, {8, 16}, {0.5}, {}, 7e9, {8, 16, 1, 1, 8, 16, 2, 0.5, 0.5, 0.0, 0.0, {{0.0, 0.0}}}, 256, 256}};

    const double rad2deg = 180.0 / arma::datum::pi, c_tr[4] = {65.0, 65.0, 30.0, 30.0}, s = std::sqrt(0.5);
    for (const auto &c : cfgs)
    {
        INFO(c.name);
        const arma::uword P = c.lay.P;
        const auto a = quadriga_lib::generate_antenna<double>("3GPP", 30.0, c.fc, {}, c.panel, c.spacing, {P == 2 ? 3ULL : 1ULL, 2ULL}, c.ports, c.steer);
        REQUIRE(a.n_elements() == c.n_el);
        REQUIRE(a.n_ports() == c.n_port);

        const double lambda = 299792458.0 / c.fc;
        arma::mat pos;
        arma::cx_mat cpl;
        expected_layout(c.lay, lambda, pos, cpl);
        const double aperture = arma::abs(pos).max();
        CHECK(arma::abs(a.element_pos - pos).max() < 1e-12 * aperture);
        CHECK(arma::abs(a.port_weights - cpl).max() < 1e-12);

        // Element e has the pattern of polarization e % P: Model-2 of the TR element
        double d_pat = 0.0;
        for (arma::uword e = 0; e < a.n_elements(); ++e)
            for (arma::uword j = 0; j < a.n_azimuth(); ++j)
                for (arma::uword i = 0; i < a.n_elevation(); ++i)
                {
                    const double F = std::pow(10.0, 0.05 * (8.0 + tr_pattern_dB(a.azimuth_grid(j) * rad2deg, a.elevation_grid(i) * rad2deg, c_tr)));
                    const double cz = P == 1 ? 1.0 : s, sz = P == 1 ? 0.0 : (e % 2 == 0 ? s : -s);
                    d_pat = std::max({d_pat, std::abs(a.e_theta(i, j, e) - F * cz), std::abs(a.e_phi(i, j, e) - F * sz)});
                }
        CHECK(d_pat < 1e-12);
    }
}

TEST_CASE("generate_antenna 3GPP - kept elements with coupling equal the combined ports at the sub-array centres")
{
    // Two panels with their own two beams (with gains, beam 0 of panel 1 disabled) and sub-arrays of 2 x 2 elements. The
    // disabled beam keeps its ports with zero weights; apply_weights leaves them out and combines each other port at its
    // sub-array centre (the mean position of its elements). The port responses, with the phase of the element or port
    // positions, agree at all grid directions within the rounding of k * aperture.
    const arma::uvec panel = {4, 4, 1, 2}, ports = {2, 2}, pol = {3, 2};
    const arma::vec spacing = {0.5, 0.6, 2.5, 3.0};
    arma::cube steer(2, 3, 2);
    steer.slice(0) = arma::mat{{10.0, 20.0, 0.0}, {-30.0, 5.0, -3.0}};
    steer.slice(1) = arma::mat{{qd_nan, 0.0, 0.0}, {-5.0, -30.0, 2.0}};
    const double fc = 3.5e9, k = 2.0 * arma::datum::pi * fc / 299792458.0;
    const auto kept = quadriga_lib::generate_antenna<double>("3GPP", 10.0, fc, {}, panel, spacing, pol, ports, steer);
    const auto comb = quadriga_lib::generate_antenna<double>("3GPP", 10.0, fc, {}, panel, spacing, pol, ports, steer, {}, {}, 0, {}, "combine");
    REQUIRE(kept.n_elements() == 64);
    REQUIRE(kept.n_ports() == 32);
    REQUIRE(comb.n_elements() == 24);
    REQUIRE(comb.n_ports() == 24);
    CHECK(arma::abs(kept.port_weights.cols(16, 23)).max() == 0.0);

    const arma::cx_mat cpl = arma::join_rows(kept.port_weights.cols(0, 15), kept.port_weights.cols(24, 31));
    for (arma::uword j = 0; j < 24; ++j)
    {
        const arma::uvec members = arma::find(arma::abs(cpl.col(j)) > 0.0);
        REQUIRE(members.n_elem == 4);
        CHECK(arma::abs(arma::mean(kept.element_pos.cols(members), 1) - comb.element_pos.col(j)).max() < 1e-12 * arma::abs(kept.element_pos).max());
    }

    arma::mat az(1, kept.n_azimuth() * kept.n_elevation()), el(1, az.n_elem);
    for (arma::uword j = 0, i_ang = 0; j < kept.n_azimuth(); ++j)
        for (arma::uword i = 0; i < kept.n_elevation(); ++i, ++i_ang)
            az(i_ang) = kept.azimuth_grid(j), el(i_ang) = kept.elevation_grid(i);
    arma::cx_mat V, H, Vc, Hc;
    arma::mat dist, dist_c;
    quadriga_lib::interpolate_pattern(kept, az, el, V, H, {}, {}, {}, &dist);
    quadriga_lib::interpolate_pattern(comb, az, el, Vc, Hc, {}, {}, {}, &dist_c);
    const arma::cx_mat ph(arma::cos(k * dist), -arma::sin(k * dist)), ph_c(arma::cos(k * dist_c), -arma::sin(k * dist_c));
    const arma::cx_mat Vp = V % ph, Hp = H % ph;
    arma::cx_mat V_kept(24, az.n_elem, arma::fill::zeros), H_kept(24, az.n_elem, arma::fill::zeros); // No BLAS: sums by hand
    for (arma::uword e = 0; e < 64; ++e)
        for (arma::uword j = 0; j < 24; ++j)
            V_kept.row(j) += cpl(e, j) * Vp.row(e), H_kept.row(j) += cpl(e, j) * Hp.row(e);
    const arma::cx_mat V_comb = Vc % ph_c, H_comb = Hc % ph_c;
    const double peak = std::max(arma::abs(V_kept).max(), arma::abs(H_kept).max());
    CHECK(arma::abs(V_kept - V_comb).max() < 5e-6 * peak);
    CHECK(arma::abs(H_kept - H_comb).max() < 5e-6 * peak);
}

TEST_CASE("generate_antenna 3GPP - a positive electrical tilt points the beam down")
{
    // A positive electrical tilt is a downtilt (TR 38.901): 8 vertical elements combined into one port with tilt 10
    // degree, the main beam at elevation -10 degree
    const auto ant = quadriga_lib::generate_antenna<double>("3GPP", 1.0, 3.5e9, {}, {8}, {}, {}, {1}, {10.0}, {}, {}, 0, {}, "combine");
    REQUIRE(ant.n_elements() == 1);
    double el, az;
    peak_direction(ant, 0, el, az);
    CHECK(std::abs(el + 10.0) < 1.01);
}

TEST_CASE("generate_antenna 3GPP - a positive pan turns the beam towards +y")
{
    // 8 columns of omni elements combined into one port (N_P = 1) with pan 20 degree: the main beam at azimuth +20 degree
    const auto omni = quadriga_lib::generate_antenna<double>("omni", 1.0);
    const auto ant = quadriga_lib::generate_antenna<double>("3GPP", 1.0, 3.5e9, {}, {1, 8}, {}, {}, {0, 1}, {0.0, 20.0}, {}, {}, 0, omni, "combine");
    REQUIRE(ant.n_elements() == 1);
    double el, az;
    peak_direction(ant, 0, el, az);
    CHECK(std::abs(az - 20.0) < 1.01);
    CHECK(std::abs(el) < 1.01);
}

TEST_CASE("generate_antenna 3GPP - beam directions, gains and port order")
{
    // Port j = p + P (m_p + M_P (n_p + N_P (b + B panel))) feeds the elements of its polarization, sub-array and panel. At
    // the direction (azimuth pan, elevation -tilt) of beam b their weighted contributions have equal phases, so the array
    // factor is sqrt(K L) 10^(gain/20); (60, 45) degree needs the factor cos(tilt) of the horizontal phase. One slice
    // gives all panels all beams; with a slice per panel, NaN in any column disables the beam of that panel only
    const double deg = arma::datum::pi / 180.0, fc = 28e9, k = 2.0 * arma::datum::pi * fc / 299792458.0;
    const arma::uword P = 2, M = 6, N = 8, MP = 2, NP = 2, K = 3, L = 4, Mg = 2, Ng = 2, G = Mg * Ng;
    const arma::mat codebook = {{0.0, 0.0, 0.0}, {20.0, 30.0, -3.0}, {-25.0, 45.0, 2.0}, {60.0, 45.0, 0.0}};
    const arma::uword B = codebook.n_rows;
    for (bool per_panel : {false, true})
    {
        arma::cube steer(B, 3, per_panel ? G : 1);
        steer.slice(0) = codebook;
        if (per_panel)
        {
            for (arma::uword g = 1; g < G; ++g) // Other beams on each panel (panel index mg + Mg ng)
                steer.slice(g) = -0.2 * double(g) * codebook;
            for (arma::uword c = 0; c < 3; ++c) // Three disabled beams of panel 1
                steer(c, c, 1) = qd_nan;
        }
        const auto a = quadriga_lib::generate_antenna<double>("3GPP", 30.0, fc, {}, {M, N, Mg, Ng}, {0.5, 0.6, 4.0, 6.0}, {3, 2}, {MP, NP}, steer);
        const auto c = quadriga_lib::generate_antenna<double>("3GPP", 30.0, fc, {}, {M, N, Mg, Ng}, {0.5, 0.6, 4.0, 6.0}, {3, 2}, {MP, NP}, steer, {}, {}, 0, {}, "combine");
        REQUIRE(a.n_elements() == P * M * N * G);
        REQUIRE(a.n_ports() == P * MP * NP * B * G);
        REQUIRE(c.n_elements() == P * MP * NP * (per_panel ? B * G - 3 : B * G));
        for (arma::uword g = 0; g < G; ++g) // The panel of the slice: mg along z, then ng along y
        {
            const arma::vec ctr = arma::mean(a.element_pos.cols(P * M * N * g, P * M * N * (g + 1) - 1), 1) * fc / 299792458.0;
            CHECK(std::abs(ctr(1) - (g / Mg == 0 ? -3.0 : 3.0)) < 1e-9);
            CHECK(std::abs(ctr(2) - (g % Mg == 0 ? -2.0 : 2.0)) < 1e-9);
        }
        double err = 0.0;
        bool members = true;
        for (arma::uword g = 0; g < G; ++g)
            for (arma::uword b = 0; b < B; ++b)
            {
                const arma::rowvec s = steer.slice(per_panel ? g : 0).row(b);
                const bool active = !s.has_nan();
                const double t = s(0) * deg, f = s(1) * deg, af = active ? std::sqrt(double(K * L)) * std::pow(10.0, 0.05 * s(2)) : 0.0;
                for (arma::uword j = 0; j < P * MP * NP; ++j)
                {
                    const arma::uword p = j % P, mp = (j / P) % MP, np = j / (P * MP);
                    const arma::cx_vec w = a.port_weights.col(j + P * MP * NP * (b + B * g));
                    cxd sum = 0.0;
                    for (arma::uword e = 0; e < w.n_elem; ++e)
                    {
                        const arma::uword m = (e / P) % M, n = (e / (P * M)) % N;
                        const bool fed = active && e % P == p && m / K == mp && n / L == np && e / (P * M * N) == g;
                        members = members && (std::abs(w(e)) > 0.0) == fed;
                        if (fed)
                            sum += w(e) * std::polar(1.0, k * (a.element_pos(1, e) * std::cos(t) * std::sin(f) - a.element_pos(2, e) * std::sin(t)));
                    }
                    err = std::max(err, std::abs(std::abs(sum) - af));
                }
            }
        CHECK(members);
        CHECK(err < 1e-10);
    }

    // One panel and one port per beam: each port equals the array with this beam only, stored and combined; sub-arrays of
    // one element take the gain
    for (bool apply : {false, true})
    {
        const auto all = quadriga_lib::generate_antenna<double>("ula", 10.0, fc, {}, {8, 4}, {}, {}, {1, 1}, codebook, {}, {}, 0, {}, qdt_flags({{"combine", apply}}));
        REQUIRE(all.n_ports() == B);
        REQUIRE(all.n_elements() == (apply ? B : 32));
        for (arma::uword b = 0; b < B; ++b)
        {
            const auto one = quadriga_lib::generate_antenna<double>("ula", 10.0, fc, {}, {8, 4}, {}, {}, {1, 1}, arma::mat(codebook.row(b)), {}, {}, 0, {}, qdt_flags({{"combine", apply}}));
            if (apply)
                CHECK(arma::abs(all.e_theta.slice(b) - one.e_theta.slice(0)).max() < 1e-12);
            else
                CHECK(arma::abs(all.port_weights.col(b) - one.port_weights.col(0)).max() < 1e-12);
        }
    }
    const auto g1 = quadriga_lib::generate_antenna<double>("ula", 10.0, fc, {}, {2}, {}, {}, {}, {0.0, 0.0, -20.0}, {}, {}, 0, {}, "combine");
    REQUIRE(g1.n_elements() == 2);
    CHECK(arma::abs(g1.e_theta - 0.1).max() < 1e-12);

    // Spacings above one wavelength: grating lobes of the combined port keep the sign of the element sum
    const auto wide = quadriga_lib::generate_antenna<double>("ula", 10.0, fc, {}, {4, 3}, {1.7, 2.3}, {}, {1, 1}, {15.0, -20.0});
    const auto wide_c = quadriga_lib::generate_antenna<double>("ula", 10.0, fc, {}, {4, 3}, {1.7, 2.3}, {}, {1, 1}, {15.0, -20.0}, {}, {}, 0, {}, "combine");
    const auto ref = quadriga_lib::apply_port_weights(wide);
    CHECK(arma::abs(ref.e_theta - wide_c.e_theta).max() < 1e-12 * arma::abs(ref.e_theta).max());
}

// Combined ports against the element sum at the grid directions, for a polarization set of two complex patterns on an
// irregular grid
template <typename dtype>
static double combined_port_error()
{
    const double fc = 3.5e9, k = 2.0 * arma::datum::pi * fc / 299792458.0;
    quadriga_lib::arrayant<dtype> p;
    p.azimuth_grid = {dtype(-2.9), dtype(-0.8), dtype(0.3), dtype(1.7)};
    p.elevation_grid = {dtype(-1.3), dtype(0.2), dtype(1.1)};
    p.e_theta.set_size(3, 4, 2), p.e_phi.set_size(3, 4, 2);
    for (arma::uword i = 0; i < 24; ++i)
        p.e_theta(i) = {dtype(std::sin(1.0 + double(i))), dtype(std::cos(3.0 * double(i)))}, p.e_phi(i) = {dtype(std::cos(double(i))), dtype(0.3)};
    const arma::mat steer = {{20.0, -35.0, -3.0}, {-10.0, 50.0, 2.0}};
    const auto kept = quadriga_lib::generate_antenna<dtype>("3GPP", NAN, fc, {}, {5, 4}, {0.7, 1.3}, {}, {1, 1}, steer, {}, {}, 0, p);
    const auto comb = quadriga_lib::generate_antenna<dtype>("3GPP", NAN, fc, {}, {5, 4}, {0.7, 1.3}, {}, {1, 1}, steer, {}, {}, 0, p, "combine");
    double err = comb.n_elements() == 4 ? 0.0 : qd_inf, peak = 0.0;
    for (arma::uword o = 0; o < 4 && err < qd_inf; ++o)
        for (arma::uword j = 0; j < 4; ++j)
            for (arma::uword i = 0; i < 3; ++i)
            {
                const double az = double(p.azimuth_grid(j)), el = double(p.elevation_grid(i));
                cxd v = 0.0, h = 0.0;
                for (arma::uword e = 0; e < kept.n_elements(); ++e)
                {
                    const double phase = k * (double(kept.element_pos(1, e)) * std::cos(el) * std::sin(az) + double(kept.element_pos(2, e)) * std::sin(el));
                    const cxd w = cxd(kept.port_weights(e, o)) * std::polar(1.0, phase);
                    v += w * cxd(kept.e_theta(i, j, e)), h += w * cxd(kept.e_phi(i, j, e));
                }
                err = std::max({err, std::abs(v - cxd(comb.e_theta(i, j, o))), std::abs(h - cxd(comb.e_phi(i, j, o)))});
                peak = std::max({peak, std::abs(v), std::abs(h)});
            }
    return err / peak;
}

TEST_CASE("generate_antenna 3GPP - combined ports equal the element sum, irregular grid, double and float")
{
    CHECK(combined_port_error<double>() < 1e-12);
    CHECK(combined_port_error<float>() < 1e-5);
}

TEST_CASE("generate_antenna 3GPP - each panel has its own steering slice")
{
    // Two co-located panels (panel spacing 0) of 8 x 1 omni elements, one port per panel, tilt 10 and -20 degree: the
    // beams point to elevation -10 and +20 degree from the same position
    const auto omni = quadriga_lib::generate_antenna<double>("omni", 1.0), omni_10 = quadriga_lib::generate_antenna<double>("omni", 10.0);
    arma::cube steer(1, 1, 2);
    steer(0, 0, 0) = 10.0, steer(0, 0, 1) = -20.0;
    const auto kept = quadriga_lib::generate_antenna<double>("3GPP", 1.0, 3.5e9, {}, {8, 1, 1, 2}, {0.5, 0.5, 0.0, 0.0}, {}, {1}, steer, {}, {}, 0, omni_10);
    CHECK(arma::approx_equal(kept.element_pos.cols(0, 7), kept.element_pos.cols(8, 15), "absdiff", 0.0));
    const auto ant = quadriga_lib::generate_antenna<double>("3GPP", 1.0, 3.5e9, {}, {8, 1, 1, 2}, {0.5, 0.5, 0.0, 0.0}, {}, {1}, steer, {}, {}, 0, omni, "combine");
    REQUIRE(ant.n_elements() == 2);
    CHECK(arma::abs(ant.element_pos).max() < 1e-12 * 0.3);
    double el, az;
    peak_direction(ant, 0, el, az);
    CHECK(std::abs(el + 10.0) < 1.01);
    peak_direction(ant, 1, el, az);
    CHECK(std::abs(el - 20.0) < 1.01);
}

TEST_CASE("generate_antenna 3GPP - omitted entries, 0 and NaN select the defaults")
{
    // Fill rules of the tuples, once: omitted entries, 0 (integer tuples) and NaN (real tuples) give the explicit defaults
    // with the same arithmetic (exact); dependent defaults d_H = d_V, d_gV = M d_V, d_gH = N d_H, ports [M, N],
    // theta_3dB = phi_3dB, A_max = SLA_V; one steering slice for all panels, omitted columns = 0
    const double n = qd_nan;
    auto g = [](const arma::uvec &panel, const arma::vec &spacing, const arma::uvec &ports, const arma::uvec &pol,
                const quadriga_lib::double_cube &steer, const arma::vec &element)
    { return quadriga_lib::generate_antenna<double>("3GPP", 30.0, 3.5e9, element, panel, spacing, pol, ports, steer); };

    const auto ref1 = g({1, 1, 1, 1}, {0.5, 0.5, 0.5, 0.5}, {1, 1}, {1, 1}, {0.0, 0.0}, {65.0, 65.0, 30.0, 30.0, 8.0});
    CHECK(max_diff(g({}, {}, {}, {}, {}, {}), ref1) == 0.0);
    CHECK(max_diff(g({0, 0, 0, 0}, {n, n, n, n}, {0, 0}, {0, 0}, {}, {n, n, n, n, 8.0}), ref1) == 0.0);

    const arma::uvec panel = {3, 2, 2, 2};
    const auto ref2 = g(panel, {0.75, 0.75, 2.25, 1.5}, {3, 2}, {3, 2}, {{0.0, 0.0}}, {50.0, 50.0, 20.0, 20.0, 8.0});
    CHECK(max_diff(g(panel, {0.75}, {}, {3, 2}, {}, {50.0, n, 20.0}), ref2) == 0.0);
    CHECK(max_diff(g(panel, {0.75, n, n, n}, {0, 0}, {3, 2}, {}, {50.0, n, 20.0, n}), ref2) == 0.0);
    CHECK(max_diff(g(panel, {}, {0, 1}, {}, {}, {}), g(panel, {}, {3, 1}, {}, {}, {})) == 0.0);
    CHECK(max_diff(g(panel, {}, {}, {0, 2}, {}, {}), g(panel, {}, {}, {1, 2}, {}, {})) == 0.0);

    arma::cube slices(1, 3, 4, arma::fill::zeros);
    slices.col(0).fill(5.0), slices.col(1).fill(-10.0);
    const auto ref3 = g(panel, {}, {1, 1}, {}, slices, {});
    CHECK(max_diff(g(panel, {}, {1, 1}, {}, {5.0, -10.0}, {}), ref3) == 0.0);
    CHECK(max_diff(g(panel, {}, {1, 1}, {}, arma::mat{5.0}, {}), g(panel, {}, {1, 1}, {}, {5.0, 0.0}, {})) == 0.0);
}

TEST_CASE("generate_antenna ula - the 3GPP panel path with the omni element")
{
    // N omni elements along y at (n - (N-1)/2) spacing lambda, one port each; N = 0 is 1, NaN spacing is 0.5; panel = 8 of type 'ula' is a vertical column
    const double fc = 2.4e9, lambda = 299792458.0 / fc;
    const auto u = quadriga_lib::generate_antenna<double>("ula", 10.0, fc, {}, {1, 5}, {0.6});
    const auto omni = quadriga_lib::generate_antenna<double>("omni", 10.0);
    REQUIRE(u.n_elements() == 5);
    CHECK(u.name == "ula");
    CHECK(u.center_freq == fc);
    for (arma::uword i = 0; i < 5; ++i)
        CHECK((arma::approx_equal(u.e_theta.slice(i), omni.e_theta.slice(0), "absdiff", 0.0) && arma::approx_equal(u.e_phi.slice(i), omni.e_phi.slice(0), "absdiff", 0.0)));
    CHECK(arma::abs(u.port_weights - arma::mat(5, 5, arma::fill::eye)).max() == 0.0);
    const arma::rowvec y = arma::regspace<arma::rowvec>(-2.0, 2.0) * 0.6 * lambda;
    CHECK(arma::abs(u.element_pos.row(1) - y).max() < 1e-12 * 1.2 * lambda);
    CHECK(arma::abs(u.element_pos.row(0)).max() + arma::abs(u.element_pos.row(2)).max() == 0.0);

    CHECK(max_diff(quadriga_lib::generate_antenna<double>("ula", 10.0, fc, {}, {1, 0}, {0.5}), quadriga_lib::generate_antenna<double>("ula", 10.0, fc, {}, {1, 1}, {0.5})) == 0.0);
    CHECK(max_diff(quadriga_lib::generate_antenna<double>("ula", 10.0, fc, {}, {1, 3}, {qd_nan}), quadriga_lib::generate_antenna<double>("ula", 10.0, fc, {}, {1, 3}, {0.5})) == 0.0);

    const auto col = quadriga_lib::generate_antenna<double>("ula", 10.0, fc, {}, {8});
    REQUIRE(col.n_elements() == 8);
    CHECK(arma::abs(col.element_pos.row(1)).max() == 0.0);
    CHECK(std::abs(col.element_pos(2, 7) - 3.5 * 0.5 * lambda) < 1e-12 * lambda);
}

// The ULA and 3GPP generators use only the radiation pattern of a custom pattern; its element positions and
// coupling are ignored (as documented); the elements of the pattern are the fastest index.
TEST_CASE("generate_antenna ula - ULA and 3GPP ignore positions and coupling of a custom pattern")
{
    auto p = quadriga_lib::generate_antenna<double>("omni", 10.0);
    quadriga_lib::copy_element(p, 0, {1});
    p.element_pos = {{0.3, 0.3}, {0.0, 0.0}, {0.7, -0.7}};
    p.port_weights = arma::cx_mat(2, 1, arma::fill::ones); // 2 elements -> 1 port
    p.center_freq = 1e9;

    const double lambda = 299792458.0 / 3e9;
    auto u = quadriga_lib::generate_antenna<double>("ula", 1.0, 3e9, {}, {1, 2}, {0.5}, {}, {}, {}, {}, {}, 0, p);
    CHECK(u.n_elements() == 4);
    CHECK(u.n_ports() == 4);
    CHECK(arma::abs(u.port_weights - arma::mat(4, 4, arma::fill::eye)).max() == 0.0);
    CHECK(arma::all(u.element_pos.row(0) == 0.0));
    CHECK(arma::all(u.element_pos.row(2) == 0.0));
    arma::rowvec y = {-0.25 * lambda, -0.25 * lambda, 0.25 * lambda, 0.25 * lambda};
    CHECK(arma::approx_equal(u.element_pos.row(1), y, "absdiff", 1e-12));
    CHECK(u.center_freq == 3e9);

    auto g = quadriga_lib::generate_antenna<double>("3GPP", 1.0, 3e9, {}, {}, {}, {}, {}, {}, {}, {}, 0, p);
    CHECK(g.n_elements() == 2);
    CHECK(g.n_ports() == 2);
    CHECK(arma::abs(g.port_weights - arma::mat(2, 2, arma::fill::eye)).max() == 0.0);
    CHECK(arma::all(arma::vectorise(g.element_pos) == 0.0));

    // Vertical stacking: z positions come from the array geometry only
    auto g2 = quadriga_lib::generate_antenna<double>("3GPP", 1.0, 3e9, {}, {2}, {}, {}, {}, {}, {}, {}, 0, p);
    CHECK(g2.n_elements() == 4);
    CHECK(g2.n_ports() == 4);
    CHECK(arma::all(g2.element_pos.row(0) == 0.0));
    arma::rowvec z = {-0.25 * lambda, -0.25 * lambda, 0.25 * lambda, 0.25 * lambda};
    CHECK(arma::approx_equal(g2.element_pos.row(2), z, "absdiff", 1e-12));
}

TEST_CASE("generate_antenna 3GPP - float equals double")
{
    // Table 7.8-6A config 1 with 4 columns per port, tilt and pan: patterns 1e-5 absolute, positions 1e-6 of the aperture, coupling phases
    // 1e-6 (1 + k aperture), the float rounding of the phase argument
    const arma::uvec panel = {24, 32}, ports = {8, 8}, pol = {3, 2};
    const arma::vec spacing = {0.7, 0.5};
    const arma::mat steer = {12.0, 7.0};
    const double fc = 7e9, k = 2.0 * arma::datum::pi * fc / 299792458.0;
    const auto d = quadriga_lib::generate_antenna<double>("3GPP", 30.0, fc, {}, panel, spacing, pol, ports, steer);
    const auto f = quadriga_lib::generate_antenna<float>("3GPP", 30.0, fc, {}, panel, spacing, pol, ports, steer);
    REQUIRE(f.n_elements() == d.n_elements());
    const double aperture = arma::abs(d.element_pos).max();
    CHECK(arma::abs(arma::conv_to<arma::cx_cube>::from(f.e_theta) - d.e_theta).max() < 1e-5);
    CHECK(arma::abs(arma::conv_to<arma::cx_cube>::from(f.e_phi) - d.e_phi).max() < 1e-5);
    CHECK(arma::abs(arma::conv_to<arma::mat>::from(f.element_pos) - d.element_pos).max() < 1e-6 * aperture);
    CHECK(arma::abs(arma::conv_to<arma::cx_mat>::from(f.port_weights) - d.port_weights).max() < 1e-6 * (1.0 + k * aperture));
}

TEST_CASE("generate_antenna 3GPP - input validation")
{
    using quadriga_lib::generate_antenna;
    const double n = qd_nan, inf = qd_inf;
    REQUIRE_NOTHROW(generate_antenna<double>("3GPP", 30.0, 3.5e9, {65.0, 65.0, 30.0, 30.0, n}, {4, 2, 1, 2}, {0.5, 0.5, 0.0, 0.0}, {3, 2}, {2, 1}, {{10.0, 5.0}, {0.0, 0.0}}));

    SECTION("panel")
    {
        CHECK_THROWS_WITH(generate_antenna<double>("3GPP", 1.0, NAN, {}, {1, 1, 1, 1, 1}), "Input 'panel' must have at most 4 entries.");
        CHECK_THROWS_AS(generate_antenna<double>("3GPP", 1.0, NAN, {}, {1ULL << 40, 1ULL << 40}), std::invalid_argument);
    }
    SECTION("center_freq")
    {
        for (double fc : {0.0, -1.0, -inf, inf})
            CHECK_THROWS_WITH(generate_antenna<double>("3GPP", 1.0, fc), "Input 'center_freq' must be positive and finite.");
    }
    SECTION("spacing")
    {
        CHECK_THROWS_AS(generate_antenna<double>("3GPP", 1.0, 3.5e9, {}, {}, {0.5, 0.5, 0.5, 0.5, 0.5}), std::invalid_argument);
        CHECK_THROWS_WITH(generate_antenna<double>("3GPP", 1.0, 3.5e9, {}, {}, {n, -0.1}), "Input 'spacing' (d_H) must be finite and >= 0.");
        for (double x : {-0.5, inf, -inf})
            for (arma::uword i = 0; i < 4; ++i)
            {
                arma::vec s(4, arma::fill::value(n));
                s(i) = x;
                CHECK_THROWS_AS(generate_antenna<double>("3GPP", 1.0, 3.5e9, {}, {}, s), std::invalid_argument);
            }
    }
    SECTION("ports")
    {
        CHECK_THROWS_AS(generate_antenna<double>("3GPP", 1.0, 3.5e9, {}, {4, 4}, {}, {}, {1, 1, 1}), std::invalid_argument);
        CHECK_THROWS_WITH(generate_antenna<double>("3GPP", 1.0, 3.5e9, {}, {4, 4}, {}, {}, {3}), "Input 'ports' (M_P) must divide 'panel' (M).");
        CHECK_THROWS_WITH(generate_antenna<double>("3GPP", 1.0, 3.5e9, {}, {4, 4}, {}, {}, {0, 8}), "Input 'ports' (N_P) must divide 'panel' (N).");
    }
    SECTION("pol")
    {
        CHECK_THROWS_AS(generate_antenna<double>("3GPP", 1.0, 3.5e9, {}, {}, {}, {1, 1, 1}), std::invalid_argument);
        for (arma::uword p : {4ULL, 5ULL, 6ULL})
            CHECK_THROWS_WITH(generate_antenna<double>("3GPP", 1.0, 3.5e9, {}, {}, {}, {p}),
                              "Input 'pol' (polarization) values 4 to 6 are reserved; elements are combined through 'ports'.");
        CHECK_THROWS_WITH(generate_antenna<double>("3GPP", 1.0, 3.5e9, {}, {}, {}, {7}), "Input 'pol' (polarization) must be 1, 2 or 3.");
        CHECK_THROWS_WITH(generate_antenna<double>("3GPP", 1.0, 3.5e9, {}, {}, {}, {1, 3}), "Input 'pol' (model) must be 1 or 2.");
    }
    SECTION("steer")
    {
        CHECK_THROWS_WITH(generate_antenna<double>("3GPP", 1.0, 3.5e9, {}, {}, {}, {}, {}, {0.0, 0.0, 0.0, 0.0}), "Input 'steer' must have 1 to 3 columns.");
        CHECK_THROWS_WITH(generate_antenna<double>("3GPP", 1.0, 3.5e9, {}, {2, 1, 1, 3}, {}, {}, {}, arma::cube(1, 2, 2, arma::fill::zeros)),
                          "Input 'steer' must have one slice or one slice per panel.");
        CHECK_THROWS_WITH(generate_antenna<double>("3GPP", 1.0, 3.5e9, {}, {}, {}, {}, {}, {{0.0, n}, {n, 0.0}}), "Input 'steer' disables all beams (NaN).");
        for (double x : {301.0, -301.0, inf, -inf})
            CHECK_THROWS_WITH(generate_antenna<double>("3GPP", 1.0, 3.5e9, {}, {}, {}, {}, {}, {0.0, 0.0, x}), "Input 'steer' must have gain values between -300 and 300 dB.");
        for (double x : {91.0, -90.5, inf})
            CHECK_THROWS_AS(generate_antenna<double>("3GPP", 1.0, 3.5e9, {}, {}, {}, {}, {}, {0.0, x}), std::invalid_argument);
        CHECK_THROWS_WITH(generate_antenna<double>("3GPP", 1.0, 3.5e9, {}, {2, 2, 1, 2}, {}, {}, {2, 1}, {{0.0, 5.0}, {1.0, 0.0}}),
                          "Input 'steer' has a non-zero tilt, but 'ports' gives one element per sub-array in the vertical; tilt needs combined elements.");
        CHECK_THROWS_WITH(generate_antenna<double>("3GPP", 1.0, 3.5e9, {}, {2, 2, 1, 2}, {}, {}, {1, 2}, {{1.0, 0.0}, {0.0, 5.0}}),
                          "Input 'steer' has a non-zero pan, but 'ports' gives one element per sub-array in the horizontal; pan needs combined elements.");
    }
    SECTION("element")
    {
        CHECK_THROWS_AS(generate_antenna<double>("3GPP", 1.0, 3.5e9, {65.0, 65.0, 30.0, 30.0, 8.0, 1.0}), std::invalid_argument);
        CHECK_THROWS_WITH(generate_antenna<double>("3GPP", 1.0, 3.5e9, {0.0}), "Input 'element' (phi_3dB) must be > 0 degrees (Inf: no taper).");
        CHECK_THROWS_AS(generate_antenna<double>("3GPP", 1.0, 3.5e9, {n, -inf}), std::invalid_argument);
        CHECK_THROWS_WITH(generate_antenna<double>("3GPP", 1.0, 3.5e9, {n, n, -1.0}), "Input 'element' (SLA_V) must be >= 0, an attenuation in dB below the peak (Inf: no limit).");
        CHECK_THROWS_AS(generate_antenna<double>("3GPP", 1.0, 3.5e9, {n, n, n, -inf}), std::invalid_argument);
        CHECK_THROWS_AS(generate_antenna<double>("3GPP", 1.0, 3.5e9, {n, n, n, n, -inf}), std::invalid_argument);
    }
    SECTION("pattern")
    {
        auto p = quadriga_lib::generate_antenna<double>("omni", 10.0);
        CHECK_THROWS_WITH(generate_antenna<double>("3GPP", 1.0, 3.5e9, {65.0}, {}, {}, {}, {}, {}, {}, {}, 0, p), "Inputs 'element' and 'pattern' cannot be given together.");
        quadriga_lib::copy_element(p, 0, {1});
        CHECK_THROWS_WITH(generate_antenna<double>("3GPP", 1.0, 3.5e9, {}, {}, {}, {2}, {}, {}, {}, {}, 0, p), "Input 'pol' must be [1, 1] for a 'pattern' with more than one element.");
        CHECK_THROWS_WITH(generate_antenna<double>("3GPP", 1.0, 3.5e9, {}, {}, {}, {1, 2}, {}, {}, {}, {}, 0, p), "Input 'pol' must be [1, 1] for a 'pattern' with more than one element.");
        CHECK_THROWS_WITH(generate_antenna<double>("3GPP", 1.0, 1e-300, {}, {2}, {}, {}, {}, {}, {}, {}, 0, p), "Inputs 'spacing' and 'center_freq' give non-finite element positions.");
        p.azimuth_grid.resize(3);
        CHECK_THROWS_AS(generate_antenna<double>("3GPP", 1.0, 3.5e9, {}, {}, {}, {}, {}, {}, {}, {}, 0, p), std::invalid_argument);
    }
}

TEST_CASE("generate_antenna custom - element defaults, flat cuts and validation")
{
    // NaN selects the defaults (90, 90, Inf); a beamwidth must be > 0 (Inf: flat cut), floor_dB > 0 (Inf: no floor)
    const auto ref = quadriga_lib::generate_antenna<double>("custom", 10.0, NAN, {90.0, 90.0});
    CHECK(max_diff(quadriga_lib::generate_antenna<double>("custom", 10.0, NAN, {qd_nan, qd_nan, qd_nan}), ref) == 0.0);
    for (double bw : {0.0, -5.0, -qd_inf})
    {
        CHECK_THROWS_WITH(quadriga_lib::generate_antenna<double>("custom", 10.0, NAN, {bw, 90.0}), "Input 'element' (az_3dB) must be > 0 degrees (Inf: no taper).");
        CHECK_THROWS_WITH(quadriga_lib::generate_antenna<double>("custom", 10.0, NAN, {90.0, bw}), "Input 'element' (el_3dB) must be > 0 degrees (Inf: no taper).");
    }
    // An infinite beamwidth gives a flat cut: every elevation row is constant over azimuth, every azimuth column over elevation
    const auto flat_az = quadriga_lib::generate_antenna<double>("custom", 10.0, NAN, {qd_inf, 40.0});
    const auto flat_el = quadriga_lib::generate_antenna<double>("custom", 10.0, NAN, {40.0, qd_inf});
    const arma::mat Pa = arma::abs(flat_az.e_theta.slice(0)), Pe = arma::abs(flat_el.e_theta.slice(0));
    CHECK(arma::abs(Pa.each_col() - Pa.col(0)).max() < 1e-14 * Pa.max());
    CHECK(arma::abs(Pe.each_row() - Pe.row(Pe.n_rows / 2)).max() < 1e-14 * Pe.max());
    CHECK(Pa.col(0).min() < 0.5 * Pa.max()); // the other cut keeps its taper
    // floor_dB is the power floor in dB below the peak: the poles, where the taper is 0, sit 10 dB below the boresight
    const arma::mat P = arma::square(arma::abs(quadriga_lib::generate_antenna<double>("custom", 10.0, NAN, {30.0, 30.0, 10.0}).e_theta.slice(0)));
    CHECK(std::abs(P.min() / P.max() - 0.1) < 1e-12);
    for (double f : {0.0, -10.0, -qd_inf})
        CHECK_THROWS_WITH(quadriga_lib::generate_antenna<double>("custom", 10.0, NAN, {90.0, 90.0, f}), "Input 'element' (floor_dB) must be > 0, the attenuation of the floor in dB below the peak (Inf: no floor).");
}

TEST_CASE("Antenna array generators - grid resolution")
{
    // NaN and values <= 0 (also -Inf) select the default (1 degree; omni and xpol 10 degree); +Inf and values below 0.1
    // or above 90 degree throw
    for (double res : {qd_inf, 0.09, 1.0e-300, 90.5, 1000.0})
    {
        INFO("res = " << res);
        CHECK_THROWS_AS(quadriga_lib::generate_antenna<double>("omni", res), std::invalid_argument);
        CHECK_THROWS_AS(quadriga_lib::generate_antenna<double>("xpol", res), std::invalid_argument);
        CHECK_THROWS_AS(quadriga_lib::generate_antenna<double>("dipole", res), std::invalid_argument);
        CHECK_THROWS_AS(quadriga_lib::generate_antenna<double>("half-wave-dipole", res), std::invalid_argument);
        CHECK_THROWS_AS(quadriga_lib::generate_antenna<double>("custom", res, NAN, {90.0, 90.0}), std::invalid_argument);
        CHECK_THROWS_AS(quadriga_lib::generate_antenna<double>("ula", res, 3.0e9, {}, {1, 2}, {0.5}), std::invalid_argument);
        CHECK_THROWS_AS(quadriga_lib::generate_antenna<double>("3GPP", res, 3.0e9), std::invalid_argument);
        CHECK_THROWS_AS(quadriga_lib::generate_irs<double>(res, 3.0e9, {}, {}, {}, {}, {}, {}, {}, {}, {}, {0.0, 0.0}, {0.0, 0.0}), std::invalid_argument);
    }
    CHECK_THROWS_AS(quadriga_lib::generate_antenna<float>("omni", std::numeric_limits<float>::denorm_min()), std::invalid_argument);
    for (double res : {qd_nan, 0.0, -5.0, -qd_inf})
    {
        CHECK(quadriga_lib::generate_antenna<double>("dipole", res).n_azimuth() == 361);
        CHECK(quadriga_lib::generate_antenna<double>("custom", res, NAN, {90.0, 90.0}).n_azimuth() == 361);
        CHECK(quadriga_lib::generate_antenna<double>("omni", res).n_azimuth() == 37);
        CHECK(quadriga_lib::generate_irs<double>(res, 3.0e9, {}, {}, {}, {}, {}, {}, {}, {}, {}, {0.0, 0.0}, {0.0, 0.0}).n_azimuth() == 73);
    }
    CHECK(quadriga_lib::generate_antenna<double>("omni", 90.0).n_azimuth() == 5);
}

TEST_CASE("generate_antenna - aliases, default resolution and center frequency")
{
    // res NaN or <= 0 is 10 degree for omni and xpol, 1 degree otherwise; the aliases give the same antenna (exact);
    // every result has the given center frequency
    using quadriga_lib::generate_antenna;
    const double fc = 2.0e9;
    CHECK(generate_antenna<double>("iso", qd_nan, fc).n_azimuth() == 37);
    CHECK(generate_antenna<double>("omni", qd_nan, fc).n_azimuth() == 37);
    CHECK(generate_antenna<double>("xpol", 0.0, fc).n_azimuth() == 37);
    CHECK(generate_antenna<double>("dipole", -1.0, fc).n_azimuth() == 361);
    CHECK(generate_antenna<double>("half-wave-dipole", qd_nan, fc).n_azimuth() == 361);
    CHECK(generate_antenna<double>("custom", qd_nan, fc).n_azimuth() == 361);
    CHECK(generate_antenna<double>("3GPP", qd_nan, fc).n_azimuth() == 361);
    CHECK(max_diff(generate_antenna<double>("omni", 5.0, fc), generate_antenna<double>("iso", 5.0, fc)) == 0.0);
    CHECK(max_diff(generate_antenna<double>("short-dipole", 5.0, fc), generate_antenna<double>("dipole", 5.0, fc)) == 0.0);
    CHECK(max_diff(generate_antenna<double>("3gpp", 10.0, fc, {}, {2, 2}), generate_antenna<double>("3GPP", 10.0, fc, {}, {2, 2})) == 0.0);
    for (const std::string type : {"omni", "xpol", "dipole", "half-wave-dipole", "custom", "ula", "3GPP"})
        CHECK(generate_antenna<double>(type, 10.0, fc).center_freq == fc);
    CHECK(generate_antenna<float>("omni").center_freq == 299792458.0f);
}

TEST_CASE("generate_antenna - input validation")
{
    using quadriga_lib::generate_antenna;
    const auto p = quadriga_lib::generate_antenna<double>("omni", 10.0);
    REQUIRE_NOTHROW(generate_antenna<double>("3GPP", 30.0, 3.5e9, {}, {2}, {0.5}, {3}, {1}, {5.0}, {}, {}, 0, p, "combine"));

    SECTION("type")
    {
        CHECK_THROWS_WITH(generate_antenna<double>("multibeam"), "Input 'type' has an unsupported value 'multibeam'.");
        CHECK_THROWS_AS(generate_antenna<double>("OMNI"), std::invalid_argument);
    }
    SECTION("inputs a type does not use")
    {
        CHECK_THROWS_WITH(generate_antenna<double>("omni", 10.0, 3e9, {}, {2}), "Input 'panel' is not used by type 'omni'.");
        CHECK_THROWS_WITH(generate_antenna<double>("xpol", 10.0, 3e9, {}, {}, {0.5}), "Input 'spacing' is not used by type 'xpol'.");
        CHECK_THROWS_WITH(generate_antenna<double>("dipole", 10.0, 3e9, {}, {}, {}, {}, {1}), "Input 'ports' is not used by type 'dipole'.");
        CHECK_THROWS_WITH(generate_antenna<double>("custom", 10.0, 3e9, {}, {}, {}, {1}), "Input 'pol' is not used by type 'custom'.");
        CHECK_THROWS_WITH(generate_antenna<double>("custom", 10.0, 3e9, {}, {}, {}, {}, {}, {5.0}), "Input 'steer' is not used by type 'custom'.");
        CHECK_THROWS_WITH(generate_antenna<double>("ula", 10.0, 3e9, {65.0}), "Input 'element' is not used by type 'ula'.");
        CHECK_THROWS_WITH(generate_antenna<double>("custom", 10.0, 3e9, {}, {}, {}, {}, {}, {}, {}, {}, 0, p), "Input 'pattern' is not used by type 'custom'.");
        CHECK_THROWS_WITH(generate_antenna<double>("3GPP", 10.0, 3e9, {}, {}, {}, {}, {}, {}, {0.2}), "Input 'device_size' is not used by type '3GPP'.");
        CHECK_THROWS_WITH(generate_antenna<double>("ula", 10.0, 3e9, {}, {}, {}, {}, {}, {}, {}, {1}), "Input 'locations' is not used by type 'ula'.");
        CHECK_THROWS_WITH(generate_antenna<double>("half-wave-dipole", 10.0, 3e9, {}, {}, {}, {}, {}, {}, {}, {}, 0, {}, "combine"),
                          "Flag 'combine' is not used by type 'half-wave-dipole'.");
        CHECK_THROWS_WITH(generate_antenna<double>("ula", 10.0, 3e9, {}, {}, {}, {}, {}, {}, {}, {}, 0, {}, "nosuchflag"),
                          "Input 'flags' has the unknown flag 'nosuchflag'; allowed: 'combine'.");
    }
    SECTION("center_freq")
    {
        for (double fc : {0.0, -qd_inf, qd_inf})
            CHECK_THROWS_WITH(generate_antenna<double>("omni", 10.0, fc), "Input 'center_freq' must be positive and finite.");
        // NaN is the default 299792458 Hz: a wavelength of 1 m, here the element spacing of a ULA
        const auto u = generate_antenna<double>("ula", 10.0, qd_nan, {}, {1, 2}, {0.5});
        CHECK(u.center_freq == 299792458.0);
        CHECK(std::abs(u.element_pos(1, 1) - u.element_pos(1, 0) - 0.5) < 1e-14);
    }
    SECTION("element of custom")
    {
        CHECK_THROWS_AS(generate_antenna<double>("custom", 10.0, 3e9, {90.0, 90.0, 10.0, 1.0}), std::invalid_argument);
        CHECK_THROWS_WITH(generate_antenna<double>("custom", 10.0, 3e9, {0.0}), "Input 'element' (az_3dB) must be > 0 degrees (Inf: no taper).");
        CHECK_THROWS_WITH(generate_antenna<double>("custom", 10.0, 3e9, {qd_nan, -qd_inf}), "Input 'element' (el_3dB) must be > 0 degrees (Inf: no taper).");
        for (double x : {0.0, -3.0, -qd_inf, 1e-17})
            CHECK_THROWS_WITH(generate_antenna<double>("custom", 10.0, 3e9, {qd_nan, qd_nan, x}),
                              "Input 'element' (floor_dB) must be > 0, the attenuation of the floor in dB below the peak (Inf: no floor).");
        // floor_dB = Inf is no floor, the default; NaN selects it
        const auto c0 = generate_antenna<double>("custom", 10.0, 3e9);
        CHECK(max_diff(generate_antenna<double>("custom", 10.0, 3e9, {90.0, 90.0, qd_inf}), c0) == 0.0);
        CHECK(max_diff(generate_antenna<double>("custom", 10.0, 3e9, {90.0, 90.0, qd_nan}), c0) == 0.0);
    }
}

TEST_CASE("generate_irs - weights, gain, polarizations and element")
{
    // 0 dB: all magnitudes 1; directions at broadside: all weights 1; the gain scales the weights of its entry; the
    // polarizations at a position share the weight; swapping the ends changes nothing; one entry of an end serves all
    const double fc = 28e9;
    const arma::mat d1 = {{0.0, -40.0}}, d2 = {{0.0, 20.0}, {-10.0, 35.0}, {60.0, 45.0}};
    const auto a = quadriga_lib::generate_irs<double>(10.0, fc, {}, {4, 3, 1, 2}, {0.5, 0.6}, {3, 2}, {}, {}, {}, {}, {}, d1, d2);
    REQUIRE(a.n_elements() == 48);
    REQUIRE(a.n_ports() == 3);
    CHECK(a.name == "irs");
    CHECK(a.center_freq == fc);
    CHECK(a.is_valid().empty());
    CHECK(arma::abs(arma::abs(a.port_weights) - 1.0).max() < 1e-12);
    for (arma::uword e = 0; e < 48; e += 2)
        CHECK(arma::abs(a.port_weights.row(e) - a.port_weights.row(e + 1)).max() < 1e-12);
    const auto panel = quadriga_lib::generate_antenna<double>("3GPP", 10.0, fc, {}, {4, 3, 1, 2}, {0.5, 0.6}, {3, 2});
    CHECK(arma::abs(a.element_pos - panel.element_pos).max() < 1e-12);

    const auto swapped = quadriga_lib::generate_irs<double>(10.0, fc, {}, {4, 3, 1, 2}, {0.5, 0.6}, {3, 2}, {}, {}, {}, {}, {}, d2, d1);
    CHECK(arma::abs(swapped.port_weights - a.port_weights).max() < 1e-12);
    const auto g = quadriga_lib::generate_irs<double>(10.0, fc, {}, {4, 3, 1, 2}, {0.5, 0.6}, {3, 2}, {}, {}, {}, {}, {-20.0, 0.0, 6.0}, d1, d2);
    for (arma::uword i = 0; i < 3; ++i)
        CHECK(arma::abs(g.port_weights.col(i) - a.port_weights.col(i) * std::pow(10.0, (i == 0 ? -20.0 : (i == 1 ? 0.0 : 6.0)) / 20.0)).max() < 1e-12);
    const auto b = quadriga_lib::generate_irs<double>(NAN, NAN, {}, {2, 2}, {}, {}, {}, {}, {}, {}, -1.0, {0.0}, {0.0});
    CHECK(arma::abs(b.port_weights - std::pow(10.0, -0.05)).max() < 1e-12);
    CHECK(b.n_azimuth() == 73); // 5 degree
    CHECK(b.center_freq == 299792458.0);

    const auto el = quadriga_lib::generate_irs<double>(10.0, fc, {90.0, 60.0, 20.0}, {}, {}, {}, {}, {}, {}, {}, {}, {0.0}, {0.0});
    const auto el_ref = quadriga_lib::generate_antenna<double>("custom", 10.0, fc, {90.0, 60.0, 20.0});
    CHECK(arma::abs(el.e_theta / el.e_theta.max() - el_ref.e_theta / el_ref.e_theta.max()).max() < 1e-12); // The shape

    // The peak gain is at most that of the cell, 4 pi d_V d_H; larger cells keep the directivity of the element
    auto peak = [](const quadriga_lib::arrayant<double> &x) { return std::pow(arma::abs(x.e_theta).max(), 2.0); };
    auto cell = [&](const arma::vec &spacing)
    { return peak(quadriga_lib::generate_irs<double>(10.0, fc, {90.0, 60.0, 20.0}, {}, spacing, {}, {}, {}, {}, {}, {}, {0.0}, {0.0})); };
    CHECK(std::abs(cell({0.2, 0.3}) / (4.0 * arma::datum::pi * 0.06) - 1.0) < 1e-12);
    CHECK(std::abs(cell({1.0}) / peak(el_ref) - 1.0) < 1e-12);
    const auto cell_f = quadriga_lib::generate_irs<float>(10.0, fc, {90.0, 60.0}, {}, {0.2, 0.3}, {}, {}, {}, {}, {}, {}, {0.0}, {0.0});
    CHECK(std::abs(std::pow(double(arma::abs(cell_f.e_theta).max()), 2.0) / (4.0 * arma::datum::pi * 0.06) - 1.0) < 1e-5);

    // float: the weights agree within the float rounding of the element positions
    const auto f = quadriga_lib::generate_irs<float>(10.0, fc, {}, {4, 3, 1, 2}, {0.5, 0.6}, {3, 2}, {}, {}, {}, {}, {}, d1, d2);
    CHECK(arma::abs(arma::conv_to<arma::cx_mat>::from(f.port_weights) - a.port_weights).max() < 1e-5);
}

TEST_CASE("generate_irs - input validation")
{
    const arma::mat d = {{0.0, 10.0}}, p = {1.0, 2.0, 3.0}, z = {0.0, 0.0, 0.0}, none;
    auto irs = [](const arma::mat &tp, const arma::mat &rp, const arma::mat &ip, const arma::mat &io, const arma::vec &g, const arma::mat &st, const arma::mat &sr)
    { return quadriga_lib::generate_irs<double>(30.0, 3e9, {}, {2, 2}, {}, {}, tp, rp, ip, io, g, st, sr); };
    REQUIRE_NOTHROW(irs(p, none, z, z, {}, none, d));
    REQUIRE_NOTHROW(irs(z, z, z, z, {}, none, none)); // Ends at the centre of the IRS
    CHECK_THROWS_WITH(irs(none, none, none, none, {}, none, d), "Exactly one of the inputs 'tx_pos' and 'steer_tx' must be given.");
    CHECK_THROWS_WITH(irs(none, none, none, none, {}, d, none), "Exactly one of the inputs 'rx_pos' and 'steer_rx' must be given.");
    CHECK_THROWS_WITH(irs(p, none, z, z, {}, d, d), "Exactly one of the inputs 'tx_pos' and 'steer_tx' must be given.");
    CHECK_THROWS_WITH(irs(none, none, z, none, {}, d, d), "Inputs 'irs_pos' and 'irs_orientation' are only used with 'tx_pos' or 'rx_pos'.");
    CHECK_THROWS_WITH(irs(p, none, none, z, {}, none, d), "Inputs 'irs_pos' and 'irs_orientation' are required with 'tx_pos' or 'rx_pos'.");
    CHECK_THROWS_WITH(irs(p, none, z, none, {}, none, d), "Inputs 'irs_pos' and 'irs_orientation' are required with 'tx_pos' or 'rx_pos'.");
    CHECK_THROWS_WITH(irs(p, none, arma::mat{0.0, 0.0}, z, {}, none, d), "Input 'irs_pos' must have 3 elements.");
    CHECK_THROWS_WITH(irs(arma::mat{0.0, 1e308, 1e308}, none, z, z, {}, none, d), "Inputs 'tx_pos' and 'rx_pos' are too large.");
    CHECK_THROWS_WITH(irs(arma::mat(2, 3, arma::fill::ones), none, z, z, {}, none, d), "Input 'tx_pos' must have 3 rows.");
    CHECK_THROWS_WITH(irs(none, arma::mat{0.0, qd_inf, 0.0}, z, z, {}, d, none), "Input 'rx_pos' must be finite.");
    CHECK_THROWS_WITH(irs(none, none, none, none, {}, arma::mat(1, 3, arma::fill::zeros), d), "Input 'steer_tx' must have 1 or 2 columns.");
    for (double x : {90.5, -91.0, qd_nan, qd_inf})
        CHECK_THROWS_WITH(irs(none, none, none, none, {}, d, arma::mat{0.0, x}), "Input 'steer_rx' must have values between -90 and 90 degrees.");
    for (double x : {301.0, qd_nan, -qd_inf})
        CHECK_THROWS_WITH(irs(none, none, none, none, {x}, d, d), "Input 'gain' must have values between -300 and 300 dB.");
    for (const arma::vec &s : {arma::vec{0.0}, arma::vec{0.5, 0.0}})
        CHECK_THROWS_WITH(quadriga_lib::generate_irs<double>(30.0, 3e9, {}, {2, 2}, s, {}, {}, {}, {}, {}, {}, d, d), "Input 'spacing' (d_V, d_H) of an IRS must be > 0.");
    CHECK_THROWS_WITH(irs(none, arma::mat(3, 2, arma::fill::ones), z, z, {0.0, 0.0, 0.0}, d, none),
                      "The Tx end, the Rx end and 'gain' must each have one entry or the same number of entries.");
}

TEST_CASE("generate_antenna half-wave-dipole - pattern equals cos(pi/2 sin(el)) / cos(el), also at the poles")
{
    const auto d = quadriga_lib::generate_antenna<double>("half-wave-dipole");
    const auto f = quadriga_lib::generate_antenna<float>("half-wave-dipole");
    const double scale = 1.280968208215292, pih = 0.5 * arma::datum::pi;
    double d_model = 0.0, d_float = 0.0;
    for (arma::uword i = 1; i + 1 < d.n_elevation(); ++i)
    {
        const double el = d.elevation_grid(i);
        d_model = std::max(d_model, std::abs(d.e_theta(i, 0, 0) - scale * std::cos(pih * std::sin(el)) / std::cos(el)));
    }
    for (arma::uword i = 0; i < d.n_elevation(); ++i)
        d_float = std::max(d_float, std::abs(cxd(f.e_theta(i, 0, 0)) - d.e_theta(i, 0, 0)));
    CHECK(d_model < 1e-12);
    CHECK(d_float < 1e-6);
    for (arma::uword i : {0ULL, 180ULL})
    {
        CHECK(std::abs(d.e_theta(i, 7, 0)) < 1e-12); // Limit 0 at the poles
        CHECK(std::abs(f.e_theta(i, 7, 0)) < 1e-6f);
    }
}

// Handheld UT field of TR 38.901 eq. 7.3-6 to 7.3-8 (beta = 0) with the Table 7.3-2 element at (theta, phi) in rad, for
// bearing alpha and roll gamma; 'second' is the phi'' field pattern; false on the z'' axis, where psi is undefined
static bool ut_field(double theta, double phi, double alpha, double gamma, bool second, double &F_theta, double &F_phi)
{
    const double rad2deg = 180.0 / arma::datum::pi, cg = std::cos(gamma), sg = std::sin(gamma), dp = phi - alpha;
    const double x = std::sin(theta) * std::cos(dp), y = std::sin(theta) * std::sin(dp), z = std::cos(theta);
    const double y2 = cg * y + sg * z, z2 = std::min(1.0, std::max(-1.0, cg * z - sg * y)); // eq. 7.1-7, 7.1-8
    const double den = std::sqrt(1.0 - z2 * z2);
    if (den < 1e-6)
        return false;
    const double cos_psi = (cg * std::sin(theta) + sg * std::sin(dp) * z) / den, sin_psi = sg * std::cos(dp) / den;
    const double A_V = std::min(12.0 * std::pow((std::acos(z2) * rad2deg - 90.0) / 125.0, 2.0), 22.5);
    const double A_H = std::min(12.0 * std::pow(std::atan2(y2, x) * rad2deg / 125.0, 2.0), 22.5);
    const double F = std::pow(10.0, (5.3 - std::min(A_V + A_H, 22.5)) / 20.0);
    F_theta = second ? -sin_psi * F : cos_psi * F, F_phi = second ? cos_psi * F : sin_psi * F;
    return true;
}

// Largest field error of element e against ut_field over the grid; sign = -1 compares with the negated field
static double ut_field_error(const quadriga_lib::arrayant<double> &ant, arma::uword e, double alpha, double gamma, bool second, double sign = 1.0)
{
    double d = 0.0;
    for (arma::uword j = 0; j < ant.n_azimuth(); ++j)
        for (arma::uword i = 0; i < ant.n_elevation(); ++i)
        {
            double F_t, F_p;
            if (ut_field(0.5 * arma::datum::pi - ant.elevation_grid(i), ant.azimuth_grid(j), alpha, gamma, second, F_t, F_p))
                d = std::max(d, std::hypot(std::abs(ant.e_theta(i, j, e) - sign * F_t), std::abs(ant.e_phi(i, j, e) - sign * F_p)));
        }
    return d;
}

TEST_CASE("generate_antenna 3GPP-UT - positions and fields of Tables A.6-1 and A.6-2")
{
    const double x_cm[8] = {-7.5, 0.0, 7.5, 7.5, 7.5, 0.0, -7.5, -7.5}, y_cm[8] = {-3.5, -3.5, -3.5, 0.0, 3.5, 3.5, 3.5, 0.0};
    const double bearing[8] = {-155.0, -90.0, -25.0, 0.0, 25.0, 90.0, 155.0, 180.0}, deg2rad = arma::datum::pi / 180.0;
    for (arma::uword P : {1, 2})
    {
        const auto ant = quadriga_lib::generate_antenna<double>("3GPP-UT", 5.0, 7.0e9, {}, {}, {}, {P});
        REQUIRE(ant.n_elements() == 8 * P);
        CHECK(ant.name == "3gpp-ut");
        CHECK(arma::abs(ant.port_weights - arma::mat(8 * P, 8 * P, arma::fill::eye)).max() == 0.0);
        double d_field = 0.0;
        for (arma::uword e = 0; e < 8 * P; ++e)
        {
            const arma::uword u = e / P;
            CHECK(std::abs(ant.element_pos(0, e) - 0.01 * x_cm[u]) < 1e-12);
            CHECK(std::abs(ant.element_pos(1, e) - 0.01 * y_cm[u]) < 1e-12);
            CHECK(ant.element_pos(2, e) == 0.0);
            const double alpha = std::atan2(y_cm[u], x_cm[u]); // Within 0.05 degree of the rounded table value
            CHECK(std::abs(alpha / deg2rad - bearing[u]) < 0.05);
            d_field = std::max(d_field, ut_field_error(ant, e, alpha, (P == 1 ? 90.0 : 45.0) * deg2rad, e % P == 1));
        }
        INFO("P = " << P);
        CHECK(d_field < 0.01); // Interpolation of the rotation on the 5 degree grid; the peak is 1.84
    }
}

TEST_CASE("generate_antenna 3GPP-UT - published calibration values")
{
    // F_theta' and F_phi' of the antennas 1 to 8 in the UT LCS, Table 7.8-2A metric 5, Config D: results of InterDigital
    // in 3GPP R1-2506406 (Calibration_UTant); [theta, phi] in degree
    const double ref[8][4] = {
        {45, 15, 0.0458130303, -0.3668065343},
        {50, 55, 0.1443569292, -0.3207327858},
        {55, 95, 0.2687239569, -0.2706762346},
        {60, 135, 0.1258446118, -0.2516892236},
        {65, 175, 0.0535240607, -0.2192127212},
        {70, 215, 0.0940772519, -0.1926015243},
        {75, 255, 0.2522915276, -0.1721763073},
        {80, 295, 0.0505436807, -0.1357279167},};
    const auto ant = quadriga_lib::generate_antenna<double>("3GPP-UT", 1.0, 7.0e9);
    for (arma::uword u = 0; u < 8; ++u)
    {
        const arma::uword i = arma::uword(90.0 - ref[u][0] + 90.0), j = (arma::uword(ref[u][1]) + 180) % 360;
        INFO("antenna " << u + 1);
        CHECK(std::abs(ant.e_theta(i, j, u) - ref[u][2]) < 1e-4);
        CHECK(std::abs(ant.e_phi(i, j, u) - ref[u][3]) < 1e-4);
    }
}

TEST_CASE("generate_antenna 3GPP-UT - locations, device size, polarization and fill rules")
{
    const double n = qd_nan;
    const auto all = quadriga_lib::generate_antenna<double>("3GPP-UT", 10.0, 7.0e9);
    const auto call = [](const arma::vec &element, const arma::uvec &pol, const arma::vec &size, const arma::uvec &loc)
    { return quadriga_lib::generate_antenna<double>("3GPP-UT", 10.0, 7.0e9, element, {}, {}, pol, {}, {}, size, loc); };

    SECTION("Locations keep the caller's order, repeats are separate antennas")
    {
        const arma::uvec loc = {1, 7, 3, 5, 7};
        const auto a = call({}, {}, {}, loc);
        REQUIRE(a.n_elements() == 5);
        for (arma::uword l = 0; l < 5; ++l)
        {
            CHECK(arma::abs(a.e_theta.slice(l) - all.e_theta.slice(loc[l] - 1)).max() == 0.0);
            CHECK(arma::abs(a.element_pos.col(l) - all.element_pos.col(loc[l] - 1)).max() == 0.0);
        }
        CHECK(arma::abs(a.port_weights - arma::mat(5, 5, arma::fill::eye)).max() == 0.0);
    }
    SECTION("Omitted, default-coded and explicit inputs agree exactly")
    {
        for (const auto &a : {call({n, n, n, n}, {0, 0}, {n, n, n}, {}), call({125.0, 125.0, 22.5, 22.5, 5.3}, {1, 1}, {0.15, 0.07, 0.0}, {1, 2, 3, 4, 5, 6, 7, 8})})
            CHECK(max_diff(a, all) == 0.0);
    }
    SECTION("The device size sets positions and bearings")
    {
        const auto a = call({}, {}, {0.2, 0.1}, {5});
        CHECK(std::abs(a.element_pos(0, 0) - 0.1) < 1e-12);
        CHECK(std::abs(a.element_pos(1, 0) - 0.05) < 1e-12);
        CHECK(ut_field_error(a, 0, std::atan2(0.05, 0.1), 0.5 * arma::datum::pi, false) < 0.015); // Interpolation on the 10 degree grid
    }
    SECTION("Model-1 and Model-2 agree for one field pattern, Model-1 keeps a custom field")
    {
        CHECK(max_diff(call({}, {1, 2}, {}, {}), all) < 1e-12);
        auto omni = quadriga_lib::generate_antenna<double>("omni", 10.0);
        omni.e_theta *= std::complex<double>(1.0, 1.0);
        const auto call_p = [&](const arma::uvec &pol)
        { return quadriga_lib::generate_antenna<double>("3GPP-UT", 10.0, 7.0e9, {}, {}, {}, pol, {}, {}, {}, {4}, 0, omni); };
        CHECK(arma::abs(arma::imag(call_p({1, 2}).e_theta)).max() == 0.0);
        CHECK(arma::abs(arma::imag(call_p({1, 1}).e_theta)).max() > 0.5);
        CHECK(max_diff(call_p({}), call_p({1, 1})) == 0.0); // The default keeps the given fields
    }
    SECTION("The roll follows the polarization and the model default")
    {
        CHECK(max_diff(call({}, {3}, {}, {4}), call({}, {3, 2}, {}, {4})) == 0.0);
        for (arma::uword p : {2, 3})
        {
            auto ref = quadriga_lib::generate_antenna<double>("3GPP", 10.0, 7.0e9, {125.0, 125.0, 22.5, 22.5, 5.3}, {}, {}, {p, 1});
            quadriga_lib::rotate_pattern(ref, arma::vec{(p == 2 ? 0.25 : 0.5) * arma::datum::pi, 0.0, 0.0}, {"nogrid"});
            const auto a = call({}, {p, 1}, {}, {4});
            CHECK(arma::abs(a.e_theta - ref.e_theta).max() < 1e-12);
            CHECK(arma::abs(a.e_phi - ref.e_phi).max() < 1e-12);
        }
    }
    SECTION("A pattern on an irregular grid is resampled before it is turned")
    {
        const double d2r = arma::datum::pi / 180.0;
        quadriga_lib::arrayant<double> p; // 40 degree beam
        p.azimuth_grid = arma::vec{-180, -120, -60, -30, -20, -10, 0, 10, 20, 30, 60, 120, 180} * d2r;
        p.elevation_grid = arma::vec{-90, -45, -20, -10, 0, 10, 20, 45, 90} * d2r;
        p.e_theta.set_size(9, 13, 1);
        for (arma::uword j = 0; j < 13; ++j)
            for (arma::uword i = 0; i < 9; ++i)
                p.e_theta(i, j, 0) = std::pow(10.0, -0.6 * (std::pow(p.azimuth_grid(j) / d2r / 40.0, 2.0) + std::pow(p.elevation_grid(i) / d2r / 40.0, 2.0)) / 1.0);
        p.e_phi.zeros(9, 13, 1);
        const auto a = quadriga_lib::generate_antenna<double>("3GPP-UT", 10.0, 7.0e9, {}, {}, {}, {}, {}, {}, {}, {}, 0, p);
        REQUIRE(a.n_elements() == 8);
        const arma::uword i0 = arma::index_min(arma::abs(a.elevation_grid));
        for (arma::uword e = 0; e < 8; ++e)
        {
            const double bearing = std::atan2(a.element_pos(1, e), a.element_pos(0, e));
            const arma::uword j0 = arma::index_min(arma::abs(a.azimuth_grid - bearing));
            INFO("antenna " << e + 1);
            CHECK(std::hypot(std::abs(a.e_theta(i0, j0, e)), std::abs(a.e_phi(i0, j0, e))) > std::pow(10.0, -1.0 / 20.0)); // Within 1 dB of the peak
        }

        quadriga_lib::arrayant<double> one; // A single sample is the isotropic element
        one.azimuth_grid = arma::vec{0.0}, one.elevation_grid = arma::vec{0.0};
        one.e_theta.ones(1, 1, 1), one.e_phi.zeros(1, 1, 1);
        const auto b = quadriga_lib::generate_antenna<double>("3GPP-UT", 10.0, 7.0e9, {}, {}, {}, {}, {}, {}, {}, {6}, 0, one);
        const arma::uword ib = arma::index_min(arma::abs(b.elevation_grid)), jb = arma::index_min(arma::abs(b.azimuth_grid - 0.5 * arma::datum::pi));
        CHECK(std::abs(b.e_theta(ib, jb, 0)) < 1e-6);
        CHECK(std::min(std::abs(b.e_phi(ib, jb, 0) - 1.0), std::abs(b.e_phi(ib, jb, 0) + 1.0)) < 1e-6); // +1 or -1
    }
    SECTION("A two-element pattern is the TR pair of field patterns")
    {
        const auto pair = quadriga_lib::generate_antenna<double>("3GPP", 10.0, 7.0e9, {125.0, 125.0, 22.5, 22.5, 5.3}, {}, {}, {2, 2});
        const auto a = quadriga_lib::generate_antenna<double>("3GPP-UT", 10.0, 7.0e9, {}, {}, {}, {}, {}, {}, {}, {}, 0, pair);
        CHECK(max_diff(a, call({}, {2, 2}, {}, {})) < 1e-12);
    }
    SECTION("Slants at roll 90 degrees have the two TR polarizations at boresight, in swapped order")
    {
        const auto tr = call({}, {2, 2}, {}, {4}), slant = call({}, {3, 2}, {}, {4});
        REQUIRE(slant.n_elements() == 2);
        const arma::uword i = 9, j = 18; // Boresight of location 4: azimuth 0, elevation 0
        for (arma::uword e = 0; e < 2; ++e)
        {
            CHECK(std::abs(slant.e_theta(i, j, e) - tr.e_theta(i, j, 1 - e)) < 1e-6);
            CHECK(std::abs(slant.e_phi(i, j, e) - tr.e_phi(i, j, 1 - e)) < 1e-6);
        }
    }
    SECTION("Float equals double")
    {
        const auto f = quadriga_lib::generate_antenna<float>("3GPP-UT", 10.0, 7.0e9);
        double d = 0.0;
        for (arma::uword e = 0; e < 8; ++e)
            for (arma::uword k = 0; k < all.e_theta.n_elem / 8; ++k)
                d = std::max(d, std::abs(cxd(f.e_theta.slice_memptr(e)[k]) - all.e_theta.slice_memptr(e)[k]) +
                                    std::abs(cxd(f.e_phi.slice_memptr(e)[k]) - all.e_phi.slice_memptr(e)[k]));
        CHECK(d < 1e-5);
    }
}

TEST_CASE("generate_antenna 3GPP-CPE - locations of Fig. 7.3-6 and the element")
{
    const auto ant = quadriga_lib::generate_antenna<double>("3GPP-CPE", 10.0, 3.5e9);
    REQUIRE(ant.n_elements() == 9);
    CHECK(ant.name == "3gpp-cpe");
    const double y[9] = {-0.1, -0.1, -0.1, 0.0, 0.1, 0.1, 0.1, 0.0, 0.0}, z[9] = {0.1, 0.0, -0.1, -0.1, -0.1, 0.0, 0.1, 0.1, 0.0};
    const auto element = quadriga_lib::generate_antenna<double>("3GPP", 10.0, 3.5e9, {90.0, 90.0, 25.0, 25.0, 5.0});
    for (arma::uword e = 0; e < 9; ++e)
    {
        CHECK(ant.element_pos(0, e) == 0.0);
        CHECK(std::abs(ant.element_pos(1, e) - y[e]) < 1e-12);
        CHECK(std::abs(ant.element_pos(2, e) - z[e]) < 1e-12);
        CHECK(arma::abs(ant.e_theta.slice(e) - element.e_theta.slice(0)).max() == 0.0);
    }
    const auto iso = quadriga_lib::generate_antenna<double>("3GPP-CPE", 10.0, 3.5e9, {qd_inf, qd_inf, qd_nan, qd_nan, 0.0});
    CHECK(arma::abs(iso.e_theta - 1.0).max() < 1e-12);
    const auto x = quadriga_lib::generate_antenna<double>("3gpp-cpe", 10.0, 28e9, {}, {}, {}, {3, 2}, {}, {}, {qd_nan, 0.4, 0.0}, {9, 7, 7});
    REQUIRE(x.n_elements() == 6);
    CHECK(std::abs(x.element_pos(1, 2) - 0.2) < 1e-12);
    CHECK(x.element_pos(2, 2) == 0.0);
}

TEST_CASE("generate_antenna 3GPP-UT and 3GPP-CPE - input validation")
{
    const auto dev = [](const std::string &type, const arma::vec &size, const arma::uvec &loc)
    { quadriga_lib::generate_antenna<double>(type, 30.0, 3.5e9, {}, {}, {}, {}, {}, {}, size, loc); };
    const std::string hh = "Input 'device_size' of a handheld UT must have X > 0, Y > 0 and Z = 0.";
    REQUIRE_THROWS_WITH(dev("3GPP-UT", {0.0, 0.07}, {}), hh);
    REQUIRE_THROWS_WITH(dev("3GPP-UT", {0.15, 0.0}, {}), hh);
    REQUIRE_THROWS_WITH(dev("3GPP-UT", {0.15, 0.07, 0.01}, {}), hh);
    REQUIRE_THROWS_WITH(dev("3GPP-CPE", {0.01}, {}), "Input 'device_size' of a CPE must have X = 0.");
    REQUIRE_THROWS_WITH(dev("3GPP-CPE", {0.0, -0.1}, {}), "Input 'device_size' must be finite and >= 0.");
    REQUIRE_THROWS_WITH(dev("3GPP-CPE", {0.0, qd_inf}, {}), "Input 'device_size' must be finite and >= 0.");
    REQUIRE_THROWS_WITH(dev("3GPP-UT", {0.1, 0.1, 0.0, 0.0}, {}), "Input 'device_size' must have at most 3 entries.");
    REQUIRE_THROWS_WITH(dev("3GPP-UT", {}, {0}), "Input 'locations' must have labels from 1 to 8.");
    REQUIRE_THROWS_WITH(dev("3GPP-UT", {}, {9}), "Input 'locations' must have labels from 1 to 8.");
    REQUIRE_THROWS_WITH(dev("3GPP-CPE", {}, {10}), "Input 'locations' must have labels from 1 to 9.");
    REQUIRE_NOTHROW(dev("3GPP-CPE", {0.0, 0.0, 0.0}, {9, 9}));
    REQUIRE_THROWS_WITH(quadriga_lib::generate_antenna<double>("3GPP-UT", 30.0, NAN, {}, {2}), "Input 'panel' is not used by type '3GPP-UT'.");
    REQUIRE_THROWS_WITH(quadriga_lib::generate_antenna<double>("3GPP-CPE", 30.0, NAN, {}, {}, {0.5}), "Input 'spacing' is not used by type '3GPP-CPE'.");
    REQUIRE_THROWS_WITH(dev("3GPP", {0.1}, {}), "Input 'device_size' is not used by type '3GPP'.");
    REQUIRE_THROWS_WITH(dev("omni", {}, {1}), "Input 'locations' is not used by type 'omni'.");
    REQUIRE_THROWS_WITH(quadriga_lib::generate_antenna<double>("3GPP-UT", 30.0, NAN, {}, {}, {}, {4}), "Input 'pol' (polarization) values 4 to 6 are reserved; elements are combined through 'ports'.");
    const auto two = quadriga_lib::generate_antenna<double>("xpol", 30.0);
    REQUIRE_THROWS_WITH(quadriga_lib::generate_antenna<double>("3GPP-UT", 30.0, NAN, {}, {}, {}, {2}, {}, {}, {}, {}, 0, two), "Input 'pol' must be [1, 1] for a 'pattern' with more than one element.");
    REQUIRE(quadriga_lib::generate_antenna<double>("3GPP-UT", 30.0, NAN, {}, {}, {}, {}, {}, {}, {}, {}, 0, two).n_elements() == 16);
    REQUIRE_THROWS_WITH(quadriga_lib::generate_antenna<float>("3GPP-CPE", 30.0, NAN, {}, {}, {}, {}, {}, {}, {0.0, 1e300, 1e300}), "Input 'device_size' must be finite and >= 0.");
}

// TR 38.901 Table 7.6.14.2-2, typed from the TR: power loss in dB per grip (1 to 3), band (below 1 GHz, 1 to 8.4 GHz,
// 14.5 to 15.5 GHz) and location label 1 to 8; NaN: no value in the TR
static const double grip_loss_dB[3][3][8] = {
    {{qd_nan, qd_nan, qd_nan, 13.6, qd_nan, qd_nan, qd_nan, 2.4}, {0.7, 4.1, 3.3, 7.2, 10.8, 9.1, 0.7, 0.6}, {1.0, 2.4, 3.8, 3.6, 3.8, 2.4, 1.0, 1.0}},
    {{qd_nan, qd_nan, qd_nan, 5.8, qd_nan, qd_nan, qd_nan, 5.6}, {11.0, 1.1, 10.5, 5.6, 1.5, 1.4, 1.3, 6.2}, {3.8, 3.8, 3.8, 2.6, 1.0, 1.0, 1.0, 2.6}},
    {{qd_nan, qd_nan, qd_nan, 15.1, qd_nan, qd_nan, qd_nan, 4.9}, {3.7, 4.6, 4.3, 7.8, 11.7, 10.1, 2.9, 4.2}, {4.0, 3.7, 3.3, 3.3, 3.3, 3.7, 4.0, 4.0}}};

// Handheld UT on a 30 degree grid with a grip
template <typename dtype = double>
static quadriga_lib::arrayant<dtype> ut_grip(double fc, const arma::uvec &loc, arma::uword grip, const arma::uvec &pol = {},
                                             const quadriga_lib::arrayant<dtype> &pattern = quadriga_lib::arrayant<dtype>())
{
    return quadriga_lib::generate_antenna<dtype>("3GPP-UT", 30.0, fc, {}, {}, {}, pol, {}, {}, {}, loc, grip, pattern);
}

// Largest difference of the fields of 'g' from the fields of 'ref' times 10^(-L/20), with L the loss of the label of each
// element (P elements per label), relative to the peak field of 'ref'; geometry: largest difference of the positions,
// weights, grids and center frequency
template <typename dtype>
static double grip_error(const quadriga_lib::arrayant<dtype> &g, const quadriga_lib::arrayant<double> &ref, const arma::uvec &loc,
                         arma::uword grip, int band, double &geometry)
{
    geometry = qd_inf;
    const arma::uword P = ref.n_elements() / loc.n_elem;
    if (g.n_elements() != ref.n_elements() || arma::size(g.e_theta) != arma::size(ref.e_theta))
        return qd_inf;
    geometry = std::max({(double)arma::abs(arma::conv_to<arma::mat>::from(g.element_pos) - ref.element_pos).max(),
                         (double)arma::abs(arma::conv_to<arma::cx_mat>::from(g.port_weights) - ref.port_weights).max(),
                         (double)arma::abs(arma::conv_to<arma::vec>::from(g.azimuth_grid) - ref.azimuth_grid).max(),
                         (double)arma::abs(arma::conv_to<arma::vec>::from(g.elevation_grid) - ref.elevation_grid).max(),
                         std::abs((double)g.center_freq - (double)ref.center_freq) / (double)ref.center_freq});
    const double peak = std::max(arma::abs(ref.e_theta).max(), arma::abs(ref.e_phi).max());
    double d = 0.0;
    for (arma::uword e = 0; e < ref.n_elements(); ++e)
    {
        const double s = std::pow(10.0, -0.05 * grip_loss_dB[grip - 1][band][loc[e / P] - 1]);
        for (arma::uword k = 0; k < ref.e_theta.n_rows * ref.e_theta.n_cols; ++k)
            d = std::max({d, std::abs(cxd(g.e_theta.slice_memptr(e)[k]) - s * ref.e_theta.slice_memptr(e)[k]),
                          std::abs(cxd(g.e_phi.slice_memptr(e)[k]) - s * ref.e_phi.slice_memptr(e)[k])});
    }
    return d / peak;
}

TEST_CASE("generate_antenna 3GPP-UT - grip loss of TR 38.901 Table 7.6.14.2-2")
{
    const double fc[3] = {0.9e9, 7.0e9, 15.0e9};
    double geo = 0.0;

    SECTION("All table values, one and two polarizations; directivity and geometry are unchanged")
    {
        for (arma::uword grip = 1; grip <= 3; ++grip)
            for (int band = 0; band < 3; ++band)
                for (arma::uword P : {1, 2})
                {
                    const arma::uvec loc = band == 0 ? arma::uvec{4, 8} : arma::uvec{1, 2, 3, 4, 5, 6, 7, 8};
                    const auto ref = ut_grip(fc[band], loc, 0, {P}), g = ut_grip(fc[band], loc, grip, {P});
                    INFO("grip " << grip << ", band " << band << ", P = " << P);
                    CHECK(grip_error(g, ref, loc, grip, band, geo) < 1e-12);
                    CHECK(geo < 1e-12);
                    // Both field components carry the pattern, so a loss of one of them shows
                    CHECK(arma::abs(ref.e_theta).max() > 0.1);
                    CHECK(arma::abs(ref.e_phi).max() > 0.1);
                    CHECK(arma::abs(quadriga_lib::calc_directivity(g) - quadriga_lib::calc_directivity(ref)).max() < 1e-9);
                    CHECK(ref.name == "3gpp-ut");
                    CHECK(g.name == "3gpp-ut-grip" + std::to_string(grip)); // the grip in the name (self-blocking mode)
                }
    }
    SECTION("Reordered and repeated labels, slanted polarizations and a user pattern")
    {
        const arma::uvec loc = {5, 1, 7, 7, 3};
        CHECK(grip_error(ut_grip(7.0e9, loc, 2, {3}), ut_grip(7.0e9, loc, 0, {3}), loc, 2, 1, geo) < 1e-12);
        CHECK(geo < 1e-12);
        const auto beam = quadriga_lib::generate_antenna<double>("custom", 30.0, NAN, {60.0, 60.0});
        const arma::uvec loc2 = {6, 2, 6};
        CHECK(grip_error(ut_grip(15.0e9, loc2, 3, {}, beam), ut_grip(15.0e9, loc2, 0, {}, beam), loc2, 3, 2, geo) < 1e-12);
        CHECK(geo < 1e-12);
    }
    SECTION("Float, and grip 0 is no grip")
    {
        const arma::uvec all = {1, 2, 3, 4, 5, 6, 7, 8};
        CHECK(grip_error(ut_grip<float>(7.0e9, all, 1), ut_grip(7.0e9, all, 0), all, 1, 1, geo) < 1e-5);
        CHECK(geo < 1e-6);
        CHECK(max_diff(ut_grip(7.0e9, all, 0), quadriga_lib::generate_antenna<double>("3GPP-UT", 30.0, 7.0e9)) < 1e-12);
        CHECK(max_diff(quadriga_lib::generate_antenna<double>("3GPP", 30.0, 7.0e9, {}, {}, {}, {}, {}, {}, {}, {}, 0),
                       quadriga_lib::generate_antenna<double>("3GPP", 30.0, 7.0e9)) < 1e-12);
    }
    SECTION("Band limits and the default frequency")
    {
        const arma::uvec one = {1}, low = {4, 8};
        // 1 GHz is in the second band; 8.4, 14.5 and 15.5 GHz are included
        const double edge[4] = {1.0e9, 8.4e9, 14.5e9, 15.5e9};
        for (int i = 0; i < 4; ++i)
        {
            INFO("fc = " << edge[i]);
            CHECK(grip_error(ut_grip(edge[i], one, 1), ut_grip(edge[i], one, 0), one, 1, i < 2 ? 1 : 2, geo) < 1e-12);
        }
        const double below = std::nextafter(1.0e9, 0.0);
        CHECK(grip_error(ut_grip(below, low, 3), ut_grip(below, low, 0), low, 3, 0, geo) < 1e-12);
        for (const double f : {std::nextafter(8.4e9, qd_inf), std::nextafter(14.5e9, 0.0), std::nextafter(15.5e9, qd_inf)})
            CHECK_THROWS_WITH(ut_grip(f, one, 1), Catch::Matchers::StartsWith("Input 'grip' needs a band of TR 38.901 Table 7.6.14.2-2"));
        // The default frequency 299792458 Hz (also NaN) is below 1 GHz
        for (const double f : {qd_nan, 299792458.0})
            CHECK(grip_error(ut_grip(f, low, 2), ut_grip(f, low, 0), low, 2, 0, geo) < 1e-12);
        const auto dflt = quadriga_lib::generate_antenna<double>("3GPP-UT", 30.0, 299792458.0, {}, {}, {}, {}, {}, {}, {}, low, 1);
        CHECK(grip_error(dflt, ut_grip(299792458.0, low, 0), low, 1, 0, geo) < 1e-12);
    }
    SECTION("Errors")
    {
        const std::string low = "Input 'grip': below 1 GHz ('center_freq' is 299792450 Hz), TR 38.901 Table 7.6.14.2-2 has values only for 'locations' 4 and 8.";
        CHECK_THROWS_WITH(ut_grip(qd_nan, {}, 1), low);
        CHECK_THROWS_WITH(quadriga_lib::generate_antenna<double>("3GPP-UT", 30.0, NAN, {}, {}, {}, {}, {}, {}, {}, {}, 3), low);
        CHECK_THROWS_WITH(ut_grip(0.7e9, {4, 1}, 1), "Input 'grip': below 1 GHz ('center_freq' is 700e6 Hz), TR 38.901 Table 7.6.14.2-2 has values only for 'locations' 4 and 8.");
        CHECK_THROWS_WITH(ut_grip(10.0e9, {}, 2), "Input 'grip' needs a band of TR 38.901 Table 7.6.14.2-2 (below 1 GHz, 1 to 8.4 GHz or 14.5 to 15.5 GHz), but 'center_freq' is 10e9 Hz.");
        CHECK_THROWS_WITH(ut_grip(7.0e9, {}, 4), "Input 'grip' must be 0 (none), 1 (one hand), 2 (dual hand) or 3 (head and one hand).");
        for (const char *type : {"3GPP", "3GPP-CPE", "3gpp-cpe", "omni", "custom"})
        {
            INFO(type);
            CHECK_THROWS_WITH(quadriga_lib::generate_antenna<double>(type, 30.0, 7.0e9, {}, {}, {}, {}, {}, {}, {}, {}, 1),
                              std::string("Input 'grip' is not used by type '") + type + "'.");
        }
        CHECK_NOTHROW(ut_grip(7.0e9, {}, 3));
        CHECK_NOTHROW(quadriga_lib::generate_antenna<double>("3gpp-ut", 30.0, 15.0e9, {}, {}, {}, {}, {}, {}, {}, {}, 3));
        CHECK_NOTHROW(quadriga_lib::generate_antenna<double>("3GPP-CPE", 30.0, 20.0e9, {}, {}, {}, {}, {}, {}, {}, {}, 0));
    }
}
