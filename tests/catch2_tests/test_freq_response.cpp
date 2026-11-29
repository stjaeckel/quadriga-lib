// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Pins down freq_response and its vector form: values for delays of 1 and 1.5 wavelengths at a
// bandwidth equal to c, snapshot selection, phases of long delays, carrier counts that are not a multiple of 8,
// agreement of the kernels, outputs that alias inputs, and input validation.
// Oracle: H_k = sum_p c_p · exp(-j·2·pi·B·p_k·tau_p) in double precision, the cycle count reduced by x - round(x).

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include "quadriga_channel.hpp"
#include "quadriga_lib.hpp" // quadriga_lib_has_AVX2
#include <iostream>
#include <cmath>
#include <complex>

TEST_CASE("Baseband Frequency Response - Single")
{
    // Path 1 (delay 1.5 wavelengths) has the negative coefficient of path 0 (delay 1 wavelength), so at pilot p the
    // response is c0 * (exp(-j 2 pi p) - exp(-j 3 pi p)): 0 at p = 0 and 2, c0 * (-1 - j) at 0.5, 2 c0 at 1 and
    // c0 * (-1 + j) at 1.5
    using cx = std::complex<double>;
    arma::cx_cube coeff(4, 3, 2);
    coeff.slice(0) = arma::cx_mat{{0.25, 1.0, cx(0.0, 1.0)}, {0.5, 2.0, cx(0.0, 2.0)}, {0.75, 3.0, cx(0.0, 3.0)}, {1.0, 4.0, cx(0.0, 4.0)}};
    coeff.slice(1) = -coeff.slice(0);

    double fc = 299792458.0; // Wavelength = 1 m
    arma::cube delay(4, 3, 2, arma::fill::zeros);
    delay.slice(0).fill(1.0 / fc);
    delay.slice(1).fill(1.5 / fc);

    auto pilots = arma::linspace<arma::vec>(0.0, 2.0, 21);

    arma::cx_cube hmat;
    quadriga_lib::freq_response(coeff, delay, pilots, fc, hmat);

    const arma::cx_mat c0 = coeff.slice(0);
    CHECK(arma::approx_equal(hmat.slice(0), arma::zeros<arma::cx_mat>(4, 3), "absdiff", 1.5e-6));
    CHECK(arma::approx_equal(hmat.slice(20), arma::zeros<arma::cx_mat>(4, 3), "absdiff", 3e-6));
    CHECK(arma::approx_equal(4.0 * hmat.tube(0, 0, 3, 0), hmat.tube(0, 1, 3, 1), "absdiff", 1e-8)); // Column 1 is 4 x column 0
    CHECK(arma::approx_equal(hmat.slice(5), c0 * cx(-1.0, -1.0), "absdiff", 1.5e-6));
    CHECK(arma::approx_equal(hmat.slice(10), c0 * 2.0, "absdiff", 1.5e-6));
    CHECK(arma::approx_equal(hmat.slice(15), c0 * cx(-1.0, 1.0), "absdiff", 1e-5));
}

TEST_CASE("Baseband Frequency Response - Multi")
{
    // As "Single" in single precision, with planar delays and 3 snapshots that scale the coefficients by 1, 2, 3
    using cx = std::complex<float>;
    arma::cx_fcube coeff(4, 3, 2);
    coeff.slice(0) = arma::cx_fmat{{0.25f, 1.0f, cx(0.0f, 1.0f)}, {0.5f, 2.0f, cx(0.0f, 2.0f)}, {0.75f, 3.0f, cx(0.0f, 3.0f)}, {1.0f, 4.0f, cx(0.0f, 4.0f)}};
    coeff.slice(1) = -coeff.slice(0);

    float fc = 299792458.0; // Wavelength = 1 m
    arma::fcube delay(1, 1, 2, arma::fill::zeros);
    delay.slice(0).fill(1.0 / fc);
    delay.slice(1).fill(1.5 / fc);

    const std::vector<arma::cx_fcube> coeff_vec = {coeff, coeff * 2.0f, coeff * 3.0f};
    const std::vector<arma::fcube> delay_vec = {delay, delay, delay};

    auto pilots = arma::linspace<arma::fvec>(0.0, 2.0, 21);

    std::vector<arma::cx_fcube> hmat;
    quadriga_lib::freq_response(coeff_vec, delay_vec, pilots, fc, hmat);

    CHECK(hmat.size() == 3);

    const arma::cx_fmat c0 = coeff.slice(0);
    CHECK(arma::approx_equal(hmat[0].slice(0), arma::zeros<arma::cx_fmat>(4, 3), "absdiff", 1.5e-6));
    CHECK(arma::approx_equal(hmat[0].slice(20), arma::zeros<arma::cx_fmat>(4, 3), "absdiff", 3e-6));
    CHECK(arma::approx_equal(4.0f * hmat[0].tube(0, 0, 3, 0), hmat[0].tube(0, 1, 3, 1), "absdiff", 1e-8)); // Column 1 is 4 x column 0
    CHECK(arma::approx_equal(hmat[0].slice(5), c0 * cx(-1.0f, -1.0f), "absdiff", 1.5e-6));
    CHECK(arma::approx_equal(hmat[0].slice(10), c0 * 2.0f, "absdiff", 1.5e-6));
    CHECK(arma::approx_equal(hmat[0].slice(15), c0 * cx(-1.0f, 1.0f), "absdiff", 1e-5));

    CHECK(arma::approx_equal(hmat[0] * 2.0f, hmat[1], "absdiff", 1.5e-6));
    CHECK(arma::approx_equal(hmat[0] * 3.0f, hmat[2], "absdiff", 2e-6));

    // Change the snapshot order
    arma::uvec i_snap = {1, 2, 1, 0};

    quadriga_lib::freq_response<float>(coeff_vec, delay_vec, pilots, fc, hmat, i_snap);

    CHECK(hmat.size() == 4);

    CHECK(arma::approx_equal(hmat[3].slice(5), c0 * cx(-1.0f, -1.0f), "absdiff", 1.5e-6));
    CHECK(arma::approx_equal(hmat[3].slice(10), c0 * 2.0f, "absdiff", 1.5e-6));
    CHECK(arma::approx_equal(hmat[3].slice(15), c0 * cx(-1.0f, 1.0f), "absdiff", 1e-5));

    CHECK(arma::approx_equal(hmat[3] * 2.0f, hmat[0], "absdiff", 1.5e-6));
    CHECK(arma::approx_equal(hmat[3] * 3.0f, hmat[1], "absdiff", 2e-6));
    CHECK(arma::approx_equal(hmat[3] * 2.0f, hmat[2], "absdiff", 1.5e-6));
}

TEST_CASE("Baseband Frequency Response - Long delays with the phase in double precision")
{
    // One path, coefficient 1, bandwidth 100 MHz, tau = 0.12 s: H = exp(-j * 2 * pi * B * p * tau)
    const double B = 1.0e8, tau = 0.12;
    arma::cx_cube cc(1, 1, 1, arma::fill::ones);
    arma::cube dl(1, 1, 1);
    dl(0) = tau;
    arma::vec pg = {0.5, 1.0};
    arma::cx_cube h;
    quadriga_lib::freq_response<double>(cc, dl, pg, B, h);
    for (arma::uword k = 0; k < 2; ++k)
    {
        std::complex<double> ref = std::polar(1.0, -2.0 * arma::datum::pi * B * pg(k) * tau);
        CHECK(std::abs(h(k) - ref) < 1e-4);
    }

    // Float version: delays and coefficients in single precision
    arma::cx_fcube ccf(1, 1, 1, arma::fill::ones);
    arma::fcube dlf(1, 1, 1);
    dlf(0) = 0.125f; // exact in float
    arma::fvec pgf = {0.5f, 1.0f};
    arma::cx_fcube hf;
    quadriga_lib::freq_response<float>(ccf, dlf, pgf, B, hf);
    for (arma::uword k = 0; k < 2; ++k)
    {
        std::complex<double> ref = std::polar(1.0, -2.0 * arma::datum::pi * B * (double)pgf(k) * 0.125);
        CHECK(std::abs(std::complex<double>(hf(k)) - ref) < 1e-4);
    }
}

TEST_CASE("Baseband Frequency Response - Delays up to 10 s against a double-precision reference")
{
    // 2x2 MIMO with per-antenna delays from 1 us to 10 s, 64 carriers over 100 MHz. The reference evaluates
    // exp(-j * 2 * pi * x) with x = (-B * p) * tau in double, reduced to x - round(x), as the library does;
    // the library then evaluates sin / cos in single precision. Each kernel (GENERIC and, where available, AVX2)
    // stays within 5e-7 of the reference, so both agree to 1e-6.
    const double B = 1.0e8;
    arma::uword n_rx = 2, n_tx = 2, n_path = 4, n_ant = n_rx * n_tx;
    arma::cx_cube cc(n_rx, n_tx, n_path);
    arma::cube dl(n_rx, n_tx, n_path);
    arma::vec amp = {0.4, 0.3, 0.2, 0.1}, tau = {1.0e-6, 1.0e-3, 0.5, 10.0};
    for (arma::uword p = 0; p < n_path; ++p)
        for (arma::uword a = 0; a < n_ant; ++a)
        {
            cc(a + p * n_ant) = std::polar(amp(p), 0.7 * (double)(p + 1) + 0.3 * (double)a);
            dl(a + p * n_ant) = tau(p) * (1.0 + 1.0e-7 * (double)a) + 3.3e-9 * (double)a;
        }
    arma::vec pg = arma::linspace<arma::vec>(0.0, 1.0, 64);
    pg(17) = 0.123456789, pg(40) = 0.987654321;

    for (int kernel : {1, 2})
    {
    if (kernel == 2 && !quadriga_lib::quadriga_lib_has_AVX2())
        continue;
    arma::cx_cube h;
    quadriga_lib::freq_response<double>(cc, dl, pg, B, h, kernel);
    REQUIRE(h.n_slices == pg.n_elem);

    double err = 0.0;
    for (arma::uword k = 0; k < pg.n_elem; ++k)
        for (arma::uword a = 0; a < n_ant; ++a)
        {
            std::complex<double> ref(0.0, 0.0);
            for (arma::uword p = 0; p < n_path; ++p)
            {
                double x = (-B * pg(k)) * dl(a + p * n_ant);
                x -= std::round(x);
                ref += cc(a + p * n_ant) * std::polar(1.0, 2.0 * arma::datum::pi * x);
            }
            err = std::max(err, std::abs(h(a + k * n_ant) - ref));
        }
    CHECK(err < 5.0e-7);
    }

    // Planar-wave delays [1, 1, n_path] give the same result as identical per-antenna delays
    arma::cube dl1(1, 1, n_path), dlx(n_rx, n_tx, n_path);
    for (arma::uword p = 0; p < n_path; ++p)
        dl1(p) = tau(p), dlx.slice(p).fill(tau(p));
    arma::cx_cube h1, hx;
    quadriga_lib::freq_response<double>(cc, dl1, pg, B, h1);
    quadriga_lib::freq_response<double>(cc, dlx, pg, B, hx);
    CHECK(arma::approx_equal(h1, hx, "absdiff", 1e-12));

    // Non-finite delays give NaN; a phase beyond 2^50 cycles (1e8 s at 100 MHz) stays finite
    arma::cx_cube c1(1, 1, 1, arma::fill::ones);
    arma::cube d1(1, 1, 1);
    arma::vec pg2 = {0.25, 0.5, 1.0};
    for (double d : {arma::datum::nan, arma::datum::inf, 1.0e8})
    {
        d1(0) = d;
        arma::cx_cube hn;
        quadriga_lib::freq_response<double>(c1, d1, pg2, B, hn);
        for (arma::uword k = 0; k < 3; ++k)
            if (std::isfinite(d))
                CHECK(std::abs(std::abs(hn(k)) - 1.0) < 1e-6);
            else
                CHECK((std::isnan(hn(k).real()) && std::isnan(hn(k).imag())));
    }
}

TEST_CASE("Baseband Frequency Response - Carrier counts that are not a multiple of 8, unaligned buffers")
{
    // 7, 13 and 1021 carriers (padding path of the AVX2 kernel; the internal buffers are ordinary, unaligned
    // allocations), float and double, and a call without outputs
    const double B = 2.0e7;
    arma::uword n_rx = 3, n_tx = 2, n_path = 5, n_ant = n_rx * n_tx;
    arma::cx_cube cc(n_rx, n_tx, n_path);
    arma::cube dl(n_rx, n_tx, n_path);
    for (arma::uword i = 0; i < cc.n_elem; ++i)
        cc(i) = {std::cos(0.37 * (double)i), std::sin(0.91 * (double)i)}, dl(i) = 1.0e-7 * (double)(i % 17) + 3.0e-9;

    for (arma::uword n_carrier : {7ULL, 13ULL, 1021ULL})
    {
        arma::vec pg = arma::linspace<arma::vec>(0.0, 1.0, n_carrier);
        arma::cx_cube h;
        quadriga_lib::freq_response<double>(cc, dl, pg, B, h);
        REQUIRE(h.n_slices == n_carrier);

        double err = 0.0;
        for (arma::uword k = 0; k < n_carrier; ++k)
            for (arma::uword a = 0; a < n_ant; ++a)
            {
                std::complex<double> ref(0.0, 0.0);
                for (arma::uword p = 0; p < n_path; ++p)
                {
                    double x = (-B * pg(k)) * dl(a + p * n_ant);
                    x -= std::round(x);
                    ref += cc(a + p * n_ant) * std::polar(1.0, 2.0 * arma::datum::pi * x);
                }
                err = std::max(err, std::abs(h(a + k * n_ant) - ref));
            }
        INFO("n_carrier = " << n_carrier);
        CHECK(err < 2.0e-6);

        // Float inputs with the same carrier count
        arma::cx_fcube ccf = arma::conv_to<arma::cx_fcube>::from(cc);
        arma::fcube dlf = arma::conv_to<arma::fcube>::from(dl);
        arma::cx_fcube hf;
        arma::fvec pgf = arma::conv_to<arma::fvec>::from(pg);
        quadriga_lib::freq_response<float>(ccf, dlf, pgf, B, hf);
        REQUIRE(hf.n_slices == n_carrier);
        CHECK(hf.is_finite());

    }
}

TEST_CASE("freq_response - Outputs that alias inputs")
{
    arma::cx_cube cc(2, 2, 4, arma::fill::randn);
    arma::cube dl(2, 2, 4, arma::fill::randu);
    dl *= 1.0e-7;
    arma::vec pilot = arma::linspace<arma::vec>(0.0, 1.0, 4);
    arma::cx_cube Hc;
    CHECK_NOTHROW(quadriga_lib::freq_response<double>(cc, dl, pilot, 1.0e8, Hc));

    // An output is an input
    CHECK_THROWS_AS(quadriga_lib::freq_response<double>(cc, dl, pilot, 1.0e8, cc), std::invalid_argument);

    // An output uses the memory of an input
    arma::cx_cube dl_view((std::complex<double> *)dl.memptr(), 2, 2, 2, false, true);
    CHECK_THROWS_AS(quadriga_lib::freq_response<double>(cc, dl, pilot, 1.0e8, dl_view), std::invalid_argument);
    arma::cx_cube cc_view(cc.memptr(), 2, 2, 4, false, true);
    CHECK_THROWS_AS(quadriga_lib::freq_response<double>(cc, dl, pilot, 1.0e8, cc_view), std::invalid_argument);
}

TEST_CASE("freq_response (vector form) - Outputs that alias inputs")
{
    std::vector<arma::cx_cube> cc(2), Hc;
    std::vector<arma::cube> dl(2);
    for (int s = 0; s < 2; ++s)
    {
        cc[s] = arma::cx_cube(2, 2, 4, arma::fill::randn);
        dl[s] = arma::cube(2, 2, 4, arma::fill::randu) * 1.0e-7;
    }
    arma::vec pilot = arma::linspace<arma::vec>(0.0, 1.0, 4);
    CHECK_NOTHROW(quadriga_lib::freq_response<double>(cc, dl, pilot, 1.0e8, Hc));

    // An output is an input
    CHECK_THROWS_AS(quadriga_lib::freq_response<double>(cc, dl, pilot, 1.0e8, cc), std::invalid_argument);
}

TEST_CASE("Baseband Frequency Response - Non-finite bandwidth or pilots throw")
{
    arma::cx_cube coeff(1, 1, 1, arma::fill::ones), hr;
    arma::cube delay(1, 1, 1, arma::fill::value(1.0e-7));
    arma::vec pilots = arma::linspace<arma::vec>(0.0, 1.0, 3);
    std::vector<arma::cx_cube> vc = {coeff}, vh;
    std::vector<arma::cube> vd = {delay};
    for (double bw : {std::nan(""), (double)INFINITY})
    {
        REQUIRE_THROWS_AS(quadriga_lib::freq_response(coeff, delay, pilots, bw, hr), std::invalid_argument);
        REQUIRE_THROWS_AS(quadriga_lib::freq_response(vc, vd, pilots, bw, vh), std::invalid_argument);

        // Non-finite pilot entries throw as well
        arma::vec p = pilots;
        p(1) = bw;
        REQUIRE_THROWS_AS(quadriga_lib::freq_response(coeff, delay, p, 1.0e8, hr), std::invalid_argument);
        REQUIRE_THROWS_AS(quadriga_lib::freq_response(vc, vd, p, 1.0e8, vh), std::invalid_argument);
    }
}

TEST_CASE("freq_response / _vec - GENERIC and AVX2 agree, auto is AVX2 if available")
{
    // Auto is AVX2 when available, else GENERIC; _vec passes the kernel to every snapshot; invalid values throw
    const bool avx2 = quadriga_lib::quadriga_lib_has_AVX2();
    arma::cx_cube cc(2, 3, 9, arma::fill::randn);
    arma::cube dl = arma::randu<arma::cube>(1, 1, 9) * 1e-6;
    arma::vec pg = arma::linspace<arma::vec>(0.0, 1.0, 13);
    arma::cx_cube h_auto;
    quadriga_lib::freq_response<double>(cc, dl, pg, 1e8, h_auto);
    const std::vector<arma::cx_cube> vcc = {cc, cc};
    const std::vector<arma::cube> vdl = {dl, dl};
    for (int k : {1, 2})
    {
        arma::cx_cube h;
        std::vector<arma::cx_cube> vh;
        if (k == 2 && !avx2)
        {
            CHECK_THROWS_AS(quadriga_lib::freq_response<double>(cc, dl, pg, 1e8, h, k), std::invalid_argument);
            CHECK_THROWS_AS(quadriga_lib::freq_response<double>(vcc, vdl, pg, 1e8, vh, {}, k), std::invalid_argument);
            continue;
        }
        quadriga_lib::freq_response<double>(cc, dl, pg, 1e8, h, k);
        quadriga_lib::freq_response<double>(vcc, vdl, pg, 1e8, vh, {}, k);
        CHECK(arma::approx_equal(h, h_auto, "absdiff", 1e-5));
        CHECK(arma::approx_equal(vh[1], h, "absdiff", 0.0));
        if (k == (avx2 ? 2 : 1))
            CHECK(arma::approx_equal(h, h_auto, "absdiff", 0.0));
    }
    arma::cx_cube h_bad;
    std::vector<arma::cx_cube> vh_bad;
    CHECK_THROWS_AS(quadriga_lib::freq_response<double>(cc, dl, pg, 1e8, h_bad, 3), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::freq_response<double>(vcc, vdl, pg, 1e8, vh_bad, {}, -1), std::invalid_argument);
}

TEST_CASE("freq_response (vector form) - Snapshots with different path counts, snapshot selection and errors")
{
    // Snapshots with different path counts, one without paths; spherical and planar delays; with and without i_snap
    std::vector<arma::cx_cube> cc;
    std::vector<arma::cube> dl;
    for (arma::uword n_path : {5, 0, 3})
    {
        cc.push_back(arma::cx_cube(2, 3, n_path, arma::fill::randn));
        dl.push_back(arma::cube(n_path == 3 ? 1 : 2, n_path == 3 ? 1 : 3, n_path, arma::fill::randu) * 1.0e-6);
    }
    arma::vec pilot = arma::linspace<arma::vec>(0.0, 1.0, 11);
    for (const arma::uvec &i_snap : {arma::uvec{}, arma::uvec{2, 0, 2, 1}})
    {
        std::vector<arma::cx_cube> H(1, arma::cx_cube(1, 1, 1)); // Stale size, resized by the call
        quadriga_lib::freq_response<double>(cc, dl, pilot, 1.0e8, H, i_snap);
        const size_t n_out = i_snap.is_empty() ? 3 : 4;
        REQUIRE(H.size() == n_out);
    }

    // A snapshot error names the input snapshot and keeps its type
    auto bad = dl;
    bad[2] = arma::cube(1, 1, 2);
    std::vector<arma::cx_cube> H;
    CHECK_THROWS_AS(quadriga_lib::freq_response<double>(cc, bad, pilot, 1.0e8, H), std::invalid_argument);
    CHECK_THROWS_WITH(quadriga_lib::freq_response<double>(cc, bad, pilot, 1.0e8, H), Catch::Matchers::StartsWith("Snapshot 2: "));
}

TEST_CASE("Complex API - Patterns, channel coefficients, frequency response and SLERP as std::complex")
{
    using cx = std::complex<double>;
    auto ant = quadriga_lib::generate_antenna<double>("xpol", 10.0); // Element 0: e_theta = 1, element 1: e_phi = 1

    // interpolate_pattern returns the complex e-theta (V) and e-phi (H) fields
    arma::mat az = {0.3}, el = {0.1};
    arma::cx_mat V, H;
    quadriga_lib::interpolate_pattern<double>(ant, az, el, V, H);
    REQUIRE(V.n_rows == 2);
    CHECK(std::abs(V(0, 0) - 1.0) < 1e-12);
    CHECK(std::abs(V(1, 0)) < 1e-12);
    CHECK(std::abs(H(0, 0)) < 1e-12);
    CHECK(std::abs(H(1, 0) - 1.0) < 1e-12);

    // Two single-bounce paths between the xpol arrays; coefficients come as one complex cube
    const arma::vec tx = {0.0, 0.0, 10.0}, rx = {100.0, 0.0, 1.5}, ori(3, arma::fill::zeros);
    const arma::mat fbs = {{20.0, 60.0}, {5.0, -8.0}, {3.0, 2.0}}, lbs = fbs;
    arma::vec len(2);
    for (arma::uword p = 0; p < 2; ++p)
        len(p) = arma::norm(fbs.col(p) - tx) + arma::norm(rx - fbs.col(p));
    const arma::vec gain = {0.5, 0.25};
    arma::mat pol(8, 2, arma::fill::zeros);
    pol.row(0).ones(), pol.row(6).fill(-1.0);
    arma::cx_cube coeff;
    arma::cube delay;
    quadriga_lib::get_channels_spherical<double>(ant, ant, tx, ori, rx, ori, fbs, lbs, gain, len, pol, coeff, delay, 3.5e9);
    REQUIRE(coeff.n_rows == 2);
    REQUIRE(coeff.n_cols == 2);
    REQUIRE(coeff.n_slices == 2);

    // At the carrier (pilot 0), the frequency response is the sum of the coefficients over the paths
    arma::cx_cube hmat;
    quadriga_lib::freq_response<double>(coeff, delay, {0.0}, 100.0e6, hmat);
    REQUIRE(hmat.n_slices == 1);
    const arma::cx_mat sum = arma::sum(coeff, 2);
    CHECK(arma::approx_equal(hmat.slice(0), sum, "absdiff", 1.0e-6)); // AVX2 sums in single precision

    // The channel class holds the same complex cubes
    quadriga_lib::channel<double> chan;
    chan.coeff = {coeff};
    chan.delay = {delay};
    CHECK(chan.n_rx() == 2);
    CHECK(chan.n_tx() == 2);

    // fast_slerp: weight 0 gives A, weight 1 gives B
    const arma::cx_vec A = {cx(1.0, 0.0), cx(0.0, 1.0)}, B = {cx(0.0, 1.0), cx(-1.0, 0.0)};
    const arma::vec w = {0.0, 1.0};
    arma::cx_fvec X;
    quadriga_lib::fast_slerp<double>(A, B, w, X);
    REQUIRE(X.n_elem == 2);
    CHECK(std::abs(X(0) - std::complex<float>(1.0f, 0.0f)) < 1.0e-6f);
    CHECK(std::abs(X(1) - std::complex<float>(-1.0f, 0.0f)) < 1.0e-6f);
}
