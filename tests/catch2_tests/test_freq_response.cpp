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
#include "qd_test_complex.hpp"
#include <iostream>
#include <cmath>
#include <complex>

TEST_CASE("Baseband Frequency Response - Single")
{
    arma::cube coeff_re(4, 3, 2, arma::fill::zeros), coeff_im(4, 3, 2, arma::fill::zeros);
    coeff_re(arma::span::all, arma::span(0), arma::span(0)) = arma::linspace<arma::vec>(0.25, 1.0, 4);
    coeff_re(arma::span::all, arma::span(1), arma::span(0)) = arma::linspace<arma::vec>(1.0, 4.0, 4);
    coeff_im(arma::span::all, arma::span(2), arma::span(0)) = arma::linspace<arma::vec>(1.0, 4.0, 4);
    coeff_re.slice(1) = -coeff_re.slice(0);
    coeff_im.slice(1) = -coeff_im.slice(0);

    double fc = 299792458.0; // Wavelength = 1 m
    arma::cube delay(4, 3, 2, arma::fill::zeros);
    delay.slice(0).fill(1.0 / fc);
    delay.slice(1).fill(1.5 / fc);

    auto pilots = arma::linspace<arma::vec>(0.0, 2.0, 21);

    arma::cube hmat_re, hmat_im;
    arma::cx_cube cx_hmat_re;
    quadriga_lib::freq_response(qd_cx(coeff_re, coeff_im), delay, pilots, fc, cx_hmat_re);
    hmat_re = qd_re(cx_hmat_re);
    hmat_im = qd_im(cx_hmat_re);

    auto T = arma::mat(4, 3);

    CHECK(arma::approx_equal(hmat_im.slice(0), T, "absdiff", 1.5e-6));
    CHECK(arma::approx_equal(hmat_im.slice(20), T, "absdiff", 3e-6));

    CHECK(arma::approx_equal(hmat_re.slice(0), T, "absdiff", 1.5e-6));
    CHECK(arma::approx_equal(hmat_re.slice(20), T, "absdiff", 3e-6));

    for (arma::uword i = 0; i < 21; ++i)
    {
        arma::cube A = hmat_re.subcube(0, 0, i, 3, 0, i) * 4.0;
        arma::cube B = hmat_re.subcube(0, 1, i, 3, 1, i);
        CHECK(arma::approx_equal(A, B, "absdiff", 1e-8));

        A = hmat_im.subcube(0, 0, i, 3, 0, i) * 4.0;
        B = hmat_im.subcube(0, 1, i, 3, 1, i);
        CHECK(arma::approx_equal(A, B, "absdiff", 1e-8));
    }

    T = {{-0.25, -1, 1}, {-0.5, -2, 2}, {-0.75, -3, 3}, {-1, -4, 4}};
    CHECK(arma::approx_equal(hmat_re.slice(5), T, "absdiff", 1.5e-6));

    T = {{0.5, 2, 0}, {1, 4, 0}, {1.5, 6, 0}, {2, 8, 0}};
    CHECK(arma::approx_equal(hmat_re.slice(10), T, "absdiff", 1.5e-6));

    T = {{-0.25, -1, -1}, {-0.5, -2, -2}, {-0.75, -3, -3}, {-1, -4, -4}};
    CHECK(arma::approx_equal(hmat_re.slice(15), T, "absdiff", 5e-6));
    CHECK(arma::approx_equal(hmat_im.slice(5), T, "absdiff", 1.5e-6));

    T = {{0.25, 1, -1}, {0.5, 2, -2}, {0.75, 3, -3}, {1, 4, -4}};
    CHECK(arma::approx_equal(hmat_im.slice(15), T, "absdiff", 1e-5));

    T = {{0, 0, 2}, {0, 0, 4}, {0, 0, 6}, {0, 0, 8}};
    CHECK(arma::approx_equal(hmat_im.slice(10), T, "absdiff", 1.5e-6));
}

TEST_CASE("Baseband Frequency Response - Multi")
{

    arma::fcube coeff_re(4, 3, 2, arma::fill::zeros), coeff_im(4, 3, 2, arma::fill::zeros);
    coeff_re(arma::span::all, arma::span(0), arma::span(0)) = arma::linspace<arma::fvec>(0.25, 1.0, 4);
    coeff_re(arma::span::all, arma::span(1), arma::span(0)) = arma::linspace<arma::fvec>(1.0, 4.0, 4);
    coeff_im(arma::span::all, arma::span(2), arma::span(0)) = arma::linspace<arma::fvec>(1.0, 4.0, 4);
    coeff_re.slice(1) = -coeff_re.slice(0);
    coeff_im.slice(1) = -coeff_im.slice(0);

    float fc = 299792458.0; // Wavelength = 1 m
    arma::fcube delay(1, 1, 2, arma::fill::zeros);
    delay.slice(0).fill(1.0 / fc);
    delay.slice(1).fill(1.5 / fc);

    std::vector<arma::fcube> coeff_re_vec;
    coeff_re_vec.push_back(coeff_re);
    coeff_re_vec.push_back(coeff_re * 2.0f);
    coeff_re_vec.push_back(coeff_re * 3.0f);

    std::vector<arma::fcube> coeff_im_vec;
    coeff_im_vec.push_back(coeff_im);
    coeff_im_vec.push_back(coeff_im * 2.0f);
    coeff_im_vec.push_back(coeff_im * 3.0f);

    std::vector<arma::fcube> delay_vec;
    delay_vec.push_back(delay);
    delay_vec.push_back(delay);
    delay_vec.push_back(delay);

    auto pilots = arma::linspace<arma::fvec>(0.0, 2.0, 21);

    std::vector<arma::fcube> hmat_re, hmat_im;
    std::vector<arma::cx_fcube> cx_hmat_re;
    quadriga_lib::freq_response(qd_cx(coeff_re_vec, coeff_im_vec), delay_vec, pilots, fc, cx_hmat_re);
    hmat_re = qd_re(cx_hmat_re);
    hmat_im = qd_im(cx_hmat_re);

    CHECK(hmat_re.size() == 3);
    CHECK(hmat_im.size() == 3);

    auto T = arma::fmat(4, 3);

    CHECK(arma::approx_equal(hmat_im[0].slice(0), T, "absdiff", 1.5e-6));
    CHECK(arma::approx_equal(hmat_im[0].slice(20), T, "absdiff", 3e-6));

    CHECK(arma::approx_equal(hmat_re[0].slice(0), T, "absdiff", 1.5e-6));
    CHECK(arma::approx_equal(hmat_re[0].slice(20), T, "absdiff", 3e-6));

    for (arma::uword i = 0; i < 21; ++i)
    {
        arma::fcube A = hmat_re[0].subcube(0, 0, i, 3, 0, i) * 4.0;
        arma::fcube B = hmat_re[0].subcube(0, 1, i, 3, 1, i);
        CHECK(arma::approx_equal(A, B, "absdiff", 1e-8));

        A = hmat_im[0].subcube(0, 0, i, 3, 0, i) * 4.0;
        B = hmat_im[0].subcube(0, 1, i, 3, 1, i);
        CHECK(arma::approx_equal(A, B, "absdiff", 1e-8));
    }

    T = {{-0.25, -1, 1}, {-0.5, -2, 2}, {-0.75, -3, 3}, {-1, -4, 4}};
    CHECK(arma::approx_equal(hmat_re[0].slice(5), T, "absdiff", 1.5e-6));

    T = {{0.5, 2, 0}, {1, 4, 0}, {1.5, 6, 0}, {2, 8, 0}};
    CHECK(arma::approx_equal(hmat_re[0].slice(10), T, "absdiff", 1.5e-6));

    T = {{-0.25, -1, -1}, {-0.5, -2, -2}, {-0.75, -3, -3}, {-1, -4, -4}};
    CHECK(arma::approx_equal(hmat_re[0].slice(15), T, "absdiff", 5e-6));
    CHECK(arma::approx_equal(hmat_im[0].slice(5), T, "absdiff", 1.5e-6));

    T = {{0.25, 1, -1}, {0.5, 2, -2}, {0.75, 3, -3}, {1, 4, -4}};
    CHECK(arma::approx_equal(hmat_im[0].slice(15), T, "absdiff", 1e-5));

    T = {{0, 0, 2}, {0, 0, 4}, {0, 0, 6}, {0, 0, 8}};
    CHECK(arma::approx_equal(hmat_im[0].slice(10), T, "absdiff", 1.5e-6));

    CHECK(arma::approx_equal(hmat_re[0] * 2.0, hmat_re[1], "absdiff", 1.5e-6));
    CHECK(arma::approx_equal(hmat_im[0] * 2.0, hmat_im[1], "absdiff", 1.5e-6));
    CHECK(arma::approx_equal(hmat_re[0] * 3.0, hmat_re[2], "absdiff", 2e-6));
    CHECK(arma::approx_equal(hmat_im[0] * 3.0, hmat_im[2], "absdiff", 2e-6));

    // Change the snapshot order
    arma::uvec i_snap = {1, 2, 1, 0};

    quadriga_lib::freq_response<float>(qd_cx(coeff_re_vec, coeff_im_vec), delay_vec, pilots, fc, cx_hmat_re, i_snap);
    hmat_re = qd_re(cx_hmat_re);
    hmat_im = qd_im(cx_hmat_re);

    CHECK(hmat_re.size() == 4);
    CHECK(hmat_im.size() == 4);

    T = {{-0.25, -1, 1}, {-0.5, -2, 2}, {-0.75, -3, 3}, {-1, -4, 4}};
    CHECK(arma::approx_equal(hmat_re[3].slice(5), T, "absdiff", 1.5e-6));

    T = {{0.5, 2, 0}, {1, 4, 0}, {1.5, 6, 0}, {2, 8, 0}};
    CHECK(arma::approx_equal(hmat_re[3].slice(10), T, "absdiff", 1.5e-6));

    T = {{-0.25, -1, -1}, {-0.5, -2, -2}, {-0.75, -3, -3}, {-1, -4, -4}};
    CHECK(arma::approx_equal(hmat_re[3].slice(15), T, "absdiff", 5e-6));
    CHECK(arma::approx_equal(hmat_im[3].slice(5), T, "absdiff", 1.5e-6));

    T = {{0.25, 1, -1}, {0.5, 2, -2}, {0.75, 3, -3}, {1, 4, -4}};
    CHECK(arma::approx_equal(hmat_im[3].slice(15), T, "absdiff", 1e-5));

    T = {{0, 0, 2}, {0, 0, 4}, {0, 0, 6}, {0, 0, 8}};
    CHECK(arma::approx_equal(hmat_im[3].slice(10), T, "absdiff", 1.5e-6));

    CHECK(arma::approx_equal(hmat_re[3] * 2.0, hmat_re[0], "absdiff", 1.5e-6));
    CHECK(arma::approx_equal(hmat_im[3] * 2.0, hmat_im[0], "absdiff", 1.5e-6));
    CHECK(arma::approx_equal(hmat_re[3] * 3.0, hmat_re[1], "absdiff", 2e-6));
    CHECK(arma::approx_equal(hmat_im[3] * 3.0, hmat_im[1], "absdiff", 2e-6));
    CHECK(arma::approx_equal(hmat_re[3] * 2.0, hmat_re[2], "absdiff", 1.5e-6));
    CHECK(arma::approx_equal(hmat_im[3] * 2.0, hmat_im[2], "absdiff", 1.5e-6));
}

TEST_CASE("Baseband Frequency Response - Long delays with the phase in double precision")
{
    // One path, coefficient 1, bandwidth 100 MHz, tau = 0.12 s: H = exp(-j * 2 * pi * B * p * tau)
    const double B = 1.0e8, tau = 0.12;
    arma::cube cr(1, 1, 1, arma::fill::ones), ci(1, 1, 1, arma::fill::zeros), dl(1, 1, 1);
    dl(0) = tau;
    arma::vec pg = {0.5, 1.0};
    arma::cx_cube h;
    quadriga_lib::freq_response<double>(qd_cx(cr, ci), dl, pg, B, h);
    for (arma::uword k = 0; k < 2; ++k)
    {
        std::complex<double> ref = std::polar(1.0, -2.0 * arma::datum::pi * B * pg(k) * tau);
        CHECK(std::abs(h(k) - ref) < 1e-4);
    }

    // Float version: delays and coefficients in single precision
    arma::fcube crf(1, 1, 1, arma::fill::ones), cif(1, 1, 1, arma::fill::zeros), dlf(1, 1, 1);
    dlf(0) = 0.125f; // exact in float
    arma::fvec pgf = {0.5f, 1.0f};
    arma::cx_fcube hf;
    quadriga_lib::freq_response<float>(qd_cx(crf, cif), dlf, pgf, B, hf);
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
    arma::cube cr(n_rx, n_tx, n_path), ci(n_rx, n_tx, n_path), dl(n_rx, n_tx, n_path);
    arma::vec amp = {0.4, 0.3, 0.2, 0.1}, tau = {1.0e-6, 1.0e-3, 0.5, 10.0};
    for (arma::uword p = 0; p < n_path; ++p)
        for (arma::uword a = 0; a < n_ant; ++a)
        {
            double ph = 0.7 * (double)(p + 1) + 0.3 * (double)a;
            cr(a + p * n_ant) = amp(p) * std::cos(ph);
            ci(a + p * n_ant) = amp(p) * std::sin(ph);
            dl(a + p * n_ant) = tau(p) * (1.0 + 1.0e-7 * (double)a) + 3.3e-9 * (double)a;
        }
    arma::vec pg = arma::linspace<arma::vec>(0.0, 1.0, 64);
    pg(17) = 0.123456789, pg(40) = 0.987654321;

    for (int kernel : {1, 2})
    {
    if (kernel == 2 && !quadriga_lib::quadriga_lib_has_AVX2())
        continue;
    arma::cx_cube h;
    quadriga_lib::freq_response<double>(qd_cx(cr, ci), dl, pg, B, h, kernel);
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
                ref += std::complex<double>(cr(a + p * n_ant), ci(a + p * n_ant)) * std::polar(1.0, 2.0 * arma::datum::pi * x);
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
    quadriga_lib::freq_response<double>(qd_cx(cr, ci), dl1, pg, B, h1);
    quadriga_lib::freq_response<double>(qd_cx(cr, ci), dlx, pg, B, hx);
    CHECK(arma::approx_equal(h1, hx, "absdiff", 1e-12));

    // Non-finite delays give NaN; a phase beyond 2^50 cycles (1e8 s at 100 MHz) stays finite
    arma::cube c1(1, 1, 1, arma::fill::ones), c0(1, 1, 1, arma::fill::zeros), d1(1, 1, 1);
    arma::vec pg2 = {0.25, 0.5, 1.0};
    for (double d : {arma::datum::nan, arma::datum::inf, 1.0e8})
    {
        d1(0) = d;
        arma::cx_cube hn;
        quadriga_lib::freq_response<double>(qd_cx(c1, c0), d1, pg2, B, hn);
        for (arma::uword k = 0; k < 3; ++k)
            if (std::isfinite(d))
                CHECK(std::abs(std::abs(hn(k)) - 1.0) < 1e-6);
            else
                CHECK(std::isnan(hn(k).real()));
    }
}

TEST_CASE("Baseband Frequency Response - Carrier counts that are not a multiple of 8, unaligned buffers")
{
    // 7, 13 and 1021 carriers (padding path of the AVX2 kernel; the internal buffers are ordinary, unaligned
    // allocations), float and double, and a call without outputs
    const double B = 2.0e7;
    arma::uword n_rx = 3, n_tx = 2, n_path = 5, n_ant = n_rx * n_tx;
    arma::cube cr(n_rx, n_tx, n_path), ci(n_rx, n_tx, n_path), dl(n_rx, n_tx, n_path);
    for (arma::uword i = 0; i < cr.n_elem; ++i)
        cr(i) = std::cos(0.37 * (double)i), ci(i) = std::sin(0.91 * (double)i), dl(i) = 1.0e-7 * (double)(i % 17) + 3.0e-9;

    for (arma::uword n_carrier : {7ULL, 13ULL, 1021ULL})
    {
        arma::vec pg = arma::linspace<arma::vec>(0.0, 1.0, n_carrier);
        arma::cx_cube h;
        quadriga_lib::freq_response<double>(qd_cx(cr, ci), dl, pg, B, h);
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
                    ref += std::complex<double>(cr(a + p * n_ant), ci(a + p * n_ant)) * std::polar(1.0, 2.0 * arma::datum::pi * x);
                }
                err = std::max(err, std::abs(h(a + k * n_ant) - ref));
            }
        INFO("n_carrier = " << n_carrier);
        CHECK(err < 2.0e-6);

        // Float inputs with the same carrier count
        arma::fcube crf = arma::conv_to<arma::fcube>::from(cr), cif = arma::conv_to<arma::fcube>::from(ci);
        arma::fcube dlf = arma::conv_to<arma::fcube>::from(dl);
        arma::cx_fcube hf;
        arma::fvec pgf = arma::conv_to<arma::fvec>::from(pg);
        quadriga_lib::freq_response<float>(qd_cx(crf, cif), dlf, pgf, B, hf);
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
    arma::cube coeff_re(1, 1, 1, arma::fill::ones), coeff_im(1, 1, 1, arma::fill::zeros), delay(1, 1, 1, arma::fill::value(1.0e-7));
    arma::vec pilots = arma::linspace<arma::vec>(0.0, 1.0, 3);
    arma::cx_cube cx_hr;
    std::vector<arma::cube> vr = {coeff_re}, vi = {coeff_im}, vd = {delay};
    std::vector<arma::cx_cube> cx_vh;
    for (double bw : {std::nan(""), (double)INFINITY})
    {
        REQUIRE_THROWS_AS(quadriga_lib::freq_response(qd_cx(coeff_re, coeff_im), delay, pilots, bw, cx_hr), std::invalid_argument);
        REQUIRE_THROWS_AS(quadriga_lib::freq_response(qd_cx(vr, vi), vd, pilots, bw, cx_vh), std::invalid_argument);

        // Non-finite pilot entries throw as well
        arma::vec p = pilots;
        p(1) = bw;
        REQUIRE_THROWS_AS(quadriga_lib::freq_response(qd_cx(coeff_re, coeff_im), delay, p, 1.0e8, cx_hr), std::invalid_argument);
        REQUIRE_THROWS_AS(quadriga_lib::freq_response(qd_cx(vr, vi), vd, p, 1.0e8, cx_vh), std::invalid_argument);
    }
}

TEST_CASE("freq_response / _vec - GENERIC and AVX2 agree, auto is AVX2 if available")
{
    // Auto is AVX2 when available, else GENERIC; _vec passes the kernel to every snapshot; invalid values throw
    const bool avx2 = quadriga_lib::quadriga_lib_has_AVX2();
    arma::cube cr = arma::randn<arma::cube>(2, 3, 9), ci = arma::randn<arma::cube>(2, 3, 9);
    arma::cube dl = arma::randu<arma::cube>(1, 1, 9) * 1e-6;
    arma::vec pg = arma::linspace<arma::vec>(0.0, 1.0, 13);
    arma::cube hr_auto, hi_auto;
    arma::cx_cube cx_hr_auto;
    quadriga_lib::freq_response<double>(qd_cx(cr, ci), dl, pg, 1e8, cx_hr_auto);
    hr_auto = qd_re(cx_hr_auto);
    hi_auto = qd_im(cx_hr_auto);
    const std::vector<arma::cube> vcr = {cr, cr}, vci = {ci, ci}, vdl = {dl, dl};
    for (int k : {1, 2})
    {
        arma::cube hr, hi;
        arma::cx_cube cx_hr;
        std::vector<arma::cube> vhr, vhi;
        std::vector<arma::cx_cube> cx_vhr;
        if (k == 2 && !avx2)
        {
            CHECK_THROWS_AS(quadriga_lib::freq_response<double>(qd_cx(cr, ci), dl, pg, 1e8, cx_hr, k), std::invalid_argument);
            CHECK_THROWS_AS(quadriga_lib::freq_response<double>(qd_cx(vcr, vci), vdl, pg, 1e8, cx_vhr, {}, k), std::invalid_argument);
            continue;
        }
        quadriga_lib::freq_response<double>(qd_cx(cr, ci), dl, pg, 1e8, cx_hr, k);
        hr = qd_re(cx_hr);
        hi = qd_im(cx_hr);
        quadriga_lib::freq_response<double>(qd_cx(vcr, vci), vdl, pg, 1e8, cx_vhr, {}, k);
        vhr = qd_re(cx_vhr);
        vhi = qd_im(cx_vhr);
        CHECK(arma::approx_equal(hr, hr_auto, "absdiff", 1e-5));
        CHECK(arma::approx_equal(hi, hi_auto, "absdiff", 1e-5));
        CHECK(arma::approx_equal(vhr[1], hr, "absdiff", 0.0));
        CHECK(arma::approx_equal(vhi[1], hi, "absdiff", 0.0));
        if (k == (avx2 ? 2 : 1))
            CHECK((arma::approx_equal(hr, hr_auto, "absdiff", 0.0) && arma::approx_equal(hi, hi_auto, "absdiff", 0.0)));
    }
    arma::cx_cube cx_hr_bad;
    std::vector<arma::cx_cube> cx_vhr_bad;
    CHECK_THROWS_AS(quadriga_lib::freq_response<double>(qd_cx(cr, ci), dl, pg, 1e8, cx_hr_bad, 3), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::freq_response<double>(qd_cx(vcr, vci), vdl, pg, 1e8, cx_vhr_bad, {}, -1), std::invalid_argument);
}

TEST_CASE("freq_response (vector form) - Snapshots with different path counts, snapshot selection and errors")
{
    // Snapshots with different path counts, one without paths; spherical and planar delays; with and without i_snap
    std::vector<arma::cube> cre, cim, dl;
    for (arma::uword n_path : {5, 0, 3})
    {
        cre.push_back(arma::cube(2, 3, n_path, arma::fill::randn));
        cim.push_back(arma::cube(2, 3, n_path, arma::fill::randn));
        dl.push_back(arma::cube(n_path == 3 ? 1 : 2, n_path == 3 ? 1 : 3, n_path, arma::fill::randu) * 1.0e-6);
    }
    arma::vec pilot = arma::linspace<arma::vec>(0.0, 1.0, 11);
    for (const arma::uvec &i_snap : {arma::uvec{}, arma::uvec{2, 0, 2, 1}})
    {
        std::vector<arma::cx_cube> H(1, arma::cx_cube(1, 1, 1)); // Stale size, resized by the call
        quadriga_lib::freq_response<double>(qd_cx(cre, cim), dl, pilot, 1.0e8, H, i_snap);
        const size_t n_out = i_snap.is_empty() ? 3 : 4;
        REQUIRE(H.size() == n_out);
    }

    // A snapshot error names the input snapshot and keeps its type
    auto bad = dl;
    bad[2] = arma::cube(1, 1, 2);
    std::vector<arma::cx_cube> H;
    CHECK_THROWS_AS(quadriga_lib::freq_response<double>(qd_cx(cre, cim), bad, pilot, 1.0e8, H), std::invalid_argument);
    CHECK_THROWS_WITH(quadriga_lib::freq_response<double>(qd_cx(cre, cim), bad, pilot, 1.0e8, H), Catch::Matchers::StartsWith("Snapshot 2: "));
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
