// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Values of fast_slerp against a scalar double oracle over all its regions (SLERP, the blend to linear interpolation
// near antipodal inputs, tiny amplitudes), the GENERIC and AVX2 kernels including the vector tail and lane
// independence, sizes, and input validation. The oracle transcribes the algorithm, so closed-form cases (orthogonal,
// boundary weights, antipodal, nearly parallel) are checked as well.

#include <catch2/catch_test_macros.hpp>
#include "quadriga_math.hpp"
#include "quadriga_lib.hpp" // quadriga_lib_has_AVX2
#include "qd_test_complex.hpp"
#include <cmath>

// fast_slerp on real and imaginary parts: the parts are joined for the call and the result is split again
template <typename dtype>
static void qd_fast_slerp(const arma::Col<dtype> &A_re, const arma::Col<dtype> &A_im, const arma::Col<dtype> &B_re,
                          const arma::Col<dtype> &B_im, const arma::Col<dtype> &w, arma::fvec &X_re, arma::fvec &X_im, int use_kernel = 0)
{
    arma::cx_fvec X;
    quadriga_lib::fast_slerp<dtype>(qd_cx(A_re, A_im), qd_cx(B_re, B_im), w, X, use_kernel);
    X_re = arma::real(X), X_im = arma::imag(X);
}

// Oracle: scalar double transcription of the SLERP in qd_slerp_complex
static void slerp_ref(double Ar, double Ai, double Br, double Bi, double w,
                      double &Xr, double &Xi)
{
    double wB = w, wA = 1.0 - w;
    double ampA = std::sqrt(Ar * Ar + Ai * Ai);
    double ampB = std::sqrt(Br * Br + Bi * Bi);
    double eps = std::numeric_limits<double>::epsilon();
    double R0 = eps * eps * eps;
    double R1 = eps;

    bool tinyA = ampA < R1, tinyB = ampB < R1;
    if (tinyA && tinyB)
    {
        Xr = 0.0;
        Xi = 0.0;
        return;
    }

    double gAr = tinyA ? 0.0 : Ar / ampA;
    double gAi = tinyA ? 0.0 : Ai / ampA;
    double gBr = tinyB ? 0.0 : Br / ampB;
    double gBi = tinyB ? 0.0 : Bi / ampB;
    double cPhase = (tinyA || tinyB) ? -1.0 : gAr * gBr + gAi * gBi;

    double tL = -0.999, tS = -0.99, dT = 1.0 / (tS - tL);
    bool linear_int = cPhase < tS;

    double fXr = 0.0, fXi = 0.0;
    if (linear_int)
        fXr = wA * Ar + wB * Br, fXi = wA * Ai + wB * Bi;

    if (cPhase > tL)
    {
        double Phase = (cPhase >= 1.0) ? R0 : std::acos(cPhase) + R0;
        double sPhase = 1.0 / std::sin(Phase);
        double wp = std::sin(wB * Phase) * sPhase;
        double wn = std::sin(wA * Phase) * sPhase;
        double gXr = wn * gAr + wp * gBr;
        double gXi = wn * gAi + wp * gBi;
        double ampX = wA * ampA + wB * ampB;

        if (linear_int)
        {
            double m = (tS - cPhase) * dT, n = 1.0 - m;
            fXr = n * gXr * ampX + m * fXr;
            fXi = n * gXi * ampX + m * fXi;
        }
        else
            fXr = gXr * ampX, fXi = gXi * ampX;
    }
    Xr = fXr;
    Xi = fXi;
}

TEST_CASE("fast_slerp - Basic spherical interpolation")
{
    // Orthogonal unit vectors, w=0.5: on the unit circle at 45 degrees
    arma::fvec Ar = {1.0f}, Ai = {0.0f};
    arma::fvec Br = {0.0f}, Bi = {1.0f};
    arma::fvec w = {0.5f};
    arma::fvec Xr, Xi;

    qd_fast_slerp(Ar, Ai, Br, Bi, w, Xr, Xi);

    REQUIRE(Xr.n_elem == 1);
    REQUIRE(Xi.n_elem == 1);

    float expected = 1.0f / std::sqrt(2.0f);
    CHECK(std::abs(Xr(0) - expected) < 1e-5f);
    CHECK(std::abs(Xi(0) - expected) < 1e-5f);
}

TEST_CASE("fast_slerp - Boundary weights w=0 and w=1")
{
    arma::fvec Ar = {3.0f}, Ai = {1.0f};
    arma::fvec Br = {0.5f}, Bi = {2.0f};
    arma::fvec Xr, Xi;

    // w=0 → output should equal A
    arma::fvec w0 = {0.0f};
    qd_fast_slerp(Ar, Ai, Br, Bi, w0, Xr, Xi);
    CHECK(std::abs(Xr(0) - 3.0f) < 1e-6f);
    CHECK(std::abs(Xi(0) - 1.0f) < 1e-6f);

    // w=1 → output should equal B
    arma::fvec w1 = {1.0f};
    qd_fast_slerp(Ar, Ai, Br, Bi, w1, Xr, Xi);
    CHECK(std::abs(Xr(0) - 0.5f) < 1e-6f);
    CHECK(std::abs(Xi(0) - 2.0f) < 1e-6f);
}

TEST_CASE("fast_slerp - Identical inputs")
{
    arma::fvec Ar = {1.5f}, Ai = {-0.7f};
    arma::fvec Br = {1.5f}, Bi = {-0.7f};
    arma::fvec w = {0.42f};
    arma::fvec Xr, Xi;

    qd_fast_slerp(Ar, Ai, Br, Bi, w, Xr, Xi);

    CHECK(std::abs(Xr(0) - 1.5f) < 1e-5f);
    CHECK(std::abs(Xi(0) - (-0.7f)) < 1e-5f);
}

TEST_CASE("fast_slerp - Near-antipodal (transition zone)")
{
    // cPhase ≈ -0.995 → between tL=-0.999 and tS=-0.99
    arma::fvec Ar = {1.0f}, Ai = {0.01f};
    arma::fvec Br = {-1.0f}, Bi = {0.01f};
    arma::fvec w = {0.5f};
    arma::fvec Xr, Xi;

    qd_fast_slerp(Ar, Ai, Br, Bi, w, Xr, Xi);

    double refXr, refXi;
    slerp_ref(1.0, 0.01, -1.0, 0.01, 0.5, refXr, refXi);
    CHECK(std::abs(Xr(0) - (float)refXr) < 1e-4f);
    CHECK(std::abs(Xi(0) - (float)refXi) < 1e-4f);
}

TEST_CASE("fast_slerp - Pure linear (antipodal)")
{
    arma::fvec Ar = {1.0f}, Ai = {0.0f};
    arma::fvec Br = {-1.0f}, Bi = {0.0f};
    arma::fvec w = {0.5f};
    arma::fvec Xr, Xi;

    qd_fast_slerp(Ar, Ai, Br, Bi, w, Xr, Xi);

    // Exactly antipodal: linear interpolation → (0, 0)
    CHECK(std::abs(Xr(0)) < 1e-6f);
    CHECK(std::abs(Xi(0)) < 1e-6f);
}

TEST_CASE("fast_slerp - Tiny amplitudes")
{
    arma::fvec Xr, Xi;

    // Both tiny → zero output
    arma::fvec tA_r = {1e-20f}, tA_i = {0.0f};
    arma::fvec tB_r = {0.0f}, tB_i = {1e-25f};
    arma::fvec w = {0.5f};
    qd_fast_slerp(tA_r, tA_i, tB_r, tB_i, w, Xr, Xi);
    CHECK(std::abs(Xr(0)) < 1e-10f);
    CHECK(std::abs(Xi(0)) < 1e-10f);

    // A tiny, B normal → output approaches B scaled by w
    arma::fvec nB_r = {1.0f}, nB_i = {1.0f};
    qd_fast_slerp(tA_r, tA_i, nB_r, nB_i, w, Xr, Xi);
    double refXr, refXi;
    slerp_ref(1e-20, 0.0, 1.0, 1.0, 0.5, refXr, refXi);
    CHECK(std::abs(Xr(0) - (float)refXr) < 1e-5f);
    CHECK(std::abs(Xi(0) - (float)refXi) < 1e-5f);
}

TEST_CASE("fast_slerp - Double-precision input")
{
    arma::vec Ar = {1.0, 2.0}, Ai = {0.0, -1.0};
    arma::vec Br = {0.0, 0.5}, Bi = {1.0, 3.0};
    arma::vec w = {0.5, 0.3};
    arma::fvec Xr, Xi;

    qd_fast_slerp(Ar, Ai, Br, Bi, w, Xr, Xi);

    REQUIRE(Xr.n_elem == 2);
    REQUIRE(Xi.n_elem == 2);

    for (arma::uword i = 0; i < 2; ++i)
    {
        double refXr, refXi;
        slerp_ref(Ar(i), Ai(i), Br(i), Bi(i), w(i), refXr, refXi);
        CHECK(std::abs(Xr(i) - (float)refXr) < 1e-5f);
        CHECK(std::abs(Xi(i) - (float)refXi) < 1e-5f);
    }
}

TEST_CASE("fast_slerp - Accuracy bounds on larger vector")
{
    // 109 = 13 full AVX2 vectors of 8 + a tail of 5
    const arma::uword n = 109;

    arma::fvec Ar(n), Ai(n), Br(n), Bi(n), w(n);
    arma::fvec Xr, Xi;

    // Fill with deterministic test data spanning all regions
    for (arma::uword i = 0; i < n; ++i)
    {
        float t = (float)i / (float)(n - 1); // 0..1
        float angle_A = t * 6.0f;
        float angle_B = angle_A + 0.1f + t * 3.0f; // varying phase offsets
        float ampA = 0.5f + t * 2.0f;
        float ampB = 2.5f - t * 1.5f;

        Ar(i) = ampA * std::cos(angle_A);
        Ai(i) = ampA * std::sin(angle_A);
        Br(i) = ampB * std::cos(angle_B);
        Bi(i) = ampB * std::sin(angle_B);
        w(i) = t;
    }

    qd_fast_slerp(Ar, Ai, Br, Bi, w, Xr, Xi);

    REQUIRE(Xr.n_elem == n);
    REQUIRE(Xi.n_elem == n);

    // Measure max ULP distance against double-precision reference
    // ULP for a float value v: 1 ULP = |v| * 2^-23 = |v| * 1.1920929e-7
    // For near-zero results, use float min_normal as floor to avoid division by zero
    const double ulp_scale = 1.1920928955078125e-7;                     // 2^-23
    const double floor_val = (double)std::numeric_limits<float>::min(); // ~1.175e-38

    double max_ulp = 0.0;
    for (arma::uword i = 0; i < n; ++i)
    {
        double refXr, refXi;
        slerp_ref((double)Ar(i), (double)Ai(i), (double)Br(i), (double)Bi(i), (double)w(i), refXr, refXi);

        double dXr = (double)Xr(i);
        double dXi = (double)Xi(i);

        double ulp_r = std::abs(dXr - refXr) / std::max(std::abs(refXr) * ulp_scale, floor_val);
        double ulp_i = std::abs(dXi - refXi) / std::max(std::abs(refXi) * ulp_scale, floor_val);
        double ulp = std::max(ulp_r, ulp_i);
        if (ulp > max_ulp)
            max_ulp = ulp;
    }

    // SLERP chains acos, three sincos and a division, so the error compounds far beyond one transcendental
    CHECK(max_ulp < 400.0);
}

TEST_CASE("fast_slerp - Empty input")
{
    arma::fvec Ar, Ai, Br, Bi, w, Xr, Xi;
    qd_fast_slerp(Ar, Ai, Br, Bi, w, Xr, Xi);
    CHECK(Xr.n_elem == 0);
    CHECK(Xi.n_elem == 0);
}

TEST_CASE("fast_slerp - Error: mismatched input lengths")
{
    arma::fvec Ar = {1.0f, 2.0f}, Ai = {0.0f, 0.0f};
    arma::fvec Br = {0.0f}, Bi = {1.0f};
    arma::fvec w = {0.5f};
    arma::fvec Xr, Xi;

    CHECK_THROWS_AS(qd_fast_slerp(Ar, Ai, Br, Bi, w, Xr, Xi), std::invalid_argument);
}

TEST_CASE("fast_slerp - Output is resized correctly")
{
    arma::fvec Ar = {1.0f, 2.0f, 3.0f};
    arma::fvec Ai = {0.0f, 0.0f, 0.0f};
    arma::fvec Br = {0.0f, 0.0f, 0.0f};
    arma::fvec Bi = {1.0f, 2.0f, 3.0f};
    arma::fvec w = {0.0f, 0.5f, 1.0f};
    arma::fvec Xr(1), Xi(10); // wrong sizes

    qd_fast_slerp(Ar, Ai, Br, Bi, w, Xr, Xi);

    REQUIRE(Xr.n_elem == 3);
    REQUIRE(Xi.n_elem == 3);

    // w=0 → A, w=1 → B
    CHECK(std::abs(Xr(0) - 1.0f) < 1e-6f);
    CHECK(std::abs(Xi(0) - 0.0f) < 1e-6f);
    CHECK(std::abs(Xr(2) - 0.0f) < 1e-6f);
    CHECK(std::abs(Xi(2) - 3.0f) < 1e-6f);
}
TEST_CASE("fast_slerp - Nearly parallel inputs: accuracy and lane independence")
{
    // A = 1, B = exp(i * 0.005), w = 0.5: exact result exp(i * 0.0025), |X| = 1
    auto run = [](double phi_lane7, arma::fvec &Xr, arma::fvec &Xi)
    {
        arma::fvec Ar(8, arma::fill::ones), Ai(8, arma::fill::zeros), Br(8), Bi(8), w(8, arma::fill::value(0.5f));
        for (int i = 0; i < 8; ++i)
        {
            double p = (i == 7) ? phi_lane7 : 0.005;
            Br(i) = (float)std::cos(p), Bi(i) = (float)std::sin(p);
        }
        qd_fast_slerp(Ar, Ai, Br, Bi, w, Xr, Xi);
    };

    arma::fvec Xr, Xi, Yr, Yi;
    run(0.005, Xr, Xi); // all 8 lanes nearly parallel
    run(1.0, Yr, Yi);   // lane 7 far from lanes 0-6

    for (arma::uword i = 0; i < 7; ++i)
    {
        double mag = std::hypot((double)Xr(i), (double)Xi(i));
        CHECK(std::abs(mag - 1.0) < 5e-7);
        CHECK(std::abs((double)Xr(i) - std::cos(0.0025)) < 5e-7);
        CHECK(std::abs((double)Xi(i) - std::sin(0.0025)) < 5e-7);
        CHECK(Xr(i) == Yr(i)); // independent of lane 7
        CHECK(Xi(i) == Yi(i));
    }
    CHECK(std::abs(std::hypot((double)Yr(7), (double)Yi(7)) - 1.0) < 1e-6);
    CHECK(std::abs(std::atan2((double)Yi(7), (double)Yr(7)) - 0.5) < 1e-6);
}

TEST_CASE("fast_slerp - Outputs that alias inputs")
{
    arma::cx_fvec A(9, arma::fill::ones), B(9);
    B.fill(std::complex<float>(0.0f, 1.0f));
    arma::fvec w = arma::linspace<arma::fvec>(0.0f, 1.0f, 9);
    arma::cx_fvec X;
    CHECK_NOTHROW(quadriga_lib::fast_slerp(A, B, w, X));

    // An output is an input
    CHECK_THROWS_AS(quadriga_lib::fast_slerp(A, B, w, A), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::fast_slerp(A, B, w, B), std::invalid_argument);

    // An output uses the memory of an input
    arma::cx_fvec B_view(B.memptr(), 9, false, true);
    CHECK_THROWS_AS(quadriga_lib::fast_slerp(A, B, w, B_view), std::invalid_argument);
    arma::cx_fvec w_view((std::complex<float> *)w.memptr(), 4, false, true);
    CHECK_THROWS_AS(quadriga_lib::fast_slerp(A, B, w, w_view), std::invalid_argument);
}

TEST_CASE("fast_slerp - GENERIC and AVX2 meet the documented error, auto is AVX2 if available")
{
    // Phase differences up to 2 rad: both kernels stay within the documented relative error of the double-precision
    // reference; auto is AVX2 when available, else GENERIC
    const bool avx2 = quadriga_lib::quadriga_lib_has_AVX2();
    const arma::uword n = 1003;
    arma::vec Ar(n), Ai(n), Br(n), Bi(n), w = arma::linspace<arma::vec>(0.0, 1.0, n), Xr_ref(n), Xi_ref(n);
    for (arma::uword i = 0; i < n; ++i)
    {
        const double ph = 0.01 * (double)i, dph = -2.0 + 4.0 * (double)i / (double)(n - 1), r = 0.5 + 0.001 * (double)i;
        Ar[i] = r * std::cos(ph), Ai[i] = r * std::sin(ph);
        Br[i] = 1.5 * std::cos(ph + dph), Bi[i] = 1.5 * std::sin(ph + dph);
        slerp_ref(Ar[i], Ai[i], Br[i], Bi[i], w[i], Xr_ref[i], Xi_ref[i]);
    }
    arma::fvec Xr_auto, Xi_auto;
    qd_fast_slerp(Ar, Ai, Br, Bi, w, Xr_auto, Xi_auto);
    for (int k : {1, 2})
    {
        arma::fvec Xr, Xi;
        if (k == 2 && !avx2)
        {
            CHECK_THROWS_AS(qd_fast_slerp(Ar, Ai, Br, Bi, w, Xr, Xi, k), std::invalid_argument);
            continue;
        }
        qd_fast_slerp(Ar, Ai, Br, Bi, w, Xr, Xi, k);
        double err = 0.0;
        for (arma::uword i = 0; i < n; ++i)
            err = std::max(err, std::hypot((double)Xr[i] - Xr_ref[i], (double)Xi[i] - Xi_ref[i]) / std::hypot(Xr_ref[i], Xi_ref[i]));
        CHECK(err < 5e-7);
        if (k == (avx2 ? 2 : 1))
            CHECK((arma::approx_equal(Xr, Xr_auto, "absdiff", 0.0f) && arma::approx_equal(Xi, Xi_auto, "absdiff", 0.0f)));
    }
    arma::fvec Xr, Xi;
    CHECK_THROWS_AS(qd_fast_slerp(Ar, Ai, Br, Bi, w, Xr, Xi, 3), std::invalid_argument);
}
