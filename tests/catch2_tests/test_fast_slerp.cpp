// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Values of fast_slerp against a scalar double oracle over all its regions (SLERP, the blend to linear interpolation
// near antipodal inputs, tiny amplitudes), the GENERIC and AVX2 kernels including the vector tail and lane
// independence, sizes, and input validation. The oracle transcribes the algorithm, so closed-form cases (orthogonal,
// boundary weights, antipodal, nearly parallel) are checked as well.

#include <catch2/catch_test_macros.hpp>
#include "quadriga_math.hpp"
#include "quadriga_lib.hpp" // quadriga_lib_has_AVX2
#include <cmath>

using cfloat = std::complex<float>;
using cdouble = std::complex<double>;

// Oracle: scalar double transcription of the SLERP in qd_slerp_complex
static cdouble slerp_ref(cdouble A, cdouble B, double w)
{
    const double Ar = A.real(), Ai = A.imag(), Br = B.real(), Bi = B.imag();
    double wB = w, wA = 1.0 - w;
    double ampA = std::sqrt(Ar * Ar + Ai * Ai);
    double ampB = std::sqrt(Br * Br + Bi * Bi);
    double eps = std::numeric_limits<double>::epsilon();
    double R0 = eps * eps * eps;
    double R1 = eps;

    double R_tiny = std::max(R1 * std::max(ampA, ampB), std::sqrt(std::numeric_limits<double>::min()));
    bool tinyA = ampA < R_tiny, tinyB = ampB < R_tiny;
    if (tinyA && tinyB)
        return 0.0;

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
    return {fXr, fXi};
}

TEST_CASE("fast_slerp - Basic spherical interpolation")
{
    // Orthogonal unit vectors, w=0.5: on the unit circle at 45 degrees
    arma::cx_fvec A = {cfloat(1.0f, 0.0f)}, B = {cfloat(0.0f, 1.0f)}, X;
    arma::fvec w = {0.5f};

    quadriga_lib::fast_slerp(A, B, w, X);

    REQUIRE(X.n_elem == 1);
    CHECK(std::abs(X(0) - std::polar(1.0f, 0.25f * arma::fdatum::pi)) < 1e-5f);
}

TEST_CASE("fast_slerp - Boundary weights w=0 and w=1")
{
    arma::cx_fvec A = {cfloat(3.0f, 1.0f)}, B = {cfloat(0.5f, 2.0f)}, X;

    // w=0 → output should equal A
    quadriga_lib::fast_slerp(A, B, arma::fvec{0.0f}, X);
    CHECK(std::abs(X(0) - A(0)) < 1e-6f);

    // w=1 → output should equal B
    quadriga_lib::fast_slerp(A, B, arma::fvec{1.0f}, X);
    CHECK(std::abs(X(0) - B(0)) < 1e-6f);
}

TEST_CASE("fast_slerp - Identical inputs")
{
    arma::cx_fvec A = {cfloat(1.5f, -0.7f)}, X;
    arma::fvec w = {0.42f};

    quadriga_lib::fast_slerp(A, A, w, X);

    CHECK(std::abs(X(0) - A(0)) < 1e-5f);
}

TEST_CASE("fast_slerp - Near-antipodal (transition zone)")
{
    // cPhase ≈ -0.995 → between tL=-0.999 and tS=-0.99
    arma::cx_fvec A = {cfloat(1.0f, 0.01f)}, B = {cfloat(-1.0f, 0.01f)}, X;
    arma::fvec w = {0.5f};

    quadriga_lib::fast_slerp(A, B, w, X);

    CHECK(std::abs(cdouble(X(0)) - slerp_ref({1.0, 0.01}, {-1.0, 0.01}, 0.5)) < 1e-4);
}

TEST_CASE("fast_slerp - Pure linear (antipodal)")
{
    arma::cx_fvec A = {cfloat(1.0f, 0.0f)}, B = {cfloat(-1.0f, 0.0f)}, X;
    arma::fvec w = {0.5f};

    quadriga_lib::fast_slerp(A, B, w, X);

    // Exactly antipodal: linear interpolation → (0, 0)
    CHECK(std::abs(X(0)) < 1e-6f);
}

TEST_CASE("fast_slerp - Tiny amplitudes")
{
    arma::cx_fvec X;
    arma::fvec w = {0.5f};

    // Both tiny → zero output
    arma::cx_fvec tA = {cfloat(1e-20f, 0.0f)}, tB = {cfloat(0.0f, 1e-25f)};
    quadriga_lib::fast_slerp(tA, tB, w, X);
    CHECK(std::abs(X(0)) < 1e-10f);

    // A tiny, B normal → output approaches B scaled by w
    arma::cx_fvec nB = {cfloat(1.0f, 1.0f)};
    quadriga_lib::fast_slerp(tA, nB, w, X);
    CHECK(std::abs(cdouble(X(0)) - slerp_ref({1e-20, 0.0}, {1.0, 1.0}, 0.5)) < 1e-5);
}

TEST_CASE("fast_slerp - Double-precision input")
{
    arma::cx_vec A = {cdouble(1.0, 0.0), cdouble(2.0, -1.0)}, B = {cdouble(0.0, 1.0), cdouble(0.5, 3.0)};
    arma::vec w = {0.5, 0.3};
    arma::cx_fvec X;

    quadriga_lib::fast_slerp(A, B, w, X);

    REQUIRE(X.n_elem == 2);
    for (arma::uword i = 0; i < 2; ++i)
        CHECK(std::abs(cdouble(X(i)) - slerp_ref(A(i), B(i), w(i))) < 1e-5);
}

TEST_CASE("fast_slerp - Accuracy bounds on larger vector")
{
    // 109 = 13 full AVX2 vectors of 8 + a tail of 5
    const arma::uword n = 109;

    arma::cx_fvec A(n), B(n), X;
    arma::fvec w(n);

    // Fill with deterministic test data spanning all regions
    for (arma::uword i = 0; i < n; ++i)
    {
        float t = (float)i / (float)(n - 1); // 0..1
        float angle_A = t * 6.0f;
        float angle_B = angle_A + 0.1f + t * 3.0f; // varying phase offsets
        A(i) = std::polar(0.5f + t * 2.0f, angle_A);
        B(i) = std::polar(2.5f - t * 1.5f, angle_B);
        w(i) = t;
    }

    quadriga_lib::fast_slerp(A, B, w, X);

    REQUIRE(X.n_elem == n);

    // Measure max ULP distance against double-precision reference, per real and imaginary part
    // ULP for a float value v: 1 ULP = |v| * 2^-23 = |v| * 1.1920929e-7
    // For near-zero results, use float min_normal as floor to avoid division by zero
    const double ulp_scale = 1.1920928955078125e-7;                     // 2^-23
    const double floor_val = (double)std::numeric_limits<float>::min(); // ~1.175e-38

    double max_ulp = 0.0;
    for (arma::uword i = 0; i < n; ++i)
    {
        cdouble ref = slerp_ref(A(i), B(i), (double)w(i)), d = cdouble(X(i)) - ref;
        double ulp_r = std::abs(d.real()) / std::max(std::abs(ref.real()) * ulp_scale, floor_val);
        double ulp_i = std::abs(d.imag()) / std::max(std::abs(ref.imag()) * ulp_scale, floor_val);
        max_ulp = std::max(max_ulp, std::max(ulp_r, ulp_i));
    }

    // SLERP chains acos, three sincos and a division, so the error compounds far beyond one transcendental
    CHECK(max_ulp < 400.0);
}

TEST_CASE("fast_slerp - Empty input")
{
    arma::cx_fvec A, B, X;
    arma::fvec w;
    quadriga_lib::fast_slerp(A, B, w, X);
    CHECK(X.n_elem == 0);
}

TEST_CASE("fast_slerp - Error: mismatched input lengths")
{
    arma::cx_fvec A = {cfloat(1.0f, 0.0f), cfloat(2.0f, 0.0f)}, B = {cfloat(0.0f, 1.0f)}, X;
    arma::fvec w = {0.5f};

    CHECK_THROWS_AS(quadriga_lib::fast_slerp(A, B, w, X), std::invalid_argument);
}

TEST_CASE("fast_slerp - Output is resized correctly")
{
    arma::cx_fvec A = {cfloat(1.0f, 0.0f), cfloat(2.0f, 0.0f), cfloat(3.0f, 0.0f)};
    arma::cx_fvec B = {cfloat(0.0f, 1.0f), cfloat(0.0f, 2.0f), cfloat(0.0f, 3.0f)};
    arma::fvec w = {0.0f, 0.5f, 1.0f};
    arma::cx_fvec X(1); // wrong size

    quadriga_lib::fast_slerp(A, B, w, X);

    REQUIRE(X.n_elem == 3);

    // w=0 → A, w=1 → B
    CHECK(std::abs(X(0) - A(0)) < 1e-6f);
    CHECK(std::abs(X(2) - B(2)) < 1e-6f);
}
TEST_CASE("fast_slerp - Nearly parallel inputs: accuracy and lane independence")
{
    // A = 1, B = exp(i * 0.005), w = 0.5: exact result exp(i * 0.0025), |X| = 1
    auto run = [](double phi_lane7)
    {
        arma::cx_fvec A(8, arma::fill::ones), B(8), X;
        arma::fvec w(8, arma::fill::value(0.5f));
        for (int i = 0; i < 8; ++i)
            B(i) = cfloat(std::polar(1.0, (i == 7) ? phi_lane7 : 0.005));
        quadriga_lib::fast_slerp(A, B, w, X);
        return X;
    };

    arma::cx_fvec X = run(0.005); // all 8 lanes nearly parallel
    arma::cx_fvec Y = run(1.0);   // lane 7 far from lanes 0-6

    for (arma::uword i = 0; i < 7; ++i)
    {
        CHECK(std::abs(std::abs(cdouble(X(i))) - 1.0) < 5e-7);
        CHECK(std::abs(cdouble(X(i)) - std::polar(1.0, 0.0025)) < 5e-7);
        CHECK(X(i) == Y(i)); // independent of lane 7
    }
    CHECK(std::abs(std::abs(cdouble(Y(7))) - 1.0) < 1e-6);
    CHECK(std::abs(std::arg(cdouble(Y(7))) - 0.5) < 1e-6);
}

TEST_CASE("fast_slerp - Outputs that alias inputs")
{
    arma::cx_fvec A(9, arma::fill::ones), B(9);
    B.fill(cfloat(0.0f, 1.0f));
    arma::fvec w = arma::linspace<arma::fvec>(0.0f, 1.0f, 9);
    arma::cx_fvec X;
    CHECK_NOTHROW(quadriga_lib::fast_slerp(A, B, w, X));

    // An output is an input
    CHECK_THROWS_AS(quadriga_lib::fast_slerp(A, B, w, A), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::fast_slerp(A, B, w, B), std::invalid_argument);

    // An output uses the memory of an input
    arma::cx_fvec B_view(B.memptr(), 9, false, true);
    CHECK_THROWS_AS(quadriga_lib::fast_slerp(A, B, w, B_view), std::invalid_argument);
    arma::cx_fvec w_view((cfloat *)w.memptr(), 4, false, true);
    CHECK_THROWS_AS(quadriga_lib::fast_slerp(A, B, w, w_view), std::invalid_argument);
}

TEST_CASE("fast_slerp - GENERIC and AVX2 meet the documented error, auto is AVX2 if available")
{
    // Phase differences up to 2 rad: both kernels stay within the documented relative error of the double-precision
    // reference; auto is AVX2 when available, else GENERIC
    const bool avx2 = quadriga_lib::quadriga_lib_has_AVX2();
    const arma::uword n = 1003;
    arma::cx_vec A(n), B(n), X_ref(n);
    arma::vec w = arma::linspace<arma::vec>(0.0, 1.0, n);
    for (arma::uword i = 0; i < n; ++i)
    {
        const double ph = 0.01 * (double)i, dph = -2.0 + 4.0 * (double)i / (double)(n - 1), r = 0.5 + 0.001 * (double)i;
        A[i] = std::polar(r, ph), B[i] = std::polar(1.5, ph + dph);
        X_ref[i] = slerp_ref(A[i], B[i], w[i]);
    }
    arma::cx_fvec X_auto;
    quadriga_lib::fast_slerp(A, B, w, X_auto);
    for (int k : {1, 2})
    {
        arma::cx_fvec X;
        if (k == 2 && !avx2)
        {
            CHECK_THROWS_AS(quadriga_lib::fast_slerp(A, B, w, X, k), std::invalid_argument);
            continue;
        }
        quadriga_lib::fast_slerp(A, B, w, X, k);
        CHECK(arma::max(arma::abs(arma::conv_to<arma::cx_vec>::from(X) - X_ref) / arma::abs(X_ref)) < 5e-7);
        if (k == (avx2 ? 2 : 1))
            CHECK(arma::all(X == X_auto));
    }
    arma::cx_fvec X;
    CHECK_THROWS_AS(quadriga_lib::fast_slerp(A, B, w, X, 3), std::invalid_argument);
}

TEST_CASE("fast_slerp - The result scales with the inputs, also for small amplitudes")
{
    // Interpolation is homogeneous: SLERP(s A, s B) = s SLERP(A, B) for a real scale s > 0. Amplitudes far below 1
    // (channel coefficients of weak paths) keep their phase and size; only exact zeros give 0
    const bool avx2 = quadriga_lib::quadriga_lib_has_AVX2();
    const arma::uword n = 11; // one AVX2 vector and a tail of 3
    arma::cx_vec A(n), B(n);
    arma::vec w = arma::linspace<arma::vec>(0.05, 0.95, n);
    for (arma::uword i = 0; i < n; ++i)
        A[i] = std::polar(1.0 + 0.1 * (double)i, 0.3 * (double)i), B[i] = std::polar(0.9, 0.3 * (double)i + 0.5);
    for (int k : {1, 2})
    {
        if (k == 2 && !avx2)
            continue;
        arma::cx_fvec X1;
        quadriga_lib::fast_slerp(A, B, w, X1, k);
        for (double s : {1e-8, 1e-15, 1e-18, 1e15})
        {
            arma::cx_fvec Xs;
            quadriga_lib::fast_slerp(arma::cx_vec(s * A), arma::cx_vec(s * B), w, Xs, k);
            const arma::cx_vec Xs_d = arma::conv_to<arma::cx_vec>::from(Xs) / s, X1_d = arma::conv_to<arma::cx_vec>::from(X1);
            CHECK(arma::max(arma::abs(Xs_d - X1_d) / arma::abs(X1_d)) < 1e-5);
        }

        // One amplitude zero: linear interpolation, also when the other one is small
        arma::cx_vec Z(n, arma::fill::zeros);
        arma::cx_fvec Xz;
        quadriga_lib::fast_slerp(Z, arma::cx_vec(1e-9 * B), w, Xz, k);
        CHECK(arma::max(arma::abs(arma::conv_to<arma::cx_vec>::from(Xz) - 1e-9 * (w % B))) < 1e-15);

        // Amplitude ratio below epsilon: linear interpolation; above it: SLERP
        {
            const arma::cx_vec Bu(n, arma::fill::value(cdouble(0.0, 1.0)));
            const arma::vec wh(n, arma::fill::value(0.5));
            arma::cx_fvec Xr;
            quadriga_lib::fast_slerp(arma::cx_vec(Bu * cdouble(0.0, -1e-8)), Bu, wh, Xr, k); // A = 1e-8, B = j
            CHECK(arma::max(arma::abs(arma::conv_to<arma::cx_vec>::from(Xr) - (0.5 * Bu + 0.5e-8))) < 1e-7);
            quadriga_lib::fast_slerp(arma::cx_vec(Bu * cdouble(0.0, -1e-6)), Bu, wh, Xr, k); // A = 1e-6, B = j
            const cdouble ref = std::polar(0.5 * (1.0 + 1e-6), 0.25 * arma::datum::pi);
            CHECK(arma::max(arma::abs(arma::conv_to<arma::cx_vec>::from(Xr) - ref)) < 1e-6);
        }

        // Both zero, or both below about 1e-19 (squares not normal in float): 0
        quadriga_lib::fast_slerp(Z, Z, w, Xz, k);
        CHECK(arma::all(arma::abs(Xz) == 0.0f));
        quadriga_lib::fast_slerp(arma::cx_vec(1e-21 * A), arma::cx_vec(1e-21 * B), w, Xz, k);
        CHECK(arma::all(arma::abs(Xz) == 0.0f));
    }
}
