// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// MIMO correlation matrices of TS 36.101 and TS 38.101-4: spatial_correlation. Pinned down: the 2 x 2 ULA case in closed
// form, the element-wise rule (written out here) for panels with rows, columns and polarisations at both ends, gamma with
// one polarisation at either end, alpha = 0 and 1, the defaults, two printed matrices of TS 38.101-4 after reordering
// to library port order, and the input checks.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "quadriga_lib.hpp"

#include <cmath>
#include <complex>
#include <string>
#include <vector>

namespace
{
    // Real part of slice 0, after checking the size [n, n, 1] and that the imaginary part is 0
    arma::mat sc_real(const arma::cx_cube &R, arma::uword n)
    {
        REQUIRE(R.n_rows == n);
        REQUIRE(R.n_cols == n);
        REQUIRE(R.n_slices == 1);
        CHECK(arma::abs(arma::imag(R.slice(0))).max() == 0.0);
        return arma::real(R.slice(0));
    }

    // Library port order of an end {M, N, P}: polarisation first, then the rows m, then the columns n
    struct sc_port
    {
        arma::uword p, m, n;
    };
    std::vector<sc_port> sc_ports(arma::uword M, arma::uword N, arma::uword P)
    {
        std::vector<sc_port> out;
        for (arma::uword n = 0; n < N; ++n)
            for (arma::uword m = 0; m < M; ++m)
                for (arma::uword p = 0; p < P; ++p)
                    out.push_back({p, m, n});
        return out;
    }
}

TEST_CASE("spatial_correlation - Uniform linear arrays with 2 ports")
{
    // R = R_BS (x) R_UT with the 2 x 2 blocks [1, a; a, 1], pair index i_ut + 2 i_bs
    const double a = 0.6, b = 0.3;
    const arma::mat R = sc_real(quadriga_lib::spatial_correlation({2}, {2}, {a}, {b}), 4);
    const arma::mat ref = {{1.0, b, a, a * b}, {b, 1.0, a * b, a}, {a, a * b, 1.0, b}, {a * b, a, b, 1.0}};
    CHECK(arma::approx_equal(R, ref, "absdiff", 1e-14));

    // The same with a = 1 (all ones over the BS ports) and a = 0 (identity over the BS ports), 3 BS ports and 1 UT port
    CHECK(arma::approx_equal(sc_real(quadriga_lib::spatial_correlation({3}, {}, 1.0), 3), arma::mat(3, 3, arma::fill::ones), "absdiff", 1e-14));
    CHECK(arma::approx_equal(sc_real(quadriga_lib::spatial_correlation({3}, {}, 0.0), 3), arma::eye(3, 3), "absdiff", 0.0));
    CHECK(arma::approx_equal(sc_real(quadriga_lib::spatial_correlation({3}, {}), 3), arma::eye(3, 3), "absdiff", 0.0));

    // Defaults: one port at each end; missing or zero entries are 1
    CHECK(arma::approx_equal(sc_real(quadriga_lib::spatial_correlation({}, {}), 1), arma::mat(1, 1, arma::fill::ones), "absdiff", 0.0));
    const arma::mat T2 = {{1.0, 0.5}, {0.5, 1.0}}; // One value acts on both dimensions
    CHECK(arma::approx_equal(sc_real(quadriga_lib::spatial_correlation({2, 2}, {}, 0.5), 4), arma::kron(T2, T2), "absdiff", 1e-14));
    CHECK(arma::approx_equal(sc_real(quadriga_lib::spatial_correlation({0, 2, 0}, {0}, {0.2, 0.5}), 2),
                             arma::mat{{1.0, 0.5}, {0.5, 1.0}}, "absdiff", 1e-14));
}

TEST_CASE("spatial_correlation - Element-wise rule for panels at both ends")
{
    // BS {M, N, P} = {2, 3, 2}, UT {2, 2, 2}, alpha = {vertical, horizontal}, beta likewise. For the pairs (bs, ut) and
    // (bs', ut') with the BS ports (p, m, n) and the UT ports (q, k, l):
    // R = aV^((m - m')^2 / (M - 1)^2) aH^((n - n')^2 / (N - 1)^2) bV^((k - k')^2 / (K - 1)^2) bH^((l - l')^2 / (L - 1)^2) g
    // g = 0 for q != q'; 1 for q = q' and p = p'; -gamma for q = q' = 0 and p != p', +gamma for q = q' = 1 and p != p'
    const double aV = 0.8, aH = 0.5, bV = 0.7, bH = 0.4, gamma = 0.35;
    const auto bs = sc_ports(2, 3, 2), ut = sc_ports(2, 2, 2);
    const arma::uword n = 12 * 8;
    const arma::mat R = sc_real(quadriga_lib::spatial_correlation({2, 3, 2}, {2, 2, 2}, {aV, aH}, {bV, bH}, gamma), n);
    double err = 0.0;
    for (arma::uword i = 0; i < 12; ++i)
        for (arma::uword j = 0; j < 8; ++j)
            for (arma::uword i2 = 0; i2 < 12; ++i2)
                for (arma::uword j2 = 0; j2 < 8; ++j2)
                {
                    const sc_port &x = bs[i], &x2 = bs[i2], &y = ut[j], &y2 = ut[j2];
                    auto sq = [](arma::uword u, arma::uword v, double d) { return ((double)u - (double)v) * ((double)u - (double)v) / (d * d); };
                    double g = 0.0;
                    if (y.p == y2.p)
                        g = x.p == x2.p ? 1.0 : (y.p == 0 ? -gamma : gamma);
                    const double r = std::pow(aV, sq(x.m, x2.m, 1.0)) * std::pow(aH, sq(x.n, x2.n, 2.0)) *
                                     std::pow(bV, sq(y.m, y2.m, 1.0)) * std::pow(bH, sq(y.n, y2.n, 1.0)) * g;
                    err = std::max(err, std::abs(R(j + 8 * i, j2 + 8 * i2) - r));
                }
    CHECK(err < 1e-14);
}

TEST_CASE("spatial_correlation - gamma with one polarisation at either end")
{
    // One BS polarisation: gamma has no effect
    const arma::mat R0 = sc_real(quadriga_lib::spatial_correlation({2}, {1, 1, 2}, 0.9, {}, 0.0), 4);
    const arma::mat R1 = sc_real(quadriga_lib::spatial_correlation({2}, {1, 1, 2}, 0.9, {}, 0.5), 4);
    CHECK(arma::approx_equal(R0, R1, "absdiff", 0.0));
    CHECK(arma::approx_equal(R0, arma::mat{{1.0, 0.0, 0.9, 0.0}, {0.0, 1.0, 0.0, 0.9}, {0.9, 0.0, 1.0, 0.0}, {0.0, 0.9, 0.0, 1.0}}, "absdiff", 1e-14));

    // One UT polarisation (the first, +90 degrees in the TS): -gamma between the two BS polarisations
    CHECK(arma::approx_equal(sc_real(quadriga_lib::spatial_correlation({1, 1, 2}, {}, {}, {}, 0.4), 2),
                             arma::mat{{1.0, -0.4}, {-0.4, 1.0}}, "absdiff", 1e-14));
    CHECK(arma::approx_equal(sc_real(quadriga_lib::spatial_correlation({1, 1, 2}, {}, {}, {}, -1.0), 2),
                             arma::mat{{1.0, 1.0}, {1.0, 1.0}}, "absdiff", 1e-14));
}

// Not usable as references: TS 38.101-4 v19.4.0 Table B.2.3.1.2-6 (the printed matrix is not symmetric) and
// B.2.3.2.2-4 (likely sign error in the text of block B)
TEST_CASE("spatial_correlation - Printed matrices of TS 38.101-4")
{
    // 3GPP TS 38.101-4 V19.4.0, Table B.2.3.2.2-2 (high spatial correlation, 1D cross-polarised array at the gNB),
    // alpha = beta = 0.9, gamma = 0.3, printed with 4 digits, without regularisation. The TS pair index is
    // i_ue + n_ue i_gnb with the antennas of one polarisation first: gNB p N1 N2 + n1 N2 + n2, UE q n_ue/2 + k.
    // Library order: polarisation first. 4(2,1,2)x2 case: gNB {2, 1, 2}, UE {1, 1, 2}
    const double ts_4x2[8][8] = {{1.0, 0.0, 0.9, 0.0, -0.3, 0.0, -0.27, 0.0},
                                 {0.0, 1.0, 0.0, 0.9, 0.0, 0.3, 0.0, 0.27},
                                 {0.9, 0.0, 1.0, 0.0, -0.27, 0.0, -0.3, 0.0},
                                 {0.0, 0.9, 0.0, 1.0, 0.0, 0.27, 0.0, 0.3},
                                 {-0.3, 0.0, -0.27, 0.0, 1.0, 0.0, 0.9, 0.0},
                                 {0.0, 0.3, 0.0, 0.27, 0.0, 1.0, 0.0, 0.9},
                                 {-0.27, 0.0, -0.3, 0.0, 0.9, 0.0, 1.0, 0.0},
                                 {0.0, 0.27, 0.0, 0.3, 0.0, 0.9, 0.0, 1.0}};
    // 2(1,1,2)x4 case: gNB {1, 1, 2}, UE {2, 1, 2}
    const double ts_2x4[8][8] = {{1.0, 0.9, 0.0, 0.0, -0.3, -0.27, 0.0, 0.0},
                                 {0.9, 1.0, 0.0, 0.0, -0.27, -0.3, 0.0, 0.0},
                                 {0.0, 0.0, 1.0, 0.9, 0.0, 0.0, 0.3, 0.27},
                                 {0.0, 0.0, 0.9, 1.0, 0.0, 0.0, 0.27, 0.3},
                                 {-0.3, -0.27, 0.0, 0.0, 1.0, 0.9, 0.0, 0.0},
                                 {-0.27, -0.3, 0.0, 0.0, 0.9, 1.0, 0.0, 0.0},
                                 {0.0, 0.0, 0.3, 0.27, 0.0, 0.0, 1.0, 0.9},
                                 {0.0, 0.0, 0.27, 0.3, 0.0, 0.0, 0.9, 1.0}};
    struct ts_case
    {
        const double (*R)[8];
        arma::uword M_bs, M_ue; // Antennas per polarisation in the first dimension
    };
    for (const ts_case &tc : {ts_case{ts_4x2, 2, 1}, ts_case{ts_2x4, 1, 2}})
    {
        const arma::uword n_bs = 2 * tc.M_bs, n_ue = 2 * tc.M_ue;
        const arma::mat R = sc_real(quadriga_lib::spatial_correlation({tc.M_bs, 1, 2}, {tc.M_ue, 1, 2}, 0.9, 0.9, 0.3), 8);
        auto lib_index = [&](arma::uword ts) // TS pair index to library pair index
        {
            const arma::uword ue = ts % n_ue, bs = ts / n_ue;
            const arma::uword lib_ue = ue / tc.M_ue + 2 * (ue % tc.M_ue), lib_bs = bs / tc.M_bs + 2 * (bs % tc.M_bs);
            return lib_ue + n_ue * lib_bs;
        };
        double err = 0.0;
        for (arma::uword i = 0; i < 8; ++i)
            for (arma::uword j = 0; j < 8; ++j)
                err = std::max(err, std::abs(R(lib_index(i), lib_index(j)) - tc.R[i][j]));
        CAPTURE(n_bs, n_ue);
        CHECK(err < 5e-5);
    }
}

TEST_CASE("spatial_correlation - input validation")
{
    using Catch::Matchers::Equals;
    const double NaN = arma::datum::nan, Inf = arma::datum::inf;
    REQUIRE_NOTHROW(quadriga_lib::spatial_correlation({4, 2, 2}, {1, 2, 2}, {1.0, 0.0}, {0.5}, -1.0));
    for (const char *name : {"bs_ports", "ut_ports"})
    {
        const std::string msg = "Input '" + std::string(name) + "' must hold at most 3 entries {M_P, N_P, P}, with P = 1 or 2.";
        auto call = [&](const quadriga_lib::uint_list &p)
        {
            return std::string(name) == "bs_ports" ? quadriga_lib::spatial_correlation(p, {}) : quadriga_lib::spatial_correlation({}, p);
        };
        REQUIRE_THROWS_WITH(call({1, 1, 3}), Equals(msg));
        REQUIRE_THROWS_WITH(call({1, 1, 1, 1}), Equals(msg));
    }
    for (const char *name : {"alpha", "beta"})
    {
        const std::string msg = "Input '" + std::string(name) + "' must be empty or hold 1 or 2 values in [0, 1].";
        auto call = [&](const quadriga_lib::double_list &x)
        {
            return std::string(name) == "alpha" ? quadriga_lib::spatial_correlation({2}, {2}, x) : quadriga_lib::spatial_correlation({2}, {2}, {}, x);
        };
        for (const std::vector<double> &x : std::vector<std::vector<double>>{{1.1}, {-0.1}, {NaN}, {0.5, Inf}, {0.1, 0.2, 0.3}})
            REQUIRE_THROWS_WITH(call(x), Equals(msg));
    }
    for (double g : {1.5, 1.01, -1.01, NaN, Inf})
        REQUIRE_THROWS_WITH(quadriga_lib::spatial_correlation({1, 1, 2}, {}, {}, {}, g), Equals("Input 'gamma' must be finite and in [-1, 1]."));
    const std::string many = "Inputs 'bs_ports' and 'ut_ports' must give at most 4096 port pairs.";
    REQUIRE_THROWS_WITH(quadriga_lib::spatial_correlation({16, 16, 2}, {16, 16}), Equals(many));
    REQUIRE_THROWS_WITH(quadriga_lib::spatial_correlation({4294967296ULL, 4294967296ULL, 2}, {}), Equals(many));
}
