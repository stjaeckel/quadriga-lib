// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Verification suite for quadriga_lib::calc_eigenvalues.
//
// Pins down: the mean covariance of a group of subcarriers and its side, the conjugation, all n_eig values with the
// zeros, their order, the groups and snapshots, the defaults, float, non-finite and very small entries, and the input
// validation.
// Oracles, independent of the function:
//  - H_k = U * S_k * V_k^H with one unitary U and different V_k and S_k: the Rx values are the means of S_k^2, as are
//    the Tx values of the transposed matrices
//  - G = [H_1, H_2] = U * D * W^H: the Rx values are D^2 / 2 and zeros, more than min(n_rx, n_tx) of them not zero
//  - small matrices with eigenvalues in closed form; matrices with orthogonal rows and columns
//  - the sum of the values is the mean squared Frobenius norm on both sides
// Tolerances: 1e-12 of the largest eigenvalue for double, 4 float epsilons of it for float.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_exception.hpp>

#include "quadriga_channel.hpp"
#include "qd_test_flags.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <functional>
#include <limits>
#include <stdexcept>
#include <vector>

using Catch::Matchers::Message;

namespace
{
    using cx = std::complex<double>;
    const double nan_ev = std::numeric_limits<double>::quiet_NaN();
    const double inf_ev = std::numeric_limits<double>::infinity();

    // Unitary matrix [n, n]: complex Givens rotations of all column pairs with angles that depend on 'seed'
    arma::cx_mat unitary(arma::uword n, double seed)
    {
        arma::cx_mat U(n, n, arma::fill::eye);
        for (arma::uword p = 0; p < n; ++p)
            for (arma::uword q = p + 1; q < n; ++q)
            {
                const double a = seed + 0.37 * double((p + 1) * (q + 2)), b = 1.1 * seed + 0.53 * double((p + 2) * (q + 1));
                const cx w = std::sin(a) * std::polar(1.0, b); // sin(a) can be negative, which std::polar does not allow
                for (arma::uword r = 0; r < n; ++r)
                {
                    const cx x = U(r, p), y = U(r, q);
                    U(r, p) = std::cos(a) * x - std::conj(w) * y;
                    U(r, q) = w * x + std::cos(a) * y;
                }
            }
        return U;
    }

    // U(:, 1:n) * diag(s) * V(:, 1:n)^H with n = length(s)
    arma::cx_mat compose(const arma::cx_mat &U, const arma::vec &s, const arma::cx_mat &V)
    {
        arma::cx_mat H(U.n_rows, V.n_rows, arma::fill::zeros);
        for (arma::uword t = 0; t < V.n_rows; ++t)
            for (arma::uword r = 0; r < U.n_rows; ++r)
                for (arma::uword i = 0; i < s.n_elem; ++i)
                    H(r, t) += U(r, i) * s(i) * std::conj(V(t, i));
        return H;
    }

    // H_k^T for all subcarriers
    arma::cx_cube transposed(const arma::cx_cube &H)
    {
        arma::cx_cube T(H.n_cols, H.n_rows, H.n_slices);
        for (arma::uword k = 0; k < H.n_slices; ++k)
            for (arma::uword t = 0; t < H.n_cols; ++t)
                for (arma::uword r = 0; r < H.n_rows; ++r)
                    T(t, r, k) = H(r, t, k);
        return T;
    }

    // Matrices without structure, different in all entries
    arma::cx_cube irregular(arma::uword n_rx, arma::uword n_tx, arma::uword n_carrier, double seed)
    {
        arma::cx_cube H(n_rx, n_tx, n_carrier);
        for (arma::uword i = 0; i < H.n_elem; ++i)
            H(i) = cx(std::sin(seed + 1.7 * double(i * i)), std::cos(2.0 * seed + 0.9 * double(i)));
        return H;
    }

    // The values of one group: each within 'tol' times the largest reference value, not negative, descending
    template <typename dtype>
    void check_values(const arma::Cube<dtype> &ev, arma::uword i_group, arma::uword i_snap, arma::vec ref, double tol = 1.0e-12)
    {
        std::sort(ref.begin(), ref.end(), std::greater<double>());
        REQUIRE(ev.n_rows == ref.n_elem);
        for (arma::uword i = 0; i < ref.n_elem; ++i)
        {
            INFO("value " << i << ", group " << i_group << ", snapshot " << i_snap);
            const double v = (double)ev(i, i_group, i_snap);
            CHECK(std::abs(v - ref(i)) <= tol * ref(0));
            CHECK(v >= 0.0);
            if (i != 0)
                CHECK(v <= (double)ev(i - 1, i_group, i_snap));
        }
    }
}

TEST_CASE("calc_eigenvalues - a common Rx basis gives the means of the squared singular values")
{
    struct sizes
    {
        arma::uword n_rx, n_tx, n_carrier;
        double scale;
        bool graded;
    };
    // 1e-10 in amplitude is -200 dB: the bound is relative to the largest eigenvalue. Graded: the squared singular
    // values span 24 orders of magnitude.
    for (const sizes z : {sizes{2, 4, 3, 1.0, false}, sizes{4, 6, 5, 1.0, false}, sizes{4, 6, 5, 1.0e-10, false},
                          sizes{24, 32, 2, 1.0, false}, sizes{64, 64, 2, 1.0, true}, sizes{128, 128, 1, 1.0, false}})
    {
        INFO(z.n_rx << " x " << z.n_tx << ", scale " << z.scale << ", graded " << z.graded);
        const arma::cx_mat U = unitary(z.n_rx, 0.4);
        arma::cx_cube H(z.n_rx, z.n_tx, z.n_carrier);
        arma::vec ref(z.n_rx, arma::fill::zeros);
        for (arma::uword k = 0; k < z.n_carrier; ++k)
        {
            arma::vec s(z.n_rx);
            for (arma::uword i = 0; i < z.n_rx; ++i) // Neither s nor the means are sorted
            {
                s(i) = z.scale * (1.0 + double((5 * i + 3 * k * (i + 1)) % 7) + 0.1 * double(i));
                if (z.graded)
                    s(i) *= std::pow(10.0, -12.0 * double((7 * i) % z.n_rx) / double(z.n_rx - 1));
                ref(i) += s(i) * s(i) / double(z.n_carrier);
            }
            H.slice(k) = compose(U, s, unitary(z.n_tx, 1.0 + 0.7 * double(k)));
        }
        const auto ev = quadriga_lib::calc_eigenvalues(std::vector<arma::cx_cube>{H}, z.n_carrier);
        REQUIRE(ev.n_cols == 1);
        REQUIRE(ev.n_slices == 1);
        check_values(ev, 0, 0, ref);
        check_values(quadriga_lib::calc_eigenvalues(std::vector<arma::cx_cube>{transposed(H)}, z.n_carrier, "tx"), 0, 0, ref);
    }
}

TEST_CASE("calc_eigenvalues - the mean over a group can have a higher rank than one matrix")
{
    // H_1 = (1, 0)^T, H_2 = (0, 1)^T
    arma::cx_cube H(2, 1, 2, arma::fill::zeros);
    H(0, 0, 0) = H(1, 0, 1) = 1.0;
    std::vector<arma::cx_cube> h{H}, h_t{transposed(H)};
    check_values(quadriga_lib::calc_eigenvalues(h, 2), 0, 0, {0.5, 0.5});
    check_values(quadriga_lib::calc_eigenvalues(h, 2, "tx"), 0, 0, {1.0});
    check_values(quadriga_lib::calc_eigenvalues(h_t, 2), 0, 0, {1.0});
    check_values(quadriga_lib::calc_eigenvalues(h_t, 2, "tx"), 0, 0, {0.5, 0.5});

    // [H_1, H_2] = U(:, 1:4) * diag(d) * W^H: 4 of the 6 values are not zero, but min(n_rx, n_tx) = 2
    const arma::vec d{1.5, 4.0, 0.5, 3.0};
    const arma::cx_mat G = compose(unitary(6, 0.9), d, unitary(4, 2.3));
    H.set_size(6, 2, 2);
    H.slice(0) = G.cols(0, 1);
    H.slice(1) = G.cols(2, 3);
    h[0] = H, h_t[0] = transposed(H);
    const arma::vec ref{1.125, 8.0, 0.125, 4.5, 0.0, 0.0};
    const auto ev = quadriga_lib::calc_eigenvalues(h, 2);
    check_values(ev, 0, 0, ref);
    check_values(quadriga_lib::calc_eigenvalues(h_t, 2, "tx"), 0, 0, ref);
}

TEST_CASE("calc_eigenvalues - the covariance uses the conjugate transpose")
{
    arma::cx_cube H(2, 2, 1, arma::fill::zeros);
    H(0, 0, 0) = H(1, 1, 0) = 1.0;
    H(0, 1, 0) = cx(0.0, 1.0);
    const std::vector<arma::cx_cube> h{H};
    const arma::vec ref{0.5 * (3.0 + std::sqrt(5.0)), 0.5 * (3.0 - std::sqrt(5.0))};
    check_values(quadriga_lib::calc_eigenvalues(h, 1), 0, 0, ref);
    check_values(quadriga_lib::calc_eigenvalues(h, 1, "tx"), 0, 0, ref);
}

TEST_CASE("calc_eigenvalues - both sides have the same non-zero values for one subcarrier")
{
    const std::vector<arma::cx_cube> h{irregular(4, 2, 3, 0.3)};
    const auto ev_rx = quadriga_lib::calc_eigenvalues(h, 1), ev_tx = quadriga_lib::calc_eigenvalues(h, 1, "tx");
    REQUIRE((ev_rx.n_rows == 4 && ev_rx.n_cols == 3 && ev_rx.n_slices == 1));
    REQUIRE((ev_tx.n_rows == 2 && ev_tx.n_cols == 3 && ev_tx.n_slices == 1));
    for (arma::uword k = 0; k < 3; ++k)
    {
        // H^H * H = [[a, b], [b*, d]] has the eigenvalues (a + d) / 2 ± sqrt((a - d)^2 / 4 + |b|^2)
        double a = 0.0, d = 0.0;
        cx b = 0.0;
        for (arma::uword r = 0; r < 4; ++r)
        {
            a += std::norm(h[0](r, 0, k)), d += std::norm(h[0](r, 1, k));
            b += std::conj(h[0](r, 0, k)) * h[0](r, 1, k);
        }
        const double m = 0.5 * (a + d), g = std::sqrt(0.25 * (a - d) * (a - d) + std::norm(b));
        check_values(ev_tx, k, 0, {m + g, m - g});
        check_values(ev_rx, k, 0, {m + g, m - g, 0.0, 0.0});
        check_values(ev_rx, k, 0, {ev_tx(0, k, 0), ev_tx(1, k, 0), 0.0, 0.0});
    }
}

TEST_CASE("calc_eigenvalues - power, rank 1, equal eigenvalues and zeros")
{
    // The sum of the values is the mean squared Frobenius norm
    for (const bool tx_side : {false, true})
        for (const arma::uword group_size : {1, 2, 6})
        {
            const std::vector<arma::cx_cube> h{irregular(3, 5, 6, 0.8), irregular(3, 5, 6, 2.1)};
            const auto ev = quadriga_lib::calc_eigenvalues(h, group_size, qdt_flags({{"tx", tx_side}}));
            REQUIRE((ev.n_rows == (tx_side ? 5 : 3) && ev.n_cols == 6 / group_size && ev.n_slices == 2));
            for (arma::uword s = 0; s < 2; ++s)
                for (arma::uword g = 0; g < ev.n_cols; ++g)
                {
                    double power = 0.0, sum = 0.0;
                    for (arma::uword k = g * group_size; k < (g + 1) * group_size; ++k)
                        for (arma::uword i = 0; i < 15; ++i)
                            power += std::norm(h[s](i % 3, i / 3, k)) / double(group_size);
                    for (arma::uword i = 0; i < ev.n_rows; ++i)
                        sum += ev(i, g, s);
                    CHECK(std::abs(sum - power) <= 1.0e-12 * power);
                }
        }

    // Rank 1, the same matrix on all subcarriers: one value, the power
    arma::cx_cube H(3, 4, 2);
    for (arma::uword i = 0; i < H.n_elem; ++i)
        H(i) = std::polar(double(1 + i % 3), 0.4 * double(i % 3)) * std::polar(double(2 + (i / 3) % 4), 1.3 * double((i / 3) % 4));
    const double power = (1.0 + 4.0 + 9.0) * (4.0 + 9.0 + 16.0 + 25.0);
    check_values(quadriga_lib::calc_eigenvalues(std::vector<arma::cx_cube>{H}, 2), 0, 0, {power, 0.0, 0.0});
    check_values(quadriga_lib::calc_eigenvalues(std::vector<arma::cx_cube>{H}, 2, "tx"), 0, 0, {power, 0.0, 0.0, 0.0});

    // Equal eigenvalues: scaled unitary matrices
    H.set_size(5, 5, 2);
    H.slice(0) = compose(unitary(5, 0.2), arma::vec(5, arma::fill::value(3.0)), unitary(5, 1.9));
    H.slice(1) = compose(unitary(5, 2.8), arma::vec(5, arma::fill::value(1.0)), unitary(5, 0.6));
    for (const bool tx_side : {false, true})
        check_values(quadriga_lib::calc_eigenvalues(std::vector<arma::cx_cube>{H}, 2, qdt_flags({{"tx", tx_side}})), 0, 0,
                     arma::vec(5, arma::fill::value(5.0)));

    // Zero matrix: exactly 0
    H.zeros();
    for (const bool tx_side : {false, true})
        for (const double v : quadriga_lib::calc_eigenvalues(std::vector<arma::cx_cube>{H}, 0, qdt_flags({{"tx", tx_side}})))
            CHECK(v == 0.0);
}

TEST_CASE("calc_eigenvalues - groups, snapshots and defaults")
{
    // Rows 1 and 2 use columns 1 and 3 only: the Rx values are the mean powers of the two entries, and so are the Tx
    // values, with a third value of 0. The powers differ between all subcarriers and snapshots.
    auto power = [](arma::uword i, arma::uword k, arma::uword s)
    { return i == 0 ? 1.0 + double(k) + 100.0 * double(s) : 2.0 + 0.1 * double(k * k) + 150.0 * double(s == 1); };
    std::vector<arma::cx_cube> h(3);
    for (arma::uword s = 0; s < 3; ++s)
    {
        h[s].zeros(2, 3, 24);
        for (arma::uword k = 0; k < 24; ++k)
            h[s](0, 0, k) = std::polar(std::sqrt(power(0, k, s)), double(k)), h[s](1, 2, k) = -std::sqrt(power(1, k, s));
    }
    for (const bool tx_side : {false, true})
        for (const arma::uword group_size : {0, 1, 12})
        {
            const arma::uword n_sc = (group_size == 0) ? 24 : group_size;
            const auto ev = quadriga_lib::calc_eigenvalues(h, group_size, qdt_flags({{"tx", tx_side}}));
            REQUIRE((ev.n_cols == 24 / n_sc && ev.n_slices == 3));
            for (arma::uword s = 0; s < 3; ++s)
                for (arma::uword g = 0; g < ev.n_cols; ++g)
                {
                    arma::vec ref(tx_side ? 3 : 2, arma::fill::zeros);
                    for (arma::uword k = g * n_sc; k < (g + 1) * n_sc; ++k)
                        ref(0) += power(0, k, s) / double(n_sc), ref(1) += power(1, k, s) / double(n_sc);
                    check_values(ev, g, s, ref);
                }
        }

    // Defaults: 12 subcarriers per group, Rx side
    const auto ev = quadriga_lib::calc_eigenvalues(h);
    REQUIRE((ev.n_rows == 2 && ev.n_cols == 2 && ev.n_slices == 3));
    CHECK(arma::approx_equal(ev, quadriga_lib::calc_eigenvalues(h, 12, {}), "absdiff", 1.0e-10));
    CHECK(ev(0, 0, 0) > 0.0);
}

TEST_CASE("calc_eigenvalues - float agrees with double")
{
    const arma::cx_cube H = irregular(6, 2, 4, 1.4);
    arma::Cube<std::complex<float>> H_f(6, 2, 4);
    arma::cx_cube H_d(6, 2, 4);
    for (arma::uword i = 0; i < H.n_elem; ++i)
        H_f(i) = std::complex<float>(H(i)), H_d(i) = cx(H_f(i));
    const double eps = (double)std::numeric_limits<float>::epsilon();
    for (const bool tx_side : {false, true})
        for (const arma::uword group_size : {1, 2, 4})
        {
            const arma::fcube ev_f = quadriga_lib::calc_eigenvalues(std::vector<arma::Cube<std::complex<float>>>{H_f}, group_size, qdt_flags({{"tx", tx_side}}));
            const arma::cube ev_d = quadriga_lib::calc_eigenvalues(std::vector<arma::cx_cube>{H_d}, group_size, qdt_flags({{"tx", tx_side}}));
            REQUIRE(arma::size(ev_f) == arma::size(ev_d));
            for (arma::uword g = 0; g < ev_d.n_cols; ++g)
            {
                CHECK(ev_d(0, g, 0) > 0.0);
                check_values(ev_f, g, 0, ev_d.slice(0).col(g), 4.0 * eps);
            }
        }
}

TEST_CASE("calc_eigenvalues - a non-finite entry affects only its group")
{
    for (const arma::uword n_rx : {3, 6}) // 6 x 2 with two subcarriers has more Rx ports than stacked columns
        for (const bool tx_side : {false, true})
            for (const cx bad : {cx(nan_ev, 0.0), cx(0.0, nan_ev), cx(inf_ev, 0.0), cx(1.0, -inf_ev), cx(inf_ev, nan_ev)})
            {
                std::vector<arma::cx_cube> h{irregular(n_rx, 2, 6, 0.1), irregular(n_rx, 2, 6, 0.6)};
                const auto clean = quadriga_lib::calc_eigenvalues(h, 2, qdt_flags({{"tx", tx_side}}));
                h[1](n_rx - 1, 1, 3) = bad; // Group 1 of snapshot 1
                const auto ev = quadriga_lib::calc_eigenvalues(h, 2, qdt_flags({{"tx", tx_side}}));
                REQUIRE(arma::size(ev) == arma::size(clean));
                for (arma::uword s = 0; s < 2; ++s)
                    for (arma::uword g = 0; g < 3; ++g)
                        if (s == 1 && g == 1)
                            for (arma::uword i = 0; i < ev.n_rows; ++i)
                                CHECK(std::isnan(ev(i, g, s)));
                        else
                            check_values(ev, g, s, clean.slice(s).col(g));
            }

    // Also without any other entry, and for float
    arma::Cube<std::complex<float>> H_f(1, 1, 1);
    H_f(0) = std::numeric_limits<float>::quiet_NaN();
    CHECK(std::isnan(quadriga_lib::calc_eigenvalues(std::vector<arma::Cube<std::complex<float>>>{H_f}, 1)(0)));
}

TEST_CASE("calc_eigenvalues - float input is computed in double precision")
{
    // H = [[1, 1], [1, 1 + d]] with d = 2^-12: the smaller eigenvalue of H * H^H is about d^2 / 4, 4e-9 of the larger
    // one. A covariance rounded to float would err by about 2e-7 of the larger one.
    arma::Cube<std::complex<float>> H_f(2, 2, 1, arma::fill::ones);
    H_f(1, 1, 0) = 1.0f + std::ldexp(1.0f, -12);
    arma::cx_cube H_d(2, 2, 1);
    for (arma::uword i = 0; i < 4; ++i)
        H_d(i) = cx(H_f(i));
    for (const bool tx_side : {false, true})
    {
        const arma::fcube ev_f = quadriga_lib::calc_eigenvalues(std::vector<arma::Cube<std::complex<float>>>{H_f}, 1, qdt_flags({{"tx", tx_side}}));
        const arma::cube ev_d = quadriga_lib::calc_eigenvalues(std::vector<arma::cx_cube>{H_d}, 1, qdt_flags({{"tx", tx_side}}));
        const double d = std::ldexp(1.0, -12), small = 0.25 * d * d; // Leading term of the smaller eigenvalue
        CHECK(std::abs(ev_d(1) - small) <= 0.01 * small);
        CHECK(std::abs((double)ev_f(1) - ev_d(1)) <= 1.0e-5 * ev_d(1));
    }
}

TEST_CASE("calc_eigenvalues - powers below the range of double are not negative")
{
    // The squares of these entries are subnormal or 0: the values lose their accuracy, but stay finite and >= 0
    for (const arma::uword n_rx : {5, 16}) // 16 x 16 needs rotations of subnormal elements
        for (const double scale : {1.0e-155, 1.0e-160, 3.0e-162, 1.0e-162, 1.0e-165, 1.0e-170, 1.0e-300})
            for (const bool mixed : {false, true})
                for (const bool tx_side : {false, true})
                {
                    INFO(n_rx << " Rx, scale " << scale << ", mixed " << mixed);
                    arma::cx_cube H = irregular(n_rx, n_rx == 5 ? 4 : 16, 2, 0.7);
                    H *= scale;
                    if (mixed)
                        H(2, 1, 0) = cx(2.0, 1.0); // One large entry: the only eigenvalue that is not negligible is 5 / 2
                    const auto ev = quadriga_lib::calc_eigenvalues(std::vector<arma::cx_cube>{H}, 2, qdt_flags({{"tx", tx_side}}));
                    arma::vec ref(H.n_rows == 5 && tx_side ? 4 : H.n_rows, arma::fill::zeros);
                    ref(0) = mixed ? 2.5 : double(H.n_elem) * scale * scale; // Upper limit of all eigenvalues without the large entry
                    if (mixed)
                        check_values(ev, 0, 0, ref);
                    else
                    {
                        // The values keep the power: their sum is the mean squared Frobenius norm. The squares are rounded
                        // to steps of 5e-324 (with FMA, perhaps differently from the library); the bound allows about 20 steps.
                        double power = 0.0, sum = 0.0;
                        for (const cx h : H)
                            power += h.real() * h.real() + h.imag() * h.imag();
                        power *= 0.5;
                        for (const double v : ev)
                        {
                            CHECK((v >= 0.0 && v <= ref(0) + 1.0e-300));
                            sum += v;
                        }
                        CHECK(std::abs(sum - power) <= 1.0e-12 * power + 1.0e-322);
                    }
                }
}

TEST_CASE("calc_eigenvalues - input validation")
{
    const std::vector<arma::cx_cube> h(3, irregular(2, 3, 12, 0.5));
    arma::cube ev;
    REQUIRE_NOTHROW(ev = quadriga_lib::calc_eigenvalues(h));
    CHECK((ev.n_rows == 2 && ev.n_cols == 1 && ev.n_slices == 3));

    SECTION("empty hmat")
    {
        const auto error = Message("Input 'hmat' cannot be empty.");
        CHECK_THROWS_MATCHES(quadriga_lib::calc_eigenvalues(std::vector<arma::cx_cube>()), std::invalid_argument, error);
        for (const arma::cx_cube &H : {arma::cx_cube(), arma::cx_cube(0, 3, 12), arma::cx_cube(2, 0, 12), arma::cx_cube(2, 3, 0)})
            for (const arma::uword group_size : {0, 12})
                CHECK_THROWS_MATCHES(quadriga_lib::calc_eigenvalues(std::vector<arma::cx_cube>{H, H}, group_size),
                                     std::invalid_argument, error);
    }
    SECTION("snapshots of different sizes")
    {
        for (const arma::cx_cube &H : {arma::cx_cube(), arma::cx_cube(3, 2, 12), arma::cx_cube(2, 3, 24), arma::cx_cube(2, 4, 12)})
        {
            auto bad = h;
            bad[2] = H;
            CHECK_THROWS_MATCHES(quadriga_lib::calc_eigenvalues(bad), std::invalid_argument,
                                 Message("Snapshot 2: Input 'hmat' must have the same size as the first snapshot."));
        }
    }
    SECTION("group_size")
    {
        for (const arma::uword group_size : {arma::uword(5), arma::uword(24), std::numeric_limits<arma::uword>::max()})
            CHECK_THROWS_MATCHES(quadriga_lib::calc_eigenvalues(h, group_size), std::invalid_argument,
                                 Message("Input 'group_size' must divide the number of subcarriers in 'hmat'."));
    }
    SECTION("flags")
    {
        CHECK_THROWS_MATCHES(quadriga_lib::calc_eigenvalues(h, 12, "nosuchflag"), std::invalid_argument,
                             Message("Input 'flags' has the unknown flag 'nosuchflag'; allowed: 'tx'."));
    }
}
