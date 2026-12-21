// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Verification suite for quadriga_lib::calc_capacity (equal power, water-filling, DPC and the linear precoders).
//
// Pins down: the SNR conventions (fixed SNR on the channels as given or, with "normalize", normalized per Rx node and
// snapshot, actual SNR from the Tx power, the bandwidth and the noise figure), the factor 1/n_tx of equal power, the
// side of the channel matrix, water-filling, the interference of other Tx nodes (isotropic, interference-aware and
// "blind"), the slices and groups of the five-row channel index, the two overloads and both precisions, parallel and
// serial runs, and the input validation; DPC: the sum capacity, the shares in the encoding order, "blind" (BC
// covariances) and "steered" (the interferer's DPC covariance); MRT, ZF and RZF: the precoders, the power per stream,
// joint decoding of the streams of an Rx node, ZF that cannot zero-force (NaN), users with a zero channel, "steered"
// with the precoder covariance.
// Oracles, independent of the function:
//  - one-path (frequency-flat) channels, so that the normalization over the carriers is the plain mean of |h|^2
//  - SISO: log2(1 + rho |h|^2 / (1 + sum rho' |g|^2)); orthogonal rows or columns (DFT): min(n_r, n_t) streams of
//    equal gain; rank one a b^H: log2(1 + rho n_r) with unit-modulus a, b
//  - water-filling over two eigenvalues in closed form; 2x2 log-determinants and eigenvalues in closed form
//  - rho = 10^((P - N) / 10) with N = -174 + 10 log10(B) + NF in dBm, written out here
//  - DPC: two single-antenna users in closed form (checked by brute force), the scalar broadcast channel, users with
//    orthogonal channels (joint water-filling), single-user and cooperative water-filling as bounds, one user equals
//    water-filling, a fixed overloaded group against an independent numpy reference run
//  - linear precoders: orthogonal users (all modes equal DPC), one user (all equal MRT), ZF on a scaled identity, a
//    draw of users with two antennas under interference against an independent numpy evaluation; the orderings
//    ZF, MRT <= RZF on fixed draws from raw std::mt19937 output, which the numpy evaluation confirmed (they are not
//    theorems), and linear <= DPC; RZF of a group with two equal channels against an mpmath evaluation (50 digits)
// Tolerances: closed forms 1e-10 relative (double, only rounding enters); comparisons through freq_response, which
// computes in single precision, 1e-5 relative; float against double 1e-4 relative; DPC sums by its stop rule (below
// the optimum by at most 1e-5 of it plus 1e-9 bit), DPC that converges in its first step (one user, orthogonal users,
// two users with as many Tx antennas) 1e-10.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_exception.hpp>

#include "quadriga_lib.hpp"

#include <cmath>
#include <complex>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using Catch::Matchers::Message;

namespace
{
    using cx = std::complex<double>;
    using chan_t = quadriga_lib::channel<double>;
    const double inf_cap = std::numeric_limits<double>::infinity();
    const double nan_cap = std::numeric_limits<double>::quiet_NaN();

    // Channel with one path of delay 0 and the matrix H [n_rx, n_tx] in each snapshot
    chan_t cap_flat(const std::vector<arma::cx_mat> &H)
    {
        chan_t c;
        for (const auto &h : H)
        {
            arma::cx_cube co(h.n_rows, h.n_cols, 1);
            co.slice(0) = h;
            c.coeff.push_back(co);
            c.delay.push_back(arma::cube(1, 1, 1, arma::fill::zeros));
        }
        return c;
    }

    // Frequency responses of a one-path channel: H at each of n_carrier carriers, per snapshot
    std::vector<arma::cx_cube> cap_flat_h(const std::vector<arma::cx_mat> &H, arma::uword n_carrier)
    {
        std::vector<arma::cx_cube> out;
        for (const auto &h : H)
        {
            arma::cx_cube c(h.n_rows, h.n_cols, n_carrier);
            for (arma::uword k = 0; k < n_carrier; ++k)
                c.slice(k) = h;
            out.push_back(c);
        }
        return out;
    }

    arma::cx_mat cap_scalar(cx h)
    {
        arma::cx_mat m(1, 1);
        m(0, 0) = h;
        return m;
    }

    // SNR from the Tx power in dBm, the bandwidth in Hz and the noise figure in dB
    double cap_rho(double P_dBm, double B, double NF)
    {
        return std::pow(10.0, (P_dBm - (-174.0 + 10.0 * std::log10(B) + NF)) / 10.0);
    }

    arma::cx_mat cap_dft(arma::uword n)
    {
        arma::cx_mat F(n, n);
        for (arma::uword r = 0; r < n; ++r)
            for (arma::uword c = 0; c < n; ++c)
                F(r, c) = std::polar(1.0, -2.0 * arma::datum::pi * double(r * c) / double(n));
        return F;
    }

    // log2 det of a 2x2 Hermitian matrix
    double cap_logdet2(const arma::cx_mat &M)
    {
        return std::log2((M(0, 0) * M(1, 1) - M(0, 1) * M(1, 0)).real());
    }

    // Eigenvalues of a 2x2 matrix with real, non-negative eigenvalues (e.g. a product of two Hermitian positive
    // definite matrices), from its trace and determinant, largest first
    void cap_eig2(const arma::cx_mat &M, double &l1, double &l2)
    {
        const double t = (M(0, 0) + M(1, 1)).real(), d = (M(0, 0) * M(1, 1) - M(0, 1) * M(1, 0)).real();
        const double s = std::sqrt(std::max(t * t - 4.0 * d, 0.0));
        l1 = 0.5 * (t + s), l2 = 0.5 * (t - s);
    }

    // Eigenvalues l1 >= l2 and unit eigenvectors (columns of U) of a 2x2 Hermitian matrix M with M(0, 1) != 0:
    // (M - l I) [M(0, 1); l - M(0, 0)] = 0
    void cap_eigvec2(const arma::cx_mat &M, double &l1, double &l2, arma::cx_mat &U)
    {
        cap_eig2(M, l1, l2);
        U.set_size(2, 2);
        const double l[2] = {l1, l2};
        for (int i = 0; i < 2; ++i)
        {
            U(0, i) = M(0, 1), U(1, i) = l[i] - M(0, 0);
            U.col(i) /= arma::norm(U.col(i));
        }
    }

    // log2 det of a 3x3 Hermitian matrix (cofactor expansion)
    double cap_logdet3(const arma::cx_mat &M)
    {
        const cx d = M(0, 0) * (M(1, 1) * M(2, 2) - M(1, 2) * M(2, 1)) - M(0, 1) * (M(1, 0) * M(2, 2) - M(1, 2) * M(2, 0)) +
                     M(0, 2) * (M(1, 0) * M(2, 1) - M(1, 1) * M(2, 0));
        return std::log2(d.real());
    }

    // Water-filling over two stream gains l1 >= l2 > 0 with the total power P; returns the capacity, sets the powers
    double cap_wf2(double l1, double l2, double P, double &p1, double &p2)
    {
        const double mu = 0.5 * (P + 1.0 / l1 + 1.0 / l2);
        if (mu > 1.0 / l2)
        {
            p1 = mu - 1.0 / l1, p2 = mu - 1.0 / l2;
            return std::log2(mu * l1) + std::log2(mu * l2);
        }
        p1 = P, p2 = 0.0;
        return std::log2(1.0 + P * l1);
    }

    // Channel index columns {tx, rx, freq, link, serving}
    arma::umat cap_ind(const std::vector<std::vector<arma::uword>> &cols)
    {
        arma::umat ind(5, cols.size());
        for (arma::uword c = 0; c < cols.size(); ++c)
            for (arma::uword r = 0; r < 5; ++r)
                ind(r, c) = cols[c][r];
        return ind;
    }

    // Frequency responses of one-path channels with delay 0 (cap_flat), exactly in double: H at each carrier
    std::vector<std::vector<arma::cx_cube>> cap_hm(const std::vector<chan_t> &ch, arma::uword n_carrier)
    {
        std::vector<std::vector<arma::cx_cube>> out;
        for (const auto &c : ch)
        {
            std::vector<arma::cx_mat> H;
            for (const auto &co : c.coeff)
                H.push_back(co.slice(0));
            out.push_back(cap_flat_h(H, n_carrier));
        }
        return out;
    }

    // Rates of one-path channels from both overloads: they agree within the single precision of freq_response, which
    // the channel overload uses; the frequency-response overload is exact in double and returned
    arma::cube cap_rate(const std::vector<chan_t> &ch, arma::uword n_carrier, double B, const quadriga_lib::flag_list &flags,
                        const arma::umat &ind, const quadriga_lib::double_list &snr, const quadriga_lib::double_list &P,
                        double NF = 9.0)
    {
        const arma::vec grid = arma::linspace(-0.4, 0.4, n_carrier);
        const arma::cube a = quadriga_lib::calc_capacity(ch, grid, B, flags, ind, snr, P, NF);
        const arma::cube b = quadriga_lib::calc_capacity(cap_hm(ch, n_carrier), B, flags, ind, snr, P, NF);
        REQUIRE(arma::size(a) == arma::size(b));
        CHECK(arma::approx_equal(a, b, "absdiff", 1e-6 * std::max(1.0, arma::abs(b).max())));
        return b;
    }

    bool cap_close(double a, double b, double rel)
    {
        return std::abs(a - b) <= rel * std::max(1.0, std::abs(b));
    }

    // Random matrix [n_r, n_t] with entries of magnitude about 'scale', from a seeded generator
    arma::cx_mat cap_rand(arma::uword n_r, arma::uword n_t, std::mt19937 &gen, double scale = 1.0)
    {
        std::normal_distribution<double> nd;
        arma::cx_mat H(n_r, n_t);
        for (auto &x : H)
            x = scale * cx(nd(gen), nd(gen));
        return H;
    }

    // A 2x3 serving channel of Tx node 0 and a 2x2 interferer of Tx node 1 at one Rx node, actual-mode magnitudes
    const arma::cx_mat &cap_H23()
    {
        static const arma::cx_mat H = 1e-6 * arma::cx_mat({{cx(1.2, 0.3), cx(-0.4, 0.9), cx(0.2, -0.7)},
                                                           {cx(0.5, -1.1), cx(0.8, 0.1), cx(-0.9, 0.4)}});
        return H;
    }
    const arma::cx_mat &cap_G22()
    {
        static const arma::cx_mat G = 1e-6 * arma::cx_mat({{cx(0.7, -0.2), cx(0.3, 0.6)},
                                                           {cx(-0.5, 0.4), cx(0.9, 0.0)}});
        return G;
    }
    const arma::umat &cap_ind_two()
    {
        static const arma::umat ind = cap_ind({{0, 0, 0, 0, 0}, {1, 0, 0, 1, 0}});
        return ind;
    }
} // namespace

TEST_CASE("calc_capacity - SISO capacity with a fixed and the actual SNR")
{
    const cx h(3e-6, -4e-6); // |h|^2 = 2.5e-11
    const std::vector<chan_t> ch = {cap_flat({cap_scalar(h)})};
    const double B = 1e6;

    auto check_all = [](const arma::cube &rate, double ref)
    {
        REQUIRE(arma::size(rate) == arma::size(3, 1, 1));
        for (double r : rate)
            CHECK(cap_close(r, ref, 1e-10));
    };

    // Fixed SNR with "normalize": the channel is normalized to unit gain, rho = 10 dB by default
    check_all(cap_rate(ch, 3, B, "normalize", {}, {}, {}), std::log2(11.0));
    check_all(cap_rate(ch, 3, B, "normalize", {}, {7.0}, {}), std::log2(1.0 + std::pow(10.0, 0.7)));
    check_all(quadriga_lib::calc_capacity(cap_hm(ch, 3), NAN, {"waterfill", "normalize"}, {}, {7.0}),
              std::log2(1.0 + std::pow(10.0, 0.7)));

    // Actual SNR: rho |h|^2 with the noise of the bandwidth and the noise figure
    check_all(cap_rate(ch, 3, B, {}, {}, {}, {20.0}), std::log2(1.0 + cap_rho(20.0, B, 9.0) * std::norm(h)));
    check_all(cap_rate(ch, 3, B, {"waterfill"}, {}, {}, {20.0}, 7.0), std::log2(1.0 + cap_rho(20.0, B, 7.0) * std::norm(h)));
}

TEST_CASE("calc_capacity - equal power and water-filling on orthogonal and rank-one channels")
{
    // Fixed SNR 10 dB; all entries have unit magnitude, so the normalization does not change the channels
    const arma::cx_mat F = cap_dft(4);
    const arma::cx_mat H24 = F.rows(0, 1), H42 = F.cols(0, 1);
    const arma::cx_vec a = {cx(1, 0), cx(0, 1), cx(-1, 0)};
    const arma::cx_vec b = {cx(1, 0), std::polar(1.0, 0.3), std::polar(1.0, -1.1), cx(0, -1)};
    const arma::cx_mat H34 = a * b.t();
    auto rate = [](const arma::cx_mat &H, const quadriga_lib::flag_list &f)
    {
        const arma::cube r = cap_rate({cap_flat({H})}, 2, 1e6, f, {}, {10.0}, {});
        REQUIRE(arma::size(r) == arma::size(2, 1, 1));
        return r(1, 0, 0);
    };

    // Equal power: rho / n_t per antenna; H H^H = 4 I (2x4) and H^H H = 4 I (4x2)
    CHECK(cap_close(rate(H24, {}), 2.0 * std::log2(1.0 + 10.0), 1e-10));
    CHECK(cap_close(rate(H42, {}), 2.0 * std::log2(1.0 + 10.0 * 4.0 / 2.0), 1e-10));
    CHECK(cap_close(rate(H34, {}), std::log2(1.0 + 10.0 * 3.0), 1e-10));

    // Water-filling: the same on 4x2 (all streams equal), beamforming gain on 2x4 and rank one
    CHECK(cap_close(rate(H24, "waterfill"), 2.0 * std::log2(1.0 + 5.0 * 4.0), 1e-10));
    CHECK(cap_close(rate(H42, "waterfill"), 2.0 * std::log2(1.0 + 10.0 * 4.0 / 2.0), 1e-10));
    CHECK(cap_close(rate(H34, "waterfill"), std::log2(1.0 + 10.0 * 12.0), 1e-10));
}

TEST_CASE("calc_capacity - water-filling over two streams in closed form")
{
    // H = diag(1, 0.5) with phases: stream gains 1 and 0.25
    arma::cx_mat H(2, 2, arma::fill::zeros);
    H(0, 0) = std::polar(1.0, 0.4), H(1, 1) = std::polar(0.5, -1.2);
    const std::vector<chan_t> ch = {cap_flat({H})};
    double p1, p2;
    for (const double snr : {10.0, -5.0}) // Both streams active; one stream only (rho < 1/0.25 - 1/1)
    {
        const double rho = std::pow(10.0, snr / 10.0);
        const double wf = cap_wf2(1.0, 0.25, rho, p1, p2);
        CHECK((p2 > 0.0) == (snr > 0.0));
        CHECK(cap_close(cap_rate(ch, 1, 1e6, {"waterfill"}, {}, {snr}, {})(0, 0, 0), wf, 1e-10));
        const double eq = std::log2(1.0 + rho / 2.0) + std::log2(1.0 + rho * 0.25 / 2.0);
        CHECK(cap_close(cap_rate(ch, 1, 1e6, {}, {}, {snr}, {})(0, 0, 0), eq, 1e-10));
    }

    // Water-filling is at least equal power, on random 3x4 and 4x3 channels
    std::mt19937 gen(11);
    for (int i = 0; i < 4; ++i)
    {
        const std::vector<std::vector<arma::cx_cube>> h = {cap_flat_h({cap_rand(3 + i % 2, 4 - i % 2, gen)}, 1)};
        const double eq = quadriga_lib::calc_capacity(h, NAN, {}, {}, {3.0 * i})(0, 0, 0);
        const double wf = quadriga_lib::calc_capacity(h, NAN, {"waterfill"}, {}, {3.0 * i})(0, 0, 0);
        CHECK(eq > 0.5);
        CHECK(wf >= eq - 1e-12);
    }
}

TEST_CASE("calc_capacity - a fixed SNR applies to the channels as given")
{
    // rho = 10 at 10 dB on the channels as given; "normalize" divides them by the RMS gain of the serving channel
    using hm_t = std::vector<std::vector<arma::cx_cube>>;
    auto rate = [](const std::vector<arma::cx_mat> &H, const quadriga_lib::flag_list &f)
    { return quadriga_lib::calc_capacity(hm_t{cap_flat_h(H, 1)}, NAN, f, {}, {10.0}); };
    arma::cx_mat ones(2, 2);
    ones.fill(cx(1.0, 0.0));
    const arma::cx_mat eye = arma::eye<arma::cx_mat>(2, 2); // Mean |h|^2 = 0.5
    CHECK(cap_close(rate({ones}, {})(0, 0, 0), std::log2(21.0), 1e-10));
    CHECK(cap_close(rate({eye}, {})(0, 0, 0), 2.0 * std::log2(6.0), 1e-10));
    CHECK(cap_close(rate({ones}, "normalize")(0, 0, 0), std::log2(21.0), 1e-10));
    CHECK(cap_close(rate({eye}, "normalize")(0, 0, 0), 2.0 * std::log2(11.0), 1e-10));

    // IID Rayleigh, 4000 draws: Telatar's ergodic capacities at 10 dB, 2.907 (1x1) and 5.55 (2x2), within the Monte
    // Carlo spread (about 0.03); with "normalize", each 1x1 draw gives the AWGN value log2(11)
    std::mt19937 gen(5);
    for (const arma::uword n : {1, 2})
    {
        std::vector<arma::cx_mat> H;
        for (int i = 0; i < 4000; ++i)
            H.push_back(cap_rand(n, n, gen, std::sqrt(0.5)));
        const arma::cube r = rate(H, {});
        REQUIRE(r.n_cols == 4000);
        CHECK(std::abs(arma::mean(arma::vectorise(r)) - (n == 1 ? 2.907 : 5.55)) < (n == 1 ? 0.05 : 0.08));
        if (n == 1)
            CHECK(arma::approx_equal(rate(H, "normalize"), arma::cube(1, 4000, 1, arma::fill::value(std::log2(11.0))),
                                     "absdiff", 1e-10));
    }
}

TEST_CASE("calc_capacity - \"normalize\" normalizes per Rx node and snapshot")
{
    // The power of the channel changes over the snapshots; with "normalize", the rate does not
    const arma::cx_mat H0 = {{cx(0.9, 0.2), cx(-0.3, 0.5)}, {cx(0.1, -0.7), cx(0.6, 0.4)}};
    const std::vector<double> g = {1.0, 0.01, 30.0};
    std::vector<arma::cx_mat> Hs;
    for (double x : g)
        Hs.push_back(x * H0);
    const arma::cube one = cap_rate({cap_flat({H0})}, 1, 1e6, {"waterfill", "normalize"}, {}, {}, {});
    const arma::cube three = cap_rate({cap_flat(Hs)}, 1, 1e6, {"waterfill", "normalize"}, {}, {}, {});
    REQUIRE(three.n_cols == 3);
    for (arma::uword s = 0; s < 3; ++s)
        CHECK(cap_close(three(0, s, 0), one(0, 0, 0), 1e-10));

    // The interferer is scaled with the serving channel of its Rx node: SISO h_s = g_s h0 and a constant g give
    // log2(1 + rho / (1 + rho |g|^2 / |h_s|^2)) per snapshot
    const cx h0 = std::polar(1.0, 0.7), gi = std::polar(0.5, -0.2);
    std::vector<arma::cx_mat> hs, gs;
    for (double x : g)
        hs.push_back(cap_scalar(x * h0)), gs.push_back(cap_scalar(gi));
    const arma::cube r = cap_rate({cap_flat(hs), cap_flat(gs)}, 2, 1e6, "normalize", cap_ind_two(), {10.0}, {});
    REQUIRE(r.n_slices == 1);
    for (arma::uword s = 0; s < 3; ++s)
        CHECK(cap_close(r(1, s, 0), std::log2(1.0 + 10.0 / (1.0 + 10.0 * std::norm(gi) / (g[s] * g[s]))), 1e-10));

    // Scaling all channels by 10: no change with "normalize", the same as 20 dB more Tx power in actual mode
    const std::vector<chan_t> c1 = {cap_flat({cap_H23()}), cap_flat({cap_G22()})};
    const std::vector<chan_t> c10 = {cap_flat({10.0 * cap_H23()}), cap_flat({10.0 * cap_G22()})};
    for (const std::string mode : {"", "waterfill"})
    {
        const quadriga_lib::flag_list f = mode.empty() ? quadriga_lib::flag_list() : quadriga_lib::flag_list(mode);
        const quadriga_lib::flag_list fn = mode.empty() ? quadriga_lib::flag_list("normalize")
                                                        : quadriga_lib::flag_list({mode, "normalize"});
        const double fixed = cap_rate(c1, 1, 1e6, fn, cap_ind_two(), {5.0}, {})(0, 0, 0);
        CHECK(cap_close(cap_rate(c10, 1, 1e6, fn, cap_ind_two(), {5.0}, {})(0, 0, 0), fixed, 1e-10));
        const double act = cap_rate(c1, 1, 1e6, f, cap_ind_two(), {}, {40.0, 37.0})(0, 0, 0);
        CHECK(cap_close(cap_rate(c10, 1, 1e6, f, cap_ind_two(), {}, {20.0, 17.0})(0, 0, 0), act, 1e-10));
        CHECK(act > 1.0);
    }
}

TEST_CASE("calc_capacity - interference of other Tx nodes")
{
    const double B = 20e6, NF = 9.0;
    const double rho0 = cap_rho(40.0, B, NF), rho1 = cap_rho(35.0, B, NF);

    // SISO: the interferer adds rho' |g|^2 to the noise; -Inf dBm switches it off
    const cx h = std::polar(2e-6, 0.3), g = std::polar(1e-6, -0.7);
    const std::vector<chan_t> ch = {cap_flat({cap_scalar(h)}), cap_flat({cap_scalar(g)})};
    auto siso = [&](const quadriga_lib::double_list &P, const quadriga_lib::flag_list &f)
    { return cap_rate(ch, 1, B, f, cap_ind_two(), {}, P, NF)(0, 0, 0); };
    for (const std::string mode : {"", "waterfill"})
    {
        const quadriga_lib::flag_list f = mode.empty() ? quadriga_lib::flag_list() : quadriga_lib::flag_list(mode);
        CHECK(cap_close(siso({40.0, 35.0}, f), std::log2(1.0 + rho0 * std::norm(h) / (1.0 + rho1 * std::norm(g))), 1e-10));
        CHECK(cap_close(siso({40.0}, f), std::log2(1.0 + rho0 * std::norm(h) / (1.0 + rho0 * std::norm(g))), 1e-10));
        CHECK(cap_close(siso({40.0, -inf_cap}, f), std::log2(1.0 + rho0 * std::norm(h)), 1e-10));
    }

    // 2x3 serving channel, 2x2 interferer: R = I + rho1 / 2 G G^H
    const arma::cx_mat &H = cap_H23(), &G = cap_G22();
    const arma::cx_mat R = arma::eye<arma::cx_mat>(2, 2) + rho1 / 2.0 * G * G.t();
    const std::vector<chan_t> cm = {cap_flat({H}), cap_flat({G})};
    auto rate = [&](const quadriga_lib::flag_list &f, const std::vector<chan_t> &c)
    { return cap_rate(c, 1, B, f, cap_ind_two(), {}, {40.0, 35.0}, NF)(0, 0, 0); };

    // Equal power: log2 det(R + rho0 / 3 H H^H) - log2 det R
    const double eq = cap_logdet2(R + rho0 / 3.0 * H * H.t()) - cap_logdet2(R);
    CHECK(cap_close(rate({}, cm), eq, 1e-10));
    CHECK(cap_close(rate({"blind"}, cm), eq, 1e-10)); // Equal power does not use the interference

    // Interference-aware water-filling: the stream gains are the non-zero eigenvalues of rho0 H^H R^-1 H [3, 3], which
    // are those of the 2x2 matrix rho0 H H^H R^-1 (AB and BA have the same non-zero eigenvalues)
    const arma::cx_mat Ri = arma::cx_mat({{R(1, 1), -R(0, 1)}, {-R(1, 0), R(0, 0)}}) / (R(0, 0) * R(1, 1) - R(0, 1) * R(1, 0)).real();
    double l1, l2, p1, p2;
    cap_eig2(rho0 * H * H.t() * Ri, l1, l2);
    CHECK(std::abs(arma::trace(rho0 * H.t() * Ri * H).real() - (l1 + l2)) < 1e-9 * (l1 + l2));
    const double aware = cap_wf2(l1, l2, 1.0, p1, p2);
    CHECK(p2 > 0.0);
    CHECK(cap_close(rate({"waterfill"}, cm), aware, 1e-10));

    // Blind water-filling on H = diag(a, b): powers from rho0 a^2 and rho0 b^2, rates evaluated with R
    arma::cx_mat Hd(2, 2, arma::fill::zeros);
    Hd(0, 0) = std::polar(1.5e-6, 0.2), Hd(1, 1) = std::polar(0.7e-6, -0.9);
    const double bl = cap_wf2(rho0 * std::norm(Hd(0, 0)), rho0 * std::norm(Hd(1, 1)), 1.0, p1, p2);
    CHECK(p2 > 0.0);
    arma::cx_mat HQH(2, 2, arma::fill::zeros);
    HQH(0, 0) = p1 * rho0 * std::norm(Hd(0, 0)), HQH(1, 1) = p2 * rho0 * std::norm(Hd(1, 1));
    const std::vector<chan_t> cd = {cap_flat({Hd}), cap_flat({G})};
    const double blind = cap_logdet2(R + HQH) - cap_logdet2(R);
    CHECK(blind < bl); // The interference costs rate
    CHECK(cap_close(rate({"waterfill", "blind"}, cd), blind, 1e-10));
    CHECK(rate({"waterfill"}, cd) >= blind);
    CHECK(rate({"waterfill"}, cm) > rate({"waterfill", "blind"}, cm));

    // Without interference, blind and aware water-filling are the same
    const std::vector<chan_t> c_alone = {cap_flat({H})};
    const double wf_alone = cap_rate(c_alone, 1, B, {"waterfill"}, {}, {}, {40.0}, NF)(0, 0, 0);
    CHECK(cap_close(cap_rate(c_alone, 1, B, {"waterfill", "blind"}, {}, {}, {40.0}, NF)(0, 0, 0), wf_alone, 1e-10));
    CHECK(wf_alone > rate({"waterfill"}, cm));

    // An interferer with 1 Rx and 2 Tx antennas divides its power over its Tx antennas: rho1 |g|^2 / 2
    const arma::cx_mat g12 = arma::cx_mat({{std::polar(1.0e-6, 0.4), std::polar(0.3e-6, -1.0)}});
    const std::vector<chan_t> c12 = {cap_flat({cap_scalar(h)}), cap_flat({g12})};
    CHECK(cap_close(cap_rate(c12, 1, B, {}, cap_ind_two(), {}, {40.0, 35.0}, NF)(0, 0, 0),
                    std::log2(1.0 + rho0 * std::norm(h) / (1.0 + rho1 * arma::accu(arma::square(arma::abs(g12))) / 2.0)), 1e-10));

    // Blind water-filling on full channels, n_r <= n_t: H H^H = U diag(l) U^H, H Q H^H = U diag(p l) U^H
    {
        double b1, b2;
        arma::cx_mat U;
        cap_eigvec2(rho0 * H * H.t(), b1, b2, U);
        cap_wf2(b1, b2, 1.0, p1, p2);
        CHECK(p2 > 0.0);
        const arma::cx_mat HQH2 = U * arma::diagmat(arma::cx_vec({cx(p1 * b1), cx(p2 * b2)})) * U.t();
        CHECK(cap_close(rate({"waterfill", "blind"}, cm), cap_logdet2(R + HQH2) - cap_logdet2(R), 1e-10));
    }

    // Blind water-filling, n_r > n_t: H^H H = V diag(l) V^H, H Q H^H = K K^H with K = H V diag(sqrt(p)); 3 Rx antennas
    {
        const arma::cx_mat H32 = cap_H23().st(), G32 = arma::join_rows(cap_G22().st(), cap_G22().col(0)).st();
        REQUIRE(G32.n_rows == 3);
        const arma::cx_mat R3 = arma::eye<arma::cx_mat>(3, 3) + rho1 / double(G32.n_cols) * G32 * G32.t();
        double b1, b2;
        arma::cx_mat V;
        cap_eigvec2(rho0 * H32.t() * H32, b1, b2, V);
        cap_wf2(b1, b2, 1.0, p1, p2);
        CHECK(p2 > 0.0);
        const arma::cx_mat K = std::sqrt(rho0) * H32 * V * arma::diagmat(arma::cx_vec({cx(std::sqrt(p1)), cx(std::sqrt(p2))}));
        const std::vector<chan_t> c32 = {cap_flat({H32}), cap_flat({G32})};
        const double ref = cap_logdet3(R3 + K * K.t()) - cap_logdet3(R3);
        CHECK(cap_close(cap_rate(c32, 1, B, {"waterfill", "blind"}, cap_ind_two(), {}, {40.0, 35.0}, NF)(0, 0, 0), ref, 1e-10));
        CHECK(cap_rate(c32, 1, B, {"waterfill"}, cap_ind_two(), {}, {40.0, 35.0}, NF)(0, 0, 0) > ref);
    }

    // "steered" changes nothing in the single-link modes
    for (const std::string mode : {"", "waterfill"})
        for (const bool blind_flag : {false, true})
        {
            std::vector<std::string> f;
            if (!mode.empty())
                f.push_back(mode);
            if (blind_flag)
                f.push_back("blind");
            const double r0 = rate(quadriga_lib::flag_list(f), cm);
            f.push_back("steered");
            CHECK(cap_close(rate(quadriga_lib::flag_list(f), cm), r0, 1e-14));
        }
}

TEST_CASE("calc_capacity - the channel index sets the slices and the interference")
{
    // Two Tx nodes, three Rx nodes, two frequencies, in mixed order; only channels of the same frequency interfere
    const double B = 1e6, NF = 9.0;
    const std::vector<cx> a = {std::polar(2e-6, 0.1), std::polar(0.8e-6, 1.0), std::polar(1.5e-6, -0.4),
                               std::polar(1.1e-6, 2.0), std::polar(0.9e-6, -1.5), std::polar(2.5e-6, 0.6),
                               std::polar(0.7e-6, 0.9), std::polar(1.7e-6, -2.2)};
    std::vector<chan_t> ch;
    for (const cx &x : a)
        ch.push_back(cap_flat({cap_scalar(x)}));
    const arma::umat ind = cap_ind({{1, 2, 0, 7, 1},   // serving channel of Rx node 2 at frequency 0: slice 0
                                    {0, 2, 0, 3, 1},   // interferer of slice 0
                                    {0, 0, 0, 5, 0},   // slice 1, no interferer at frequency 0
                                    {0, 0, 1, 5, 0},   // slice 2
                                    {1, 0, 1, 9, 0},   // interferer of slice 2 only
                                    {1, 1, 1, 2, 1},   // slice 3
                                    {0, 2, 1, 4, 1},   // interferer of slice 4: same Tx and Rx node as column 1
                                    {1, 2, 1, 6, 1}}); // slice 4
    const double r0 = cap_rho(20.0, B, NF), r1 = cap_rho(17.0, B, NF);
    const std::vector<double> ref = {std::log2(1.0 + r1 * std::norm(a[0]) / (1.0 + r0 * std::norm(a[1]))),
                                     std::log2(1.0 + r0 * std::norm(a[2])),
                                     std::log2(1.0 + r0 * std::norm(a[3]) / (1.0 + r1 * std::norm(a[4]))),
                                     std::log2(1.0 + r1 * std::norm(a[5])),
                                     std::log2(1.0 + r1 * std::norm(a[7]) / (1.0 + r0 * std::norm(a[6])))};
    for (const arma::vec P : {arma::vec{20.0, 17.0}, arma::vec{20.0, 17.0, 99.0}}) // Entries beyond row 0 are unused
    {
        const arma::cube r = cap_rate(ch, 2, B, {"waterfill"}, ind, {}, P, NF);
        REQUIRE(arma::size(r) == arma::size(2, 1, 5));
        for (arma::uword s = 0; s < 5; ++s)
            CHECK(cap_close(r(1, 0, s), ref[s], 1e-10));
    }

    // One power for all nodes; then any Tx node number is allowed
    const arma::cube r = cap_rate(ch, 1, B, {}, ind, {}, {20.0}, NF);
    CHECK(cap_close(r(0, 0, 0), std::log2(1.0 + r0 * std::norm(a[0]) / (1.0 + r0 * std::norm(a[1]))), 1e-10));
    arma::umat ind_big = ind;
    ind_big.row(0).replace(1, arma::uword(1) << 62), ind_big.row(4).replace(1, arma::uword(1) << 62);
    const arma::cube rb = cap_rate(ch, 1, B, {}, ind_big, {}, {20.0}, NF);
    CHECK(arma::approx_equal(rb, r, "absdiff", 1e-12));
    CHECK_THROWS_AS(cap_rate(ch, 1, B, {}, ind_big, {}, {20.0, 17.0}, NF), std::invalid_argument);

    // Without an index: one Tx node serves each channel as its own Rx node, no interference
    const arma::cube r3 = cap_rate(ch, 1, B, {}, {}, {}, {20.0}, NF);
    REQUIRE(r3.n_slices == 8);
    for (arma::uword s = 0; s < 8; ++s)
        CHECK(cap_close(r3(0, 0, s), std::log2(1.0 + r0 * std::norm(a[s])), 1e-10));
}

TEST_CASE("calc_capacity - zero, -Inf and NaN cases")
{
    const arma::umat ind = cap_ind({{0, 0, 0, 0, 0}, {1, 0, 0, 0, 0}, {0, 1, 1, 0, 0}, {1, 1, 1, 0, 0}});
    const arma::cx_mat h = cap_scalar(cx(1e-6, 0.5e-6)), z = cap_scalar(cx(0.0, 0.0));
    const arma::cx_mat n = cap_scalar(cx(nan_cap, 0.0));

    // A zero serving channel gives the rate 0 with a fixed SNR, also with "normalize" (no normalization possible), and
    // in actual mode
    std::vector<chan_t> ch = {cap_flat({z, h}), cap_flat({h, h}), cap_flat({h, h}), cap_flat({h, h})};
    CHECK(quadriga_lib::calc_capacity(ch, {0.0}, 1e6, {"waterfill"}, ind)(0, 0, 0) == 0.0);
    arma::cube r = quadriga_lib::calc_capacity(ch, {0.0}, 1e6, {"waterfill", "normalize"}, ind);
    CHECK(r(0, 0, 0) == 0.0);
    CHECK(cap_close(r(0, 1, 0), std::log2(1.0 + 10.0 / 11.0), 1e-10));
    r = quadriga_lib::calc_capacity(ch, {0.0}, 1e6, {}, ind, {}, {20.0});
    CHECK(r(0, 0, 0) == 0.0);

    // A channel without Rx antennas gives 0
    const std::vector<std::vector<arma::cx_cube>> h0 = {{arma::cx_cube(0, 2, 3)}};
    CHECK(arma::all(arma::vectorise(quadriga_lib::calc_capacity(h0, NAN, {"waterfill"})) == 0.0));
    CHECK(arma::all(arma::vectorise(quadriga_lib::calc_capacity(h0, NAN)) == 0.0));
    CHECK(arma::all(arma::vectorise(quadriga_lib::calc_capacity(h0, NAN, {"dpc"})) == 0.0));

    // An interferer without Tx antennas sends nothing
    const std::vector<std::vector<arma::cx_cube>> hi = {{arma::cx_cube(1, 1, 2, arma::fill::ones)}, {arma::cx_cube(1, 0, 2)}};
    for (const std::string mode : {"", "waterfill", "dpc"})
    {
        const quadriga_lib::flag_list f = mode.empty() ? quadriga_lib::flag_list() : quadriga_lib::flag_list(mode);
        const arma::cube x = quadriga_lib::calc_capacity(hi, 1e6, f, cap_ind_two(), {}, {20.0});
        const std::vector<std::vector<arma::cx_cube>> alone = {hi[0]};
        CHECK(arma::approx_equal(x, quadriga_lib::calc_capacity(alone, 1e6, f, {}, {}, {20.0}), "reldiff", 1e-14));
    }

    // A serving Tx node without antennas gives 0 in all modes, also blind under interference and with a fixed SNR
    const std::vector<std::vector<arma::cx_cube>> h1 = {{arma::cx_cube(1, 0, 2)}, {arma::cx_cube(1, 1, 2, arma::fill::ones)}};
    for (const std::string mode : {"", "waterfill", "dpc", "mrt", "zf", "rzf"})
        for (const bool blind : {false, true})
            for (const bool actual : {false, true})
            {
                std::vector<std::string> f;
                if (!mode.empty())
                    f.push_back(mode);
                if (blind)
                    f.push_back("blind");
                const arma::vec P = actual ? arma::vec{20.0} : arma::vec();
                const arma::cube x = quadriga_lib::calc_capacity(h1, 1e6, quadriga_lib::flag_list(f), cap_ind_two(), {}, P);
                CHECK(arma::all(arma::vectorise(x) == 0.0));
            }

    // snr_dB = -Inf gives 0
    r = quadriga_lib::calc_capacity(ch, {0.0}, 1e6, {}, ind, {-inf_cap});
    CHECK(arma::all(arma::vectorise(r) == 0.0));

    // NaN in a serving channel or an active interferer gives NaN in its slice only; a switched-off node is left out
    ch = {cap_flat({n, h}), cap_flat({h, h}), cap_flat({h, h}), cap_flat({h, n})};
    for (const std::string mode : {"", "waterfill"})
    {
        const quadriga_lib::flag_list f = mode.empty() ? quadriga_lib::flag_list() : quadriga_lib::flag_list(mode);
        r = quadriga_lib::calc_capacity(ch, {0.0}, 1e6, f, ind, {}, {20.0});
        CHECK(std::isnan(r(0, 0, 0)));
        CHECK(std::isfinite(r(0, 1, 0)));
        CHECK(std::isfinite(r(0, 0, 1)));
        CHECK(std::isnan(r(0, 1, 1)));
        r = quadriga_lib::calc_capacity(ch, {0.0}, 1e6, f, ind, {}, {20.0, -inf_cap});
        CHECK(std::isfinite(r(0, 1, 1)));
        r = quadriga_lib::calc_capacity(ch, {0.0}, 1e6, f, ind, {10.0});
        CHECK(std::isnan(r(0, 0, 0)));
        CHECK(std::isnan(r(0, 1, 1)));
    }

    // Inf in a serving channel or in an interferer also gives NaN
    const arma::cx_mat i = cap_scalar(cx(inf_cap, 0.0));
    ch = {cap_flat({i, h}), cap_flat({h, h}), cap_flat({h, h}), cap_flat({h, i})};
    for (const std::string mode : {"", "waterfill"})
        for (const bool actual : {false, true})
        {
            const quadriga_lib::flag_list f = mode.empty() ? quadriga_lib::flag_list() : quadriga_lib::flag_list(mode);
            const arma::vec P = actual ? arma::vec{20.0} : arma::vec();
            for (const arma::cube &x : {quadriga_lib::calc_capacity(ch, {0.0}, 1e6, f, ind, {}, P),
                                         quadriga_lib::calc_capacity(cap_hm(ch, 1), 1e6, f, ind, {}, P)})
            {
                CHECK(std::isnan(x(0, 0, 0)));
                CHECK(std::isfinite(x(0, 1, 0)));
                CHECK(std::isfinite(x(0, 0, 1)));
                CHECK(std::isnan(x(0, 1, 1)));
            }
        }
}

TEST_CASE("calc_capacity - both overloads and both precisions agree")
{
    // Multipath channels with per-antenna and shared delays, 4100 carriers over 20 MHz (two blocks), two snapshots; Rx node 0 has
    // the serving node 0 and the interferer node 1, Rx node 1 the serving node 1
    std::mt19937 gen(5);
    std::uniform_real_distribution<double> ud(0.0, 1.0);
    const arma::uvec n_r = {2, 2, 1}, n_t = {3, 2, 2}, n_path = {5, 4, 3};
    std::vector<chan_t> ch(3);
    for (arma::uword c = 0; c < 3; ++c)
        for (arma::uword s = 0; s < 2; ++s)
        {
            const arma::uword np = n_path[c] + s;
            arma::cx_cube co(n_r[c], n_t[c], np);
            for (arma::uword p = 0; p < np; ++p)
                co.slice(p) = cap_rand(n_r[c], n_t[c], gen, 1e-6);
            arma::cube dl = (c == 1) ? arma::cube(1, 1, np) : arma::cube(n_r[c], n_t[c], np);
            dl.imbue([&]() { return 1e-6 * ud(gen); });
            ch[c].coeff.push_back(co);
            ch[c].delay.push_back(dl);
        }
    const arma::umat ind = cap_ind({{0, 0, 0, 0, 0}, {1, 0, 0, 0, 0}, {1, 1, 0, 0, 1}});
    const arma::vec grid = arma::linspace(-0.5, 0.5, 4100); // Two carrier blocks
    const double B = 20e6;

    std::vector<std::vector<arma::cx_cube>> hm(3);
    for (arma::uword c = 0; c < 3; ++c)
        quadriga_lib::freq_response(ch[c].coeff, ch[c].delay, grid, B, hm[c]);

    std::vector<quadriga_lib::channel<float>> chf(3);
    std::vector<std::vector<arma::cx_fcube>> hmf(3);
    for (arma::uword c = 0; c < 3; ++c)
        for (arma::uword s = 0; s < 2; ++s)
        {
            chf[c].coeff.push_back(arma::conv_to<arma::cx_fcube>::from(ch[c].coeff[s]));
            chf[c].delay.push_back(arma::conv_to<arma::fcube>::from(ch[c].delay[s]));
            hmf[c].push_back(arma::conv_to<arma::cx_fcube>::from(hm[c][s]));
        }

    const std::vector<std::vector<std::string>> modes = {{}, {"waterfill"}, {"waterfill", "blind"}};
    for (const auto &m : modes)
        for (const bool actual : {false, true})
        {
            const quadriga_lib::double_list snr = actual ? quadriga_lib::double_list() : quadriga_lib::double_list(3.0);
            const quadriga_lib::double_list P = actual ? quadriga_lib::double_list(40.0) : quadriga_lib::double_list();
            std::vector<std::string> mn = m; // Channels with link gain: "normalize" with a fixed SNR
            if (!actual)
                mn.push_back("normalize");
            const quadriga_lib::flag_list f(mn);
            const arma::cube a = quadriga_lib::calc_capacity(ch, grid, B, f, ind, snr, P);
            const arma::cube b = quadriga_lib::calc_capacity(hm, B, f, ind, snr, P);
            const arma::fcube af = quadriga_lib::calc_capacity(chf, grid, B, f, ind, snr, P);
            const arma::fcube bf = quadriga_lib::calc_capacity(hmf, B, f, ind, snr, P);
            REQUIRE(arma::size(a) == arma::size(4100, 2, 2));
            REQUIRE(arma::size(b) == arma::size(a));
            REQUIRE(arma::size(af) == arma::size(a));
            REQUIRE(arma::size(bf) == arma::size(a));
            CHECK(a.min() > 0.1);
            CHECK(arma::approx_equal(a, b, "reldiff", 1e-5));
            CHECK(arma::approx_equal(arma::conv_to<arma::cube>::from(af), a, "reldiff", 1e-4));
            CHECK(arma::approx_equal(arma::conv_to<arma::cube>::from(bf), a, "reldiff", 1e-4));
            // The rate changes over the carriers (frequency-selective channels)
            CHECK(arma::stddev(arma::vectorise(a.slice(0))) > 0.01);
        }
}

TEST_CASE("calc_capacity - parallel and serial runs agree")
{
    // 60 Rx nodes with 4 antennas, each with a serving channel of 4 Tx antennas and one interferer, 32 carriers
    std::mt19937 gen(3);
    std::vector<std::vector<arma::cx_cube>> hm;
    std::vector<std::vector<arma::uword>> cols;
    for (arma::uword u = 0; u < 60; ++u)
        for (arma::uword b = 0; b < 2; ++b)
        {
            arma::cx_cube h(4, 4, 32);
            for (arma::uword k = 0; k < 32; ++k)
                h.slice(k) = cap_rand(4, 4, gen);
            hm.push_back({h});
            cols.push_back({b, u, 0, 0, u % 2});
        }
    const arma::umat ind = cap_ind(cols);
    // DPC (also with the covariances of "steered") on the first 12 Rx nodes: two groups of 6
    const std::vector<std::vector<arma::cx_cube>> hm_dpc(hm.begin(), hm.begin() + 24);
    const std::vector<std::vector<std::string>> modes = {{}, {"waterfill"}, {"dpc", "steered"}, {"dpc", "blind", "steered"}};
    for (const auto &m : modes)
    {
        const quadriga_lib::flag_list f(m);
        const bool dpc = !m.empty() && m[0] == "dpc";
        const auto &h = dpc ? hm_dpc : hm;
        const arma::umat ix = dpc ? arma::umat(ind.cols(0, 23)) : ind;
        const arma::cube par = quadriga_lib::calc_capacity(h, NAN, f, ix, {15.0});
#ifdef _OPENMP
        const int n_threads = omp_get_max_threads();
        omp_set_num_threads(1);
#endif
        const arma::cube ser = quadriga_lib::calc_capacity(h, NAN, f, ix, {15.0});
#ifdef _OPENMP
        omp_set_num_threads(n_threads);
#endif
        REQUIRE(arma::size(par) == arma::size(32, 1, dpc ? 12 : 60));
        CHECK(par.is_finite());
        CHECK(par.min() > (dpc ? -1e-12 : 1.0));
        CHECK(arma::approx_equal(par, ser, "reldiff", 1e-12));
    }
}

TEST_CASE("calc_capacity - interference lowers the rates of TR 38.901 channels")
{
    // One site with three sectors and two UTs per cell, all links: each UT's rate with the interference of the other
    // sectors is below its rate with the serving channel alone
    const auto bs = quadriga_lib::generate_antenna<double>("3gpp", 10.0, 3.5e9, {}, {2, 1, 1, 1});
    const auto ut = quadriga_lib::generate_antenna<double>("xpol", 10.0, 3.5e9);
    arma::umat ind;
    const auto ch = quadriga_lib::get_channels_tr38901({bs}, {ut}, "UMa", {3.5e9}, 2, 17, "all", {}, {0.0}, {}, {}, {}, {}, {},
                                                       {}, "", NAN, {}, {}, {}, {}, nullptr, nullptr, &ind);
    REQUIRE(ind.n_rows == 5);
    std::vector<chan_t> serving;
    arma::uvec keep(ind.n_cols, arma::fill::zeros);
    for (arma::uword c = 0; c < ind.n_cols; ++c)
        if (ind(0, c) == ind(4, c))
            serving.push_back(ch[c]), keep(c) = 1;
    const arma::umat ind_s = ind.cols(arma::find(keep));
    REQUIRE(serving.size() == 6);
    const arma::vec grid = arma::linspace(-0.5, 0.5, 12);
    for (const std::string mode : {"", "waterfill"})
    {
        const quadriga_lib::flag_list f = mode.empty() ? quadriga_lib::flag_list() : quadriga_lib::flag_list(mode);
        const arma::cube all = quadriga_lib::calc_capacity(ch, grid, 20e6, f, ind, {}, {46.0});
        const arma::cube alone = quadriga_lib::calc_capacity(serving, grid, 20e6, f, ind_s, {}, {46.0});
        REQUIRE(arma::size(all) == arma::size(12, 1, 6));
        REQUIRE(arma::size(alone) == arma::size(all));
        CHECK(all.is_finite());
        CHECK(arma::all(arma::vectorise(all) < arma::vectorise(alone)));
        CHECK(all.min() >= 0.0);
    }
}

TEST_CASE("calc_capacity - input validation")
{
    const arma::cx_mat h = cap_scalar(cx(1e-6, 0.0));
    const std::vector<chan_t> ch = {cap_flat({h}), cap_flat({h})};
    const std::vector<std::vector<arma::cx_cube>> hm = {cap_flat_h({h}, 2), cap_flat_h({h}, 2)};
    const arma::umat ind = cap_ind_two();
    using quadriga_lib::calc_capacity;

    SECTION("valid baseline")
    {
        CHECK_NOTHROW(calc_capacity(ch, {0.0}, 1e6, {"waterfill", "blind", "steered"}, ind, {3.0}));
        CHECK_NOTHROW(calc_capacity(ch, {0.0}, 1e6, {"dpc", "blind", "steered"}, ind, {3.0}));
        for (const char *m : {"mrt", "zf", "rzf"})
            CHECK_NOTHROW(calc_capacity(hm, 1e6, {m, "blind", "steered", "normalize"}, ind, {3.0}));
        CHECK_NOTHROW(calc_capacity(hm, NAN, {}, ind, {-inf_cap}));
        CHECK_NOTHROW(calc_capacity(hm, 1e6, {}, ind, {}, {20.0, -inf_cap}, -3.0));
        CHECK_NOTHROW(calc_capacity(ch, {0.0}, 0.0, {}, {}, {}));
    }
    SECTION("flags")
    {
        CHECK_THROWS_MATCHES(calc_capacity(hm, NAN, {"zf", "rzf"}), std::invalid_argument,
                             Message("Flags 'zf' and 'rzf' cannot be combined."));
        CHECK_THROWS_AS(calc_capacity(hm, NAN, {"dirty"}), std::invalid_argument);
        CHECK_THROWS_AS(calc_capacity(hm, NAN, {"waterfill", "waterfill"}), std::invalid_argument);
    }
    SECTION("SNR and powers")
    {
        CHECK_THROWS_MATCHES(calc_capacity(hm, 1e6, {}, {}, {10.0}, {20.0}), std::invalid_argument,
                             Message("Inputs 'snr_dB' and 'tx_power_dBm' cannot be given together."));
        CHECK_THROWS_MATCHES(calc_capacity(hm, 1e6, {"normalize"}, {}, {}, {20.0}), std::invalid_argument,
                             Message("Flag 'normalize' needs a fixed SNR; it cannot be used with 'tx_power_dBm'."));
        CHECK_THROWS_MATCHES(calc_capacity(hm, 1e6, {}, {}, {10.0, 12.0}), std::invalid_argument,
                             Message("Input 'snr_dB' must have one value."));
        for (const double x : {nan_cap, inf_cap})
        {
            CHECK_THROWS_MATCHES(calc_capacity(hm, 1e6, {}, {}, {x}), std::invalid_argument,
                                 Message("Input 'snr_dB' must not be NaN or +Inf."));
            CHECK_THROWS_MATCHES(calc_capacity(hm, 1e6, {}, ind, {}, {20.0, x}), std::invalid_argument,
                                 Message("Input 'tx_power_dBm' must not hold NaN or +Inf."));
            CHECK_THROWS_MATCHES(calc_capacity(hm, 1e6, {}, {}, {}, {20.0}, x), std::invalid_argument,
                                 Message("Input 'noise_figure_dB' must be finite."));
            CHECK_THROWS_MATCHES(calc_capacity(hm, x, {}, {}, {}, {20.0}), std::invalid_argument,
                                 Message("Input 'bandwidth' must be positive and finite with 'tx_power_dBm'."));
        }
        CHECK_THROWS_MATCHES(calc_capacity(hm, 0.0, {}, {}, {}, {20.0}), std::invalid_argument,
                             Message("Input 'bandwidth' must be positive and finite with 'tx_power_dBm'."));
        CHECK_THROWS_MATCHES(calc_capacity(hm, 1e6, {}, cap_ind({{0, 0, 0, 0, 0}, {2, 0, 0, 0, 0}}), {}, {20.0, 17.0}),
                             std::invalid_argument, Message("Input 'tx_power_dBm' must have one value or at least one per Tx node."));
        CHECK_THROWS_MATCHES(calc_capacity(ch, {0.0}, -1.0, {}), std::invalid_argument,
                             Message("Input 'bandwidth' must be finite and non-negative."));
        CHECK_THROWS_MATCHES(calc_capacity(ch, {}, 1e6, {}), std::invalid_argument,
                             Message("Input 'pilot_grid' must have at least one element."));
        CHECK_THROWS_MATCHES(calc_capacity(ch, {0.0, nan_cap}, 1e6, {}), std::invalid_argument,
                             Message("Input 'pilot_grid' must contain finite values only."));
    }
    SECTION("channel index")
    {
        CHECK_THROWS_MATCHES(calc_capacity(hm, NAN, {}, ind.rows(0, 3)), std::invalid_argument,
                             Message("Input 'chan_ind' must have 5 rows and one column per channel."));
        CHECK_THROWS_MATCHES(calc_capacity(hm, NAN, {}, ind.cols(0, 0)), std::invalid_argument,
                             Message("Input 'chan_ind' must have 5 rows and one column per channel."));
        CHECK_THROWS_MATCHES(calc_capacity(hm, NAN, {}, cap_ind({{0, 0, 0, 0, 0}, {0, 0, 0, 1, 0}})), std::invalid_argument,
                             Message("Entry 1: Input 'chan_ind' has another column with the same Tx node, Rx node and frequency."));
        // The serving node of Rx node 1 has no channel to it; the value "none" (number of Tx nodes), or a Tx node without
        // channels, names no Tx node of the channels
        CHECK_THROWS_MATCHES(calc_capacity(hm, NAN, {}, cap_ind({{0, 0, 0, 0, 0}, {1, 1, 0, 0, 0}})), std::invalid_argument,
                             Message("Entry 1: The serving Tx node of the Rx node of this column has no "
                                     "channel to it at this frequency."));
        for (const arma::umat &x : {cap_ind({{0, 0, 0, 0, 0}, {1, 1, 0, 0, 2}}), cap_ind({{0, 0, 0, 0, 0}, {2, 1, 0, 0, 1}})})
            CHECK_THROWS_MATCHES(calc_capacity(hm, NAN, {}, x), std::invalid_argument,
                                 Message("Entry 1: The serving Tx node of the Rx node of this column is unknown or has "
                                         "no channels."));
        // At the same frequency, channels of one Rx node name different serving nodes
        const std::vector<std::vector<arma::cx_cube>> hm3 = {hm[0], hm[1], hm[0]};
        CHECK_THROWS_MATCHES(calc_capacity(hm3, NAN, {}, cap_ind({{0, 0, 0, 0, 0}, {1, 0, 0, 0, 1}, {1, 1, 0, 0, 1}})),
                             std::invalid_argument,
                             Message("Entry 1: The serving Tx node of the Rx node of this column differs "
                                     "from that of an earlier column at this frequency."));
        // Other frequencies may name other serving nodes
        CHECK_NOTHROW(calc_capacity(hm3, NAN, {}, cap_ind({{0, 0, 0, 0, 0}, {1, 0, 1, 0, 1}, {1, 1, 0, 0, 1}})));
    }
    SECTION("sizes")
    {
        CHECK_THROWS_MATCHES(calc_capacity(std::vector<chan_t>{}, {0.0}, 1e6), std::invalid_argument,
                             Message("Input 'chan' cannot be empty."));
        CHECK_THROWS_MATCHES(calc_capacity(std::vector<std::vector<arma::cx_cube>>{}, NAN), std::invalid_argument,
                             Message("Input 'hmat' cannot be empty."));
        CHECK_THROWS_MATCHES(calc_capacity(std::vector<chan_t>{ch[0], chan_t()}, {0.0}, 1e6), std::invalid_argument,
                             Message("Entry 1: The channel has no snapshots."));
        CHECK_THROWS_MATCHES(calc_capacity(std::vector<std::vector<arma::cx_cube>>{hm[0], {}}, NAN), std::invalid_argument,
                             Message("Entry 1: The channel has no snapshots."));
        CHECK_THROWS_MATCHES(calc_capacity(std::vector<chan_t>{ch[0], cap_flat({h, h})}, {0.0}, 1e6), std::invalid_argument,
                             Message("Entry 1: The channel has another number of snapshots than the first one."));
        CHECK_THROWS_MATCHES(calc_capacity(std::vector<chan_t>{cap_flat({h, arma::cx_mat(2, 1)})}, {0.0}, 1e6),
                             std::invalid_argument, Message("Entry 0: The snapshots of the channel have different sizes."));
        chan_t bad = ch[0];
        bad.delay.clear();
        CHECK_THROWS_MATCHES(calc_capacity(std::vector<chan_t>{bad}, {0.0}, 1e6), std::invalid_argument,
                             Message("Entry 0: The channel must have one delay cube per snapshot."));
        bad.delay.push_back(arma::cube(2, 2, 1));
        CHECK_THROWS_AS(calc_capacity(std::vector<chan_t>{bad}, {0.0}, 1e6), std::invalid_argument);
        CHECK_THROWS_MATCHES(calc_capacity(std::vector<std::vector<arma::cx_cube>>{hm[0], cap_flat_h({h}, 3)}, NAN),
                             std::invalid_argument, Message("Entry 1: The frequency responses have another number of carriers than those of the first channel."));
        // Channels of one Rx node with different numbers of Rx antennas, of one Tx node with different Tx antennas
        const std::vector<std::vector<arma::cx_cube>> hr = {hm[0], cap_flat_h({arma::cx_mat(2, 1, arma::fill::ones)}, 2)};
        CHECK_THROWS_MATCHES(calc_capacity(hr, NAN, {}, ind), std::invalid_argument,
                             Message("Entry 1: The channel has another number of Rx antennas than an earlier channel of its Rx node."));
        const std::vector<std::vector<arma::cx_cube>> ht = {hm[0], cap_flat_h({arma::cx_mat(1, 2, arma::fill::ones)}, 2)};
        CHECK_THROWS_MATCHES(calc_capacity(ht, NAN, {}, cap_ind({{0, 0, 0, 0, 0}, {0, 1, 0, 0, 0}})), std::invalid_argument,
                             Message("Entry 1: The channel has another number of Tx antennas than an earlier channel of its Tx node."));
    }
}


namespace
{
    // Water-filling with the total power P over the stream gains lambda: p_i = max(mu - 1/lambda_i, 0), sum p_i = P;
    // mu from the k strongest streams, k as large as possible
    arma::vec cap_wf(const arma::vec &lambda, double P)
    {
        const arma::vec l = arma::sort(lambda, "descend");
        double mu = 0.0;
        for (arma::uword k = l.n_elem; k > 0; --k)
        {
            mu = (P + arma::accu(1.0 / l.head(k))) / double(k);
            if (mu > 1.0 / l[k - 1])
                break;
        }
        arma::vec p(lambda.n_elem);
        for (arma::uword i = 0; i < p.n_elem; ++i)
            p[i] = std::max(mu - 1.0 / lambda[i], 0.0);
        return p;
    }

    // Stop rule of DPC: the computed sum is below the optimum by at most 1e-5 of it plus 1e-9 bit
    bool cap_dpc_close(double C, double C_opt)
    {
        return C <= C_opt * (1.0 + 1e-12) + 1e-12 && C >= C_opt * (1.0 - 1e-5) - 2e-9;
    }

    // Fixed overloaded group: 16 Rx nodes with 2 antennas at 4 Tx antennas,
    // H_u(i, j) = (1 + 0.5 cos(u + 2 i + 3 j)) exp(j 0.41 (7 u + 3 i + 5 j)^2), one carrier
    std::vector<std::vector<arma::cx_cube>> cap_overloaded()
    {
        std::vector<std::vector<arma::cx_cube>> hm;
        for (int u = 0; u < 16; ++u)
        {
            arma::cx_cube h(2, 4, 1);
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 4; ++j)
                {
                    const double a = 1.0 + 0.5 * std::cos(double(u + 2 * i + 3 * j)), q = double(7 * u + 3 * i + 5 * j);
                    h(i, j, 0) = std::polar(a, 0.41 * q * q);
                }
            hm.push_back({h});
        }
        return hm;
    }
} // namespace

TEST_CASE("calc_capacity - DPC of two single-antenna users in closed form")
{
    // h1 = [1, a], h2 = [a, 1] with the SNR rho: C = log2(1 + rho/2 (1+a)^2) + log2(1 + rho/2 (1-a)^2); the first
    // channel is encoded first and gets log2(1 + rho/2 (1 + a^2)) (both checked by brute force over the power split)
    const double B = 1e6, NF = 9.0, rho0 = cap_rho(20.0, B, NF);
    for (const double a : {0.3, 0.7})
        for (const double rho : {1.0, 10.0, 100.0})
        {
            const double s = std::sqrt(rho / rho0);
            const arma::cx_mat h1 = s * arma::cx_mat({{cx(1.0), cx(a)}}), h2 = s * arma::cx_mat({{cx(a), cx(1.0)}});
            const double C = std::log2(1.0 + rho / 2.0 * (1.0 + a) * (1.0 + a)) + std::log2(1.0 + rho / 2.0 * (1.0 - a) * (1.0 - a));
            const double r1 = std::log2(1.0 + rho / 2.0 * (1.0 + a * a));
            for (const bool blind : {false, true}) // No interference: blind is the same
            {
                const quadriga_lib::flag_list f = blind ? quadriga_lib::flag_list({"dpc", "blind"}) : quadriga_lib::flag_list("dpc");
                const arma::cube r = cap_rate({cap_flat({h1}), cap_flat({h2})}, 3, B, f, {}, {}, {20.0}, NF);
                REQUIRE(arma::size(r) == arma::size(3, 1, 2));
                for (arma::uword k = 0; k < 3; ++k)
                {
                    CHECK(cap_close(r(k, 0, 0), r1, 1e-10));
                    CHECK(cap_close(r(k, 0, 1), C - r1, 1e-10));
                }
            }
        }
}

TEST_CASE("calc_capacity - DPC with one Tx antenna serves the strongest user")
{
    // Scalar broadcast channel: C = log2(1 + rho max |h_u|^2)
    const double B = 1e6, NF = 9.0, rho = cap_rho(10.0, B, NF);
    const std::vector<chan_t> ch = {cap_flat({cap_scalar(std::polar(0.5e-6, 0.1))}), cap_flat({cap_scalar(std::polar(2e-6, 2.0))}),
                                    cap_flat({cap_scalar(std::polar(1e-6, -1.0))})};
    const arma::cube r = cap_rate(ch, 2, B, {"dpc"}, {}, {}, {10.0}, NF);
    const double C = std::log2(1.0 + rho * 4e-12);
    for (arma::uword k = 0; k < 2; ++k)
        CHECK(cap_dpc_close(r(k, 0, 0) + r(k, 0, 1) + r(k, 0, 2), C));
}

TEST_CASE("calc_capacity - DPC of users with orthogonal channels water-fills over all their streams")
{
    // User 0 has the gains 9 and 1 on two Tx antennas, user 1 the gains 4 and 0.25 on two others; each user's share is
    // the rate of its own streams. With 6 Tx antennas, the group has fewer Rx than Tx antennas.
    const double B = 1e6, NF = 9.0, rho0 = cap_rho(10.0, B, NF);
    for (const arma::uword n_t : {4, 6})
    {
        const arma::uvec col = (n_t == 4) ? arma::uvec{2, 0, 3, 1} : arma::uvec{5, 1, 0, 3};
        const double s = std::sqrt(30.0 / rho0); // rho |h|^2 = 30 for a unit coefficient
        arma::cx_mat H1(2, n_t, arma::fill::zeros), H2(2, n_t, arma::fill::zeros);
        H1(0, col[0]) = std::polar(3.0 * s, 0.4), H1(1, col[1]) = std::polar(s, -1.2);
        H2(0, col[2]) = std::polar(2.0 * s, 2.2), H2(1, col[3]) = std::polar(0.5 * s, 0.7);
        const arma::vec lambda = {270.0, 30.0, 120.0, 7.5};
        const arma::vec p = cap_wf(lambda, 1.0);
        CHECK(p.min() > 0.0); // All four streams get power
        const arma::vec c = arma::log2(1.0 + p % lambda);
        const arma::cube r = cap_rate({cap_flat({H1}), cap_flat({H2})}, 2, B, {"dpc"}, {}, {}, {10.0}, NF);
        for (arma::uword k = 0; k < 2; ++k)
        {
            CHECK(cap_close(r(k, 0, 0), c[0] + c[1], 1e-10));
            CHECK(cap_close(r(k, 0, 1), c[2] + c[3], 1e-10));
        }
    }
}

TEST_CASE("calc_capacity - DPC lies between single-user and cooperative water-filling")
{
    // Without interference: max over users of their water-filling capacity <= DPC sum <= water-filling of one receiver
    // with all antennas of the group; random draws with more and with fewer Rx than Tx antennas
    std::mt19937 gen(11);
    const double NF = 9.0;
    for (const arma::uword n_t : {3, 8})
        for (const double P : {0.0, 20.0})
        {
            std::vector<std::vector<arma::cx_cube>> hm;
            arma::cx_mat Hc;
            for (int u = 0; u < 3; ++u)
            {
                const arma::cx_mat H = cap_rand(2, n_t, gen, 3e-6);
                hm.push_back({cap_flat_h({H}, 1)});
                Hc = arma::join_cols(Hc, H);
            }
            const arma::cube single = quadriga_lib::calc_capacity(hm, 1e6, {"waterfill"}, {}, {}, {P}, NF);
            const arma::cube dpc = quadriga_lib::calc_capacity(hm, 1e6, {"dpc"}, {}, {}, {P}, NF);
            const double coop = quadriga_lib::calc_capacity(std::vector<std::vector<arma::cx_cube>>{{cap_flat_h({Hc}, 1)}}, 1e6,
                                                            {"waterfill"}, {}, {}, {P}, NF)(0, 0, 0);
            const double C = arma::accu(dpc);
            CHECK(dpc.min() >= 0.0);
            CHECK(C >= single.max() * (1.0 - 1e-5) - 2e-9);
            CHECK(C <= coop * (1.0 + 1e-12));
        }
}

TEST_CASE("calc_capacity - DPC of an overloaded group against a reference run")
{
    // 16 Rx nodes with 2 antennas at 4 Tx antennas at 10 dB with "normalize" (cap_overloaded), 66 iterations.
    // Reference: an independent numpy run of the original algorithm of Jindal et al. (2005), Sec. V, to the duality gap
    // 1.7e-13 bit. The gap does not bound the shares: at the stop rule they differ from the reference by up to 4.95e-5
    // C (measured, numpy and this code); the bound is 5 times that.
    const arma::vec ref = {3.6995091774055813, 0.0, 2.159911780481234, 3.4250367204810885, 0.0, 0.0, 2.582894075809687, 0.0,
                           0.0, 0.0, 0.0, 2.2643458750893615, 0.9765726091702387, 0.0, 0.37449425096970756, 1.6693461900139912};
    const double C_ref = 17.152110679420886;
    const arma::cube r = quadriga_lib::calc_capacity(cap_overloaded(), NAN, {"dpc", "normalize"}, {}, {10.0});
    REQUIRE(arma::size(r) == arma::size(1, 1, 16));
    const arma::vec s = arma::vectorise(r);
    CHECK(cap_dpc_close(arma::accu(s), C_ref));
    CHECK(arma::abs(s - ref).max() <= 2.5e-4 * C_ref);
    CHECK(s.min() >= -1e-12);
}

TEST_CASE("calc_capacity - DPC of one user is water-filling")
{
    // The first step of the iteration water-fills the channel of the only user; also with interference, aware and blind
    std::mt19937 gen(4);
    for (const arma::uword n_r : {3, 4})
    {
        const arma::cx_mat H = cap_rand(n_r, 7 - n_r, gen);
        const std::vector<std::vector<arma::cx_cube>> hm = {cap_flat_h({H}, 2)};
        CHECK(arma::approx_equal(quadriga_lib::calc_capacity(hm, NAN, {"dpc"}, {}, {12.0}),
                                 quadriga_lib::calc_capacity(hm, NAN, {"waterfill"}, {}, {12.0}), "reldiff", 1e-10));
    }
    const std::vector<chan_t> cm = {cap_flat({cap_H23()}), cap_flat({cap_G22()})};
    for (const bool blind : {false, true})
    {
        const quadriga_lib::flag_list fd = blind ? quadriga_lib::flag_list({"dpc", "blind"}) : quadriga_lib::flag_list("dpc");
        const quadriga_lib::flag_list fw = blind ? quadriga_lib::flag_list({"waterfill", "blind"}) : quadriga_lib::flag_list("waterfill");
        const double d = cap_rate(cm, 1, 20e6, fd, cap_ind_two(), {}, {40.0, 35.0})(0, 0, 0);
        const double w = cap_rate(cm, 1, 20e6, fw, cap_ind_two(), {}, {40.0, 35.0})(0, 0, 0);
        CHECK(cap_close(d, w, 1e-10));
    }

    // A weak second mode (singular values 1 and 0.02) at a high SNR, where it gets power, also blind
    const arma::cx_mat Hw = 1e-6 * arma::cx_mat({{cx(0.6, 0.0), cx(0.0, 0.8)}, {cx(0.8, 0.0), cx(0.0, -0.6)}}) *
                            arma::diagmat(arma::cx_vec({cx(1.0), cx(0.02)}));
    const std::vector<chan_t> cw = {cap_flat({Hw}), cap_flat({cap_G22()})};
    for (const bool blind : {false, true})
    {
        const quadriga_lib::flag_list fd = blind ? quadriga_lib::flag_list({"dpc", "blind"}) : quadriga_lib::flag_list("dpc");
        const quadriga_lib::flag_list fw = blind ? quadriga_lib::flag_list({"waterfill", "blind"}) : quadriga_lib::flag_list("waterfill");
        CHECK(cap_close(cap_rate(cw, 1, 20e6, fd, cap_ind_two(), {}, {70.0, 35.0})(0, 0, 0),
                        cap_rate(cw, 1, 20e6, fw, cap_ind_two(), {}, {70.0, 35.0})(0, 0, 0), 1e-10));
    }
}

TEST_CASE("calc_capacity - DPC under interference, aware and blind")
{
    // Two cells with two Rx nodes each (2 antennas, 3 Tx antennas); every Rx node also has a channel to the other cell
    std::mt19937 gen(8);
    std::vector<std::vector<arma::cx_cube>> hm;
    std::vector<std::vector<arma::uword>> cols;
    for (arma::uword u = 0; u < 4; ++u)
        for (arma::uword b = 0; b < 2; ++b)
        {
            hm.push_back({cap_flat_h({cap_rand(2, 3, gen, (b == u / 2) ? 2e-6 : 1e-6)}, 1)});
            cols.push_back({b, u, 0, 0, u / 2});
        }
    const arma::umat ind = cap_ind(cols);
    // Users with more Rx than Tx antennas: without noticeable interference, blind equals aware also here
    {
        std::vector<std::vector<arma::cx_cube>> h32;
        for (int c = 0; c < 3; ++c)
            h32.push_back({cap_flat_h({cap_rand(3, 2, gen, 1e-6)}, 1)});
        const arma::umat i32 = cap_ind({{0, 0, 0, 0, 0}, {0, 1, 0, 0, 0}, {1, 0, 0, 0, 0}});
        CHECK(arma::approx_equal(quadriga_lib::calc_capacity(h32, 1e6, {"dpc", "blind"}, i32, {}, {30.0, -250.0}),
                                 quadriga_lib::calc_capacity(h32, 1e6, {"dpc"}, i32, {}, {30.0, -250.0}), "reldiff", 1e-11));    }
    for (const double P_i : {30.0, -250.0}) // Interferers at a power that matters and one that does not
    {
        const arma::vec P = {30.0, P_i};
        const arma::cube aware = quadriga_lib::calc_capacity(hm, 1e6, {"dpc"}, ind, {}, P);
        const arma::cube blind = quadriga_lib::calc_capacity(hm, 1e6, {"dpc", "blind"}, ind, {}, P);
        REQUIRE(arma::size(aware) == arma::size(1, 1, 4));
        for (arma::uword g = 0; g < 2; ++g)
        {
            const double a = aware(0, 0, 2 * g) + aware(0, 0, 2 * g + 1), b = blind(0, 0, 2 * g) + blind(0, 0, 2 * g + 1);
            CHECK(a >= b * (1.0 - 1e-5) - 2e-9);
        }
        // Without noticeable interference, the blind rates by the BC covariances equal the aware shares
        if (P_i < 0.0)
            CHECK(arma::approx_equal(blind, aware, "reldiff", 1e-9));
    }

    // NaN in the serving channel of Rx node 0 gives NaN in all slices of its group; with "steered" also in the other
    // cell, which receives the NaN covariance of Tx node 0 as interference
    hm[0][0](0, 0, 0) = cx(nan_cap, 0.0);
    for (const bool blind : {false, true})
        for (const bool steered : {false, true})
        {
            std::vector<std::string> f = {"dpc"};
            if (blind)
                f.push_back("blind");
            if (steered)
                f.push_back("steered");
            const arma::cube r = quadriga_lib::calc_capacity(hm, 1e6, quadriga_lib::flag_list(f), ind, {}, {30.0});
            CHECK(std::isnan(r(0, 0, 0)));
            CHECK(std::isnan(r(0, 0, 1)));
            CHECK(std::isnan(r(0, 0, 2)) == steered);
            CHECK(std::isnan(r(0, 0, 3)) == steered);
        }
}

TEST_CASE("calc_capacity - DPC groups by frequency and steered covariances of several users")
{
    // Two frequencies with the same Tx and Rx nodes are separate groups: the result equals two separate calls
    std::mt19937 gen(21);
    std::vector<std::vector<arma::cx_cube>> hm;
    std::vector<std::vector<arma::uword>> cols;
    for (arma::uword f = 0; f < 2; ++f)
        for (arma::uword u = 0; u < 4; ++u)
            for (arma::uword b = 0; b < 2; ++b)
            {
                hm.push_back({cap_flat_h({cap_rand(2, 3, gen, (b == u / 2) ? 2e-6 : 1e-6)}, 1)});
                cols.push_back({b, u, f, 0, u / 2});
            }
    const arma::umat ind = cap_ind(cols);
    for (const auto &m : std::vector<std::vector<std::string>>{{"dpc"}, {"dpc", "blind", "steered"}})
    {
        const arma::cube both = quadriga_lib::calc_capacity(hm, 1e6, quadriga_lib::flag_list(m), ind, {}, {30.0});
        REQUIRE(arma::size(both) == arma::size(1, 1, 8));
        for (arma::uword f = 0; f < 2; ++f)
        {
            const std::vector<std::vector<arma::cx_cube>> one(hm.begin() + 8 * f, hm.begin() + 8 * f + 8);
            arma::umat ind1 = ind.cols(8 * f, 8 * f + 7);
            ind1.row(2).zeros();
            const arma::cube r = quadriga_lib::calc_capacity(one, 1e6, quadriga_lib::flag_list(m), ind1, {}, {30.0});
            CHECK(arma::approx_equal(r, both.slices(4 * f, 4 * f + 3), "reldiff", 1e-12));
        }
    }

    // Tx node 1 (2 antennas) serves two single-antenna users on orthogonal antennas with the gains 40 and 10 (SNR
    // included): its DPC water-fills p_a = mu - 1/40, p_b = mu - 1/10, mu = (1 + 1/40 + 1/10) / 2, and its covariance is
    // diag(p_a, p_b) at carrier 0 and diag(p_b, p_a) at carrier 1, where the users swap antennas. At carrier 2 its users
    // have zero channels and it interferes with equal power. Rx node 0 receives Tx node 1 by g = [t, 0].
    const double B = 1e6, NF = 9.0, rho0 = cap_rho(30.0, B, NF), rho1 = cap_rho(33.0, B, NF);
    const double s = std::sqrt(10.0 / rho1), t = 0.5e-6;
    const cx h0 = std::polar(1e-6, 0.5);
    arma::cx_cube Ha(1, 2, 3, arma::fill::zeros), Hb(1, 2, 3, arma::fill::zeros), G(1, 2, 3, arma::fill::zeros);
    Ha(0, 0, 0) = 2.0 * s, Hb(0, 1, 0) = s;
    Ha(0, 1, 1) = std::polar(2.0 * s, 1.0), Hb(0, 0, 1) = std::polar(s, -0.4);
    for (arma::uword k = 0; k < 3; ++k)
        G(0, 0, k) = t;
    const std::vector<std::vector<arma::cx_cube>> hs = {{arma::cx_cube(1, 1, 3, arma::fill::value(h0))}, {G}, {Ha}, {Hb}};
    const arma::umat ind2 = cap_ind({{0, 0, 0, 0, 0}, {1, 0, 0, 0, 0}, {1, 1, 0, 0, 1}, {1, 2, 0, 0, 1}});
    const double mu = (1.0 + 1.0 / 40.0 + 1.0 / 10.0) / 2.0, p_a = mu - 1.0 / 40.0, p_b = mu - 1.0 / 10.0;
    const arma::cube r = quadriga_lib::calc_capacity(hs, B, {"dpc", "steered"}, ind2, {}, {30.0, 33.0}, NF);
    REQUIRE(arma::size(r) == arma::size(3, 1, 3));
    const double pw[3] = {p_a, p_b, 0.5};
    for (arma::uword k = 0; k < 3; ++k)
        CHECK(cap_close(r(k, 0, 0), std::log2(1.0 + rho0 * std::norm(h0) / (1.0 + rho1 * t * t * pw[k])), 1e-10));
}

TEST_CASE("calc_capacity - steered interferers transmit with their group's covariance")
{
    // Tx node 1 (2 antennas) serves Rx node 1 on its first antenna only, h = [s, 0]; its channel to Rx node 0, served by
    // Tx node 0, is g = [0, s]. With "steered", node 1 puts all power on antenna 0, which Rx node 0 does not receive;
    // isotropic, it puts half its power on antenna 1. With h = [0, s], the steered beam hits Rx node 0 fully. The same
    // holds for DPC and the three linear precoders, which all beam to the single user.
    const double B = 1e6, NF = 9.0, rho0 = cap_rho(30.0, B, NF), rho1 = cap_rho(33.0, B, NF);
    const cx h0 = std::polar(1e-6, 0.5), s = std::polar(0.8e-6, -0.3);
    const arma::umat ind = cap_ind({{0, 0, 0, 0, 0}, {1, 0, 0, 0, 0}, {1, 1, 0, 0, 1}});
    const arma::cx_mat g = arma::cx_mat({{cx(0.0), s}});
    const double alone = std::log2(1.0 + rho0 * std::norm(h0));
    const double iso = std::log2(1.0 + rho0 * std::norm(h0) / (1.0 + rho1 * std::norm(s) / 2.0));
    const double full = std::log2(1.0 + rho0 * std::norm(h0) / (1.0 + rho1 * std::norm(s)));
    for (const bool aligned : {false, true})
    {
        const arma::cx_mat h1 = aligned ? arma::cx_mat({{cx(0.0), s}}) : arma::cx_mat({{s, cx(0.0)}});
        const std::vector<chan_t> ch = {cap_flat({cap_scalar(h0)}), cap_flat({g}), cap_flat({h1})};
        for (const char *mode : {"dpc", "mrt", "zf", "rzf"})
            for (const bool blind : {false, true})
            {
                std::vector<std::string> f = {mode};
                if (blind)
                    f.push_back("blind");
                const arma::cube r_iso = cap_rate(ch, 2, B, quadriga_lib::flag_list(f), ind, {}, {30.0, 33.0}, NF);
                f.push_back("steered");
                const arma::cube r_st = cap_rate(ch, 2, B, quadriga_lib::flag_list(f), ind, {}, {30.0, 33.0}, NF);
                for (arma::uword k = 0; k < 2; ++k)
                {
                    CHECK(cap_close(r_iso(k, 0, 0), iso, 1e-10));
                    CHECK(cap_close(r_st(k, 0, 0), aligned ? full : alone, 1e-10));
                    CHECK(cap_close(r_st(k, 0, 1), std::log2(1.0 + rho1 * std::norm(s)), 1e-10));
                }
            }
    }

    // With a zero channel to its only Rx node, Tx node 1 serves nobody and interferes with equal power also when steered
    const std::vector<chan_t> chz = {cap_flat({cap_scalar(h0)}), cap_flat({g}), cap_flat({arma::cx_mat(1, 2, arma::fill::zeros)})};
    for (const char *mode : {"dpc", "mrt", "zf", "rzf"})
        CHECK(cap_close(cap_rate(chz, 2, B, {mode, "steered"}, ind, {}, {30.0, 33.0}, NF)(0, 0, 0), iso, 1e-10));

    // Tx node 1 serves three single-antenna Rx nodes with its two antennas, so it cannot zero-force: ZF gives NaN in
    // their slices, and with "steered" the node interferes with equal power; MRT steers away from Rx node 0
    const std::vector<chan_t> ch3 = {cap_flat({cap_scalar(h0)}), cap_flat({g}), cap_flat({arma::cx_mat({{s, cx(0.0)}})}),
                                     cap_flat({arma::cx_mat({{s, cx(0.0)}})}), cap_flat({arma::cx_mat({{s, cx(0.0)}})})};
    const arma::umat ind3 = cap_ind({{0, 0, 0, 0, 0}, {1, 0, 0, 0, 0}, {1, 1, 0, 0, 1}, {1, 2, 0, 0, 1}, {1, 3, 0, 0, 1}});
    const arma::cube zf = quadriga_lib::calc_capacity(cap_hm(ch3, 1), B, {"zf", "steered"}, ind3, {}, {30.0, 33.0}, NF);
    REQUIRE(arma::size(zf) == arma::size(1, 1, 4));
    CHECK(cap_close(zf(0, 0, 0), iso, 1e-10));
    for (arma::uword i = 1; i < 4; ++i)
        CHECK(std::isnan(zf(0, 0, i)));
    const arma::cube mrt = quadriga_lib::calc_capacity(cap_hm(ch3, 1), B, {"mrt", "steered"}, ind3, {}, {30.0, 33.0}, NF);
    CHECK(cap_close(mrt(0, 0, 0), alone, 1e-10));

    // Tx node 1 with 3 antennas serves two Rx nodes on its antennas 0 and 1 with equal gains: steered, it puts half its
    // power on each of them (all modes), and Rx node 0 receives antenna 1 by g = [0, s, 0]; isotropic, a third
    const arma::cx_mat g3 = arma::cx_mat({{cx(0.0), s, cx(0.0)}});
    const std::vector<chan_t> ch2 = {cap_flat({cap_scalar(h0)}), cap_flat({g3}), cap_flat({arma::cx_mat({{s, cx(0.0), cx(0.0)}})}),
                                     cap_flat({arma::cx_mat({{cx(0.0), s, cx(0.0)}})})};
    const arma::umat ind2 = cap_ind({{0, 0, 0, 0, 0}, {1, 0, 0, 0, 0}, {1, 1, 0, 0, 1}, {1, 2, 0, 0, 1}});
    const double half = std::log2(1.0 + rho0 * std::norm(h0) / (1.0 + rho1 * std::norm(s) / 2.0));
    const double third = std::log2(1.0 + rho0 * std::norm(h0) / (1.0 + rho1 * std::norm(s) / 3.0));
    std::vector<std::vector<arma::cx_cube>> hn = cap_hm(ch2, 1);
    hn[3][0](0, 1, 0) = cx(nan_cap, 0.0); // NaN in a serving channel of Tx node 1
    for (const char *mode : {"dpc", "mrt", "zf", "rzf"})
    {
        CHECK(cap_close(quadriga_lib::calc_capacity(cap_hm(ch2, 1), B, {mode, "steered"}, ind2, {}, {30.0, 33.0}, NF)(0, 0, 0), half, 1e-10));
        CHECK(cap_close(quadriga_lib::calc_capacity(cap_hm(ch2, 1), B, {mode}, ind2, {}, {30.0, 33.0}, NF)(0, 0, 0), third, 1e-10));
        // The NaN reaches Rx node 0 only through the steered covariance of Tx node 1
        CHECK(std::isnan(quadriga_lib::calc_capacity(hn, B, {mode, "steered"}, ind2, {}, {30.0, 33.0}, NF)(0, 0, 0)));
        CHECK(cap_close(quadriga_lib::calc_capacity(hn, B, {mode}, ind2, {}, {30.0, 33.0}, NF)(0, 0, 0), third, 1e-10));
    }
}

namespace
{
    // Matrix [n_r, n_t] with entries uniform in [-0.5, 0.5) + j [-0.5, 0.5) times 'scale', from raw std::mt19937 output
    // in the order of the elements (the same draws on all platforms, so that an independent evaluation can check them)
    arma::cx_mat cap_raw(arma::uword n_r, arma::uword n_t, std::mt19937 &gen, double scale = 1.0)
    {
        arma::cx_mat H(n_r, n_t);
        for (auto &x : H)
        {
            const double re = double(gen()) / 4294967296.0 - 0.5;
            const double im = double(gen()) / 4294967296.0 - 0.5;
            x = scale * cx(re, im);
        }
        return H;
    }

    // Users with one carrier each, as frequency responses
    std::vector<std::vector<arma::cx_cube>> cap_users(const std::vector<arma::cx_mat> &H)
    {
        std::vector<std::vector<arma::cx_cube>> hm;
        for (const auto &x : H)
            hm.push_back({cap_flat_h({x}, 1)});
        return hm;
    }
} // namespace

TEST_CASE("calc_capacity - linear precoders in closed form")
{
    // Orthogonal single-antenna users at a fixed SNR with |h|^2 = n_t, as given or by "normalize": every mode sends
    // each user its own beam with the power rho / K, as DPC does: log2(1 + rho n_t / K)
    const double r7 = std::pow(10.0, 0.7), s2 = std::sqrt(2.0);
    for (const double g : {1.0, 0.0})
    {
        const double a = g == 1.0 ? s2 : 2.0, b = g == 1.0 ? s2 : 0.5, c = g == 1.0 ? s2 : 1.0; // Users' amplitudes
        const std::vector<chan_t> orth = {cap_flat({arma::cx_mat({{cx(a), cx(a), cx(0.0), cx(0.0)}})}),
                                          cap_flat({arma::cx_mat({{cx(0.0, b), cx(0.0, -b), cx(0.0), cx(0.0)}})}),
                                          cap_flat({arma::cx_mat({{cx(0.0), cx(0.0), c * cx(0.6, 0.8), -c * cx(0.6, 0.8)}})})};
        for (const char *mode : {"dpc", "mrt", "zf", "rzf"})
        {
            const quadriga_lib::flag_list f = g == 1.0 ? quadriga_lib::flag_list(mode) : quadriga_lib::flag_list({mode, "normalize"});
            const arma::cube r = cap_rate(orth, 3, 1e6, f, {}, {7.0}, {});
            REQUIRE(arma::size(r) == arma::size(3, 1, 3));
            CHECK(arma::approx_equal(r, arma::cube(3, 1, 3, arma::fill::value(std::log2(1.0 + r7 * 4.0 / 3.0))), "reldiff", 1e-10));
        }
    }

    // One single-antenna user in actual mode: all precoders beam to it with the full power, log2(1 + rho |h|^2)
    const double B = 1e6, NF = 9.0, rho = cap_rho(30.0, B, NF);
    const arma::cx_mat h = 1e-6 * arma::cx_mat({{cx(0.3, -0.4), cx(-0.8, 0.1), cx(0.5, 0.6)}});
    for (const char *mode : {"mrt", "zf", "rzf"})
        CHECK(cap_close(cap_rate({cap_flat({h})}, 2, B, {mode}, {}, {}, {30.0}, NF)(1, 0, 0),
                        std::log2(1.0 + rho * arma::accu(arma::square(arma::abs(h)))), 1e-10));

    // A user with two antennas and one with one antenna on the scaled identity a I [3, 3] in actual mode: each of the
    // S = 3 streams reaches its antenna only, with the power rho / S: 2 log2(1 + rho a^2 / 3) and log2(1 + rho a^2 / 3)
    const double a = 0.7e-6, c1 = std::log2(1.0 + rho * a * a / 3.0);
    const std::vector<chan_t> id = {cap_flat({arma::cx_mat({{cx(a), cx(0.0), cx(0.0)}, {cx(0.0), cx(a), cx(0.0)}})}),
                                    cap_flat({arma::cx_mat({{cx(0.0), cx(0.0), cx(a)}})})};
    for (const char *mode : {"mrt", "zf", "rzf"})
    {
        const arma::cube r = cap_rate(id, 2, B, {mode}, {}, {}, {30.0}, NF);
        REQUIRE(arma::size(r) == arma::size(2, 1, 2));
        for (arma::uword k = 0; k < 2; ++k)
        {
            CHECK(cap_close(r(k, 0, 0), 2.0 * c1, 1e-10));
            CHECK(cap_close(r(k, 0, 1), c1, 1e-10));
        }
    }
}

TEST_CASE("calc_capacity - linear precoders of two cells against a reference run")
{
    // Tx node 0 (6 antennas) serves Rx nodes 0 and 1 (2 antennas each), Tx node 1 (2 antennas) Rx nodes 2 and 3 (2 and
    // 1 antennas: 3 streams, so ZF gives NaN there and RZF takes its form with fewer Tx antennas than streams); each Rx
    // node also receives the other Tx node; actual mode. In a second draw, Rx node 2 has one antenna, so that both cells
    // can zero-force. Reference: an independent numpy evaluation (ZF by the pseudo-inverse, RZF with S / rho), with
    // isotropic interferers and with "steered" ones that transmit (rho / S) W W^H, or isotropically where ZF fails.
    // "blind" has no effect on the linear precoders.
    const double nan = nan_cap;
    const double ref_a[3][2][4] = {{{2.3309182847915064, 2.51234249023827, 2.770721938813683, 1.1727061095382165},
                                    {2.2086251163877115, 2.5933056304802253, 2.696061947276874, 1.315739576017}},
                                   {{3.6264594995755406, 3.2581700474330493, nan, nan},
                                    {3.6264594995755406, 3.2581700474330493, nan, nan}},
                                   {{3.7273791843226567, 3.4239855013480023, 3.5410707599996583, 1.2858283495927298},
                                    {3.795020707651644, 3.611370606847146, 3.7796895969996163, 1.4845314295537833}}};
    const double ref_b[3][2][4] = {{{4.0959431226952, 2.567764153995344, 1.0921028933775334, 1.0627634820394176},
                                    {3.939841851403818, 2.965429569104572, 1.0993237638161144, 0.980254106224776}},
                                   {{5.099658133839474, 2.9175373939601816, 1.3628660659957195, 1.228011135091458},
                                    {5.678697118349946, 3.0039861150897584, 1.139765219972909, 1.2744718546047915}},
                                   {{5.316297024912708, 3.532091723012545, 1.4682400917509422, 1.3191744257212483},
                                    {5.816223020685793, 3.589231718792626, 1.2508735480151127, 1.35420206277171}}};
    const char *modes[3] = {"mrt", "zf", "rzf"};
    for (const bool second : {false, true})
    {
        std::mt19937 gen(second ? 72 : 71);
        const arma::uword n_t[2] = {6, 2}, n_r[4] = {2, 2, second ? 1u : 2u, 1}, serv[4] = {0, 0, 1, 1};
        std::vector<std::vector<arma::cx_cube>> hm;
        std::vector<std::vector<arma::uword>> cols;
        for (arma::uword u = 0; u < 4; ++u)
            for (arma::uword b = 0; b < 2; ++b)
            {
                hm.push_back({cap_flat_h({cap_raw(n_r[u], n_t[b], gen, serv[u] == b ? 2e-6 : 1e-6)}, 2)});
                cols.push_back({b, u, 0, 0, serv[u]});
            }
        const arma::umat ind = cap_ind(cols);
        for (int m = 0; m < 3; ++m)
            for (const bool steered : {false, true})
            {
                const quadriga_lib::flag_list f = steered ? quadriga_lib::flag_list({modes[m], "steered"}) : quadriga_lib::flag_list(modes[m]);
                const arma::cube r = quadriga_lib::calc_capacity(hm, 1e6, f, ind, {}, {30.0, 33.0}, 9.0);
                REQUIRE(arma::size(r) == arma::size(2, 1, 4));
                for (arma::uword k = 0; k < 2; ++k)
                    for (arma::uword u = 0; u < 4; ++u)
                    {
                        const double x = second ? ref_b[m][steered][u] : ref_a[m][steered][u];
                        CHECK((std::isnan(x) ? std::isnan(r(k, 0, u)) : cap_close(r(k, 0, u), x, 1e-9)));
                    }
                const quadriga_lib::flag_list fb = steered ? quadriga_lib::flag_list({modes[m], "steered", "blind"}) : quadriga_lib::flag_list({modes[m], "blind"});
                arma::cube rb = quadriga_lib::calc_capacity(hm, 1e6, fb, ind, {}, {30.0, 33.0}, 9.0), rn = r;
                rb.replace(arma::datum::nan, -1.0), rn.replace(arma::datum::nan, -1.0);
                CHECK(arma::approx_equal(rb, rn, "reldiff", 1e-14));
            }
    }
}

TEST_CASE("calc_capacity - linear precoders against each other and against DPC")
{
    // Single-antenna users at a fixed SNR: RZF >= ZF and RZF >= MRT on these draws (no theorem; the independent numpy
    // evaluation gives the smallest margin, 5e-6 of the RZF rate, for ZF at 30 dB)
    std::mt19937 gen(31);
    for (const auto &kt : std::vector<std::pair<arma::uword, arma::uword>>{{4, 4}, {4, 8}, {3, 6}})
        for (int d = 0; d < 2; ++d)
        {
            std::vector<arma::cx_mat> H;
            for (arma::uword u = 0; u < kt.first; ++u)
                H.push_back(cap_raw(1, kt.second, gen));
            for (const double snr : {-10.0, 0.0, 10.0, 20.0, 30.0})
            {
                const double mrt = arma::accu(quadriga_lib::calc_capacity(cap_users(H), NAN, {"mrt"}, {}, {snr}));
                const double zf = arma::accu(quadriga_lib::calc_capacity(cap_users(H), NAN, {"zf"}, {}, {snr}));
                const double rzf = arma::accu(quadriga_lib::calc_capacity(cap_users(H), NAN, {"rzf"}, {}, {snr}));
                CHECK(zf <= rzf * (1.0 + 1e-10));
                CHECK(mrt <= rzf * (1.0 + 1e-10));
            }
        }

    // No linear precoder exceeds the DPC sum capacity, which its stop rule puts at most 1e-5 C + 1e-9 bit below the
    // optimum; users with one and two antennas, also more streams than Tx antennas (ZF gives NaN there)
    std::mt19937 gen2(32);
    for (const auto &s : std::vector<std::vector<arma::uword>>{{2, 2, 4}, {3, 2, 8}, {4, 1, 4}, {3, 2, 3}})
    {
        std::vector<arma::cx_mat> H;
        for (arma::uword u = 0; u < s[0]; ++u)
            H.push_back(cap_raw(s[1], s[2], gen2));
        for (const double snr : {0.0, 20.0})
        {
            const double C = arma::accu(quadriga_lib::calc_capacity(cap_users(H), NAN, {"dpc"}, {}, {snr}));
            for (const char *mode : {"mrt", "zf", "rzf"})
            {
                const double r = arma::accu(quadriga_lib::calc_capacity(cap_users(H), NAN, {mode}, {}, {snr}));
                if (std::string(mode) == "zf" && s[0] * s[1] > s[2])
                    CHECK(std::isnan(r));
                else
                    CHECK(r <= (C + 1e-9) / (1.0 - 1e-5));
            }
        }
    }

    // RZF approaches ZF at a high and MRT at a low SNR: within 1 % at 40 dB and -30 dB on a well-conditioned draw of 4
    // single-antenna users at 8 Tx antennas (numpy: 5.9e-6 and 8.2e-7)
    std::mt19937 gen3(41);
    std::vector<arma::cx_mat> H;
    for (int u = 0; u < 4; ++u)
        H.push_back(cap_raw(1, 8, gen3));
    auto sum = [&](const char *mode, double snr)
    { return arma::accu(quadriga_lib::calc_capacity(cap_users(H), NAN, {mode}, {}, {snr})); };
    CHECK(std::abs(sum("rzf", 40.0) / sum("zf", 40.0) - 1.0) <= 0.01);
    CHECK(std::abs(sum("rzf", -30.0) / sum("mrt", -30.0) - 1.0) <= 0.01);
}

TEST_CASE("calc_capacity - linear precoders with too many streams, equal users and zero channels")
{
    // ZF cannot zero-force 3 streams with 2 Tx antennas, nor two users with the same channel: NaN for ZF only
    std::mt19937 gen(61);
    const std::vector<arma::cx_mat> over = {cap_raw(1, 2, gen), cap_raw(1, 2, gen), cap_raw(1, 2, gen)};
    const arma::cx_mat h = cap_raw(1, 4, gen);
    const std::vector<arma::cx_mat> same = {h, cap_raw(1, 4, gen), h};
    for (const auto &H : {over, same})
        for (const char *mode : {"mrt", "zf", "rzf"})
        {
            const arma::cube r = quadriga_lib::calc_capacity(cap_users(H), NAN, {mode}, {}, {10.0});
            REQUIRE(r.n_elem == 3);
            for (arma::uword u = 0; u < 3; ++u)
                CHECK(std::isnan(r[u]) == (std::string(mode) == "zf"));
        }

    // A user whose channel is zero at carrier 1 is left out there with rate 0; the others get what they get without it
    std::vector<std::vector<arma::cx_cube>> hm;
    for (int u = 0; u < 3; ++u)
    {
        arma::cx_cube c(1, 4, 2);
        c.slice(0) = cap_raw(1, 4, gen, 1e-6), c.slice(1) = cap_raw(1, 4, gen, 1e-6);
        hm.push_back({c});
    }
    hm[1][0].slice(1).zeros();
    const std::vector<std::vector<arma::cx_cube>> two = {hm[0], hm[2]};
    for (const char *mode : {"mrt", "zf", "rzf"})
    {
        const arma::cube r = quadriga_lib::calc_capacity(hm, 1e6, {mode}, {}, {}, {30.0});
        const arma::cube r2 = quadriga_lib::calc_capacity(two, 1e6, {mode}, {}, {}, {30.0});
        CHECK(r(1, 0, 1) == 0.0);
        CHECK(r(0, 0, 1) > 0.0);
        CHECK(cap_close(r(1, 0, 0), r2(1, 0, 0), 1e-12));
        CHECK(cap_close(r(1, 0, 2), r2(1, 0, 1), 1e-12));
    }

    // An Rx antenna with a zero channel: its MRT or RZF column is zero and keeps its power rho / S unused, so the rates
    // equal those without that antenna at the power (S - 1) / S (no interference: the antenna receives nothing);
    // ZF cannot zero-force
    const arma::cx_mat Hz = arma::join_cols(cap_raw(1, 4, gen, 1e-6), arma::cx_mat(1, 4, arma::fill::zeros));
    const std::vector<arma::cx_mat> with = {cap_raw(2, 4, gen, 1e-6), Hz}, without = {with[0], arma::cx_mat(Hz.row(0))};
    for (const char *mode : {"mrt", "zf", "rzf"})
    {
        const arma::cube r = quadriga_lib::calc_capacity(cap_users(with), 1e6, {mode}, {}, {}, {30.0});
        const arma::cube r2 = quadriga_lib::calc_capacity(cap_users(without), 1e6, {mode}, {}, {}, {30.0 + 10.0 * std::log10(0.75)});
        if (std::string(mode) == "zf")
            CHECK(r.has_nan());
        else
            CHECK(arma::approx_equal(r, r2, "reldiff", 1e-10));
    }

    // ZF on two single-antenna users h_1 = [1, 0] and h_2 = [1, e] / g (unit-norm rows: smallest eigenvalue of H H^H
    // about e^2 / 4 of its trace, 1e-10 and 1e-14 here): zero-forcing at e = 2e-5, NaN at e = 2e-7, also when user 2 is
    // 125 dB weaker. The bound 1e-4 allows for the rounding of a solve with the condition number 4e10.
    for (const double e : {2e-5, 2e-7})
        for (const double g : {1.0, std::pow(10.0, 6.25)})
        {
            const std::vector<arma::cx_mat> H2 = {1e-6 * arma::cx_mat({{cx(1.0), cx(0.0)}}), 1e-6 / g * arma::cx_mat({{cx(1.0), cx(e)}})};
            const arma::cube r = quadriga_lib::calc_capacity(cap_users(H2), 1e6, {"zf"}, {}, {}, {46.0});
            CHECK(r.has_nan() == (e < 1e-6));
            if (e > 1e-6) // Zero-forcing costs the factor e^2 / (1 + e^2) in power at user 1
            {
                const double rho = cap_rho(46.0, 1e6, 9.0);
                CHECK(std::abs(r[0] / std::log2(1.0 + rho * 1e-12 / 2.0 * e * e / (1.0 + e * e)) - 1.0) <= 1e-4);
            }
        }
}

TEST_CASE("calc_capacity - RZF of parallel channels at a very high SNR")
{
    // Users 0 and 2 with the same channel, user 1 with another one, 4 Tx antennas, fixed SNR with "normalize". The
    // Cholesky pivots of the regularized Gram matrix that RZF solves with are 6.7e5 apart at 60 dB, 6.7e8 at 90 dB,
    // 6.7e9 at 100 dB and 6.7e11 at 120 dB. Above 1e9 rounding makes the rates inaccurate (100 dB: 32.856 instead of
    // 32.874 bit, 120 dB: 26.4 instead of 39.5 bit for user 1), so RZF gives NaN there; MRT solves nothing and stays
    // finite. Reference: an mpmath evaluation with 50 digits; the bounds allow for the rounding of the solve (a probe
    // on random groups: at most 6e-9 below the ratio 1e7 and 1.1e-5 below 1e9).
    const arma::cx_mat ha = {{cx(1.2, 0.3), cx(-0.4, 0.9), cx(0.2, -0.7), cx(0.5, -1.1)}};
    const arma::cx_mat hb = {{cx(0.8, 0.1), cx(-0.9, 0.4), cx(0.7, -0.2), cx(0.3, 0.6)}};
    const std::vector<arma::cx_mat> H = {ha, hb, ha};
    const double ref60[3] = {0.9999990835454626, 19.58619811570352, 0.9999990835454626};
    const double ref90[3] = {0.9999999990835438, 29.551981319424044, 0.9999999990835438};
    const arma::cube r60 = quadriga_lib::calc_capacity(cap_users(H), NAN, {"rzf", "normalize"}, {}, {60.0});
    const arma::cube r90 = quadriga_lib::calc_capacity(cap_users(H), NAN, {"rzf", "normalize"}, {}, {90.0});
    REQUIRE(r60.n_elem == 3);
    REQUIRE(r90.n_elem == 3);
    for (arma::uword u = 0; u < 3; ++u)
    {
        CHECK(cap_close(r60[u], ref60[u], 1e-8));
        CHECK(cap_close(r90[u], ref90[u], 2e-5));
    }
    for (const double snr : {100.0, 120.0})
    {
        const arma::cube r = quadriga_lib::calc_capacity(cap_users(H), NAN, {"rzf", "normalize"}, {}, {snr});
        const arma::cube m = quadriga_lib::calc_capacity(cap_users(H), NAN, {"mrt", "normalize"}, {}, {snr});
        REQUIRE(r.n_elem == 3);
        for (arma::uword u = 0; u < 3; ++u)
        {
            CHECK(std::isnan(r[u]));
            CHECK(std::isfinite(m[u]));
        }
    }
}


// ---- Uplink ("uplink"): each UT transmits with its own power to its serving BS ----

namespace
{
    // Frequency responses with one carrier, one channel per matrix
    std::vector<std::vector<arma::cx_cube>> ul_hm(const std::vector<arma::cx_mat> &H)
    {
        std::vector<std::vector<arma::cx_cube>> out;
        for (const auto &h : H)
            out.push_back(cap_flat_h({h}, 1));
        return out;
    }

    // Flags "uplink", the mode m (none if empty) and the extra flags
    quadriga_lib::flag_list ul_flags(const std::string &m, std::vector<std::string> extra = {})
    {
        extra.push_back("uplink");
        if (!m.empty())
            extra.push_back(m);
        return quadriga_lib::flag_list(std::move(extra));
    }

    arma::cx_mat ul_mat(arma::uword n_r, arma::uword n_c, std::initializer_list<cx> v) // Column-major
    {
        arma::cx_mat m(n_r, n_c);
        arma::uword i = 0;
        for (const cx x : v)
            m[i++] = x;
        return m;
    }

    bool ul_near(const arma::vec &a, const arma::vec &b, double tol)
    {
        if (a.n_elem != b.n_elem)
            return false;
        for (arma::uword i = 0; i < a.n_elem; ++i)
            if (!(std::abs(a[i] - b[i]) <= tol * std::max(1.0, std::abs(b[i]))))
                return false;
        return true;
    }

    arma::vec ul_vec(const arma::cube &x) { return arma::vectorise(x); }
} // namespace

TEST_CASE("calc_capacity - uplink of single-antenna UTs in closed form")
{
    // One BS antenna, two single-antenna UTs of one BS (no channel index), the fixed SNR rho = 10 of each UT
    using quadriga_lib::calc_capacity;
    const cx g0(0.8, 0.3), g1(0.5, -0.6);
    const double a0 = std::norm(g0), a1 = std::norm(g1), rho = 10.0;
    const auto hm = ul_hm({cap_scalar(g0), cap_scalar(g1)});
    auto r = [&](const std::string &m) { return ul_vec(calc_capacity(hm, NAN, ul_flags(m), {}, {10.0})); };

    // Each UT alone; together, the linear receivers count the other UT as noise; SIC decodes UT 1 first
    const arma::vec alone = {std::log2(1.0 + rho * a0), std::log2(1.0 + rho * a1)};
    const arma::vec lin = {std::log2(1.0 + rho * a0 / (1.0 + rho * a1)), std::log2(1.0 + rho * a1 / (1.0 + rho * a0))};
    const arma::vec sic = {alone[0], std::log2(1.0 + rho * (a0 + a1)) - alone[0]};
    for (const char *m : {"", "waterfill"})
        CHECK(ul_near(r(m), alone, 1e-10));
    for (const char *m : {"mrc", "mmse"})
        CHECK(ul_near(r(m), lin, 1e-10));
    for (const char *m : {"sic", "mac"})
        CHECK(ul_near(r(m), sic, 1e-10));
    const arma::vec zf = r("zf"); // Two streams at one BS antenna
    CHECK(zf.n_elem == 2);
    CHECK((std::isnan(zf[0]) && std::isnan(zf[1])));

    // Tx power per UT; the noise figure of the BS is 5 dB unless given, that of the UT in the downlink 9 dB
    const arma::vec p = ul_vec(calc_capacity(hm, 1e6, ul_flags(""), {}, {}, {-90.0, -95.0}));
    CHECK(ul_near(p, {std::log2(1.0 + cap_rho(-90.0, 1e6, 5.0) * a0), std::log2(1.0 + cap_rho(-95.0, 1e6, 5.0) * a1)}, 1e-10));
    const arma::vec p7 = ul_vec(calc_capacity(hm, 1e6, ul_flags(""), {}, {}, {-90.0, -95.0}, 7.0));
    CHECK(ul_near(p7, {std::log2(1.0 + cap_rho(-90.0, 1e6, 7.0) * a0), std::log2(1.0 + cap_rho(-95.0, 1e6, 7.0) * a1)}, 1e-10));
    const arma::vec d = ul_vec(calc_capacity(hm, 1e6, {}, {}, {}, {-90.0}));
    CHECK(ul_near(d, {std::log2(1.0 + cap_rho(-90.0, 1e6, 9.0) * a0), std::log2(1.0 + cap_rho(-90.0, 1e6, 9.0) * a1)}, 1e-10));

    // A UT with two antennas at one BS antenna sends half its power on each
    const cx b0(0.3, -0.4), b1(-0.7, 0.2);
    const auto h2 = ul_hm({ul_mat(1, 2, {b0, b1})});
    for (const char *m : {"", "mrc", "mmse", "sic"})
        CHECK(ul_near(ul_vec(calc_capacity(h2, NAN, ul_flags(m), {}, {10.0})),
                      {std::log2(1.0 + rho * (std::norm(b0) + std::norm(b1)) / 2.0)}, 1e-10));
    CHECK(ul_near(ul_vec(calc_capacity(h2, NAN, ul_flags("waterfill"), {}, {10.0})),
                  {std::log2(1.0 + rho * (std::norm(b0) + std::norm(b1)))}, 1e-10));
    CHECK(std::isnan(calc_capacity(h2, NAN, ul_flags("zf"), {}, {10.0})(0, 0, 0))); // Two streams at one BS antenna

    // One UT with two antennas at three BS antennas: MRC keeps the range of its channel, as MMSE and SIC do
    const arma::cx_mat G = ul_mat(3, 2, {cx(0.9, 0.1), cx(-0.2, 0.4), cx(0.3, -0.5), cx(0.1, 0.7), cx(0.6, 0.0), cx(-0.4, -0.3)});
    const double c3 = cap_logdet2(arma::eye<arma::cx_mat>(2, 2) + rho / 2.0 * G.t() * G);
    for (const char *m : {"", "mrc", "zf", "mmse", "sic"})
        CHECK(ul_near(ul_vec(calc_capacity(ul_hm({G}), NAN, ul_flags(m), {}, {10.0})), {c3}, 1e-10));
}

TEST_CASE("calc_capacity - uplink receivers at two BS antennas in closed form")
{
    // Two single-antenna UTs, channels g0, g1 [2, 1] to a BS with two antennas, rho = 10
    using quadriga_lib::calc_capacity;
    const arma::cx_mat g0 = ul_mat(2, 1, {cx(0.9, 0.2), cx(-0.3, 0.5)}), g1 = ul_mat(2, 1, {cx(0.4, -0.6), cx(0.7, 0.1)});
    const double rho = 10.0, n0 = arma::norm(g0) * arma::norm(g0), n1 = arma::norm(g1) * arma::norm(g1);
    const double c01 = std::norm(arma::cdot(g0, g1)); // |g0^H g1|^2
    const auto hm = ul_hm({g0, g1});
    auto r = [&](const std::string &m) { return ul_vec(calc_capacity(hm, NAN, ul_flags(m), {}, {10.0})); };

    // MRC: rho |g0|^4 / (|g0|^2 + rho |g0^H g1|^2); MMSE: rho g0^H (I + rho g1 g1^H)^-1 g0; ZF: rho / [(G^H G)^-1]_00
    const arma::vec mrc = {std::log2(1.0 + rho * n0 * n0 / (n0 + rho * c01)), std::log2(1.0 + rho * n1 * n1 / (n1 + rho * c01))};
    const arma::vec mmse = {std::log2(1.0 + rho * (n0 - rho * c01 / (1.0 + rho * n1))),
                            std::log2(1.0 + rho * (n1 - rho * c01 / (1.0 + rho * n0)))};
    const double det = n0 * n1 - c01;
    const arma::vec zf = {std::log2(1.0 + rho * det / n1), std::log2(1.0 + rho * det / n0)};
    const double sum = std::log2(1.0 + rho * (n0 + n1) + rho * rho * det);
    const arma::vec sic = {std::log2(1.0 + rho * n0), sum - std::log2(1.0 + rho * n0)};
    CHECK(ul_near(r("mrc"), mrc, 1e-10));
    CHECK(ul_near(r("mmse"), mmse, 1e-10));
    CHECK(ul_near(r("zf"), zf, 1e-10));
    CHECK(ul_near(r("sic"), sic, 1e-10));
    CHECK(ul_near(r("mac"), sic, 1e-10));
    CHECK(ul_near(r(""), {std::log2(1.0 + rho * n0), std::log2(1.0 + rho * n1)}, 1e-10));

    // "reverse": the downlink channels g^T give the same uplink; the uplink channels with "reverse" alone give the
    // downlink of g^T
    const auto hd = ul_hm({arma::cx_mat(g0.st()), arma::cx_mat(g1.st())});
    for (const char *m : {"", "waterfill", "mrc", "zf", "mmse", "sic", "mac"})
        CHECK(ul_near(ul_vec(calc_capacity(hd, NAN, ul_flags(m, {"reverse"}), {}, {10.0})), r(m), 1e-10));
    for (const char *m : {"", "waterfill", "dpc", "mrt", "zf", "rzf"})
    {
        const quadriga_lib::flag_list f = (*m == 0) ? quadriga_lib::flag_list() : quadriga_lib::flag_list(m);
        const quadriga_lib::flag_list fr = (*m == 0) ? quadriga_lib::flag_list("reverse") : quadriga_lib::flag_list({std::string(m), "reverse"});
        CHECK(ul_near(ul_vec(calc_capacity(hm, NAN, fr, {}, {10.0})), ul_vec(calc_capacity(hd, NAN, f, {}, {10.0})), 1e-10));
    }

    // The channel form transposes the frequency responses of freq_response (single precision)
    const std::vector<chan_t> cu = {cap_flat({g0}), cap_flat({g1})}, cd = {cap_flat({g0.st()}), cap_flat({g1.st()})};
    CHECK(ul_near(ul_vec(calc_capacity(cd, {0.0, 0.5}, 1e6, ul_flags("mmse", {"reverse"}), {}, {10.0})),
                  ul_vec(calc_capacity(cu, {0.0, 0.5}, 1e6, ul_flags("mmse"), {}, {10.0})), 1e-5));

    // Orthogonal channels: all modes give each UT its own link
    const auto ho = ul_hm({ul_mat(2, 1, {cx(0.8, 0.1), cx(0.0, 0.0)}), ul_mat(2, 1, {cx(0.0, 0.0), cx(-0.2, 0.6)})});
    const arma::vec own = {std::log2(1.0 + rho * 0.65), std::log2(1.0 + rho * 0.40)};
    for (const char *m : {"", "waterfill", "mrc", "zf", "mmse", "sic", "mac"})
        CHECK(ul_near(ul_vec(calc_capacity(ho, NAN, ul_flags(m), {}, {10.0})), own, 1e-10));
}

TEST_CASE("calc_capacity - uplink interference of the UTs of other cells")
{
    // Two BSs with one antenna; UTs 0, 1 served by BS 0, UTs 2, 3 by BS 1; all links, gain g[b][u]
    using quadriga_lib::calc_capacity;
    const cx g[2][4] = {{cx(0.9, 0.1), cx(0.5, -0.4), cx(0.3, 0.2), cx(-0.1, 0.25)},
                        {cx(0.2, -0.1), cx(0.15, 0.3), cx(0.8, 0.5), cx(0.6, -0.2)}};
    std::vector<arma::cx_mat> H;
    std::vector<std::vector<arma::uword>> cols;
    for (arma::uword b = 0; b < 2; ++b)
        for (arma::uword u = 0; u < 4; ++u)
            H.push_back(cap_scalar(g[b][u])), cols.push_back({b, u, 0, 0, u / 2});
    const auto hm = ul_hm(H);
    const arma::umat ind = cap_ind(cols);
    auto n = [&](arma::uword b, arma::uword u) { return std::norm(g[b][u]); };
    const double rho = 10.0;
    auto r = [&](const std::string &m) { return ul_vec(calc_capacity(hm, NAN, ul_flags(m), ind, {10.0})); };

    // Each UT alone: the other cell sends one UT at a time, its mean covariance
    const double R0 = 1.0 + rho * (n(0, 2) + n(0, 3)) / 2.0, R1 = 1.0 + rho * (n(1, 0) + n(1, 1)) / 2.0;
    const arma::vec single = {std::log2(1.0 + rho * n(0, 0) / R0), std::log2(1.0 + rho * n(0, 1) / R0),
                              std::log2(1.0 + rho * n(1, 2) / R1), std::log2(1.0 + rho * n(1, 3) / R1)};
    CHECK(ul_near(r(""), single, 1e-10));
    CHECK(ul_near(r("waterfill"), single, 1e-10));

    // All UTs together: the UTs of the other cell all transmit
    const double M0 = 1.0 + rho * (n(0, 2) + n(0, 3)), M1 = 1.0 + rho * (n(1, 0) + n(1, 1));
    const arma::vec mmse = {std::log2(1.0 + rho * n(0, 0) / (M0 + rho * n(0, 1))), std::log2(1.0 + rho * n(0, 1) / (M0 + rho * n(0, 0))),
                            std::log2(1.0 + rho * n(1, 2) / (M1 + rho * n(1, 3))), std::log2(1.0 + rho * n(1, 3) / (M1 + rho * n(1, 2)))};
    const arma::vec sic = {std::log2(1.0 + rho * n(0, 0) / M0), std::log2(1.0 + rho * n(0, 1) / (M0 + rho * n(0, 0))),
                           std::log2(1.0 + rho * n(1, 2) / M1), std::log2(1.0 + rho * n(1, 3) / (M1 + rho * n(1, 2)))};
    CHECK(ul_near(r("mmse"), mmse, 1e-10));
    CHECK(ul_near(r("mrc"), mmse, 1e-10));
    CHECK(ul_near(r("sic"), sic, 1e-10));
    CHECK(ul_near(r("mac"), sic, 1e-10));
    CHECK(ul_near(ul_vec(calc_capacity(hm, NAN, ul_flags("mac", {"blind"}), ind, {10.0})), sic, 1e-10));

    // Tx power per UT (row 1 of the index)
    const arma::vec P = {-90.0, -93.0, -96.0, -99.0};
    arma::vec q(4);
    for (arma::uword u = 0; u < 4; ++u)
        q[u] = cap_rho(P[u], 1e6, 5.0);
    const double Rp = 1.0 + (q[2] * n(0, 2) + q[3] * n(0, 3)) / 2.0;
    const arma::vec rp = ul_vec(calc_capacity(hm, 1e6, ul_flags(""), ind, {}, P));
    CHECK(std::abs(rp[0] - std::log2(1.0 + q[0] * n(0, 0) / Rp)) <= 1e-10 * rp[0]);
    CHECK(std::abs(rp[1] - std::log2(1.0 + q[1] * n(0, 1) / Rp)) <= 1e-10 * rp[1]);
}

TEST_CASE("calc_capacity - uplink MAC capacity by iterative water-filling")
{
    using quadriga_lib::calc_capacity;

    // Three UTs with two antennas at three BS antennas, Tx powers -80, -86, -92 dBm, 1 MHz, NF 5 dB:
    // G_u(i, j) = (1 + 0.5 cos(u + 2 i + 3 j)) exp(j 0.37 (5 u + 3 i + 7 j)^2). An independent numpy run (projected
    // gradient ascent, duality gap 3e-16) gives the sum capacity 30.405465287093623 and, with equal power on the UT
    // antennas, the sum 29.701458858193714
    std::vector<arma::cx_mat> H;
    for (int u = 0; u < 3; ++u)
    {
        arma::cx_mat G(3, 2);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 2; ++j)
            {
                const double a = 1.0 + 0.5 * std::cos(double(u + 2 * i + 3 * j)), q = double(5 * u + 3 * i + 7 * j);
                G(i, j) = std::polar(a, 0.37 * q * q);
            }
        H.push_back(G);
    }
    const auto hm = ul_hm(H);
    const arma::vec P = {-80.0, -86.0, -92.0};
    const double C_mac = arma::accu(calc_capacity(hm, 1e6, ul_flags("mac"), {}, {}, P));
    const double C_sic = arma::accu(calc_capacity(hm, 1e6, ul_flags("sic"), {}, {}, P));
    CHECK(std::abs(C_mac - 30.405465287093623) <= 1e-9 * C_mac); // Stop rule 1e-10 C
    CHECK(std::abs(C_sic - 29.701458858193714) <= 1e-10 * C_sic);

    // With a fixed SNR: equal power <= MAC <= DPC of the same channels with the summed power (sum-power duality)
    const double s_mac = arma::accu(calc_capacity(hm, NAN, ul_flags("mac"), {}, {10.0}));
    const double s_sic = arma::accu(calc_capacity(hm, NAN, ul_flags("sic"), {}, {10.0}));
    const double s_dpc = arma::accu(calc_capacity(hm, NAN, {"dpc", "reverse"}, {}, {10.0 + 10.0 * std::log10(3.0)}));
    CHECK(s_sic < s_mac);
    CHECK(s_mac < s_dpc * (1.0 + 1e-5) + 2e-9); // DPC stops up to 1e-5 of its sum below the optimum

    // Two single-antenna UTs at three BS antennas (fewer UT than BS antennas): each sends its full power, so MAC is SIC
    const auto h3 = ul_hm({ul_mat(3, 1, {cx(0.9, 0.2), cx(-0.3, 0.5), cx(0.1, 0.1)}), ul_mat(3, 1, {cx(0.4, -0.6), cx(0.7, 0.1), cx(0.2, 0.3)})});
    CHECK(ul_near(ul_vec(calc_capacity(h3, NAN, ul_flags("mac"), {}, {10.0})), ul_vec(calc_capacity(h3, NAN, ul_flags("sic"), {}, {10.0})), 1e-10));

    // One UT: water-filling over its channel
    const auto h1 = ul_hm({H[0]});
    CHECK(ul_near(ul_vec(calc_capacity(h1, NAN, ul_flags("mac"), {}, {10.0})),
                  ul_vec(calc_capacity(h1, NAN, ul_flags("waterfill"), {}, {10.0})), 1e-10));

    // Duality: two single-antenna UTs with mirrored real channels share the summed power equally in the DPC optimum,
    // so the DPC shares of the reversed channels equal the uplink shares, UT by UT
    const auto hs = ul_hm({ul_mat(2, 1, {cx(1.0, 0.0), cx(0.4, 0.0)}), ul_mat(2, 1, {cx(0.4, 0.0), cx(1.0, 0.0)})});
    const arma::vec up = ul_vec(calc_capacity(hs, NAN, ul_flags("mac"), {}, {10.0}));
    const arma::vec dn = ul_vec(calc_capacity(hs, NAN, {"dpc", "reverse"}, {}, {10.0 + 10.0 * std::log10(2.0)}));
    CHECK(ul_near(dn, up, 1e-4));
    CHECK(up[0] > up[1] + 0.1); // UT 0 is decoded last

    // Interference on the first BS antenna, a UT with two antennas G = 0.8 I: aware water-filling moves power to the
    // second antenna, "blind" splits it equally; the rate counts the interference in both
    const double rho = 10.0, c2 = 0.81, g2 = 0.64;
    const std::vector<arma::cx_mat> Hi = {ul_mat(2, 2, {0.8, 0.0, 0.0, 0.8}), ul_mat(2, 1, {0.9, 0.0}), ul_mat(1, 2, {0.2, 0.1}),
                                          cap_scalar(1.0)};
    const arma::umat ii = cap_ind({{0, 0, 0, 0, 0}, {0, 1, 0, 0, 1}, {1, 0, 0, 0, 0}, {1, 1, 0, 0, 1}});
    const arma::vec lambda = {rho * g2 / (1.0 + rho * c2), rho * g2};
    const arma::vec p = cap_wf(lambda, 1.0);
    const double aware = std::log2(1.0 + p[0] * lambda[0]) + std::log2(1.0 + p[1] * lambda[1]);
    const double blind = std::log2(1.0 + lambda[0] / 2.0) + std::log2(1.0 + lambda[1] / 2.0);
    for (const char *m : {"mac", "waterfill"})
    {
        CHECK(std::abs(calc_capacity(ul_hm(Hi), NAN, ul_flags(m), ii, {10.0})(0, 0, 0) - aware) <= 1e-9 * aware);
        CHECK(std::abs(calc_capacity(ul_hm(Hi), NAN, ul_flags(m, {"blind"}), ii, {10.0})(0, 0, 0) - blind) <= 1e-9 * blind);
    }
    CHECK(aware > blind + 0.01);
}

TEST_CASE("calc_capacity - uplink steered interferers send their water-filled covariance")
{
    // BS 0 and UT 0 with one antenna; UT 1 with two antennas reaches BS 1 only on its first antenna and BS 0 only on
    // its second. Water-filling puts all its power on the first antenna, so with "steered" it does not interfere at BS 0
    using quadriga_lib::calc_capacity;
    const std::vector<arma::cx_mat> H = {cap_scalar(1.0), ul_mat(1, 2, {0.0, 1.0}), cap_scalar(0.5), ul_mat(1, 2, {1.0, 0.0})};
    const auto hm = ul_hm(H);
    const arma::umat ind = cap_ind({{0, 0, 0, 0, 0}, {0, 1, 0, 0, 1}, {1, 0, 0, 0, 0}, {1, 1, 0, 0, 1}});
    const double iso = std::log2(1.0 + 10.0 / 6.0), steered = std::log2(11.0), ut1 = std::log2(1.0 + 10.0 / 3.5);
    for (const char *m : {"waterfill", "mac"})
    {
        CHECK(ul_near(ul_vec(calc_capacity(hm, NAN, ul_flags(m), ind, {10.0})), {iso, ut1}, 1e-10));
        CHECK(ul_near(ul_vec(calc_capacity(hm, NAN, ul_flags(m, {"steered"}), ind, {10.0})), {steered, ut1}, 1e-10));
    }
    // Equal power: the default is what the UTs send
    for (const char *m : {"", "mmse", "sic"})
        CHECK(ul_near(ul_vec(calc_capacity(hm, NAN, ul_flags(m, {"steered"}), ind, {10.0})),
                      ul_vec(calc_capacity(hm, NAN, ul_flags(m), ind, {10.0})), 1e-12));
}

TEST_CASE("calc_capacity - uplink interference of a cell with two water-filling UTs")
{
    // BS 0 and UT 0 with one antenna, gain 1; BS 1 with two antennas serves UT 1 and UT 2 with two antennas each over
    // G_1 = diag(1, 0.5), G_2 = diag(0.5, 0.8); they reach BS 0 over [0.6, 0] and [0, 0.6]; rho = 10.
    // Water-filling alone puts 0.65 of UT 1's power on its first antenna and 0.378125 of UT 2's (closed form); the
    // iterative water-filling of the group, 1 and 0 (an independent numpy search), so UT 2 sends on its second antenna.
    // Each UT alone, the two UTs of BS 1 take turns (weight 1/2); together, both interfere fully
    using quadriga_lib::calc_capacity;
    const std::vector<arma::cx_mat> H = {cap_scalar(1.0), ul_mat(1, 2, {0.6, 0.0}), ul_mat(1, 2, {0.0, 0.6}),
                                         ul_mat(2, 1, {0.3, 0.2}), ul_mat(2, 2, {1.0, 0.0, 0.0, 0.5}), ul_mat(2, 2, {0.5, 0.0, 0.0, 0.8})};
    const arma::umat ind = cap_ind({{0, 0, 0, 0, 0}, {0, 1, 0, 0, 1}, {0, 2, 0, 0, 1}, {1, 0, 0, 0, 0}, {1, 1, 0, 0, 1}, {1, 2, 0, 0, 1}});
    const auto hm = ul_hm(H);
    auto ut0 = [&](const quadriga_lib::flag_list &f) { return calc_capacity(hm, NAN, f, ind, {10.0})(0, 0, 0); };
    auto rate = [](double R) { return std::log2(1.0 + 10.0 / R); };
    const double iso = 3.6, alone = 3.6 * (0.65 + 1.0 - 0.378125), group = 3.6 * (1.0 + 1.0);
    CHECK(std::abs(ut0(ul_flags("waterfill")) - rate(1.0 + iso / 2.0)) <= 1e-10);
    CHECK(std::abs(ut0(ul_flags("")) - rate(1.0 + iso / 2.0)) <= 1e-10);
    CHECK(std::abs(ut0(ul_flags("waterfill", {"steered"})) - rate(1.0 + alone / 2.0)) <= 1e-10);
    CHECK(std::abs(ut0(ul_flags("mac")) - rate(1.0 + iso)) <= 1e-10);
    CHECK(std::abs(ut0(ul_flags("mac", {"steered"})) - rate(1.0 + group)) <= 1e-6);
    CHECK(std::abs(ut0(ul_flags("mmse", {"steered"})) - rate(1.0 + iso)) <= 1e-10);
}

TEST_CASE("calc_capacity - uplink of TR 38.901 channels")
{
    // One site with three sectors and two UTs per cell, all links: uplink channels and the reversed downlink give the
    // same uplink rates; interference lowers the rate of each UT alone
    const auto bs = quadriga_lib::generate_antenna<double>("3gpp", 10.0, 3.5e9, {}, {2, 2, 1, 1});
    const auto ut = quadriga_lib::generate_antenna<double>("xpol", 10.0, 3.5e9);
    arma::umat ind, ind_u;
    const auto dl = quadriga_lib::get_channels_tr38901({bs}, {ut}, "UMa", {3.5e9}, 2, 17, "all", {}, {0.0}, {}, {}, {}, {}, {},
                                                       {}, "", NAN, {}, {}, {}, {}, nullptr, nullptr, &ind);
    const auto ul = quadriga_lib::get_channels_tr38901({bs}, {ut}, "UMa", {3.5e9}, 2, 17, {"all", "uplink"}, {}, {0.0}, {}, {}, {},
                                                       {}, {}, {}, "", NAN, {}, {}, {}, {}, nullptr, nullptr, &ind_u);
    REQUIRE(arma::all(arma::vectorise(ind == ind_u)));
    REQUIRE(ul[0].coeff[0].n_rows == 4); // [n_bs, n_ut]
    REQUIRE(ul[0].coeff[0].n_cols == 2);
    const arma::vec grid = arma::linspace(-0.5, 0.5, 12);
    std::vector<quadriga_lib::channel<double>> serving;
    arma::uvec keep(ind.n_cols, arma::fill::zeros);
    for (arma::uword c = 0; c < ind.n_cols; ++c)
        if (ind(0, c) == ind(4, c))
            serving.push_back(ul[c]), keep(c) = 1;
    const arma::umat ind_s = ind.cols(arma::find(keep));
    for (const char *m : {"", "waterfill", "mrc", "zf", "mmse", "sic", "mac"})
    {
        const arma::cube a = quadriga_lib::calc_capacity(ul, grid, 20e6, ul_flags(m), ind, {}, {23.0});
        const arma::cube b = quadriga_lib::calc_capacity(dl, grid, 20e6, ul_flags(m, {"reverse"}), ind, {}, {23.0});
        REQUIRE(arma::size(a) == arma::size(12, 1, 6));
        CHECK(a.is_finite());
        CHECK(a.min() >= 0.0);
        CHECK(ul_near(ul_vec(a), ul_vec(b), 1e-4));
    }
    const arma::cube all = quadriga_lib::calc_capacity(ul, grid, 20e6, ul_flags(""), ind, {}, {23.0});
    const arma::cube alone = quadriga_lib::calc_capacity(serving, grid, 20e6, ul_flags(""), ind_s, {}, {23.0});
    CHECK(arma::all(arma::vectorise(all) < arma::vectorise(alone)));
}

TEST_CASE("calc_capacity - uplink input validation")
{
    using quadriga_lib::calc_capacity;
    const arma::cx_mat h = cap_scalar(cx(1e-6, 0.0));
    const std::vector<std::vector<arma::cx_cube>> hm = {cap_flat_h({h}, 2), cap_flat_h({h}, 2)};
    const arma::umat ind = cap_ind_two();

    CHECK_NOTHROW(calc_capacity(hm, NAN, ul_flags("mac", {"reverse", "blind", "steered", "normalize"}), ind, {3.0}));
    CHECK_NOTHROW(calc_capacity(hm, NAN, {"dpc", "reverse", "blind", "steered"}, ind, {3.0}));
    for (const char *m : {"dpc", "mrt", "rzf"})
        CHECK_THROWS_MATCHES(calc_capacity(hm, NAN, ul_flags(m)), std::invalid_argument,
                             Message("Flag '" + std::string(m) + "' cannot be used with 'uplink'."));
    for (const char *m : {"mrc", "mmse", "sic", "mac"})
        CHECK_THROWS_MATCHES(calc_capacity(hm, NAN, {m}), std::invalid_argument,
                             Message("Flag '" + std::string(m) + "' needs 'uplink'."));
    CHECK_THROWS_MATCHES(calc_capacity(hm, 1e6, {}, {}, {}, {20.0}, {5.0, 7.0}), std::invalid_argument,
                         Message("Input 'noise_figure_dB' must have one value."));
    CHECK_THROWS_MATCHES(calc_capacity(hm, 1e6, ul_flags(""), cap_ind({{0, 0, 0, 0, 0}, {0, 2, 0, 0, 0}}), {}, {20.0, 17.0}),
                         std::invalid_argument, Message("Input 'tx_power_dBm' must have one value or at least one per UT."));

    // Uplink channels [n_bs, n_ut]: the BS antennas are the rows; with "reverse" the columns
    const std::vector<std::vector<arma::cx_cube>> hb = {hm[0], cap_flat_h({arma::cx_mat(2, 1, arma::fill::ones)}, 2)};
    const arma::umat same_bs = cap_ind({{0, 0, 0, 0, 0}, {0, 1, 0, 0, 0}}), same_ut = cap_ind({{0, 0, 0, 0, 0}, {1, 0, 0, 0, 0}});
    CHECK_THROWS_MATCHES(calc_capacity(hb, NAN, ul_flags(""), same_bs), std::invalid_argument,
                         Message("Entry 1: The channel has another number of BS antennas than an earlier channel of its BS."));
    CHECK_THROWS_MATCHES(calc_capacity(hb, NAN, ul_flags("", {"reverse"}), same_ut), std::invalid_argument,
                         Message("Entry 1: The channel has another number of UT antennas than an earlier channel of its UT."));
    CHECK_NOTHROW(calc_capacity(hb, NAN, ul_flags(""), same_ut));
}

// ---- Shared power budget of the uplink ("sumpower") and ZF with water-filling ----

TEST_CASE("calc_capacity - uplink with a shared power budget equals DPC")
{
    // Sum-power duality (Vishwanath et al. 2003): the MAC with one budget shared by the UTs has the sum capacity of
    // the downlink with that power. Groups with fewer and with more UT antennas than BS antennas.
    using quadriga_lib::calc_capacity;
    std::mt19937 gen(7);
    for (int draw = 0; draw < 2; ++draw)
    {
        std::vector<arma::cx_mat> G; // Uplink channels [n_bs, n_ut]
        if (draw == 0)
            G = {cap_rand(4, 1, gen), cap_rand(4, 2, gen, 0.5), cap_rand(4, 1, gen, 0.2)};
        else
            G = {cap_rand(3, 2, gen), cap_rand(3, 2, gen, 0.4), cap_rand(3, 2, gen, 0.1)};
        const double K = double(G.size());
        const auto hm = ul_hm(G);
        for (const double snr : {-5.0, 10.0, 30.0})
        {
            // Fixed SNR: each UT brings rho, the pool is K rho
            const double C_ul = arma::accu(calc_capacity(hm, NAN, ul_flags("mac", {"sumpower"}), {}, {snr}));
            const double snr_bs = snr + 10.0 * std::log10(K);
            const double C_dl = arma::accu(calc_capacity(hm, NAN, {"dpc", "reverse"}, {}, {snr_bs}));
            CHECK(std::abs(C_ul - C_dl) <= 2e-5 * C_dl + 4e-9); // Both stop within 1e-5 of the optimum
            const double C_own = arma::accu(calc_capacity(hm, NAN, ul_flags("mac"), {}, {snr}));
            CHECK(C_ul >= C_own * (1.0 - 1e-5)); // Own budgets are one split of the pool
        }

        // Actual SNR: the pool is the sum of the UT powers, the BS sends that sum; the same noise figure
        const arma::vec P = {-80.0, -83.0, -86.0};
        const double P_bs = 10.0 * std::log10(arma::accu(arma::exp10(P / 10.0)));
        const double C_ul = arma::accu(calc_capacity(hm, 1e6, ul_flags("mac", {"sumpower"}), {}, {}, P, 7.0));
        const double C_dl = arma::accu(calc_capacity(hm, 1e6, {"dpc", "reverse"}, {}, {}, {P_bs}, 7.0));
        CHECK(std::abs(C_ul - C_dl) <= 2e-5 * C_dl + 4e-9);
    }

    // One UT: the pool is its own power, so "sumpower" is water-filling
    const auto h1 = ul_hm({cap_rand(3, 2, gen)});
    CHECK(ul_near(ul_vec(calc_capacity(h1, NAN, ul_flags("mac", {"sumpower"}), {}, {10.0})),
                  ul_vec(calc_capacity(h1, NAN, ul_flags("waterfill"), {}, {10.0})), 1e-9));
}

TEST_CASE("calc_capacity - uplink with a shared power budget under interference")
{
    // Cell 0: BS 0 with two antennas serves the single-antenna UTs 0 and 1; cell 1: BS 1 with two antennas serves UT 2.
    // Uplink channels [n_bs, 1] for all six BS-UT pairs. The pool is at least as good as the own budgets, the aware
    // split at least as good as the blind one; there is no duality with the downlink here (other interferers)
    using quadriga_lib::calc_capacity;
    std::mt19937 gen(5);
    std::vector<arma::cx_mat> G;
    for (int i = 0; i < 6; ++i)
        G.push_back(cap_rand(2, 1, gen, i == 1 ? 0.3 : 1.0));
    const arma::umat ind = cap_ind({{0, 0, 0, 0, 0}, {0, 1, 0, 0, 0}, {0, 2, 0, 0, 1},
                                    {1, 0, 0, 0, 0}, {1, 1, 0, 0, 0}, {1, 2, 0, 0, 1}});
    const auto hm = ul_hm(G);
    for (const double snr : {0.0, 20.0})
    {
        const arma::vec own = ul_vec(calc_capacity(hm, NAN, ul_flags("mac"), ind, {snr}));
        const arma::vec pool = ul_vec(calc_capacity(hm, NAN, ul_flags("mac", {"sumpower"}), ind, {snr}));
        const arma::vec blind = ul_vec(calc_capacity(hm, NAN, ul_flags("mac", {"sumpower", "blind"}), ind, {snr}));
        REQUIRE(pool.n_elem == 3);
        CHECK(pool[0] + pool[1] >= (own[0] + own[1]) * (1.0 - 1e-5));
        CHECK(pool[0] + pool[1] >= (blind[0] + blind[1]) * (1.0 - 1e-5));
        CHECK(std::abs(pool[2] - own[2]) <= 1e-9 * own[2]); // One UT in cell 1
    }
}

TEST_CASE("calc_capacity - ZF with water-filling over its streams")
{
    // Unit-norm ZF columns; stream k reaches its user with the gain g_k = rho / [(H H^H)^-1]_kk, the stream powers
    // water-fill over g_k with the total power 1 (the SNR is in g_k): rate log2(1 + p_k g_k)
    using quadriga_lib::calc_capacity;
    std::mt19937 gen(11);
    const std::vector<arma::cx_mat> H = {cap_rand(1, 4, gen), cap_rand(1, 4, gen, 0.5), cap_rand(1, 4, gen, 0.1)};
    std::vector<chan_t> ch;
    arma::cx_mat Hs;
    for (const auto &h : H)
        ch.push_back(cap_flat({h})), Hs = arma::join_cols(Hs, h);
    const arma::cx_mat M = Hs * Hs.t(); // [(H H^H)^-1]_kk = cofactor_kk / det
    arma::vec d(3);
    for (arma::uword k = 0; k < 3; ++k)
    {
        const arma::uword a = (k + 1) % 3, b = (k + 2) % 3;
        d[k] = (M(a, a) * M(b, b) - M(a, b) * M(b, a)).real() / std::exp2(cap_logdet3(M));
    }
    for (const double snr : {-30.0, 0.0, 10.0, 40.0})
    {
        const double rho = std::pow(10.0, snr / 10.0);
        const arma::vec g = rho / d, p = cap_wf(g, 1.0), ref = arma::log2(1.0 + p % g);
        const arma::cube r = cap_rate(ch, 2, 1e6, {"zf", "waterfill"}, {}, {snr}, {});
        REQUIRE(arma::size(r) == arma::size(2, 1, 3));
        for (arma::uword u = 0; u < 3; ++u)
            CHECK(cap_close(r(1, 0, u), ref[u], 1e-10));
        const double zf = arma::accu(cap_rate(ch, 1, 1e6, {"zf"}, {}, {snr}, {}));
        const double dpc = arma::accu(cap_rate(ch, 1, 1e6, {"dpc"}, {}, {snr}, {}));
        CHECK(arma::accu(r.row(0)) >= zf - 1e-12);
        CHECK(arma::accu(r.row(0)) <= dpc * (1.0 + 1.1e-5) + 2e-9);
        if (snr == -30.0) // All power on the strongest stream
            CHECK(arma::accu(r.row(0) > 0.0) == 1);
    }

    // Equal stream gains (orthogonal rows of equal norm): equal powers, the same as "zf"
    const arma::cx_mat F = cap_dft(4);
    const std::vector<chan_t> eq = {cap_flat({F.row(0)}), cap_flat({F.row(1)}), cap_flat({F.row(2)})};
    CHECK(arma::approx_equal(cap_rate(eq, 1, 1e6, {"zf", "waterfill"}, {}, {5.0}, {}),
                             cap_rate(eq, 1, 1e6, {"zf"}, {}, {5.0}, {}), "reldiff", 1e-10));

    // Interference of BS 1 (two antennas, equal power) at the single-antenna users: the BS water-fills over
    // g_k / r_k with r_k = 1 + rho / 2 |g'_k|^2; with "blind" over g_k; the rate is log2(1 + p_k g_k / r_k) in both
    std::vector<chan_t> ci = ch;
    std::vector<std::vector<arma::uword>> cols = {{0, 0, 0, 0, 0}, {0, 1, 0, 0, 0}, {0, 2, 0, 0, 0}};
    arma::vec rk(3);
    const double rho = 10.0;
    for (arma::uword u = 0; u < 3; ++u)
    {
        const arma::cx_mat Gi = cap_rand(1, 2, gen, 0.6);
        ci.push_back(cap_flat({Gi}));
        cols.push_back({1, u, 0, 0, 0});
        rk[u] = 1.0 + rho / 2.0 * arma::accu(arma::square(arma::abs(Gi)));
    }
    const arma::vec g = rho / d;
    const arma::vec pa = cap_wf(g / rk, 1.0), pb = cap_wf(g, 1.0);
    const arma::cube ra = cap_rate(ci, 1, 1e6, {"zf", "waterfill"}, cap_ind(cols), {10.0}, {});
    const arma::cube rb = cap_rate(ci, 1, 1e6, {"zf", "waterfill", "blind"}, cap_ind(cols), {10.0}, {});
    for (arma::uword u = 0; u < 3; ++u)
    {
        CHECK(cap_close(ra(0, 0, u), std::log2(1.0 + pa[u] * g[u] / rk[u]), 1e-10));
        CHECK(cap_close(rb(0, 0, u), std::log2(1.0 + pb[u] * g[u] / rk[u]), 1e-10));
    }
    CHECK(arma::accu(ra) > arma::accu(rb));

    // "steered": BS 1 serves the streams [1, 0] and [0, 0.1]; at -20 dB water-filling gives all power to the first, so
    // BS 1 does not reach UT 0, which it sees on its second antenna only; with equal power it interferes with rho / 2
    const std::vector<chan_t> cs = {cap_flat({cap_scalar(1.0)}), cap_flat({arma::cx_mat({{cx(0.0), cx(1.0)}})}),
                                    cap_flat({arma::cx_mat({{cx(1.0), cx(0.0)}})}),
                                    cap_flat({arma::cx_mat({{cx(0.0), cx(0.1)}})})};
    const arma::umat is = cap_ind({{0, 0, 0, 0, 0}, {1, 0, 0, 0, 0}, {1, 1, 0, 0, 1}, {1, 2, 0, 0, 1}});
    const double r2 = 0.01;
    const double wf_steered = cap_rate(cs, 1, 1e6, {"zf", "waterfill", "steered"}, is, {-20.0}, {})(0, 0, 0);
    const double eq_steered = cap_rate(cs, 1, 1e6, {"zf", "steered"}, is, {-20.0}, {})(0, 0, 0);
    CHECK(cap_close(wf_steered, std::log2(1.0 + r2), 1e-10));
    CHECK(cap_close(eq_steered, std::log2(1.0 + r2 / (1.0 + r2 / 2.0)), 1e-10));
}

TEST_CASE("calc_capacity - flag combinations")
{
    using quadriga_lib::calc_capacity;
    const arma::cx_mat h = cap_scalar(cx(1.0, 0.0));
    const std::vector<std::vector<arma::cx_cube>> hm = {cap_flat_h({h}, 1), cap_flat_h({h}, 1)};

    // Redundant: DPC and the MAC already optimize the power
    CHECK(arma::approx_equal(calc_capacity(hm, NAN, {"dpc", "waterfill"}), calc_capacity(hm, NAN, {"dpc"}), "reldiff",
                             1e-12));
    CHECK(arma::approx_equal(calc_capacity(hm, NAN, ul_flags("mac", {"waterfill"})),
                             calc_capacity(hm, NAN, ul_flags("mac")), "reldiff", 1e-12));
    CHECK_NOTHROW(calc_capacity(hm, NAN, {"zf", "waterfill", "blind", "steered", "normalize"}));
    CHECK_NOTHROW(calc_capacity(hm, NAN, ul_flags("mac", {"sumpower", "waterfill", "blind", "steered", "reverse"})));

    // Conflicting: two precoders or receivers
    CHECK_THROWS_MATCHES(calc_capacity(hm, NAN, {"dpc", "mrt"}), std::invalid_argument,
                         Message("Flags 'dpc' and 'mrt' cannot be combined."));
    CHECK_THROWS_MATCHES(calc_capacity(hm, NAN, ul_flags("sic", {"mac"})), std::invalid_argument,
                         Message("Flags 'sic' and 'mac' cannot be combined."));

    // Not available: no optimal power split for these
    for (const char *m : {"mrt", "rzf"})
        CHECK_THROWS_MATCHES(calc_capacity(hm, NAN, {m, "waterfill"}), std::invalid_argument,
                             Message("Flag 'waterfill' cannot be used with '" + std::string(m) + "'."));
    for (const char *m : {"mrc", "zf", "mmse"})
        CHECK_THROWS_MATCHES(calc_capacity(hm, NAN, ul_flags(m, {"waterfill"})), std::invalid_argument,
                             Message("Flag 'waterfill' cannot be used with '" + std::string(m) + "' in the uplink."));
    CHECK_THROWS_MATCHES(calc_capacity(hm, NAN, ul_flags("sic", {"waterfill"})), std::invalid_argument,
                         Message("Flag 'waterfill' cannot be used with 'sic' in the uplink; 'mac' is SIC with "
                                 "water-filling."));
    CHECK_THROWS_MATCHES(calc_capacity(hm, NAN, {"sumpower"}), std::invalid_argument,
                         Message("Flag 'sumpower' needs 'uplink' and 'mac'."));
    for (const char *m : {"", "waterfill", "mrc", "zf", "mmse", "sic"})
        CHECK_THROWS_MATCHES(calc_capacity(hm, NAN, ul_flags(m, {"sumpower"})), std::invalid_argument,
                             Message("Flag 'sumpower' needs 'uplink' and 'mac'."));
}

TEST_CASE("calc_capacity - Tx power of each served UT")
{
    using quadriga_lib::calc_capacity;
    std::mt19937 gen(3);
    const double rho = std::pow(10.0, 1.0);

    // DPC: the BC powers add up to rho, or to the BS power in W with tx_power_dBm; the rates stay as without the output
    const std::vector<chan_t> ch = {cap_flat({cap_rand(1, 4, gen)}), cap_flat({cap_rand(2, 4, gen, 0.5)}),
                                    cap_flat({cap_rand(1, 4, gen, 0.2)})};
    const auto hm = cap_hm(ch, 2);
    arma::cube pw;
    const arma::cube r = calc_capacity(hm, NAN, {"dpc"}, {}, {10.0}, {}, {}, &pw);
    REQUIRE(arma::size(pw) == arma::size(r));
    CHECK(arma::approx_equal(r, calc_capacity(hm, NAN, {"dpc"}, {}, {10.0}), "reldiff", 1e-12));
    CHECK(pw.min() >= 0.0);
    for (arma::uword k = 0; k < 2; ++k)
        CHECK(std::abs(arma::accu(pw.row(k)) - rho) <= 1e-9 * rho);
    calc_capacity(hm, 1e6, {"dpc"}, {}, {}, {-95.0}, {}, &pw); // rho = 10 over the noise of -105 dBm
    for (arma::uword k = 0; k < 2; ++k)
        CHECK(std::abs(arma::accu(pw.row(k)) - std::pow(10.0, -12.5)) <= 1e-9 * std::pow(10.0, -12.5));

    // The channel overload and float give the same powers
    arma::cube pc;
    arma::fcube pf;
    calc_capacity(ch, arma::vec{-0.1, 0.1}, 1e6, {"dpc"}, {}, {10.0}, {}, {}, &pc);
    std::vector<std::vector<arma::cx_fcube>> hf(hm.size());
    for (size_t c = 0; c < hm.size(); ++c)
        hf[c] = {arma::conv_to<arma::cx_fcube>::from(hm[c][0])};
    calc_capacity(hf, NAN, {"dpc"}, {}, {10.0}, {}, {}, &pf);
    calc_capacity(hm, NAN, {"dpc"}, {}, {10.0}, {}, {}, &pw);
    CHECK(arma::approx_equal(pc, pw, "absdiff", 1e-4 * rho));
    CHECK(arma::approx_equal(arma::conv_to<arma::cube>::from(pf), pw, "absdiff", 1e-3 * rho));
    calc_capacity(ch, arma::vec{-0.1, 0.1}, 1e6, {"dpc"}, {}, {}, {-95.0}, {}, &pc);
    calc_capacity(hm, 1e6, {"dpc"}, {}, {}, {-95.0}, {}, &pw);
    CHECK(arma::approx_equal(pc, pw, "absdiff", 1e-4 * std::pow(10.0, -12.5)));

    // Orthogonal users of equal strength get equal powers; a user with a zero channel gets 0 (DPC and the MAC pool)
    const arma::cx_mat F = cap_dft(4);
    const std::vector<chan_t> eq = {cap_flat({F.row(0)}), cap_flat({F.row(1)}),
                                    cap_flat({arma::cx_mat(1, 4, arma::fill::zeros)}), cap_flat({F.row(2)})};
    const arma::vec ref = {rho / 3.0, rho / 3.0, 0.0, rho / 3.0};
    calc_capacity(cap_hm(eq, 1), NAN, {"dpc"}, {}, {10.0}, {}, {}, &pw);
    CHECK(ul_near(ul_vec(pw), ref, 1e-6));
    calc_capacity(cap_hm(eq, 1), NAN, {"uplink", "reverse", "mac", "sumpower"}, {}, {10.0}, {}, {}, &pw);
    CHECK(ul_near(ul_vec(pw), 4.0 * ref, 1e-6)); // Pool of four UTs, the zero channel's power goes to the others

    // MAC: own powers are used in full; the pool adds up to K rho, in W with tx_power_dBm
    const std::vector<arma::cx_mat> G = {cap_rand(3, 1, gen), cap_rand(3, 2, gen, 0.3), cap_rand(3, 1, gen, 0.1)};
    calc_capacity(ul_hm(G), NAN, ul_flags("mac"), {}, {10.0}, {}, {}, &pw);
    CHECK(ul_near(ul_vec(pw), arma::vec(3, arma::fill::value(rho)), 1e-9));
    calc_capacity(ul_hm(G), NAN, ul_flags("mac", {"sumpower"}), {}, {10.0}, {}, {}, &pw);
    CHECK(pw.min() >= 0.0);
    CHECK(std::abs(arma::accu(pw) - 3.0 * rho) <= 3e-9 * rho);
    calc_capacity(ul_hm(G), 1e6, ul_flags("mac", {"sumpower"}), {}, {}, {20.0, 23.0, 26.0}, {}, &pw);
    CHECK(std::abs(arma::accu(pw) - 0.1 * (1.0 + std::pow(10.0, 0.3) + std::pow(10.0, 0.6))) <= 1e-9);

    // ZF: rho n_r / S per user with equal power; the water-filled stream powers with "waterfill"
    calc_capacity(hm, NAN, {"zf"}, {}, {10.0}, {}, {}, &pw);
    CHECK(ul_near(ul_vec(pw.row(0)), arma::vec{rho / 4.0, rho / 2.0, rho / 4.0}, 1e-12));
    calc_capacity(hm, NAN, {"zf", "waterfill"}, {}, {-30.0}, {}, {}, &pw);
    CHECK(arma::accu(pw.row(0) > 0.0) == 1); // All power on the strongest stream
    CHECK(std::abs(arma::accu(pw.row(0)) - 1e-3) <= 1e-15);

    // Single-link schemes: each UT alone with the full power of its Tx node
    for (const char *m : {"", "waterfill"})
    {
        calc_capacity(hm, NAN, m[0] ? quadriga_lib::flag_list({m}) : quadriga_lib::flag_list(), {}, {10.0}, {}, {}, &pw);
        CHECK(ul_near(ul_vec(pw), arma::vec(6, arma::fill::value(rho)), 1e-12));
    }
}

TEST_CASE("calc_capacity - Tx power in edge cases and the optimality of the shared budget")
{
    using quadriga_lib::calc_capacity;
    std::mt19937 gen(9);
    const double rho = 10.0;
    arma::cube pw;

    // KKT conditions of the sum-power MAC: with M = I + sum_u p_u g_u g_u^H, every UT with power has the largest
    // g_u^H M^-1 g_u, the others at most that; single-antenna UTs at two BS antennas, M^-1 in closed form
    const std::vector<arma::cx_mat> G = {cap_rand(2, 1, gen), cap_rand(2, 1, gen, 0.5), cap_rand(2, 1, gen, 0.3)};
    for (const double snr : {0.0, 10.0, 20.0})
    {
        calc_capacity(ul_hm(G), NAN, ul_flags("mac", {"sumpower"}), {}, {snr}, {}, {}, &pw);
        arma::cx_mat M(2, 2, arma::fill::eye);
        for (arma::uword u = 0; u < 3; ++u)
            M += pw(0, 0, u) * G[u] * G[u].t();
        const cx det = M(0, 0) * M(1, 1) - M(0, 1) * M(1, 0);
        const arma::cx_mat Mi = arma::cx_mat({{M(1, 1), -M(0, 1)}, {-M(1, 0), M(0, 0)}}) / det;
        arma::vec lambda(3);
        for (arma::uword u = 0; u < 3; ++u)
            lambda[u] = arma::cdot(G[u], Mi * G[u]).real();
        const double l_max = lambda.max(), P = 3.0 * std::pow(10.0, snr / 10.0);
        for (arma::uword u = 0; u < 3; ++u)
        {
            CHECK(lambda[u] <= l_max * (1.0 + 1e-12));
            if (pw(0, 0, u) > 1e-6 * P)
                CHECK(lambda[u] >= l_max * (1.0 - 1e-3)); // DPC stop rule: the gap is 1e-5 of the sum
        }
    }

    // A UT with a zero channel to its BS, "steered" and "sumpower": it gets no power and is silent at the other BS.
    // Cell 0: UT 0 (channel 1) and UT 1 (channel 0); cell 1: UT 2 (channel 1); 0.5 to the other BS. UT 0 sends the
    // pool 2 rho and reaches BS 1 with 0.25, so UT 2 gets log2(1 + rho / (1 + 2 rho 0.25))
    const std::vector<arma::cx_mat> Gs = {cap_scalar(1.0), cap_scalar(0.0), cap_scalar(0.5),
                                          cap_scalar(0.5), cap_scalar(0.5), cap_scalar(1.0)};
    const arma::umat is = cap_ind({{0, 0, 0, 0, 0}, {0, 1, 0, 0, 0}, {0, 2, 0, 0, 1}, {1, 0, 0, 0, 0}, {1, 1, 0, 0, 0},
                                   {1, 2, 0, 0, 1}});
    const arma::vec rs = ul_vec(calc_capacity(ul_hm(Gs), NAN, ul_flags("mac", {"sumpower", "steered"}), is, {10.0}));
    CHECK(std::abs(rs[2] - std::log2(1.0 + rho / (1.0 + 2.0 * rho * 0.25))) <= 1e-9);

    // "sumpower" with "blind": the UTs split the pool without the interference, which gives less here
    const std::vector<arma::cx_mat> Gb = {cap_rand(2, 1, gen), cap_rand(2, 1, gen, 0.4), cap_rand(2, 1, gen),
                                          cap_rand(2, 1, gen), cap_rand(2, 1, gen), cap_rand(2, 1, gen)};
    const arma::umat ib = cap_ind({{0, 0, 0, 0, 0}, {0, 1, 0, 0, 0}, {0, 2, 0, 0, 1}, {1, 0, 0, 0, 0}, {1, 1, 0, 0, 0},
                                   {1, 2, 0, 0, 1}});
    const arma::vec aware = ul_vec(calc_capacity(ul_hm(Gb), NAN, ul_flags("mac", {"sumpower"}), ib, {10.0}));
    const arma::vec blind = ul_vec(calc_capacity(ul_hm(Gb), NAN, ul_flags("mac", {"sumpower", "blind"}), ib, {10.0}));
    CHECK(aware[0] + aware[1] > blind[0] + blind[1] + 1e-3);

    // Equal power: a UT with two antennas sends rho in the uplink with every receiver; DPC with "blind" splits rho
    const auto hu = ul_hm({cap_rand(3, 2, gen), cap_rand(3, 1, gen)});
    for (const char *m : {"mrc", "zf", "mmse", "sic"})
    {
        calc_capacity(hu, NAN, ul_flags(m), {}, {10.0}, {}, {}, &pw);
        CHECK(ul_near(ul_vec(pw), arma::vec{rho, rho}, 1e-12));
    }
    const std::vector<chan_t> ci = {cap_flat({cap_H23()}), cap_flat({cap_G22()})};
    calc_capacity(cap_hm(ci, 1), NAN, {"dpc", "blind"}, cap_ind_two(), {10.0}, {}, {}, &pw);
    CHECK(std::abs(arma::accu(pw) - rho) <= 1e-9 * rho);

    // Single-user schemes: no power for a zero channel; NaN power where the rate is NaN
    const std::vector<chan_t> cz = {cap_flat({cap_rand(1, 2, gen)}), cap_flat({arma::cx_mat(1, 2, arma::fill::zeros)})};
    for (const char *m : {"", "waterfill"})
    {
        const quadriga_lib::flag_list f = m[0] ? quadriga_lib::flag_list({m}) : quadriga_lib::flag_list();
        calc_capacity(cap_hm(cz, 1), NAN, f, {}, {10.0}, {}, {}, &pw);
        CHECK(ul_near(ul_vec(pw), arma::vec{rho, 0.0}, 1e-12));
    }
    arma::cx_mat hn = cap_rand(3, 1, gen);
    hn(1, 0) = cx(nan_cap, 0.0);
    for (const char *m : {"", "sic", "mrc", "zf", "mmse"})
    {
        const arma::cube rn = calc_capacity(ul_hm({hn, cap_rand(3, 1, gen)}), NAN, ul_flags(m), {}, {10.0}, {}, {}, &pw);
        CHECK(std::isnan(rn[0]));
        CHECK(std::isnan(pw[0]));
        const std::vector<chan_t> cn = {cap_flat({hn}), cap_flat({cap_rand(3, 1, gen)})}; // The channel overload
        calc_capacity(cn, arma::vec{0.0}, 1e6, ul_flags(m), {}, {10.0}, {}, {}, &pw);
        CHECK(std::isnan(pw[0]));
    }

    // Very low SNR: DPC and the shared budget still spend the whole budget
    const auto hl = ul_hm({cap_rand(3, 1, gen), cap_rand(3, 1, gen, 0.5)});
    calc_capacity(hl, NAN, {"dpc", "reverse"}, {}, {-110.0}, {}, {}, &pw);
    CHECK(std::abs(arma::accu(pw) - 1e-11) <= 1e-9 * 1e-11);
    calc_capacity(hl, NAN, ul_flags("mac", {"sumpower"}), {}, {-110.0}, {}, {}, &pw);
    CHECK(std::abs(arma::accu(pw) - 2e-11) <= 1e-9 * 2e-11);

    // Carrier blocks of 4096: the power of carrier 4096 is written to its own place
    const std::vector<chan_t> cb = {cap_flat({cap_rand(1, 3, gen)}), cap_flat({cap_rand(1, 3, gen, 0.3)})};
    calc_capacity(cb, arma::linspace(0.0, 0.5, 4097), 1e6, {"zf", "waterfill"}, {}, {0.0}, {}, {}, &pw);
    REQUIRE(pw.n_rows == 4097);
    CHECK(arma::approx_equal(arma::vec(pw.tube(4096, 0)), arma::vec(pw.tube(0, 0)), "reldiff", 1e-5));
    CHECK(std::abs(arma::accu(pw.row(4096)) - 1.0) <= 1e-9);
}
