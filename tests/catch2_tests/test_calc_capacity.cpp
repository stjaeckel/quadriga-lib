// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Verification suite for quadriga_lib::calc_capacity (equal power and water-filling).
//
// Pins down: the SNR conventions (fixed SNR on channels normalized per Rx node and snapshot, actual SNR from the Tx
// power, the bandwidth and the noise figure), the factor 1/n_tx of equal power, the side of the channel matrix, water-
// filling, the interference of other Tx nodes (isotropic, interference-aware and "blind"), the slices and groups of
// the five-row channel index, the two overloads and both precisions, parallel and serial runs, and the input validation.
// Oracles, independent of the function:
//  - one-path (frequency-flat) channels, so that the normalization over the carriers is the plain mean of |h|^2
//  - SISO: log2(1 + rho |h|^2 / (1 + sum rho' |g|^2)); orthogonal rows or columns (DFT): min(n_r, n_t) streams of
//    equal gain; rank one a b^H: log2(1 + rho n_r) with unit-modulus a, b
//  - water-filling over two eigenvalues in closed form; 2x2 log-determinants and eigenvalues in closed form
//  - rho = 10^((P - N) / 10) with N = -174 + 10 log10(B) + NF in dBm, written out here
// Tolerances: closed forms 1e-10 relative (double, only rounding enters); comparisons through freq_response, which
// computes in single precision, 1e-5 relative; float against double 1e-4 relative.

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

    // Fixed SNR: the channel is normalized to unit gain, rho = 10 dB by default
    check_all(cap_rate(ch, 3, B, {}, {}, {}, {}), std::log2(11.0));
    check_all(cap_rate(ch, 3, B, {}, {}, {7.0}, {}), std::log2(1.0 + std::pow(10.0, 0.7)));
    check_all(quadriga_lib::calc_capacity(cap_hm(ch, 3), NAN, {"waterfill"}, {}, {7.0}), std::log2(1.0 + std::pow(10.0, 0.7)));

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
    // H = diag(1, 0.5) with phases: mean |h|^2 = 1.25 / 4, normalized stream gains 3.2 and 0.8
    arma::cx_mat H(2, 2, arma::fill::zeros);
    H(0, 0) = std::polar(1.0, 0.4), H(1, 1) = std::polar(0.5, -1.2);
    const std::vector<chan_t> ch = {cap_flat({H})};
    double p1, p2;
    for (const double snr : {10.0, -5.0}) // Both streams active; one stream only (rho < 1/0.8 - 1/3.2)
    {
        const double rho = std::pow(10.0, snr / 10.0);
        const double wf = cap_wf2(3.2, 0.8, rho, p1, p2);
        CHECK((p2 > 0.0) == (snr > 0.0));
        CHECK(cap_close(cap_rate(ch, 1, 1e6, {"waterfill"}, {}, {snr}, {})(0, 0, 0), wf, 1e-10));
        const double eq = std::log2(1.0 + rho * 3.2 / 2.0) + std::log2(1.0 + rho * 0.8 / 2.0);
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

TEST_CASE("calc_capacity - a fixed SNR normalizes per Rx node and snapshot")
{
    // The power of the channel changes over the snapshots; with a fixed SNR, the rate does not
    const arma::cx_mat H0 = {{cx(0.9, 0.2), cx(-0.3, 0.5)}, {cx(0.1, -0.7), cx(0.6, 0.4)}};
    const std::vector<double> g = {1.0, 0.01, 30.0};
    std::vector<arma::cx_mat> Hs;
    for (double x : g)
        Hs.push_back(x * H0);
    const arma::cube one = cap_rate({cap_flat({H0})}, 1, 1e6, {"waterfill"}, {}, {}, {});
    const arma::cube three = cap_rate({cap_flat(Hs)}, 1, 1e6, {"waterfill"}, {}, {}, {});
    REQUIRE(three.n_cols == 3);
    for (arma::uword s = 0; s < 3; ++s)
        CHECK(cap_close(three(0, s, 0), one(0, 0, 0), 1e-10));

    // The interferer is scaled with the serving channel of its Rx node: SISO h_s = g_s h0 and a constant g give
    // log2(1 + rho / (1 + rho |g|^2 / |h_s|^2)) per snapshot
    const cx h0 = std::polar(1.0, 0.7), gi = std::polar(0.5, -0.2);
    std::vector<arma::cx_mat> hs, gs;
    for (double x : g)
        hs.push_back(cap_scalar(x * h0)), gs.push_back(cap_scalar(gi));
    const arma::cube r = cap_rate({cap_flat(hs), cap_flat(gs)}, 2, 1e6, {}, cap_ind_two(), {10.0}, {});
    REQUIRE(r.n_slices == 1);
    for (arma::uword s = 0; s < 3; ++s)
        CHECK(cap_close(r(1, s, 0), std::log2(1.0 + 10.0 / (1.0 + 10.0 * std::norm(gi) / (g[s] * g[s]))), 1e-10));

    // Scaling all channels by 10: no change with a fixed SNR, the same as 20 dB more Tx power in actual mode
    const std::vector<chan_t> c1 = {cap_flat({cap_H23()}), cap_flat({cap_G22()})};
    const std::vector<chan_t> c10 = {cap_flat({10.0 * cap_H23()}), cap_flat({10.0 * cap_G22()})};
    for (const std::string mode : {"", "waterfill"})
    {
        const quadriga_lib::flag_list f = mode.empty() ? quadriga_lib::flag_list() : quadriga_lib::flag_list(mode);
        const double fixed = cap_rate(c1, 1, 1e6, f, cap_ind_two(), {5.0}, {})(0, 0, 0);
        CHECK(cap_close(cap_rate(c10, 1, 1e6, f, cap_ind_two(), {5.0}, {})(0, 0, 0), fixed, 1e-10));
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

    // A zero serving channel gives the rate 0 with a fixed SNR (no normalization possible) and in actual mode
    std::vector<chan_t> ch = {cap_flat({z, h}), cap_flat({h, h}), cap_flat({h, h}), cap_flat({h, h})};
    arma::cube r = quadriga_lib::calc_capacity(ch, {0.0}, 1e6, {"waterfill"}, ind);
    CHECK(r(0, 0, 0) == 0.0);
    CHECK(cap_close(r(0, 1, 0), std::log2(1.0 + 10.0 / 11.0), 1e-10));
    r = quadriga_lib::calc_capacity(ch, {0.0}, 1e6, {}, ind, {}, {20.0});
    CHECK(r(0, 0, 0) == 0.0);

    // A channel without Rx antennas gives 0
    const std::vector<std::vector<arma::cx_cube>> h0 = {{arma::cx_cube(0, 2, 3)}};
    CHECK(arma::all(arma::vectorise(quadriga_lib::calc_capacity(h0, NAN, {"waterfill"})) == 0.0));
    CHECK(arma::all(arma::vectorise(quadriga_lib::calc_capacity(h0, NAN)) == 0.0));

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
            const quadriga_lib::flag_list f(m);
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
    for (const std::string mode : {"", "waterfill"})
    {
        const quadriga_lib::flag_list f = mode.empty() ? quadriga_lib::flag_list() : quadriga_lib::flag_list(mode);
        const arma::cube par = quadriga_lib::calc_capacity(hm, NAN, f, ind, {15.0});
#ifdef _OPENMP
        const int n_threads = omp_get_max_threads();
        omp_set_num_threads(1);
#endif
        const arma::cube ser = quadriga_lib::calc_capacity(hm, NAN, f, ind, {15.0});
#ifdef _OPENMP
        omp_set_num_threads(n_threads);
#endif
        REQUIRE(arma::size(par) == arma::size(32, 1, 60));
        CHECK(par.min() > 1.0);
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
    const auto ch = quadriga_lib::get_channels_tr38901({bs}, {ut}, "UMa", {3.5e9}, 2, 17, {}, {0.0}, {}, {}, {}, {}, {}, "",
                                                       "all", NAN, {}, {}, {}, {}, nullptr, nullptr, &ind);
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
        CHECK_NOTHROW(calc_capacity(hm, NAN, {}, ind, {-inf_cap}));
        CHECK_NOTHROW(calc_capacity(hm, 1e6, {}, ind, {}, {20.0, -inf_cap}, -3.0));
        CHECK_NOTHROW(calc_capacity(ch, {0.0}, 0.0, {}, {}, {}));
    }
    SECTION("flags")
    {
        CHECK_THROWS_AS(calc_capacity(hm, NAN, {"dpc"}), std::invalid_argument);
        CHECK_THROWS_AS(calc_capacity(hm, NAN, {"waterfill", "waterfill"}), std::invalid_argument);
    }
    SECTION("SNR and powers")
    {
        CHECK_THROWS_MATCHES(calc_capacity(hm, 1e6, {}, {}, {10.0}, {20.0}), std::invalid_argument,
                             Message("Inputs 'snr_dB' and 'tx_power_dBm' cannot be given together."));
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
                             std::invalid_argument, Message("Input 'tx_power_dBm' must have one value or one per Tx node."));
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
        // The serving node of Rx node 1 has no channel to it; the value "none" (number of Tx nodes) likewise
        for (const arma::uword none : {arma::uword(0), arma::uword(2)})
            CHECK_THROWS_MATCHES(calc_capacity(hm, NAN, {}, cap_ind({{0, 0, 0, 0, 0}, {1, 1, 0, 0, none}})), std::invalid_argument,
                                 Message("Entry 1: The serving Tx node of the Rx node of this column has no "
                                         "channel to it at this frequency."));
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
