// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// CDL channels of TR 38.901 clause 7.7.1: get_channels_cdl and the coefficient function qd_link_level_cdl, which the
// tests call with constructed tables. Pinned down: LOS and plane-wave array responses (phase, polarisation, rotated
// arrays, Doppler shift, per-pair delays), the random coupling of the four ray angles and the cluster widths, the four
// random phases and the XPR, the fading statistics over realisations, rays beyond the poles, the output layout and the
// input checks, seeds and the uplink.
// Oracles: plane waves with the element patterns of interpolate_pattern (GENERIC kernel) and the element positions
// rotated by calc_rotation_matrix; expected means over the 20 x 20 offsets of TR 38.901 Table 7.5-3, computed here.
// Statistical checks use fixed seeds and limits of about 5 standard deviations of the estimate.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "quadriga_lib.hpp"
#include "qd_helpers_channel.hpp"

#include <cmath>
#include <complex>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
    using cdl_chan = quadriga_lib::channel<double>;
    using cdl_ant = quadriga_lib::arrayant<double>;
    using cplx = std::complex<double>;

    const double cdl_pi = arma::datum::pi, cdl_d2r = arma::datum::pi / 180.0, cdl_c0 = 299792458.0;
    const double cdl_fc = 3.5e9, cdl_k0 = 2.0 * arma::datum::pi * cdl_fc / cdl_c0;

    // Ray offsets of TR 38.901 Table 7.5-3 per unit cluster spread: +a_k and -a_k
    std::vector<double> cdl_offsets()
    {
        const double a[10] = {0.0447, 0.1413, 0.2492, 0.3715, 0.5129, 0.6797, 0.8844, 1.1481, 1.5195, 2.1551};
        std::vector<double> o;
        for (double x : a)
            o.push_back(x), o.push_back(-x);
        return o;
    }

    // Table with the rows {type, delay [s], power, AOD, AOA, EOD, EOA [deg]}, widths {c_ASD, c_ASA, c_ZSD, c_ZSA}
    qd_link_level_table cdl_table(const std::vector<std::vector<double>> &rows, arma::vec width = {0, 0, 0, 0},
                                  double xpr_dB = arma::datum::inf)
    {
        qd_link_level_table t;
        const arma::uword n = rows.size();
        t.type.set_size(n), t.delay.set_size(n), t.power.set_size(n), t.angles.set_size(n, 4);
        for (arma::uword i = 0; i < n; ++i)
        {
            t.type[i] = (unsigned)rows[i][0], t.delay[i] = rows[i][1], t.power[i] = rows[i][2];
            for (arma::uword k = 0; k < 4; ++k)
                t.angles(i, k) = rows[i][3 + k];
        }
        t.width = width, t.xpr_dB = xpr_dB, t.row = arma::regspace<arma::uvec>(0, n - 1);
        return t;
    }

    // Unit vector of azimuth and elevation in [rad]
    arma::vec cdl_dir(double az, double el)
    {
        return {std::cos(el) * std::cos(az), std::cos(el) * std::sin(az), std::sin(el)};
    }

    double cdl_dot(const arma::vec &a, const arma::vec &b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

    // Array of copies of the single element of the antenna 'type' at the positions 'pos' [3, n], identity port weights
    cdl_ant cdl_array(const std::string &type, const arma::mat &pos)
    {
        cdl_ant a = quadriga_lib::generate_antenna<double>(type, 10.0);
        const arma::uword n = pos.n_cols, n0 = a.n_elements();
        if (n > n0)
            quadriga_lib::copy_element(a, 0, arma::regspace<arma::uvec>(n0, n - 1));
        a.element_pos = pos;
        a.port_weights.eye(n, n);
        return a;
    }

    // Plane-wave response of the elements of 'ant' (identity port weights) toward (az, el) in [rad] for the
    // orientation 'ori': e-theta V and e-phi H of the patterns times the phase exp(j k0 u . R p) of the rotated
    // element positions (an element displaced toward the wave sees it earlier)
    void cdl_response(const cdl_ant &ant, double az, double el, const arma::vec &ori, arma::cx_vec &V, arma::cx_vec &H)
    {
        REQUIRE(ant.port_weights.n_rows == ant.n_elements());
        REQUIRE(arma::approx_equal(ant.port_weights, arma::eye<arma::cx_mat>(ant.n_elements(), ant.n_elements()), "absdiff", 0.0));
        const arma::mat A = {az}, E = {el};
        arma::cube O(3, 1, 1);
        O.slice(0).col(0) = ori.n_elem == 3 ? ori : arma::vec(3, arma::fill::zeros);
        arma::cx_mat Vm, Hm;
        quadriga_lib::interpolate_pattern<double>(ant, A, E, Vm, Hm, {}, O, {}, nullptr, nullptr, nullptr, nullptr, 1);
        arma::cube R;
        quadriga_lib::calc_rotation_matrix(O, R);
        const arma::vec u = cdl_dir(az, el);
        const arma::uword n = ant.n_elements();
        V.set_size(n), H.set_size(n);
        for (arma::uword e = 0; e < n; ++e)
        {
            double p[3] = {0, 0, 0};
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    p[i] += R(i + 3 * j, 0, 0) * ant.element_pos(j, e);
            const cplx ph = std::polar(1.0, cdl_k0 * (u[0] * p[0] + u[1] * p[1] + u[2] * p[2]));
            V[e] = Vm(e, 0) * ph, H[e] = Hm(e, 0) * ph;
        }
    }

    // Rotated element positions R p of 'ant', [3, n_el]
    arma::mat cdl_rotated_pos(const cdl_ant &ant, const arma::vec &ori)
    {
        arma::cube O(3, 1, 1), R;
        O.slice(0).col(0) = ori.n_elem == 3 ? ori : arma::vec(3, arma::fill::zeros);
        quadriga_lib::calc_rotation_matrix(O, R);
        arma::mat P(3, ant.n_elements(), arma::fill::zeros);
        for (arma::uword e = 0; e < ant.n_elements(); ++e)
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    P(i, e) += R(i + 3 * j, 0, 0) * ant.element_pos(j, e);
        return P;
    }

    // Closed-form LOS coefficient of one port pair at time t: power P, departure (aod, eod) and arrival (aoa, eoa) in
    // [rad], delay tau, polarisation matrix diag(1, -1), Doppler phase k0 (u_rx . v_rx + u_tx . v_tx) t
    arma::cx_cube cdl_los(const cdl_ant &tx, const cdl_ant &rx, double P, double aod, double eod, double aoa, double eoa,
                          double tau, const arma::vec &tx_ori, const arma::vec &rx_ori, const arma::vec &tx_v,
                          const arma::vec &rx_v, const arma::vec &times)
    {
        arma::cx_vec Vt, Ht, Vr, Hr;
        cdl_response(tx, aod, eod, tx_ori, Vt, Ht);
        cdl_response(rx, aoa, eoa, rx_ori, Vr, Hr);
        const arma::vec ut = cdl_dir(aod, eod), ur = cdl_dir(aoa, eoa);
        const double f = cdl_k0 * ((tx_v.n_elem ? cdl_dot(ut, tx_v) : 0.0) + (rx_v.n_elem ? cdl_dot(ur, rx_v) : 0.0));
        arma::cx_cube h(Vr.n_elem, Vt.n_elem, times.n_elem);
        for (arma::uword s = 0; s < times.n_elem; ++s)
            for (arma::uword r = 0; r < Vr.n_elem; ++r)
                for (arma::uword t = 0; t < Vt.n_elem; ++t)
                    h(r, t, s) = std::sqrt(P) * (Vr[r] * Vt[t] - Hr[r] * Ht[t]) *
                                 std::polar(1.0, -2.0 * cdl_pi * cdl_fc * tau + f * times[s]);
        return h;
    }

    // Largest absolute difference of two complex cubes relative to the largest value of 'ref'
    double cdl_rel_err(const arma::cx_cube &x, const arma::cx_cube &ref)
    {
        REQUIRE(x.n_rows == ref.n_rows); REQUIRE(x.n_cols == ref.n_cols); REQUIRE(x.n_slices == ref.n_slices);
        return arma::abs(x - ref).max() / arma::abs(ref).max();
    }

    // Coefficients of path n of a channel over the snapshots, [n_rx, n_tx, n_snap]
    arma::cx_cube cdl_path(const cdl_chan &c, arma::uword n)
    {
        arma::cx_cube h(c.coeff[0].n_rows, c.coeff[0].n_cols, c.n_snap());
        for (arma::uword s = 0; s < c.n_snap(); ++s)
            h.slice(s) = c.coeff[s].slice(n);
        return h;
    }

    // Arrays of the closed-form tests: a rotated Tx of four ±45 deg elements on two positions and a rotated Rx of
    // two co-located V/H elements, moved apart
    cdl_ant cdl_tx_xpol()
    {
        cdl_ant a = quadriga_lib::generate_antenna<double>("3gpp", 10.0, cdl_fc, {}, {2, 1, 1, 1}, {0.7}, {3, 1});
        REQUIRE(a.n_elements() == 4);
        a.element_pos.col(0) += arma::vec{0.013, -0.021, 0.0}, a.element_pos.col(3) += arma::vec{-0.017, 0.009, 0.004};
        a.port_weights.eye(4, 4);
        return a;
    }
    cdl_ant cdl_rx_xpol()
    {
        cdl_ant a = quadriga_lib::generate_antenna<double>("xpol", 10.0);
        a.element_pos = arma::mat({{0.031, -0.024}, {-0.012, 0.027}, {0.018, -0.033}});
        a.port_weights.eye(2, 2);
        return a;
    }
    const arma::vec cdl_tx_ori = {0.31, -0.22, 0.73}, cdl_rx_ori = {-0.14, 0.27, -1.21};
    const arma::vec cdl_tx_v = {3.0, -2.0, 1.2}, cdl_rx_v = {-4.0, 5.5, 2.0};

    // Printed powers in [dB] of TR 38.901 Table 7.7.1-4 (CDL-D); row 0 is the LOS path
    const double cdl_d_pdB[14] = {-0.2, -13.5, -18.8, -21, -22.8, -17.9, -20.1, -21.9, -22.9, -27.8, -23.6, -24.8, -30, -27.7};
}

TEST_CASE("get_channels_cdl - LOS of CDL-D and a constructed LOS row against the closed form")
{
    const cdl_ant tx = cdl_tx_xpol(), rx = cdl_rx_xpol();
    const arma::vec times = arma::regspace(0.0, 4.0) * 1e-3; // time_grid {4 ms, 1 ms}
    const arma::vec none;

    // CDL-D, LOS row: AOD 0, AOA -180, ZOD 98.5, ZOA 81.5 deg, delay 0; power 10^-0.02 / sum of all rows. The closed
    // forms here and below use the same pattern interpolation as the library; the relative limit 1e-9 lies far above
    // their rounding (measured about 2e-13) and far below any physical error (order 1)
    double sum = 0.0;
    for (double x : cdl_d_pdB)
        sum += std::pow(10.0, 0.1 * x);
    const double P = std::pow(10.0, -0.02) / sum;
    for (int motion = 0; motion < 3; ++motion) // Rx, Tx, both
    {
        CAPTURE(motion);
        const arma::vec tv = motion > 0 ? cdl_tx_v : none, rv = motion != 1 ? cdl_rx_v : none;
        const auto ch = quadriga_lib::get_channels_cdl(tx, rx, "CDL-D", cdl_fc, 1, 5, {}, {4e-3, 1e-3}, tv, rv, cdl_tx_ori, cdl_rx_ori);
        REQUIRE(ch.size() == 1);
        REQUIRE(ch[0].n_snap() == 5);
        const arma::cx_cube ref = cdl_los(tx, rx, P, 0.0, -8.5 * cdl_d2r, -cdl_pi, 8.5 * cdl_d2r, 0.0, cdl_tx_ori, cdl_rx_ori,
                                          tv, rv, times);
        CHECK(cdl_rel_err(cdl_path(ch[0], 0), ref) < 1e-9);
    }

    // Constructed LOS row with a delay of 37.3 ns (internal function), both ends moving
    const double tau = 37.3e-9;
    const auto t = cdl_table({{0, tau, 0.6, 32.0, -151.0, 21.0, -11.0}});
    const auto ch = qd_link_level_cdl(tx, rx, t, cdl_fc, 1, 3, times, cdl_tx_v, cdl_rx_v, cdl_tx_ori, cdl_rx_ori);
    REQUIRE(ch.size() == 1);
    const arma::cx_cube ref = cdl_los(tx, rx, 0.6, 32.0 * cdl_d2r, 21.0 * cdl_d2r, -151.0 * cdl_d2r, -11.0 * cdl_d2r, tau,
                                      cdl_tx_ori, cdl_rx_ori, cdl_tx_v, cdl_rx_v, times);
    CHECK(cdl_rel_err(cdl_path(ch[0], 0), ref) < 1e-9);

    // Without the delay phase exp(-j 2 pi fc tau), the check fails
    const arma::cx_cube ref0 = cdl_los(tx, rx, 0.6, 32.0 * cdl_d2r, 21.0 * cdl_d2r, -151.0 * cdl_d2r, -11.0 * cdl_d2r, 0.0,
                                       cdl_tx_ori, cdl_rx_ori, cdl_tx_v, cdl_rx_v, times);
    CHECK(cdl_rel_err(ref0, ref) > 0.1);

    // Delays per port pair: tau minus the travel time across the rotated arrays, the same in all snapshots
    const arma::mat Pt = cdl_rotated_pos(tx, cdl_tx_ori), Pr = cdl_rotated_pos(rx, cdl_rx_ori);
    const arma::vec ut = cdl_dir(32.0 * cdl_d2r, 21.0 * cdl_d2r), ur = cdl_dir(-151.0 * cdl_d2r, -11.0 * cdl_d2r);
    for (arma::uword s = 0; s < 5; ++s)
        for (arma::uword r = 0; r < 2; ++r)
            for (arma::uword q = 0; q < 4; ++q)
                CHECK(std::abs(ch[0].delay[s](r, q, 0) - (tau - (cdl_dot(ut, Pt.col(q)) + cdl_dot(ur, Pr.col(r))) / cdl_c0)) < 1e-17);

    // Positions: both ends start at the origin and move with their velocities
    for (arma::uword s = 0; s < 5; ++s)
    {
        CHECK(arma::approx_equal(ch[0].tx_pos.col(s), cdl_tx_v * times[s], "absdiff", 1e-15));
        CHECK(arma::approx_equal(ch[0].rx_pos.col(s), cdl_rx_v * times[s], "absdiff", 1e-15));
    }
}

TEST_CASE("get_channels_cdl - Array response and Doppler shift of fading rows")
{
    // Width 0, XPR = Inf, unrotated vertical elements: all 20 rays of a row share one direction, so a row is one
    // unknown complex factor times the plane-wave response; relative to the first port pair and snapshot, every
    // coefficient is known
    const cdl_ant tx = cdl_array("iso", {{0.0, 0.041, -0.017}, {0.0, -0.023, 0.036}, {0.0, 0.012, 0.029}});
    const cdl_ant rx = cdl_array("iso", {{0.0, -0.034}, {0.0, 0.019}, {0.0, -0.027}});
    const auto t = cdl_table({{2, 11e-9, 0.7, 47.0, -102.0, 13.0, 24.0}, {2, 63e-9, 0.3, -133.0, 58.0, -31.0, 7.0}});
    const arma::vec times = arma::regspace(0.0, 3.0) * 2e-3;
    const auto ch = qd_link_level_cdl(tx, rx, t, cdl_fc, 1, 11, times, cdl_tx_v, cdl_rx_v, {}, {});
    REQUIRE(ch.size() == 1);
    REQUIRE(ch[0].coeff[0].n_slices == 2);
    const arma::vec none;
    for (arma::uword n = 0; n < 2; ++n)
    {
        CAPTURE(n);
        const double aod = t.angles(n, 0) * cdl_d2r, aoa = t.angles(n, 1) * cdl_d2r;
        const double eod = t.angles(n, 2) * cdl_d2r, eoa = t.angles(n, 3) * cdl_d2r;
        const arma::cx_cube h = cdl_path(ch[0], n);
        REQUIRE(std::abs(h(0, 0, 0)) > 1e-6);
        // Plane wave with unit power and no polarisation: cdl_los of V elements gives V_r V_t (H = 0)
        const arma::cx_cube ref = cdl_los(tx, rx, 1.0, aod, eod, aoa, eoa, 0.0, none, none, cdl_tx_v, cdl_rx_v, times);
        const arma::cx_cube h_rel = h / h(0, 0, 0), ref_rel = ref / ref(0, 0, 0);
        CHECK(cdl_rel_err(h_rel, ref_rel) < 1e-9);
        CHECK(cdl_rel_err(arma::conj(ref_rel), ref_rel) > 0.1); // Conjugated array phases would fail

        // Delay per port pair: the mean over the rays, all with the same direction
        const arma::vec ut = cdl_dir(aod, eod), ur = cdl_dir(aoa, eoa);
        for (arma::uword r = 0; r < 2; ++r)
            for (arma::uword q = 0; q < 3; ++q)
                CHECK(std::abs(ch[0].delay[2](r, q, n) - (t.delay[n] - (cdl_dot(ut, tx.element_pos.col(q)) + cdl_dot(ur, rx.element_pos.col(r))) / cdl_c0)) < 1e-17);
    }

    // With widths, the delay of a port pair is the mean over the rays of their travel times across the arrays; with
    // the elements displaced along z only, it depends on the elevation offsets alone, not on the coupling:
    // tau - (z_t mean_k sin(EOD - c_ZSD o_k) + z_r mean_k sin(EOA - c_ZSA o_k)) / c
    const cdl_ant tz = cdl_array("iso", {{0.0, 0.0}, {0.0, 0.0}, {0.0, 0.09}}), rz = cdl_array("iso", {{0.0, 0.0}, {0.0, 0.0}, {0.0, -0.07}});
    const auto tw = cdl_table({{2, 40e-9, 1.0, 20.0, -70.0, 35.0, -25.0}}, {5.0, 11.0, 7.0, 9.0});
    const auto cw = qd_link_level_cdl(tz, rz, tw, cdl_fc, 1, 4, {}, {}, {}, {}, {});
    const std::vector<double> o = cdl_offsets();
    double st = 0.0, sr = 0.0;
    for (double x : o)
        st += std::sin((35.0 - 7.0 * x) * cdl_d2r) / 20.0, sr += std::sin((-25.0 - 9.0 * x) * cdl_d2r) / 20.0;
    for (arma::uword r = 0; r < 2; ++r)
        for (arma::uword q = 0; q < 2; ++q)
            CHECK(std::abs(cw[0].delay[0](r, q, 0) - (40e-9 - (tz.element_pos(2, q) * st + rz.element_pos(2, r) * sr) / cdl_c0)) < 1e-17);
}

namespace
{
    // Expected mean of h_0 conj(h_1) / P for one fading row with two elements per end (pair 0: elements 0, pair 1:
    // elements 1), as the mean over the offset indices of the four angles. 'group' assigns the angles {AOD, AOA, EOD,
    // EOA} to independent indices: {0, 1, 2, 3} is the model (AOA fixed, the others shuffled independently, so that
    // each ray sees independent uniform indices); two equal entries use one permutation for both angles
    cplx cdl_coupling_mean(const double ang[4], const double w[4], const arma::vec &dpt, const arma::vec &dpr,
                           const int group[4])
    {
        const std::vector<double> o = cdl_offsets();
        arma::cx_mat ft(20, 20), fr(20, 20); // [i_aod, i_eod], [i_aoa, i_eoa]
        for (int i = 0; i < 20; ++i)
            for (int k = 0; k < 20; ++k)
            {
                const arma::vec ut = cdl_dir((ang[0] + w[0] * o[i]) * cdl_d2r, (ang[2] - w[2] * o[k]) * cdl_d2r);
                const arma::vec ur = cdl_dir((ang[1] + w[1] * o[i]) * cdl_d2r, (ang[3] - w[3] * o[k]) * cdl_d2r);
                ft(i, k) = std::polar(1.0, 2.0 * cdl_pi * cdl_dot(ut, dpt));
                fr(i, k) = std::polar(1.0, 2.0 * cdl_pi * cdl_dot(ur, dpr));
            }
        int ng = 0;
        for (int k = 0; k < 4; ++k)
            ng = std::max(ng, group[k] + 1);
        const int n_tot = (int)std::pow(20.0, ng);
        cplx s = 0.0;
        for (int x = 0; x < n_tot; ++x)
        {
            int idx[4], y = x;
            for (int g = 0; g < ng; ++g)
                idx[g] = y % 20, y /= 20;
            s += ft(idx[group[0]], idx[group[2]]) * fr(idx[group[1]], idx[group[3]]);
        }
        return s / (double)n_tot;
    }
}

TEST_CASE("get_channels_cdl - Random coupling of the ray angles and the cluster widths")
{
    // Two geometries (cluster angles {AOD, AOA, EOD, EOA} and widths {c_ASD, c_ASA, c_ZSD, c_ZSA} in [deg], element
    // displacements p_0 - p_1 in wavelengths) with vertical omnidirectional elements and XPR = Inf. Many identical
    // fading rows per realisation, each with its own coupling and phases: the mean of h_0 conj(h_1) / P over the rows
    // and realisations is the expected value of the model. Calculated values (|wrong - expected|):
    //   geometry 1: expected -0.1011 + 0.4607j; one permutation for AOD-AOA 0.308, AOD-EOD 0.160, AOD-EOA 0.153,
    //     AOA-EOD 0.140, AOA-EOA 0.122, EOD-EOA 0.092; widths swapped 0-1 0.248, 0-2 0.005, 0-3 0.127, 1-2 0.284,
    //     1-3 0.019, 2-3 0.161
    //   geometry 2: expected 0.3213 + 0.0360j; AOD-AOA 0.104, AOD-EOD 0.062, AOD-EOA 0.332, AOA-EOD 0.060,
    //     AOA-EOA 0.242, EOD-EOA 0.144; widths 0-1 0.004, 0-2 0.335, 0-3 0.267, 1-2 0.303, 1-3 0.254, 2-3 0.028
    // Every wrong variant misses by at least 0.140 in one geometry. 6000 samples per geometry give a standard error
    // of about 0.015 (|h_0 h_1|^2 / P^2 is about 1.2), so the limit is 0.05, and a wrong variant is required to miss by
    // more than twice the limit.
    const double lambda = cdl_c0 / cdl_fc, limit = 0.05;
    const double ang[2][4] = {{82, -97, 56, -46}, {178, 70, -60, 6}};
    const double wid[2][4] = {{19, 9, 20, 8}, {23, 17, 2, 5}};
    const arma::vec dpt[2] = {{0.62, 0.16, -0.05}, {-2.2, 0.87, -0.66}}, dpr[2] = {{1.19, 0.08, -0.5}, {0.14, -0.54, -1.91}};
    const arma::uword n_row = 150, n_drop = 40;

    const int model[4] = {0, 1, 2, 3};
    std::vector<double> miss(12, 0.0); // Largest miss of each wrong variant over the geometries
    for (int g = 0; g < 2; ++g)
    {
        CAPTURE(g);
        const cdl_ant tx = cdl_array("iso", arma::join_rows(0.5 * lambda * dpt[g], -0.5 * lambda * dpt[g]));
        const cdl_ant rx = cdl_array("iso", arma::join_rows(0.5 * lambda * dpr[g], -0.5 * lambda * dpr[g]));
        std::vector<std::vector<double>> rows(n_row, {2, 0.0, 1.0 / (double)n_row, ang[g][0], ang[g][1], ang[g][2], ang[g][3]});
        const auto t = cdl_table(rows, arma::vec(wid[g], 4));
        const auto ch = qd_link_level_cdl(tx, rx, t, cdl_fc, n_drop, 17 + g, {}, {}, {}, {}, {});
        REQUIRE(ch.size() == n_drop);
        cplx est = 0.0;
        for (const auto &c : ch)
            for (arma::uword n = 0; n < n_row; ++n)
                est += c.coeff[0](0, 0, n) * std::conj(c.coeff[0](1, 1, n)) * (double)n_row;
        est /= (double)(n_row * n_drop);
        const cplx expected = cdl_coupling_mean(ang[g], wid[g], dpt[g], dpr[g], model);
        CAPTURE(est, expected);
        CHECK(std::abs(est - expected) < limit);

        int v = 0;
        for (int p = 0; p < 4; ++p) // One permutation for two angles
            for (int q = p + 1; q < 4; ++q, ++v)
            {
                int grp[4] = {0, 1, 2, 3};
                grp[q] = grp[p];
                int lab[4] = {-1, -1, -1, -1}, next = 0;
                for (int k = 0; k < 4; ++k)
                    lab[grp[k]] = lab[grp[k]] < 0 ? next++ : lab[grp[k]];
                for (int k = 0; k < 4; ++k)
                    grp[k] = lab[grp[k]];
                miss[v] = std::max(miss[v], std::abs(cdl_coupling_mean(ang[g], wid[g], dpt[g], dpr[g], grp) - expected));
            }
        for (int p = 0; p < 4; ++p) // Two widths swapped
            for (int q = p + 1; q < 4; ++q, ++v)
            {
                double w[4] = {wid[g][0], wid[g][1], wid[g][2], wid[g][3]};
                std::swap(w[p], w[q]);
                miss[v] = std::max(miss[v], std::abs(cdl_coupling_mean(ang[g], w, dpt[g], dpr[g], model) - expected));
            }
    }
    for (int v = 0; v < 12; ++v)
    {
        CAPTURE(v);
        CHECK(miss[v] > 2.0 * limit);
    }
}

TEST_CASE("get_channels_cdl - Random phases and XPR of the polarisation matrix")
{
    // Width 0, XPR 6 dB, co-located V and H elements at both ends and rays at elevation 0: the output is the sum of
    // the 20 polarisation matrices times sqrt(P / 20). Over many rows and realisations, its entries are uncorrelated
    // with the mean powers P, P / kappa, P / kappa and P; the power of the sum varies (a single ray would not).
    // 20 000 samples: standard error 0.007 per entry, 0.005 for the mean of the two co-polar entries, so that a ray
    // power of P / 19 instead of P / 20 (5 % more) fails
    const cdl_ant ant = quadriga_lib::generate_antenna<double>("xpol", 10.0);
    const double xpr_dB = 6.0, ik = std::pow(10.0, -0.1 * xpr_dB);
    const arma::uword n_row = 500, n_drop = 40, N = n_row * n_drop;
    std::vector<std::vector<double>> rows(n_row, {2, 0.0, 1.0 / (double)n_row, 37.0, -121.0, 0.0, 0.0});
    const auto t = cdl_table(rows, {0, 0, 0, 0}, xpr_dB);
    const auto ch = qd_link_level_cdl(ant, ant, t, cdl_fc, n_drop, 23, {}, {}, {}, {}, {});
    REQUIRE(ch.size() == n_drop);

    // Pattern values of the two elements at the two directions (|V| or |H| = 1)
    arma::cx_vec Vt, Ht, Vr, Hr;
    cdl_response(ant, 37.0 * cdl_d2r, 0.0, {}, Vt, Ht);
    cdl_response(ant, -121.0 * cdl_d2r, 0.0, {}, Vr, Hr);
    REQUIRE(std::abs(std::abs(Vt[0]) - 1.0) < 1e-6); REQUIRE(std::abs(std::abs(Ht[1]) - 1.0) < 1e-6);
    REQUIRE(std::abs(std::abs(Vr[0]) - 1.0) < 1e-6); REQUIRE(std::abs(std::abs(Hr[1]) - 1.0) < 1e-6);

    arma::cx_mat X(4, N); // Entries {VV, HV, VH, HH} / sqrt(P), pair order i_rx + 2 i_tx
    for (arma::uword d = 0; d < n_drop; ++d)
        for (arma::uword n = 0; n < n_row; ++n)
            for (arma::uword e = 0; e < 4; ++e)
                X(e, d * n_row + n) = ch[d].coeff[0](e % 2, e / 2, n) * std::sqrt((double)n_row);
    const double p_ref[4] = {1.0, ik, ik, 1.0};
    const double co = 0.5 * arma::mean(arma::square(arma::abs(X.row(0)))) + 0.5 * arma::mean(arma::square(arma::abs(X.row(3))));
    CHECK(std::abs(co - 1.0) < 0.025);
    for (arma::uword a = 0; a < 4; ++a)
    {
        CAPTURE(a);
        const arma::vec pw = arma::square(arma::abs(X.row(a).st()));
        CHECK(std::abs(arma::mean(pw) / p_ref[a] - 1.0) < 0.04);
        CHECK(arma::var(pw) / (p_ref[a] * p_ref[a]) > 0.5); // Sum of 20 rays: 0.95
        for (arma::uword b = a + 1; b < 4; ++b)
        {
            cplx s = 0.0;
            for (arma::uword i = 0; i < N; ++i)
                s += X(a, i) * std::conj(X(b, i));
            CHECK(std::abs(s) / (double)N / std::sqrt(p_ref[a] * p_ref[b]) < 0.04);
        }
    }
}

TEST_CASE("get_channels_cdl - Mean and variance of the path powers over realisations")
{
    // CDL-C with single vertical isotropic elements: the mean power of each path over 300 realisations is its
    // profile power, and the fading between realisations is kept (variance of the path power about 0.95 P^2)
    const cdl_ant iso = quadriga_lib::generate_antenna<double>("iso", 10.0);
    const arma::uword n_drop = 300;
    const auto ch = quadriga_lib::get_channels_cdl(iso, iso, "CDL-C", cdl_fc, n_drop, 29);
    REQUIRE(ch.size() == n_drop);
    const arma::vec P = ch[0].path_gain[0];
    REQUIRE(P.n_elem == 24);
    CHECK(std::abs(arma::accu(P) - 1.0) < 1e-12);
    double mean_all = 0.0, var_all = 0.0;
    for (arma::uword n = 0; n < 24; ++n)
    {
        CAPTURE(n);
        arma::vec pw(n_drop);
        for (arma::uword d = 0; d < n_drop; ++d)
            pw[d] = std::norm(ch[d].coeff[0](0, 0, n)) / P[n];
        CHECK(std::abs(arma::mean(pw) - 1.0) < 0.3); // Standard error 0.056
        mean_all += arma::mean(pw) / 24.0, var_all += arma::var(pw) / 24.0;
    }
    CHECK(std::abs(mean_all - 1.0) < 0.06); // Standard error 0.011
    CHECK(var_all > 0.5);
}

TEST_CASE("get_channels_cdl - Rays beyond the poles")
{
    // An elevation of 100 deg is the direction (azimuth + 180 deg, 80 deg), one of 300 deg the direction (azimuth,
    // -60 deg). A LOS row beyond the pole gives the coefficients of the folded direction times the sign of
    // cos(elevation) of each end (theta and phi unit vectors both reversed), with the same delays and Doppler shift
    const cdl_ant tx = cdl_tx_xpol(), rx = cdl_rx_xpol();
    const arma::vec times = arma::regspace(0.0, 2.0) * 3e-3;
    const double az_t = 27.0, az_r = -138.0;
    struct fold_t
    {
        double el, az_add, el_folded, sign;
    };
    const fold_t f[2] = {{100.0, 180.0, 80.0, -1.0}, {300.0, 0.0, -60.0, 1.0}};
    for (int end = 0; end < 3; ++end) // Departure, arrival, both
        for (int k = 0; k < 2; ++k)
        {
            CAPTURE(end, k);
            const bool dep = end != 1, arr = end != 0;
            const double eod = dep ? f[k].el : 12.0, eoa = arr ? f[k].el : -7.0;
            const double aod_f = dep ? az_t + f[k].az_add : az_t, eod_f = dep ? f[k].el_folded : 12.0;
            const double aoa_f = arr ? az_r + f[k].az_add : az_r, eoa_f = arr ? f[k].el_folded : -7.0;
            const double sign = (dep ? f[k].sign : 1.0) * (arr ? f[k].sign : 1.0);
            const auto c1 = qd_link_level_cdl(tx, rx, cdl_table({{0, 20e-9, 0.8, az_t, az_r, eod, eoa}}), cdl_fc, 1, 1, times,
                                              cdl_tx_v, cdl_rx_v, cdl_tx_ori, cdl_rx_ori);
            const auto c2 = qd_link_level_cdl(tx, rx, cdl_table({{0, 20e-9, 0.8, aod_f, aoa_f, eod_f, eoa_f}}), cdl_fc, 1, 1, times,
                                              cdl_tx_v, cdl_rx_v, cdl_tx_ori, cdl_rx_ori);
            CHECK(cdl_rel_err(cdl_path(c1[0], 0), sign * cdl_path(c2[0], 0)) < 1e-9);
            for (arma::uword s = 0; s < 3; ++s)
                CHECK(arma::approx_equal(c1[0].delay[s], c2[0].delay[s], "absdiff", 1e-17));
        }

    // A fading row of width 0 at EOD 100 and EOA 300 deg: the array phases and the Doppler shift, relative to the first
    // port pair and snapshot, are those of the folded directions
    const cdl_ant tv = cdl_array("iso", {{0.0, 0.041, -0.017}, {0.0, -0.023, 0.036}, {0.0, 0.012, 0.029}});
    const cdl_ant rv = cdl_array("iso", {{0.0, -0.034}, {0.0, 0.019}, {0.0, -0.027}});
    const auto c = qd_link_level_cdl(tv, rv, cdl_table({{2, 30e-9, 1.0, az_t, az_r, 100.0, 300.0}}), cdl_fc, 1, 2, times,
                                     cdl_tx_v, cdl_rx_v, {}, {});
    const arma::cx_cube h = cdl_path(c[0], 0);
    const arma::cx_cube ref = cdl_los(tv, rv, 1.0, (az_t + 180.0) * cdl_d2r, 80.0 * cdl_d2r, az_r * cdl_d2r, -60.0 * cdl_d2r,
                                      0.0, {}, {}, cdl_tx_v, cdl_rx_v, times);
    CHECK(cdl_rel_err(h / h(0, 0, 0), ref / ref(0, 0, 0)) < 1e-9);
}

TEST_CASE("get_channels_cdl - Output layout")
{
    const cdl_ant tx = quadriga_lib::generate_antenna<double>("xpol", 10.0), rx = quadriga_lib::generate_antenna<double>("iso", 10.0);
    const char *models[9] = {"CDL-A", "CDL-B", "CDL-C", "CDL-D", "CDL-E", "NTN-CDL-A", "NTN-CDL-B", "NTN-CDL-C", "NTN-CDL-D"};
    const arma::uword n_path[9] = {23, 23, 24, 14, 15, 3, 4, 3, 4};
    const arma::vec times = {0.0, 1e-3, 2e-3};
    for (int m = 0; m < 9; ++m)
    {
        CAPTURE(m);
        const auto ch = quadriga_lib::get_channels_cdl(tx, rx, models[m], cdl_fc, 2, 3, {}, {2e-3}, cdl_tx_v, cdl_rx_v);
        const auto t = qd_link_level_get_table(models[m], false, {}, {}, {}, {}, {}, {}, {}, true, false, false);
        REQUIRE(ch.size() == 2);
        const auto ch_t = quadriga_lib::get_channels_cdl(tx, rx, models[m], cdl_fc, 1, 3, {}, {}, {}, {}, {}, {}, {}, {}, {}, "raw");
        const auto t_t = qd_link_level_get_table(models[m], false, {}, {}, {}, {}, {}, {}, {}, false, false, false);
        CHECK(arma::approx_equal(ch_t[0].path_gain[0], t_t.power, "reldiff", 1e-14)); // Table powers with the flag "raw"
        for (arma::uword d = 0; d < 2; ++d)
        {
            const cdl_chan &c = ch[d];
            CHECK(c.name == std::string(models[m]) + "_" + std::to_string(d));
            CHECK(c.is_valid() == "");
            CHECK(c.par_names.empty());
            CHECK(c.par_data.empty());
            REQUIRE(c.n_snap() == 3);
            CHECK(arma::approx_equal(c.center_freq, arma::vec{cdl_fc}, "absdiff", 0.0));
            REQUIRE(c.path_gain.size() == 3);
            REQUIRE(c.path_angles.size() == 3);
            CHECK(c.tx_orientation.n_rows == 3); CHECK(c.rx_orientation.n_cols == 3);
            for (arma::uword s = 0; s < 3; ++s)
            {
                CHECK(c.coeff[s].n_rows == 1); CHECK(c.coeff[s].n_cols == 2); CHECK(c.coeff[s].n_slices == n_path[m]);
                CHECK(c.delay[s].n_rows == 1); CHECK(c.delay[s].n_cols == 2); CHECK(c.delay[s].n_slices == n_path[m]);
                CHECK(arma::approx_equal(c.path_gain[s], t.power, "reldiff", 1e-14));
                const arma::mat a = c.path_angles[s];
                REQUIRE(a.n_rows == n_path[m]); REQUIRE(a.n_cols == 4);
                CHECK(arma::approx_equal(a.col(0), t.angles.col(0) * cdl_d2r, "absdiff", 1e-14));
                CHECK(arma::approx_equal(a.col(1), t.angles.col(2) * cdl_d2r, "absdiff", 1e-14));
                CHECK(arma::approx_equal(a.col(2), t.angles.col(1) * cdl_d2r, "absdiff", 1e-14));
                CHECK(arma::approx_equal(a.col(3), t.angles.col(3) * cdl_d2r, "absdiff", 1e-14));
                for (arma::uword n = 0; n < n_path[m]; ++n) // Co-located elements: the delay of the table
                    CHECK(arma::approx_equal(arma::vectorise(c.delay[s].slice(n)), arma::vec(2, arma::fill::value(t.delay[n])), "absdiff", 1e-20));
                CHECK(arma::approx_equal(c.tx_pos.col(s), cdl_tx_v * times[s], "absdiff", 1e-15));
                CHECK(arma::approx_equal(c.rx_pos.col(s), cdl_rx_v * times[s], "absdiff", 1e-15));
                CHECK(arma::abs(c.coeff[s]).max() > 0.0);
            }
        }
    }

    // Only the LOS row (kf_dB = Inf) or no LOS row (-Inf); no par entries, no empty LOS path
    auto los = quadriga_lib::get_channels_cdl(tx, rx, "CDL-D", cdl_fc, 1, 3, {NAN, arma::datum::inf});
    REQUIRE(los[0].coeff[0].n_slices == 1);
    CHECK(los[0].par_names.empty());
    CHECK(los[0].is_valid() == "");
    CHECK(std::abs(los[0].path_gain[0][0] - 1.0) < 1e-14);
    auto nlos = quadriga_lib::get_channels_cdl(tx, rx, "CDL-E", cdl_fc, 1, 3, {NAN, -arma::datum::inf});
    CHECK(nlos[0].coeff[0].n_slices == 14);

    // NTN-CDL-C at a satellite elevation of 70 deg (EOD entry -70 deg of mean_deg): all EOD -70 deg, all EOA 20 deg
    // higher than in the table, the LOS at 70 deg
    const auto t50 = qd_link_level_get_table("NTN-CDL-C", false, {}, {}, {}, {}, {}, {}, {}, true, false, false);
    const auto ntn = quadriga_lib::get_channels_cdl(tx, rx, "NTN-CDL-C", cdl_fc, 1, 3, {}, {}, {}, {}, {}, {}, {}, {NAN, NAN, -70.0});
    const arma::mat a = ntn[0].path_angles[0];
    REQUIRE(a.n_rows == 3);
    CHECK(arma::approx_equal(a.col(1), arma::vec(3, arma::fill::value(-70.0 * cdl_d2r)), "absdiff", 1e-14));
    CHECK(arma::approx_equal(a.col(3), (t50.angles.col(3) + 20.0) * cdl_d2r, "absdiff", 1e-14));
    CHECK(std::abs(a(0, 3) - 70.0 * cdl_d2r) < 1e-14);
}

TEST_CASE("get_channels_cdl - Seeds and realisations")
{
    const cdl_ant tx = cdl_tx_xpol(), rx = cdl_rx_xpol();
    const auto a = quadriga_lib::get_channels_cdl(tx, rx, "CDL-B", cdl_fc, 2, 41, {}, {2e-3}, {}, cdl_rx_v);
    const auto b = quadriga_lib::get_channels_cdl(tx, rx, "CDL-B", cdl_fc, 5, 41, {}, {2e-3}, {}, cdl_rx_v);
    REQUIRE(b.size() == 5);
    for (arma::uword d = 0; d < 2; ++d)
        for (arma::uword s = 0; s < 3; ++s)
        {
            CHECK(arma::approx_equal(a[d].coeff[s], b[d].coeff[s], "absdiff", 1e-12));
            CHECK(arma::approx_equal(a[d].delay[s], b[d].delay[s], "absdiff", 1e-20));
        }
    CHECK(arma::abs(b[0].coeff[0] - b[1].coeff[0]).max() > 1e-3); // Realisations differ

    // A cluster keeps its fading when the window removes other rows, leading or trailing: h / sqrt(P) is the same.
    // Rows are matched by their row of the printed table; 4 realisations run in parallel
    {
        const auto full = quadriga_lib::get_channels_cdl(tx, rx, "CDL-B", cdl_fc, 4, 42, {}, {2e-3}, {}, cdl_rx_v);
        for (const arma::vec w : {arma::vec{1e-9, 1e-6}, arma::vec{0.0, 150e-9}})
        {
            CAPTURE(w.t());
            const auto win = quadriga_lib::get_channels_cdl(tx, rx, "CDL-B", cdl_fc, 4, 42, {}, {2e-3}, {}, cdl_rx_v, {}, {},
                                                            {}, {}, {w[0], w[1]});
            const arma::uvec row = qd_link_level_get_table("CDL-B", false, {}, {}, {}, {}, {}, {}, w, true, false, false).row;
            REQUIRE(row.n_elem == win[0].coeff[0].n_slices);
            REQUIRE(row.n_elem < full[0].coeff[0].n_slices);
            for (arma::uword d = 0; d < 4; ++d)
                for (arma::uword s = 0; s < 3; ++s)
                    for (arma::uword i = 0; i < row.n_elem; ++i)
                    {
                        const arma::uword k = row[i];
                        // With a moving end, the delays also depend on the ray angles
                        CHECK(arma::approx_equal(win[d].delay[s].slice(i), full[d].delay[s].slice(k), "absdiff", 1e-18));
                        CHECK(arma::approx_equal(win[d].coeff[s].slice(i) / std::sqrt(win[d].path_gain[s][i]),
                                                 full[d].coeff[s].slice(k) / std::sqrt(full[d].path_gain[s][k]), "absdiff", 1e-12));
                    }
        }
    }
#ifdef _OPENMP
    // Realisations run in parallel from 4 on: one thread gives the same channels
    const int n_threads = omp_get_max_threads();
    omp_set_num_threads(1);
    const auto serial = quadriga_lib::get_channels_cdl(tx, rx, "CDL-B", cdl_fc, 5, 41, {}, {2e-3}, {}, cdl_rx_v);
    omp_set_num_threads(n_threads);
    for (arma::uword d = 0; d < 5; ++d)
        for (arma::uword s = 0; s < 3; ++s)
            CHECK(arma::approx_equal(serial[d].coeff[s], b[d].coeff[s], "absdiff", 1e-12));
#endif

    // The random numbers depend on the seed only: other arrays, orientations and velocities see the same rays
    {
        const cdl_ant iso = quadriga_lib::generate_antenna<double>("iso", 10.0);
        REQUIRE(iso.n_elements() == 1);
        cdl_ant two = cdl_array("iso", arma::mat({{0.0, 0.05}, {0.0, 0.03}, {0.0, -0.01}}));
        two.e_theta.slice(1) *= 0.5; // The second element differs from the first

        // (a) Two-element arrays at both ends: the first port pair is the channel of the single elements
        const auto one = quadriga_lib::get_channels_cdl(iso, iso, "CDL-B", cdl_fc, 5, 43, {}, {2e-3});
        const auto both = quadriga_lib::get_channels_cdl(two, two, "CDL-B", cdl_fc, 5, 43, {}, {2e-3});
        REQUIRE(both.size() == 5);
        for (arma::uword d = 0; d < 5; ++d)
            for (arma::uword s = 0; s < one[d].n_snap(); ++s)
            {
                const arma::uword n_path = one[d].coeff[s].n_slices;
                REQUIRE(both[d].coeff[s].n_slices == n_path);
                CHECK(arma::abs(one[d].coeff[s]).max() > 0.0);
                const arma::cx_cube first = both[d].coeff[s].subcube(0, 0, 0, 0, 0, n_path - 1);
                CHECK(arma::approx_equal(first, one[d].coeff[s], "absdiff", 1e-12));
                const arma::cube first_delay = both[d].delay[s].subcube(0, 0, 0, 0, 0, n_path - 1);
                CHECK(arma::approx_equal(first_delay, one[d].delay[s], "absdiff", 1e-18));
            }

        // (b) Turned arrays and moving ends: the first snapshot (time 0) is that of the static, unturned call
        const arma::vec heading_tx = {0.0, 0.0, 0.7}, heading_rx = {0.0, 0.0, 1.1};
        const auto still = quadriga_lib::get_channels_cdl(iso, iso, "CDL-B", cdl_fc, 3, 43, {}, {4e-3, 1e-3});
        const auto moving = quadriga_lib::get_channels_cdl(iso, iso, "CDL-B", cdl_fc, 3, 43, {}, {4e-3, 1e-3}, cdl_tx_v,
                                                           cdl_rx_v, heading_tx, heading_rx);
        REQUIRE(moving.size() == 3);
        for (arma::uword d = 0; d < 3; ++d)
        {
            REQUIRE(moving[d].n_snap() > 1);
            REQUIRE(moving[d].coeff[0].n_slices == still[d].coeff[0].n_slices);
            CHECK(arma::abs(still[d].coeff[0]).max() > 0.0);
            CHECK(arma::approx_equal(moving[d].coeff[0], still[d].coeff[0], "absdiff", 1e-12));
            CHECK(arma::approx_equal(moving[d].delay[0], still[d].delay[0], "absdiff", 1e-18));
        }
    }
    const auto c = quadriga_lib::get_channels_cdl(tx, rx, "CDL-B", cdl_fc, 1, -1);
    const auto e = quadriga_lib::get_channels_cdl(tx, rx, "CDL-B", cdl_fc, 1, -1);
    CHECK(arma::abs(c[0].coeff[0] - e[0].coeff[0]).max() > 1e-3);
}

TEST_CASE("get_channels_cdl - Uplink")
{
    // Same seed: the uplink is the transposed downlink with the ends swapped; the Doppler shift is the same
    const cdl_ant tx = cdl_tx_xpol(), rx = cdl_rx_xpol();
    const auto dl = quadriga_lib::get_channels_cdl(tx, rx, "CDL-E", cdl_fc, 2, 13, {NAN, 4.0}, {2e-3}, cdl_tx_v, cdl_rx_v,
                                                   cdl_tx_ori, cdl_rx_ori);
    const auto ul = quadriga_lib::get_channels_cdl(tx, rx, "CDL-E", cdl_fc, 2, 13, {NAN, 4.0}, {2e-3}, cdl_tx_v, cdl_rx_v,
                                                   cdl_tx_ori, cdl_rx_ori, {}, {}, {}, "uplink");
    REQUIRE(ul.size() == 2);
    for (arma::uword d = 0; d < 2; ++d)
    {
        CHECK(ul[d].name == dl[d].name);
        CHECK(ul[d].is_valid() == "");
        CHECK(arma::approx_equal(ul[d].tx_pos, dl[d].rx_pos, "absdiff", 0.0));
        CHECK(arma::approx_equal(ul[d].rx_pos, dl[d].tx_pos, "absdiff", 0.0));
        CHECK(arma::approx_equal(ul[d].tx_orientation, dl[d].rx_orientation, "absdiff", 0.0));
        CHECK(arma::approx_equal(ul[d].rx_orientation, dl[d].tx_orientation, "absdiff", 0.0));
        CHECK(arma::approx_equal(ul[d].center_freq, dl[d].center_freq, "absdiff", 0.0));
        CHECK(ul[d].par_names.empty());
        REQUIRE(ul[d].n_snap() == 3);
        for (arma::uword s = 0; s < 3; ++s)
        {
            const arma::uword n_path = dl[d].coeff[s].n_slices;
            CHECK(arma::abs(dl[d].coeff[s]).max() > 0.0);
            REQUIRE(ul[d].coeff[s].n_rows == 4); REQUIRE(ul[d].coeff[s].n_cols == 2); REQUIRE(ul[d].coeff[s].n_slices == n_path);
            for (arma::uword n = 0; n < n_path; ++n)
            {
                CHECK(arma::approx_equal(ul[d].coeff[s].slice(n), dl[d].coeff[s].slice(n).st(), "absdiff", 1e-14));
                CHECK(arma::approx_equal(ul[d].delay[s].slice(n), dl[d].delay[s].slice(n).st(), "absdiff", 1e-20));
            }
            CHECK(arma::approx_equal(ul[d].path_gain[s], dl[d].path_gain[s], "absdiff", 0.0));
            const arma::mat &a = ul[d].path_angles[s], &b = dl[d].path_angles[s];
            CHECK(arma::approx_equal(a.cols(0, 1), b.cols(2, 3), "absdiff", 0.0));
            CHECK(arma::approx_equal(a.cols(2, 3), b.cols(0, 1), "absdiff", 0.0));
        }
    }
}

TEST_CASE("get_channels_cdl - Snapshots of time_grid")
{
    // As get_channels_tr38901: 0, dt, 2 dt, ... up to T (0.3 / 0.1 is 2.9999999999999996 in double), dt = 1 ms
    const cdl_ant iso = quadriga_lib::generate_antenna<double>("iso", 10.0);
    const std::vector<std::pair<std::vector<double>, arma::uword>> cases = {
        {{}, 1}, {{0.0}, 1}, {{2e-3}, 3}, {{0.3, 0.1}, 4}, {{0.0105, 1e-3}, 11}, {{0.05, 0.1}, 1}};
    for (const auto &x : cases)
    {
        CAPTURE(x.first);
        const auto ch = quadriga_lib::get_channels_cdl(iso, iso, "CDL-A", cdl_fc, 1, 1, {}, x.first);
        CHECK(ch[0].n_snap() == x.second);
    }
    const auto tr = quadriga_lib::get_channels_tr38901({iso}, {iso}, "UMi", {3.5e9}, 1, 7, {}, {}, {0.0, NAN, 1.0}, {}, {}, {}, {}, {0.3, 0.1});
    REQUIRE(!tr.empty());
    CHECK(tr[0].n_snap() == 4);
}

TEST_CASE("get_channels_cdl - qd_rng_shuffle gives uniform permutations")
{
    // The random coupling relies on uniform permutations: over 60 000 shuffles of {0, 1, 2}, each of the 6 orders
    // occurs 10 000 times within 500 (standard deviation 91); a shuffle that never keeps an element in place (Sattolo)
    // gives only 2 of them
    std::mt19937_64 rng = qd_rng(5);
    arma::uvec count(9, arma::fill::zeros);
    for (int i = 0; i < 60000; ++i)
    {
        int x[3] = {0, 1, 2};
        qd_rng_shuffle(rng, x, 3);
        ++count[(arma::uword)(3 * x[0] + x[1])];
    }
    for (arma::uword k : {1, 2, 3, 5, 6, 7}) // 3 x[0] + x[1] of the 6 orders
    {
        CAPTURE(k);
        CHECK(std::abs((double)count[k] - 10000.0) < 500.0);
    }
}

TEST_CASE("get_channels_cdl - input validation")
{
    using Catch::Matchers::Equals;
    const cdl_ant iso = quadriga_lib::generate_antenna<double>("iso", 10.0);
    const double NaN = arma::datum::nan, Inf = arma::datum::inf;
    REQUIRE_NOTHROW(quadriga_lib::get_channels_cdl(iso, iso, "CDL-D", cdl_fc, 1, 0, {1e-7, 3.0}, {1e-3}, {1, 0, 0}, {0, 1, 0},
                                                   {0, 0, 1}, {1, 0, 0}, {5.0}, {}, {0.0, 1e-6}, {"uplink", "raw", "keeplos", "scale"}));

    SECTION("arrays")
    {
        cdl_ant bad = iso;
        bad.e_theta.reset();
        REQUIRE_THROWS_WITH(quadriga_lib::get_channels_cdl(bad, iso, "CDL-A"), Catch::Matchers::StartsWith("Input 'tx_array' is not valid: "));
        REQUIRE_THROWS_WITH(quadriga_lib::get_channels_cdl(iso, bad, "CDL-A"), Catch::Matchers::StartsWith("Input 'rx_array' is not valid: "));
    }
    SECTION("model")
    {
        const std::string msg = "Input 'model' must be one of 'CDL-A', 'CDL-B', 'CDL-C', 'CDL-D', 'CDL-E', 'NTN-CDL-A', 'NTN-CDL-B', 'NTN-CDL-C', 'NTN-CDL-D'.";
        REQUIRE_THROWS_WITH(quadriga_lib::get_channels_cdl(iso, iso, "TDL-A"), Equals(msg));
        REQUIRE_THROWS_WITH(quadriga_lib::get_channels_cdl(iso, iso, "NTN-TDL-A"), Equals(msg));
        REQUIRE_THROWS_WITH(quadriga_lib::get_channels_cdl(iso, iso, "cdl-a"), Equals(msg));
    }
    SECTION("center_freq, n_drop, seed")
    {
        for (double f : {0.0, -1.0, NaN, Inf})
            REQUIRE_THROWS_WITH(quadriga_lib::get_channels_cdl(iso, iso, "CDL-A", f), Equals("Input 'center_freq' must be finite and > 0."));
        REQUIRE_THROWS_WITH(quadriga_lib::get_channels_cdl(iso, iso, "CDL-A", cdl_fc, 0), Equals("Input 'n_drop' must be at least 1."));
        REQUIRE_THROWS_WITH(quadriga_lib::get_channels_cdl(iso, iso, "CDL-A", cdl_fc, 1, -2),
                            Equals("Input 'seed' must be >= 0, or -1 for the system random device."));
    }
    SECTION("time_grid")
    {
        REQUIRE_THROWS_WITH(quadriga_lib::get_channels_cdl(iso, iso, "CDL-A", cdl_fc, 1, 1, {}, {1.0, 0.1, 0.0}),
                            Equals("Input 'time_grid' must have at most 2 entries: [observation_time, update_interval]."));
        for (const std::vector<double> &g : std::vector<std::vector<double>>{{-1.0}, {1.0, 0.0}, {NaN}, {1.0, Inf}})
            REQUIRE_THROWS_WITH(quadriga_lib::get_channels_cdl(iso, iso, "CDL-A", cdl_fc, 1, 1, {}, g),
                                Equals("Input 'time_grid' must hold a finite observation time >= 0 and a finite update interval > 0."));
    }
    SECTION("velocities and orientations")
    {
        const arma::mat two = {1.0, 2.0}, nan3 = {1.0, NaN, 0.0}, m23(2, 3, arma::fill::zeros);
        for (const arma::mat *x : {&two, &nan3, &m23})
        {
            REQUIRE_THROWS_WITH(quadriga_lib::get_channels_cdl(iso, iso, "CDL-A", cdl_fc, 1, 1, {}, {}, *x),
                                Equals("Input 'tx_velocity' must be empty or hold 3 finite values, [3, 1] or [1, 3]."));
            REQUIRE_THROWS_WITH(quadriga_lib::get_channels_cdl(iso, iso, "CDL-A", cdl_fc, 1, 1, {}, {}, {}, *x),
                                Equals("Input 'rx_velocity' must be empty or hold 3 finite values, [3, 1] or [1, 3]."));
            REQUIRE_THROWS_WITH(quadriga_lib::get_channels_cdl(iso, iso, "CDL-A", cdl_fc, 1, 1, {}, {}, {}, {}, *x),
                                Equals("Input 'tx_orientation' must be empty or hold 3 finite values, [3, 1] or [1, 3]."));
            REQUIRE_THROWS_WITH(quadriga_lib::get_channels_cdl(iso, iso, "CDL-A", cdl_fc, 1, 1, {}, {}, {}, {}, {}, *x),
                                Equals("Input 'rx_orientation' must be empty or hold 3 finite values, [3, 1] or [1, 3]."));
        }
    }
    SECTION("table inputs, with the messages of the table")
    {
        REQUIRE_THROWS_WITH(quadriga_lib::get_channels_cdl(iso, iso, "CDL-A", cdl_fc, 1, 1, {-1e-7}),
                            Equals("Input 'ds_kf' must hold a finite delay spread 'ds' > 0, or NaN."));
        REQUIRE_THROWS_WITH(quadriga_lib::get_channels_cdl(iso, iso, "CDL-A", cdl_fc, 1, 1, {NaN, 3.0}),
                            Equals("Input 'ds_kf' must not set 'kf_dB' for 'CDL-A', which has no LOS path."));
        REQUIRE_THROWS_WITH(quadriga_lib::get_channels_cdl(iso, iso, "CDL-D", cdl_fc, 1, 1, {NaN, -Inf}, {}, {}, {}, {}, {}, {}, {}, {},
                                                           "raw"),
                            Equals("Input 'ds_kf' gives a 'kf_dB' that makes the fading power infinite unless the path powers are normalized."));
        REQUIRE_THROWS_WITH(quadriga_lib::get_channels_cdl(iso, iso, "CDL-A", cdl_fc, 1, 1, {}, {}, {}, {}, {}, {}, {1, 2, 3, 4, 5}),
                            Equals("Input 'spread_deg' must have at most 4 entries: {ASD, ASA, ESD, ESA}."));
        REQUIRE_THROWS_WITH(quadriga_lib::get_channels_cdl(iso, iso, "CDL-A", cdl_fc, 1, 1, {}, {}, {}, {}, {}, {}, {}, {Inf}),
                            Equals("Input 'mean_deg' must hold finite values in [deg], or NaN."));
        REQUIRE_THROWS_WITH(quadriga_lib::get_channels_cdl(iso, iso, "CDL-A", cdl_fc, 1, 1, {}, {}, {}, {}, {}, {}, {}, {}, {},
                                                           "keeplos"),
                            Equals("Flag 'keeplos' cannot be set for 'CDL-A', which has no LOS path."));
        REQUIRE_THROWS_WITH(quadriga_lib::get_channels_cdl(iso, iso, "CDL-D", cdl_fc, 1, 1, {}, {}, {}, {}, {}, {}, {}, {10.0}, {},
                                                           "keeplos"),
                            Equals("Flag 'keeplos' and input 'mean_deg' cannot be combined: 'keeplos' keeps the LOS direction."));
        REQUIRE_THROWS_WITH(quadriga_lib::get_channels_cdl(iso, iso, "CDL-A", cdl_fc, 1, 1, {}, {}, {}, {}, {}, {}, {}, {}, {1e-6}),
                            Equals("Input 'window' must be empty or hold 2 finite values {start, end} in [s] with 0 <= start <= end."));
        REQUIRE_THROWS_WITH(quadriga_lib::get_channels_cdl(iso, iso, "CDL-A", cdl_fc, 1, 1, {}, {}, {}, {}, {}, {}, {}, {}, {1.0, 2.0}),
                            Equals("Input 'window' leaves no path with power > 0."));
        REQUIRE_THROWS_WITH(quadriga_lib::get_channels_cdl(iso, iso, "CDL-A", cdl_fc, 1, 1, {}, {}, {}, {}, {}, {}, {}, {}, {}, "nosuchflag"),
                            Equals("Input 'flags' has the unknown flag 'nosuchflag'; allowed: 'uplink', 'raw', 'keeplos', 'scale'."));
    }
}

namespace
{
    // Mean of g g^H over the 20 x 20 offset directions of a row (TR 38.901 Table 7.5-3) for elements of the "iso"
    // pattern at the positions 'pos' [3, n] in [m] (vertical polarisation, unit pattern, phase exp(j k0 u . p)):
    // the closed form of one end of corr for XPR = Inf
    arma::cx_mat cdl_iso_cov(const arma::mat &pos, double az, double el, double c_az, double c_el)
    {
        const std::vector<double> o = cdl_offsets();
        const arma::uword n = pos.n_cols;
        arma::cx_mat R(n, n, arma::fill::zeros);
        for (int i = 0; i < 20; ++i)
            for (int k = 0; k < 20; ++k)
            {
                const arma::vec u = cdl_dir((az + c_az * o[i]) * cdl_d2r, (el - c_el * o[k]) * cdl_d2r);
                arma::cx_vec g(n);
                for (arma::uword e = 0; e < n; ++e)
                    g[e] = std::polar(1.0, cdl_k0 * cdl_dot(u, pos.col(e)));
                R += g * g.t() / 400.0;
            }
        return R;
    }
}

TEST_CASE("get_channels_cdl - corr against the closed form")
{
    // Two vertical isotropic Tx elements 1.5 wavelengths apart along y and one Rx element, XPR = Inf: corr is the mean
    // of g g^H of the Tx over the 400 departure directions of each row, times 1 from the Rx; the arrival angles and
    // widths do not matter. Exact by construction (sums of 400 phasors): limit 1e-12
    const double lambda = cdl_c0 / cdl_fc;
    const arma::mat pt = {{0.0, 0.0}, {0.0, 1.5 * lambda}, {0.0, 0.0}};
    const cdl_ant tx = cdl_array("iso", pt), rx = cdl_array("iso", arma::mat(3, 1, arma::fill::zeros));
    const auto t = cdl_table({{2, 10e-9, 0.6, 30.0, -70.0, 12.0, -20.0}, {2, 50e-9, 0.4, -120.0, 40.0, -25.0, 15.0}},
                             {5.0, 11.0, 7.0, 9.0});
    arma::cx_cube corr;
    qd_link_level_cdl(tx, rx, t, cdl_fc, 1, 1, {}, {}, {}, {}, {}, &corr);
    REQUIRE(corr.n_rows == 2);
    REQUIRE(corr.n_cols == 2);
    REQUIRE(corr.n_slices == 2);
    for (arma::uword n = 0; n < 2; ++n)
    {
        CAPTURE(n);
        const arma::cx_mat ref = cdl_iso_cov(pt, t.angles(n, 0), t.angles(n, 2), 5.0, 7.0);
        CHECK(std::abs(ref(0, 1)) < 0.9); // The widths decorrelate the elements
        CHECK(arma::approx_equal(corr.slice(n), ref, "absdiff", 1e-12));
    }

    // Mirrored: one Tx element and two Rx elements displaced in all three directions, so that both arrival widths
    // matter: the mean of g g^H of the Rx over the 400 arrival directions
    const arma::mat pr = {{0.0, 0.7 * lambda}, {0.0, -0.9 * lambda}, {0.0, 1.1 * lambda}};
    qd_link_level_cdl(rx, cdl_array("iso", pr), t, cdl_fc, 1, 1, {}, {}, {}, {}, {}, &corr);
    REQUIRE(corr.n_rows == 2);
    REQUIRE(corr.n_slices == 2);
    for (arma::uword n = 0; n < 2; ++n)
    {
        CAPTURE(n);
        const arma::cx_mat ref = cdl_iso_cov(pr, t.angles(n, 1), t.angles(n, 3), 11.0, 9.0);
        CHECK(std::abs(ref(0, 1)) < 0.9);
        CHECK(arma::approx_equal(corr.slice(n), ref, "absdiff", 1e-12));
    }

    // Widths 0: all rays of a row share one direction, so each slice is v v^H (rank 1); 3 x 2 elements at arbitrary
    // positions
    const cdl_ant t3 = cdl_array("iso", {{0.0, 0.041, -0.017}, {0.0, -0.023, 0.036}, {0.0, 0.012, 0.029}});
    const cdl_ant r2 = cdl_array("iso", {{0.0, -0.034}, {0.0, 0.019}, {0.0, -0.027}});
    const auto t0 = cdl_table({{2, 11e-9, 0.7, 47.0, -102.0, 13.0, 24.0}, {2, 63e-9, 0.3, -133.0, 58.0, -31.0, 107.0}});
    qd_link_level_cdl(t3, r2, t0, cdl_fc, 1, 1, {}, {}, {}, {}, {}, &corr);
    REQUIRE(corr.n_rows == 6);
    REQUIRE(corr.n_slices == 2);
    for (arma::uword n = 0; n < 2; ++n)
    {
        CAPTURE(n);
        const arma::cx_vec v = corr.slice(n).col(0) / std::sqrt(std::real(corr(0, 0, n)));
        CHECK(std::abs(corr(0, 0, n) - 1.0) < 1e-12);
        CHECK(arma::approx_equal(corr.slice(n), v * v.t(), "absdiff", 1e-12));
    }
}

TEST_CASE("get_channels_cdl - corr against the covariance of the realisations")
{
    // Independent check of the closed form against the channels themselves. Tx: four +-45 deg elements on two
    // positions, rotated, with 4 x 4 complex port weights; Rx: co-located V and H elements moved apart, rotated, with
    // 2 x 2 complex port weights; neither weight matrix is symmetric. Row 0 arrives from an elevation of 105 deg (beyond
    // the pole), XPR 4 dB. The sample covariance of h_n / sqrt(P_n) over N = 4000 realisations of one call matches corr
    // within 5 standard errors per real and imaginary part: 2 rows x 64 entries, 2 x 128 - 16 = 240 comparisons (the
    // imaginary parts of the diagonals are 0 in both). Largest deviation of the correct code: 2.7 standard errors.
    // Planted faults in corr and the largest deviation they reach (in standard errors; 61 to 124 of the 240
    // comparisons fail for each): Kronecker order swapped 173, conjugate missing (G G^T) 142, port weights conjugated
    // 215 or transposed 203, 1 / kappa on the co-polar instead of the cross-polar terms 76, one Kronecker product
    // kron(T_v + T_h, R_v + R_h) (1 + 1 / kappa) / 2 instead of the sum over the polarisations 38
    cdl_ant tx = cdl_tx_xpol(), rx = cdl_rx_xpol();
    auto weights = [](const arma::mat &a, const arma::mat &ph) { return arma::cx_mat(a % arma::cos(ph), a % arma::sin(ph)); };
    tx.port_weights = weights({{1.0, 0.0, 0.2, 0.0}, {0.5, 1.0, 0.0, 0.3}, {0.0, 0.4, 1.0, 0.0}, {0.0, 0.0, 0.6, 1.0}},
                              {{0.0, 0.3, 1.1, 0.0}, {0.9, -0.4, 0.0, 2.0}, {0.0, 1.7, 0.2, 0.0}, {0.0, 0.0, -1.3, 0.8}});
    rx.port_weights = weights({{1.0, 0.0}, {0.7, 1.0}}, {{0.0, 0.0}, {1.2, -0.5}});
    const auto t = cdl_table({{2, 20e-9, 0.7, 25.0, -60.0, 10.0, 105.0}, {2, 80e-9, 0.3, -110.0, 35.0, -20.0, 30.0}},
                             {5.0, 10.0, 3.0, 7.0}, 4.0);
    const arma::uword N = 4000, n_pair = 8;
    arma::cx_cube corr;
    const auto ch = qd_link_level_cdl(tx, rx, t, cdl_fc, N, 21, {}, {}, {}, cdl_tx_ori, cdl_rx_ori, &corr);
    REQUIRE(ch.size() == N);
    REQUIRE(corr.n_rows == n_pair);
    REQUIRE(corr.n_slices == 2);
    double z_max = 0.0;
    arma::uword n_cmp = 0;
    for (arma::uword n = 0; n < 2; ++n)
    {
        arma::cx_mat S(n_pair, n_pair, arma::fill::zeros);
        arma::mat Q_re(n_pair, n_pair, arma::fill::zeros), Q_im(n_pair, n_pair, arma::fill::zeros);
        for (arma::uword r = 0; r < N; ++r)
        {
            const arma::cx_vec h = arma::vectorise(ch[r].coeff[0].slice(n)) / std::sqrt(t.power[n]);
            const arma::cx_mat x = h * h.t();
            S += x, Q_re += arma::square(arma::real(x)), Q_im += arma::square(arma::imag(x));
        }
        S /= (double)N, Q_re /= (double)N, Q_im /= (double)N;
        for (arma::uword a = 0; a < n_pair; ++a)
            for (arma::uword b = 0; b < n_pair; ++b)
            {
                const double se_re = std::sqrt((Q_re(a, b) - std::pow(S(a, b).real(), 2)) / (double)N);
                const double z_re = std::abs(S(a, b).real() - corr(a, b, n).real()) / se_re;
                CHECK(z_re < 5.0);
                ++n_cmp, z_max = std::max(z_max, z_re);
                if (a == b)
                {
                    CHECK(std::abs(corr(a, b, n).imag()) < 1e-12);
                    continue;
                }
                const double se_im = std::sqrt((Q_im(a, b) - std::pow(S(a, b).imag(), 2)) / (double)N);
                const double z_im = std::abs(S(a, b).imag() - corr(a, b, n).imag()) / se_im;
                CHECK(z_im < 5.0);
                ++n_cmp, z_max = std::max(z_max, z_im);
            }
    }
    CHECK(n_cmp == 240);
    UNSCOPED_INFO("largest deviation in standard errors: " << z_max);
    CHECK(z_max < 5.0);
}

TEST_CASE("get_channels_cdl - corr of the LOS path, invariance and use with get_channels_tdl")
{
    const cdl_ant tx = cdl_tx_xpol(), rx = cdl_rx_xpol();

    // LOS slice of CDL-D: vec(l) vec(l)^H, with l the LOS coefficients at the first snapshot over sqrt(P_LOS) (the
    // line of the docs), which is the closed-form LOS response at t = 0 (LOS row: AOD 0, AOA -180, EOD -8.5,
    // EOA 8.5 deg, delay 0)
    arma::cx_cube corr;
    const auto ch = quadriga_lib::get_channels_cdl(tx, rx, "CDL-D", cdl_fc, 1, 3, {}, {2e-3, 1e-3}, cdl_tx_v, cdl_rx_v,
                                                   cdl_tx_ori, cdl_rx_ori, {}, {}, {}, {}, &corr);
    REQUIRE(corr.n_rows == 8);
    REQUIRE(corr.n_slices == 14);
    const arma::cx_mat l = ch[0].coeff[0].slice(0) / std::sqrt(ch[0].path_gain[0][0]);
    const arma::cx_cube ref = cdl_los(tx, rx, 1.0, 0.0, -8.5 * cdl_d2r, -cdl_pi, 8.5 * cdl_d2r, 0.0, cdl_tx_ori, cdl_rx_ori,
                                      {}, {}, arma::vec{0.0});
    CHECK(cdl_rel_err(arma::cx_cube(l.memptr(), 2, 4, 1), ref) < 1e-9);
    const arma::cx_vec v = arma::vectorise(ref.slice(0));
    CHECK(arma::approx_equal(corr.slice(0), v * v.t(), "absdiff", 1e-9));

    // The channels do not change when corr is requested; corr does not depend on the seed, n_drop, the time grid,
    // the velocities or the uplink
    const auto ch0 = quadriga_lib::get_channels_cdl(tx, rx, "CDL-D", cdl_fc, 1, 3, {}, {2e-3, 1e-3}, cdl_tx_v, cdl_rx_v,
                                                    cdl_tx_ori, cdl_rx_ori);
    for (arma::uword s = 0; s < 3; ++s)
        CHECK(arma::approx_equal(ch[0].coeff[s], ch0[0].coeff[s], "absdiff", 1e-14));
    arma::cx_cube c1;
    const auto ul = quadriga_lib::get_channels_cdl(tx, rx, "CDL-D", cdl_fc, 3, 8, {}, {}, {}, {}, cdl_tx_ori, cdl_rx_ori,
                                                   {}, {}, {}, "uplink", &c1);
    REQUIRE(ul[0].coeff[0].n_rows == 4);
    CHECK(arma::approx_equal(c1, corr, "absdiff", 1e-12));
#ifdef _OPENMP
    // Rows in parallel and on one thread: the same corr
    const int n_threads = omp_get_max_threads();
    omp_set_num_threads(1);
    quadriga_lib::get_channels_cdl(tx, rx, "CDL-D", cdl_fc, 1, 3, {}, {}, {}, {}, cdl_tx_ori, cdl_rx_ori, {}, {}, {},
                                   {}, &c1);
    omp_set_num_threads(n_threads);
    CHECK(arma::approx_equal(c1, corr, "absdiff", 1e-12));
#endif

    // One slice per path of the returned channel, also when rows are removed
    const auto c_inf = quadriga_lib::get_channels_cdl(tx, rx, "CDL-D", cdl_fc, 1, 1, {arma::datum::nan, -arma::datum::inf},
                                                      {}, {}, {}, {}, {}, {}, {}, {}, {}, &c1);
    CHECK(c1.n_slices == 13);
    CHECK(c1.n_slices == c_inf[0].coeff[0].n_slices);
    const auto c_win = quadriga_lib::get_channels_cdl(tx, rx, "CDL-C", cdl_fc, 1, 1, {}, {}, {}, {}, {}, {}, {}, {},
                                                      {0.0, 300e-9}, {}, &c1);
    CHECK(c1.n_slices < 24);
    CHECK(c1.n_slices == c_win[0].coeff[0].n_slices);

    // get_channels_tdl with the TDL of the same letter and the same ds_kf takes corr and the LOS matrix l
    const auto td = quadriga_lib::get_channels_tdl("TDL-D", 4, 2, cdl_fc, 2, 1, {}, {}, 0.0, 0.0, corr, l);
    CHECK(td[0].coeff[0].n_slices == 14);
    const auto tc = quadriga_lib::get_channels_tdl("TDL-C", 4, 2, cdl_fc, 2, 1, {}, {}, 0.0, 0.0, c1, {}, {}, {}, {},
                                                   {0.0, 300e-9});
    CHECK(tc[0].coeff[0].n_slices == c1.n_slices);
}
