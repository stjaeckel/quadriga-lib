// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Tests of channel_reverse: every member of a hand-built channel against its permutation (exact), the round trip,
// the name rule, the per-end par_data entries, float, the reader's own uplink of qrt_file_read, the uplink of
// get_channels_spherical with the arrays swapped (reciprocity), the IEEE uplink name, input validation.

#include <catch2/catch_test_macros.hpp>

#include "quadriga_lib.hpp"
#include "qd_test_flags.hpp"

#include <any>
#include <string>

// A valid channel with distinct values in every member: 2 snapshots, 2 Rx and 3 Tx ports, 3 and 2 paths
template <typename dtype>
static quadriga_lib::channel<dtype> rev_test_channel()
{
    arma::arma_rng::set_seed(7);
    quadriga_lib::channel<dtype> c;
    c.name = "BS1:2_UT3";
    c.center_freq = {(dtype)3.5e9};
    c.tx_pos = arma::randu<arma::Mat<dtype>>(3, 2), c.rx_pos = arma::randu<arma::Mat<dtype>>(3, 1);
    c.tx_orientation = arma::randu<arma::Mat<dtype>>(3, 1), c.rx_orientation = arma::randu<arma::Mat<dtype>>(3, 2);
    const arma::uword n_path[2] = {3, 2};
    const arma::Col<unsigned> n_int[2] = {{0, 2, 1}, {1, 3}};
    for (int s = 0; s < 2; ++s)
    {
        const arma::uword n = n_path[s];
        c.coeff.push_back(arma::Cube<std::complex<dtype>>(arma::randn<arma::Cube<dtype>>(2, 3, n), arma::randn<arma::Cube<dtype>>(2, 3, n)));
        c.delay.push_back(arma::randu<arma::Cube<dtype>>(2, 3, n));
        c.path_gain.push_back(arma::randu<arma::Col<dtype>>(n));
        c.path_length.push_back(arma::randu<arma::Col<dtype>>(n));
        c.polmat.push_back(arma::randn<arma::Mat<dtype>>(8, n));
        c.path_angles.push_back(arma::randn<arma::Mat<dtype>>(n, 4));
        c.fbs_pos.push_back(arma::randn<arma::Mat<dtype>>(3, n));
        c.lbs_pos.push_back(arma::randn<arma::Mat<dtype>>(3, n));
        c.n_interact.push_back(n_int[s]);
        c.interact_coord.push_back(arma::randn<arma::Mat<dtype>>(3, arma::accu(n_int[s])));
    }
    c.par_names = {"tap", "b_med", "ratio", "fbs_pos", "lbs_pos", "gr_pos", "ratio_total", "b_eff", "limit"};
    c.par_data = {std::any(arma::u32_vec{0, 1, 2}), std::any(arma::vec{1.0, 2.0}), std::any(arma::vec{3.0, 4.0}),
                  std::any(arma::fmat(3, 2, arma::fill::ones)), std::any(arma::fmat(3, 2, arma::fill::zeros)),
                  std::any(arma::fmat(3, 1, arma::fill::value(5.0f))), std::any(5.0), std::any(arma::vec{6.0, 7.0}),
                  std::any(arma::vec{8.0, 9.0})};
    return c;
}

template <typename T>
static bool same(const T &a, const T &b) // Exact: the reversal only moves values
{
    return a.n_rows == b.n_rows && a.n_cols == b.n_cols && arma::all(arma::vectorise(a == b));
}

template <typename dtype>
static void check_reversed(const quadriga_lib::channel<dtype> &c, const quadriga_lib::channel<dtype> &r)
{
    CHECK(same(r.tx_pos, c.rx_pos));
    CHECK(same(r.rx_pos, c.tx_pos));
    CHECK(same(r.tx_orientation, c.rx_orientation));
    CHECK(same(r.rx_orientation, c.tx_orientation));
    CHECK(same(r.center_freq, c.center_freq));
    REQUIRE(r.n_snap() == c.n_snap());
    for (arma::uword s = 0; s < c.n_snap(); ++s)
    {
        const arma::uword n = c.coeff[s].n_slices;
        REQUIRE(r.coeff[s].n_rows == c.coeff[s].n_cols);
        REQUIRE(r.coeff[s].n_cols == c.coeff[s].n_rows);
        REQUIRE(r.coeff[s].n_slices == n);
        REQUIRE(r.delay[s].n_rows == c.delay[s].n_cols);
        for (arma::uword p = 0; p < n; ++p)
        {
            CHECK(same(arma::Mat<std::complex<dtype>>(r.coeff[s].slice(p)), arma::Mat<std::complex<dtype>>(c.coeff[s].slice(p).st())));
            CHECK(same(arma::Mat<dtype>(r.delay[s].slice(p)), arma::Mat<dtype>(c.delay[s].slice(p).t())));
        }
        CHECK(same(r.path_gain[s], c.path_gain[s]));
        CHECK(same(r.path_length[s], c.path_length[s]));
        const arma::Mat<dtype> &M = c.polmat[s]; // Rows VV, HV (H rx, V tx), VH, HH: the Jones transpose swaps HV and VH
        CHECK(same(r.polmat[s], arma::Mat<dtype>(arma::join_cols(M.rows(0, 1), M.rows(4, 5), M.rows(2, 3), M.rows(6, 7)))));
        const arma::Mat<dtype> &A = c.path_angles[s];
        CHECK(same(r.path_angles[s], arma::Mat<dtype>(arma::join_rows(A.cols(2, 3), A.cols(0, 1)))));
        CHECK(same(r.fbs_pos[s], c.lbs_pos[s]));
        CHECK(same(r.lbs_pos[s], c.fbs_pos[s]));
        CHECK(same(r.n_interact[s], c.n_interact[s]));
        arma::uword i0 = 0; // The points of each path in the opposite order
        for (arma::uword p = 0; p < n; ++p)
        {
            const arma::uword m = c.n_interact[s][p];
            if (m > 0)
                CHECK(same(arma::Mat<dtype>(r.interact_coord[s].cols(i0, i0 + m - 1)),
                           arma::Mat<dtype>(arma::fliplr(c.interact_coord[s].cols(i0, i0 + m - 1)))));
            i0 += m;
        }
    }
}

TEST_CASE("channel_reverse - all members")
{
    const auto c = rev_test_channel<double>();
    REQUIRE(c.is_valid().empty());
    auto r = c;
    quadriga_lib::channel_reverse(r);
    CHECK(r.name == "UT3_BS1:2");
    check_reversed(c, r);

    // Per-end entries of par_data swap, the others stay
    REQUIRE(r.par_names == c.par_names);
    CHECK(same(std::any_cast<arma::u32_vec>(r.par_data[0]), arma::u32_vec{0, 1, 2}));
    CHECK(same(std::any_cast<arma::vec>(r.par_data[1]), arma::vec{2.0, 1.0}));
    CHECK(same(std::any_cast<arma::vec>(r.par_data[2]), arma::vec{4.0, 3.0}));
    CHECK(same(std::any_cast<arma::fmat>(r.par_data[3]), arma::fmat(3, 2, arma::fill::zeros)));
    CHECK(same(std::any_cast<arma::fmat>(r.par_data[4]), arma::fmat(3, 2, arma::fill::ones)));
    CHECK(same(std::any_cast<arma::fmat>(r.par_data[5]), arma::fmat(3, 1, arma::fill::value(5.0f))));
    CHECK(std::any_cast<double>(r.par_data[6]) == 5.0);
    CHECK(same(std::any_cast<arma::vec>(r.par_data[7]), arma::vec{7.0, 6.0}));
    CHECK(same(std::any_cast<arma::vec>(r.par_data[8]), arma::vec{9.0, 8.0}));

    // Twice gives the original
    quadriga_lib::channel_reverse(r);
    CHECK(r.name == c.name);
    check_reversed(c, [&] { auto q = c; quadriga_lib::channel_reverse(q); return q; }());
    CHECK(same(r.tx_pos, c.tx_pos));
    CHECK(same(r.rx_orientation, c.rx_orientation));
    for (arma::uword s = 0; s < 2; ++s)
    {
        CHECK(same(arma::cx_vec(arma::vectorise(r.coeff[s])), arma::cx_vec(arma::vectorise(c.coeff[s]))));
        CHECK(r.coeff[s].n_rows == c.coeff[s].n_rows);
        CHECK(same(r.polmat[s], c.polmat[s]));
        CHECK(same(r.path_angles[s], c.path_angles[s]));
        CHECK(same(r.fbs_pos[s], c.fbs_pos[s]));
        CHECK(same(r.interact_coord[s], c.interact_coord[s]));
    }
    CHECK(same(std::any_cast<arma::vec>(r.par_data[1]), arma::vec{1.0, 2.0}));
    CHECK(same(std::any_cast<arma::fmat>(r.par_data[3]), arma::fmat(3, 2, arma::fill::ones)));
}

TEST_CASE("channel_reverse - delays per path, names, float, minimal channels")
{
    auto c = rev_test_channel<double>();
    for (auto &d : c.delay) // One delay per path for all antenna pairs
        d = arma::randu<arma::cube>(1, 1, d.n_slices);
    auto r = c;
    quadriga_lib::channel_reverse(r);
    for (arma::uword s = 0; s < 2; ++s)
        CHECK(same(arma::vec(arma::vectorise(r.delay[s])), arma::vec(arma::vectorise(c.delay[s]))));
    CHECK(r.delay[0].n_rows == 1);

    // Names: swapped only with exactly one '_'
    for (const auto &nm : {std::pair<std::string, std::string>{"user0", "user0"}, {"a_b_c", "a_b_c"}, {"AP1_STA2", "STA2_AP1"}, {"_x", "x_"}})
    {
        auto q = c;
        q.name = nm.first;
        quadriga_lib::channel_reverse(q);
        CHECK(q.name == nm.second);
    }

    // Float
    const auto cf = rev_test_channel<float>();
    auto rf = cf;
    quadriga_lib::channel_reverse(rf);
    check_reversed(cf, rf);

    // Only positions and coefficients, one snapshot; and an empty channel
    quadriga_lib::channel<double> m;
    m.tx_pos = arma::vec{1.0, 2.0, 3.0}, m.rx_pos = arma::vec{4.0, 5.0, 6.0};
    m.coeff = {arma::cx_cube(arma::randn<arma::cube>(1, 4, 2), arma::randn<arma::cube>(1, 4, 2))};
    m.delay = {arma::randu<arma::cube>(1, 4, 2)};
    auto mr = m;
    quadriga_lib::channel_reverse(mr);
    CHECK(same(mr.tx_pos, m.rx_pos));
    CHECK(mr.coeff[0].n_rows == 4);
    CHECK(same(arma::cx_mat(mr.coeff[0].slice(1)), arma::cx_mat(m.coeff[0].slice(1).st())));
    CHECK(mr.tx_orientation.is_empty());
    m.coeff = {arma::cx_cube(0, 4, 2)}, m.delay = {arma::cube(0, 4, 2)}; // No Rx ports
    REQUIRE(m.is_valid().empty());
    quadriga_lib::channel_reverse(m);
    CHECK(m.coeff[0].n_rows == 4);
    CHECK(m.coeff[0].n_cols == 0);
    CHECK(m.delay[0].n_slices == 2);
    quadriga_lib::channel<double> e; // Empty: nothing to reverse
    CHECK_NOTHROW(quadriga_lib::channel_reverse(e));
    CHECK(e.name == "empty");
}

TEST_CASE("channel_reverse - equals the uplink of qrt_file_read")
{
    const std::string fn = "tests/data/test.qrt";
    arma::uword n_cir = 0;
    quadriga_lib::qrt_file_parse(fn, &n_cir);
    REQUIRE(n_cir > 0);

    struct read_t
    {
        arma::mat tx_pos, tx_ori, rx_pos, rx_ori;
        std::vector<arma::mat> fbs, lbs, pg;
        std::vector<arma::vec> pl, aod, eod, aoa, eoa;
        std::vector<arma::cube> M;
        std::vector<std::vector<arma::mat>> pc;
        std::vector<arma::u32_vec> n_int;
        std::vector<arma::fmat> coord;
    } d, u;
    for (read_t *x : {&d, &u})
        quadriga_lib::qrt_file_read<double>(fn, {}, 0, qdt_flags({{"uplink", x == &u}}), nullptr, &x->tx_pos, &x->tx_ori, &x->rx_pos, &x->rx_ori,
                                            &x->fbs, &x->lbs, &x->pg, &x->pl, &x->M, &x->aod, &x->eod, &x->aoa, &x->eoa, &x->pc,
                                            &x->n_int, &x->coord);

    for (arma::uword k = 0; k < n_cir; ++k)
    {
        quadriga_lib::channel<double> c; // The downlink of CIR k at the first frequency
        c.tx_pos = d.tx_pos.col(k), c.rx_pos = d.rx_pos.col(k), c.tx_orientation = d.tx_ori.col(k), c.rx_orientation = d.rx_ori.col(k);
        c.path_gain = {d.pg[k].col(0)}, c.path_length = {d.pl[k]}, c.polmat = {d.M[k].slice(0)};
        c.path_angles = {arma::join_rows(d.aod[k], d.eod[k], d.aoa[k], d.eoa[k])};
        c.fbs_pos = {d.fbs[k]}, c.lbs_pos = {d.lbs[k]};
        c.n_interact = {arma::conv_to<arma::Col<unsigned>>::from(d.n_int[k])};
        c.interact_coord = {arma::conv_to<arma::mat>::from(d.coord[k])};
        REQUIRE(c.is_valid().empty());
        quadriga_lib::channel_reverse(c);

        const double tol = 1e-12; // Angles and positions of the reader come from the same float coordinates
        CHECK(arma::approx_equal(c.tx_pos, u.tx_pos.col(k), "absdiff", 0.0));
        CHECK(arma::approx_equal(c.rx_pos, u.rx_pos.col(k), "absdiff", 0.0));
        CHECK(arma::approx_equal(c.tx_orientation, u.tx_ori.col(k), "absdiff", 0.0));
        CHECK(arma::approx_equal(c.rx_orientation, u.rx_ori.col(k), "absdiff", 0.0));
        CHECK(arma::approx_equal(c.polmat[0], arma::mat(u.M[k].slice(0)), "absdiff", 0.0));
        CHECK(arma::approx_equal(c.path_gain[0], arma::vec(u.pg[k].col(0)), "reldiff", tol));
        CHECK(arma::approx_equal(c.path_angles[0], arma::mat(arma::join_rows(u.aod[k], u.eod[k], u.aoa[k], u.eoa[k])), "absdiff", tol));
        CHECK(arma::approx_equal(c.fbs_pos[0], u.fbs[k], "absdiff", tol));
        CHECK(arma::approx_equal(c.lbs_pos[0], u.lbs[k], "absdiff", tol));

        // The reader keeps coord in the stored order; its path_coord runs from the uplink Tx, as interact_coord here
        arma::uword i0 = 0;
        for (arma::uword p = 0; p < c.n_interact[0].n_elem; ++p)
        {
            const arma::uword m = c.n_interact[0][p];
            if (m > 0)
                CHECK(arma::approx_equal(arma::mat(c.interact_coord[0].cols(i0, i0 + m - 1)), arma::mat(u.pc[k][p].cols(1, m)), "absdiff", 0.0));
            i0 += m;
        }
    }
}

TEST_CASE("channel_reverse - the reversed paths give the uplink of get_channels_spherical")
{
    // Reciprocity: the coefficients from the reversed channel with the arrays swapped are the plain transpose of the
    // downlink coefficients. Arrays with different polarisations at the two ends (xpol, +-45 deg slant) and element
    // offsets, a random Jones matrix per path, single- and double-bounce paths and a LOS path.
    auto A = quadriga_lib::generate_antenna<double>("xpol", 5.0, 3.5e9);
    auto S = quadriga_lib::generate_antenna<double>("3gpp", 5.0, 3.5e9, {}, {2, 1, 2, 3}); // +-45 deg slant, 2 elements
    A.element_pos = {{0.03, -0.02}, {0.01, 0.04}, {-0.05, 0.02}};
    quadriga_lib::channel<double> c;
    c.tx_pos = arma::vec{0.0, 0.0, 25.0}, c.rx_pos = arma::vec{80.0, 40.0, 1.5};
    c.tx_orientation = arma::vec{0.1, -0.2, 0.7}, c.rx_orientation = arma::vec{-0.3, 0.15, 2.1};
    arma::mat fbs = {{30.0, 40.0, -20.0, 10.0}, {-15.0, 20.0, 35.0, -40.0}, {5.0, 12.75, 8.0, 2.0}};
    arma::mat lbs = fbs + arma::mat{{0.0, 0.0, 12.0, -7.0}, {0.0, 0.0, -9.0, 6.0}, {0.0, 0.0, 3.0, 1.0}};
    fbs.col(1) = (c.tx_pos + c.rx_pos) / 2.0; // LOS path
    lbs.col(1) = fbs.col(1);
    arma::vec pl(4);
    for (arma::uword p = 0; p < 4; ++p)
        pl(p) = arma::norm(fbs.col(p) - c.tx_pos) + arma::norm(lbs.col(p) - fbs.col(p)) + arma::norm(c.rx_pos - lbs.col(p));
    c.fbs_pos = {fbs}, c.lbs_pos = {lbs}, c.path_gain = {arma::vec{0.4, 1.0, 0.2, 0.7}}, c.path_length = {pl};
    c.polmat = {arma::randn(8, 4)};

    arma::cx_cube cd, cu;
    arma::cube dd, du;
    quadriga_lib::get_channels_spherical(A, S, c.tx_pos, c.tx_orientation, c.rx_pos, c.rx_orientation, fbs, lbs,
                                         c.path_gain[0], pl, c.polmat[0], cd, dd, 3.5e9, "absolute");
    c.coeff = {cd}, c.delay = {dd};
    auto r = c;
    quadriga_lib::channel_reverse(r);
    quadriga_lib::get_channels_spherical(S, A, r.tx_pos, r.tx_orientation, r.rx_pos, r.rx_orientation, r.fbs_pos[0],
                                         r.lbs_pos[0], r.path_gain[0], r.path_length[0], r.polmat[0], cu, du, 3.5e9, "absolute");
    REQUIRE(cu.n_rows == cd.n_cols);
    const double tol = 1e-6 * arma::abs(cd).max(); // Single-precision antenna interpolation (AVX2) in the other order
    for (arma::uword p = 0; p < 4; ++p)
    {
        CHECK(arma::approx_equal(arma::cx_mat(cu.slice(p)), arma::cx_mat(r.coeff[0].slice(p)), "absdiff", tol));
        CHECK(arma::approx_equal(arma::mat(du.slice(p)), arma::mat(r.delay[0].slice(p)), "absdiff", 1e-12 * dd.max()));
    }
}

TEST_CASE("channel_reverse - the IEEE uplink reverses the downlink names")
{
    const auto ant = quadriga_lib::generate_antenna<double>("omni");
    const auto dl = quadriga_lib::get_channels_ieee_indoor(ant, ant, "B", 5.25e9, 10.0e-9, 3, 0.0, 0.1, 1.2, 1.2, {},
                                                           {}, false, {}, 2, 50.0, 7);
    const auto ul = quadriga_lib::get_channels_ieee_indoor(ant, ant, "B", 5.25e9, 10.0e-9, 3, 0.0, 0.1, 1.2, 1.2, {},
                                                           {}, true, {}, 2, 50.0, 7);
    REQUIRE(dl.size() == 3);
    REQUIRE(ul.size() == 3);
    for (size_t i = 0; i < 3; ++i)
    {
        const std::string sta = "STA" + std::to_string(i + 1);
        CHECK(dl[i].name == "AP1_" + sta);
        CHECK(ul[i].name == sta + "_AP1");
        auto r = dl[i];
        quadriga_lib::channel_reverse(r);
        CHECK(ul[i].name == r.name);
    }
}

TEST_CASE("channel_reverse - input validation")
{
    auto c = rev_test_channel<double>();
    auto ok = c;
    CHECK_NOTHROW(quadriga_lib::channel_reverse(ok));

    c.coeff[1] = arma::cx_cube(2, 2, 2, arma::fill::zeros); // n_tx differs between the snapshots
    const auto before = c;
    CHECK_THROWS_AS(quadriga_lib::channel_reverse(c), std::invalid_argument);
    CHECK(c.name == before.name); // Unchanged after the error
    CHECK(same(c.tx_pos, before.tx_pos));
    CHECK(same(c.polmat[0], before.polmat[0]));
}
