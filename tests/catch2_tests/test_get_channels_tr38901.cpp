// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Tests of get_channels_tr38901, the one call from a TR 38.901 scenario to the channels of the serving links: the call
// against the manual path (generate_layout, set_antenna, init_link_states, attach_terminals, get_channels_layout), the
// layout tuples, the snapshots, forced LOS states, the RSRP rule, the uplink, oxygen absorption, several frequencies, one
// array per frequency, the seed, the scenario folders, UTs at given positions, the wrap switch and the input checks.
// Oracles: the manual path with the same seed; the distance v T a UT moves; generate_layout with the same tuples; the
// transpose of the downlink; the grip losses of TR 38.901 Table 7.6.14.2-2. Fixtures: qd_test_layout.hpp.

#include <catch2/catch_test_macros.hpp>

#include "quadriga_layout.hpp"
#include "quadriga_gbsm.hpp"
#include "qd_test_layout.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <string>
#include <vector>
#include "qd_test_flags.hpp"

namespace
{
// 2x1 single-polarized BS panel and a cross-polarized UT at 10 deg resolution, so that the suite stays fast
const quadriga_lib::arrayant<double> &bs()
{
    static const auto a = quadriga_lib::generate_antenna<double>("3gpp", 10.0, 3.5e9, {}, {2, 1, 1, 1});
    return a;
}
const quadriga_lib::arrayant<double> &ut()
{
    static const auto a = quadriga_lib::generate_antenna<double>("xpol", 10.0, 3.5e9);
    return a;
}

// First difference of two channel lists ("" = equal) within 'tol' times the largest magnitude of each array
template <typename T>
bool same(const arma::Cube<T> &a, const arma::Cube<T> &b, double tol)
{
    if (arma::size(a) != arma::size(b))
        return false;
    const double m = a.is_empty() ? 0.0 : arma::abs(a).max();
    return arma::approx_equal(a, b, "absdiff", tol * m + 1e-300);
}
std::string diff(const std::vector<quadriga_lib::channel<double>> &a, const std::vector<quadriga_lib::channel<double>> &b, double tol = 1e-12)
{
    if (a.size() != b.size())
        return "size " + std::to_string(a.size()) + " " + std::to_string(b.size());
    for (size_t c = 0; c < a.size(); ++c)
    {
        if (a[c].name != b[c].name)
            return "name " + a[c].name + " " + b[c].name;
        if (a[c].coeff.size() != b[c].coeff.size())
            return "n_snap of " + a[c].name;
        for (size_t s = 0; s < a[c].coeff.size(); ++s)
            if (!same(a[c].coeff[s], b[c].coeff[s], tol) || !same(a[c].delay[s], b[c].delay[s], tol))
                return "coefficients of " + a[c].name;
    }
    return "";
}

// The channels of the serving nodes from the manual path on a layout with links and pairing
std::vector<quadriga_lib::channel<double>> serving(const quadriga_lib::layout &L, const arma::uvec &node, const arma::vec &times = {},
                                                   const std::string &output = "taps")
{
    arma::umat idx;
    auto all = quadriga_lib::get_channels_layout(L, qdt_flags({{"rays", output == "rays"}}), {}, times, 0.5, "", -1, {}, &idx);
    std::vector<quadriga_lib::channel<double>> out;
    for (arma::uword c = 0; c < idx.n_cols; ++c)
        if (idx(0, c) == node[idx(1, c)])
            out.push_back(all[c]);
    return out;
}
} // namespace

TEST_CASE("get_channels_tr38901 - the manual path with the same seed")
{
    const arma::uword n_ut = 2;
    arma::mat gain;
    quadriga_lib::layout Lo;
    arma::umat chan_ind;
    const auto ch = quadriga_lib::get_channels_tr38901({bs()}, {ut()}, "UMa", {3.5e9}, n_ut, 7, {}, {0.0}, {}, {}, {}, {}, {}, "", "wrap", NAN, {}, {}, {}, {}, {}, &gain, &Lo, &chan_ind);

    quadriga_lib::layout L = quadriga_lib::generate_layout("UMa", n_ut, {3.5e9}, {}, {0.0}, {}, {}, {}, {}, {}, {}, {}, {}, {}, 7);
    quadriga_lib::set_antenna(L, bs(), {});
    quadriga_lib::set_antenna(L, ut(), "rx");
    quadriga_lib::init_link_states(L, "38.901");
    arma::uvec site;
    arma::mat g;
    const arma::uvec node = quadriga_lib::attach_terminals(L, {}, {}, {}, &site, &g);
    L.pairing = arma::join_cols(site.t(), arma::regspace<arma::urowvec>(0, site.n_elem - 1));

    REQUIRE(node.n_elem == 3 * n_ut);
    CHECK(diff(ch, serving(L, node)) == ""); // Only the serving sectors are computed, each as in the full set
    CHECK(arma::approx_equal(gain, g, "absdiff", 1e-12));
    CHECK(qd_layout_diff(Lo, L) == "");
    CHECK(Lo.links.n_link() == L.links.n_link());
    REQUIRE(chan_ind.n_rows == 5);
    REQUIRE(chan_ind.n_cols == ch.size());
    for (arma::uword c = 0; c < chan_ind.n_cols; ++c)
    {
        CHECK(chan_ind(0, c) == node[c]);
        CHECK(chan_ind(1, c) == c);
        CHECK(chan_ind(2, c) == 0);
        CHECK(chan_ind(4, c) == node[c]);
    }

    // With UTs at given positions: the manual path drops them with drop_terminals
    const arma::mat P = {{120.0, -900.0}, {-40.0, 350.0}, {NAN, 4.5}};
    arma::mat gain2;
    quadriga_lib::layout Lo2;
    const auto ch2 = quadriga_lib::get_channels_tr38901({bs()}, {ut()}, "UMa", {3.5e9}, n_ut, 7, {}, {0.0}, {}, {}, {}, {}, {}, "", "wrap", NAN, {}, P, {}, {}, {}, &gain2, &Lo2);
    quadriga_lib::layout M = quadriga_lib::generate_layout("UMa", 0, {3.5e9}, {}, {0.0}, {}, {}, {}, {}, {}, {}, {}, {}, {}, 7);
    quadriga_lib::drop_terminals(M, n_ut, {}, {}, {}, P, {}, {}, 7);
    quadriga_lib::set_antenna(M, bs(), {});
    quadriga_lib::set_antenna(M, ut(), "rx");
    quadriga_lib::init_link_states(M, "38.901");
    arma::uvec site2;
    arma::mat g2;
    const arma::uvec node2 = quadriga_lib::attach_terminals(M, {}, {}, {}, &site2, &g2);
    M.pairing = arma::join_cols(site2.t(), arma::regspace<arma::urowvec>(0, site2.n_elem - 1));
    REQUIRE(node2.n_elem == 2 + 3 * n_ut);
    CHECK(diff(ch2, serving(M, node2)) == "");
    CHECK(arma::approx_equal(gain2, g2, "absdiff", 1e-12));
    CHECK(qd_layout_diff(Lo2, M) == "");
}

TEST_CASE("get_channels_tr38901 - UTs at given positions, before the random UTs")
{
    // n_ut = 0: only the given positions, UT1..UT3 in column order, against all 57 sectors of the default drop; z as given
    const arma::mat P = {{100.0, -300.0, 1000.0}, {50.0, 200.0, 0.0}, {1.5, 7.5, 2.0}};
    arma::mat gain;
    quadriga_lib::layout Lo;
    arma::umat chan_ind;
    const auto ch = quadriga_lib::get_channels_tr38901({bs()}, {ut()}, "UMa", {3.5e9}, 0, 3, {}, {}, {}, {}, {}, {}, {}, "", "wrap", NAN, {}, P, {}, {}, {}, &gain, &Lo, &chan_ind);
    REQUIRE(ch.size() == 3);
    CHECK(gain.n_rows == 3);
    CHECK(gain.n_cols == 57);
    REQUIRE(Lo.rx.n_node() == 3);
    CHECK(arma::approx_equal(Lo.rx.pos, P, "absdiff", 0.0));
    CHECK(Lo.rx.name == std::vector<std::string>{"UT1", "UT2", "UT3"});
    REQUIRE(chan_ind.n_cols == 3);
    for (arma::uword c = 0; c < 3; ++c)
        CHECK(chan_ind(1, c) == c);

    // Placed and random UTs in an indoor preset (the drop needs the hall): 3 + 2 x 12 UTs, the placed ones first
    const arma::mat Q = {{-50.0, 0.0, 40.0}, {-20.0, 0.0, 15.0}, {1.0, 1.5, 2.0}};
    quadriga_lib::layout Lh;
    const auto ch2 = quadriga_lib::get_channels_tr38901({bs()}, {ut()}, "InH_Open", {3.5e9}, 2, 3, {}, {}, {}, {}, {}, {}, {}, "", "wrap", NAN, {}, Q, {}, {}, {}, nullptr, &Lh);
    CHECK(ch2.size() == 27);
    REQUIRE(Lh.rx.n_node() == 27);
    CHECK(arma::approx_equal(Lh.rx.pos.cols(0, 2), Q, "absdiff", 0.0));
    CHECK(Lh.rx.name[3] == "UT4");
    CHECK(Lh.rx.name[26] == "UT27");
    // The random UTs keep the positions of the drop without placed UTs (the same stream)
    quadriga_lib::layout Lr;
    quadriga_lib::get_channels_tr38901({bs()}, {ut()}, "InH_Open", {3.5e9}, 2, 3, {}, {}, {}, {}, {}, {}, {}, "", "wrap", NAN, {}, {}, {}, {}, {}, nullptr, &Lr);
    CHECK(arma::approx_equal(Lh.rx.pos.cols(3, 26), Lr.rx.pos, "absdiff", 0.0));
}

TEST_CASE("get_channels_tr38901 - placed UTs move with the time grid; their channels do not depend on the other UTs")
{
    // 10 m/s for 1 s along the direction of the UT
    quadriga_lib::layout Lo;
    const arma::mat P = arma::vec{200.0, 100.0, NAN};
    const auto ch = quadriga_lib::get_channels_tr38901({bs()}, {ut()}, "UMa", {3.5e9}, 0, 4, {}, {0.0}, {}, {}, {NAN, NAN, 10.0}, {}, {1.0, 0.5}, "", "wrap", NAN, {}, P, {}, {}, {}, nullptr, &Lo);
    REQUIRE(ch.size() == 1);
    REQUIRE(ch[0].n_snap() == 3);
    const double a = Lo.rx.direction(0, 0);
    const arma::vec step = ch[0].rx_pos.col(2) - ch[0].rx_pos.col(0);
    CHECK(arma::approx_equal(step, arma::vec{10.0 * std::cos(a), 10.0 * std::sin(a), 0.0}, "absdiff", 1e-9));

    // Omni arrays and a fixed heading: the channel of the UT at P is the same with a second UT at Q
    const auto omni = quadriga_lib::generate_antenna<double>("omni", 10.0);
    auto call = [&](const arma::mat &pos, arma::mat *g)
    {
        return quadriga_lib::get_channels_tr38901({omni}, {omni}, "UMa", {3.5e9}, 0, 8, {}, {}, {}, {}, {NAN, NAN, NAN, 0.0, 0.0, 0.0}, {}, {}, "", "wrap", NAN, {}, pos, {}, {}, {}, g);
    };
    arma::mat g1, g2;
    const auto c1 = call(arma::mat(arma::vec{150.0, 80.0, NAN}), &g1);
    const auto c2 = call(arma::mat{{150.0, -200.0}, {80.0, 30.0}, {NAN, NAN}}, &g2);
    REQUIRE(c2.size() == 2);
    CHECK(diff(c1, {c2[0]}) == "");
    CHECK(arma::approx_equal(g1.row(0), g2.row(0), "absdiff", 1e-12));
}

TEST_CASE("get_channels_tr38901 - wrap switch: the nearest image or the real site")
{
    // One UMa site of one sector: the UT at (1000, 0) sees the image (1, -2) 133.97 m away (brute force over the lattice);
    // without wrap, the site itself at 1000 m
    const arma::mat P = arma::vec{1000.0, 0.0, 1.5};
    for (bool wrap : {true, false})
    {
        const auto ch = quadriga_lib::get_channels_tr38901({bs()}, {ut()}, "UMa", {3.5e9}, 0, 5, {}, {0.0, NAN, 1.0}, {}, {}, {}, {}, {}, "", qdt_flags({{"wrap", wrap}}), NAN, {}, P);
        REQUIRE(ch.size() == 1);
        const double d = std::hypot(ch[0].rx_pos(0, 0) - ch[0].tx_pos(0, 0), ch[0].rx_pos(1, 0) - ch[0].tx_pos(1, 0));
        CHECK(std::abs(d - (wrap ? 133.97 : 1000.0)) < 0.01);
    }
}

TEST_CASE("get_channels_tr38901 - a UT at the position of a site throws where its link would be missing")
{
    // One UMa site BS1 at (0, 0, 25 m): a UT at the BS position has no propagation link, so the call throws instead of
    // returning one channel less; 0.1 m below it, both UTs get their channel
    auto call = [&](const arma::mat &pos, bool wrap)
    {
        return quadriga_lib::get_channels_tr38901({bs()}, {ut()}, "UMa", {3.5e9}, 0, 1, {}, {0.0}, {}, {}, {}, {}, {}, "", qdt_flags({{"wrap", wrap}}), NAN, {}, pos);
    };
    arma::mat P = {{0.0, 100.0}, {0.0, 0.0}, {25.0, 1.5}};
    CHECK(qd_layout_throws([&] { call(P, true); }) ==
          "Input 'ut_pos': the UT of column 0 is at the position of site 'BS1' (within 1e-4 m), where it has no propagation link.");
    P(2, 0) = 24.9;
    CHECK(call(P, true).size() == 2);

    // At the wrap image +a1 of BS1: the drop checks the wrap images with and without wrap
    const auto L0 = quadriga_lib::generate_layout("UMa", 0, {}, {}, {0.0});
    REQUIRE(L0.wrap.n_cols == 2);
    const arma::mat Pw = arma::vec{L0.wrap(0, 0), L0.wrap(1, 0), 25.0};
    CHECK(qd_layout_throws([&] { call(Pw, true); }).find("site 'BS1'") != std::string::npos);
    CHECK(qd_layout_throws([&] { call(Pw, false); }).find("site 'BS1'") != std::string::npos);
}

TEST_CASE("get_channels_tr38901 - the minimum distance applies to the random UTs only")
{
    // ut entry 1 = 50 m with a UT placed 10 m from the site: kept; the 3 random UTs keep 50 m to the nearest image
    quadriga_lib::layout Lo;
    quadriga_lib::get_channels_tr38901({bs()}, {ut()}, "UMa", {3.5e9}, 1, 6, {}, {0.0}, {}, {}, {NAN, 50.0}, {}, {}, "", "wrap", NAN, {}, arma::mat(arma::vec{10.0, 0.0, NAN}), {}, {}, {}, nullptr, &Lo);
    REQUIRE(Lo.rx.n_node() == 4);
    CHECK(Lo.rx.pos(0, 0) == 10.0);
    CHECK(Lo.rx.pos(1, 0) == 0.0);
    const auto S = qd_layout_sites(Lo.tx);
    const arma::mat I = qd_layout_images(Lo.wrap);
    for (arma::uword i = 1; i < 4; ++i)
    {
        arma::uword s = 0, k = 0;
        CHECK(qd_layout_nearest(S, I, Lo.rx.pos(0, i), Lo.rx.pos(1, i), s, k) >= 50.0 - 1e-9);
    }
}

TEST_CASE("get_channels_tr38901 - the first BS port with non-zero weights selects the serving sector")
{
    // Beam 0 is disabled and keeps its port with zero weights: the sectors and gains are those of attach_terminals with port
    // 1, for both rules; every choice of links works. Without any active port the call throws
    auto a = quadriga_lib::generate_antenna<double>("3gpp", 10.0, 3.5e9, {}, {4, 1}, {}, {}, {1, 1}, {{arma::datum::nan, 0.0}, {6.0, 0.0}});
    quadriga_lib::layout L = quadriga_lib::generate_layout("UMa", 2, {3.5e9}, {}, {0.0}, {}, {}, {}, {}, {}, {}, {}, {}, {}, 7);
    quadriga_lib::set_antenna(L, a, {});
    quadriga_lib::set_antenna(L, ut(), "rx");
    quadriga_lib::init_link_states(L, "38.901");
    for (const std::string rule : {"large_scale", "rsrp"})
        for (const std::string links : {"serving", "site", "all"})
        {
            arma::mat gain, g;
            arma::umat chan_ind;
            std::vector<quadriga_lib::channel<double>> ch;
            REQUIRE_NOTHROW(ch = quadriga_lib::get_channels_tr38901({a}, {ut()}, "UMa", {3.5e9}, 2, 7, {}, {0.0}, {}, {}, {}, {}, {}, "", qdt_flags({{"site", links == "site"}, {"all", links == "all"}, {"rsrp", rule == "rsrp"}, {"wrap", true}}), NAN, {}, {}, {}, {}, {}, &gain, nullptr, &chan_ind));
            const arma::uvec node = quadriga_lib::attach_terminals(L, qdt_flags({{"rsrp", rule == "rsrp"}}), {1, 0}, rule == "rsrp" ? quadriga_lib::generate_rays(L) : std::vector<std::vector<quadriga_lib::gbsm_rays>>(), nullptr, &g);
            CHECK(arma::approx_equal(gain, g, "absdiff", 1e-9));
            REQUIRE(chan_ind.n_rows == 5);
            for (arma::uword c = 0; c < chan_ind.n_cols; ++c) // row 4: the serving sector, with every choice of links
            {
                CHECK(chan_ind(4, c) == node[chan_ind(1, c)]);
                if (links == "serving")
                    CHECK(chan_ind(0, c) == node[chan_ind(1, c)]);
            }
        }
    a.port_weights.zeros();
    CHECK_THROWS_AS(quadriga_lib::get_channels_tr38901({a}, {ut()}, "UMa", {3.5e9}, 1, 7, {}, {0.0}), std::invalid_argument);
}

TEST_CASE("get_channels_tr38901 - the default drop: 19 sites with wrap-around, 57 cells")
{
    arma::mat gain;
    arma::umat chan_ind;
    const auto ch = quadriga_lib::get_channels_tr38901({bs()}, {ut()}, "UMa", {3.5e9}, 1, 31, {}, {}, {}, {}, {}, {}, {}, "", "wrap", NAN, {}, {}, {}, {}, {}, &gain, nullptr, &chan_ind);
    REQUIRE(ch.size() == 57);
    REQUIRE(gain.n_rows == 57);
    REQUIRE(gain.n_cols == 57);
    for (arma::uword c = 0; c < 57; ++c)
    {
        CHECK(chan_ind(0, c) == gain.row(c).index_max());
        CHECK(chan_ind(1, c) == c);
    }
}

TEST_CASE("get_channels_tr38901 - the layout tuples reach generate_layout")
{
    // ISD 200 m, one site with one sector, BS at 30 m, all UTs outdoors at 1.8 m
    arma::mat gain;
    quadriga_lib::layout Lo;
    const auto ch = quadriga_lib::get_channels_tr38901({bs()}, {ut()}, "UMa", {3.5e9}, 3, 5, {200.0}, {0.0, NAN, 1.0}, {}, {30.0}, {1.8}, {0.0}, {}, "", "wrap", NAN, {}, {}, {}, {}, {}, &gain, &Lo);
    const quadriga_lib::layout L = quadriga_lib::generate_layout("UMa", 3, {3.5e9}, {200.0}, {0.0, NAN, 1.0}, {}, {30.0}, {1.8}, {0.0},
                                                                 {}, {}, {}, {}, {}, 5);
    REQUIRE(ch.size() == 3);
    CHECK(gain.n_cols == 1);
    CHECK(arma::approx_equal(Lo.tx.pos, L.tx.pos, "absdiff", 0.0));
    CHECK(arma::approx_equal(Lo.rx.pos, L.rx.pos, "absdiff", 0.0));
    CHECK(arma::approx_equal(Lo.wrap, L.wrap, "absdiff", 0.0));
    CHECK(Lo.tx.pos(2, 0) == 30.0);
    CHECK(arma::all(Lo.rx.pos.row(2) == 1.8));
    CHECK(arma::all(Lo.rx.indoor == 0));
    CHECK(std::abs(arma::norm(Lo.wrap.col(0)) - 200.0) < 1e-9 * 200.0); // one site repeated at the ISD of 200 m
}

TEST_CASE("get_channels_tr38901 - links: the serving sector, the sectors of its site, all sectors")
{
    // 7 sites of 2 sectors (one ring), one UT per cell: 14 UTs
    auto call = [](const std::string &links, quadriga_lib::layout *Lo, arma::umat *idx)
    {
        return quadriga_lib::get_channels_tr38901({bs()}, {ut()}, "UMa", {3.5e9}, 1, 19, {}, {1.0, NAN, 2.0}, {}, {}, {}, {}, {}, "", qdt_flags({{"site", links == "site"}, {"all", links == "all"}, {"wrap", true}}), NAN, {}, {}, {}, {}, {}, nullptr, Lo, idx);
    };
    quadriga_lib::layout L1, L2, L3;
    arma::umat i1, i2, i3;
    const auto serv = call("serving", &L1, &i1), site = call("site", &L2, &i2), all = call("all", &L3, &i3);
    REQUIRE(serv.size() == 14);
    REQUIRE(site.size() == 28);
    REQUIRE(all.size() == 196);

    // "all": the channels of get_channels_layout of the returned layout (empty pairing), BS node fastest, then UT
    CHECK(L3.pairing.is_empty());
    arma::umat ia;
    CHECK(diff(all, quadriga_lib::get_channels_layout(L3, {}, {}, {}, 0.5, "", -1, {}, &ia)) == "");
    CHECK(qd_layout_same_int(arma::umat(i3.rows(0, 3)), arma::umat(ia.rows(0, 3)))); // row 4: the serving sectors, none in ia
    for (arma::uword u = 0; u < 14; ++u) // The serving channels are among them
    {
        const arma::uword c = u * 14 + i1(0, u);
        CHECK(i3(0, c) == i1(0, u));
        CHECK(i3(1, c) == u);
        CHECK(diff({serv[u]}, {all[c]}) == "");
    }

    // "site": the 2 sectors of the serving site of each UT, the serving one among them
    for (arma::uword c = 0; c < 28; ++c)
        CHECK(L2.tx.name[i2(0, c)] == L1.tx.name[i1(0, i2(1, c))]);
    for (arma::uword u = 0; u < 14; ++u)
        CHECK(arma::any(i2.row(0).cols(2 * u, 2 * u + 1) == i1(0, u)));
}

TEST_CASE("get_channels_tr38901 - snapshots of the time grid, UTs moving at the given speed")
{
    const auto ch = quadriga_lib::get_channels_tr38901({bs()}, {ut()}, "UMi", {3.5e9}, 1, 11, {}, {0.0}, {}, {}, {NAN, NAN, 10.0}, {},
                                                       {0.0105, 1e-3});
    REQUIRE(ch.size() == 3);
    for (const auto &c : ch)
    {
        REQUIRE(c.n_snap() == 11);
        CHECK(std::abs(arma::norm(c.rx_pos.col(10) - c.rx_pos.col(0)) - 0.1) < 1e-9); // 10 m/s for 10 ms
        CHECK(arma::norm(c.tx_pos.col(10) - c.tx_pos.col(0)) == 0.0);
    }
    // One entry: an interval of 1 ms; the preset speed of indoor UTs is 3 km/h, of those in cars 40 km/h; none is still
    const auto ch2 = quadriga_lib::get_channels_tr38901({bs()}, {ut()}, "UMi", {3.5e9}, 1, 11, {}, {0.0}, {}, {}, {}, {}, {0.01});
    for (const auto &c : ch2)
    {
        REQUIRE(c.n_snap() == 11);
        CHECK(arma::norm(c.rx_pos.col(10) - c.rx_pos.col(0)) > 0.008 - 1e-9);
    }
    // A ratio that rounds below an integer keeps its last snapshot: 0.3 / 0.1 = 2.9999999999999996
    CHECK(quadriga_lib::get_channels_tr38901({bs()}, {ut()}, "UMi", {3.5e9}, 1, 11, {}, {0.0}, {}, {}, {}, {}, {0.3, 0.1})[0].n_snap() == 4);
}

TEST_CASE("get_channels_tr38901 - forced LOS and NLOS states")
{
    for (const std::string los : {"los", "nlos"})
    {
        // Outdoor UTs: a LOS link has a path of type 0 (LOS) with power, an NLOS link none
        quadriga_lib::layout Lo;
        const auto ch = quadriga_lib::get_channels_tr38901({bs()}, {ut()}, "UMi", {3.5e9}, 3, 21, {}, {0.0}, {}, {}, {}, {0.0}, {}, "", {los, "rays", "wrap"}, NAN, {}, {}, {}, {}, {}, nullptr, &Lo);
        REQUIRE(Lo.links.n_link() > 0);
        CHECK(arma::all(Lo.links.los == (los == "los" ? 1u : 0u)));
        REQUIRE(ch.size() == 9);
        for (const auto &c : ch)
        {
            const arma::u32_vec type = qd_layout_par<arma::u32_vec>(c, "path_type");
            double p_los = 0.0;
            for (arma::uword p = 0; p < type.n_elem; ++p)
                if (type[p] == 0)
                    p_los += c.path_gain[0][p];
            CHECK((p_los > 0.0) == (los == "los"));
        }

        // layout_out describes the simulated state: the conf of each link is one of the forced state
        for (arma::uword l = 0; l < Lo.links.n_link(); ++l)
            CHECK((Lo.links.conf_names[Lo.links.i_conf[l]].find("NLOS") == std::string::npos) == (los == "los"));

        // Its seeds are those the pipeline derives for an edited state: with another conf in i_conf, the pipeline
        // hashes the seed of the derived conf, which gives the same channels
        quadriga_lib::layout Le = Lo;
        for (arma::uword l = 0; l < Le.links.n_link(); ++l)
            Le.links.i_conf[l] = (Le.links.i_conf[l] + 1) % (arma::u32)Le.links.conf_names.size();
        CHECK(diff(quadriga_lib::get_channels_layout(Lo), quadriga_lib::get_channels_layout(Le)) == "");

        // UTs in buildings and cars (default indoor shares): each link has the conf of the forced state, the O2I conf
        // exactly for the UTs in buildings
        quadriga_lib::layout Li;
        quadriga_lib::get_channels_tr38901({bs()}, {ut()}, "UMi", {3.5e9}, 10, 21, {}, {0.0}, {}, {}, {}, {}, {}, "", {los, "wrap"}, NAN, {}, {}, {}, {}, {}, nullptr, &Li);
        arma::uword n_building = 0;
        for (arma::uword l = 0; l < Li.links.n_link(); ++l)
        {
            const std::string &c = Li.links.conf_names[Li.links.i_conf[l]];
            const bool building = Li.links.indoor[l] == 1 || Li.links.indoor[l] == 3;
            CHECK((c.find("NLOS") == std::string::npos) == (los == "los"));
            CHECK((c.find("O2I") != std::string::npos) == building);
            n_building += building ? 1 : 0;
        }
        CHECK(n_building > 0);
        CHECK(n_building < Li.links.n_link());
    }
}

TEST_CASE("get_channels_tr38901 - chan_ind names the BS sector, UT, frequency, link and serving sector of each channel")
{
    // 7 sites of 2 sectors, one UT per cell, with "serving" and "site" (uplink) at two frequencies and "all" at one: row 3
    // is the link of the site of the BS sector (row 0) and the UT (row 1) in layout_out.links, so the sectors of one site
    // share it; row 4 is the serving sector, the column of the highest gain in the row of the UT in gain_dB, and equals
    // row 0 by default; with uplink, rows 0 and 1 keep these meanings; the channels do not depend on whether chan_ind is
    // requested
    for (const auto &[links, uplink] : std::vector<std::pair<std::string, bool>>{{"serving", false}, {"site", true}, {"all", false}})
    {
        arma::umat chan_ind;
        arma::mat gain;
        quadriga_lib::layout Lo;
        const arma::vec fc = links == "all" ? arma::vec{3.5e9} : arma::vec{3.5e9, 6.0e9};
        const auto ch = quadriga_lib::get_channels_tr38901({bs()}, {ut()}, "UMa", fc, 1, 5, {}, {1.0, NAN, 2.0}, {}, {}, {}, {}, {}, "", qdt_flags({{"site", links == "site"}, {"all", links == "all"}, {"uplink", uplink}, {"wrap", true}}), NAN, {}, {}, {}, {}, {}, &gain, &Lo, &chan_ind);
        if (links == "serving")
            CHECK(diff(ch, quadriga_lib::get_channels_tr38901({bs()}, {ut()}, "UMa", fc, 1, 5, {}, {1.0, NAN, 2.0}, {}, {}, {}, {}, {}, "", qdt_flags({{"site", links == "site"}, {"all", links == "all"}, {"wrap", true}}))) == "");
        const qd_layout_site_list site = qd_layout_sites(Lo.tx), term = qd_layout_sites(Lo.rx);
        REQUIRE(site.name.size() == 7);
        REQUIRE(term.name.size() == 14);
        REQUIRE(chan_ind.n_rows == 5);
        REQUIRE(chan_ind.n_cols == ch.size());
        CHECK(ch.size() == (links == "all" ? 14 * 14 : links == "site" ? 2 * 2 * 14 : 2 * 14));
        for (arma::uword c = 0; c < chan_ind.n_cols; ++c)
        {
            const arma::uword l = chan_ind(3, c);
            REQUIRE(l < Lo.links.n_link());
            size_t s = 0;
            while (std::find(site.nodes[s].begin(), site.nodes[s].end(), chan_ind(0, c)) == site.nodes[s].end())
                ++s;
            CHECK(Lo.links.i_tx[l] == s);
            CHECK(term.name[Lo.links.i_rx[l]] == Lo.rx.name[chan_ind(1, c)]);
            CHECK(Lo.links.i_segment[l] == 0);
            CHECK(chan_ind(2, c) == c / (ch.size() / fc.n_elem));
            CHECK(chan_ind(4, c) == gain.row(chan_ind(1, c)).index_max());
            if (links == "serving")
                CHECK(chan_ind(0, c) == chan_ind(4, c));
        }
    }
}

TEST_CASE("get_channels_tr38901 - the RSRP rule as attach_terminals with the rays of all links")
{
    // Each choice of links at 60 GHz, with oxygen and for "serving" also without, against the manual path: attach_terminals
    // and get_channels_from_rays with the rays of all links (one site of 3 sectors, 3 UTs; several sites: the oxygen case)
    for (const auto &[links, oxygen] : std::vector<std::pair<std::string, bool>>{{"serving", false}, {"serving", true}, {"site", true}, {"all", true}})
    {
        arma::mat gain2, g2;
        arma::umat chan_ind, idx;
        quadriga_lib::layout L2;
        const auto c2 = quadriga_lib::get_channels_tr38901({bs()}, {ut()}, "UMa", {60.0e9}, 1, 3, {}, {0.0}, {}, {}, {}, {}, {}, "", qdt_flags({{"site", links == "site"}, {"all", links == "all"}, {"rsrp", true}, {"oxygen", oxygen}, {"wrap", true}}), NAN, {}, {}, {}, {}, {}, &gain2, &L2, &chan_ind);
        const auto rays = quadriga_lib::generate_rays(L2);
        const arma::uvec n2 = quadriga_lib::attach_terminals(L2, qdt_flags({{"rsrp", true}, {"oxygen", oxygen}}), {}, rays, nullptr, &g2);
        CHECK(arma::approx_equal(gain2, g2, "absdiff", 1e-10));
        const auto ref = quadriga_lib::get_channels_from_rays(L2, rays, qdt_flags({{"oxygen", oxygen}, {"all", links != "serving"}}), {}, n2, {}, 0.5, &idx);
        CHECK(diff(c2, ref) == "");
        REQUIRE(idx.n_rows == 5);
        CHECK(qd_layout_same_int(chan_ind, idx));
    }
}

TEST_CASE("get_channels_tr38901 - nolinkgain, the output rays and the uplink")
{
    auto call = [](bool pathloss, bool uplink)
    {
        return quadriga_lib::get_channels_tr38901({bs()}, {ut()}, "UMa", {3.5e9}, 1, 9, {}, {0.0}, {}, {}, {}, {}, {0.002, 1e-3}, "", qdt_flags({{"rays", true}, {"nolinkgain", !pathloss}, {"uplink", uplink}, {"wrap", true}}));
    };
    const auto dn = call(true, false), off = call(false, false), up = call(true, true);
    REQUIRE(dn.size() == 3);
    REQUIRE(off.size() == 3);
    REQUIRE(up.size() == 3);
    for (size_t c = 0; c < dn.size(); ++c)
    {
        const arma::vec g = qd_layout_par<arma::vec>(dn[c], "link_gain_dB");
        CHECK(arma::all(qd_layout_par<arma::vec>(off[c], "link_gain_dB") == 0.0));
        CHECK(arma::approx_equal(up[c].tx_pos, dn[c].rx_pos, "absdiff", 0.0));
        CHECK(arma::approx_equal(up[c].rx_pos, dn[c].tx_pos, "absdiff", 0.0));
        CHECK(arma::approx_equal(up[c].tx_orientation, dn[c].rx_orientation, "absdiff", 0.0));
        CHECK(arma::approx_equal(up[c].rx_orientation, dn[c].tx_orientation, "absdiff", 0.0));
        const size_t u = dn[c].name.find('_');
        CHECK(up[c].name == dn[c].name.substr(u + 1) + "_" + dn[c].name.substr(0, u));
        CHECK(arma::all(qd_layout_par<arma::vec>(up[c], "limit") == arma::flipud(qd_layout_par<arma::vec>(dn[c], "limit"))));
        REQUIRE(up[c].n_snap() == 3);
        for (size_t s = 0; s < 3; ++s)
        {
            CHECK(same(arma::cx_cube(off[c].coeff[s] * std::pow(10.0, g[s] / 20.0)), dn[c].coeff[s], 1e-12));
            REQUIRE(up[c].coeff[s].n_slices == dn[c].coeff[s].n_slices);
            for (arma::uword p = 0; p < dn[c].coeff[s].n_slices; ++p)
            {
                CHECK(arma::approx_equal(up[c].coeff[s].slice(p), dn[c].coeff[s].slice(p).st(), "absdiff", 0.0));
                CHECK(arma::approx_equal(up[c].delay[s].slice(p), dn[c].delay[s].slice(p).t(), "absdiff", 0.0));
            }
            const arma::mat &A = dn[c].path_angles[s], &B = up[c].path_angles[s];
            CHECK(arma::approx_equal(B.cols(0, 1), A.cols(2, 3), "absdiff", 0.0));
            CHECK(arma::approx_equal(B.cols(2, 3), A.cols(0, 1), "absdiff", 0.0));
            // The Jones matrix of the reverse direction is the transpose: (H rx, V tx) and (V rx, H tx) exchange
            const arma::mat &P = dn[c].polmat[s], &Q = up[c].polmat[s];
            CHECK(arma::approx_equal(Q.rows(0, 1), P.rows(0, 1), "absdiff", 0.0));
            CHECK(arma::approx_equal(Q.rows(2, 3), P.rows(4, 5), "absdiff", 0.0));
            CHECK(arma::approx_equal(Q.rows(4, 5), P.rows(2, 3), "absdiff", 0.0));
            CHECK(arma::approx_equal(Q.rows(6, 7), P.rows(6, 7), "absdiff", 0.0));
        }
    }
}

TEST_CASE("get_channels_tr38901 - oxygen in the attachment and the channels, off by default")
{
    // UMa, 7 sites of one sector, one UT per cell; large scale at {60, 65} GHz (15 and 3.9 dB/km, so that an attachment at
    // another frequency shows), RSRP at 60 GHz. Reference: the manual path with the same flag in attach_terminals (first
    // frequency) and get_channels_from_rays. With this seed, the loss changes the serving sector of at least one UT for
    // each rule; the best sector of a UT always leads the second by more than 0.9 dB. The case needs about 2 s: the
    // serving sector can change only between several sites, and each call draws the full ray sets (49 links with RSRP)
    for (const std::string rule : {"large_scale", "rsrp"})
    {
        const arma::vec fc = rule == "rsrp" ? arma::vec{60.0e9} : arma::vec{60.0e9, 65.0e9};
        quadriga_lib::layout L = quadriga_lib::generate_layout("UMa", 1, fc, {}, {1.0, NAN, 1.0}, {}, {}, {}, {}, {}, {}, {}, {}, {}, 27);
        quadriga_lib::set_antenna(L, bs(), {});
        quadriga_lib::set_antenna(L, ut(), "rx");
        quadriga_lib::init_link_states(L, fc.n_elem > 1 ? "38.901_MF" : "38.901");
        const auto rays = quadriga_lib::generate_rays(L);
        auto manual = [&](bool oxygen, bool pathloss, const arma::uvec &node, arma::umat *idx = nullptr)
        {
            return quadriga_lib::get_channels_from_rays(L, rays, qdt_flags({{"oxygen", oxygen}, {"nolinkgain", !pathloss}}), {}, node, {}, 0.5, idx);
        };
        auto call = [&](bool pathloss, bool oxygen, arma::mat *gain, quadriga_lib::layout *Lo, arma::umat *idx)
        {
            return quadriga_lib::get_channels_tr38901({bs()}, {ut()}, "UMa", fc, 1, 27, {}, {1.0, NAN, 1.0}, {}, {}, {}, {}, {}, "", qdt_flags({{"rsrp", rule == "rsrp"}, {"nolinkgain", !pathloss}, {"oxygen", oxygen}, {"wrap", true}}), NAN, {}, {}, {}, {}, {}, gain, Lo, idx);
        };
        arma::uvec node[2];
        arma::mat gain[2];
        std::vector<quadriga_lib::channel<double>> ref[2];
        for (int on = 0; on < 2; ++on)
        {
            arma::uvec site;
            arma::mat g;
            arma::umat idx, idx_ref;
            quadriga_lib::layout M = L, Lo;
            node[on] = quadriga_lib::attach_terminals(L, qdt_flags({{"rsrp", rule == "rsrp"}, {"oxygen", on == 1}}), {}, rays, &site, &gain[on]);
            M.pairing = arma::join_cols(site.t(), arma::regspace<arma::urowvec>(0, site.n_elem - 1));
            ref[on] = manual(on == 1, true, node[on], &idx_ref);
            REQUIRE(ref[on].size() == 7 * fc.n_elem);
            CHECK(diff(call(true, on == 1, &g, &Lo, &idx), ref[on]) == "");
            CHECK(arma::abs(g - gain[on]).max() < 1e-10);
            CHECK(qd_layout_diff(Lo, M) == ""); // also the pairing
            CHECK(qd_layout_same_int(idx, idx_ref));
        }
        CHECK(arma::any(node[0] != node[1]));
        CHECK((gain[0] - gain[1]).min() > 0.0);
        CHECK(diff(quadriga_lib::get_channels_tr38901({bs()}, {ut()}, "UMa", fc, 1, 27, {}, {1.0, NAN, 1.0}, {}, {}, {}, {}, {}, "", qdt_flags({{"rsrp", rule == "rsrp"}, {"wrap", true}})), ref[0]) == ""); // no oxygen by default

        // Without the link gain, the loss stays in gain_dB and in the channels
        arma::mat g;
        const auto ch = call(false, true, &g, nullptr, nullptr);
        CHECK(diff(ch, manual(true, false, node[1])) == "");
        CHECK(diff(ch, manual(false, false, node[1])) != "");
        CHECK(arma::abs(g - gain[1]).max() < 1e-10);
    }
}

TEST_CASE("get_channels_tr38901 - oxygen attenuates each path at the frequency of the channel")
{
    // Oracle: TR 38.901 eq. (7.6-1) over the length of each path, 15 dB/km at 60 GHz and 3.9 dB/km at 65 GHz, and
    // 15 dB/km over the LOS distance for gain_dB; one site with 3 sectors, 3 UTs, so that "site" and "all" give the same
    // links in both calls; "site" as uplink with 3 snapshots
    for (bool site : {false, true})
    {
        arma::mat gain[2];
        quadriga_lib::layout Lo;
        std::vector<quadriga_lib::channel<double>> ch[2];
        for (int on = 0; on < 2; ++on)
            ch[on] = quadriga_lib::get_channels_tr38901({bs()}, {ut()}, "UMa", {60.0e9, 65.0e9}, 1, 27, {}, {0.0}, {}, {}, {}, {}, site ? arma::vec{0.002, 1e-3} : arma::vec(), "", qdt_flags({{"site", site}, {"all", !site}, {"rays", true}, {"uplink", site}, {"oxygen", on == 1}, {"wrap", true}}), NAN, {}, {}, {}, {}, {}, &gain[on], &Lo);
        const arma::mat img = qd_layout_images(Lo.wrap);
        REQUIRE(Lo.links.n_link() == 3);
        for (arma::uword l = 0; l < 3; ++l)
        {
            const arma::uword t = Lo.links.i_rx[l];
            const double dx = Lo.rx.pos(0, t) - Lo.tx.pos(0, 0) - img(0, Lo.links.image[l]);
            const double dy = Lo.rx.pos(1, t) - Lo.tx.pos(1, 0) - img(1, Lo.links.image[l]), dz = Lo.rx.pos(2, t) - Lo.tx.pos(2, 0);
            for (arma::uword i = 0; i < 3; ++i)
                CHECK(std::abs(gain[0](t, i) - gain[1](t, i) - 0.015 * std::sqrt(dx * dx + dy * dy + dz * dz)) < 1e-10);
        }
        REQUIRE(ch[0].size() == 18);
        REQUIRE(ch[1].size() == 18);
        for (size_t c = 0; c < 18; ++c)
        {
            const double alpha = c < 9 ? 15.0 : 3.9;
            REQUIRE(ch[1][c].name == ch[0][c].name);
            REQUIRE(ch[1][c].n_snap() == (site ? 3u : 1u));
            for (arma::uword s = 0; s < ch[1][c].n_snap(); ++s)
            {
                const arma::vec &g0 = ch[0][c].path_gain[s], &g1 = ch[1][c].path_gain[s], &len = ch[1][c].path_length[s];
                REQUIRE(g1.n_elem == g0.n_elem);
                bool same_loss = true;
                for (arma::uword p = 0; p < g0.n_elem; ++p)
                    same_loss = same_loss && std::abs(g1[p] - g0[p] * std::pow(10.0, -alpha * len[p] / 1e4)) <= 1e-12 * g0[p];
                CHECK(same_loss);
            }
        }
    }
}

TEST_CASE("get_channels_tr38901 - config_dirs comes before the shipped scenario files")
{
    const std::string name = "3GPP_38.901_v19_UMa_NLOS.conf";
    std::ifstream in("data/config/" + name, std::ios::binary);
    const std::string text(std::istreambuf_iterator<char>(in), (std::istreambuf_iterator<char>()));
    std::string no_short; // The copy without its ShortName lines
    for (size_t p = 0, q; p < text.size(); p = q + 1)
    {
        q = text.find('\n', p);
        if (q == std::string::npos)
            q = text.size();
        if (text.compare(p, 9, "ShortName") != 0)
            no_short += text.substr(p, q - p) + "\n";
    }

    // The conf of the link is read from 'config_dirs' if a file there has its name: the short name (as conf_file_read
    // finds it), or the full name of the shipped file, with or without the ShortName line
    const std::vector<std::pair<std::string, std::string>> cases = {{name, text}, {name, no_short}, {"UMa_NLOS.conf", no_short}};
    for (size_t k = 0; k < cases.size(); ++k)
    {
        qd_layout_files F("get_channels_tr38901_conf_" + std::to_string(k));
        F.write(cases[k].first, cases[k].second);
        quadriga_lib::layout Lo;
        quadriga_lib::get_channels_tr38901({bs()}, {ut()}, "UMa", {3.5e9}, 1, 7, {}, {0.0}, {}, {}, {}, {0.0}, {}, "", {"nlos", "wrap"}, NAN, {}, {}, {}, {}, {F.dir}, nullptr, &Lo);
        bool found = false;
        for (const std::string &fn : Lo.links.conf_files)
            found = found || (fn.find(F.dir) != std::string::npos && fn.find(cases[k].first) != std::string::npos);
        CHECK(found);
    }

    // Without 'config_dirs', the shipped file
    quadriga_lib::layout Lo;
    quadriga_lib::get_channels_tr38901({bs()}, {ut()}, "UMa", {3.5e9}, 1, 7, {}, {0.0}, {}, {}, {}, {0.0}, {}, "", {"nlos", "wrap"}, NAN, {}, {}, {}, {}, {}, nullptr, &Lo);
    bool shipped = false;
    for (const std::string &fn : Lo.links.conf_files)
    {
        const std::string g = std::filesystem::path(fn).generic_string(); // '/' as separator on all platforms
        shipped = shipped || g.find("data/config/" + name) != std::string::npos || g.find("config/" + name) != std::string::npos;
    }
    CHECK(shipped);
}

// scenpar: overrides at all BS nodes give the channels of a conf file with the same values; the layout keeps them
TEST_CASE("get_channels_tr38901 - scenpar overrides the scenario parameters of all BS nodes")
{
    const arma::mat P = {{100.0, 300.0, 1751.0, 5000.0}, {0.0, 0.0, 0.0, 0.0}, {1.5, 1.5, 1.5, 1.5}};
    auto run = [&](const std::unordered_map<std::string, double> &sp, const std::vector<std::string> &dirs, quadriga_lib::layout *Lo = nullptr,
                   arma::umat *ci = nullptr)
    {
        return quadriga_lib::get_channels_tr38901({bs()}, {ut()}, "UMa", {3.5e9}, 0, 1, {}, {0.0}, {}, {}, {}, {0.0}, {}, "", {"los", "rays"}, NAN, {}, P, {}, sp, dirs, nullptr, Lo, ci);
    };

    // The LOS path and its ground reflection; NumClusters alone lowers NumClusters_min of UMa_LOS (11) to 1
    const std::unordered_map<std::string, double> sp = {{"GR_enabled", 1.0}, {"NumClusters", 1.0}, {"SF_sigma", 0.0}};
    quadriga_lib::layout Lo;
    arma::umat ci;
    const auto ch = run(sp, {}, &Lo, &ci);
    REQUIRE(ch.size() == 4);
    for (const auto &c : ch)
        CHECK(c.coeff[0].n_slices == 2);

    // The same values in a copy of the conf file
    qd_layout_files F("get_channels_tr38901_scenpar");
    std::string pl_model;
    std::unordered_map<std::string, std::vector<double>> plpar;
    std::vector<std::string> pl_order, short_names;
    auto conf = quadriga_lib::conf_file_read("UMa_LOS", {}, {}, &pl_model, &plpar, nullptr, nullptr, nullptr, &pl_order, &short_names);
    for (const auto &kv : sp)
        conf[kv.first] = kv.second;
    conf["NumClusters_min"] = 1.0;
    quadriga_lib::conf_file_write(F.path("3GPP_38.901_v19_UMa_LOS.conf"), conf, {}, pl_model, plpar, pl_order, short_names);
    CHECK(diff(ch, run({}, {F.dir}), 1e-10) == "");

    // The layout holds the overrides and gives the same channels
    REQUIRE(Lo.tx.scenpar_override.size() == sp.size());
    for (const auto &kv : sp)
        CHECK(arma::all(Lo.tx.scenpar_override.at(kv.first) == kv.second));
    CHECK(diff(ch, serving(Lo, ci.row(0).t(), {}, "rays"), 1e-10) == "");

    // Without the ground reflection, the LOS path only
    for (const auto &c : run({{"NumClusters", 1.0}}, {}))
        CHECK(c.coeff[0].n_slices == 1);

    // A NumClusters_min given with NumClusters is used as given
    CHECK(qd_layout_throws([&] { run({{"NumClusters", 1.0}, {"NumClusters_min", 5.0}}, {}); }) ==
          "Site 'BS1': Value of 'NumClusters_min' must not exceed 'NumClusters'.");

    // Per site: a NumClusters_min set at one site applies there only; NaN at the others lets them go below the conf value
    quadriga_lib::layout G = quadriga_lib::generate_layout("UMa", 1, {3.5e9}, {}, {1.0}, {}, {}, {}, {}, {}, {}, {}, {}, {{"NumClusters", 1.0}}, 1);
    auto set_min = [&](double v)
    {
        arma::vec m(G.tx.n_node(), arma::fill::value(arma::datum::nan));
        for (arma::uword i = 0; i < G.tx.n_node(); ++i)
            if (G.tx.name[i] == "BS2")
                m[i] = v;
        G.tx.scenpar_override["NumClusters_min"] = m;
    };
    auto layout_throws = [&]
    { return qd_layout_throws([&] { quadriga_lib::get_channels_layout(G, {}, {}, {}, 0.5, "", 1); }); };
    set_min(5.0);
    CHECK(layout_throws() == "Site 'BS2': Value of 'NumClusters_min' must not exceed 'NumClusters'.");
    set_min(1.0);
    CHECK(layout_throws() == "");

    // A negative LOS_state_lambda throws when the link states are drawn
    G.tx.scenpar_override["LOS_state_lambda"] = arma::vec(G.tx.n_node(), arma::fill::value(-5.0));
    const std::string e = layout_throws();
    CHECK(e.rfind("Site 'BS", 0) == 0);
    CHECK(e.find("Value of 'LOS_state_lambda' must be finite and >= 0.") != std::string::npos);
}

TEST_CASE("get_channels_tr38901 - several frequencies use the method 38.901_MF")
{
    quadriga_lib::layout Lo;
    arma::umat chan_ind;
    const auto ch = quadriga_lib::get_channels_tr38901({bs()}, {ut()}, "UMa", {3.5e9, 28.0e9}, 1, 13, {}, {0.0}, {}, {}, {}, {}, {}, "", "wrap", NAN, {}, {}, {}, {}, {}, nullptr, &Lo, &chan_ind);
    CHECK(Lo.links.method == "38.901_MF");
    REQUIRE(ch.size() == 6);
    for (arma::uword c = 0; c < 6; ++c)
    {
        CHECK(chan_ind(1, c) == c % 3);
        CHECK(chan_ind(2, c) == c / 3);
        CHECK(ch[c].center_freq[0] == (c < 3 ? 3.5e9 : 28.0e9));
    }
}

TEST_CASE("get_channels_tr38901 - one UT array per frequency gives the grip loss of each band")
{
    // A handheld UT with one location (label 4) and the grip "head and one hand": TR 38.901 Table 7.6.14.2-2 gives 7.8 dB
    // in the band 1 to 8.4 GHz and 3.3 dB in 14.5 to 15.5 GHz. The same UT without the grip, one array for both bands,
    // is the reference: the channels of each band lose the loss of their band, gain_dB (first frequency) that of 7 GHz
    auto ut_grip = [](double fc, arma::uword grip)
    { return quadriga_lib::generate_antenna<double>("3GPP-UT", 30.0, fc, {}, {}, {}, {}, {}, {}, {}, {4}, grip); };
    const auto u0 = ut_grip(7.0e9, 0);
    REQUIRE(arma::approx_equal(u0.e_theta, ut_grip(15.0e9, 0).e_theta, "absdiff", 1e-14)); // without grip, the same at both bands
    const arma::vec fc = {7.0e9, 15.0e9}, loss_dB = {7.8, 3.3};
    arma::mat g0, g1;
    const auto c0 = quadriga_lib::get_channels_tr38901({bs()}, {u0}, "UMi", fc, 1, 17, {}, {0.0}, {}, {}, {}, {}, {}, "", "wrap", NAN, {}, {}, {}, {}, {}, &g0);
    const auto c1 = quadriga_lib::get_channels_tr38901({bs()}, {ut_grip(7.0e9, 3), ut_grip(15.0e9, 3)}, "UMi", fc, 1, 17, {}, {0.0}, {}, {}, {}, {}, {}, "", "wrap", NAN, {}, {}, {}, {}, {}, &g1);
    // One grip array is used unchanged at both bands: the loss of its own band (7 GHz) at all channels
    const auto c2 = quadriga_lib::get_channels_tr38901({bs()}, {ut_grip(7.0e9, 3)}, "UMi", fc, 1, 17, {}, {0.0});
    REQUIRE(c0.size() == 6);
    REQUIRE(c1.size() == 6);
    REQUIRE(c2.size() == 6);
    auto power = [](const quadriga_lib::channel<double> &c) { return arma::accu(arma::square(arma::abs(c.coeff[0]))); };
    for (size_t c = 0; c < 6; ++c)
    {
        CHECK(c1[c].name == c0[c].name);
        CHECK(std::abs(10.0 * std::log10(power(c1[c]) / power(c0[c])) + loss_dB[c / 3]) < 1e-9);
        CHECK(std::abs(10.0 * std::log10(power(c2[c]) / power(c0[c])) + loss_dB[0]) < 1e-9);
    }
    REQUIRE(arma::size(g1) == arma::size(g0));
    CHECK(arma::approx_equal(g1, g0 - loss_dB[0], "absdiff", 1e-9));
}

TEST_CASE("get_channels_tr38901 - one array, or the same array per frequency, give the same channels")
{
    arma::mat g0, g1;
    const auto c0 = quadriga_lib::get_channels_tr38901({bs()}, {ut()}, "UMa", {3.5e9, 28.0e9}, 1, 13, {}, {0.0}, {}, {}, {}, {}, {}, "", "wrap", NAN, {}, {}, {}, {}, {}, &g0);
    const auto c1 = quadriga_lib::get_channels_tr38901({bs(), bs()}, {ut(), ut()}, "UMa", {3.5e9, 28.0e9}, 1, 13, {}, {0.0}, {}, {}, {}, {}, {}, "", "wrap", NAN, {}, {}, {}, {}, {}, &g1);
    REQUIRE(c0.size() == 6);
    CHECK(diff(c1, c0) == "");
    CHECK(arma::approx_equal(g1, g0, "absdiff", 1e-12));
}

TEST_CASE("get_channels_tr38901 - the BS port of the attachment comes from the array of the first frequency")
{
    // 'off' has beam 0 disabled (port 0 with zero weights), 'on' has both beams: the attachment at the first frequency
    // uses port 1 of 'off' or port 0 of 'on', so gain_dB follows the array of the first frequency alone
    const auto on = quadriga_lib::generate_antenna<double>("3gpp", 10.0, 3.5e9, {}, {4, 1}, {}, {}, {1, 1}, {{-6.0, 0.0}, {6.0, 0.0}});
    const auto off = quadriga_lib::generate_antenna<double>("3gpp", 10.0, 3.5e9, {}, {4, 1}, {}, {}, {1, 1}, {{arma::datum::nan, 0.0}, {6.0, 0.0}});
    auto gain = [](const std::vector<quadriga_lib::arrayant<double>> &a)
    {
        arma::mat g;
        quadriga_lib::get_channels_tr38901(a, {ut()}, "UMa", {3.5e9, 28.0e9}, 1, 7, {}, {0.0}, {}, {}, {}, {}, {}, "", "wrap", NAN, {}, {}, {}, {}, {}, &g);
        return g;
    };
    const arma::mat g_off = gain({off}), g_on = gain({on});
    REQUIRE(g_off.n_elem == 9);
    CHECK(arma::abs(g_off - g_on).max() > 1.0); // the two ports differ
    CHECK(arma::approx_equal(gain({off, on}), g_off, "absdiff", 1e-9));
    CHECK(arma::approx_equal(gain({on, off}), g_on, "absdiff", 1e-9));
    auto none = off;
    none.port_weights.zeros();
    CHECK(qd_layout_throws([&] { gain({none, on}); }) == "Input 'i_port_freq' selects a Tx port with zero weights at all Tx nodes.");
    CHECK_NOTHROW(gain({on, none}));
}

TEST_CASE("get_channels_tr38901 - seeds repeat a call; indoor presets and preset names")
{
    auto call = [](arma::sword seed, quadriga_lib::layout *Lo)
    {
        return quadriga_lib::get_channels_tr38901({bs()}, {ut()}, "InH_Open", {3.5e9}, 1, seed, {}, {}, {}, {}, {}, {}, {}, "", "wrap", NAN, {}, {}, {}, {}, {}, nullptr, Lo);
    };
    quadriga_lib::layout L1, L2;
    const auto a = call(17, nullptr), b = call(17, nullptr);
    CHECK(a.size() == 12);
    CHECK(diff(a, b) == "");
    const auto c = call(-1, &L1), d = call(L1.seed, &L2); // The seed in layout_out repeats a call with seed -1
    CHECK(diff(c, d) == "");
    CHECK(qd_layout_diff(L1, L2) == "");
    CHECK(quadriga_lib::get_channels_tr38901({bs()}, {ut()}, "RMa", {3.5e9}, 1, 2, {}, {0.0}).size() == 3);
}

TEST_CASE("get_channels_tr38901 - the method, bandwidth and n_ray_max reach the links")
{
    // "" = "38.901" for one frequency and "38.901_MF" for several; the _LB methods with a bandwidth and a ray limit
    auto method_of = [](const std::string &method, const arma::vec &fc, double bw, arma::uword n_max)
    {
        quadriga_lib::layout Lo;
        const auto ch = quadriga_lib::get_channels_tr38901({bs()}, {ut()}, "UMi", fc, 1, 5, {}, {0.0}, {}, {}, {}, {}, {}, method, "wrap", NAN, {2e9, bw, (double)n_max}, {}, {}, {}, {}, nullptr, &Lo);
        CHECK(ch.size() == 3 * fc.n_elem);
        return Lo.links;
    };
    CHECK(method_of("", {3.5e9}, 0.0, 100).method == "38.901");
    CHECK(method_of("", {3.5e9, 28e9}, 0.0, 100).method == "38.901_MF");
    CHECK(method_of("38.901_MF", {3.5e9}, 0.0, 100).method == "38.901_MF");
    CHECK(method_of("quadriga", {3.5e9}, 0.0, 100).method == "quadriga");
    const quadriga_lib::layout_links K = method_of("38.901_LB", {3.5e9}, 2e9, 7);
    CHECK(K.method == "38.901_LB");
    CHECK(K.bandwidth == 2e9);
    CHECK(K.n_ray_max == 7);
}

TEST_CASE("get_channels_tr38901 - input validation")
{
    auto thr = [](const std::string &scenario, arma::uword n_ut, const arma::vec &grid, const arma::vec &indoor, const arma::vec &time_grid,
                  const std::string &los, const std::string &attach, double o2i)
    {
        return qd_layout_throws([&]
                                { quadriga_lib::get_channels_tr38901({bs()}, {ut()}, scenario, {3.5e9}, n_ut, 1, {}, grid, {}, {}, {}, indoor,
                                                                     time_grid, "", qdt_flags({{"rsrp", attach == "rsrp"}, {"wrap", true}, {"los", los == "los"}, {"nlos", los == "nlos"}}), o2i); });
    };
    const arma::vec g0 = {0.0};
    CHECK(thr("UMa", 1, g0, {}, {}, "auto", "large_scale", NAN) == "");
    CHECK(thr("UMa", 0, g0, {}, {}, "auto", "large_scale", NAN) == "Input 'n_ut' must be at least 1 when 'ut_pos' is empty.");
    CHECK(qd_layout_throws([&] { quadriga_lib::get_channels_tr38901({bs()}, {ut()}, "UMa", {3.5e9}, 1, 1, {}, g0, {}, {}, {}, {}, {}, "", {"wrap", "bogus"}); }) ==
          "Input 'flags' has the unknown flag 'bogus'; allowed: 'site', 'all', 'los', 'nlos', 'rays', 'rsrp', 'nolinkgain', 'uplink', 'oxygen', 'wrap', 'sns', 'nearfield', 'blockage', 'selfblock', 'grip', 'global'.");
    auto pos = [](const arma::mat &P)
    {
        return qd_layout_throws([&] { quadriga_lib::get_channels_tr38901({bs()}, {ut()}, "UMa", {3.5e9}, 0, 1, {}, {0.0}, {}, {}, {}, {}, {}, "", "wrap", NAN, {}, P); });
    };
    CHECK(pos(arma::mat{{10.0, 20.0}, {5.0, 5.0}}) == "Input 'ut_pos' must have 3 rows (x, y, z), but has 2.");
    CHECK(pos(arma::mat(arma::vec{NAN, 5.0, 1.5})) == "Input 'ut_pos' must have finite x and y, and a finite or NaN z.");
    CHECK(pos(arma::mat(arma::vec{10.0, 5.0, arma::datum::inf})) == "Input 'ut_pos' must have finite x and y, and a finite or NaN z.");
    CHECK(pos(arma::mat{{10.0, 5.0, 1.5}}) == ""); // [1, 3] is one UT
    CHECK(thr("UMa", 1, g0, {}, {0.1, 1e-3, 1.0}, "auto", "large_scale", NAN) ==
          "Input 'time_grid' must have at most 2 entries: [observation_time, update_interval].");
    const std::string tg = "Input 'time_grid' must hold a finite observation time >= 0 and a finite update interval > 0.";
    CHECK(thr("UMa", 1, g0, {}, {-1.0}, "auto", "large_scale", NAN) == tg);
    CHECK(thr("UMa", 1, g0, {}, {0.1, 0.0}, "auto", "large_scale", NAN) == tg);
    CHECK(thr("UMa", 1, g0, {}, {NAN}, "auto", "large_scale", NAN) == tg);
    CHECK(thr("UMa", 1, g0, {}, {1e9, 1e-6}, "auto", "large_scale", NAN) ==
          "Input 'time_grid' must give observation_time / update_interval below 2^32 - 1.");
    CHECK(thr("UMa", 1, g0, {}, {}, "los", "large_scale", NAN) == "");
    auto both = [](const quadriga_lib::flag_list &f)
    { return qd_layout_throws([&] { quadriga_lib::get_channels_tr38901({bs()}, {ut()}, "UMa", {3.5e9}, 1, 1, {}, {0.0}, {}, {}, {}, {}, {}, "", f); }); };
    CHECK(both({"los", "nlos"}) == "Input 'flags' cannot have both 'los' and 'nlos'.");
    CHECK(both({"all", "rays", "site"}) == "Input 'flags' cannot have both 'site' and 'all'.");
    CHECK(thr("UMa", 1, g0, {}, {}, "auto", "large_scale", -0.5) == "Input 'o2i_low' must be in [0, 1], or NaN.");
    const std::string fam = "Input 'scenario' must be 'UMa', 'UMi', 'RMa', 'SMa', 'InH_Open', 'InH_Mixed', 'InF_SL', 'InF_DL', 'InF_SH', "
                            "'InF_DH' or 'InF_HH'.";
    CHECK(thr("M.2412_DenseUrban", 1, {}, {}, {}, "auto", "large_scale", NAN) == fam);
    CHECK(thr("UMx", 1, g0, {}, {}, "auto", "large_scale", NAN) == fam);
    CHECK(thr("38.901_UMa", 1, g0, {}, {}, "auto", "large_scale", NAN) == fam); // the short names only
    CHECK(thr("InF_SL", 1, {}, {}, {}, "auto", "large_scale", 0.5) == "Input 'o2i_low' must be NaN for the indoor preset 'InF_SL'.");
    CHECK(thr("InF_HH", 1, {}, {}, {}, "nlos", "large_scale", NAN) == "Input 'flags' cannot have 'nlos' for 'InF_HH', which is always LOS.");
    // The tuples are checked by generate_layout
    CHECK(thr("InH_Open", 1, {}, {0.5}, {}, "auto", "large_scale", NAN).find("'indoor'") != std::string::npos);
    CHECK(qd_layout_throws([] { quadriga_lib::get_channels_tr38901({bs()}, {ut()}, "UMa", arma::vec()); }) == "Input 'center_freq' must not be empty.");
    CHECK(qd_layout_throws([] { quadriga_lib::get_channels_tr38901({bs()}, {quadriga_lib::arrayant<double>()}, "UMa"); }).rfind("Input 'ut_array': ", 0) == 0);
    // One array or one per frequency
    const arma::vec f2 = {3.5e9, 28.0e9};
    CHECK(qd_layout_throws([&] { quadriga_lib::get_channels_tr38901({bs(), bs(), bs()}, {ut()}, "UMa", f2, 1, 1, {}, {0.0}); }) ==
          "Input 'bs_array' must hold one array or one per frequency (2), but holds 3.");
    CHECK(qd_layout_throws([&] { quadriga_lib::get_channels_tr38901({bs()}, {}, "UMa", f2, 1, 1, {}, {0.0}); }) ==
          "Input 'ut_array' must hold one array or one per frequency (2), but holds 0.");
    CHECK(qd_layout_throws([&] { quadriga_lib::get_channels_tr38901({bs(), bs()}, {ut()}, "UMa", {3.5e9}, 1, 1, {}, {0.0}); }) ==
          "Input 'bs_array' must hold one array or one per frequency (1), but holds 2.");
    CHECK(qd_layout_throws([&] { quadriga_lib::get_channels_tr38901({bs()}, {ut(), quadriga_lib::arrayant<double>()}, "UMa", f2, 1, 1, {}, {0.0}); })
              .rfind("Entry 1: Input 'ut_array': ", 0) == 0);
}

// sns: passed to the link states; with a large panel at the BS the channels change, with a single element not
TEST_CASE("get_channels_tr38901 - sns: visibility regions at the BS arrays")
{
    const auto panel = quadriga_lib::generate_antenna<double>("3gpp", 10.0, 3.5e9, {}, {8, 8, 1, 1});
    const auto ut1 = quadriga_lib::generate_antenna<double>("omni", 10.0);
    quadriga_lib::layout lo;
    const auto c0 = quadriga_lib::get_channels_tr38901({panel}, {ut1}, "UMi", {3.5e9}, 3, 5, {}, {0});
    const auto c1 = quadriga_lib::get_channels_tr38901({panel}, {ut1}, "UMi", {3.5e9}, 3, 5, {}, {0}, {}, {}, {}, {}, {}, "", {"wrap", "sns"}, NAN, {}, {}, {}, {}, {}, nullptr, &lo);
    CHECK(lo.links.sns);
    REQUIRE(c0.size() == c1.size());
    double d = 0.0;
    for (size_t i = 0; i < c0.size(); ++i)
    {
        REQUIRE(c0[i].coeff[0].n_elem == c1[i].coeff[0].n_elem);
        d = std::max(d, arma::abs(c0[i].coeff[0] - c1[i].coeff[0]).max() / arma::abs(c0[i].coeff[0]).max());
    }
    CHECK(d > 1e-3);
    const auto s0 = quadriga_lib::get_channels_tr38901({ut1}, {ut1}, "UMi", {3.5e9}, 3, 5, {}, {0});
    const auto s1 = quadriga_lib::get_channels_tr38901({ut1}, {ut1}, "UMi", {3.5e9}, 3, 5, {}, {0}, {}, {}, {}, {}, {}, "", {"wrap", "sns"});
    REQUIRE(s0.size() == s1.size());
    double e = 0.0;
    for (size_t i = 0; i < s0.size(); ++i)
        e = std::max(e, arma::abs(s0[i].coeff[0] - s1[i].coeff[0]).max() / arma::abs(s0[i].coeff[0]).max());
    CHECK(e < 1e-12);
}

// nearfield: passed to the link states; with a large panel at the BS the channels change, with single elements not
// (the LOS and NLOS terms vanish for an element at the array centre)
TEST_CASE("get_channels_tr38901 - nearfield: curved wavefronts at the BS arrays")
{
    const auto panel = quadriga_lib::generate_antenna<double>("3gpp", 10.0, 7.0e9, {}, {24, 32, 1, 1});
    const auto ut1 = quadriga_lib::generate_antenna<double>("omni", 10.0);
    quadriga_lib::layout lo;
    const auto c0 = quadriga_lib::get_channels_tr38901({panel}, {ut1}, "UMi", {7.0e9}, 3, 5, {}, {0});
    const auto c1 = quadriga_lib::get_channels_tr38901({panel}, {ut1}, "UMi", {7.0e9}, 3, 5, {}, {0}, {}, {}, {}, {}, {}, "", {"wrap", "nearfield"}, NAN, {}, {}, {}, {}, {}, nullptr, &lo);
    CHECK(lo.links.nearfield);
    REQUIRE(c0.size() == c1.size());
    double d = 0.0;
    for (size_t i = 0; i < c0.size(); ++i)
    {
        REQUIRE(c0[i].coeff[0].n_elem == c1[i].coeff[0].n_elem);
        d = std::max(d, arma::abs(c0[i].coeff[0] - c1[i].coeff[0]).max() / arma::abs(c0[i].coeff[0]).max());
    }
    CHECK(d > 1e-3);
    const auto s0 = quadriga_lib::get_channels_tr38901({ut1}, {ut1}, "UMi", {7.0e9}, 3, 5, {}, {0});
    const auto s1 = quadriga_lib::get_channels_tr38901({ut1}, {ut1}, "UMi", {7.0e9}, 3, 5, {}, {0}, {}, {}, {}, {}, {}, "", {"wrap", "nearfield"});
    REQUIRE(s0.size() == s1.size());
    double e = 0.0;
    for (size_t i = 0; i < s0.size(); ++i)
        e = std::max(e, arma::abs(s0[i].coeff[0] - s1[i].coeff[0]).max() / arma::abs(s0[i].coeff[0]).max());
    CHECK(e < 1e-9);
    // Method "quadriga" (path model "drift") is refused before any ray is drawn
    CHECK(qd_layout_throws([&] { quadriga_lib::get_channels_tr38901({ut1}, {ut1}, "UMi", {7.0e9}, 1, 5, {}, {0}, {}, {}, {}, {}, {}, "quadriga", {"nearfield"}); }) ==
          "Flag 'nearfield' needs a TR method: method 'quadriga' uses the path model 'drift', which curves the wavefronts by its own scatterers.");
}

TEST_CASE("get_channels_tr38901 - global: n_ut UTs in total instead of per cell")
{
    // One site of 3 sectors: 4 UTs per cell gives 12 channels, with "global" 4
    auto call = [](const quadriga_lib::flag_list &f)
    {
        return quadriga_lib::get_channels_tr38901({bs()}, {ut()}, "UMa", {3.5e9}, 4, 5, {}, {0.0}, {}, {}, {}, {}, {}, "", f);
    };
    CHECK(call({}).size() == 12);
    CHECK(call("global").size() == 4);
}

TEST_CASE("get_channels_tr38901 - grips, blockers and self-blocking")
{
    const auto hh = quadriga_lib::generate_antenna<double>("3GPP-UT", 10.0, 7.0e9, {}, {}, {}, {}, {}, {}, {}, {1, 7, 3, 5});
    auto run = [&](const quadriga_lib::flag_list &f, arma::mat *g, quadriga_lib::layout *Lo, const arma::vec &ut_t = {}, double fc = 7.0e9,
                   const quadriga_lib::arrayant<double> *ua = nullptr)
    {
        return quadriga_lib::get_channels_tr38901({bs()}, {ua != nullptr ? *ua : hh}, "UMi", {fc}, 200, 9, {}, {0.0}, {}, {}, ut_t, {}, {}, "", f, NAN, {}, {}, {}, {}, {},
                                                  g, Lo);
    };
    arma::mat g0, g1;
    quadriga_lib::layout L0, L1;
    run(quadriga_lib::flag_list{"grip", "rsrp"}, &g0, &L0);
    run(quadriga_lib::flag_list{"grip", "blockage", "selfblock", "rsrp"}, &g1, &L1);
    CHECK(L0.links.blockage.is_empty());
    REQUIRE(L1.links.blockage.n_elem == 8);
    CHECK(L1.links.selfblock);

    // Grips with the shares of TR 38.901 Table 7.6.14.2-1 (600 UTs: bounds of 4 standard deviations), the array of each
    // grip with its name, and the tilt and bank of the grip
    const double p[4] = {0.1, 0.522, 0.261, 0.117}, tilt[4] = {45.0, 45.0, 0.0, 90.0}, bank[4] = {0.0, 0.0, 45.0, 0.0}, deg = arma::datum::pi / 180.0;
    const arma::uword n = L1.rx.n_node();
    REQUIRE(n == 600);
    arma::uvec count(4, arma::fill::zeros);
    for (arma::uword i = 0; i < n; ++i)
    {
        const std::string name = L1.antenna[L1.rx.i_antenna[i] - 1][0].name; // no grip: the array unchanged
        REQUIRE((name == "3gpp-ut" || name.compare(0, 12, "3gpp-ut-grip") == 0));
        const int gr = name == "3gpp-ut" ? 0 : name[12] - '0';
        CHECK((gr != 0 || arma::abs(L1.antenna[L1.rx.i_antenna[i] - 1][0].e_theta - hh.e_theta).max() == 0.0));
        ++count[(arma::uword)gr];
        CHECK(std::abs(L1.rx.orientation(1, i) - tilt[gr] * deg) < 1e-12);
        CHECK(std::abs(L1.rx.orientation(0, i) - bank[gr] * deg) < 1e-12);
        CHECK(L0.antenna[L0.rx.i_antenna[i] - 1][0].name == name); // the same grips with and without blockage
    }
    for (int gr = 0; gr < 4; ++gr)
        CHECK(std::abs((double)count[(arma::uword)gr] / (double)n - p[gr]) < 4.0 * std::sqrt(p[gr] * (1.0 - p[gr]) / (double)n));
    // The loss of an array element of one grip: dual hand at 7 GHz, label 1 (the first element): 11 dB
    const auto g2 = quadriga_lib::generate_antenna<double>("3GPP-UT", 10.0, 7.0e9, {}, {}, {}, {}, {}, {}, {}, {1, 7, 3, 5}, 2);
    for (arma::uword i = 0; i < n; ++i)
        if (L1.antenna[L1.rx.i_antenna[i] - 1][0].name == "3gpp-ut-grip2")
        {
            CHECK(arma::abs(L1.antenna[L1.rx.i_antenna[i] - 1][0].e_theta - g2.e_theta).max() < 1e-12);
            break;
        }

    // Blockage lowers the RSRP of most links (the same drop and rays)
    REQUIRE(arma::size(g0) == arma::size(g1));
    CHECK(arma::median(arma::vectorise(g1 - g0)) < -0.1);
    CHECK(arma::max(arma::vectorise(g1 - g0)) < 1e-9);

    // Errors
    auto msg = [&](const quadriga_lib::flag_list &f, const arma::vec &ut_t, double fc, const quadriga_lib::arrayant<double> *ua)
    { return qd_layout_throws([&] { run(f, nullptr, nullptr, ut_t, fc, ua); }); };
    const quadriga_lib::flag_list fg{"grip"};
    CHECK(msg(fg, {NAN, NAN, NAN, NAN, 90.0}, 7.0e9, nullptr) == "Flag 'grip' sets the bank and tilt of the UTs; 'ut' must not give them.");
    CHECK(msg(fg, {NAN, NAN, NAN, 10.0}, 7.0e9, nullptr) == "Flag 'grip' sets the bank and tilt of the UTs; 'ut' must not give them.");
    CHECK(msg(fg, {}, 7.0e9, &ut()) == "Flag 'grip': the UT array must be a handheld UT from generate_antenna('3GPP-UT') without a grip, but its name is 'xpol'.");
    CHECK(msg(fg, {}, 7.0e9, &g2) == "Flag 'grip': the UT array already has a grip ('3gpp-ut-grip2'); generate it without 'grip'.");
    CHECK(msg(fg, {}, 28.0e9, nullptr).rfind("Flag 'grip': Input 'grip' needs a band of TR 38.901 Table 7.6.14.2-2", 0) == 0);
    auto turned = hh;
    turned.element_pos.row(0) += 0.01;
    CHECK(msg(fg, {}, 7.0e9, &turned) == "Flag 'grip': the UT array has an element that is not at a location of the handheld UT (edited or turned array).");

    // InF has no values in the TR and uses those of InH
    quadriga_lib::layout Lf;
    CHECK_NOTHROW(quadriga_lib::get_channels_tr38901({bs()}, {ut()}, "InF_SL", {3.5e9}, 1, 2, {}, {}, {}, {}, {}, {}, {}, "", {"blockage", "selfblock", "rsrp"}, NAN, {}, {}, {}, {}, {},
                                                     nullptr, &Lf));
    CHECK(Lf.links.blockage.n_elem == 8);
}

TEST_CASE("get_channels_tr38901 - BS sites at given positions")
{
    // Two given sites with 3 sectors each: 6 BS nodes, channels to all of them, no wrap-around
    const arma::mat S = {{0.0, 400.0}, {0.0, 100.0}, {NAN, 30.0}};
    arma::mat gain;
    quadriga_lib::layout Lo;
    arma::umat chan_ind;
    const auto ch = quadriga_lib::get_channels_tr38901({bs()}, {ut()}, "UMa", {3.5e9}, 1, 3, {}, {}, {}, {}, {}, {}, {}, "", "all", NAN, {}, {}, S, {}, {}, &gain, &Lo, &chan_ind);
    REQUIRE(Lo.tx.n_node() == 6);
    CHECK(Lo.wrap.is_empty());
    CHECK(gain.n_cols == 6);
    CHECK(gain.n_rows == 6);
    CHECK(ch.size() == 36);
    CHECK(chan_ind.row(0).max() == 5);
    CHECK(Lo.tx.pos(2, 3) == 30.0);
    CHECK(ch[3].name.rfind("BS2:0_", 0) == 0);

    // The flag "wrap" throws: given sites have no wrap images
    CHECK(qd_layout_throws([&] { quadriga_lib::get_channels_tr38901({bs()}, {ut()}, "UMa", {3.5e9}, 1, 3, {}, {}, {}, {}, {}, {}, {}, "", "wrap", NAN, {}, {}, S); }) ==
          "Flag 'wrap' cannot be used with 'bs_pos': given sites have no wrap-around.");
}
