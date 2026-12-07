// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// drop_terminals: the UT drop into the cells of any Tx side, also with sites that have no cells of their own.
//
// Oracles: the cell of each UT by brute force (the nearest site over the sites and wrap images, then the sector wedge
// written out per site in the test); the areas of the cells by counting the points of a fine grid, for the shares of a
// drop in total; the rules of the scenario families typed from the TR tables (as in test_generate_layout). The layouts
// are hand-built with library calls, or Tx sides of generate_layout. Statistics use fixed seeds and bounds of five
// standard deviations of the sample size.

#include <catch2/catch_test_macros.hpp>

#include "qd_test_flags.hpp"
#include "qd_test_layout.hpp"
#include "quadriga_layout.hpp"

#include <cmath>
#include <string>
#include <unordered_map>
#include <vector>

namespace
{
const double D = arma::datum::pi / 180.0;
const double NaN = arma::datum::nan;
using opts = std::unordered_map<std::string, std::vector<double>>;

bool has(const std::string &text, const std::string &part) { return text.find(part) != std::string::npos; }

// Tx side: BS1 at (0, 0) with three sectors (30, 150, 270 deg), BS2 at (230, 40) with one, BS3 at (60, 210) with two
// (0 and 180 deg), BS4 at (-150, 120) with three (0, 120, 240 deg); heights differ
quadriga_lib::layout hand_built()
{
    quadriga_lib::layout L;
    auto &T = L.tx;
    T.name = {"BS1", "BS1", "BS1", "BS2", "BS3", "BS3", "BS4", "BS4", "BS4"};
    T.sector = {0, 1, 2, 0, 0, 1, 0, 1, 2};
    T.i_antenna.zeros(9);
    T.offset = arma::regspace<arma::uvec>(0, 8);
    const double x[] = {0.0, 230.0, 60.0, -150.0}, y[] = {0.0, 40.0, 210.0, 120.0}, z[] = {25.0, 12.0, 30.0, 8.0};
    const int site[] = {0, 0, 0, 1, 2, 2, 3, 3, 3};
    const double head[] = {30.0, 150.0, 270.0, 0.0, 0.0, 180.0, 0.0, 120.0, 240.0};
    T.pos.set_size(3, 9);
    T.orientation.zeros(3, 9);
    for (int i = 0; i < 9; ++i)
    {
        T.pos(0, i) = x[site[i]], T.pos(1, i) = y[site[i]], T.pos(2, i) = z[site[i]];
        T.orientation(2, i) = head[i] * D;
    }
    return L;
}

// Node of the cell of a point of the hand-built layout: nearest site; BS1 and BS4: the 120 deg wedge around the
// boresight; BS3: the half plane in front of each sector; BS2: all
long long hand_cell(const quadriga_lib::layout &L, double x, double y)
{
    const auto S = qd_layout_sites(L.tx);
    arma::uword s = 0, k = 0;
    qd_layout_nearest(S, qd_layout_images(L.wrap), x, y, s, k);
    if (k != 0)
        return -1;
    const double az = std::atan2(y - S.xy(1, s), x - S.xy(0, s));
    const double half = s == 2 ? 90.0 * D : 60.0 * D;
    for (arma::uword n : S.nodes[s])
        if (S.nodes[s].size() == 1 || std::abs(qd_layout_wrap(az - L.tx.orientation(2, n))) < half)
            return (long long)n;
    return -1;
}

std::vector<arma::uword> count(const quadriga_lib::layout &L)
{
    std::vector<arma::uword> c(L.tx.n_node() + 1, 0);
    for (arma::uword i = 0; i < L.rx.n_node(); ++i)
    {
        const long long n = hand_cell(L, L.rx.pos(0, i), L.rx.pos(1, i));
        ++c[n < 0 ? L.tx.n_node() : (arma::uword)n];
    }
    return c;
}

const arma::vec BOUNDS = {-300.0, 400.0, -200.0, 350.0};
} // namespace

TEST_CASE("drop_terminals - input validation")
{
    const auto L0 = hand_built();
    auto T = [&](quadriga_lib::layout L, arma::uword n_ut, const arma::vec &bounds, const arma::vec &ut = {}, const arma::vec &indoor = {},
                 const opts &o = {}, arma::sword seed = 1)
    {
        const std::string e = qd_layout_throws([&] { quadriga_lib::drop_terminals(L, n_ut, bounds, ut, indoor, o, "percell", seed); });
        return e;
    };
    CHECK(T(L0, 2, BOUNDS) == "");
    CHECK(qd_layout_throws([&] { auto L = L0; quadriga_lib::drop_terminals(L, 2, BOUNDS, {}, {}, {}, "nosuchflag", 1); }) ==
          "Input 'flags' has the unknown flag 'nosuchflag'; allowed: 'percell'.");

    SECTION("layout")
    {
        CHECK(has(T(quadriga_lib::layout(), 2, BOUNDS), "Tx"));
        auto M = L0; // The sectors of one site with different scenarios: layout::is_valid rejects it
        M.tx.scenario = {"UMa", "InF_SL", "UMa", "", "", "", "", "", ""};
        CHECK(has(T(M, 2, BOUNDS), "'layout'"));
        auto L = L0;
        L.tx.offset[1] = 5;
        CHECK(has(T(L, 2, BOUNDS), "'layout'"));
        L = L0;
        L.wrap = arma::mat{{100.0, 200.0}, {0.0, 0.0}}; // Dependent vectors
        CHECK(has(T(L, 2, {}), "'wrap'"));
    }
    SECTION("bounds")
    {
        CHECK(has(T(L0, 2, {}), "'bounds'"));
        CHECK(has(T(L0, 2, {0.0, 1.0, 0.0}), "'bounds'"));
        CHECK(has(T(L0, 2, {10.0, -10.0, 0.0, 100.0}), "'bounds'"));
        CHECK(has(T(L0, 2, {0.0, NaN, 0.0, 100.0}), "'bounds'"));
        auto L = L0;
        L.wrap = arma::mat(arma::vec{500.0, 0.0}); // One wrap vector still needs bounds
        CHECK(has(T(L, 2, {}), "'bounds'"));
        CHECK(T(L, 2, BOUNDS) == "");
        for (const arma::mat &w : {arma::mat(0, 1), arma::mat(0, 2)}) // An empty wrap of any shape is no wrap
        {
            L.wrap = w;
            CHECK(has(T(L, 2, {}), "'bounds'"));
            CHECK(T(L, 2, BOUNDS) == "");
        }
    }
    SECTION("arguments the scenarios do not use")
    {
        CHECK(has(T(L0, 2, BOUNDS, {}, {0.5}), "'indoor ratio'"));
        CHECK(has(T(L0, 2, BOUNDS, {}, {}, {{"p_residential", {0.5}}}), "'p_residential'"));
        CHECK(has(T(L0, 2, BOUNDS, {}, {}, {{"xyz", {0.5}}}), "unknown"));
        CHECK(has(T(L0, 2, BOUNDS, {1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}), "'ut'"));
        CHECK(has(T(L0, 2, BOUNDS, {NaN, -1.0}), "'min distance'"));
    }
    SECTION("sectors of a site with the same heading")
    {
        auto L = L0;
        L.tx.orientation(2, 1) = L.tx.orientation(2, 0) + 1.0e-9;
        for (bool per_cell : {true, false})
        {
            const std::string e = qd_layout_throws([&] { quadriga_lib::drop_terminals(L, 2, BOUNDS, {}, {}, {}, qdt_flags({{"percell", per_cell}}), 1); });
            CHECK(has(e, "'BS1'"));
            CHECK(has(e, "same heading"));
        }
    }
    SECTION("sizes")
    {
        CHECK(has(T(L0, 2000000, BOUNDS), "'n_ut'"));                // 9 cells: 1.8e7 UTs
        CHECK(has(T(L0, 2049638230412172402ULL, BOUNDS), "'n_ut'")); // 9 x n_ut wraps around in 64 bits
    }
    SECTION("no room")
    {
        // The minimum distance excludes the whole drop area
        CHECK(has(T(L0, 2, {-10.0, 10.0, -10.0, 10.0}, {NaN, 100.0}), "room"));
    }
    SECTION("seed")
    {
        CHECK(has(T(L0, 2, BOUNDS, {}, {}, {}, -2), "'seed'"));
    }
    SECTION("a failed call leaves the layout unchanged")
    {
        auto L = quadriga_lib::generate_layout("38.901_UMi", 1, {}, {}, {1.0}, {}, {}, {}, {}, {}, {}, "percell", 3);
        const auto L1 = L;
        CHECK(has(qd_layout_throws([&] { quadriga_lib::drop_terminals(L, 2, {}, {}, {}, {{"p_residential", {0.5}}}); }), "'p_residential'"));
        CHECK(qd_layout_diff(L, L1) == "");
    }
}

TEST_CASE("drop_terminals - Voronoi cells and sector wedges")
{
    auto L = hand_built();
    quadriga_lib::drop_terminals(L, 6, BOUNDS, {}, {}, {}, "percell", 5);
    REQUIRE(L.rx.n_node() == 54);
    auto c = count(L);
    CHECK(c.back() == 0);
    c.pop_back();
    CHECK(std::all_of(c.begin(), c.end(), [](arma::uword v) { return v == 6; }));
    bool in = true;
    for (arma::uword i = 0; i < 54; ++i)
        in = in && L.rx.pos(0, i) >= BOUNDS[0] && L.rx.pos(0, i) <= BOUNDS[1] && L.rx.pos(1, i) >= BOUNDS[2] && L.rx.pos(1, i) <= BOUNDS[3];
    CHECK(in);
    // No scenario: UT height 1.5 m, no speed, no minimum distance, no O2I state
    CHECK(arma::all(L.rx.pos.row(2) == 1.5));
    CHECK(arma::all(L.rx.speed == 0.0));
    CHECK(L.rx.indoor.n_elem == 0);
    CHECK(L.is_valid() == "");
}

TEST_CASE("drop_terminals - uniform over the union of the cells")
{
    // Shares of the sites in a drop of 3000 UTs in total against the areas of their Voronoi cells in the bounds, and of the
    // part of one cell near its site (uniform within the cell), from a 1 m grid; bound: five standard deviations of the
    // binomial count
    auto L = hand_built();
    const arma::uword n = 3000;
    quadriga_lib::drop_terminals(L, n, BOUNDS, {}, {}, {}, {}, 8);
    REQUIRE(L.rx.n_node() == n);
    const auto S = qd_layout_sites(L.tx);
    const arma::mat I = qd_layout_images(L.wrap);
    // Index 4: the part of the cell of BS2 within 60 m of it, for the uniformity within a cell
    std::vector<double> area(5, 0.0), got(5, 0.0);
    arma::uword s = 0, k = 0;
    for (double x = BOUNDS[0] + 0.5; x < BOUNDS[1]; x += 1.0)
        for (double y = BOUNDS[2] + 0.5; y < BOUNDS[3]; y += 1.0)
        {
            const double dist = qd_layout_nearest(S, I, x, y, s, k);
            area[s] += 1.0;
            area[4] += s == 1 && dist < 60.0 ? 1.0 : 0.0;
        }
    for (arma::uword i = 0; i < n; ++i)
    {
        const double dist = qd_layout_nearest(S, I, L.rx.pos(0, i), L.rx.pos(1, i), s, k);
        got[s] += 1.0;
        got[4] += s == 1 && dist < 60.0 ? 1.0 : 0.0;
    }
    const double total = (BOUNDS[1] - BOUNDS[0]) * (BOUNDS[3] - BOUNDS[2]);
    for (int j = 0; j < 5; ++j)
    {
        const double p = area[(size_t)j] / total;
        CHECK(std::abs(got[(size_t)j] / (double)n - p) < 5.0 * std::sqrt(p * (1.0 - p) / (double)n));
    }
}

TEST_CASE("drop_terminals - wrap vectors bound the drop")
{
    // The Tx side of a hexagonal layout with one ring (7 sites, 21 sectors): without bounds the wrapped cluster is the
    // drop area, every UT is nearest to image 0 of its site, 4 UTs per sector
    auto L = quadriga_lib::generate_layout("38.901_UMi", 0, {}, {}, {1.0}, {}, {}, {}, {}, {}, {}, "percell", 2);
    quadriga_lib::drop_terminals(L, 4, {}, {}, {}, {}, "percell", 3);
    REQUIRE(L.rx.n_node() == 84);
    const auto S = qd_layout_sites(L.tx);
    const arma::mat I = qd_layout_images(L.wrap);
    std::vector<arma::uword> c(21, 0);
    bool image0 = true;
    for (arma::uword i = 0; i < 84; ++i)
    {
        arma::uword s = 0, k = 0;
        qd_layout_nearest(S, I, L.rx.pos(0, i), L.rx.pos(1, i), s, k);
        image0 = image0 && k == 0;
        const double az = std::atan2(L.rx.pos(1, i) - S.xy(1, s), L.rx.pos(0, i) - S.xy(0, s));
        for (arma::uword n : S.nodes[s])
            if (std::abs(qd_layout_wrap(az - L.tx.orientation(2, n))) < 60.0 * D)
                ++c[n];
    }
    CHECK(image0);
    CHECK(std::all_of(c.begin(), c.end(), [](arma::uword v) { return v == 4; }));

    // With bounds as well: the part of the cluster in the bounds
    const arma::vec b = {-150.0, 50.0, -100.0, 120.0};
    quadriga_lib::drop_terminals(L, 100, b, {}, {}, {}, {}, 3);
    REQUIRE(L.rx.n_node() == 100);
    bool in = true;
    for (arma::uword i = 0; i < 100; ++i)
        in = in && L.rx.pos(0, i) >= b[0] && L.rx.pos(0, i) <= b[1] && L.rx.pos(1, i) >= b[2] && L.rx.pos(1, i) <= b[3];
    CHECK(in);
}

TEST_CASE("drop_terminals - the Rx side is replaced")
{
    auto L = quadriga_lib::generate_layout("38.901_UMa", 2, {}, {}, {1.0}, {}, {}, {}, {}, {}, {}, "percell", 21);
    L.pairing = arma::umat{{0, 1}, {0, 1}};
    auto &K = L.links; // One valid link
    K.i_tx = {0}, K.i_rx = {0}, K.i_segment = {0}, K.image = {0}, K.i_conf = {0}, K.los = {1}, K.floor_id = {0};
    K.indoor = {0}, K.d2d_in = {0.0}, K.gbsm_seed = {5}, K.conf_names = {"UMa_LOS"};
    REQUIRE(L.is_valid() == "");
    const auto tx = L.tx;
    auto M = L;
    quadriga_lib::drop_terminals(L, 1, {}, {}, {}, {}, "percell", -1); // Seed -1: the layout seed
    CHECK(L.rx.n_node() == 21);
    CHECK(L.rx.name[20] == "UT21");
    CHECK(L.pairing.n_elem == 0);
    CHECK(L.links.empty());
    CHECK(L.seed == 21);
    CHECK(qd_layout_diff_nodes(L.tx, tx) == "");
    quadriga_lib::drop_terminals(M, 1, {}, {}, {}, {}, "percell", 21);
    CHECK(qd_layout_diff(L, M) == "");
    quadriga_lib::drop_terminals(M, 1, {}, {}, {}, {}, "percell", 22);
    CHECK(!arma::approx_equal(L.rx.pos, M.rx.pos, "absdiff", 1.0));

    // No layout seed and seed -1: the system random device; the layout seed stays unset
    L.seed = -1;
    quadriga_lib::drop_terminals(L, 1, {}, {}, {}, {}, "percell", -1);
    CHECK(L.seed == -1);
    CHECK(L.rx.n_node() == 21);

    // n_ut = 0 empties the Rx side
    quadriga_lib::drop_terminals(L, 0, {}, {}, {}, {}, "percell", 1);
    CHECK(L.rx.n_node() == 0);
}

TEST_CASE("drop_terminals - the new UTs keep the antenna that all old Rx nodes shared")
{
    using args_t = std::unordered_map<std::string, arma::mat>;
    auto L = quadriga_lib::generate_layout("38.901_UMa", 1, {}, {}, {0.0}, {}, {}, {}, {}, {}, {}, "percell", 7); // One site, 3 UTs
    REQUIRE(L.rx.n_node() == 3);
    L.center_freq = {2e9, 6e9};
    quadriga_lib::set_antenna(L, "dipole", args_t{{"res", {45.0}}}, "evaluate"); // Entry 1: the Tx nodes
    quadriga_lib::set_antenna(L, "omni", args_t{{"res", {45.0}}}, {"rx", "evaluate"}, {}, 2e9); // Entry 2: per band for the Rx nodes
    quadriga_lib::set_antenna(L, "xpol", args_t{{"res", {45.0}}}, {"rx", "evaluate"}, {}, 6e9);
    REQUIRE(arma::all(L.rx.i_antenna == 2u));
    const auto args = L.antenna_args;

    // All old Rx nodes share entry 2: the new UTs get it, with both bands
    auto M = L;
    quadriga_lib::drop_terminals(M, 2, {}, {}, {}, {}, "percell", 3);
    REQUIRE(M.rx.n_node() == 6);
    CHECK(arma::all(M.rx.i_antenna == 2u));
    CHECK(M.antenna_args == args);
    CHECK(M.is_valid() == "");

    // The old Rx nodes have different antennas: the generic antenna
    quadriga_lib::set_antenna(L, "none", {}, {"rx", "evaluate"}, {0});
    quadriga_lib::drop_terminals(L, 2, {}, {}, {}, {}, "percell", 3);
    CHECK(arma::all(L.rx.i_antenna == 0u));
    CHECK(L.is_valid() == "");

    // No old Rx nodes: the generic antenna
    quadriga_lib::drop_terminals(L, 0, {}, {}, {}, {}, "percell", 3);
    quadriga_lib::drop_terminals(L, 1, {}, {}, {}, {}, "percell", 3);
    CHECK(arma::all(L.rx.i_antenna == 0u));
}

TEST_CASE("drop_terminals - rules from the scenarios of the sites")
{
    // BS1 and BS2 InF-SL (min 1 m, hUT 1.5 m, 3 km/h; TR 38.901 Table 7.8-7), BS3 UMa (min 35 m to d2D-out, floors, O2I),
    // BS4 no scenario
    auto L = hand_built();
    L.tx.scenario = {"InF_SL", "InF_SL", "InF_SL", "InF_SL", "UMa", "UMa", "", "", ""};
    quadriga_lib::drop_terminals(L, 5, BOUNDS, {}, {NaN, 5.0, 5.0}, {}, "percell", 4);
    REQUIRE(L.rx.n_node() == 45);
    REQUIRE(L.rx.indoor.n_elem == 45);
    auto c = count(L);
    c.pop_back();
    CHECK(std::all_of(c.begin(), c.end(), [](arma::uword v) { return v == 5; }));
    const auto S = qd_layout_sites(L.tx);
    const arma::mat I = qd_layout_images(L.wrap);
    bool ok = true;
    for (arma::uword i = 0; i < 45; ++i)
    {
        arma::uword s = 0, k = 0;
        const double d = qd_layout_nearest(S, I, L.rx.pos(0, i), L.rx.pos(1, i), s, k);
        if (s <= 1) // InF
            ok = ok && d >= 1.0 - 1.0e-9 && L.rx.pos(2, i) == 1.5 && std::abs(L.rx.speed[i] - 3.0 / 3.6) < 1.0e-12 && L.rx.indoor[i] == -1;
        else if (s == 2) // UMa, building floors fixed to N_fl = 5
        {
            const bool b = L.rx.indoor[i] == 1;
            ok = ok && (b || L.rx.indoor[i] == 0) && d - L.rx.d2d_in[i] >= 35.0 - 1.0e-9 && L.rx.floor[i] >= 1 && L.rx.floor[i] <= (b ? 5 : 1);
            ok = ok && std::abs(L.rx.pos(2, i) - (3.0 * (L.rx.floor[i] - 1) + 1.5)) < 1.0e-12 && std::abs(L.rx.speed[i] - 3.0 / 3.6) < 1.0e-12;
        }
        else // No scenario
            ok = ok && L.rx.pos(2, i) == 1.5 && L.rx.speed[i] == 0.0 && L.rx.indoor[i] == -1 && L.rx.floor[i] == -1 && std::isnan(L.rx.d2d_in[i]);
    }
    CHECK(ok);
    CHECK(L.is_valid() == "");
}

TEST_CASE("drop_terminals - a site with cell = 0 has no cells")
{
    // BS2 at (230, 40) has no cell: its position lies in a cell of another site, which receives n_ut UTs for itself and
    // n_ut for BS2; no UT is closer to BS2 than the minimum distance of its family (UMi: 10 m, TR 38.901 Table 7.2-1),
    // or than ut entry 1 if given. The other sites have no scenario
    auto L = hand_built();
    L.tx.cell = {1, 1, 1, 0, 1, 1, 1, 1, 1};
    L.tx.scenario = {"", "", "", "UMi", "", "", "", "", ""};
    auto min_to_bs2 = [](const quadriga_lib::layout &X)
    {
        double d = arma::datum::inf;
        for (arma::uword i = 0; i < X.rx.n_node(); ++i)
            d = std::min(d, std::hypot(X.rx.pos(0, i) - 230.0, X.rx.pos(1, i) - 40.0));
        return d;
    };
    auto A = L;
    quadriga_lib::drop_terminals(A, 3, BOUNDS, {}, {}, {}, "percell", 6);
    REQUIRE(A.rx.n_node() == 27); // 8 cells of 3 UTs and 3 more for BS2
    CHECK(min_to_bs2(A) >= 10.0 - 1.0e-9);
    // The cell that holds BS2: the nearest of the other sites, BS1 at (0, 0) (233 m; BS3 at 60, 210: 240 m), in the wedge
    // of its sector 0 (30 deg; the azimuth of BS2 seen from BS1 is 9.9 deg)
    std::vector<arma::uword> n_in(9, 0);
    for (arma::uword i = 0; i < 27; ++i)
    {
        double best = arma::datum::inf;
        arma::uword s_best = 0;
        const double sx[] = {0.0, 60.0, -150.0}, sy[] = {0.0, 210.0, 120.0};
        for (arma::uword s = 0; s < 3; ++s)
        {
            const double d = std::hypot(A.rx.pos(0, i) - sx[s], A.rx.pos(1, i) - sy[s]);
            if (d < best)
                best = d, s_best = s;
        }
        const double az = std::atan2(A.rx.pos(1, i) - sy[s_best], A.rx.pos(0, i) - sx[s_best]);
        arma::uword n = 0;
        if (s_best == 0)
            n = std::abs(qd_layout_wrap(az - 30.0 * D)) < 60.0 * D ? 0 : (std::abs(qd_layout_wrap(az - 150.0 * D)) < 60.0 * D ? 1 : 2);
        else if (s_best == 1)
            n = std::abs(qd_layout_wrap(az)) < 90.0 * D ? 4 : 5;
        else
            n = std::abs(qd_layout_wrap(az)) < 60.0 * D ? 6 : (std::abs(qd_layout_wrap(az - 120.0 * D)) < 60.0 * D ? 7 : 8);
        ++n_in[n];
    }
    CHECK(n_in == std::vector<arma::uword>{6, 3, 3, 0, 3, 3, 3, 3, 3});

    // ut entry 1 applies to all sites; in total: n_ut UTs
    auto B = L;
    quadriga_lib::drop_terminals(B, 40, BOUNDS, {NaN, 30.0}, {}, {}, {}, 6);
    CHECK(B.rx.n_node() == 40);
    CHECK(min_to_bs2(B) >= 30.0 - 1.0e-9);

    // No site with a cell
    auto C = L;
    C.tx.cell.zeros();
    CHECK(has(qd_layout_throws([&] { quadriga_lib::drop_terminals(C, 1, BOUNDS); }), "Input 'layout' has no site with 'cell' = 1."));
    CHECK(qd_layout_throws([&] { quadriga_lib::drop_terminals(C, 0, BOUNDS); }).empty());
}

TEST_CASE("drop_terminals - UTs at given positions")
{
    // UMa, one ring (7 sites, 21 cells): 3 placed UTs, then 2 random UTs per cell at the x, y of the drop without them
    const auto L0 = quadriga_lib::generate_layout("38.901_UMa", 0, {}, {}, {1.0}, {}, {}, {}, {}, {}, {}, "percell", 9);
    const arma::mat P = {{100.0, -800.0, 5000.0}, {50.0, 300.0, -3000.0}, {1.5, 13.5, 2.0}};
    auto A = L0, B = L0;
    quadriga_lib::drop_terminals(A, 2, {}, {}, {}, {}, "percell", 9, P);
    quadriga_lib::drop_terminals(B, 2, {}, {}, {}, {}, "percell", 9);
    REQUIRE(A.rx.n_node() == 45);
    CHECK(arma::approx_equal(A.rx.pos.cols(0, 2), P, "absdiff", 0.0));
    CHECK(arma::approx_equal(A.rx.pos(arma::span(0, 1), arma::span(3, 44)), B.rx.pos.rows(0, 1), "absdiff", 0.0)); // floors are keyed by name
    for (arma::uword i = 0; i < 45; ++i)
        CHECK(A.rx.name[i] == "UT" + std::to_string(i + 1));
    CHECK(A.is_valid() == "");
    auto A2 = A; // The Rx positions of the layout itself (the input is read before the Rx side is replaced)
    quadriga_lib::drop_terminals(A2, 0, {}, {}, {}, {}, "percell", 9, A2.rx.pos);
    CHECK(arma::approx_equal(A2.rx.pos, A.rx.pos, "absdiff", 0.0));
    // A given z of a building UT sets its floor: 13.5 m = floor 5 (3 m per floor from 1.5 m)
    auto F = L0;
    quadriga_lib::drop_terminals(F, 0, {}, {}, {1.0}, {}, "percell", 9, P);
    CHECK(arma::all(F.rx.indoor == 1));
    CHECK(F.rx.floor[1] == 5);
    CHECK(F.rx.pos(2, 1) == 13.5);
    quadriga_lib::drop_terminals(F, 0, {}, {}, {0.0}, {}, "percell", 9, P);
    CHECK(arma::all(F.rx.indoor == 0));
    CHECK(arma::all(F.rx.floor == 1));
    CHECK(arma::all(F.rx.d2d_in == 0.0));

    // The rules of the site with the nearest wrap image: the centre site BS1 as InH (UT height 1 m); a UT at its image +a1,
    // 866 m from the nearest real site (UMa, outdoors 1.5 m), and a UT 10 m from BS2 (UMa)
    auto W = L0;
    for (arma::uword i = 0; i < W.tx.n_node(); ++i)
        if (W.tx.name[i] == "BS1")
            W.tx.scenario[W.tx.offset[i]] = "InH_Open";
    REQUIRE(W.tx.name[3] == "BS2");
    const arma::uword b2 = W.tx.offset[3];
    const arma::mat Pw = {{W.wrap(0, 0), W.tx.pos(0, b2) + 10.0}, {W.wrap(1, 0), W.tx.pos(1, b2)}, {NaN, NaN}};
    quadriga_lib::drop_terminals(W, 0, {}, {}, {0.0}, {}, "percell", 9, Pw);
    REQUIRE(W.rx.n_node() == 2);
    CHECK(W.rx.pos(2, 0) == 1.0);
    CHECK(W.rx.pos(2, 1) == 1.5);

    // Same rules as a drop: all dropped UTs placed at their x, y with NaN z and the same seed (so the names match): equal
    // height, O2I state (building, car, residential), floor, d2d_in, heading, speed and direction; also with a ut height,
    // which NaN z takes. InH has no O2I state and needs no bounds without random UTs
    arma::uword n_state[4] = {0, 0, 0, 0};
    const std::vector<std::pair<std::string, arma::vec>> cases = {
        {"38.901_UMa", {}}, {"38.901_RMa", {}}, {"38.901_SMa", {}}, {"38.901_UMa", {12.0}}, {"38.901_InH_Open", {}}};
    for (const auto &[preset, ut] : cases)
        for (arma::sword seed = 1; seed <= 3; ++seed)
        {
            const arma::vec grid = preset == "38.901_InH_Open" ? arma::vec() : arma::vec{1.0};
            const auto D = quadriga_lib::generate_layout(preset, 1, {}, {}, grid, {}, {}, ut, {}, {}, {}, "percell", seed);
            auto E = quadriga_lib::generate_layout(preset, 0, {}, {}, grid, {}, {}, {}, {}, {}, {}, "percell", seed);
            arma::mat P = D.rx.pos;
            P.row(2).fill(NaN);
            quadriga_lib::drop_terminals(E, 0, {}, ut, {}, {}, "percell", seed, P);
            REQUIRE(E.rx.n_node() == D.rx.n_node());
            CHECK(arma::approx_equal(E.rx.pos, D.rx.pos, "absdiff", 0.0));
            CHECK(arma::approx_equal(E.rx.orientation, D.rx.orientation, "absdiff", 0.0));
            CHECK(arma::approx_equal(E.rx.direction, D.rx.direction, "absdiff", 0.0));
            CHECK(arma::approx_equal(E.rx.speed, D.rx.speed, "absdiff", 0.0));
            CHECK(qd_layout_same_int(E.rx.indoor, D.rx.indoor));
            CHECK(qd_layout_same_int(E.rx.floor, D.rx.floor));
            CHECK(arma::approx_equal(E.rx.d2d_in, D.rx.d2d_in, "absdiff", 0.0));
            for (arma::uword i = 0; i < D.rx.indoor.n_elem; ++i)
                ++n_state[D.rx.indoor[i]];
        }
    CHECK(n_state[0] > 0); // outdoor
    CHECK(n_state[1] > 0); // building
    CHECK(n_state[2] > 0); // car (RMa, SMa)
    CHECK(n_state[3] > 0); // residential building (SMa)

    // Sites without a family, no wrap and no bounds: 1.5 m, speed 0, no O2I state
    auto G = hand_built();
    quadriga_lib::drop_terminals(G, 0, {}, {}, {}, {}, "percell", 3, arma::mat(arma::vec{20.0, -500.0, NaN}));
    REQUIRE(G.rx.n_node() == 1);
    CHECK(G.rx.pos(2, 0) == 1.5);
    CHECK(G.rx.speed[0] == 0.0);
    CHECK(G.rx.indoor.is_empty());

    // Errors
    auto T = [&](arma::uword n_ut, const arma::mat &pos)
    {
        auto L = hand_built();
        return qd_layout_throws([&] { quadriga_lib::drop_terminals(L, n_ut, {}, {}, {}, {}, "percell", 1, pos); });
    };
    CHECK(T(0, arma::mat(arma::vec{1.0, 2.0})) == "Input 'ut_pos' must have 3 rows (x, y, z), but has 2.");
    CHECK(T(0, arma::mat(arma::vec{1.0, NaN, 1.5})) == "Input 'ut_pos' must have finite x and y, and a finite or NaN z.");
    CHECK(has(T(1, arma::mat(arma::vec{1.0, 2.0, 1.5})), "'bounds'")); // random UTs still need bounds
    auto C = hand_built();
    C.tx.cell.zeros(9);
    CHECK(qd_layout_throws([&] { quadriga_lib::drop_terminals(C, 0, BOUNDS, {}, {}, {}, "percell", 1, arma::mat(arma::vec{1.0, 2.0, 1.5})); }) ==
          "Input 'layout' has no site with 'cell' = 1.");
}

TEST_CASE("drop_terminals - a UT at the position of a site throws")
{
    // 3D distance at most 1e-4 m to a site (BS2 of the hand-built layout at (230, 40, 12)), as the links are dropped
    auto L = hand_built();
    const auto L0 = L;
    const std::string m = qd_layout_throws([&] { quadriga_lib::drop_terminals(L, 0, BOUNDS, {}, {}, {}, "percell", 1, arma::mat(arma::vec{230.0 + 5e-5, 40.0, 12.0})); });
    CHECK(m == "Input 'ut_pos': the UT of column 0 is at the position of site 'BS2' (within 1e-4 m), where it has no propagation link.");
    CHECK(qd_layout_diff(L, L0) == "");
    quadriga_lib::drop_terminals(L, 0, BOUNDS, {}, {}, {}, "percell", 1, arma::mat{{100.0, 230.0 + 2e-4}, {0.0, 40.0}, {1.5, 12.0}});
    CHECK(L.rx.n_node() == 2);

    // UMa, one ring with wrap: a wrap image of BS1 (z of the site), and BS2 reached by a NaN z that takes the ut height
    auto U = quadriga_lib::generate_layout("38.901_UMa", 0, {}, {}, {1.0}, {}, {}, {}, {}, {}, {}, "percell", 9);
    REQUIRE(U.tx.name[3] == "BS2");
    const arma::uword b2 = U.tx.offset[3];
    CHECK(has(qd_layout_throws([&] { quadriga_lib::drop_terminals(U, 0, {}, {}, {}, {}, "percell", 9, arma::mat(arma::vec{U.wrap(0, 0), U.wrap(1, 0), 25.0})); }),
              "Input 'ut_pos': the UT of column 0 is at the position of site 'BS1'"));
    CHECK(has(qd_layout_throws([&] { quadriga_lib::drop_terminals(U, 0, {}, arma::vec{25.0}, {0.0}, {}, "percell", 9, arma::mat(arma::vec{U.tx.pos(0, b2), U.tx.pos(1, b2), NaN})); }),
              "at the position of site 'BS2'"));

    // A micro site without cells (M.2412 Dense Urban config 3) is a site of the links too
    auto D = quadriga_lib::generate_layout("M.2412_DenseUrban", 0, {}, {}, {0.0}, {}, {}, {}, {}, {{"config", {3.0}}}, {}, "percell", 2);
    arma::uword micro = 0;
    while (micro < D.tx.n_node() && D.tx.cell[micro] != 0)
        ++micro;
    REQUIRE(micro < D.tx.n_node());
    const arma::mat Pm = D.tx.pos.col(D.tx.offset[micro]);
    CHECK(has(qd_layout_throws([&] { quadriga_lib::drop_terminals(D, 0, {}, {}, {}, {}, "percell", 2, Pm); }), "site '" + D.tx.name[micro] + "'"));

    // A moving site with times from -10 s: the links pair the UT with the site at time 0, 100 m along its track
    quadriga_lib::layout M;
    M.tx.name = {"BS1"}, M.tx.sector = {0}, M.tx.i_antenna = {0}, M.tx.offset = {0};
    M.tx.pos = arma::mat{{0.0, 200.0}, {0.0, 0.0}, {25.0, 25.0}};
    M.tx.orientation.zeros(3, 2);
    M.tx.time = {-10.0, 10.0};
    M.tx.scenario = {"UMa", "UMa"};
    M.center_freq = {3.5e9};
    REQUIRE(M.is_valid() == "");
    CHECK(has(qd_layout_throws([&] { quadriga_lib::drop_terminals(M, 0, {}, {}, {}, {}, "percell", 1, arma::mat(arma::vec{100.0, 0.0, 25.0})); }), "site 'BS1'"));
    quadriga_lib::drop_terminals(M, 0, {}, {}, {}, {}, "percell", 1, arma::mat(arma::vec{0.0, 0.0, 25.0}));
    quadriga_lib::init_link_states(M);
    CHECK(M.links.n_link() == 1);
}
