// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// set_grip: the shares of the drawn grips, the antenna line and array of each grip, the orientation of TR 38.901
// Table 7.8-6C on all rows, one grip per terminal, a stream per terminal, bands, and the input checks.
//
// Oracles: the shares of Table 7.6.14.2-1 with a bound of 5 standard deviations of independent draws; arrays from direct
// calls of generate_antenna; tilt and bank typed from the table; antenna lines typed by hand.

#include <catch2/catch_test_macros.hpp>

#include "qd_test_layout.hpp"
#include "quadriga_layout.hpp"

#include <cmath>
#include <string>
#include <unordered_map>
#include <vector>

namespace
{
using args_t = std::unordered_map<std::string, arma::mat>;
const double deg = arma::datum::pi / 180.0;
const double bank_of[4] = {0.0, 0.0, 45.0, 0.0}, tilt_of[4] = {45.0, 45.0, 0.0, 90.0}; // Table 7.8-6C, in [deg]

// n point drops "N0", "N1", ... with heading 0.01 * i
quadriga_lib::layout drops(arma::uword n, const arma::vec &freq = {7.0e9})
{
    quadriga_lib::layout L;
    L.center_freq = freq;
    std::vector<arma::mat> tracks(n, arma::mat(3, 1, arma::fill::zeros));
    for (arma::uword i = 0; i < n; ++i)
        tracks[i](0, 0) = (double)i;
    L.rx = qd_layout_nodes_from(tracks);
    for (arma::uword i = 0; i < n; ++i)
        L.rx.orientation(2, i) = 0.01 * (double)i;
    return L;
}

// Grip in the antenna line of an Rx node, as the test reads it: the cell of the column "grip", -1 if there is none
int grip_cell(const quadriga_lib::layout &L, arma::uword i)
{
    const arma::u32 a = L.rx.i_antenna[i];
    if (a == 0)
        return -1;
    size_t c = 0;
    while (c < L.antenna_cols.size() && L.antenna_cols[c] != "grip")
        ++c;
    if (c == L.antenna_cols.size())
        return -1;
    std::vector<std::string> cells(1); // Cells split at commas outside quotes
    bool quoted = false;
    for (char ch : L.antenna_args[a - 1][0])
        if (ch == '"')
            quoted = !quoted;
        else if (ch == ',' && !quoted)
            cells.emplace_back();
        else
            cells.back() += ch;
    return c >= cells.size() || cells[c].empty() ? -1 : std::stoi(cells[c]);
}
} // namespace

TEST_CASE("set_grip - shares, antennas and orientations of the grips")
{
    const arma::uword n = 4000;
    quadriga_lib::layout L = drops(n);
    const arma::mat heading = L.rx.orientation.row(2);
    const arma::uvec grip = quadriga_lib::set_grip(L, args_t{{"res", {30.0}}, {"locations", {1.0, 7.0, 3.0, 5.0}}}, {}, {}, "orientation", 1);
    REQUIRE(grip.n_elem == n);
    REQUIRE(L.is_valid() == "");

    // Shares of Table 7.6.14.2-1: 10 % without a grip, 90 % split 58 / 29 / 13 %
    const double p[4] = {0.1, 0.522, 0.261, 0.117};
    for (arma::uword g = 0; g < 4; ++g)
    {
        const double share = (double)arma::accu(grip == g) / (double)n;
        CHECK(std::abs(share - p[g]) < 5.0 * std::sqrt(p[g] * (1.0 - p[g]) / (double)n));
    }

    // Each node: the line holds the returned grip, the array is the handheld with that grip, tilt and bank of the table
    for (arma::uword i = 0; i < n; ++i)
    {
        const arma::uword g = grip[i];
        CHECK(grip_cell(L, i) == (int)g);
        CHECK(std::abs(L.rx.orientation(0, i) - bank_of[g] * deg) < 1e-14);
        CHECK(std::abs(L.rx.orientation(1, i) - tilt_of[g] * deg) < 1e-14);
        CHECK(L.rx.orientation(2, i) == heading[i]);
    }
    for (arma::uword g = 0; g < 4; ++g)
    {
        const arma::uvec ii = arma::find(grip == g);
        REQUIRE(ii.n_elem > 0);
        const auto ref = quadriga_lib::generate_antenna<double>("3GPP-UT", 30.0, 7.0e9, {}, {}, {}, {}, {}, {}, {}, {1, 7, 3, 5}, g);
        CHECK(qd_layout_diff_array(L.antenna[L.rx.i_antenna[ii[0]] - 1][0], ref, 1e-12) == "");
    }
    CHECK(L.antenna_args.size() == 4); // One entry per grip
}

TEST_CASE("set_grip - weights, seeds and a stream per terminal")
{
    const args_t ut = {{"res", {45.0}}, {"locations", {4.0, 8.0}}};

    // One weight selects one grip; weights are normalised
    quadriga_lib::layout L = drops(50);
    CHECK(arma::all(quadriga_lib::set_grip(L, ut, {}, {0.0, 0.0, 3.0, 0.0}, "orientation", 1) == 2));
    L = drops(2000);
    const arma::uvec half = quadriga_lib::set_grip(L, ut, {}, {2.0, 2.0, 0.0, 0.0}, "orientation", 1);
    CHECK(arma::all(half <= 1));
    CHECK(std::abs((double)arma::accu(half == 1) / 2000.0 - 0.5) < 5.0 * std::sqrt(0.25 / 2000.0));

    // Equal seeds give equal grips, other seeds others; -1 takes the layout seed
    quadriga_lib::layout A = drops(300), B = drops(300), C = drops(300), D = drops(300);
    const arma::uvec ga = quadriga_lib::set_grip(A, ut, {}, {}, "orientation", 7);
    CHECK(arma::all(quadriga_lib::set_grip(B, ut, {}, {}, "orientation", 7) == ga));
    CHECK(arma::any(quadriga_lib::set_grip(C, ut, {}, {}, "orientation", 8) != ga));
    D.seed = 7;
    CHECK(arma::all(quadriga_lib::set_grip(D, ut, {}, {}, "orientation", -1) == ga));

    // An explicit seed wins over the layout seed; the default shares are those of the TR
    quadriga_lib::layout D8 = drops(300), C8 = drops(300), X = drops(300);
    D8.seed = 7;
    CHECK(arma::all(quadriga_lib::set_grip(D8, ut, {}, {}, "orientation", 8) == quadriga_lib::set_grip(C8, ut, {}, {}, "orientation", 8)));
    CHECK(arma::all(quadriga_lib::set_grip(X, ut, {}, {0.1, 0.522, 0.261, 0.117}, "orientation", 7) == ga));

    // A terminal keeps its grip when others are left out, and in another layout with other node indices
    quadriga_lib::layout E = drops(300);
    const arma::uvec gs = quadriga_lib::set_grip(E, ut, {299, 5, 17}, {}, "orientation", 7);
    CHECK(gs[299] == ga[299]);
    CHECK(gs[5] == ga[5]);
    CHECK(gs[17] == ga[17]);
    quadriga_lib::layout S = drops(3);
    S.rx.name = {"N299", "N5", "N17"};
    CHECK(arma::all(quadriga_lib::set_grip(S, ut, {}, {}, "orientation", 7) == arma::uvec{ga[299], ga[5], ga[17]}));
}

TEST_CASE("set_grip - terminals, tracks and untouched nodes")
{
    // UT1 has a track of three rows and a second node (sector 1) with the same rows; UT2 is a point drop
    quadriga_lib::layout L;
    L.center_freq = {3.5e9};
    L.rx = qd_layout_nodes_from({arma::mat{{0.0, 1.0, 2.0}, {0.0, 0.0, 0.0}, {1.5, 1.5, 1.5}}, arma::mat(arma::vec{9.0, 9.0, 1.5}), arma::mat{{0.0, 1.0, 2.0}, {0.0, 0.0, 0.0}, {1.5, 1.5, 1.5}}});
    L.rx.name = {"UT1", "UT2", "UT1"};
    L.rx.sector = {0, 0, 1};
    L.rx.orientation.randu();
    REQUIRE(L.is_valid() == "");
    const arma::mat ori = L.rx.orientation;
    const args_t ut = {{"res", {45.0}}};

    // Picking the second node of UT1 sets both of its nodes; UT2 keeps its antenna and orientation
    const arma::uvec g = quadriga_lib::set_grip(L, ut, {2}, {0.0, 0.0, 0.0, 1.0}, "orientation", 1);
    CHECK(arma::all(g == arma::uvec{3, 0, 3}));
    CHECK(L.rx.i_antenna[1] == 0);
    for (arma::uword r = 0; r < L.rx.n_row(); ++r)
    {
        const bool ut2 = r >= L.rx.offset[1] && r < L.rx.offset[2];
        CHECK(L.rx.orientation(0, r) == (ut2 ? ori(0, r) : 0.0));
        CHECK(std::abs(L.rx.orientation(1, r) - (ut2 ? ori(1, r) : 90.0 * deg)) < 1e-14);
        CHECK(L.rx.orientation(2, r) == ori(2, r));
    }

    // Without orientation, the angles stay; nodes of an earlier call report their grip
    const arma::mat ori2 = L.rx.orientation;
    const arma::uvec g2 = quadriga_lib::set_grip(L, ut, {1}, {0.0, 1.0, 0.0, 0.0}, {}, 1);
    CHECK(arma::all(g2 == arma::uvec{3, 1, 3}));
    CHECK(arma::approx_equal(L.rx.orientation, ori2, "absdiff", 0.0));

    // A node whose orientation is relative to its motion gets the same values
    L.rx.relative = {1, 0, 1}; // UT1, on a track
    quadriga_lib::set_grip(L, ut, {0}, {0.0, 0.0, 1.0, 0.0}, "orientation", 1);
    for (arma::uword r = 0; r < L.rx.n_row(0); ++r)
    {
        CHECK(std::abs(L.rx.orientation(0, r) - 45.0 * deg) < 1e-14);
        CHECK(L.rx.orientation(1, r) == 0.0);
    }
    CHECK(arma::all(L.rx.relative == arma::u32_vec{1, 0, 1}));

    // Tx antennas stay; the antenna a chosen node had is replaced
    quadriga_lib::layout T = drops(2);
    T.tx = qd_layout_nodes_from({arma::mat(arma::vec{0.0, 0.0, 25.0})});
    T.tx.name = {"BS"};
    quadriga_lib::set_antenna(T, "omni", {}, "evaluate");
    quadriga_lib::set_antenna(T, "dipole", {}, {"rx", "evaluate"});
    const auto tx_array = T.antenna[T.tx.i_antenna[0] - 1][0];
    quadriga_lib::set_grip(T, ut, {0}, {0.0, 1.0, 0.0, 0.0}, "orientation", 1);
    CHECK(T.antenna_args[T.tx.i_antenna[0] - 1][0].rfind("omni,", 0) == 0); // Joined with the new columns, all empty
    CHECK(qd_layout_diff_array(T.antenna[T.tx.i_antenna[0] - 1][0], tx_array) == "");
    CHECK(grip_cell(T, 0) == 1);
    CHECK(T.antenna_args[T.rx.i_antenna[1] - 1][0].rfind("dipole", 0) == 0);

    // Terminals of two nodes with the TR shares: both nodes of a terminal get the same grip
    quadriga_lib::layout P = drops(400);
    for (arma::uword i = 0; i < 400; ++i)
        P.rx.name[i] = "T" + std::to_string(i / 2), P.rx.sector[i] = (arma::u32)(i % 2);
    const arma::uvec gp = quadriga_lib::set_grip(P, ut, {}, {}, "orientation", 5);
    for (arma::uword i = 0; i < 400; i += 2)
        CHECK(gp[i] == gp[i + 1]);
    CHECK(arma::any(gp != gp[0]));

    // A layout without Rx nodes: nothing to do
    quadriga_lib::layout Z;
    CHECK(quadriga_lib::set_grip(Z, ut).n_elem == 0);
}

TEST_CASE("set_grip - one grip for all bands, each band with its losses")
{
    quadriga_lib::layout L = drops(40, {3.5e9, 15.0e9});
    const arma::uvec grip = quadriga_lib::set_grip(L, args_t{{"res", {45.0}}}, {}, {0.0, 1.0, 1.0, 1.0}, "orientation", 3);
    for (arma::uword i = 0; i < 40; ++i)
    {
        REQUIRE(L.rx.i_antenna[i] > 0);
        const auto &bands = L.antenna[L.rx.i_antenna[i] - 1];
        REQUIRE(bands.size() == 2);
        for (arma::uword b = 0; b < 2; ++b)
        {
            const auto ref = quadriga_lib::generate_antenna<double>("3GPP-UT", 45.0, L.center_freq[b], {}, {}, {}, {}, {}, {}, {}, {}, grip[i]);
            CHECK(qd_layout_diff_array(bands[b], ref, 1e-12) == "");
        }
    }
}

TEST_CASE("set_grip - bands: per-band lines, deferred generation and grip 0 outside the TR bands")
{
    const args_t ut = {{"res", {45.0}}};

    // A node set band by band reports the grip of its first band
    quadriga_lib::layout B = drops(2, {3.5e9, 15.0e9});
    quadriga_lib::set_antenna(B, "3GPP-UT", args_t{{"res", {45.0}}, {"grip", {1.0}}}, {"rx", "evaluate"}, {1}, 3.5e9);
    quadriga_lib::set_antenna(B, "3GPP-UT", args_t{{"res", {45.0}}, {"grip", {2.0}}}, {"rx", "evaluate"}, {1}, 15.0e9);
    CHECK(quadriga_lib::set_grip(B, ut, {0}, {0.0, 0.0, 0.0, 1.0}, "orientation", 1)[1] == 1);

    // Without frequencies, the antennas are generated once a frequency is set
    quadriga_lib::layout N = drops(3, arma::vec());
    const arma::uvec g = quadriga_lib::set_grip(N, ut, {}, {0.0, 1.0, 0.0, 0.0}, "orientation", 1);
    CHECK(arma::all(g == 1));
    CHECK((N.antenna.size() < N.rx.i_antenna[0] || N.antenna[N.rx.i_antenna[0] - 1].empty())); // Not generated yet
    N.center_freq = {7.0e9};
    N.eval_antennas();
    const auto ref = quadriga_lib::generate_antenna<double>("3GPP-UT", 45.0, 7.0e9, {}, {}, {}, {}, {}, {}, {}, {}, 1);
    CHECK(qd_layout_diff_array(N.antenna[N.rx.i_antenna[0] - 1][0], ref, 1e-12) == "");

    // Grip 0 has no loss and works outside the TR bands
    quadriga_lib::layout F = drops(3, {28.0e9});
    CHECK(arma::all(quadriga_lib::set_grip(F, ut, {}, {1.0, 0.0, 0.0, 0.0}, "orientation", 1) == 0));
    CHECK(std::abs(F.rx.orientation(1, 0) - 45.0 * deg) < 1e-14);
}

TEST_CASE("set_grip - input validation")
{
    quadriga_lib::layout L = drops(5);
    const quadriga_lib::layout L0 = L;
    const args_t ut = {{"res", {45.0}}};
    auto msg = [&](const args_t &a, const quadriga_lib::uint_list &i, const quadriga_lib::double_list &s, arma::sword seed)
    { return qd_layout_throws([&] { quadriga_lib::set_grip(L, a, i, s, "orientation", seed); }); };
    CHECK(msg({{"grip", {1.0}}}, {}, {}, 1) == "Input 'args' must not hold 'grip'; set_grip draws it.");
    CHECK(msg({{"center_freq", {7e9}}}, {}, {}, 1) == "Input 'args' must not hold 'center_freq'; the antenna applies to all bands.");
    CHECK(msg(ut, {}, {1.0, 2.0, 3.0}, 1) == "Input 'share' must have 4 entries (no grip, one hand, dual hand, head and one hand).");
    CHECK(msg(ut, {}, {1.0, -1.0, 1.0, 1.0}, 1) == "Input 'share' must be finite and >= 0, with a positive sum.");
    CHECK(msg(ut, {}, {1.0, NAN, 1.0, 1.0}, 1) == "Input 'share' must be finite and >= 0, with a positive sum.");
    CHECK(msg(ut, {}, {0.0, 0.0, 0.0, 0.0}, 1) == "Input 'share' must be finite and >= 0, with a positive sum.");
    CHECK(msg(ut, {5}, {}, 1) == "Input 'i_node' has an index outside the nodes of the Rx side.");
    CHECK(msg(ut, {}, {}, -2) == "Input 'seed' must be >= 0 or -1.");
    CHECK(qd_layout_throws([&] { quadriga_lib::set_grip(L, ut, {}, {}, "nosuchflag", 1); }) == "Input 'flags' has the unknown flag 'nosuchflag'; allowed: 'orientation'.");
    CHECK(msg({{"panel", {1.0, 1.0, 1.0, 1.0}}}, {}, {}, 1) != ""); // Not an argument of 3GPP-UT (set_antenna)
    quadriga_lib::layout F = drops(5, {10.0e9});                      // No grip losses at 10 GHz (generate_antenna)
    const quadriga_lib::layout F0 = F;
    CHECK(qd_layout_throws([&] { quadriga_lib::set_grip(F, ut, {}, {0.0, 1.0, 0.0, 0.0}, "orientation", 1); }) != "");
    CHECK(qd_layout_diff(F, F0) == ""); // A failed call leaves the layout unchanged

    // Below 1 GHz, grip 0 is valid for all locations, the other grips only for 4 and 8: the second group fails
    quadriga_lib::layout G = drops(50, {0.7e9});
    const quadriga_lib::layout G0 = G;
    CHECK(qd_layout_throws([&] { quadriga_lib::set_grip(G, ut, {}, {1.0, 1.0, 0.0, 0.0}, "orientation", 1); }) != "");
    CHECK(qd_layout_diff(G, G0) == "");
    CHECK(qd_layout_diff(L, L0) == "");
}
