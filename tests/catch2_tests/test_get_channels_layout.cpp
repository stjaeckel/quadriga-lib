// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Tests of get_channels_layout, the one call from a layout to channel coefficients, of the O2I loss of the link gain
// of get_channels_from_rays along a track, and of the rules that tie the stages together: the manual path
// (init_link_states, generate_rays, get_channels_from_rays) as oracle of the one call, the stale-link hash, edited link
// states, pairing, dual mobility, per-band antennas, layouts read back from CSV files, the nolinkgain switch, i_tx_node
// (reference: the part of the call with all Tx nodes that belongs to the selected Tx nodes), the flag all, the rows of
// the channel index and oxygen.
// Oracles: the manual path; the exact names of the conf files (an edited LOS state equals the state fixed by name);
// the Doppler phase -2 pi (v_rx - v_tx) t / lambda of a LOS path between two ends that move along the LOS direction.
// Fixtures: qd_test_layout.hpp.

#include <catch2/catch_test_macros.hpp>

#include "quadriga_layout.hpp"
#include "qd_test_layout.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <cmath>
#include <complex>
#include <string>
#include <vector>
#include "qd_test_flags.hpp"

namespace
{
// BS1 with sectors 0 and 1 at (0, 0, 25), BS2 at (400, 30, 20), UMa on the Tx side with 4 NLOS clusters of 4 rays (small
// random sets keep the suite fast); four outdoor UTs; 3.5 GHz; seed 4711
quadriga_lib::layout small()
{
    quadriga_lib::layout L;
    L.tx = qd_layout_points({"BS1", "BS1", "BS2"}, {0, 1, 0}, arma::mat{{0.0, 0.0, 400.0}, {0.0, 0.0, 30.0}, {25.0, 25.0, 20.0}},
                            arma::vec{0.0, 2.0943951, 3.14159265});
    L.tx.scenario = {"UMa", "UMa", "UMa"};
    L.tx.scenpar_override["NumClusters"] = {5.0, 5.0, 5.0};
    L.tx.scenpar_override["NumSubPaths"] = {4.0, 4.0, 4.0};
    L.tx.scenpar_override["NumClusters_min"] = {0.0, 0.0, 0.0};
    L.rx = qd_layout_points({"UT1", "UT2", "UT3", "UT4"}, {0, 0, 0, 0},
                            arma::mat{{120.0, -90.0, 260.0, 350.0}, {40.0, 150.0, -70.0, 160.0}, {1.5, 1.5, 1.5, 1.5}});
    L.rx.indoor = {0, 0, 0, 0};
    L.center_freq = {3.5e9};
    L.seed = 4711;
    return L;
}

// First difference of two channel lists ("" = equal): names, coefficients and delays of all snapshots, within 'tol' times
// the largest magnitude of each array (the paths may differ in the batches of the GBSM functions and in FMA)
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
            if (!qd_layout_same_data(arma::cube(arma::real(a[c].coeff[s])), arma::cube(arma::real(b[c].coeff[s])), tol) ||
                !qd_layout_same_data(arma::cube(arma::imag(a[c].coeff[s])), arma::cube(arma::imag(b[c].coeff[s])), tol) ||
                !qd_layout_same_data(a[c].delay[s], b[c].delay[s], tol))
                return "coefficients of " + a[c].name;
    }
    return "";
}

// The manual path on a copy of the layout
std::vector<quadriga_lib::channel<double>> manual(quadriga_lib::layout L, const arma::vec &times = {}, const std::string &method = "38.901",
                                                  arma::umat *chan_ind = nullptr)
{
    if (L.links.empty())
        quadriga_lib::init_link_states(L, method);
    return quadriga_lib::get_channels_from_rays(L, quadriga_lib::generate_rays(L), {}, {}, {}, times, 0.5, chan_ind);
}

const std::string stale = "The layout has changed since 'init_link_states': call 'init_link_states' again.";
} // namespace

TEST_CASE("get_channels_layout - input validation")
{
    quadriga_lib::layout L = small();
    auto thr = [&](const quadriga_lib::flag_list &flags, const std::string &method, double overlap, arma::sword seed,
                   const std::string &msg)
    { CHECK(qd_layout_throws([&] { quadriga_lib::get_channels_layout(L, flags, {}, {}, overlap, method, seed); }) == msg); };
    CHECK_NOTHROW(quadriga_lib::get_channels_layout(L));
    thr({"phase", "drift"}, "", 0.5, -1, "Flags 'phase' and 'drift' cannot be combined.");
    thr({}, "", -0.1, -1, "Input 'overlap' must be in [0, 1].");
    thr({}, "38.9", 0.5, -1, "Input 'method' must be '38.901', '38.901_MF', '38.901_LB', '38.901_MF_LB' or 'quadriga'.");
    CHECK(qd_layout_throws([&] { quadriga_lib::get_channels_layout(L, "bogus"); }) ==
          "Input 'flags' has the unknown flag 'bogus'; allowed: 'rays', 'phase', 'drift', 'oxygen', 'nolinkgain', 'all'.");
    L.center_freq.reset();
    thr({}, "", 0.5, -1, "Member 'center_freq' of 'layout' must not be empty; set the simulation frequencies.");
    L = small();
    quadriga_lib::init_link_states(L);
    thr({}, "quadriga", 0.5, -1, "Input 'method' is 'quadriga', but the links of the layout were drawn for '38.901'.");
    thr({}, "", 0.5, 5, "Input 'seed' must be -1 when the links of the layout are filled.");
    CHECK_NOTHROW(quadriga_lib::get_channels_layout(L, {}, {}, {}, 0.5, "38.901"));
}

TEST_CASE("get_channels_layout - empty links: the result of the manual path, the layout unchanged")
{
    quadriga_lib::layout L = small();
    L.pairing = arma::umat{{0, 1, 1}, {0, 2, 3}};
    const quadriga_lib::layout keep = L;
    const arma::vec times = {0.0, 0.25};
    for (const char *method : {"38.901", "quadriga"})
    {
        arma::umat idx, idx_m;
        const auto ch = quadriga_lib::get_channels_layout(L, {}, {}, times, 0.5, method, -1, {}, &idx);
        CHECK(diff(ch, manual(L, times, method, &idx_m)) == "");
        CHECK(qd_layout_same_int(idx, idx_m));
        CHECK(ch.size() == 4); // pairing selects 2 + 1 + 1 channel links
        CHECK(L.links.empty());
        CHECK(L.seed == 4711);
        CHECK(qd_layout_diff(L, keep) == "");
    }
    // A seed argument: the same as a layout with that seed
    quadriga_lib::layout M = L;
    M.seed = 17;
    CHECK(diff(quadriga_lib::get_channels_layout(L, {}, {}, {}, 0.5, "", 17), manual(M)) == "");
    CHECK(diff(quadriga_lib::get_channels_layout(L, {}, {}, {}, 0.5, "", 17), manual(L)) != "");
}

TEST_CASE("get_channels_layout - an empty Tx or Rx side gives empty results")
{
    for (int side = 0; side < 2; ++side)
    {
        quadriga_lib::layout L = small();
        if (side == 0)
            L.tx = quadriga_lib::layout_nodes(), L.rx.scenario = {"UMa", "UMa", "UMa", "UMa"}; // default sides: no nodes
        else
            L.rx = quadriga_lib::layout_nodes();
        CHECK(L.is_valid().empty());
        arma::umat idx;
        CHECK(quadriga_lib::get_channels_layout(L, {}, {}, {}, 0.5, "", -1, {}, &idx).empty());
        CHECK(idx.n_rows == 5);
        CHECK(idx.n_cols == 0);
        quadriga_lib::init_link_states(L);
        CHECK(L.links.n_link() == 0);
        const auto rays = quadriga_lib::generate_rays(L);
        CHECK(rays.empty());
        CHECK(quadriga_lib::get_channels_from_rays(L, rays).empty());
        CHECK(quadriga_lib::get_channels_layout(L).empty());
    }
}

TEST_CASE("get_channels_layout - filled and edited links are used")
{
    // An edited LOS state gives the conf and the hashed seed of the new state: the same rays and channel as a layout
    // whose UT has that state fixed by the exact conf name
    quadriga_lib::layout L = small();
    quadriga_lib::init_link_states(L);
    const auto before = quadriga_lib::get_channels_layout(L);
    const arma::uword los = L.links.los[0];
    L.links.los[0] = 1 - los;
    const auto after = quadriga_lib::get_channels_layout(L);
    CHECK(diff(after, manual(L)) == "");
    CHECK(diff(after, before) != "");
    quadriga_lib::layout M = small();
    M.rx.scenario = {los ? "UMa_NLOS" : "UMa_LOS", "", "", ""};
    quadriga_lib::init_link_states(M);
    const auto fixed = quadriga_lib::get_channels_layout(M);
    REQUIRE(fixed.size() == after.size());
    for (size_t c = 0; c < 2; ++c) // BS1 sectors to UT1 (link 0)
        CHECK(diff({after[c]}, {fixed[c]}) == "");
    // An edited seed is used while the conf is unchanged
    L.links.los[0] = los;
    L.links.gbsm_seed[0] += 1;
    const auto seeded = quadriga_lib::get_channels_layout(L);
    CHECK(diff({seeded[0]}, {before[0]}) != "");
    CHECK(diff({seeded[2]}, {before[2]}) == ""); // BS2 to UT1: other link
    L.links.gbsm_seed[0] -= 1;
    CHECK(diff(quadriga_lib::get_channels_layout(L), before) == "");
}

TEST_CASE("get_channels_layout - stale links throw after each hashed member changes")
{
    using fn = void (*)(quadriga_lib::layout &);
    const std::vector<std::pair<const char *, fn>> hashed = {
        {"tx.pos", [](quadriga_lib::layout &L) { L.tx.pos(1, 2) += 0.5; }},
        {"rx.pos", [](quadriga_lib::layout &L) { L.rx.pos(2, 3) += 0.5; }},
        {"tx.name", [](quadriga_lib::layout &L) { L.tx.name[2] = "BS3"; }},
        {"rx.name", [](quadriga_lib::layout &L) { L.rx.name[1] = "UT9"; }},
        {"tx.sector", [](quadriga_lib::layout &L) { L.tx.sector[2] = 4; }},
        {"rx.sector", [](quadriga_lib::layout &L) { L.rx.sector[0] = 1; }},
        {"center_freq", [](quadriga_lib::layout &L) { L.center_freq = {3.6e9}; }},
        {"tx.seed", [](quadriga_lib::layout &L) { L.tx.seed = {-1, -1, 5}; }},
        {"tx.speed", [](quadriga_lib::layout &L) { L.tx.speed = {0.0, 0.0, 1.0}; }},
        {"tx.scenario", [](quadriga_lib::layout &L) { L.tx.scenario = {"UMi", "UMi", "UMa"}; }},
        {"rx.scenario", [](quadriga_lib::layout &L) { L.rx.scenario = {"", "UMa", "", ""}; }},
        {"rx.indoor", [](quadriga_lib::layout &L) { L.rx.indoor = {0, 1, 0, 0}; }},
        {"rx.floor", [](quadriga_lib::layout &L) { L.rx.floor = {2, -1, -1, -1}; }},
        {"rx.d2d_in", [](quadriga_lib::layout &L) { L.rx.d2d_in = {5.0, arma::datum::nan, arma::datum::nan, arma::datum::nan}; }},
        {"tx.clutter", [](quadriga_lib::layout &L) { L.tx.clutter = arma::mat(3, 3, arma::fill::value(arma::datum::nan)), L.tx.clutter(0, 2) = 5.0; }},
        {"tx.scenpar_override", [](quadriga_lib::layout &L) { L.tx.scenpar_override["SF_sigma"] = {arma::datum::nan, arma::datum::nan, 3.0}; }},
        {"wrap", [](quadriga_lib::layout &L) { L.wrap = arma::mat(arma::vec{2000.0, 0.0}); }}};
    quadriga_lib::layout L0 = small();
    quadriga_lib::init_link_states(L0);
    for (const auto &h : hashed)
    {
        quadriga_lib::layout L = L0;
        h.second(L);
        INFO(h.first);
        REQUIRE(L.is_valid() == "");
        CHECK(qd_layout_throws([&] { quadriga_lib::get_channels_layout(L); }) == stale);
        L.links.reset();
        CHECK_NOTHROW(quadriga_lib::init_link_states(L));
    }
    {
        quadriga_lib::layout L = L0;
        hashed[0].second(L);
        L.links.reset(); // the links are drawn for the call
        CHECK(quadriga_lib::get_channels_layout(L).size() == 12);
    }
    // Not hashed: the layout seed (the links hold their master seed), orientations, pairing and antennas
    quadriga_lib::layout L = L0;
    L.seed = 4712;
    L.tx.orientation(2, 0) += 0.3;
    L.pairing = arma::umat(2, 1, arma::fill::zeros);
    quadriga_lib::set_antenna(L, "omni", {}, "rx");
    CHECK(quadriga_lib::get_channels_layout(L).size() == 2);

    // An override outside the range of its key names the site
    L = L0;
    L.tx.scenpar_override["DS_lambda"] = {-4.0, -4.0, -4.0};
    L.links.reset();
    const std::string msg = qd_layout_throws([&] { quadriga_lib::get_channels_layout(L); });
    CHECK(msg.find("Site '") == 0);
    CHECK(msg.find("': Value of 'DS_lambda' must be finite and >= 0") != std::string::npos);
}

TEST_CASE("get_channels_layout - drift requests scatterers")
{
    quadriga_lib::layout L = small();
    const auto ch = quadriga_lib::get_channels_layout(L, "drift", {}, arma::vec{0.0, 0.1}, 0.5, "38.901");
    REQUIRE(ch.size() == 12);
    CHECK(qd_layout_par<arma::fmat>(ch[0], "fbs_pos").n_cols > 0);
    quadriga_lib::init_link_states(L);
    CHECK(qd_layout_throws([&] { quadriga_lib::get_channels_from_rays(L, quadriga_lib::generate_rays(L), "drift"); })
              .find("solve the scatterers first") != std::string::npos);
}

TEST_CASE("get_channels_layout - dual mobility gives the relative Doppler of both ends")
{
    // The Tx moves at 5 m/s along +y, the Rx at 3 m/s at 30 deg azimuth and 0.2 rad elevation; in the phase mobility the
    // coefficient of each path turns by 2 pi / lambda (r_tx . dTx + r_rx . dRx) per snapshot, with r_tx and r_rx the
    // departure and arrival directions of its ray (TR 38.901 eqs. 7.6-45, 7.6-46 without moving scatterers); NLOS, and
    // LOS with the wrap image (200, 0), which is nearer to the Rx than the site
    const double pi = arma::datum::pi, lambda = 299792458.0 / 3.5e9, dt = 2e-4;
    for (int los = 0; los < 2; ++los)
    {
        quadriga_lib::layout L;
        L.tx = qd_layout_points({"BS"}, {0}, qd_layout_pt(0.0, 0.0, 25.0));
        L.rx = qd_layout_points({"UT"}, {0}, qd_layout_pt(120.0, 60.0, 1.5));
        L.rx.scenario = {los ? "UMa_LOS" : "UMa_NLOS"};
        L.tx.scenpar_override["NumClusters"] = {5.0};
        L.tx.scenpar_override["NumSubPaths"] = {4.0};
        L.tx.scenpar_override["NumClusters_min"] = {0.0};
        L.tx.speed = {5.0}, L.rx.speed = {3.0};
        L.tx.direction = arma::mat(arma::vec{pi / 2.0, 0.0}), L.rx.direction = arma::mat(arma::vec{pi / 6.0, 0.2});
        if (los)
            L.wrap = arma::mat(arma::vec{200.0, 0.0});
        L.center_freq = {3.5e9};
        L.seed = 7;
        quadriga_lib::init_link_states(L);
        CHECK(L.links.image[0] == (los ? 1u : 0u));
        const auto rays = quadriga_lib::generate_rays(L);
        const quadriga_lib::gbsm_rays &y = rays[0][0];
        const auto ch = quadriga_lib::get_channels_from_rays(L, rays, {"rays", "phase"}, {}, {}, arma::vec{0.0, dt});
        REQUIRE(ch.size() == 1);
        const auto &c = ch[0];
        CHECK(std::abs(c.tx_pos(0, 0) - (los ? 200.0 : 0.0)) < 1e-12); // the virtual site
        const arma::vec dtx = c.tx_pos.col(1) - c.tx_pos.col(0), drx = c.rx_pos.col(1) - c.rx_pos.col(0);
        CHECK(std::abs(dtx(1) - 5.0 * dt) < 1e-12);
        CHECK(std::abs(arma::norm(drx) - 3.0 * dt) < 1e-12);
        arma::uword p = 0;
        double worst = 0.0;
        for (arma::uword i = 0; i < y.n_ray(); ++i)
        {
            if (!(y.power(i, 0) > 0.0 || y.path_type(i) <= 1))
                continue;
            const arma::vec rt = {std::cos(y.eod(i)) * std::cos(y.aod(i)), std::cos(y.eod(i)) * std::sin(y.aod(i)), std::sin(y.eod(i))};
            const arma::vec rr = {std::cos(y.eoa(i)) * std::cos(y.aoa(i)), std::cos(y.eoa(i)) * std::sin(y.aoa(i)), std::sin(y.eoa(i))};
            const double expect = 2.0 * pi / lambda * (arma::dot(rt, dtx) + arma::dot(rr, drx));
            const std::complex<double> a = c.coeff[0](0, 0, p), b = c.coeff[1](0, 0, p);
            if (std::abs(a) > 0.0)
                worst = std::max(worst, std::abs(std::remainder(std::arg(b / a) - expect, 2.0 * pi)));
            ++p;
        }
        CHECK(p == c.coeff[0].n_slices);
        CHECK(p > 10);
        CHECK(worst < 1e-9);
    }
}

TEST_CASE("get_channels_layout - a restored copy of the links is used")
{
    // A copy of layout.links stays valid after another realisation (the hash does not contain the layout seed)
    quadriga_lib::layout L = small();
    quadriga_lib::init_link_states(L);
    const quadriga_lib::layout_links A = L.links;
    const auto ra = quadriga_lib::generate_rays(L);
    quadriga_lib::init_link_states(L, "38.901", {}, {}, {}, {}, "", 99);
    CHECK(L.seed == 99);
    CHECK(qd_layout_diff_rays(quadriga_lib::generate_rays(L, 0)[0][0], ra[0][0], 1e-12) != "");
    L.links = A;
    const auto rb = quadriga_lib::generate_rays(L);
    REQUIRE(rb.size() == ra.size());
    for (size_t l = 0; l < ra.size(); ++l)
        CHECK(qd_layout_diff_rays(rb[l][0], ra[l][0], 1e-12) == "");
}

TEST_CASE("get_channels_layout - a layout written with its seeds gives the same link states after reading")
{
    quadriga_lib::layout L = small();
    L.rx.indoor.reset(); // drawn states
    L.tx.seed = {-1, -1, 77};
    quadriga_lib::init_link_states(L);
    qd_layout_files F("get_channels_layout_csv");
    quadriga_lib::layout_csv_write(L, F.path("tx.csv"), F.path("rx.csv"));
    quadriga_lib::layout M = quadriga_lib::layout_csv_read(F.path("tx.csv"), F.path("rx.csv"));
    quadriga_lib::init_link_states(M);
    REQUIRE(M.links.n_link() == L.links.n_link());
    CHECK(arma::all(M.links.los == L.links.los));
    CHECK(arma::all(M.links.indoor == L.links.indoor));
    CHECK(arma::all(M.links.gbsm_seed == L.links.gbsm_seed));
    CHECK(arma::approx_equal(M.links.d2d_in, L.links.d2d_in, "absdiff", 1e-12));
    CHECK(M.links.layout_hash == L.links.layout_hash);
}

TEST_CASE("get_channels_layout - per-band arrays with different ports reach the channel")
{
    quadriga_lib::layout L = small();
    L.center_freq = {3.5e9, 28e9};
    quadriga_lib::set_antenna(L, "3gpp", {{"panel", {2, 1, 1, 1}}}, {}, {}, 3.5e9);
    quadriga_lib::set_antenna(L, "3gpp", {{"panel", {4, 1, 1, 1}}}, {}, {}, 28e9);
    arma::umat idx;
    const auto ch = quadriga_lib::get_channels_layout(L, {}, {}, {}, 0.5, "", -1, {}, &idx);
    REQUIRE(ch.size() == 24);
    for (size_t c = 0; c < ch.size(); ++c)
    {
        CHECK(ch[c].n_tx() == (idx(2, c) == 0 ? 2 : 4));
        CHECK(ch[c].n_rx() == 2); // generic antenna
    }
}

TEST_CASE("get_channels_layout - parallel and serial runs agree")
{
    // 8 links in at least 4 groups (exact conf names per UT), 12 channels: above the size limits of all parallel loops
    quadriga_lib::layout L = small();
    L.rx.scenario = {"UMa_LOS", "UMa_NLOS", "UMa_LOS_O2I", "UMa_NLOS_O2I"};
    L.rx.indoor.reset();
    L.rx.speed = {0.0, 1.0, 0.0, 2.0};
    const arma::vec times = {0.0, 0.5};
    const auto par = quadriga_lib::get_channels_layout(L, {}, {}, times);
#ifdef _OPENMP
    const int n = omp_get_max_threads();
    omp_set_num_threads(1);
    const auto ser = quadriga_lib::get_channels_layout(L, {}, {}, times);
    omp_set_num_threads(n);
    CHECK(diff(par, ser, 1e-12) == "");
#endif
    CHECK(par.size() == 12);
}

TEST_CASE("get_channels_layout - batches keep the segments of a track together")
{
    // 129 terminals with a two-row track whose second row starts a segment (UMa_LOS, then UMa_NLOS), one site: 258
    // links in groups by conf, so that a batch of 256 links would cut a pair; the one call equals the manual path, also in
    // the index, whose link row is mapped back from both batches
    quadriga_lib::layout L = small();
    L.tx = qd_layout_points({"BS1"}, {0}, arma::mat(arma::vec{0.0, 0.0, 25.0}));
    L.tx.scenario = {"UMa"};
    L.tx.scenpar_override["NumClusters"] = {5.0};
    L.tx.scenpar_override["NumSubPaths"] = {4.0};
    L.tx.scenpar_override["NumClusters_min"] = {0.0};
    std::vector<arma::mat> tracks;
    for (arma::uword i = 0; i < 129; ++i)
    {
        const double a = 0.05 * (double)i, r = 60.0 + 3.0 * (double)i;
        tracks.push_back(arma::mat{{r * std::cos(a), r * std::cos(a) + 2.0}, {r * std::sin(a), r * std::sin(a)}, {1.5, 1.5}});
    }
    L.rx = qd_layout_nodes_from(tracks);
    L.rx.scenario.clear();
    for (arma::uword i = 0; i < 129; ++i)
        L.rx.scenario.push_back("UMa_LOS"), L.rx.scenario.push_back("UMa_NLOS");
    quadriga_lib::init_link_states(L);
    REQUIRE(L.links.n_link() == 258);
    arma::umat idx, idx_manual;
    CHECK(diff(quadriga_lib::get_channels_layout(L, {}, {}, {}, 0.5, "", -1, {}, &idx), manual(L, {}, "38.901", &idx_manual)) == "");
    CHECK(qd_layout_same_int(idx, idx_manual));
}

TEST_CASE("get_channels_from_rays - the O2I loss of a car is drawn per vehicle")
{
    // A UT on a 200 m track (21 rows 10 m apart along x, 1 m/s) from (100, 20, 1.5), BS at (0, 0, 25), UMa. A car UT
    // (indoor 2) has the links and rays of the same UT outdoors (the outdoor conf, TR 38.901 clause 7.4.3.2), so the
    // power ratio of the two channels at each snapshot is the car loss alone: one value per UT (TR 38.901 eq. 7.4-4),
    // here constant along the track, while the path loss changes. A building UT (indoor 1) with the low-loss and with the
    // high-loss model (Table 7.4.3-2: sigma_P 4.4 dB and 6.5 dB) has a power ratio that follows the deviation at each
    // snapshot, which varies along the track (correlation distance 10 m of the O2I fields)
    quadriga_lib::layout L;
    L.tx = qd_layout_points({"BS1"}, {0}, arma::mat(arma::vec{0.0, 0.0, 25.0}));
    L.tx.scenario = {"UMa"};
    L.tx.scenpar_override["NumClusters"] = {5.0}, L.tx.scenpar_override["NumSubPaths"] = {4.0}, L.tx.scenpar_override["NumClusters_min"] = {0.0};
    arma::mat R(3, 21);
    for (arma::uword i = 0; i < 21; ++i)
        R(0, i) = 100.0 + 10.0 * (double)i, R(1, i) = 20.0, R(2, i) = 1.5;
    L.rx = qd_layout_nodes_from({R});
    L.rx.speed.ones(21);
    L.center_freq = {3.5e9};
    L.seed = 31;
    auto power_dB = [](const quadriga_lib::layout &X)
    {
        quadriga_lib::layout Y = X;
        const auto C = quadriga_lib::get_channels_from_rays(Y, quadriga_lib::generate_rays(Y));
        REQUIRE(C.size() == 1);
        REQUIRE(C[0].n_snap() == 21);
        arma::vec p(21);
        for (arma::uword s = 0; s < 21; ++s)
            p[s] = 10.0 * std::log10(arma::accu(arma::square(arma::real(C[0].coeff[s])) + arma::square(arma::imag(C[0].coeff[s]))));
        return p;
    };
    auto with_state = [&](int indoor)
    {
        quadriga_lib::layout X = L;
        X.rx.indoor.set_size(21);
        X.rx.indoor.fill(indoor);
        quadriga_lib::init_link_states(X);
        return X;
    };

    const quadriga_lib::layout O = with_state(0), V = with_state(2);
    REQUIRE(O.links.n_link() == 1);
    REQUIRE(V.links.conf_names == O.links.conf_names);
    REQUIRE(arma::all(V.links.gbsm_seed == O.links.gbsm_seed));
    const arma::vec p_out = power_dB(O), car = p_out - power_dB(V);
    CHECK(car.max() - car.min() < 1.0e-9);
    CHECK(std::abs(p_out[0] - p_out[20]) > 3.0); // The path loss changes along the track

    quadriga_lib::layout B_low = with_state(1), B_high = B_low;
    B_low.links.o2i_model = {0}, B_high.links.o2i_model = {1};
    const arma::vec building = power_dB(B_low) - power_dB(B_high);
    CHECK(building.max() - building.min() > 1.0);
}

TEST_CASE("get_channels_from_rays - nolinkgain leaves out the link gain")
{
    // Oracle: the link gain is one factor 10^(G / 20) per snapshot on all coefficients of a channel, G from its par_data
    quadriga_lib::layout L = small();
    quadriga_lib::init_link_states(L);
    const auto rays = quadriga_lib::generate_rays(L);
    const auto on = quadriga_lib::get_channels_from_rays(L, rays);
    const auto off = quadriga_lib::get_channels_from_rays(L, rays, "nolinkgain");
    REQUIRE(on.size() == off.size());
    for (size_t c = 0; c < on.size(); ++c)
    {
        const arma::vec g_on = qd_layout_par<arma::vec>(on[c], "link_gain_dB"), g_off = qd_layout_par<arma::vec>(off[c], "link_gain_dB");
        CHECK(arma::all(g_on < -40.0));
        CHECK(arma::all(g_off == 0.0));
        for (size_t s = 0; s < on[c].coeff.size(); ++s)
        {
            const double a = std::pow(10.0, g_on[s] / 20.0);
            const arma::cube off_re = arma::real(off[c].coeff[s]), off_im = arma::imag(off[c].coeff[s]);
            const arma::cube on_re = arma::real(on[c].coeff[s]), on_im = arma::imag(on[c].coeff[s]);
            CHECK(arma::approx_equal(off_re * a, on_re, "absdiff", 1e-12 * arma::abs(on_re).max()));
            CHECK(arma::approx_equal(off_im * a, on_im, "absdiff", 1e-12 * arma::abs(on_im).max()));
            CHECK(arma::approx_equal(off[c].delay[s], on[c].delay[s], "absdiff", 1e-18));
        }
    }
    // The one call passes the switch on
    CHECK(diff(quadriga_lib::get_channels_layout(L, "nolinkgain"), off) == "");
}

TEST_CASE("get_channels_layout - i_tx_node gives the channels of the manual path and of the call with all Tx nodes")
{
    const arma::uvec tx_node = {3, 0, 4}; // UT1: BS2:1, UT2: BS1:0, UT3: BS1:2
    for (const char *method : {"38.901", "quadriga"})
        for (int paired = 0; paired < 2; ++paired)
        {
            quadriga_lib::layout L = qd_layout_sectors();
            if (paired) // UT1 with both sites, UT2 with its site, UT3 without pairs
                L.pairing = arma::umat{{0, 1, 0}, {0, 0, 1}};
            quadriga_lib::layout K = L; // with links
            quadriga_lib::init_link_states(K, method);
            arma::umat idx_all, idx, idx_ref, idx_manual;
            const auto all = quadriga_lib::get_channels_layout(L, {}, {}, {}, 0.5, method, -1, {}, &idx_all);
            const auto ref = qd_layout_serving(L, all, idx_all, tx_node, idx_ref);
            REQUIRE(ref.size() == (paired ? 6u : 8u));
            const auto man = quadriga_lib::get_channels_from_rays(K, quadriga_lib::generate_rays(K), {}, {}, tx_node, {}, 0.5, &idx_manual);
            for (const quadriga_lib::layout *X : {&L, &K}) // empty and filled links
            {
                const auto ch = quadriga_lib::get_channels_layout(*X, {}, tx_node, {}, 0.5, method, -1, {}, &idx);
                CHECK(qd_layout_diff_channels(ch, ref) == "");
                CHECK(qd_layout_diff_channels(ch, man) == "");
                CHECK(qd_layout_same_int(idx, idx_ref));
                CHECK(qd_layout_same_int(idx, idx_manual));
            }
            if (!paired) // A hand-typed list
                CHECK(qd_layout_diff_channels(quadriga_lib::get_channels_layout(K, {}, {3, 0, 4}, {}, 0.5, method), ref) == "");
        }
}

TEST_CASE("get_channels_layout - i_tx_node on a track with two segments and all options")
{
    // Other values than the default for the options
    quadriga_lib::layout L = qd_layout_sector_tracks(3.5e9);
    quadriga_lib::init_link_states(L);
    const arma::vec times = arma::regspace(0.0, 0.5, 7.0);
    const arma::uvec tx_node = {4, 1};
    arma::umat idx_all, idx, idx_ref;
    const auto all = quadriga_lib::get_channels_layout(L, {"nolinkgain", "rays", "drift"}, {}, times, 0.25, "", -1, {}, &idx_all);
    const auto man = quadriga_lib::get_channels_from_rays(L, quadriga_lib::generate_rays(L, {}, "scatterers"), {"nolinkgain", "rays", "drift"}, {}, tx_node, times, 0.25);
    auto call = [&](const char *output, const char *mobility, double overlap, bool pathloss)
    { return quadriga_lib::get_channels_layout(L, qdt_flags({{"nolinkgain", !pathloss}, {"rays", output == "rays"}, {"phase", mobility == "phase"}, {"drift", mobility == "drift"}}), tx_node, times, overlap, "", -1, {}, &idx); };
    const auto ch = call("rays", "drift", 0.25, false);
    REQUIRE(ch.size() == 2);
    CHECK(ch[0].n_snap() == 15);
    CHECK(qd_layout_diff_channels(ch, qd_layout_serving(L, all, idx_all, tx_node, idx_ref)) == "");
    CHECK(qd_layout_diff_channels(ch, man) == "");
    CHECK(qd_layout_same_int(idx, idx_ref));
    CHECK(qd_layout_diff_channels(ch, call("taps", "drift", 0.25, false)) != "");
    CHECK(qd_layout_diff_channels(ch, call("rays", "phase", 0.25, false)) != "");
    CHECK(qd_layout_diff_channels(ch, call("rays", "drift", 0.5, false)) != "");
    CHECK(qd_layout_diff_channels(ch, call("rays", "drift", 0.25, true)) != "");
}

TEST_CASE("get_channels_layout - chan_ind: the serving Tx node, the flag all and the link of the first segment")
{
    // Row 4 is the entry of i_tx_node for the terminal of the Rx node (UT1 has two Rx nodes), the number of Tx nodes
    // without i_tx_node; with "all", the channels and rows 0 to 3 are those of the call without i_tx_node, without it the
    // serving channels as before. Row 3 is the link of the site of the Tx node and the terminal of the Rx node at the first
    // segment that holds a snapshot, also with the links drawn in the call (the links of init_link_states)
    const arma::uvec tx_node = {3, 0, 4}; // UT1: BS2:1, UT2: BS1:0, UT3: BS1:2
    quadriga_lib::layout L = qd_layout_sectors(), K = L;
    quadriga_lib::init_link_states(K);
    const auto rays = quadriga_lib::generate_rays(K);
    const qd_layout_site_list site = qd_layout_sites(K.tx), term = qd_layout_sites(K.rx);
    auto terminal = [&](arma::uword rx)
    { return (arma::uword)(std::find(term.name.begin(), term.name.end(), K.rx.name[rx]) - term.name.begin()); };
    auto site_of = [&](arma::uword tx)
    {
        arma::uword s = 0;
        while (std::find(site.nodes[s].begin(), site.nodes[s].end(), tx) == site.nodes[s].end())
            ++s;
        return s;
    };
    arma::umat idx_none, idx, idx_drawn;
    const auto none = quadriga_lib::get_channels_from_rays(K, rays, {}, {}, {}, {}, 0.5, &idx_none);
    REQUIRE(none.size() == 40); // 5 Tx nodes, 4 Rx nodes, 2 frequencies
    REQUIRE(idx_none.n_rows == 5);
    for (arma::uword c = 0; c < idx_none.n_cols; ++c)
    {
        const arma::uword l = idx_none(3, c);
        REQUIRE(l < K.links.n_link());
        CHECK(K.links.i_tx[l] == site_of(idx_none(0, c)));
        CHECK(K.links.i_rx[l] == terminal(idx_none(1, c)));
        CHECK(idx_none(4, c) == 5);
    }
    quadriga_lib::get_channels_layout(L, {}, {}, {}, 0.5, "", -1, {}, &idx_drawn);
    CHECK(qd_layout_same_int(idx_drawn, idx_none));
    for (int layout_call = 0; layout_call < 2; ++layout_call)
    {
        auto call = [&](const quadriga_lib::flag_list &flags)
        {
            return layout_call ? quadriga_lib::get_channels_layout(K, flags, tx_node, {}, 0.5, "", -1, {}, &idx)
                               : quadriga_lib::get_channels_from_rays(K, rays, flags, {}, tx_node, {}, 0.5, &idx);
        };
        CHECK(qd_layout_diff_channels(call("all"), none) == "");
        REQUIRE(idx.n_rows == 5);
        REQUIRE(idx.n_cols == 40);
        CHECK(qd_layout_same_int(arma::umat(idx.rows(0, 3)), arma::umat(idx_none.rows(0, 3))));
        for (arma::uword c = 0; c < idx.n_cols; ++c)
            CHECK(idx(4, c) == tx_node[terminal(idx(1, c))]);
        REQUIRE(call({}).size() == 8);
        for (arma::uword c = 0; c < idx.n_cols; ++c)
            CHECK((idx(0, c) == tx_node[terminal(idx(1, c))] && idx(4, c) == idx(0, c)));
    }

    // Two segments (rows 0-3 and 4-7): row 3 names the link of the first one, or of the second when 'times' skip the first
    quadriga_lib::layout T = qd_layout_sector_tracks(3.5e9);
    quadriga_lib::init_link_states(T);
    const auto rays_t = quadriga_lib::generate_rays(T);
    for (int skip = 0; skip < 2; ++skip)
    {
        const arma::vec times = skip ? arma::regspace(4.0, 1.0, 7.0) : arma::regspace(0.0, 1.0, 7.0);
        arma::umat idx_t, idx_r;
        quadriga_lib::get_channels_layout(T, {}, {}, times, 0.5, "", -1, {}, &idx_t);
        quadriga_lib::get_channels_from_rays(T, rays_t, {}, {}, {}, times, 0.5, &idx_r);
        REQUIRE(idx_t.n_rows == 5);
        REQUIRE(idx_t.n_cols == 10);
        CHECK(qd_layout_same_int(idx_t, idx_r));
        const qd_layout_site_list tt = qd_layout_sites(T.rx);
        for (arma::uword c = 0; c < idx_t.n_cols; ++c)
        {
            const arma::uword l = idx_t(3, c);
            REQUIRE(l < T.links.n_link());
            CHECK(T.links.i_segment[l] == (arma::uword)skip);
            CHECK(T.links.i_tx[l] == site_of(idx_t(0, c)));
            CHECK(tt.name[T.links.i_rx[l]] == T.rx.name[idx_t(1, c)]);
        }
    }
}

TEST_CASE("get_channels_layout - oxygen gives the channels of the manual path, with and without the link gain")
{
    // 3.5 GHz (no loss) and 60 GHz (15 dB/km), serving sectors: the channels with and without the loss differ at 60 GHz
    // only; off by default
    quadriga_lib::layout L = qd_layout_sectors();
    L.center_freq = {3.5e9, 60.0e9};
    const arma::uvec tx_node = {3, 0, 4};
    for (const char *method : {"38.901", "quadriga"})
    {
        quadriga_lib::layout K = L; // with links
        quadriga_lib::init_link_states(K, method);
        const auto rays = quadriga_lib::generate_rays(K);
        for (bool pathloss : {true, false})
        {
            auto manual_o2 = [&](bool oxygen)
            {
                return quadriga_lib::get_channels_from_rays(K, rays, qdt_flags({{"oxygen", oxygen}, {"nolinkgain", !pathloss}}), {}, tx_node);
            };
            const auto off = manual_o2(false), on = manual_o2(true);
            REQUIRE(on.size() == 8); // 4 Rx nodes at 2 frequencies
            for (const quadriga_lib::layout *X : {&L, &K}) // empty and filled links
            {
                CHECK(qd_layout_diff_channels(quadriga_lib::get_channels_layout(*X, qdt_flags({{"nolinkgain", !pathloss}}), tx_node, {}, 0.5, method), off) == "");
                CHECK(qd_layout_diff_channels(quadriga_lib::get_channels_layout(*X, qdt_flags({{"oxygen", true}, {"nolinkgain", !pathloss}}), tx_node, {}, 0.5, method), on) == "");
            }
            for (size_t c = 0; c < 8; ++c)
                CHECK((qd_layout_diff_channels({on[c]}, {off[c]}) == "") == (c < 4));
        }
    }
}

TEST_CASE("get_channels_layout - oxygen on a track with two segments, all Tx nodes")
{
    quadriga_lib::layout L = qd_layout_sector_tracks(60.0e9);
    quadriga_lib::init_link_states(L);
    const auto rays = quadriga_lib::generate_rays(L, {}, "scatterers");
    auto manual_o2 = [&](bool oxygen)
    { return quadriga_lib::get_channels_from_rays(L, rays, qdt_flags({{"rays", true}, {"drift", true}, {"oxygen", oxygen}})); };
    const auto ch = quadriga_lib::get_channels_layout(L, {"oxygen", "rays", "drift"});
    REQUIRE(ch.size() == 10);
    CHECK(qd_layout_diff_channels(ch, manual_o2(true)) == "");
    CHECK(qd_layout_diff_channels(ch, manual_o2(false)) != "");
}

TEST_CASE("get_channels_layout - errors of i_tx_node, with and without link states")
{
    quadriga_lib::layout L = qd_layout_sectors();
    L.pairing = arma::umat{{0, 0, 0}, {0, 1, 2}}; // UT1 is linked to BS1 only
    for (int filled = 0; filled < 2; ++filled)
    {
        auto thr = [&](const arma::uvec &tx_node)
        { return qd_layout_throws([&] { quadriga_lib::get_channels_layout(L, {}, tx_node); }); };
        CHECK(thr({3, 0, 4}) == "Terminal 'UT1': 'pairing' of the layout does not link it to the site 'BS2' of its Tx node in 'i_tx_node'.");
        CHECK(thr({2, 0, 1}) == "Terminal 'UT3': 'pairing' of the layout does not link it to the site 'BS2' of its Tx node in 'i_tx_node'.");
        CHECK(thr({2, 0}) == "Input 'i_tx_node' must be empty or have one entry per Rx terminal.");
        CHECK(thr({2, 0, 4, 4}) == "Input 'i_tx_node' must be empty or have one entry per Rx terminal.");
        CHECK(thr({2, 0, 5}) == "Entry 2: Input 'i_tx_node' must be the index of a Tx node.");
        CHECK(qd_layout_throws([&] { quadriga_lib::get_channels_layout(L, "all", arma::uvec{3, 0, 4}); }) ==
              "Terminal 'UT1': 'pairing' of the layout does not link it to the site 'BS2' of its Tx node in 'i_tx_node'."); // also with "all"
        quadriga_lib::init_link_states(L);
    }
    CHECK(qd_layout_throws([&] { quadriga_lib::get_channels_from_rays(L, quadriga_lib::generate_rays(L), "all", {}, arma::uvec{3, 0, 4}); }) ==
          "Terminal 'UT1': 'pairing' of the layout does not link it to the site 'BS2' of its Tx node in 'i_tx_node'.");
}

namespace
{
// One UMa site and one UT on a five-row track at 1 m/s (row times 0 to 4 s), LOS by name; small random sets
quadriga_lib::layout screen_layout()
{
    quadriga_lib::layout L;
    L.tx = qd_layout_points({"BS"}, {0}, arma::mat(arma::vec{0.0, 0.0, 25.0}));
    L.tx.scenario = {"UMa"};
    L.tx.scenpar_override["NumClusters"] = {5.0};
    L.tx.scenpar_override["NumSubPaths"] = {4.0};
    L.tx.scenpar_override["NumClusters_min"] = {0.0};
    L.rx = qd_layout_nodes_from({arma::mat{{60.0, 60.0, 60.0, 60.0, 60.0}, {-2.0, -1.0, 0.0, 1.0, 2.0}, {1.5, 1.5, 1.5, 1.5, 1.5}}});
    L.rx.speed = arma::vec(5, arma::fill::ones);
    L.rx.scenario = {"UMa_LOS", "UMa_LOS", "UMa_LOS", "UMa_LOS", "UMa_LOS"};
    L.rx.indoor = arma::s32_vec(5, arma::fill::zeros);
    L.center_freq = {28.0e9};
    L.seed = 815;
    return L;
}

// A tall screen that moves across the LOS ray (0.5 m/s along y) and a static wide one beside the UT
quadriga_lib::layout_screens two_screens()
{
    quadriga_lib::layout_screens S;
    S.pos = arma::mat{{57.0, 58.0}, {-1.0, 4.0}, {1.5, 1.0}};
    S.size = arma::mat{{1.0, 4.8}, {4.0, 2.0}};
    S.speed = {0.5, 0.0};
    S.direction = {1.5707963267948966, 0.0};
    return S;
}

// Per path and snapshot, path_gain with screens / path_gain without = 10^(-loss / 10), the loss from screen_loss with
// the paths of the channel without screens (screens do not move the paths); 'lbs': use the LBS of the channel
// ("drift") or of the kept rays ('rays'), else the plane wave
void check_screen_gains(const quadriga_lib::channel<double> &c0, const quadriga_lib::channel<double> &c1, const quadriga_lib::layout_screens &S,
                        const arma::vec &times, const arma::mat *lbs_rays = nullptr)
{
    const arma::u32_vec type = qd_layout_par<arma::u32_vec>(c0, "path_type");
    REQUIRE(c0.path_gain.size() == times.n_elem);
    double max_loss = 0.0;
    for (size_t t = 0; t < c0.path_gain.size(); ++t)
    {
        arma::mat P = S.pos;
        for (arma::uword s = 0; s < S.n_screen(); ++s)
            P(0, s) += S.speed(s) * times(t) * std::cos(S.direction(s)), P(1, s) += S.speed(s) * times(t) * std::sin(S.direction(s));
        const arma::mat &A = c0.path_angles[t];
        const arma::mat lbs = !c0.lbs_pos.empty() ? c0.lbs_pos[t] : lbs_rays != nullptr ? *lbs_rays : arma::mat();
        const arma::mat loss = quadriga_lib::screen_loss(c0.center_freq, c0.tx_pos.col(t), c0.rx_pos.col(t), A.col(2), A.col(3), P, S.size, type, lbs);
        max_loss = std::max(max_loss, loss.max());
        const arma::vec expected = c0.path_gain[t] % arma::exp10(-0.1 * loss.col(0));
        CHECK(arma::approx_equal(c1.path_gain[t], expected, "reldiff", 1e-10));
    }
    CHECK(max_loss > 3.0); // the screens block
}
} // namespace

TEST_CASE("get_channels_layout - screens: the loss of screen_loss on each path, moving with the row times")
{
    quadriga_lib::layout L = screen_layout();
    quadriga_lib::init_link_states(L);
    const arma::vec times = {0.0, 1.0, 2.0, 3.0, 4.0};
    for (const char *mob : {"phase", "drift"})
    {
        const std::vector<std::string> flags = {"rays", mob};
        const auto c0 = quadriga_lib::get_channels_layout(L, flags);
        quadriga_lib::layout Ls = L;
        Ls.screens = two_screens();
        const auto c1 = quadriga_lib::get_channels_layout(Ls, flags);
        REQUIRE(c0.size() == 1);
        REQUIRE(c1.size() == 1);
        check_screen_gains(c0[0], c1[0], Ls.screens, times);
    }
}

TEST_CASE("get_channels_from_rays - screens: LBS of the rays in phase, given times, range, taps and two segments")
{
    quadriga_lib::layout L = screen_layout();
    quadriga_lib::init_link_states(L);
    const auto rays = quadriga_lib::generate_rays(L, {}, "scatterers");
    quadriga_lib::layout Ls = L;
    Ls.screens = two_screens();

    // "phase" with scatterers: the LBS of the kept rays; given times move the screens
    const arma::vec times = {0.0, 0.7, 1.9, 3.2};
    const auto c0 = quadriga_lib::get_channels_from_rays(L, rays, {"rays", "phase"}, {}, {}, times);
    const auto c1 = quadriga_lib::get_channels_from_rays(Ls, rays, {"rays", "phase"}, {}, {}, times);
    const quadriga_lib::gbsm_rays &y = rays[0][0];
    std::vector<arma::uword> kept;
    for (arma::uword i = 0; i < y.n_ray(); ++i)
        if (y.path_type(i) != 2 || y.power(i, 0) > 0.0)
            kept.push_back(i);
    const arma::mat lbs = y.lbs_pos.cols(arma::uvec(kept));
    check_screen_gains(c0[0], c1[0], Ls.screens, times, &lbs);

    // A range shorter than the distance of the screens gives the channels without screens; Inf those with all screens
    quadriga_lib::layout Lr = Ls;
    Lr.screens.range = {0.5, 0.5};
    CHECK(diff(quadriga_lib::get_channels_from_rays(Lr, rays, "drift"), quadriga_lib::get_channels_from_rays(L, rays, "drift")) == "");
    Lr.screens.range = {arma::datum::inf, arma::datum::inf};
    CHECK(diff(quadriga_lib::get_channels_from_rays(Lr, rays, "drift"), quadriga_lib::get_channels_from_rays(Ls, rays, "drift")) == "");
    // Only the first screen in range at the first row: the loss of that screen alone
    Lr.screens.range = {4.0, 0.5};
    quadriga_lib::layout L1 = L;
    L1.screens = two_screens();
    L1.screens.pos = L1.screens.pos.col(0), L1.screens.size = L1.screens.size.col(0);
    L1.screens.speed = {0.5}, L1.screens.direction = {L1.screens.direction(0)};
    const auto a = quadriga_lib::get_channels_from_rays(Lr, rays, {"rays", "drift"}, {}, {}, arma::vec{0.0});
    const auto b = quadriga_lib::get_channels_from_rays(L1, rays, {"rays", "drift"}, {}, {}, arma::vec{0.0});
    CHECK(arma::approx_equal(a[0].path_gain[0], b[0].path_gain[0], "reldiff", 1e-12));

    // Two segments (LOS, then NLOS) with taps and the cross-fade: the screens lower the power of every snapshot, and the
    // call equals the manual path
    quadriga_lib::layout T2 = screen_layout();
    T2.rx.scenario = {"UMa_LOS", "UMa_LOS", "UMa_NLOS", "UMa_NLOS", "UMa_NLOS"};
    quadriga_lib::init_link_states(T2);
    REQUIRE(T2.links.n_link() == 2);
    quadriga_lib::layout T2s = T2;
    T2s.screens = two_screens();
    const auto t0 = quadriga_lib::get_channels_layout(T2);
    const auto t1 = quadriga_lib::get_channels_layout(T2s);
    CHECK(diff(t1, manual(T2s)) == "");
    REQUIRE(t0[0].coeff.size() == 5);
    for (size_t s = 0; s < 5; ++s)
        CHECK(arma::accu(arma::square(arma::abs(t1[0].coeff[s]))) < arma::accu(arma::square(arma::abs(t0[0].coeff[s]))));
}

TEST_CASE("layout - screens: validity")
{
    quadriga_lib::layout L = screen_layout();
    CHECK(L.is_valid() == "");
    L.screens = two_screens();
    CHECK(L.is_valid() == "");
    CHECK(L.screens.n_screen() == 2);
    auto msg = [&](auto f)
    {
        quadriga_lib::layout M = L;
        f(M.screens);
        return M.is_valid();
    };
    using S = quadriga_lib::layout_screens;
    CHECK(msg([](S &s) { s.pos = s.pos.rows(0, 1); }) == "screens: Member 'pos' must have 3 rows.");
    CHECK(msg([](S &s) { s.size = s.size.col(0); }) == "screens: Member 'size' must have 2 rows and one column per screen.");
    CHECK(msg([](S &s) { s.speed = {1.0}; }) == "screens: Member 'speed' must be empty or have one entry per screen.");
    CHECK(msg([](S &s) { s.range = {1.0, 2.0, 3.0}; }) == "screens: Member 'range' must be empty or have one entry per screen.");
    CHECK(msg([](S &s) { s.pos(0, 1) = arma::datum::nan; }) == "screens: Member 'pos' must be finite.");
    CHECK(msg([](S &s) { s.size(1, 0) = 0.0; }) == "screens: Member 'size' must be finite and > 0.");
    CHECK(msg([](S &s) { s.speed = {-1.0, 0.0}; }) == "screens: Member 'speed' must be finite and >= 0.");
    CHECK(msg([](S &s) { s.direction = {arma::datum::inf, 0.0}; }) == "screens: Member 'direction' must be finite.");
    CHECK(msg([](S &s) { s.range = {0.0, arma::datum::inf}; }) == "screens: Member 'range' must be > 0 (Inf allowed).");
    CHECK(msg([](S &s) { s.range = {arma::datum::nan, 1.0}; }) == "screens: Member 'range' must be > 0 (Inf allowed).");
    CHECK(msg([](S &s) { s = S(); }) == "");
    CHECK(qd_layout_throws([&] { quadriga_lib::layout M = L; M.screens.size(0, 0) = -1.0; quadriga_lib::get_channels_layout(M); }) ==
          "Input 'layout' is not valid: screens: Member 'size' must be finite and > 0.");
}

TEST_CASE("get_channels_layout - screens: the cross-fade of two segments equals crossfade_segments of the screened segments")
{
    // Isotropic antennas at both ends, so that the ray statistics of the ramp equal the channels; two NLOS segments
    // (UMa_NLOS, then UMi_NLOS), no link gain; ramp of one snapshot at row 2. Oracle: gbsm_channel per segment over its
    // snapshots with ray_loss_dB from screen_loss (screens at the row times), joined by crossfade_segments
    quadriga_lib::layout L = screen_layout();
    L.rx.scenario = {"UMa_NLOS", "UMa_NLOS", "UMi_NLOS", "UMi_NLOS", "UMi_NLOS"};
    quadriga_lib::set_antenna(L, "iso");
    quadriga_lib::set_antenna(L, "iso", {}, "rx");
    L.screens = two_screens();
    L.screens.pos(0, 0) = 58.5, L.screens.pos(1, 0) = 0.0, L.screens.size(1, 0) = 1.0; // a low screen next to the track
    quadriga_lib::init_link_states(L);
    REQUIRE(L.links.n_link() == 2);
    const auto rays = quadriga_lib::generate_rays(L);
    const auto iso = quadriga_lib::generate_antenna<double>("iso", NAN, 28.0e9);
    const arma::mat R = L.rx.pos, T = arma::repmat(L.tx.pos.col(0), 1, 5);
    std::vector<quadriga_lib::channel<double>> seg(2);
    for (arma::uword q = 0; q < 2; ++q)
    {
        const arma::uword l = L.links.i_segment[0] == q ? 0 : 1, a = q == 0 ? 0 : 2, b = q == 0 ? 2 : 4;
        const quadriga_lib::gbsm_rays &y = rays[l][0];
        arma::mat loss(y.n_ray(), b - a + 1);
        for (arma::uword s = a; s <= b; ++s)
        {
            arma::mat P = L.screens.pos;
            for (arma::uword k = 0; k < P.n_cols; ++k)
                P(0, k) += L.screens.speed(k) * (double)s * std::cos(L.screens.direction(k)), P(1, k) += L.screens.speed(k) * (double)s * std::sin(L.screens.direction(k));
            loss.col(s - a) = quadriga_lib::screen_loss(y.center_freq, T.col(s), R.col(s), y.aoa, y.eoa, P, L.screens.size, y.path_type).col(0);
        }
        seg[q] = quadriga_lib::gbsm_channel(iso, iso, y, {"rays", "phase"}, 0, {}, T.cols(a, b), R.cols(a, b), {}, {}, {}, loss);
    }
    const quadriga_lib::channel<double> oracle = quadriga_lib::crossfade_segments(seg, "rays", arma::uvec{0, 1});
    const auto c = quadriga_lib::get_channels_layout(L, {"rays", "phase", "nolinkgain"});
    REQUIRE(c.size() == 1);
    REQUIRE(c[0].n_snap() == oracle.n_snap());
    for (arma::uword s = 0; s < oracle.n_snap(); ++s)
    {
        CHECK(arma::approx_equal(c[0].path_gain[s], oracle.path_gain[s], "reldiff", 1e-9));
        CHECK(arma::approx_equal(arma::abs(arma::vectorise(c[0].coeff[s])), arma::abs(arma::vectorise(oracle.coeff[s])), "absdiff", 1e-9 * arma::abs(oracle.coeff[s]).max()));
    }
}

TEST_CASE("get_channels_from_rays - screens: two frequencies, a track on the Tx side only, invalid screens")
{
    // Two frequencies (TR method, rays per frequency): each channel has the loss at its own frequency
    quadriga_lib::layout L = screen_layout();
    L.center_freq = {3.5e9, 28.0e9};
    quadriga_lib::init_link_states(L);
    const arma::vec times = {0.0, 1.0, 2.0, 3.0, 4.0};
    quadriga_lib::layout Ls = L;
    Ls.screens = two_screens();
    for (const char *mob : {"phase", "drift"})
    {
        const auto c0 = quadriga_lib::get_channels_layout(L, {"rays", mob});
        const auto c1 = quadriga_lib::get_channels_layout(Ls, {"rays", mob});
        REQUIRE(c0.size() == 2);
        for (size_t k = 0; k < 2; ++k)
            check_screen_gains(c0[k], c1[k], Ls.screens, times);
    }

    // The Tx moves along a track at 1 m/s (row times 0 to 4 s), the UT stands: the snapshots take the Tx row times
    quadriga_lib::layout T = screen_layout();
    T.tx = qd_layout_nodes_from({arma::mat{{0.0, 0.0, 0.0, 0.0, 0.0}, {-2.0, -1.0, 0.0, 1.0, 2.0}, {25.0, 25.0, 25.0, 25.0, 25.0}}});
    T.tx.scenario = {"UMa", "UMa", "UMa", "UMa", "UMa"};
    T.tx.speed = arma::vec(5, arma::fill::ones);
    T.tx.scenpar_override = L.tx.scenpar_override;
    T.rx = qd_layout_points({"UT"}, {0}, arma::mat(arma::vec{60.0, 0.0, 1.5}));
    T.rx.scenario = {"UMa_LOS"};
    T.rx.indoor = {0};
    quadriga_lib::init_link_states(T);
    quadriga_lib::layout Ts = T;
    Ts.screens = two_screens();
    const auto d0 = quadriga_lib::get_channels_layout(T, {"rays", "phase"});
    const auto d1 = quadriga_lib::get_channels_layout(Ts, {"rays", "phase"});
    REQUIRE(d0.size() == 1);
    check_screen_gains(d0[0], d1[0], Ts.screens, times);

    // Screens set after init_link_states are checked by stage 3
    quadriga_lib::layout B = Ls;
    B.screens.speed = {1.0};
    const auto rays = quadriga_lib::generate_rays(L);
    CHECK(qd_layout_throws([&] { quadriga_lib::get_channels_from_rays(B, rays); }) ==
          "Input 'layout' is not valid: screens: Member 'speed' must be empty or have one entry per screen.");
    CHECK(qd_layout_throws([&] { quadriga_lib::attach_terminals(B, "rsrp"); }) ==
          "Input 'layout' is not valid: screens: Member 'speed' must be empty or have one entry per screen.");
}
