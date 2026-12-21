// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Tests of attach_terminals: the serving Tx node of each terminal by the large-scale gain ("pathloss considering LOS
// angle", TR 38.901 Table 7.8-1) and by RSRP (TR 36.873 eq. (8.1-1)), on small hand-built layouts of two sites.
// Oracles, all computed in this file with public library functions and the link states of init_link_states:
//  - link gain -PL - O2I + 10 lg(SF) at the drop: conf_file_read, gbsm_init and gbsm_draw of the "lsf" set with
//    the link seed, path_loss, lsp_generate and o2i_loss with the stored O2I inputs and model, at the wrap image
//  - LOS antenna gain in closed form: the element of TR 38.901 Table 7.3-1 (65 deg, 30 dB, 8 dBi) at the local angles
//    times the array factor of a vertical column with 0.5 lambda spacing steered to the tilt; isotropic elements 1 (co-
//    polarized) or 0; the mean over the Rx ports
//  - RSRP: for the generic antennas (isotropic V and H elements at both ends) the sum over the rays of power times link
//    gain times |entry of the polarization matrix|^2, the mean over the two Rx ports; for directional antennas with
//    orientations, the per-path coefficients of get_channels_planar for the rays of the link; rays edited to cancel
//    pairwise in their taps show that the tap power differs
//  - oxygen loss: TR 38.901 eq. (7.6-1) without an extra tau_Delta, the values of Table 7.6.1-1 as numbers in the cases,
//    over the LOS distance to the wrap image (large scale) or the length |rx - tx| + c delay of each ray (RSRP)
//  - serving node: brute-force maximum over the gains, ties to the lowest index
//  - grip loss: the same layout without a grip, the loss of TR 38.901 Table 7.6.14.2-2 as numbers in the case
// Tolerances: 4.4e-12 dB (1e-12 relative of the linear value) where the oracle takes the same arithmetic; 2e-5 dB
// where the antenna interpolation runs in single precision (AVX2, the default kernel) on one side only (largest
// deviation found 3.1e-6 dB); the closed forms of the 3GPP element are compared within 0.01 dB for the linear
// interpolation of the 1 deg pattern grid (largest error found 0.0013 dB).
// Fixtures: qd_test_layout.hpp (point drops, sites of a side, wrap images, message of a throw).

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "quadriga_layout.hpp"
#include "quadriga_generators.hpp"
#include "qd_test_layout.hpp"

#include <cmath>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#include "qd_test_flags.hpp"
#endif

namespace
{
using spmap = std::unordered_map<std::string, double>;
using plmap = std::unordered_map<std::string, std::vector<double>>;
using rays_t = std::vector<std::vector<quadriga_lib::gbsm_rays>>;
const double deg = 0.017453292519943295, pi = 3.14159265358979323846, c0 = 299792458.0;
const double tol12 = 4.4e-12; // 1e-12 relative of a linear value, in dB
const double tol_ant = 2e-5;  // single-precision antenna interpolation (AVX2, the default kernel), in dB
const double tol_grid = 0.01; // interpolation of the 1 deg grid of the 3GPP element, in dB

// Overrides of all sites: 4 NLOS clusters of 4 rays keep the random sets small; the oracles apply the same
const spmap small_sets = {{"NumClusters", 5.0}, {"NumSubPaths", 4.0}, {"NumClusters_min", 0.0}};

struct conf_t
{
    spmap sp;
    std::string pl;
    plmap pp;
};

conf_t conf(const std::string &name)
{
    conf_t c;
    c.sp = quadriga_lib::conf_file_read("data/config/3GPP_38.901_v19_" + name + ".conf", {}, {}, &c.pl, &c.pp);
    for (const auto &kv : small_sets)
        c.sp[kv.first] = kv.second;
    return c;
}

// Site BS1 with sectors 0 (heading 0) and 1 (heading 'h1') at (0, 0, 25), site BS2 at (500, 0, 25) heading 180 deg;
// UMa; terminals UT1, UT2, ... as point drops at the columns of 'ut' [3, n]; frequencies 'fc'; seed 4711
quadriga_lib::layout two_sites(const arma::mat &ut, const arma::vec &fc = {3.5e9}, double h1 = 180.0 * deg)
{
    quadriga_lib::layout L;
    L.tx = qd_layout_points({"BS1", "BS1", "BS2"}, {0, 1, 0}, arma::mat{{0.0, 0.0, 500.0}, {0.0, 0.0, 0.0}, {25.0, 25.0, 25.0}},
                            arma::vec{0.0, h1, 180.0 * deg});
    L.tx.scenario = {"UMa", "UMa", "UMa"};
    for (const auto &kv : small_sets)
        L.tx.scenpar_override[kv.first] = arma::vec(3, arma::fill::value(kv.second));
    std::vector<std::string> names;
    std::vector<unsigned> sec;
    for (arma::uword i = 0; i < ut.n_cols; ++i)
        names.push_back("UT" + std::to_string(i + 1)), sec.push_back(0);
    L.rx = qd_layout_points(names, sec, ut);
    L.center_freq = fc;
    L.seed = 4711;
    return L;
}

const arma::uvec site_of_node = {0, 0, 1}; // of two_sites

arma::uword link_of(const quadriga_lib::layout_links &K, arma::uword s, arma::uword t)
{
    for (arma::uword l = 0; l < K.n_link(); ++l)
        if (K.i_tx[l] == s && K.i_rx[l] == t)
            return l;
    return K.n_link();
}

// Virtual position of the site of link l (first row plus the wrap image), [3, 1]
arma::mat site_pos(const quadriga_lib::layout &L, arma::uword l)
{
    const qd_layout_site_list S = qd_layout_sites(L.tx);
    arma::mat tx = L.tx.pos.col(L.tx.offset[S.nodes[L.links.i_tx[l]][0]]);
    const arma::mat img = qd_layout_images(L.wrap);
    tx(0, 0) += img(0, L.links.image[l]), tx(1, 0) += img(1, L.links.image[l]);
    return tx;
}

// Link gain -PL - O2I + 10 lg(SF) of link l at the drop, frequency k (UMa: building models "low" and "high", 25 m)
double link_gain(const quadriga_lib::layout &L, arma::uword l, arma::uword k)
{
    const quadriga_lib::layout_links &K = L.links;
    const bool qd = K.method == "quadriga";
    const qd_layout_site_list T = qd_layout_sites(L.rx);
    const conf_t c = conf(K.conf_names[K.i_conf[l]]);
    const arma::mat tx = site_pos(L, l), rx = L.rx.pos.col(L.rx.offset[T.nodes[K.i_rx[l]][0]]);
    arma::mat rx_all; // the terminals of the group (bias removal of quadriga)
    for (arma::uword m = 0; m < K.n_link(); ++m)
        if (K.i_tx[m] == K.i_tx[l] && K.image[m] == K.image[l] && K.i_conf[m] == K.i_conf[l])
            rx_all = arma::join_rows(rx_all, L.rx.pos.col(L.rx.offset[T.nodes[K.i_rx[m]][0]]));
    arma::mat rot;
    const arma::cube ph = quadriga_lib::gbsm_init(c.sp, "lsf", {}, -1, K.gbsm_seed[l], K.sos_preset, (qd) ? arma::mat(qd ? tx : arma::mat()) : arma::mat(), (qd) ? arma::mat(qd ? rx_all : arma::mat()) : arma::mat(), &rot);
    arma::mat rnd, sf;
    rnd = quadriga_lib::gbsm_draw(c.sp, "lsf", ph, tx, rx, {}, -1, rot, K.sos_preset, arma::u32_vec{K.floor_id[l]});
    const arma::mat pl = quadriga_lib::path_loss(c.pl, c.pp, c.sp, L.center_freq, tx, rx, &sf, qd ? arma::vec{K.d2d_in[l]} : arma::vec(),
                                                 arma::vec{rnd(0, 10)});
    arma::cube lsp;
    lsp = quadriga_lib::lsp_generate(c.sp, L.center_freq, tx, rx, rnd, sf);
    double g = -pl(0, k) + 10.0 * std::log10(lsp(0, k, 2));
    const int io = K.indoor[l];
    if (io == 1 || io == 3)
    {
        const arma::mat x = K.o2i_rnd.row(K.i_rx[l]);
        const arma::mat loss = quadriga_lib::o2i_loss(L.center_freq, x, {K.o2i_model[K.i_rx[l]] == 0 ? "low" : "high"}, arma::vec{1.0}, 25.0);
        g -= loss(0, k);
    }
    return g;
}

// Power gain of the element of TR 38.901 Table 7.3-1 with the defaults of generate_antenna (65 deg, SLA_V = A_max =
// 30 dB, G_max = 8 dBi) at the local elevation el and azimuth az in [rad]
double element(double el, double az)
{
    const double v = std::min(12.0 * std::pow(el / deg / 65.0, 2.0), 30.0);
    const double h = std::min(12.0 * std::pow(std::remainder(az, 2.0 * pi) / deg / 65.0, 2.0), 30.0);
    return std::pow(10.0, 0.1 * (8.0 - std::min(v + h, 30.0)));
}

// Array factor of M elements along z with 0.5 lambda spacing and the weights of an electrical downtilt 'tilt' [rad]:
// |sum_m exp(j pi m (sin el + sin tilt))|^2 / M
double column(arma::uword M, double el, double tilt)
{
    const double psi = pi * (std::sin(el) + std::sin(tilt));
    double re = 0.0, im = 0.0;
    for (arma::uword m = 0; m < M; ++m)
        re += std::cos(psi * (double)m), im += std::sin(psi * (double)m);
    return (re * re + im * im) / (double)M;
}

// Direction (azimuth, elevation) of b seen from a, [rad]
void direction(const arma::mat &a, const arma::mat &b, double &az, double &el)
{
    const double dx = b(0, 0) - a(0, 0), dy = b(1, 0) - a(1, 0), dz = b(2, 0) - a(2, 0);
    az = std::atan2(dy, dx), el = std::atan2(dz, std::hypot(dx, dy));
}

// RSRP oracle for any antennas: the per-path coefficients of get_channels_planar for the rays 'y' (frequency f, path
// gain = power times the link gain lg [dB], path length |rx - tx| + c delay), per Rx port the sum of |h|^2 of Tx port
// p over the paths, the mean over the Rx ports; in [dB]
double rsrp_planar(const quadriga_lib::arrayant<double> &ta, const quadriga_lib::arrayant<double> &ra, const arma::mat &to, const arma::mat &ro,
                   const quadriga_lib::gbsm_rays &y, arma::uword f, double lg, arma::uword p)
{
    const arma::vec len = arma::norm(y.rx_pos - y.tx_pos) + c0 * y.delay;
    const arma::vec gain = y.power.col(f) * std::pow(10.0, 0.1 * lg);
    arma::cx_cube cf;
    arma::cube dl;
    quadriga_lib::get_channels_planar<double>(ta, ra, y.tx_pos, to, y.rx_pos, ro, y.aod, y.eod, y.aoa, y.eoa, gain, len, y.polmat.slice(f), cf, dl,
                                              y.center_freq(f));
    double s = 0.0;
    for (arma::uword k = 0; k < cf.n_slices; ++k)
        for (arma::uword r = 0; r < cf.n_rows; ++r)
            s += std::norm(cf(r, p, k));
    return 10.0 * std::log10(s / (double)cf.n_rows);
}

// RSRP oracle for the generic antennas (xpol at both ends, orientation 0) without the link gain, in [dB]: the coefficient
// of a ray at the Rx port r and Tx port 0 (V) is sqrt(power) times the entry (r, V) of its polarization matrix; sum of the
// powers over the rays (frequency f), each with the oxygen loss 'alpha' [dB/km] over its length, mean over the Rx ports
double rsrp_xpol(const quadriga_lib::gbsm_rays &y, arma::uword f, double alpha = 0.0)
{
    const arma::mat &M = y.polmat.slice(f);
    const double d = arma::norm(y.rx_pos - y.tx_pos);
    double s = 0.0;
    for (arma::uword r = 0; r < y.n_ray(); ++r)
        s += y.power(r, f) * (M(0, r) * M(0, r) + M(1, r) * M(1, r) + M(2, r) * M(2, r) + M(3, r) * M(3, r)) *
             std::pow(10.0, -alpha * (d + c0 * y.delay(r)) / 1e4);
    return 10.0 * std::log10(0.5 * s);
}

// Serving node per row of gain_dB: the maximum, ties to the lowest index
arma::uvec argmax_rows(const arma::mat &g)
{
    arma::uvec s(g.n_rows, arma::fill::zeros);
    for (arma::uword t = 0; t < g.n_rows; ++t)
        for (arma::uword i = 1; i < g.n_cols; ++i)
            if (g(t, i) > g(t, s(t)))
                s(t) = i;
    return s;
}

arma::mat uts() { return arma::mat{{120.0, 300.0, -150.0, 500.0}, {40.0, -60.0, 80.0, 0.0}, {1.5, 1.5, 1.5, 25.0}}; }

// "rsrp" without rays against the call with the rays of generate_rays: the gains within 1e-10 dB (the bound of the issue,
// far above the rounding of other compilers and code paths) with the same -Inf entries, equal nodes and sites; returns
// the gains
arma::mat same_without_rays(const quadriga_lib::layout &L, arma::uword k, bool oxygen)
{
    arma::uvec s0, s1;
    arma::mat g0, g1;
    const arma::uvec n0 = quadriga_lib::attach_terminals(L, qdt_flags({{"rsrp", true}, {"oxygen", oxygen}}), {0, k}, quadriga_lib::generate_rays(L), &s0, &g0);
    const arma::uvec n1 = quadriga_lib::attach_terminals(L, qdt_flags({{"rsrp", true}, {"oxygen", oxygen}}), {0, k}, {}, &s1, &g1);
    CHECK(qd_layout_same_int(n0, n1));
    CHECK(qd_layout_same_int(s0, s1));
    REQUIRE(arma::size(g0) == arma::size(g1));
    arma::uword bad = 0;
    for (arma::uword i = 0; i < g0.n_elem; ++i)
        bad += (g0[i] == g1[i] || std::abs(g0[i] - g1[i]) <= 1e-10) ? 0 : 1;
    CHECK(bad == 0);
    return g1;
}
} // namespace

TEST_CASE("attach_terminals - the large-scale gain is the link gain plus the LOS antenna gain")
{
    // UT2 in a building (O2I loss), UT4 at the position of BS2 (no link: -Inf); the generic antennas (xpol at both ends)
    // give the LOS gain 1/2 of Tx port 0 (V) averaged over the Rx ports V and H. Two frequencies, both evaluated
    quadriga_lib::layout L = two_sites(uts(), {3.5e9, 28.0e9});
    L.rx.indoor = {0, 1, 0, 0};
    L.rx.d2d_in = {arma::datum::nan, 10.0, arma::datum::nan, arma::datum::nan};
    for (const char *method : {"38.901", "quadriga"})
    {
        quadriga_lib::init_link_states(L, method);
        REQUIRE(L.links.indoor[link_of(L.links, 0, 1)] == 1);
        for (arma::uword k = 0; k < 2; ++k)
        {
            arma::uvec site;
            arma::mat g;
            const arma::uvec srv = quadriga_lib::attach_terminals(L, {}, {0, k}, {}, &site, &g);
            REQUIRE(g.n_rows == 4);
            REQUIRE(g.n_cols == 3);
            REQUIRE(srv.n_elem == 4);
            REQUIRE(site.n_elem == 4);
            for (arma::uword t = 0; t < 4; ++t)
                for (arma::uword i = 0; i < 3; ++i)
                {
                    const arma::uword l = link_of(L.links, site_of_node(i), t);
                    if (l == L.links.n_link())
                    {
                        CHECK(t == 3);
                        CHECK(i == 2);
                        CHECK(std::isinf(g(t, i)));
                        CHECK(g(t, i) < 0.0);
                        continue;
                    }
                    CHECK(std::abs(g(t, i) - (link_gain(L, l, k) + 10.0 * std::log10(0.5))) < tol_ant);
                }
            CHECK(qd_layout_same_int(srv, argmax_rows(g)));
            for (arma::uword t = 0; t < 4; ++t)
                CHECK(site(t) == site_of_node(srv(t)));
            CHECK(srv(3) < 2); // the co-located site does not serve

            // The optional outputs alone, and pre-sized
            arma::uvec site2(4);
            arma::mat g2(4, 3);
            const arma::uword *ps = site2.memptr();
            const double *pg = g2.memptr();
            CHECK(qd_layout_same_int(quadriga_lib::attach_terminals(L, {}, {0, k}), srv));
            CHECK(qd_layout_same_int(quadriga_lib::attach_terminals(L, {}, {0, k}, {}, &site2), srv));
            CHECK(qd_layout_same_int(site2, site));
            quadriga_lib::attach_terminals(L, {}, {0, k}, {}, nullptr, &g2);
            CHECK(qd_layout_same_mat(g2, g, 1e-12)); // also -Inf
            CHECK(site2.memptr() == ps);
            CHECK(g2.memptr() == pg);
        }
    }
}

TEST_CASE("attach_terminals - the large-scale gain includes the port coupling and the electrical tilt")
{
    // BS1 sector 0 faces UT1, which is 10 deg below the horizon of BS1 (23.5 m below at 133.27 m); sector 1 faces away;
    // UT2 is in front of sector 1. Tx: 3GPP column of M = 4 V elements (0.5 lambda), one port, 10 deg electrical
    // downtilt; Rx: omni (V). Oracle: element times array factor at the local angles of each pair
    const double d = 23.5 / std::tan(10.0 * deg);
    quadriga_lib::layout L = two_sites(arma::mat{{d, -200.0}, {0.0, 30.0}, {1.5, 1.5}});
    quadriga_lib::set_antenna(L, "3gpp", {{"panel", arma::mat{4.0, 1.0}}, {"ports", arma::mat{1.0, 1.0}}, {"steer", arma::mat{10.0}}});
    quadriga_lib::set_antenna(L, "omni", {}, "rx");
    quadriga_lib::init_link_states(L);
    arma::uvec site;
    arma::mat g;
    const arma::uvec srv = quadriga_lib::attach_terminals(L, {}, {}, {}, &site, &g);
    for (arma::uword t = 0; t < 2; ++t)
        for (arma::uword i = 0; i < 3; ++i)
        {
            const arma::uword l = link_of(L.links, site_of_node(i), t);
            double az, el;
            direction(L.tx.pos.col(i), L.rx.pos.col(t), az, el);
            const double a = element(el, az - L.tx.orientation(2, i)) * column(4, el, 10.0 * deg);
            CHECK(std::abs(g(t, i) - (link_gain(L, l, 0) + 10.0 * std::log10(a))) < tol_grid);
        }
    CHECK(srv(0) == 0); // the facing sectors serve; sector 1 shows that the lowest index is not a default
    CHECK(srv(1) == 1);
    CHECK(qd_layout_same_int(site, arma::uvec{0, 0}));

    // At the steering direction: G_max + 10 lg(M) - 12 (10 / 65)^2 dB; without the tilt more than 1 dB less
    const arma::uword l = link_of(L.links, 0, 0);
    const double ant = g(0, 0) - link_gain(L, l, 0);
    CHECK(std::abs(ant - (8.0 + 10.0 * std::log10(4.0) - 12.0 * std::pow(10.0 / 65.0, 2.0))) < tol_grid);
    CHECK(ant - 10.0 * std::log10(element(-10.0 * deg, 0.0) * column(4, -10.0 * deg, 0.0)) > 1.0);

    // Tx port 1 of a V/H column (pol 2) is H: zero gain to the V omni; port 0 is the untilted V column
    quadriga_lib::set_antenna(L, "3gpp", {{"panel", arma::mat{4.0, 1.0}}, {"ports", arma::mat{1.0, 1.0}}, {"pol", arma::mat{2.0}}});
    arma::mat g0, g1;
    quadriga_lib::attach_terminals(L, {}, {}, {}, nullptr, &g0);
    quadriga_lib::attach_terminals(L, {}, {1, 0}, {}, nullptr, &g1);
    CHECK(std::abs(g0(0, 0) - (link_gain(L, l, 0) + 10.0 * std::log10(element(-10.0 * deg, 0.0) * column(4, -10.0 * deg, 0.0)))) < tol_grid);
    CHECK(g1(0, 0) < g0(0, 0) - 100.0);
}

TEST_CASE("attach_terminals - a Tx port with zero weights at all nodes throws, at some nodes it is never selected")
{
    // Beam 0 is disabled and keeps its port with zero weights; beam 1 (port 1) serves as a single beam does
    const double inf = arma::datum::inf, nan = arma::datum::nan;
    quadriga_lib::layout L = two_sites(uts().cols(0, 2));
    const std::unordered_map<std::string, arma::mat> one = {{"panel", arma::mat{4.0, 1.0}}, {"ports", arma::mat{1.0, 1.0}}, {"steer", arma::mat{6.0}}};
    auto off = one;
    off["steer"] = arma::mat{{nan, 0.0}, {6.0, 0.0}};
    quadriga_lib::set_antenna(L, "3gpp", one);
    quadriga_lib::init_link_states(L);
    arma::mat g, g1;
    quadriga_lib::attach_terminals(L, {}, {}, {}, nullptr, &g);
    quadriga_lib::set_antenna(L, "3gpp", off);
    CHECK_THROWS_WITH(quadriga_lib::attach_terminals(L), "Input 'i_port_freq' selects a Tx port with zero weights at all Tx nodes.");
    CHECK_THROWS_WITH(quadriga_lib::attach_terminals(L, "rsrp", {}, quadriga_lib::generate_rays(L)), "Input 'i_port_freq' selects a Tx port with zero weights at all Tx nodes.");
    quadriga_lib::attach_terminals(L, {}, {1, 0}, {}, nullptr, &g1);
    CHECK(arma::abs(g1 - g).max() < tol12);

    // Empty port weights are the identity, not zero weights
    auto plain = quadriga_lib::generate_antenna<double>("iso", 10.0, 3.5e9);
    plain.port_weights.reset();
    quadriga_lib::set_antenna(L, plain);
    CHECK_NOTHROW(quadriga_lib::attach_terminals(L));

    // Only node 0 is off
    quadriga_lib::set_antenna(L, "3gpp", one);
    quadriga_lib::set_antenna(L, "3gpp", off, {}, {0});
    arma::uvec srv;
    REQUIRE_NOTHROW(srv = quadriga_lib::attach_terminals(L, {}, {}, {}, nullptr, &g1));
    CHECK(arma::all(g1.col(0) == -inf));
    CHECK(arma::abs(g1.tail_cols(2) - g.tail_cols(2)).max() < tol12);
    CHECK(arma::all(srv > 0));
}

TEST_CASE("attach_terminals - RSRP equals the sum of the ray powers and differs from the tap power")
{
    // Generic antennas (xpol at both ends, orientation 0). Outdoor confs at 3.5 and 28 GHz, so that the ray powers of both
    // frequencies differ (UMa uses 6 GHz below 6 GHz; the O2I confs have no frequency terms).
    // UT1 is NLOS to BS1; its rays are edited so that the rays of each tap cancel in pairs (equal geometry, opposite
    // polarization matrix): the rays still carry their power, the taps do not. Frequency 1 of two
    quadriga_lib::layout L = two_sites(uts().cols(0, 2), {3.5e9, 28.0e9});
    L.rx.scenario = {"UMa_NLOS", "UMa_LOS", "UMa_NLOS"};
    const arma::uword k = 1;
    for (const char *method : {"38.901", "quadriga"})
    {
        const bool qd = std::string(method) == "quadriga";
        quadriga_lib::init_link_states(L, method);
        auto rays = quadriga_lib::generate_rays(L);
        if (qd)
            CHECK(arma::abs(rays[0][0].power.col(0) - rays[0][0].power.col(1)).max() > 1e-3 * rays[0][0].power.max());
        const arma::uword le = link_of(L.links, 0, 0);
        {
            quadriga_lib::gbsm_rays &y = rays[le][qd ? 0 : k];
            std::vector<arma::uword> open(y.tap.max() + 1, y.n_ray());
            for (arma::uword i = 0; i < y.n_ray(); ++i)
            {
                if (y.path_type(i) != 2)
                    continue;
                arma::uword &a = open[y.tap(i)];
                if (a == y.n_ray())
                {
                    a = i;
                    continue;
                }
                y.delay(i) = y.delay(a), y.aod(i) = y.aod(a), y.eod(i) = y.eod(a), y.aoa(i) = y.aoa(a), y.eoa(i) = y.eoa(a);
                y.power.row(i) = y.power.row(a);
                for (arma::uword f = 0; f < y.polmat.n_slices; ++f)
                    y.polmat.slice(f).col(i) = -y.polmat.slice(f).col(a);
                if (!y.fbs_pos.is_empty())
                    y.fbs_pos.col(i) = y.fbs_pos.col(a), y.lbs_pos.col(i) = y.lbs_pos.col(a), y.fallback(i) = y.fallback(a);
                a = y.n_ray();
            }
        }
        arma::uvec site;
        arma::mat g;
        const arma::uvec srv = quadriga_lib::attach_terminals(L, "rsrp", {0, k}, rays, &site, &g);
        REQUIRE(g.n_rows == 3);
        REQUIRE(g.n_cols == 3);
        for (arma::uword t = 0; t < 3; ++t)
            for (arma::uword i = 0; i < 3; ++i)
            {
                const arma::uword l = link_of(L.links, site_of_node(i), t);
                CHECK(std::abs(g(t, i) - (link_gain(L, l, k) + rsrp_xpol(rays[l][qd ? 0 : k], qd ? k : 0))) < tol_ant);
            }
        CHECK(qd_layout_same_int(srv, argmax_rows(g)));
        for (arma::uword t = 0; t < 3; ++t)
            CHECK(site(t) == site_of_node(srv(t)));

        // The taps of the edited link: mean over the Rx ports of the sum of |h|^2 over the taps
        const auto ch = quadriga_lib::get_channels_from_rays(L, rays_t{rays[le]}, "phase", le);
        REQUIRE(ch.size() == 4);
        const auto &c = ch[2]; // BS1 sector 0, frequency 1
        REQUIRE(c.name == "BS1:0_UT1");
        double tap = 0.0;
        for (arma::uword p = 0; p < c.coeff[0].n_slices; ++p)
            for (arma::uword r = 0; r < 2; ++r)
                tap += std::norm(c.coeff[0](r, 0, p));
        CHECK(g(0, 0) - 10.0 * std::log10(0.5 * tap) > 3.0);
    }
}

TEST_CASE("attach_terminals - RSRP includes the antennas, their orientations and the Tx port")
{
    // Tx: 3GPP column of 2 V/H element pairs (pol 2), one port per polarization, 6 deg electrical tilt; the sectors are
    // turned in bank, tilt and heading. Rx: one 3GPP element, turned. Ports 0 (V) and 1 (H), both by value; frequency 1
    // of 3.5 and 28 GHz, both methods
    quadriga_lib::layout L = two_sites(uts().cols(0, 2), {3.5e9, 28.0e9});
    L.rx.scenario = {"UMa_NLOS", "UMa_LOS", "UMa_NLOS"};
    quadriga_lib::set_antenna(L, "3gpp", {{"panel", arma::mat{2.0, 1.0}}, {"ports", arma::mat{1.0, 1.0}}, {"pol", arma::mat{2.0}}, {"steer", arma::mat{6.0}}});
    quadriga_lib::set_antenna(L, "3gpp", {}, "rx");
    L.tx.orientation.row(0) = arma::rowvec{0.05, -0.1, 0.2};
    L.tx.orientation.row(1) = arma::rowvec{0.1, 0.15, -0.05};
    L.tx.orientation.row(2) += arma::rowvec{0.3, -0.4, 0.2};
    L.rx.orientation.row(0) = arma::rowvec{0.1, -0.2, 0.3};
    L.rx.orientation.row(1) = arma::rowvec{-0.15, 0.1, 0.2};
    L.rx.orientation.row(2) = arma::rowvec{1.2, 2.9, -1.4};
    const arma::uword k = 1;
    const auto ta = quadriga_lib::generate_antenna<double>("3gpp", NAN, 28.0e9, {}, {2, 1}, {}, {2}, {1, 1}, arma::mat{6.0});
    const auto ra = quadriga_lib::generate_antenna<double>("3gpp", NAN, 28.0e9);
    for (const char *method : {"38.901", "quadriga"})
    {
        const bool qd = std::string(method) == "quadriga";
        quadriga_lib::init_link_states(L, method);
        const auto rays = quadriga_lib::generate_rays(L);
        double moved = 0.0;
        for (arma::uword p = 0; p < 2; ++p)
        {
            arma::mat g;
            const arma::uvec srv = quadriga_lib::attach_terminals(L, "rsrp", {p, k}, rays, nullptr, &g);
            for (arma::uword t = 0; t < 3; ++t)
                for (arma::uword i = 0; i < 3; ++i)
                {
                    const arma::uword l = link_of(L.links, site_of_node(i), t);
                    const double o = rsrp_planar(ta, ra, L.tx.orientation.col(i), L.rx.orientation.col(t), rays[l][qd ? 0 : k], qd ? k : 0,
                                                 link_gain(L, l, k), p);
                    CHECK(std::abs(g(t, i) - o) < tol12);
                }
            CHECK(qd_layout_same_int(srv, argmax_rows(g)));

            // The orientations matter
            quadriga_lib::layout M = L;
            M.tx.orientation.zeros(), M.rx.orientation.zeros();
            arma::mat h;
            quadriga_lib::attach_terminals(M, "rsrp", {p, k}, rays, nullptr, &h);
            moved = std::max(moved, arma::abs(h - g).max());
        }
        CHECK(moved > 1.0);
    }
}

TEST_CASE("attach_terminals - the wrap image is the position of the site")
{
    // Wrap vector (1000, 0): UT1 at (900, 20) is 102 m from the image +a1 of BS1 at (1000, 0), which it sees in the -x
    // direction, so sector 1 (heading 180 deg) serves, not sector 0 that faces the real BS1 position. Tx: one 3GPP
    // element per sector; Rx: generic antenna (LOS gain of the V element averaged over V and H). UT1 LOS
    quadriga_lib::layout L = two_sites(arma::mat(arma::vec{900.0, 20.0, 1.5}));
    L.wrap = arma::mat(arma::vec{1000.0, 0.0});
    L.rx.scenario = {"UMa_LOS"};
    quadriga_lib::set_antenna(L, "3gpp");
    quadriga_lib::init_link_states(L);
    const arma::uword l = link_of(L.links, 0, 0);
    REQUIRE(L.links.image[l] == 1);
    const arma::mat v = site_pos(L, l);
    CHECK(v(0, 0) == 1000.0);
    const auto rays = quadriga_lib::generate_rays(L);
    CHECK(arma::approx_equal(rays[l][0].tx_pos, v, "absdiff", 1e-12));

    arma::uvec site;
    arma::mat g;
    CHECK(quadriga_lib::attach_terminals(L, {}, {}, {}, &site, &g)(0) == 1);
    CHECK(site(0) == 0);
    for (arma::uword i = 0; i < 2; ++i)
    {
        double az, el;
        direction(v, L.rx.pos.col(0), az, el);
        CHECK(std::abs(g(0, i) - (link_gain(L, l, 0) + 10.0 * std::log10(0.5 * element(el, az - L.tx.orientation(2, i))))) < tol_grid);
    }
    CHECK(quadriga_lib::attach_terminals(L, "rsrp", {}, rays, nullptr, &g)(0) == 1);
    const auto ta = quadriga_lib::generate_antenna<double>("3gpp", NAN, 3.5e9);
    const auto ra = quadriga_lib::generate_antenna<double>("xpol", NAN, 3.5e9);
    for (arma::uword i = 0; i < 3; ++i)
    {
        const arma::uword m = link_of(L.links, site_of_node(i), 0);
        CHECK(std::abs(g(0, i) - rsrp_planar(ta, ra, L.tx.orientation.col(i), L.rx.orientation.col(0), rays[m][0], 0, link_gain(L, m, 0), 0)) < tol12);
    }
}

TEST_CASE("attach_terminals - large scale: oxygen absorption over the distance to the wrap image")
{
    // Wrap vector (1000, 0): UT1 is 102 m from the image of BS1 and 900 m from BS1 itself; UT2 is in a building, UT4 at the
    // position of BS2 (no link: -Inf). Generic antennas (LOS gain 1/2). No loss at 3.5 GHz, 15 dB/km at 60 GHz, 14.8 dB/km
    // at 60.5 GHz (interpolated); off by default at all frequencies
    quadriga_lib::layout L = two_sites(uts(), {3.5e9, 60.0e9, 60.5e9});
    L.rx.pos.col(0) = arma::vec{900.0, 20.0, 1.5};
    L.wrap = arma::mat(arma::vec{1000.0, 0.0});
    L.rx.indoor = {0, 1, 0, 0};
    L.rx.d2d_in = {arma::datum::nan, 10.0, arma::datum::nan, arma::datum::nan};
    const double alpha[3] = {0.0, 15.0, 14.8};
    for (const char *method : {"38.901", "quadriga"})
    {
        quadriga_lib::init_link_states(L, method);
        REQUIRE(L.links.image[link_of(L.links, 0, 0)] == 1);
        REQUIRE(L.links.indoor[link_of(L.links, 0, 1)] == 1);
        for (arma::uword k = 0; k < 3; ++k)
        {
            arma::uvec site;
            arma::mat g, h;
            quadriga_lib::attach_terminals(L, {}, {0, k}, {}, nullptr, &g);
            const arma::uvec srv = quadriga_lib::attach_terminals(L, "oxygen", {0, k}, {}, &site, &h);
            for (arma::uword t = 0; t < 4; ++t)
                for (arma::uword i = 0; i < 3; ++i)
                {
                    const arma::uword l = link_of(L.links, site_of_node(i), t);
                    if (l == L.links.n_link())
                    {
                        CHECK(g(t, i) == -arma::datum::inf);
                        CHECK(h(t, i) == -arma::datum::inf);
                        continue;
                    }
                    CHECK(std::abs(g(t, i) - (link_gain(L, l, k) + 10.0 * std::log10(0.5))) < tol_ant);
                    const arma::vec v = L.rx.pos.col(t) - site_pos(L, l);
                    CHECK(std::abs(h(t, i) - g(t, i) + alpha[k] * arma::norm(v) / 1000.0) < 1e-10);
                }
            CHECK(qd_layout_same_int(srv, argmax_rows(h)));
            for (arma::uword t = 0; t < 4; ++t)
                CHECK(site(t) == site_of_node(srv(t)));
        }
    }
}

TEST_CASE("attach_terminals - RSRP: oxygen absorption over the length of each ray")
{
    // Generic antennas; UT2 sees the image of BS1 (wrap vector (1000, 0)); NLOS and LOS links; 15 dB/km at 60 GHz and
    // 12.4 dB/km at 62.5 GHz (interpolated), both evaluated; off by default
    quadriga_lib::layout L = two_sites(uts().cols(0, 2), {60.0e9, 62.5e9});
    L.rx.pos.col(1) = arma::vec{900.0, 20.0, 1.5};
    L.wrap = arma::mat(arma::vec{1000.0, 0.0});
    L.rx.scenario = {"UMa_NLOS", "UMa_LOS", "UMa_NLOS"};
    const double alpha[2] = {15.0, 12.4};
    for (const char *method : {"38.901", "quadriga"})
    {
        const bool qd = std::string(method) == "quadriga";
        quadriga_lib::init_link_states(L, method);
        REQUIRE(L.links.image[link_of(L.links, 0, 1)] == 1);
        const auto rays = quadriga_lib::generate_rays(L);
        for (arma::uword k = 0; k < 2; ++k)
        {
            arma::uvec site;
            arma::mat g, h;
            quadriga_lib::attach_terminals(L, "rsrp", {0, k}, rays, nullptr, &g);
            const arma::uvec srv = quadriga_lib::attach_terminals(L, {"rsrp", "oxygen"}, {0, k}, rays, &site, &h);
            for (arma::uword t = 0; t < 3; ++t)
                for (arma::uword i = 0; i < 3; ++i)
                {
                    const arma::uword l = link_of(L.links, site_of_node(i), t), f = qd ? k : 0;
                    const quadriga_lib::gbsm_rays &y = rays[l][qd ? 0 : k];
                    CHECK(std::abs(g(t, i) - (link_gain(L, l, k) + rsrp_xpol(y, f))) < tol_ant);
                    CHECK(std::abs(h(t, i) - (link_gain(L, l, k) + rsrp_xpol(y, f, alpha[k]))) < tol_ant);
                    // NLOS: the rays are longer than the LOS distance
                    const double los = alpha[k] * arma::norm(y.rx_pos - y.tx_pos) / 1000.0;
                    if (t != 1)
                        CHECK(g(t, i) - h(t, i) > los + 1e-3);
                }
            CHECK(qd_layout_same_int(srv, argmax_rows(h)));
            for (arma::uword t = 0; t < 3; ++t)
                CHECK(site(t) == site_of_node(srv(t)));
        }
    }

    // A Tx node whose port has zero weights keeps -Inf, with both rules
    auto off = quadriga_lib::generate_antenna<double>("omni");
    off.port_weights.zeros(1, 1);
    quadriga_lib::set_antenna(L, off, {}, {0});
    quadriga_lib::init_link_states(L);
    const auto rays = quadriga_lib::generate_rays(L);
    for (const std::string rule : {"large_scale", "rsrp"})
    {
        arma::mat h;
        quadriga_lib::attach_terminals(L, qdt_flags({{"rsrp", rule == "rsrp"}, {"oxygen", true}}), {}, rays, nullptr, &h);
        CHECK(arma::all(h.col(0) == -arma::datum::inf));
        CHECK(h.tail_cols(2).is_finite());
    }
}

TEST_CASE("attach_terminals - the oxygen loss can change the serving node")
{
    // UT1 is about 100 m from BS1 and 400 m from BS2, with LOS to both and omni antennas, at 60 GHz (15 dB/km): the loss
    // to BS2 is about 4.5 dB higher. Without the loss, BS2 leads by 1 dB (set by its port weight or by the ray powers of
    // its link); with it, BS1 leads by about 3.5 dB
    quadriga_lib::layout L = two_sites(arma::mat(arma::vec{100.0, 0.0, 1.5}), {60.0e9});
    L.rx.scenario = {"UMa_LOS"};
    const auto omni = quadriga_lib::generate_antenna<double>("omni");
    quadriga_lib::set_antenna(L, omni);
    quadriga_lib::set_antenna(L, omni, "rx");
    quadriga_lib::init_link_states(L);
    const double d1 = std::hypot(100.0, 23.5), d2 = std::hypot(400.0, 23.5);
    for (const std::string rule : {"large_scale", "rsrp"})
    {
        quadriga_lib::layout M = L;
        auto rays = quadriga_lib::generate_rays(M);
        arma::uvec site;
        arma::mat g;
        quadriga_lib::attach_terminals(M, qdt_flags({{"rsrp", rule == "rsrp"}}), {}, rays, nullptr, &g);
        const double lead = std::pow(10.0, 0.1 * (g(0, 0) - g(0, 2) + 1.0)); // of BS2, linear
        if (rule == "rsrp")
            rays[link_of(M.links, 1, 0)][0].power *= lead;
        else
        {
            auto a = omni;
            a.port_weights.ones(1, 1);
            a.port_weights *= std::sqrt(lead);
            quadriga_lib::set_antenna(M, a, {}, {2});
        }
        CHECK(quadriga_lib::attach_terminals(M, qdt_flags({{"rsrp", rule == "rsrp"}}), {}, rays, &site, &g)(0) == 2);
        CHECK(site(0) == 1);
        CHECK(std::abs(g(0, 2) - g(0, 0) - 1.0) < 1e-10);
        CHECK(quadriga_lib::attach_terminals(M, qdt_flags({{"rsrp", rule == "rsrp"}, {"oxygen", true}}), {}, rays, &site, &g)(0) == 0);
        CHECK(site(0) == 0);
        if (rule == "rsrp")
            CHECK(g(0, 0) - g(0, 2) > 3.0);
        else
            CHECK(std::abs(g(0, 0) - g(0, 2) - (0.015 * (d2 - d1) - 1.0)) < 1e-10);
    }
}

TEST_CASE("attach_terminals - a terminal with several panels takes its best panel, ties take the lowest node")
{
    // UT1 has panel 0 (omni) and panel 1 (one 3GPP element facing BS2); BS1 has two equal sectors (heading 0, the
    // generic antenna), which tie exactly for UT2 next to BS1
    quadriga_lib::layout L = two_sites(arma::mat{{200.0, 30.0}, {20.0, 10.0}, {1.5, 1.5}}, {3.5e9}, 0.0);
    L.rx = qd_layout_points({"UT1", "UT1", "UT2"}, {0, 1, 0}, arma::mat{{200.0, 200.0, 30.0}, {20.0, 20.0, 10.0}, {1.5, 1.5, 1.5}},
                            arma::vec{0.0, -0.06, 0.0});
    quadriga_lib::set_antenna(L, "omni", {}, "rx", {0, 2});
    quadriga_lib::set_antenna(L, "3gpp", {}, "rx", {1});
    quadriga_lib::init_link_states(L);
    arma::mat g;
    const arma::uvec srv = quadriga_lib::attach_terminals(L, {}, {}, {}, nullptr, &g);
    REQUIRE(g.n_rows == 2);
    for (arma::uword i = 0; i < 3; ++i)
    {
        const arma::uword l = link_of(L.links, site_of_node(i), 0);
        double az, el;
        direction(L.rx.pos.col(1), L.tx.pos.col(i), az, el);
        const double b = element(el, az - L.rx.orientation(2, 1)); // panel 1; panel 0 gives 1
        CHECK(std::abs(g(0, i) - (link_gain(L, l, 0) + 10.0 * std::log10(std::max(1.0, b)))) < (b > 1.0 ? tol_grid : tol_ant));
        CHECK((b > 1.0) == (i == 2)); // the element panel gives the value toward BS2
    }
    CHECK(std::abs(g(1, 0) - g(1, 1)) < 1e-12 * std::abs(g(1, 0))); // the same computation for both sectors: a tie
    CHECK(srv(1) == 0);
}

TEST_CASE("attach_terminals - pairing is ignored and the result stored as pairing links the serving sites")
{
    quadriga_lib::layout L = two_sites(uts().cols(0, 2));
    quadriga_lib::init_link_states(L);
    arma::uvec site;
    arma::mat g;
    const arma::uvec srv = quadriga_lib::attach_terminals(L, {}, {}, {}, &site, &g);
    for (const arma::umat &pairing : {arma::umat(arma::uvec{1, 0}), arma::umat(arma::uvec{5, 0}), arma::umat(arma::uvec{0, 0, 0})})
    {
        L.pairing = pairing; // a pair, an index outside the sites, a wrong row count
        arma::uvec site2;
        arma::mat g2;
        CHECK(qd_layout_same_int(quadriga_lib::attach_terminals(L, {}, {}, {}, &site2, &g2), srv));
        CHECK(qd_layout_same_int(site2, site));
        CHECK(qd_layout_same_mat(g2, g, 1e-12));
    }

    L.pairing = arma::join_cols(site.t(), arma::regspace<arma::urowvec>(0, 2));
    arma::umat idx;
    quadriga_lib::get_channels_from_rays(L, quadriga_lib::generate_rays(L), {}, {}, {}, {}, 0.5, &idx);
    arma::uword n = 0;
    for (arma::uword t = 0; t < 3; ++t)
        n += site(t) == 0 ? 2 : 1;
    REQUIRE(idx.n_cols == n);
    for (arma::uword c = 0; c < idx.n_cols; ++c)
        CHECK(site_of_node(idx(0, c)) == site(idx(1, c)));
}

TEST_CASE("attach_terminals - RSRP without rays: wrap-around, panels, co-located pairs, methods, frequencies and oxygen")
{
    // qd_layout_sectors (sites with 3 and 2 sectors, UT1 with two panels, 5 clusters of 4 rays) at 28 and 60 GHz (oxygen
    // 0 and 15 dB/km), with the wrap vector (600, 0) and UT4 at the position of BS2 (no link: -Inf to its sectors)
    quadriga_lib::layout L = qd_layout_sectors();
    L.rx = qd_layout_points({"UT1", "UT2", "UT1", "UT3", "UT4"}, {0, 0, 1, 0, 0},
                            arma::mat{{120.0, -90.0, 120.0, 260.0, 400.0}, {40.0, 150.0, 40.0, -70.0, 30.0}, {1.5, 1.5, 1.5, 1.5, 20.0}},
                            arma::vec{0.0, 0.0, 2.0, 0.0, 0.0});
    L.rx.indoor = {0, 0, 0, 0, 0};
    L.center_freq = {28.0e9, 60.0e9};
    L.wrap = arma::mat(arma::vec{600.0, 0.0}); // UT2 is nearer the image of BS2 at (-200, 30)
    for (const char *method : {"38.901", "38.901_MF", "quadriga"})
    {
        quadriga_lib::init_link_states(L, method);
        REQUIRE(link_of(L.links, 1, 3) == L.links.n_link());
        REQUIRE(arma::any(L.links.image != 0));
        for (arma::uword k = 0; k < 2; ++k)
            for (bool oxygen : {false, true})
            {
                const arma::mat g = same_without_rays(L, k, oxygen);
                CHECK(std::isinf(g(3, 1)));
                CHECK(std::isinf(g(3, 3)));
                CHECK(std::isfinite(g(3, 0)));
            }
    }
}

TEST_CASE("attach_terminals - RSRP without rays: tracks of several segments and edited link states")
{
    // Terminals on tracks of two segments (LOS, then NLOS) for each method: only the first segment counts. Flipping the
    // LOS state of the link of UT2 (terminal 1) to BS1 changes its gains to the sectors of BS1, and the call follows the
    // edited links
    quadriga_lib::layout L = qd_layout_sector_tracks(60.0e9);
    for (const char *method : {"38.901", "38.901_MF", "quadriga"})
    {
        quadriga_lib::init_link_states(L, method);
        REQUIRE(arma::any(L.links.i_segment != 0));
        for (bool oxygen : {false, true})
            same_without_rays(L, 0, oxygen);
    }

    L = qd_layout_sectors();
    quadriga_lib::init_link_states(L);
    const arma::mat g = same_without_rays(L, 0, false);
    const arma::uword l = link_of(L.links, 0, 1);
    L.links.los[l] = 1 - L.links.los[l];
    const arma::mat h = same_without_rays(L, 0, false);
    for (arma::uword i : {0, 2, 4}) // the sectors of BS1
        CHECK(std::abs(h(1, i) - g(1, i)) > 0.01);
    for (arma::uword i : {1, 3})
        CHECK(std::abs(h(1, i) - g(1, i)) < 1e-10);
}

TEST_CASE("attach_terminals - RSRP without rays: more links than one batch")
{
    // Site BS1 of two_sites alone with 4200 outdoor LOS terminals on a line: one group of 4200 first-segment links, more
    // than a batch of 4096 links, so the group is split over two batches
    arma::mat ut(3, 4200);
    for (arma::uword i = 0; i < ut.n_cols; ++i)
        ut(0, i) = 20.0 + 0.1 * (double)i, ut(1, i) = 30.0 + 10.0 * std::sin(0.1 * (double)i), ut(2, i) = 1.5;
    quadriga_lib::layout L = two_sites(ut);
    L.tx = qd_layout_points({"BS1"}, {0}, arma::mat(arma::vec{0.0, 0.0, 25.0}), arma::vec{0.0});
    L.tx.scenario = {"UMa"};
    for (const auto &kv : small_sets)
        L.tx.scenpar_override[kv.first] = arma::vec{kv.second};
    L.rx.scenario.assign(ut.n_cols, "UMa_LOS");
    L.rx.indoor.zeros(ut.n_cols);
    quadriga_lib::init_link_states(L);
    REQUIRE(L.links.n_link() == ut.n_cols);
    REQUIRE(arma::all(L.links.i_conf == L.links.i_conf[0]));
    same_without_rays(L, 0, false);
}

TEST_CASE("attach_terminals - an empty Rx side gives empty outputs, a terminal without links node 0")
{
    quadriga_lib::layout L = two_sites(uts().cols(0, 0));
    L.rx = quadriga_lib::layout_nodes();
    quadriga_lib::init_link_states(L);
    REQUIRE(L.links.n_link() == 0);
    arma::uvec site(2);
    arma::mat g(2, 2);
    CHECK(quadriga_lib::attach_terminals(L, {}, {}, {}, &site, &g).n_elem == 0);
    CHECK(site.n_elem == 0);
    CHECK(g.n_rows == 0);
    CHECK(g.n_cols == 3);
    CHECK(quadriga_lib::attach_terminals(L, "rsrp", {}, {}, &site, &g).n_elem == 0);

    // A terminal at the position of the only site has no link: no rays, node 0, the gain -Inf
    L = two_sites(arma::mat(arma::vec{0.0, 0.0, 25.0}));
    L.tx = qd_layout_points({"BS1"}, {0}, arma::mat(arma::vec{0.0, 0.0, 25.0}), arma::vec{0.0});
    L.tx.scenario = {"UMa"};
    quadriga_lib::init_link_states(L);
    REQUIRE(L.links.n_link() == 0);
    CHECK(quadriga_lib::attach_terminals(L, "rsrp", {}, {}, &site, &g)(0) == 0);
    CHECK(site(0) == 0);
    CHECK(std::isinf(g(0, 0)));
}

TEST_CASE("attach_terminals - parallel and serial runs agree")
{
    // 3 x 12 links and 3 x 12 node pairs, above the size limits of the parallel loops
    arma::mat ut(3, 12);
    for (arma::uword i = 0; i < 12; ++i)
        ut(0, i) = -300.0 + 70.0 * (double)i, ut(1, i) = 150.0 * std::sin(1.3 * (double)i), ut(2, i) = 1.5;
    quadriga_lib::layout L = two_sites(ut);
    quadriga_lib::init_link_states(L);
    const auto rays = quadriga_lib::generate_rays(L);
    arma::mat a, b, c, d;
    const arma::uvec sa = quadriga_lib::attach_terminals(L, {}, {}, {}, nullptr, &a);
    const arma::uvec sc = quadriga_lib::attach_terminals(L, "rsrp", {}, rays, nullptr, &c);
#ifdef _OPENMP
    const int n_threads = omp_get_max_threads();
    omp_set_num_threads(1);
#endif
    const arma::uvec sb = quadriga_lib::attach_terminals(L, {}, {}, {}, nullptr, &b);
    const arma::uvec sd = quadriga_lib::attach_terminals(L, "rsrp", {}, rays, nullptr, &d);
#ifdef _OPENMP
    omp_set_num_threads(n_threads);
#endif
    CHECK(qd_layout_same_int(sa, sb));
    CHECK(qd_layout_same_int(sc, sd));
    CHECK(arma::approx_equal(a, b, "absdiff", 1e-12));
    CHECK(arma::approx_equal(c, d, "absdiff", 1e-12));
}

TEST_CASE("attach_terminals - input validation")
{
    quadriga_lib::layout L = two_sites(uts().cols(0, 1), {3.5e9, 28.0e9});
    quadriga_lib::init_link_states(L);
    const auto rays = quadriga_lib::generate_rays(L);
    CHECK_NOTHROW(quadriga_lib::attach_terminals(L));
    CHECK_NOTHROW(quadriga_lib::attach_terminals(L, "rsrp", {1, 1}, rays));
    CHECK(qd_layout_throws([&] { quadriga_lib::attach_terminals(L, "bogus"); }) == "Input 'flags' has the unknown flag 'bogus'; allowed: 'rsrp', 'oxygen'.");
    auto msg = [](const quadriga_lib::layout &M, const std::string &rule, const rays_t &r, arma::uword k, arma::uword p)
    { return qd_layout_throws([&] { quadriga_lib::attach_terminals(M, qdt_flags({{"rsrp", rule == "rsrp"}}), {p, k}, r); }); };
    SECTION("i_port_freq")
    {
        CHECK(qd_layout_throws([&] { quadriga_lib::attach_terminals(L, {}, {1}); }) == "Input 'i_port_freq' must be empty or hold 2 values (Tx port, frequency index).");
        CHECK(qd_layout_throws([&] { quadriga_lib::attach_terminals(L, {}, {0, 0, 0}); }) == "Input 'i_port_freq' must be empty or hold 2 values (Tx port, frequency index).");
        CHECK(msg(L, "large_scale", {}, 2, 0) == "Input 'i_port_freq': the frequency index must select one of the 2 frequencies of the layout.");
        CHECK(msg(L, "large_scale", {}, 0, 2) == "Input 'i_port_freq': the Tx port must select one of the 2 ports of the antenna of Tx node 'BS1' (sector 0).");
    }
    SECTION("rays")
    {
        CHECK(msg(L, "rsrp", {}, 0, 0) == ""); // generated
        auto r = rays;
        r.pop_back();
        CHECK(msg(L, "rsrp", r, 0, 0) == "Input 'rays' must be empty or hold the rays of all links of the layout (from 'generate_rays').");
        r = rays;
        r[1].pop_back();
        r[1].push_back(r[1][0]); // frequency 0 in place of 1
        CHECK(msg(L, "rsrp", r, 0, 0) == "Entry 1: The frequencies of 'rays' do not match 'center_freq' of the layout.");
    }
    SECTION("links")
    {
        quadriga_lib::layout M = L;
        M.links.reset();
        CHECK(msg(M, "large_scale", {}, 0, 0) == "Call 'init_link_states' first.");
        M = L;
        M.rx.pos(0, 0) += 1.0;
        CHECK(msg(M, "large_scale", {}, 0, 0) == "The layout has changed since 'init_link_states': call 'init_link_states' again.");
        M = L;
        M.tx = quadriga_lib::layout_nodes(); // a default side: no nodes
        M.rx.scenario = {"UMa", "UMa"};
        quadriga_lib::init_link_states(M);
        CHECK(msg(M, "large_scale", {}, 0, 0) == "Input 'layout' has no Tx nodes.");
    }
}

TEST_CASE("attach_terminals and get_channels_from_rays - the grip loss of each band")
{
    // A UT with one antenna location (co-located elements) at 7 and 15 GHz: with a grip, the ray powers of each band and
    // the gains of both rules are those without a grip times the loss of that band (TR 38.901 Table 7.6.14.2-2, one
    // hand, location 4: 7.2 dB at 7 GHz, 3.6 dB at 15 GHz)
    const double loss_dB[2] = {7.2, 3.6};
    quadriga_lib::layout A = two_sites(arma::mat{{120.0, 300.0}, {40.0, -60.0}, {1.5, 1.5}}, {7e9, 15e9});
    quadriga_lib::init_link_states(A);
    quadriga_lib::layout B = A;
    quadriga_lib::set_antenna(A, "3GPP-UT", {{"res", {30.0}}, {"locations", {4.0}}}, "rx");
    quadriga_lib::set_antenna(B, "3GPP-UT", {{"res", {30.0}}, {"locations", {4.0}}, {"grip", {1.0}}}, "rx");
    REQUIRE(A.antenna.size() == 1);
    CHECK(A.antenna[0].size() == 1);
    REQUIRE(B.antenna.size() == 1);
    CHECK(B.antenna[0].size() == 2);
    const rays_t rays = quadriga_lib::generate_rays(A);

    arma::umat ia, ib;
    const auto ca = quadriga_lib::get_channels_from_rays(A, rays, "rays", {}, {}, {}, 0.5, &ia);
    const auto cb = quadriga_lib::get_channels_from_rays(B, rays, "rays", {}, {}, {}, 0.5, &ib);
    REQUIRE(ca.size() == cb.size());
    REQUIRE(ca.size() == 12); // 3 Tx nodes, 2 Rx nodes, 2 bands
    CHECK(arma::all(arma::vectorise(ia == ib)));
    bool both[2] = {false, false};
    for (size_t c = 0; c < ca.size(); ++c)
    {
        const arma::uword k = ia(2, c);
        both[k] = true;
        const double s = std::pow(10.0, -0.1 * loss_dB[k]);
        REQUIRE(ca[c].coeff.size() == cb[c].coeff.size());
        for (size_t t = 0; t < ca[c].coeff.size(); ++t)
        {
            const arma::cube pa = arma::square(arma::abs(ca[c].coeff[t])), pb = arma::square(arma::abs(cb[c].coeff[t]));
            REQUIRE(arma::size(pa) == arma::size(pb));
            INFO("channel " << c << ", band " << k);
            CHECK(pa.max() > 0.0);
            CHECK(arma::abs(pb - s * pa).max() <= 1e-5 * pa.max());
        }
    }
    CHECK((both[0] && both[1]));

    for (arma::uword k = 0; k < 2; ++k)
        for (const std::string rule : {"large_scale", "rsrp"})
        {
            arma::mat ga, gb;
            const arma::uvec sa = quadriga_lib::attach_terminals(A, qdt_flags({{"rsrp", rule == "rsrp"}}), {0, k}, rays, nullptr, &ga);
            const arma::uvec sb = quadriga_lib::attach_terminals(B, qdt_flags({{"rsrp", rule == "rsrp"}}), {0, k}, rays, nullptr, &gb);
            INFO(rule << ", band " << k);
            CHECK(qd_layout_same_int(sa, sb));
            CHECK(arma::abs(gb - ga + loss_dB[k]).max() < tol_ant);
        }

    // Not evaluated: the generic antenna would drop the loss, so both functions throw
    quadriga_lib::set_antenna(B, "3GPP-UT", {{"res", {30.0}}, {"locations", {4.0}}, {"grip", {2.0}}}, {"rx", "noeval"}, {1}, NAN);
    const std::string msg = "Rx node 'UT2' (sector 0): its antenna has a grip loss and is not evaluated; call 'eval_antennas' of the layout.";
    CHECK(qd_layout_throws([&] { quadriga_lib::get_channels_from_rays(B, rays); }) == msg);
    for (const std::string rule : {"large_scale", "rsrp"})
        CHECK(qd_layout_throws([&] { quadriga_lib::attach_terminals(B, qdt_flags({{"rsrp", rule == "rsrp"}}), {}, rays); }) == msg);
    B.eval_antennas();
    CHECK_NOTHROW(quadriga_lib::get_channels_from_rays(B, rays));
}

// sns (TR 38.901 clause 7.6.14.1.3) in the layout pipeline: init_link_states keeps the flag, generate_rays writes the
// regions of the shared cluster set and leaves all other ray data as without the flag (the SNS columns come after the
// other columns of the set), export_rays_qrt refuses rays with regions
TEST_CASE("attach_terminals - sns: regions in the rays, the rest unchanged, no QRT export")
{
    quadriga_lib::layout L = two_sites(uts().cols(0, 2), {3.5e9});
    for (const char *method : {"38.901", "quadriga"})
    {
        INFO("method " << method);
        quadriga_lib::layout A = L, B = L;
        quadriga_lib::init_link_states(A, method);
        quadriga_lib::init_link_states(B, method, "sns");
        CHECK(!A.links.sns);
        CHECK(B.links.sns);
        const auto ra = quadriga_lib::generate_rays(A), rb = quadriga_lib::generate_rays(B);
        REQUIRE(ra.size() == rb.size());
        double d = 0.0;
        arma::uword n_aff = 0, n_ray = 0;
        for (size_t l = 0; l < ra.size(); ++l)
            for (size_t f = 0; f < ra[l].size(); ++f)
            {
                const auto &a = ra[l][f], &b = rb[l][f];
                CHECK(a.vis_region.empty());
                REQUIRE(b.is_valid() == "");
                REQUIRE(arma::size(b.vis_region) == arma::size(4, b.n_ray(), b.n_freq()));
                n_aff += arma::accu(b.vis_region.row(2) < 1.0), n_ray += b.n_ray();
                REQUIRE(a.n_ray() == b.n_ray());
                d = std::max({d, arma::abs(a.delay - b.delay).max(), arma::abs(a.power - b.power).max() / a.power.max(),
                              arma::abs(a.aod - b.aod).max(), arma::abs(a.eoa - b.eoa).max(),
                              arma::abs(arma::vectorise(a.polmat - b.polmat)).max()});
            }
        CHECK(d < 1e-12);
        CHECK(n_aff > 0);
        CHECK(n_aff < n_ray);
        CHECK_THROWS_AS(quadriga_lib::export_rays_qrt("sns_export.qrt", B), std::invalid_argument);
        CHECK_THROWS_AS(quadriga_lib::export_rays_qrt("sns_export.qrt", A, rb), std::invalid_argument);
    }
}

// nearfield (TR 38.901 clause 7.6.13) in the layout pipeline: init_link_states keeps the flag, generate_rays writes the
// near-field scales and leaves all other ray data as without the flag, "drift" (default of "quadriga") throws in the
// channels, export_rays_qrt refuses the rays
TEST_CASE("attach_terminals - nearfield: scales in the rays, the rest unchanged, no drift, no QRT export")
{
    quadriga_lib::layout L = two_sites(uts().cols(0, 2), {3.5e9, 28.0e9});
    for (const char *method : {"38.901", "38.901_MF", "quadriga"})
    {
        INFO("method " << method);
        quadriga_lib::layout A = L, B = L;
        quadriga_lib::init_link_states(A, method);
        quadriga_lib::init_link_states(B, method, "nearfield");
        CHECK(!A.links.nearfield);
        CHECK(B.links.nearfield);
        const auto ra = quadriga_lib::generate_rays(A), rb = quadriga_lib::generate_rays(B);
        REQUIRE(ra.size() == rb.size());
        double d = 0.0;
        arma::uword n_one = 0, n_beta = 0;
        for (size_t l = 0; l < ra.size(); ++l)
            for (size_t f = 0; f < ra[l].size(); ++f)
            {
                const auto &a = ra[l][f], &b = rb[l][f];
                CHECK(a.nf_scale.empty());
                REQUIRE(b.is_valid() == "");
                REQUIRE(arma::size(b.nf_scale) == arma::size(b.n_ray(), b.n_freq()));
                n_one += arma::accu(b.nf_scale == 1.0), n_beta += arma::accu(b.nf_scale < 1.0);
                REQUIRE(a.n_ray() == b.n_ray());
                d = std::max({d, arma::abs(a.delay - b.delay).max(), arma::abs(a.power - b.power).max() / a.power.max(),
                              arma::abs(a.aod - b.aod).max(), arma::abs(a.eoa - b.eoa).max(),
                              arma::abs(arma::vectorise(a.polmat - b.polmat)).max()});
            }
        CHECK(d < 1e-12);
        CHECK(n_one > 0);
        CHECK(n_beta > 0);
        if (std::string(method) == "quadriga")
            CHECK_THROWS_AS(quadriga_lib::get_channels_from_rays(B, rb), std::invalid_argument);
        else
            CHECK_NOTHROW(quadriga_lib::get_channels_from_rays(B, rb));
        CHECK_THROWS_AS(quadriga_lib::export_rays_qrt("nf_export.qrt", B), std::invalid_argument);
        CHECK_THROWS_AS(quadriga_lib::export_rays_qrt("nf_export.qrt", A, rb), std::invalid_argument);
    }
}

// A panel with several elements per port (TR 38.901 4 x 8 panel, +-45 deg, 16 ports of 2 x 2 elements), turned, and
// the same panel with empty port weights (identity: one port per element), against oracles with the full array: RSRP
// by the public gbsm_channel, with visibility regions ("sns", spanning the whole panel) and near-field scales; the
// large-scale gain as the link gain plus the LOS gain of get_channels_planar. Ports 0 and 13 (5 and 37 without
// weights); the regions change the RSRP, so the comparison is not trivial
TEST_CASE("attach_terminals - a port of a large panel: both rules equal the full array, with sns and nearfield")
{
    quadriga_lib::layout L = two_sites(uts().cols(0, 2), {3.5e9});
    L.tx.orientation.row(0) = arma::rowvec{0.05, -0.1, 0.2};
    L.tx.orientation.row(1) = arma::rowvec{0.1, 0.15, -0.05};
    L.rx.orientation.row(1) = arma::rowvec{-0.15, 0.1, 0.2};
    auto ta = quadriga_lib::generate_antenna<double>("3gpp", NAN, 3.5e9, {}, {4, 8}, {}, {3}, {2, 4});
    const auto ra = quadriga_lib::generate_antenna<double>("xpol", NAN, 3.5e9);
    REQUIRE(ta.n_ports() == 16);
    arma::mat g_sns[2];
    for (int run = 0; run < 4; ++run)
    {
        const bool id = run == 3;
        const char *flag = run == 2 ? "nearfield" : run > 0 ? "sns" : "";
        INFO("flag " << flag << ", empty port weights " << id);
        if (id)
            ta.port_weights.reset();
        quadriga_lib::set_antenna(L, ta);
        quadriga_lib::init_link_states(L, "38.901", *flag ? quadriga_lib::flag_list(flag) : quadriga_lib::flag_list());
        const auto rays = quadriga_lib::generate_rays(L);
        for (arma::uword p : {id ? 5 : 0, id ? 37 : 13})
        {
            arma::mat g, h;
            const arma::uvec srv = quadriga_lib::attach_terminals(L, "rsrp", {p, 0}, rays, nullptr, &g);
            const arma::uvec srv_ls = quadriga_lib::attach_terminals(L, {}, {p, 0}, {}, nullptr, &h);
            for (arma::uword t = 0; t < 3; ++t)
                for (arma::uword i = 0; i < 3; ++i)
                {
                    const arma::uword l = link_of(L.links, site_of_node(i), t);
                    const double lg = link_gain(L, l, 0);
                    const arma::mat T = site_pos(L, l), R = L.rx.pos.col(t);
                    const quadriga_lib::channel<double> ch = quadriga_lib::gbsm_channel(ta, ra, rays[l][0], {"rays", "phase"}, 0, {lg}, T, R,
                                                                                        L.tx.orientation.col(i), L.rx.orientation.col(t));
                    double s = 0.0;
                    for (arma::uword k = 0; k < ch.coeff[0].n_slices; ++k)
                        for (arma::uword r = 0; r < ch.coeff[0].n_rows; ++r)
                            s += std::norm(ch.coeff[0](r, p, k));
                    CHECK(std::abs(g(t, i) - 10.0 * std::log10(0.5 * s)) < tol_ant);

                    // LOS gain of one unit path with the full array
                    double az = 0.0, el = 0.0;
                    direction(T, R, az, el);
                    arma::mat M(8, 1, arma::fill::zeros);
                    M(0, 0) = 1.0, M(6, 0) = -1.0;
                    arma::cx_cube cf;
                    arma::cube dl;
                    quadriga_lib::get_channels_planar<double>(ta, ra, T, L.tx.orientation.col(i), R, L.rx.orientation.col(t), arma::vec{az},
                                                              arma::vec{el}, arma::vec{az + pi}, arma::vec{-el}, arma::vec{1.0},
                                                              arma::vec{arma::norm(R - T)}, M, cf, dl, 3.5e9);
                    const double los = 0.5 * (std::norm(cf(0, p, 0)) + std::norm(cf(1, p, 0)));
                    CHECK(std::abs(h(t, i) - lg - 10.0 * std::log10(los)) < tol_ant);
                }
            CHECK(qd_layout_same_int(srv, argmax_rows(g)));
            CHECK(qd_layout_same_int(srv_ls, argmax_rows(h)));
            if (run < 2)
                g_sns[run] = arma::join_rows(g_sns[run], g);
        }
    }
    CHECK(arma::abs(g_sns[1] - g_sns[0]).max() > 0.1); // the regions change the RSRP
}

TEST_CASE("attach_terminals - RSRP with screens: the power of the phase channel of the first row, screens at its time")
{
    // One site, one UT on a five-row track from (60, -2, 1.5) at 1 m/s; a tall screen on the LOS ray of the first row at
    // time 0, which moves away along y; the LOS state fixed by name at 28 GHz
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
    quadriga_lib::init_link_states(L);
    const auto rays = quadriga_lib::generate_rays(L);
    quadriga_lib::layout Ls = L;
    Ls.screens.pos = arma::mat(arma::vec{57.0, -1.9, 1.5});
    Ls.screens.size = arma::mat(arma::vec{1.0, 4.0});
    Ls.screens.speed = {3.0};
    Ls.screens.direction = {1.5707963267948966};

    arma::mat g0, g1, g2;
    quadriga_lib::attach_terminals(L, "rsrp", {}, rays, nullptr, &g0);
    quadriga_lib::attach_terminals(Ls, "rsrp", {}, rays, nullptr, &g1);
    quadriga_lib::attach_terminals(Ls, "rsrp", {}, {}, nullptr, &g2); // own rays
    const auto ch = quadriga_lib::get_channels_from_rays(Ls, rays, {"rays", "phase"});
    REQUIRE(ch.size() == 1);
    double p = 0.0;
    for (arma::uword i = 0; i < ch[0].coeff[0].n_slices; ++i)
        for (arma::uword r = 0; r < ch[0].coeff[0].n_rows; ++r)
            p += std::norm(ch[0].coeff[0](r, 0, i));
    CHECK(std::abs(g1(0, 0) - 10.0 * std::log10(p / (double)ch[0].coeff[0].n_rows)) < 1e-9);
    CHECK(std::abs(g2(0, 0) - g1(0, 0)) < 1e-9);
    CHECK(g0(0, 0) - g1(0, 0) > 3.0); // the screen blocks the LOS ray at the first row

    // Row times from a 'time' column that starts at 5 s: the screen is placed so that it blocks at 5 s
    quadriga_lib::layout Lt = L;
    Lt.rx.speed.reset();
    Lt.rx.time = {5.0, 6.0, 7.0, 8.0, 9.0};
    quadriga_lib::init_link_states(Lt);
    const auto rays_t = quadriga_lib::generate_rays(Lt);
    quadriga_lib::layout Lts = Lt;
    Lts.screens = Ls.screens;
    Lts.screens.pos(1, 0) -= 5.0 * 3.0;
    arma::mat h0, h1;
    quadriga_lib::attach_terminals(Lt, "rsrp", {}, rays_t, nullptr, &h0);
    quadriga_lib::attach_terminals(Lts, "rsrp", {}, rays_t, nullptr, &h1);
    CHECK(h0(0, 0) - h1(0, 0) > 3.0);

    // The coupling gain ignores the screens
    arma::mat c0, c1;
    quadriga_lib::attach_terminals(L, {}, {}, {}, nullptr, &c0);
    quadriga_lib::attach_terminals(Ls, {}, {}, {}, nullptr, &c1);
    CHECK(c0(0, 0) == c1(0, 0));
}
