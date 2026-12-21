// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Tests of the channel pipeline of a layout, stage by stage: init_link_states (link states), generate_rays (rays) and
// get_channels_from_rays (channels), on small hand-built layouts of point drops and tracks.
// Oracles, all computed in this file from the documented rules and the public functions they name:
//  - seeds: the 64-bit FNV-1a hash of the base seed and the stream key (qd_layout_oracle_seed of the fixture)
//  - LOS state: sos_rand (Exp256) seeded by "los|<site>|<image>|<family>" at the first (x, y) of the terminal, at the
//    LOS_state_lambda of the NLOS conf file, below los_probability at d2d_out = max(d2D - d2d_in, 0)
//  - O2I state: the fields "io", "o2i_model", "d2din1", "d2din2", "o2i_dev" (sos_rand at 50, 50, 25, 25 m, sos_randn at
//    10 m) and the building shares of TR 38.901 Table 7.2-1 (0.8 in UMa, UMi), Table 7.2-3 (0.5 in RMa, the others in cars)
//    and Table 7.8-1A (0.8 in SMa)
//  - edited link states: the same terminal with the state fixed by the layout columns
//  - wrap image: brute force over the lattice points |m|, |n| <= 30, by 2D distance, then by the documented ring order
//  - rays: the GBSM chain of the section "Geometry-based stochastic model" called directly with the hashed seeds
//    (gbsm_init, gbsm_draw, path_loss, lsp_generate, ssf_clusters, ssf_rays, ssf_scatterers)
//  - link gain: -PL - O2I + 10 lg(SF) from path_loss, o2i_loss and lsp_generate at the snapshot positions, with the
//    random hE (column 10 of the "lsf" set) held at its value at the start of the track
//  - i_tx_node: the part of the call with all Tx nodes that belongs to the selected Tx nodes
// Fixtures: qd_test_layout.hpp (point drops, seed hash, wrap images, comparison of rays, par_data access).

#include <catch2/catch_test_macros.hpp>

#include "quadriga_layout.hpp"
#include "quadriga_sos.hpp"
#include "qd_test_layout.hpp"
#include "qd_helpers_layout.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <complex>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>
#include "qd_test_flags.hpp"

namespace
{
using spmap = std::unordered_map<std::string, double>;
using plmap = std::unordered_map<std::string, std::vector<double>>;
const std::string v19 = "3GPP_38.901_v19_";
const char *const qd_methods_all[3] = {"38.901", "38.901_MF", "quadriga"};

struct conf_t
{
    spmap sp;
    std::string pl;
    plmap pp;
};

// Overrides of the Tx sites in all layouts of this file: 4 NLOS clusters of 4 rays keep the random sets small (the
// "ray" set has 14·N·M + N generators), so that the suite runs fast; the oracles apply the same overrides
const spmap small_sets = {{"NumClusters", 5.0}, {"NumSubPaths", 4.0}, {"NumClusters_min", 0.0}};

// A shipped conf file by its name without the prefix, with the overrides
conf_t conf(const std::string &name)
{
    conf_t c;
    c.sp = quadriga_lib::conf_file_read("data/config/" + v19 + name + ".conf", {}, {}, &c.pl, &c.pp);
    for (const auto &kv : small_sets)
        c.sp[kv.first] = kv.second;
    return c;
}

arma::mat col3(double x, double y, double z) { return qd_layout_pt(x, y, z); }

// Two sites: BS1 with sectors 0 and 1 at (0, 0, 25), BS2 at (400, 30, 20); scenario 'scen' on the Tx side; the small
// random sets; terminals as point drops at the columns of 'ut' [3, n], named UT1, UT2, ...; one frequency 3.5 GHz; seed 4711
quadriga_lib::layout two_sites(const arma::mat &ut, const std::string &scen = "UMa")
{
    quadriga_lib::layout L;
    L.tx = qd_layout_points({"BS1", "BS1", "BS2"}, {0, 1, 0}, arma::mat{{0.0, 0.0, 400.0}, {0.0, 0.0, 30.0}, {25.0, 25.0, 20.0}},
                            arma::vec{0.0, 2.0943951, 3.14159265});
    L.tx.scenario = {scen, scen, scen};
    for (const auto &kv : small_sets)
        L.tx.scenpar_override[kv.first] = arma::vec(3, arma::fill::value(kv.second));
    std::vector<std::string> names;
    std::vector<unsigned> sec;
    for (arma::uword i = 0; i < ut.n_cols; ++i)
        names.push_back("UT" + std::to_string(i + 1)), sec.push_back(0);
    L.rx = qd_layout_points(names, sec, ut);
    L.center_freq = {3.5e9};
    L.seed = 4711;
    return L;
}

// Four outdoor UTs
arma::mat four_uts() { return arma::mat{{120.0, -90.0, 260.0, 350.0}, {40.0, 150.0, -70.0, 160.0}, {1.5, 1.5, 1.5, 1.5}}; }

// Link of site s and terminal t, or n_link if there is none
arma::uword link_of(const quadriga_lib::layout_links &K, arma::uword s, arma::uword t)
{
    for (arma::uword l = 0; l < K.n_link(); ++l)
        if (K.i_tx[l] == s && K.i_rx[l] == t)
            return l;
    return K.n_link();
}

// One value of a uniform (or normal) SOS field of one generator at (x, y)
double field(double dist, double x, double y, long long seed, bool normal = false)
{
    arma::mat xy = {{x, y}}, val;
    if (normal)
        quadriga_lib::sos_randn<double>(arma::vec{dist}, xy, val, arma::mat(), arma::vec(), "Exp256", seed);
    else
        quadriga_lib::sos_rand<double>(arma::vec{dist}, xy, val, arma::mat(), arma::vec(), "Exp256", seed);
    return val(0, 0);
}

// Wrap image of site position (sx, sy) for a point: strict minimum over the documented order
arma::uword nearest_image(const arma::mat &images, double sx, double sy, double x, double y)
{
    arma::uword best = 0;
    double d = arma::datum::inf;
    for (arma::uword k = 0; k < images.n_cols; ++k)
    {
        const double e = std::hypot(x - sx - images(0, k), y - sy - images(1, k));
        if (e < d)
            d = e, best = k;
    }
    return best;
}

// Nearest lattice point m a1 + n a2 (one vector: m a1) to (x, y), relative to the site: brute force over |m|, |n| <= 30
// by distance, then index; index by the documented ring order
struct lattice_image
{
    long long m = 0, n = 0;
    arma::uword index = 0;
    double dx = 0.0, dy = 0.0, dist = 0.0;
};
arma::uword ring_index(long long m, long long n, bool two)
{
    if (!two)
        return (arma::uword)(m > 0 ? 2 * m - 1 : -2 * m);
    const long long k = std::max({std::llabs(m), std::llabs(n), std::llabs(m + n)});
    if (k == 0)
        return 0;
    const long long base = 1 + 3 * k * (k - 1);
    // Representatives (k - j, j), j = 0..k-1, (-j, k), j = 0..k-1, (k, -j), j = 1..k, each followed by its negative
    for (long long s = 0; s < 2; ++s)
    {
        const long long a = s ? -m : m, b = s ? -n : n;
        for (long long j = 0; j < k; ++j)
            if (a == k - j && b == j)
                return (arma::uword)(base + 2 * j + s);
        for (long long j = 0; j < k; ++j)
            if (a == -j && b == k)
                return (arma::uword)(base + 2 * (k + j) + s);
        for (long long j = 1; j <= k; ++j)
            if (a == k && b == -j)
                return (arma::uword)(base + 2 * (2 * k + j - 1) + s);
    }
    return (arma::uword)-1;
}
lattice_image nearest_lattice_image(const arma::mat &wrap, double x, double y)
{
    const bool two = wrap.n_cols == 2;
    const double ax = wrap(0, 0), ay = wrap(1, 0), bx = two ? wrap(0, 1) : 0.0, by = two ? wrap(1, 1) : 0.0;
    lattice_image best;
    best.dist = arma::datum::inf, best.index = (arma::uword)-1;
    for (long long m = -30; m <= 30; ++m)
        for (long long n = two ? -30 : 0; n <= (two ? 30 : 0); ++n)
        {
            const double dx = (double)m * ax + (double)n * bx, dy = (double)m * ay + (double)n * by, e = std::hypot(x - dx, y - dy);
            if (e > best.dist)
                continue;
            const arma::uword i = ring_index(m, n, two);
            if (e < best.dist || i < best.index)
                best.m = m, best.n = n, best.index = i, best.dx = dx, best.dy = dy, best.dist = e;
        }
    return best;
}

// The GBSM chain for the links at 'rx' [3, n] of one site at 'tx' [3, 1], one conf and one seed; 'rx_all' are the
// positions of all links of the group (bias removal of "quadriga"); rays [n][n_freq] (TR methods) or [n][1]
std::vector<std::vector<quadriga_lib::gbsm_rays>> chain(const std::string &method, const conf_t &c, long long seed, const arma::mat &tx,
                                                        const arma::mat &rx, const arma::u32_vec &fl, const arma::vec &d2d,
                                                        const std::vector<bool> &o2i, const arma::vec &fc, const arma::mat &rx_all,
                                                        bool scat = false, double anchor = 2.0e9, bool polvar = false, bool dual = false)
{
    const bool qd = method == "quadriga", mf = method == "38.901_MF";
    const std::string preset = qd ? "Comb256" : "Exp256";
    const spmap &sp = c.sp;
    const arma::uword n = rx.n_cols, F = fc.n_elem, N = (arma::uword)sp.at("NumClusters") - 1;
    arma::mat rot;
    arma::cube ph = quadriga_lib::gbsm_init(sp, "lsf", qdt_flags({{"dual", dual}}), -1, seed, preset, (qd) ? arma::mat(qd ? tx : arma::mat()) : arma::mat(), (qd) ? arma::mat(qd ? rx_all : arma::mat()) : arma::mat(), &rot);
    arma::mat rnd, sf, eod, rc;
    arma::cx_mat gre;
    rnd = quadriga_lib::gbsm_draw(sp, "lsf", ph, tx, rx, qdt_flags({{"dual", dual}}), -1, rot, preset, fl);
    quadriga_lib::path_loss(c.pl, c.pp, sp, fc, tx, rx, &sf, qd ? d2d : arma::vec(), arma::vec(rnd.col(10)));
    arma::cube lsp, mu, sg;
    arma::vec toa;
    const bool gr = sp.at("GR_enabled") != 0.0;
    lsp = quadriga_lib::lsp_generate(sp, fc, tx, rx, rnd, sf, {}, &toa, gr ? &gre : nullptr, &eod, &mu, &sg);
    ph = quadriga_lib::gbsm_init(sp, "cluster", {}, -1, seed, preset, {}, {}, &rot);
    rc = quadriga_lib::gbsm_draw(sp, "cluster", ph, tx, rx, qdt_flags({{"dual", dual}}), -1, rot, preset, fl);
    std::vector<std::vector<quadriga_lib::gbsm_rays>> out(n);
    arma::cube D, P, AOD, EOD, AOA, EOA;
    std::vector<quadriga_lib::gbsm_rays> rays;
    if (qd)
    {
        quadriga_lib::ssf_clusters(sp, tx, rx, lsp, rc, D, P, AOD, EOD, AOA, EOA, method, {}, {}, eod, toa, gre, o2i);
        arma::mat rr;
        ph = quadriga_lib::gbsm_init(sp, "ray", {}, -1, seed, preset, {}, {}, &rot);
        rr = quadriga_lib::gbsm_draw(sp, "ray", ph, tx, rx, qdt_flags({{"dual", dual}}), -1, rot, preset, fl, fc);
        const arma::cube rnd_ray(rr.memptr(), rr.n_rows, rr.n_cols, 1);
        rays = quadriga_lib::ssf_rays(sp, tx, rx, fc, lsp, mu, sg, D, P, AOD, EOD, AOA, EOA, rnd_ray, {}, method, 0,
                                      gre);
        for (arma::uword i = 0; i < n; ++i)
            out[i].push_back(rays[i]);
    }
    else
    {
        arma::cube rf(n, N, F), rr;
        for (arma::uword k = 0; k < F; ++k)
        {
            ph = quadriga_lib::gbsm_init(sp, ((arma::sword)k < 0 ? "cluster" : "clsf"), {}, (arma::sword)k, seed, preset, {}, {}, &rot);
            arma::mat x;
            x = quadriga_lib::gbsm_draw(sp, ((arma::sword)k < 0 ? "cluster" : "clsf"), ph, tx, rx, qdt_flags({{"dual", dual}}), (arma::sword)k, rot, preset, fl);
            rf.slice(k) = x;
            ph = quadriga_lib::gbsm_init(sp, "ray", {}, (arma::sword)k, seed, preset, {}, {}, &rot);
            x = quadriga_lib::gbsm_draw(sp, "ray", ph, tx, rx, qdt_flags({{"dual", dual}}), (arma::sword)k, rot, preset, fl, fc);
            if (k == 0)
                rr.set_size(n, x.n_cols, F);
            rr.slice(k) = x;
        }
        if (mf)
        {
            arma::cube la;
            la = quadriga_lib::lsp_generate(sp, arma::vec{anchor}, tx, rx, rnd);
            quadriga_lib::ssf_clusters(sp, tx, rx, lsp, rc, D, P, AOD, EOD, AOA, EOA, method, rf, la, eod, toa, gre, o2i);
            for (arma::uword k = 0; k < F; ++k)
            {
                rays = quadriga_lib::ssf_rays(sp, tx, rx, fc, lsp, mu, sg, D, P, AOD, EOD, AOA, EOA, rr,
                                              qdt_flags({{"polvar", polvar}}), method, k, gre);
                for (arma::uword i = 0; i < n; ++i)
                    out[i].push_back(rays[i]);
            }
        }
        else
            for (arma::uword k = 0; k < F; ++k)
            {
                const arma::cube lk = lsp.cols(k, k), mk = mu.cols(k, k), sk = sg.cols(k, k), rfk = rf.slices(k, k), rrk = rr.slices(k, k);
                const arma::cx_mat grk = gr ? arma::cx_mat(gre.col(k)) : arma::cx_mat();
                quadriga_lib::ssf_clusters(sp, tx, rx, lk, rc, D, P, AOD, EOD, AOA, EOA, method, rfk, {}, arma::mat(eod.col(k)), toa, grk, o2i);
                rays = quadriga_lib::ssf_rays(sp, tx, rx, arma::vec{fc(k)}, lk, mk, sk, D, P, AOD, EOD, AOA, EOA, rrk,
                                              qdt_flags({{"polvar", polvar}}), method, 0, grk);
                for (arma::uword i = 0; i < n; ++i)
                    out[i].push_back(rays[i]);
            }
    }
    if (scat || qd)
        for (auto &v : out)
            for (auto &r : v)
                quadriga_lib::ssf_scatterers(r);
    return out;
}

// Link gain -PL - O2I + 10 lg(SF) at frequency k for the snapshot positions T, R [3, n] of a link whose segment starts at
// (t0, r0), and optionally the K-factor ratio K(position) / K(start); 'o2i' [4] the inputs of o2i_loss drawn at 'o2i_at' (empty: the start; column 3 is recomputed at other positions from the field
// "o2i_dev|<family>" with base seed 'base'); 'model' empty = no O2I loss; 'hold' = false draws hE at each position; 'dual': dual mobility
arma::vec gain(const std::string &method, const conf_t &c, long long seed, const arma::mat &t0, const arma::mat &r0, const arma::mat &T,
               const arma::mat &R, double floor_id, double d2d, const arma::vec &fc, arma::uword k, const std::string &model = "",
               const arma::rowvec &o2i = {}, double dmax = 25.0, long long base = 0, const std::string &family = "", bool hold = true,
               const arma::mat &rx_all = {}, arma::vec *kf_ratio = nullptr, bool dual = false,
               const arma::mat &o2i_at = {})
{
    const bool qd = method == "quadriga";
    const std::string preset = qd ? "Comb256" : "Exp256";
    const arma::uword n = R.n_cols;
    arma::mat rot;
    const arma::cube ph = quadriga_lib::gbsm_init(c.sp, "lsf", qdt_flags({{"dual", dual}}), -1, seed, preset, (qd) ? arma::mat(qd ? t0 : arma::mat()) : arma::mat(), (qd) ? arma::mat(qd ? rx_all : arma::mat()) : arma::mat(), &rot);
    arma::mat rnd0, rnd, sf, sf0;
    const arma::u32_vec fl0(1, arma::fill::value((arma::u32)floor_id)), fl(n, arma::fill::value((arma::u32)floor_id));
    rnd0 = quadriga_lib::gbsm_draw(c.sp, "lsf", ph, t0, r0, qdt_flags({{"dual", dual}}), -1, rot, preset, fl0);
    rnd = quadriga_lib::gbsm_draw(c.sp, "lsf", ph, T, R, qdt_flags({{"dual", dual}}), -1, rot, preset, fl);
    const arma::vec he = hold ? arma::vec(n, arma::fill::value(rnd0(0, 10))) : arma::vec(rnd.col(10));
    const arma::mat pl = quadriga_lib::path_loss(c.pl, c.pp, c.sp, fc, T, R, &sf, qd ? arma::vec(n, arma::fill::value(d2d)) : arma::vec(), he);
    arma::cube lsp;
    lsp = quadriga_lib::lsp_generate(c.sp, fc, T, R, rnd, sf);
    if (kf_ratio != nullptr) // K-factor at the positions over the K-factor at the start
    {
        arma::cube lsp0;
        quadriga_lib::path_loss(c.pl, c.pp, c.sp, fc, t0, r0, &sf0, qd ? arma::vec{d2d} : arma::vec(), arma::vec{rnd0(0, 10)});
        lsp0 = quadriga_lib::lsp_generate(c.sp, fc, t0, r0, rnd0, sf0);
        kf_ratio->set_size(n);
        for (arma::uword i = 0; i < n; ++i)
            (*kf_ratio)(i) = lsp(i, k, 1) / lsp0(0, k, 1);
    }
    arma::vec g(n);
    for (arma::uword i = 0; i < n; ++i)
        g(i) = -pl(i, k) + 10.0 * std::log10(lsp(i, k, 2));
    if (!model.empty())
    {
        arma::mat x(n, 4);
        for (arma::uword i = 0; i < n; ++i)
        {
            x.row(i) = o2i;
            const arma::mat &at = o2i_at.is_empty() ? r0 : o2i_at; // where the O2I values were drawn
            if (R(0, i) != at(0, 0) || R(1, i) != at(1, 0))
                x(i, 3) = field(10.0, R(0, i), R(1, i), qd_layout_oracle_seed(base, "o2i_dev|" + family), true);
        }
        const arma::mat loss = quadriga_lib::o2i_loss(fc, x, {model}, arma::vec{1.0}, dmax);
        g -= loss.col(k);
    }
    return g;
}
} // namespace

TEST_CASE("init_link_states - input validation")
{
    auto ok = [] { return two_sites(four_uts()); };
    auto thr = [](quadriga_lib::layout L, const std::string &method, const arma::vec &o2i_low, bool pv, double anchor,
                  const std::string &preset, arma::sword seed, const std::string &msg)
    {
        const std::string e = qd_layout_throws([&] { quadriga_lib::init_link_states(L, method, qdt_flags({{"polvar", pv}}), {anchor}, o2i_low, {}, preset, seed); });
        CHECK(e == msg);
        CHECK(L.links.empty()); // a failed call leaves the layout unchanged
        CHECK(L.seed == 4711);
    };
    {
        quadriga_lib::layout L = ok();
        CHECK_NOTHROW(quadriga_lib::init_link_states(L));
        CHECK(L.links.n_link() == 8);
    }
    SECTION("method and options")
    {
        thr(ok(), "38.902", {}, false, 2e9, "", -1, "Input 'method' must be '38.901', '38.901_MF', '38.901_LB', '38.901_MF_LB' or 'quadriga'.");
        thr(ok(), "38.901", arma::vec{0.5, 0.5}, false, 2e9, "", -1, "Input 'o2i_low' must be empty or one value in [0, 1].");
        thr(ok(), "38.901", arma::vec{1.5}, false, 2e9, "", -1, "Input 'o2i_low' must be empty or one value in [0, 1].");
        thr(ok(), "quadriga", {}, true, 2e9, "", -1, "Flag 'polvar' applies to the TR methods only.");
        {
            quadriga_lib::layout L = ok();
            CHECK(qd_layout_throws([&] { quadriga_lib::init_link_states(L, "38.901", "bogus"); }) == "Input 'flags' has the unknown flag 'bogus'; allowed: 'polvar', 'sns', 'nearfield', 'blockage', 'selfblock'.");
        }
        thr(ok(), "38.901_MF", {}, false, 0.0, "", -1, "Input 'anchor': entry 'anchor_freq' must be positive and finite.");
        thr(ok(), "38.901", {}, false, 2e9, "Comb999", -1, "Input 'sos_preset' is not a known preset ('Comb999').");
        thr(ok(), "38.901", {}, false, 2e9, "", -2, "Input 'seed' must be >= -1.");
        auto thr_b = [](double bandwidth, arma::uword n_ray_max, const std::string &method, const std::string &msg)
        {
            quadriga_lib::layout L = two_sites(four_uts());
            CHECK(qd_layout_throws([&] { quadriga_lib::init_link_states(L, method, {}, {2e9, bandwidth, (double)n_ray_max}); }) == msg);
            CHECK(L.links.empty());
        };
        thr_b(-1.0, 100, "38.901_LB", "Input 'anchor': entry 'bandwidth' must be finite and >= 0.");
        thr_b(INFINITY, 100, "38.901_LB", "Input 'anchor': entry 'bandwidth' must be finite and >= 0.");
        thr_b(1e8, 100, "38.901", "Input 'anchor': entry 'bandwidth' applies to the methods '38.901_LB' and '38.901_MF_LB' only.");
        thr_b(1e8, 100, "quadriga", "Input 'anchor': entry 'bandwidth' applies to the methods '38.901_LB' and '38.901_MF_LB' only.");
        thr_b(1e8, 0, "38.901_LB", "Input 'anchor': entry 'n_ray_max' must be an integer from 1 to 1000.");
        thr_b(1e8, 1001, "38.901_MF_LB", "Input 'anchor': entry 'n_ray_max' must be an integer from 1 to 1000.");
        thr_b(0.0, 50, "38.901_MF", "Input 'anchor': entry 'n_ray_max' applies to the methods '38.901_LB' and '38.901_MF_LB' only.");
        {
            quadriga_lib::layout L = two_sites(four_uts()); // NaN entries keep the defaults; at most 3 entries
            CHECK_NOTHROW(quadriga_lib::init_link_states(L, "38.901_LB", {}, {NAN, 1e8, NAN}));
            CHECK(L.links.anchor_freq == 2e9);
            CHECK(L.links.bandwidth == 1e8);
            CHECK(L.links.n_ray_max == 100);
            CHECK(qd_layout_throws([&] { quadriga_lib::init_link_states(L, "38.901", {}, {2e9, 0.0, 100.0, 1.0}); }) == "Input 'anchor' must have at most 3 entries.");
        }
    }
    SECTION("layout")
    {
        quadriga_lib::layout L = ok();
        L.center_freq.reset();
        thr(L, "38.901", {}, false, 2e9, "", -1, "Member 'center_freq' of 'layout' must not be empty; set the simulation frequencies.");
        L = ok();
        L.tx.pos(0, 1) = 5.0; // sectors of a site at different positions
        const std::string e = qd_layout_throws([&] { quadriga_lib::init_link_states(L); });
        CHECK(e.rfind("Input 'layout' is not valid: tx: ", 0) == 0);
        L = ok();
        L.tx.scenario.clear();
        thr(L, "38.901", {}, false, 2e9, "", -1, "No scenario for site 'BS1' and terminal 'UT1': set 'scenario' on the Tx or the Rx side.");
        L = ok();
        L.rx.scenario = {"", "no_such_scenario", "", ""};
        thr(L, "38.901", {}, false, 2e9, "", -1,
            "Terminal 'UT2': scenario 'no_such_scenario' is neither a scenario family nor a conf file in 'config_dirs' or the shipped folder.");
        L = ok();
        L.rx.indoor = {1, 1, 1, 1};
        L.rx.d2d_in = {5.0, 30.0, 5.0, 5.0};
        thr(L, "38.901", {}, false, 2e9, "", -1, "Terminal 'UT2': 'd2d_in' of 30 m is above the maximum indoor distance 25 m of the family 'UMa'.");
        L.rx.d2d_in = {5.0, 30.123456789, 5.0, 5.0}; // 6 significant digits in the message
        thr(L, "38.901", {}, false, 2e9, "", -1, "Terminal 'UT2': 'd2d_in' of 30.1235 m is above the maximum indoor distance 25 m of the family 'UMa'.");
    }
    SECTION("segments")
    {
        // A segment that starts at a site position, and indoor distances that differ between segment starts
        quadriga_lib::layout L = ok();
        L.rx = qd_layout_points({"UT1"}, {0}, arma::mat{{10.0, 0.0}, {100.0, 0.0}, {1.5, 25.0}});
        L.rx.scenario = {"UMa", "UMa_NLOS"};
        thr(L, "38.901", {}, false, 2e9, "", -1, "Terminal 'UT1': a later segment starts at the position of site 'BS1'; a segment start needs a LOS path of non-zero length.");
        L.rx = qd_layout_points({"UT1"}, {0}, arma::mat{{10.0, 20.0, 30.0}, {100.0, 100.0, 100.0}, {1.5, 1.5, 1.5}});
        L.rx.indoor = {1, 1, 3};
        L.rx.d2d_in = {5.0, 5.0, 8.0};
        thr(L, "38.901", {}, false, 2e9, "", -1, "Terminal 'UT1': 'd2d_in' is 5 m and 8 m at the starts of its segments; a terminal has one indoor distance.");
    }
    SECTION("rules of the pipeline")
    {
        // A lattice basis at 120 degrees describes the same lattice, but +-(a1 - a2) are not its nearest images
        quadriga_lib::layout L = ok();
        L.wrap = arma::mat{{500.0, -250.0}, {0.0, 433.0}};
        CHECK(qd_layout_throws([&] { quadriga_lib::init_link_states(L); })
                  .rfind("Input 'layout' is not valid: Member 'wrap' must have columns a1, a2 with 0 <= a1.a2 <= min(|a1|^2, |a2|^2) / 2", 0) == 0);
        L.wrap = arma::mat{{500.0, 250.0}, {0.0, 433.0}}; // the reduced basis of the same lattice
        CHECK_NOTHROW(quadriga_lib::init_link_states(L));
        // The panels of a terminal move together
        L = ok();
        L.rx = qd_layout_points({"UT1", "UT1"}, {0, 1}, arma::mat{{120.0, 120.0}, {40.0, 40.0}, {1.5, 1.5}});
        L.rx.speed = {0.0, 10.0};
        thr(L, "38.901", {}, false, 2e9, "", -1,
            "Input 'layout' is not valid: rx: Nodes 'UT1' (sectors 0 and 1): must have equal 'speed', 'time' and 'direction' in each row.");
        // An exact conf name and a fixed indoor state that contradict each other
        L = ok();
        L.rx.scenario = {"UMa_LOS", "", "", ""};
        L.rx.indoor = {1, -1, -1, -1};
        thr(L, "38.901", {}, false, 2e9, "", -1, "Terminal 'UT1': the conf 'UMa_LOS' fixes an outdoor state, but 'indoor' is 1.");
        L.rx.scenario = {"UMa_NLOS_O2I", "", "", ""};
        L.rx.indoor = {0, -1, -1, -1};
        thr(L, "38.901", {}, false, 2e9, "", -1, "Terminal 'UT1': the conf 'UMa_NLOS_O2I' fixes a building state, but 'indoor' is 0.");
    }
    SECTION("links that are not valid are replaced")
    {
        quadriga_lib::layout L = ok();
        L.links.i_tx = {7}; // not valid: one member has an entry, the others none
        CHECK_NOTHROW(quadriga_lib::init_link_states(L));
        CHECK(L.links.is_valid().empty());
    }
}

TEST_CASE("init_link_states - family to conf resolution, exact names and user conf files")
{
    // Families give all four confs; an exact name on the Rx side wins over the family of the site and fixes LOS and
    // building state; a full file stem is accepted; a name that is no family and no table conf is a user conf file
    quadriga_lib::layout L = two_sites(four_uts());
    L.rx.indoor = {0, 1, 2, -1};
    L.rx.d2d_in = {arma::datum::nan, 8.0, arma::datum::nan, arma::datum::nan};
    quadriga_lib::init_link_states(L);
    const auto &K = L.links;
    for (const char *n : {"UMa_LOS", "UMa_NLOS", "UMa_LOS_O2I", "UMa_NLOS_O2I"})
        CHECK(std::count(K.conf_names.begin(), K.conf_names.end(), std::string(n)) == 1);
    REQUIRE(K.conf_files.size() == K.conf_names.size());
    for (size_t i = 0; i < K.conf_names.size(); ++i)
    {
        CHECK(std::filesystem::path(K.conf_files[i]).filename().string() == v19 + K.conf_names[i] + ".conf");
        CHECK(std::filesystem::exists(K.conf_files[i]));
    }
    REQUIRE(K.n_link() == 8);
    for (arma::uword l = 0; l < 8; ++l)
    {
        const arma::uword t = K.i_rx[l];
        CHECK(K.i_tx[l] == l % 2); // terminal-major order
        CHECK(t == l / 2);
        const bool building = K.indoor[l] == 1 || K.indoor[l] == 3;
        const std::string expect = std::string("UMa_") + (K.los[l] ? "LOS" : "NLOS") + (building ? "_O2I" : "");
        CHECK(K.conf_names[K.i_conf[l]] == expect);
        if (t < 3)
            CHECK(K.indoor[l] == L.rx.indoor[t]);
        if (t != 1)
            CHECK((K.d2d_in[l] == 0.0) == !building); // car and outdoor UTs: 0
        else
            CHECK(K.d2d_in[l] == 8.0);
        CHECK(K.i_segment[l] == 0);
        CHECK(K.image[l] == 0);
    }

    // Plain copies of a shipped file keep its ShortName line; the confs of the family table still find the shipped
    // file under its full name before any short name
    auto copy_conf = [](const std::string &src, const std::string &dst)
    { std::filesystem::copy_file(src, dst); };
    L.rx.scenario = {"UMi_NLOS", v19 + "UMa_LOS_O2I", "my_scen", ""};
    L.rx.indoor.reset(), L.rx.d2d_in.reset();
    qd_layout_files F("init_link_states_conf");
    copy_conf("data/config/" + v19 + "UMa_LOS.conf", F.path("my_scen.conf"));
    quadriga_lib::init_link_states(L, "38.901", {}, {}, {}, {}, "", -1, {F.dir});
    for (arma::uword l = 0; l < 2; ++l)
    {
        CHECK(K.conf_names[K.i_conf[l]] == "UMi_NLOS");
        CHECK(K.los[l] == 0);
        CHECK(K.indoor[l] == 0);
        CHECK(K.conf_names[K.i_conf[l + 2]] == "UMa_LOS_O2I");
        CHECK(K.los[l + 2] == 1);
        CHECK(K.indoor[l + 2] == 1);
        CHECK(K.d2d_in[l + 2] > 0.0);
        CHECK(K.conf_names[K.i_conf[l + 4]] == "my_scen");
        CHECK(K.indoor[l + 4] == 0);
    }
    for (const char *n : {"UMi_LOS", "UMi_NLOS", "UMi_LOS_O2I", "UMi_NLOS_O2I", "my_scen"})
        CHECK(std::count(K.conf_names.begin(), K.conf_names.end(), std::string(n)) == 1);
    const auto it = std::find(K.conf_names.begin(), K.conf_names.end(), std::string("my_scen"));
    CHECK(std::filesystem::path(K.conf_files[(size_t)(it - K.conf_names.begin())]) == std::filesystem::path(F.path("my_scen.conf")));
    const auto it_los = std::find(K.conf_names.begin(), K.conf_names.end(), std::string("UMa_LOS"));
    REQUIRE(it_los != K.conf_names.end());
    CHECK(std::filesystem::path(K.conf_files[(size_t)(it_los - K.conf_names.begin())]).filename() == v19 + "UMa_LOS.conf");
    CHECK(K.conf_files[(size_t)(it_los - K.conf_names.begin())].find(F.dir) == std::string::npos);

    // A family-table name gives the links of the full file name. A user file replaces the shipped file under the
    // short name (file names come before short names) and under the full name of the shipped file
    auto links_of = [&](const std::string &scenario, const std::vector<std::string> &dirs)
    {
        L.rx.scenario = {scenario, scenario, scenario, scenario};
        quadriga_lib::init_link_states(L, "38.901", {}, {}, {}, {}, "", -1, dirs);
        std::vector<std::string> out;
        for (arma::uword l = 0; l < K.n_link(); ++l)
            out.push_back(K.conf_names[K.i_conf[l]] + " " + std::filesystem::path(K.conf_files[K.i_conf[l]]).generic_string() + " " + std::to_string(K.los[l]) +
                          " " + std::to_string(K.indoor[l]));
        return out;
    };
    const std::vector<std::string> ref_links = links_of(v19 + "UMa_NLOS", {});
    REQUIRE(ref_links.size() == 8);
    CHECK(ref_links[0].find("/" + v19 + "UMa_NLOS.conf") != std::string::npos);
    CHECK(links_of("UMa_NLOS", {}) == ref_links);
    copy_conf("data/config/" + v19 + "UMa_LOS.conf", F.path("UMa_NLOS.conf"));
    const std::vector<std::string> by_short = links_of("UMa_NLOS", {F.dir});
    REQUIRE(by_short.size() == 8);
    CHECK(by_short[0].find(F.path("UMa_NLOS.conf")) != std::string::npos);
    std::filesystem::remove(F.path("UMa_NLOS.conf"));
    copy_conf("data/config/" + v19 + "UMa_LOS.conf", F.path(v19 + "UMa_NLOS.conf"));
    const std::vector<std::string> own = links_of("UMa_NLOS", {F.dir});
    REQUIRE(own.size() == 8);
    CHECK(own[0].find(F.path(v19 + "UMa_NLOS.conf")) != std::string::npos);
    CHECK(links_of("UMa_NLOS", {}) == ref_links);

    // A conf that several families share belongs to the first of them: InH_LOS to InH_Open, with its NLOS conf
    L.rx.scenario = {"InH_LOS", "", "", ""};
    quadriga_lib::init_link_states(L);
    CHECK(K.conf_names[K.i_conf[0]] == "InH_LOS");
    CHECK(K.los[0] == 1);
    CHECK(std::count(K.conf_names.begin(), K.conf_names.end(), std::string("InH_NLOS")) == 1);
}

TEST_CASE("init_link_states - LOS and O2I states follow the documented draws")
{
    // 30 UTs at 1.5 m and 7.5 m (floor 3) on a spiral around BS1; all states drawn; the oracle evaluates the fields
    // one point at a time, so the states cannot depend on the other terminals
    arma::mat ut(3, 30);
    for (arma::uword i = 0; i < 30; ++i)
    {
        const double r = 40.0 + 14.0 * (double)i, a = 0.7 * (double)i;
        ut(0, i) = r * std::cos(a), ut(1, i) = r * std::sin(a), ut(2, i) = (i % 3 == 0) ? 7.5 : 1.5;
    }
    quadriga_lib::layout L = two_sites(ut);
    quadriga_lib::init_link_states(L);
    const auto &K = L.links;
    REQUIRE(K.n_link() == 60);
    REQUIRE(K.o2i_rnd.n_rows == 30);
    const double lambda = conf("UMa_NLOS").sp.at("LOS_state_lambda");
    CHECK(lambda == 50.0);
    const char *site[2] = {"BS1", "BS2"};
    const double sx[2] = {0.0, 400.0}, sy[2] = {0.0, 30.0}, sz[2] = {25.0, 20.0};
    arma::uword n_building = 0, n_los = 0;
    for (arma::uword t = 0; t < 30; ++t)
    {
        const double x = ut(0, t), y = ut(1, t), z = ut(2, t);
        const bool building = field(50.0, x, y, qd_layout_oracle_seed(4711, "io|UMa")) < 0.8;
        const double c0 = field(50.0, x, y, qd_layout_oracle_seed(4711, "o2i_model|UMa"));
        const double c1 = field(25.0, x, y, qd_layout_oracle_seed(4711, "d2din1|UMa"));
        const double c2 = field(25.0, x, y, qd_layout_oracle_seed(4711, "d2din2|UMa"));
        const double c3 = field(10.0, x, y, qd_layout_oracle_seed(4711, "o2i_dev|UMa"), true);
        CHECK(std::abs(K.o2i_rnd(t, 0) - c0) < 1e-12);
        CHECK(std::abs(K.o2i_rnd(t, 1) - c1) < 1e-12);
        CHECK(std::abs(K.o2i_rnd(t, 2) - c2) < 1e-12);
        CHECK(std::abs(K.o2i_rnd(t, 3) - c3) < 1e-12);
        CHECK(K.o2i_model[t] == (c0 < 0.5 ? 0u : 1u)); // stored for every terminal, also outdoors (edited states)
        n_building += building;
        const int floor = std::max((int)std::floor((z - 1.5) / 3.0 + 0.5) + 1, 1);
        for (arma::uword s = 0; s < 2; ++s)
        {
            const arma::uword l = link_of(K, s, t);
            REQUIRE(l < K.n_link());
            CHECK(K.indoor[l] == (building ? 1 : 0));
            const double d2d = building ? std::min(c1, c2) * 25.0 : 0.0;
            CHECK(std::abs(K.d2d_in[l] - d2d) < 1e-9);
            CHECK(K.floor_id[l] == (building ? (arma::u32)(floor - 1) : 0u));
            const double d2D = std::hypot(x - sx[s], y - sy[s]);
            const arma::vec p = quadriga_lib::los_probability("UMa", arma::vec{sz[s]}, arma::vec{z},
                                                              arma::vec{std::max(d2D - d2d, 0.0)});
            const double u = field(lambda, x, y, qd_layout_oracle_seed(4711, std::string("los|") + site[s] + "|0|UMa"));
            CHECK(K.los[l] == (u < p(0) ? 1u : 0u));
            n_los += K.los[l];
            const std::string cname = std::string("UMa_") + (K.los[l] ? "LOS" : "NLOS") + (building ? "_O2I" : "");
            CHECK(K.conf_names[K.i_conf[l]] == cname);
            CHECK(K.gbsm_seed[l] == qd_layout_oracle_seed(4711, std::string("gbsm|") + site[s] + "|0|" + cname));
        }
    }
    CHECK(n_building > 5); // the layout has both states, so the checks above see both branches
    CHECK(n_building < 30);
    CHECK(n_los > 2);
    CHECK(n_los < 58);
    CHECK(K.seed == 4711);
    CHECK(K.method == "38.901");
    CHECK(K.sos_preset == "Exp256");

    // InF with d_clutter: the LOS state is correlated over d_clutter / 2, and the clutter reaches los_probability
    quadriga_lib::layout M = two_sites(ut * 0.2, "InF_SL");
    M.tx.pos.row(2).fill(8.0);
    M.tx.clutter = arma::mat(3, 3, arma::fill::value(arma::datum::nan));
    M.tx.clutter.row(0).fill(20.0), M.tx.clutter.row(1).fill(0.4);
    quadriga_lib::init_link_states(M);
    arma::uword n_inf = 0;
    for (arma::uword l = 0; l < M.links.n_link(); ++l)
    {
        const arma::uword s = M.links.i_tx[l], t = M.links.i_rx[l];
        const double x = M.rx.pos(0, t), y = M.rx.pos(1, t);
        const double d2D = std::hypot(x - M.tx.pos(0, 2 * s), y - M.tx.pos(1, 2 * s));
        const arma::vec p = quadriga_lib::los_probability("InF_SL", arma::vec{8.0}, arma::vec{M.rx.pos(2, t)},
                                                          arma::vec{d2D}, {20.0, 0.4});
        const double u = field(10.0, x, y, qd_layout_oracle_seed(4711, std::string("los|") + site[s] + "|0|InF_SL"));
        CHECK(M.links.los[l] == (u < p(0) ? 1u : 0u));
        n_inf += M.links.los[l];
    }
    CHECK(n_inf > 0);
    CHECK(n_inf < M.links.n_link());
}

TEST_CASE("init_link_states - wrap image is the nearest lattice image and enters the seeds")
{
    // The UMa lattice of generate_layout, a1 = (0, 500), a2 = 500 (-sqrt(3)/2, 1/2); UTs inside the cluster of the two
    // sites (first 7) and far outside it, among them the points (1000, 0) and (5000, -3000) seen from BS1
    quadriga_lib::layout L = two_sites(arma::mat{{120.0, 100.0, 300.0, 400.0, 20.0, -380.0, 260.0, 1000.0, 5000.0, 1300.0, -2500.0},
                                                 {40.0, 0.0, 0.0, 0.0, 400.0, -300.0, -330.0, 0.0, -3000.0, 900.0, 1800.0},
                                                 {1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5}});
    L.wrap = arma::mat{{0.0, -250.0 * std::sqrt(3.0)}, {500.0, 250.0}};
    const arma::uword n_inside = 7;
    quadriga_lib::init_link_states(L);
    const auto &K = L.links;
    const arma::mat img7 = qd_layout_images(L.wrap);
    const char *site[2] = {"BS1", "BS2"};
    const double sx[2] = {0.0, 400.0}, sy[2] = {0.0, 30.0}, sz[2] = {25.0, 20.0};
    const double lambda = conf("UMa_NLOS").sp.at("LOS_state_lambda");
    REQUIRE(K.n_link() == 22);
    std::vector<lattice_image> I(K.n_link());
    arma::uword n_far = 0;
    for (arma::uword l = 0; l < K.n_link(); ++l)
    {
        const arma::uword s = K.i_tx[l], t = K.i_rx[l];
        const double x = L.rx.pos(0, t), y = L.rx.pos(1, t);
        I[l] = nearest_lattice_image(L.wrap, x - sx[s], y - sy[s]);
        CHECK(K.image[l] == I[l].index);
        CHECK(qd_wrap_nearest(L.wrap, x - sx[s], y - sy[s]) == K.image[l]);
        if (t < n_inside && s == 0) // inside the cluster of BS1
            CHECK(I[l].index <= 6);
        if (I[l].index <= 6) // then the nearest of the 7 images of ring 1
            CHECK(K.image[l] == nearest_image(img7, sx[s], sy[s], x, y));
        n_far += I[l].index > 6;
        const std::string cname = K.conf_names[K.i_conf[l]];
        CHECK(K.gbsm_seed[l] == qd_layout_oracle_seed(4711, std::string("gbsm|") + site[s] + "|" + std::to_string(I[l].index) + "|" + cname));
        // The LOS state is drawn at the distance to the virtual site, from the field of that image
        const arma::vec p = quadriga_lib::los_probability("UMa", arma::vec{sz[s]}, arma::vec{1.5},
                                                          arma::vec{std::max(I[l].dist - K.d2d_in[l], 0.0)});
        const double u = field(lambda, x, y, qd_layout_oracle_seed(4711, std::string("los|") + site[s] + "|" + std::to_string(I[l].index) + "|UMa"));
        CHECK(K.los[l] == (u < p(0) ? 1u : 0u));
    }
    CHECK(n_far >= 4);
    // The two far points of BS1: 134.0 m at lattice (1, -2), index 14; 196.2 m at (0, -12), index 422
    const lattice_image &f1 = I[link_of(K, 0, 7)], &f2 = I[link_of(K, 0, 8)];
    CHECK(std::abs(f1.dist - 133.97) < 0.1);
    CHECK((f1.m == 1 && f1.n == -2 && f1.index == 14));
    CHECK(std::abs(f2.dist - 196.15) < 0.1);
    CHECK((f2.m == 0 && f2.n == -12 && f2.index == 422));
    // Rays and channels refer to the virtual site position
    const auto rays = quadriga_lib::generate_rays(L);
    arma::umat idx;
    const auto ch = quadriga_lib::get_channels_from_rays(L, rays, {}, {}, {}, {}, 0.5, &idx);
    for (arma::uword l = 0; l < K.n_link(); ++l)
    {
        const arma::uword s = K.i_tx[l];
        const arma::mat v = col3(sx[s] + I[l].dx, sy[s] + I[l].dy, sz[s]);
        CHECK(arma::approx_equal(rays[l][0].tx_pos, v, "absdiff", 1e-6));
    }
    REQUIRE(ch.size() == 3 * 11);
    for (size_t c = 0; c < ch.size(); ++c)
    {
        const arma::uword s = idx(0, c) == 2 ? 1 : 0, l = link_of(K, s, idx(1, c));
        CHECK(std::abs(ch[c].tx_pos(0, 0) - sx[s] - I[l].dx) < 1e-6);
        CHECK(std::abs(ch[c].tx_pos(1, 0) - sy[s] - I[l].dy) < 1e-6);
    }
    // Two links of one site with equal conf and different images have different seeds
    for (arma::uword a = 0; a < K.n_link(); ++a)
        for (arma::uword b = a + 1; b < K.n_link(); ++b)
            if (K.i_tx[a] == K.i_tx[b] && K.i_conf[a] == K.i_conf[b])
                CHECK((K.image[a] == K.image[b]) == (K.gbsm_seed[a] == K.gbsm_seed[b]));
    // An image without lattice point is rejected by the later stages: beyond the last whole ring, or above 0 without wrap
    auto image_error = [](const quadriga_lib::layout &M)
    {
        try
        {
            quadriga_lib::generate_rays(M);
        }
        catch (const std::invalid_argument &e)
        {
            return std::string(e.what()).find("Wrap image") != std::string::npos;
        }
        return false;
    };
    quadriga_lib::layout M = L;
    M.links.image[0] = 4294802197u;
    CHECK(image_error(M));
    quadriga_lib::layout N = two_sites(four_uts());
    quadriga_lib::init_link_states(N);
    N.links.image[0] = 1;
    CHECK(image_error(N));
}

TEST_CASE("init_link_states - an empty wrap of any shape is no wrap")
{
    quadriga_lib::layout L = two_sites(four_uts());
    quadriga_lib::init_link_states(L);
    for (const arma::mat &w : {arma::mat(0, 1), arma::mat(0, 2), arma::mat(2, 0)})
    {
        INFO("wrap " << w.n_rows << "x" << w.n_cols);
        quadriga_lib::layout M = two_sites(four_uts());
        M.wrap = w;
        quadriga_lib::init_link_states(M);
        REQUIRE(M.links.n_link() == L.links.n_link());
        CHECK(arma::all(M.links.image == L.links.image));
        CHECK(arma::all(M.links.gbsm_seed == L.links.gbsm_seed));
        // The links of the layout without wrap stay valid for another empty shape
        quadriga_lib::layout N = L;
        N.wrap = w;
        CHECK(qd_layout_throws([&] { quadriga_lib::generate_rays(N, {0}); }).empty());
    }
}

TEST_CASE("init_link_states - wrap image helpers: ring order, nearest point, one vector, limits")
{
    const arma::mat W = {{0.0, -250.0 * std::sqrt(3.0)}, {500.0, 250.0}}; // UMa lattice
    // Ring 1 is the order 0, +a1, -a1, +a2, -a2, +(a1 - a2), -(a1 - a2)
    const arma::mat img7 = qd_layout_images(W);
    for (arma::uword i = 0; i < 7; ++i)
    {
        const auto o = qd_wrap_offset(W, i);
        CHECK(std::abs(o[0] - img7(0, i)) < 1e-9);
        CHECK(std::abs(o[1] - img7(1, i)) < 1e-9);
    }
    // Ring k holds 6k distinct lattice points of ring k, in the documented order; nearest and offset are inverse
    for (long long k = 1; k <= 30; ++k)
    {
        std::set<std::pair<long long, long long>> pts;
        const arma::uword i0 = (arma::uword)(1 + 3 * k * (k - 1)), i1 = (arma::uword)(1 + 3 * k * (k + 1));
        bool ok = true;
        for (arma::uword i = i0; i < i1; ++i)
        {
            const auto o = qd_wrap_offset(W, i);
            const double det = W(0, 0) * W(1, 1) - W(1, 0) * W(0, 1); // lattice coordinates by Cramer's rule
            const arma::vec c = {(o[0] * W(1, 1) - o[1] * W(0, 1)) / det, (W(0, 0) * o[1] - W(1, 0) * o[0]) / det};
            const long long m = std::llround(c[0]), n = std::llround(c[1]);
            pts.insert({m, n});
            ok = ok && std::abs(c[0] - (double)m) < 1e-9 && std::abs(c[1] - (double)n) < 1e-9 && ring_index(m, n, true) == i;
            ok = ok && std::max({std::llabs(m), std::llabs(n), std::llabs(m + n)}) == k;
            ok = ok && qd_wrap_nearest(W, o[0] + 3.0, o[1] - 2.0) == i;
        }
        CHECK(ok);
        CHECK(pts.size() == (size_t)(6 * k));
    }
    // The nearest point equals the brute force: a grid of points in the UMa lattice and in a skewed one; exact ties
    // (half steps, cell corners) in a rectangular lattice, where four points can be equidistant
    const arma::mat Ws = {{300.0, -20.0}, {100.0, 350.0}}, Wr = {{400.0, 0.0}, {0.0, 300.0}};
    for (const arma::mat *w : {&W, &Ws, &Wr})
    {
        arma::uword n_bad = 0;
        for (double x = -5000.0; x <= 5000.0; x += 437.0)
            for (double y = -5000.0; y <= 5000.0; y += 389.0)
            {
                const auto p = nearest_lattice_image(*w, x, y);
                const auto o = qd_wrap_offset(*w, qd_wrap_nearest(*w, x, y));
                n_bad += qd_wrap_nearest(*w, x, y) != p.index || std::abs(o[0] - p.dx) > 1e-6 || std::abs(o[1] - p.dy) > 1e-6;
            }
        CHECK(n_bad == 0);
    }
    arma::uword n_tie = 0;
    for (double m = -4.0; m <= 4.0; m += 0.5)
        for (double n = -4.0; n <= 4.0; n += 0.5)
            n_tie += qd_wrap_nearest(Wr, 400.0 * m, 300.0 * n) != nearest_lattice_image(Wr, 400.0 * m, 300.0 * n).index;
    CHECK(n_tie == 0);
    CHECK(qd_wrap_nearest(Wr, 200.0, 150.0) == 0); // corner of the cell of 0, +a1, +a2, +(a1 + a2)
    CHECK(qd_wrap_nearest(Wr, 600.0, 450.0) == 9); // of (1, 1), (2, 1), (1, 2), (2, 2): (1, 1) of ring 2
    // Exact ties in a lattice with a1.a2 = min(|a1|^2, |a2|^2) / 2, where three points can be equidistant
    const arma::mat Wh = {{2.0, 1.0}, {0.0, 2.0}};
    n_tie = 0;
    for (double m = -12.0; m <= 12.0; m += 0.5)
        for (double n = -12.0; n <= 12.0; n += 0.5)
            n_tie += qd_wrap_nearest(Wh, 2.0 * m + n, 2.0 * n) != nearest_lattice_image(Wh, 2.0 * m + n, 2.0 * n).index;
    CHECK(n_tie == 0);
    // One wrap vector: 3.4 a1 gets +3 a1 (index 5), -3.6 a1 gets -4 a1 (index 8); the offset across a1 does not count
    const arma::mat W1 = arma::mat{500.0, 0.0}.t();
    CHECK(qd_wrap_nearest(W1, 1700.0, 80.0) == 5);
    CHECK(qd_wrap_nearest(W1, -1800.0, -300.0) == 8);
    CHECK(qd_wrap_nearest(W1, 250.0, 0.0) == 0);
    CHECK(qd_wrap_offset(W1, 5)[0] == 1500.0);
    CHECK(qd_wrap_offset(W1, 8)[0] == -2000.0);
    CHECK(qd_wrap_offset(W1, 4294967295u)[0] == 500.0 * 2147483648.0);
    // A slanted vector a1 = (300, 400): 3.4 a1 and 200.3 a1, each moved by 60 m across a1, get +3 a1 and +200 a1
    const arma::mat W1s = arma::mat{300.0, 400.0}.t();
    CHECK(qd_wrap_nearest(W1s, 3.4 * 300.0 - 48.0, 3.4 * 400.0 + 36.0) == 5);
    CHECK(qd_wrap_nearest(W1s, 200.3 * 300.0 - 48.0, 200.3 * 400.0 + 36.0) == 399);
    // No wrap: image 0 only
    const arma::mat W0;
    CHECK(qd_wrap_nearest(W0, 1.0e7, -3.0e6) == 0);
    CHECK(qd_wrap_offset(W0, 0)[0] == 0.0);
    CHECK_THROWS_AS(qd_wrap_offset(W0, 1), std::invalid_argument);
    // Two vectors: the last whole ring that fits 32 bits is 37836
    CHECK_NOTHROW(qd_wrap_offset(W, 4294802196u));
    CHECK_THROWS_AS(qd_wrap_offset(W, 4294802197u), std::invalid_argument);
    const auto o = qd_wrap_offset(W, 4294802196u);
    CHECK(qd_wrap_nearest(W, o[0], o[1]) == 4294802196u);
    CHECK_THROWS_AS(qd_wrap_nearest(W, 0.0, 500.0 * 37837.0), std::invalid_argument);
    CHECK_THROWS_AS(qd_wrap_nearest(W, 1.0e11, 0.0), std::invalid_argument);
    CHECK_THROWS_AS(qd_wrap_nearest(W, 0.0, 500.0 * 3506826113.0), std::invalid_argument); // ring index overflows 64 bits
    CHECK_THROWS_AS(qd_wrap_nearest(W, arma::datum::nan, 0.0), std::invalid_argument);
    CHECK_THROWS_AS(qd_wrap_nearest(W1, arma::datum::inf, 0.0), std::invalid_argument);
}

TEST_CASE("init_link_states - seeds, reproducibility and an added UT")
{
    quadriga_lib::layout L = two_sites(four_uts());
    quadriga_lib::init_link_states(L);
    const quadriga_lib::layout_links A = L.links;
    quadriga_lib::init_link_states(L);
    CHECK(L.links.los.n_elem == A.los.n_elem);
    CHECK(arma::all(L.links.los == A.los));
    CHECK(arma::all(L.links.gbsm_seed == A.gbsm_seed));
    CHECK(L.links.layout_hash == A.layout_hash);

    // A seed argument replaces the layout seed and is written to it
    quadriga_lib::init_link_states(L, "38.901", {}, {}, {}, {}, "", 99);
    CHECK(L.seed == 99);
    CHECK(L.links.seed == 99);
    const quadriga_lib::layout_links B = L.links;
    quadriga_lib::init_link_states(L);
    CHECK(arma::all(L.links.gbsm_seed == B.gbsm_seed));

    // A site seed replaces the layout seed in the streams of that site only
    L.seed = 4711;
    L.tx.seed = {-1, -1, 321};
    quadriga_lib::init_link_states(L);
    for (arma::uword l = 0; l < L.links.n_link(); ++l)
    {
        const std::string cname = L.links.conf_names[L.links.i_conf[l]];
        const long long base = L.links.i_tx[l] == 1 ? 321 : 4711;
        CHECK(L.links.gbsm_seed[l] == qd_layout_oracle_seed(base, std::string("gbsm|") + (L.links.i_tx[l] == 1 ? "BS2" : "BS1") + "|0|" + cname));
    }

    // No seed anywhere: one draw of the system random device, stored in the layout
    L.tx.seed.reset();
    L.seed = -1;
    quadriga_lib::init_link_states(L);
    CHECK(L.seed >= 0);
    CHECK(L.links.seed == L.seed);

    // Adding a UT does not change the states of the others
    L.seed = 4711;
    quadriga_lib::init_link_states(L);
    const quadriga_lib::layout_links C = L.links;
    quadriga_lib::layout M = two_sites(arma::join_rows(four_uts(), col3(-30.0, -200.0, 1.5)));
    quadriga_lib::init_link_states(M);
    REQUIRE(M.links.n_link() == C.n_link() + 2);
    for (arma::uword l = 0; l < C.n_link(); ++l)
    {
        CHECK(M.links.los[l] == C.los[l]);
        CHECK(M.links.indoor[l] == C.indoor[l]);
        CHECK(M.links.d2d_in[l] == C.d2d_in[l]);
        CHECK(M.links.gbsm_seed[l] == C.gbsm_seed[l]);
        CHECK(M.links.conf_names[M.links.i_conf[l]] == C.conf_names[C.i_conf[l]]);
    }
}

TEST_CASE("init_link_states - O2I: fixed d2d_in, car UTs, InH and InF")
{
    // A fixed d2d_in sets the distance columns of the O2I inputs
    quadriga_lib::layout L = two_sites(four_uts());
    L.rx.indoor = {1, 3, 0, 2};
    L.rx.d2d_in = {12.0, 12.0, 12.0, 12.0};
    quadriga_lib::init_link_states(L);
    const auto &K = L.links;
    CHECK(std::abs(K.o2i_rnd(0, 1) - 12.0 / 25.0) < 1e-15);
    CHECK(std::abs(K.o2i_rnd(0, 2) - 12.0 / 25.0) < 1e-15);
    for (arma::uword l = 0; l < K.n_link(); ++l)
    {
        const arma::uword t = K.i_rx[l];
        CHECK(K.d2d_in[l] == (t < 2 ? 12.0 : 0.0));
        CHECK(K.indoor[l] == L.rx.indoor[t]);
        const bool b = t < 2;
        CHECK(K.conf_names[K.i_conf[l]] == std::string("UMa_") + (K.los[l] ? "LOS" : "NLOS") + (b ? "_O2I" : ""));
    }

    // RMa: the drawn non-building UTs are in cars and use the outdoor confs
    arma::mat ut(3, 24);
    for (arma::uword i = 0; i < 24; ++i)
        ut(0, i) = 300.0 * std::cos(0.9 * (double)i) + 150.0, ut(1, i) = 280.0 * std::sin(0.9 * (double)i), ut(2, i) = 1.5;
    L = two_sites(ut, "RMa");
    quadriga_lib::init_link_states(L);
    arma::uword n_car = 0;
    for (arma::uword l = 0; l < L.links.n_link(); ++l)
    {
        const arma::uword t = L.links.i_rx[l];
        const bool building = field(50.0, ut(0, t), ut(1, t), qd_layout_oracle_seed(4711, "io|RMa")) < 0.5;
        CHECK(L.links.indoor[l] == (building ? 1 : 2));
        n_car += !building;
        const std::string cname = L.links.conf_names[L.links.i_conf[l]];
        CHECK(cname == std::string("RMa_") + (L.links.los[l] ? "LOS" : "NLOS") + (building ? "_O2I" : ""));
        CHECK(L.links.d2d_in[l] <= (building ? 10.0 : 0.0));
    }
    CHECK(n_car > 4);
    CHECK(n_car < 44);

    // The share of the low-loss model: 1 = all low, 0 = all high (UMa)
    L = two_sites(four_uts());
    L.rx.indoor = {1, 1, 1, 1};
    quadriga_lib::init_link_states(L, "38.901", {}, {}, arma::vec{1.0});
    CHECK(arma::all(L.links.o2i_model == 0));
    quadriga_lib::init_link_states(L, "38.901", {}, {}, arma::vec{0.0});
    CHECK(arma::all(L.links.o2i_model == 1));

    // SMa: residential (0.9, d2d_in up to 10 m) and commercial (up to 25 m) buildings, cars
    L = two_sites(ut, "SMa");
    quadriga_lib::init_link_states(L);
    arma::uword n_res = 0;
    for (arma::uword l = 0; l < L.links.n_link(); ++l)
    {
        const arma::uword t = L.links.i_rx[l];
        const bool building = field(50.0, ut(0, t), ut(1, t), qd_layout_oracle_seed(4711, "io|SMa")) < 0.8;
        const bool res = field(50.0, ut(0, t), ut(1, t), qd_layout_oracle_seed(4711, "o2i_class|SMa")) < 0.9;
        CHECK(L.links.indoor[l] == (building ? (res ? 3 : 1) : 2));
        CHECK(L.links.d2d_in[l] <= (building ? (res ? 10.0 : 25.0) : 0.0));
        n_res += building && res;
    }
    CHECK(n_res > 2);

    // InH and InF: no O2I; InF-HH is always LOS
    for (const char *fam : {"InH_Open", "InF_HH", "InF_DH"})
    {
        L = two_sites(four_uts() * 0.1, fam);
        L.tx.pos.row(2).fill(8.0);
        L.rx.indoor = {1, 1, 1, 1};
        quadriga_lib::init_link_states(L);
        CHECK(arma::all(L.links.indoor == 0));
        CHECK(arma::all(L.links.d2d_in == 0.0));
        CHECK(arma::all(L.links.floor_id == 0));
        if (std::string(fam) == "InF_HH")
            CHECK(arma::all(L.links.los == 1));
        for (const std::string &c : L.links.conf_names)
            CHECK(c.find("O2I") == std::string::npos);
    }
}

TEST_CASE("generate_rays - one link equals a hand-wired GBSM chain for all three methods")
{
    // Four UTs fixed to UMa NLOS (one group of four links for the bias removal of quadriga), one building UT on floor 3
    // with d2d_in 7 m (own group, O2I flag, legacy distance of quadriga), two frequencies; "38.901" also with the
    // polarization power variability (PolVar_sigma = 3 dB in the UMa files)
    arma::mat ut = arma::join_rows(four_uts(), col3(-150.0, -60.0, 7.5));
    quadriga_lib::layout L = two_sites(ut);
    L.tx.pos.cols(2, 2) = col3(-60.0, 380.0, 20.0); // BS2 in NLOS conf range of all UTs
    L.rx.scenario = {"UMa_NLOS", "UMa_NLOS", "UMa_NLOS", "UMa_NLOS", "UMa_LOS_O2I"};
    L.rx.floor = {-1, -1, -1, -1, 3};
    L.rx.d2d_in = {arma::datum::nan, arma::datum::nan, arma::datum::nan, arma::datum::nan, 7.0};
    L.center_freq = {3.5e9, 6.0e9};
    const conf_t nlos = conf("UMa_NLOS"), o2i = conf("UMa_LOS_O2I");
    for (int run = 0; run < 4; ++run)
    {
        const char *method = run == 3 ? "38.901" : qd_methods_all[run];
        const bool pv = run == 3;
        quadriga_lib::init_link_states(L, method, qdt_flags({{"polvar", pv}}), {2.5e9});
        const auto rays = quadriga_lib::generate_rays(L);
        REQUIRE(rays.size() == L.links.n_link());
        const bool qd = std::string(method) == "quadriga";
        for (arma::uword s = 0; s < 2; ++s)
        {
            const arma::mat tx = s == 0 ? col3(0.0, 0.0, 25.0) : col3(-60.0, 380.0, 20.0);
            const std::string sname = s == 0 ? "BS1" : "BS2";
            const auto a = chain(method, nlos, qd_layout_oracle_seed(4711, "gbsm|" + sname + "|0|UMa_NLOS"), tx, ut.cols(0, 3),
                                 arma::u32_vec(4, arma::fill::zeros), arma::vec(4, arma::fill::zeros), std::vector<bool>(4, false),
                                 L.center_freq, ut.cols(0, 3), false, 2.5e9, pv);
            const auto b = chain(method, o2i, qd_layout_oracle_seed(4711, "gbsm|" + sname + "|0|UMa_LOS_O2I"), tx, ut.cols(4, 4),
                                 arma::u32_vec{2}, arma::vec{7.0}, std::vector<bool>{true}, L.center_freq, ut.cols(4, 4), false, 2.5e9, pv);
            for (arma::uword t = 0; t < 5; ++t)
            {
                const arma::uword l = link_of(L.links, s, t);
                REQUIRE(l < L.links.n_link());
                const auto &ref = t < 4 ? a[t] : b[0];
                REQUIRE(rays[l].size() == (qd ? 1 : 2));
                REQUIRE(ref.size() == rays[l].size());
                for (size_t k = 0; k < ref.size(); ++k)
                    CHECK(qd_layout_diff_rays(rays[l][k], ref[k], 1e-12) == "");
            }
        }
    }
}

TEST_CASE("generate_rays - subsets and batches give the values of the full call")
{
    quadriga_lib::layout L = two_sites(arma::join_rows(four_uts(), col3(-150.0, -60.0, 1.5)));
    L.rx.scenario = {"UMa_NLOS", "UMa_NLOS", "UMa_NLOS", "UMa_NLOS", "UMa_NLOS"};
    for (const char *method : {"38.901", "quadriga"})
    {
        quadriga_lib::init_link_states(L, method);
        const auto all = quadriga_lib::generate_rays(L);
        const auto sub = quadriga_lib::generate_rays(L, {7, 2});
        REQUIRE(sub.size() == 2);
        CHECK(qd_layout_diff_rays(sub[0][0], all[7][0], 1e-12) == "");
        CHECK(qd_layout_diff_rays(sub[1][0], all[2][0], 1e-12) == "");
        for (arma::uword l = 0; l < L.links.n_link(); l += 3)
            CHECK(qd_layout_diff_rays(quadriga_lib::generate_rays(L, l)[0][0], all[l][0], 1e-12) == "");
    }
    // Scatterers on request for the TR methods; quadriga has them always
    quadriga_lib::init_link_states(L);
    CHECK(quadriga_lib::generate_rays(L, 0)[0][0].fbs_pos.is_empty());
    CHECK(quadriga_lib::generate_rays(L, 0, "scatterers")[0][0].fbs_pos.n_cols == quadriga_lib::generate_rays(L, 0)[0][0].n_ray());
}

TEST_CASE("generate_rays - input validation")
{
    quadriga_lib::layout L = two_sites(four_uts());
    auto thr = [&](const quadriga_lib::uint_list &i, const std::string &msg)
    { CHECK(qd_layout_throws([&] { quadriga_lib::generate_rays(L, i); }) == msg); };
    thr({}, "Call 'init_link_states' first.");
    quadriga_lib::init_link_states(L);
    CHECK_NOTHROW(quadriga_lib::generate_rays(L, {1, 2}));
    CHECK(qd_layout_throws([&] { quadriga_lib::generate_rays(L, {1, 2}, "bogus"); }) == "Input 'flags' has the unknown flag 'bogus'; allowed: 'scatterers'.");
    thr({8}, "Input 'i_link' has an index outside the links.");
    thr({1, 1}, "Input 'i_link' must not repeat a link.");
    quadriga_lib::layout M = L;
    M.rx.pos(0, 0) += 1.0;
    CHECK(qd_layout_throws([&] { quadriga_lib::generate_rays(M); }) ==
          "The layout has changed since 'init_link_states': call 'init_link_states' again.");
    M = L;
    M.links.los[0] = 2;
    CHECK(qd_layout_throws([&] { quadriga_lib::generate_rays(M); }) == "Member 'links' of 'layout' is not valid: Member 'los' must be 0 or 1.");
    // Members edited to a wrong size after stage 1 throw instead of being read out of range
    M = L;
    M.rx.scenario = {"UMa"};
    CHECK(qd_layout_throws([&] { quadriga_lib::generate_rays(M); }).rfind("Input 'layout' is not valid: rx: ", 0) == 0);
    CHECK(qd_layout_throws([&] { quadriga_lib::get_channels_layout(M); }).rfind("Input 'layout' is not valid: rx: ", 0) == 0);
    M = L;
    M.tx.clutter.zeros(3, 1);
    CHECK(qd_layout_throws([&] { quadriga_lib::generate_rays(M); }).rfind("Input 'layout' is not valid: tx: ", 0) == 0);
    M = L;
    quadriga_lib::set_antenna(M, "omni");
    quadriga_lib::init_link_states(M);
    const auto rays = quadriga_lib::generate_rays(M);
    M.antenna_args.push_back(M.antenna_args[0]); // a second description without an array
    M.tx.i_antenna[2] = 2;
    CHECK(qd_layout_throws([&] { quadriga_lib::get_channels_from_rays(M, rays); }) ==
          "Input 'layout' is not valid: Members 'antenna' and 'antenna_args' must have the same length.");
    M = L;
    M.links.conf_names = {"UMa_LOS", "UMa_NLOS"}; // the derived conf of a building link is not in the list
    M.links.conf_files.resize(2);
    M.links.i_conf.zeros();
    M.links.indoor[0] = 1;
    CHECK(qd_layout_throws([&] { quadriga_lib::generate_rays(M); }).find("is not in 'links.conf_names'") != std::string::npos);
}

TEST_CASE("get_channels_from_rays - link gain equals path loss, O2I loss and shadow fading")
{
    // UT1 outdoor, UT2 building (fixed d2d_in 20 m, so that the TR geometric distance and the legacy outdoor distance
    // give different path loss), UT3 in a car, UT4 moving 60 m (beyond the SF decorrelation distance); snapshots over
    // 0 to 6 s
    quadriga_lib::layout L = two_sites(four_uts());
    L.rx.indoor = {0, 1, 2, 1};
    L.rx.d2d_in = {arma::datum::nan, 20.0, arma::datum::nan, 4.0};
    L.rx.speed = {0.0, 0.0, 0.0, 10.0};
    L.rx.direction = arma::mat{{arma::datum::nan, arma::datum::nan, arma::datum::nan, 0.5}, {0.0, 0.0, 0.0, 0.0}};
    const arma::vec times = arma::linspace(0.0, 6.0, 4);
    const arma::mat moved = arma::mat{{0.0, 1.0, 2.0, 3.0}} * 2.0 * 10.0; // 0, 20, 40, 60 m
    for (const char *method : {"38.901", "quadriga"})
    {
        const bool qd = std::string(method) == "quadriga";
        quadriga_lib::init_link_states(L, method);
        const auto &K = L.links;
        const auto rays = quadriga_lib::generate_rays(L);
        arma::umat idx;
        const auto ch = quadriga_lib::get_channels_from_rays(L, rays, {}, {}, {}, times, 0.5, &idx);
        REQUIRE(ch.size() == 3 * 4);
        for (size_t c = 0; c < ch.size(); ++c)
        {
            const arma::uword i_tx = idx(0, c), t = idx(1, c), s = i_tx == 2 ? 1 : 0, l = link_of(K, s, t);
            const arma::mat t0 = L.tx.pos.col(i_tx), r0 = L.rx.pos.col(t);
            arma::mat R = arma::repmat(r0, 1, 4);
            if (t == 3)
                for (arma::uword i = 0; i < 4; ++i)
                    R(0, i) += moved(i) * std::cos(0.5), R(1, i) += moved(i) * std::sin(0.5);
            const conf_t cf = conf(K.conf_names[K.i_conf[l]]);
            std::string model;
            double dmax = 25.0;
            if (t == 1 || t == 3)
                model = K.o2i_model[t] == 0 ? "low" : "high";
            if (t == 2)
                model = "car";
            arma::mat rx_all; // positions of the links of the group (bias removal of quadriga)
            for (arma::uword m = 0; m < K.n_link(); ++m)
                if (K.i_tx[m] == s && K.i_conf[m] == K.i_conf[l] && K.image[m] == K.image[l])
                    rx_all = arma::join_rows(rx_all, L.rx.pos.col(K.i_rx[m]));
            const arma::vec g = gain(method, cf, K.gbsm_seed[l], t0, r0, arma::repmat(t0, 1, 4), R, K.floor_id[l], K.d2d_in[l],
                                     L.center_freq, 0, model, K.o2i_rnd.row(t), dmax, 4711, "UMa", true, rx_all);
            const arma::vec lg = qd_layout_par<arma::vec>(ch[c], "link_gain_dB");
            REQUIRE(lg.n_elem == 4);
            CHECK(arma::approx_equal(lg, g, "absdiff", 1e-9));
            if (t == 1 && !qd) // TR methods: the geometric distance; the legacy outdoor distance differs by more than 0.3 dB
            {
                arma::mat sf;
                const arma::mat a = quadriga_lib::path_loss(cf.pl, cf.pp, cf.sp, L.center_freq, t0, r0, &sf);
                const arma::mat b = quadriga_lib::path_loss(cf.pl, cf.pp, cf.sp, L.center_freq, t0, r0, &sf, arma::vec{20.0});
                CHECK(std::abs(a(0, 0) - b(0, 0)) > 0.3);
            }
            if (t == 3) // the O2I deviation and the SF move with the UT
                CHECK(arma::stddev(lg) > 0.1);
        }
    }
}

TEST_CASE("get_channels_from_rays - the random environment height is held along a track")
{
    // UMa LOS at 1000 m and 19.5 m UT height: the loss beyond the breakpoint depends on hE; the UT moves 100 m
    quadriga_lib::layout L = two_sites(col3(1000.0, 0.0, 19.5));
    L.rx.scenario = {"UMa_LOS"};
    L.rx.speed = {10.0};
    L.rx.direction = arma::mat(arma::vec{1.5707963267948966, 0.0});
    L.tx.pos.col(2) = col3(-5000.0, 0.0, 25.0);
    quadriga_lib::init_link_states(L);
    const auto &K = L.links;
    const arma::vec times = arma::linspace(0.0, 10.0, 6);
    arma::umat idx;
    const auto ch = quadriga_lib::get_channels_from_rays(L, quadriga_lib::generate_rays(L), {}, {}, {}, times, 0.5, &idx);
    const arma::uword l = link_of(K, 0, 0);
    const conf_t cf = conf("UMa_LOS");
    arma::mat R = arma::repmat(col3(1000.0, 0.0, 19.5), 1, 6);
    R.row(1) = (times * 10.0).t();
    const arma::mat t0 = col3(0.0, 0.0, 25.0), T = arma::repmat(t0, 1, 6);
    arma::vec kfr;
    const arma::vec held = gain("38.901", cf, K.gbsm_seed[l], t0, R.col(0), T, R, 0.0, 0.0, L.center_freq, 0, "", {}, 25.0, 0, "", true, {}, &kfr);
    const arma::vec free = gain("38.901", cf, K.gbsm_seed[l], t0, R.col(0), T, R, 0.0, 0.0, L.center_freq, 0, "", {}, 25.0, 0, "", false);
    CHECK(arma::abs(held - free).max() > 0.5); // the test can tell the two apart
    CHECK(arma::approx_equal(qd_layout_par<arma::vec>(ch[0], "link_gain_dB"), held, "absdiff", 1e-9));

    // The K-factor of the coefficient powers follows the K-factor at the positions: LOS (tap 0) over NLOS power
    const auto cr = quadriga_lib::get_channels_from_rays(L, quadriga_lib::generate_rays(L, l), "rays", l, {}, times);
    const arma::u32_vec tap = qd_layout_par<arma::u32_vec>(cr[0], "tap");
    arma::vec kc(6);
    for (arma::uword s = 0; s < 6; ++s)
    {
        double los = 0.0, nlos = 0.0;
        for (arma::uword p = 0; p < tap.n_elem; ++p)
            (tap(p) == 0 ? los : nlos) += cr[0].path_gain[s](p);
        kc(s) = los / nlos;
    }
    CHECK(arma::stddev(kfr) > 0.01); // the K-factor changes along the track
    CHECK(arma::approx_equal(kc / kc(0), kfr, "reldiff", 1e-9));
}

TEST_CASE("get_channels_from_rays - output order, chan_ind, names and pairing")
{
    // UT1 has two panels (sectors 0 and 1), two frequencies; the pair BS2-UT2 is not linked; row 3 of the index is the link
    // of the site and the terminal, row 4 the number of Tx nodes (no serving node without i_tx_node)
    quadriga_lib::layout L = two_sites(four_uts().cols(0, 1));
    L.rx = qd_layout_points({"UT1", "UT1", "UT2"}, {0, 1, 0}, arma::mat{{120.0, 120.0, -90.0}, {40.0, 40.0, 150.0}, {1.5, 1.5, 1.5}});
    L.center_freq = {3.5e9, 28e9};
    L.pairing = arma::umat{{0, 0, 1}, {0, 1, 0}};
    quadriga_lib::init_link_states(L);
    CHECK(L.links.n_link() == 4); // links hold all pairs, pairing selects at the output
    arma::umat idx;
    const auto ch = quadriga_lib::get_channels_from_rays(L, quadriga_lib::generate_rays(L), {}, {}, {}, {}, 0.5, &idx);
    arma::umat expect = {{0, 1, 2, 0, 1, 2, 0, 1, 0, 1, 2, 0, 1, 2, 0, 1},
                         {0, 0, 0, 1, 1, 1, 2, 2, 0, 0, 0, 1, 1, 1, 2, 2},
                         {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1},
                         {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
                         {3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3}};
    for (arma::uword c = 0; c < expect.n_cols; ++c) // Tx nodes 0, 1 are BS1, 2 is BS2; Rx nodes 0, 1 are UT1, 2 is UT2
        expect(3, c) = link_of(L.links, expect(0, c) == 2 ? 1 : 0, expect(1, c) == 2 ? 1 : 0);
    REQUIRE(ch.size() == 16);
    REQUIRE(idx.n_rows == 5);
    CHECK(qd_layout_same_int(idx, expect));
    CHECK(ch[0].name == "BS1:0_UT1:0");
    CHECK(ch[2].name == "BS2:0_UT1:0");
    CHECK(ch[4].name == "BS1:1_UT1:1");
    CHECK(ch[7].name == "BS1:1_UT2:0");
    for (size_t c = 0; c < ch.size(); ++c)
        CHECK(ch[c].center_freq(0) == L.center_freq(idx(2, c)));
    // The selection of propagation links: only channels whose link is in i_link
    const arma::uword l = link_of(L.links, 1, 0);
    const auto one = quadriga_lib::get_channels_from_rays(L, quadriga_lib::generate_rays(L, l), {}, l, {}, {}, 0.5, &idx);
    REQUIRE(one.size() == 4);
    CHECK(one[0].name == "BS2:0_UT1:0");
    CHECK(one[1].name == "BS2:0_UT1:1");
    // Without sectors on the Rx side, the Rx part of the name has none
    L.rx = qd_layout_points({"UT1", "UT2"}, {0, 0}, four_uts().cols(0, 1));
    L.pairing.reset();
    quadriga_lib::init_link_states(L);
    CHECK(quadriga_lib::get_channels_from_rays(L, quadriga_lib::generate_rays(L))[1].name == "BS1:1_UT1");
}

TEST_CASE("get_channels_from_rays - the generic antenna gives the polarization matrix as coefficients")
{
    // xpol at both ends, orientation 0, the drop position: the coefficient of each kept ray (power > 0, LOS and GR) and
    // element pair is sqrt(power · 10^(link gain / 10)) times the entry of the polarization matrix of the ray data times
    // exp(-j 2 pi L / lambda) with L = |rx - tx| + c · delay, with V = element 0 and H = element 1; oracle from the
    // output of generate_rays, not from the channel
    quadriga_lib::layout L = two_sites(four_uts().cols(0, 0));
    L.tx.orientation.zeros();
    quadriga_lib::init_link_states(L);
    const auto rays = quadriga_lib::generate_rays(L, 0);
    const quadriga_lib::gbsm_rays &y = rays[0][0];
    const auto ch = quadriga_lib::get_channels_from_rays(L, rays, "rays", 0);
    REQUIRE(ch.size() == 2);
    const auto &c = ch[0];
    REQUIRE(c.coeff[0].n_rows == 2);
    REQUIRE(c.coeff[0].n_cols == 2);
    const double lambda = 299792458.0 / 3.5e9, d3 = arma::norm(y.rx_pos - y.tx_pos);
    const double g = std::pow(10.0, 0.1 * qd_layout_par<arma::vec>(c, "link_gain_dB")(0));
    arma::uword p = 0;
    double worst = 0.0;
    for (arma::uword i = 0; i < y.n_ray(); ++i)
    {
        if (!(y.power(i, 0) > 0.0 || y.path_type(i) <= 1))
            continue;
        REQUIRE(p < c.coeff[0].n_slices);
        const double amp = std::sqrt(y.power(i, 0) * g);
        const std::complex<double> ph = std::polar(amp, -2.0 * arma::datum::pi * (d3 + 299792458.0 * y.delay(i)) / lambda);
        for (arma::uword r = 0; r < 2; ++r)
            for (arma::uword t = 0; t < 2; ++t)
            {
                const arma::uword q = 2 * (2 * t + r); // Re/Im of VV, HV, VH, HH
                const std::complex<double> e = ph * std::complex<double>(y.polmat(q, i, 0), y.polmat(q + 1, i, 0));
                worst = std::max(worst, std::abs(c.coeff[0](r, t, p) - e) / std::max(amp, 1e-300));
            }
        ++p;
    }
    CHECK(p == c.coeff[0].n_slices);
    CHECK(worst < 1e-6);
}

TEST_CASE("get_channels_from_rays - sectors share rays and differ by antennas")
{
    quadriga_lib::layout L = two_sites(four_uts().cols(0, 0));
    quadriga_lib::set_antenna(L, "3gpp", {{"panel", {2, 1, 1, 1}}}, {}, {0});
    quadriga_lib::init_link_states(L);
    const auto ch = quadriga_lib::get_channels_from_rays(L, quadriga_lib::generate_rays(L, 0), "rays", 0);
    REQUIRE(ch.size() == 2);
    CHECK(ch[0].coeff[0].n_cols == 2);  // 3gpp panel, 2 elements
    CHECK(ch[1].coeff[0].n_cols == 2);  // xpol
    CHECK(arma::approx_equal(ch[0].path_length[0], ch[1].path_length[0], "absdiff", 1e-12));
    CHECK(arma::approx_equal(ch[0].path_gain[0], ch[1].path_gain[0], "absdiff", 1e-20));
    CHECK(!arma::approx_equal(ch[0].coeff[0], ch[1].coeff[0], "absdiff", 1e-9));
}

TEST_CASE("get_channels_from_rays - a moving site leaves the values of other sites unchanged")
{
    quadriga_lib::layout L = two_sites(four_uts());
    const arma::vec times = arma::linspace(0.0, 1.0, 3);
    quadriga_lib::init_link_states(L);
    const auto r0 = quadriga_lib::generate_rays(L);
    const auto c0 = quadriga_lib::get_channels_from_rays(L, r0, {}, {}, {}, times);
    const auto K0 = L.links;
    L.tx.speed = {2.0, 2.0, 0.0}; // BS1 moves: dual mobility for BS1 only
    L.tx.direction = arma::mat{{0.3, 0.3, arma::datum::nan}, {0.0, 0.0, 0.0}};
    quadriga_lib::init_link_states(L);
    const auto r1 = quadriga_lib::generate_rays(L);
    const auto c1 = quadriga_lib::get_channels_from_rays(L, r1, {}, {}, {}, times);
    REQUIRE(c1.size() == c0.size());
    arma::uword n_diff = 0;
    for (arma::uword l = 0; l < L.links.n_link(); ++l)
    {
        CHECK(L.links.los[l] == K0.los[l]);
        CHECK(L.links.gbsm_seed[l] == K0.gbsm_seed[l]);
        if (L.links.i_tx[l] == 1)
            CHECK(qd_layout_diff_rays(r1[l][0], r0[l][0], 1e-12) == "");
        else
            n_diff += qd_layout_diff_rays(r1[l][0], r0[l][0], 1e-12) != "";
    }
    CHECK(n_diff > 0); // the moving site uses dual mobility
    for (size_t c = 0; c < c0.size(); ++c)
        if (c % 3 == 2) // BS2
        {
            CHECK(qd_layout_same_data(c1[c].coeff[2], c0[c].coeff[2], 1e-12));
            CHECK(arma::approx_equal(qd_layout_par<arma::vec>(c1[c], "link_gain_dB"), qd_layout_par<arma::vec>(c0[c], "link_gain_dB"), "absdiff", 1e-9));
        }
}

TEST_CASE("get_channels_from_rays - input validation")
{
    quadriga_lib::layout L = two_sites(four_uts().cols(0, 1));
    const std::vector<std::vector<quadriga_lib::gbsm_rays>> none;
    CHECK(qd_layout_throws([&] { quadriga_lib::get_channels_from_rays(L, none); }) == "Call 'init_link_states' first.");
    quadriga_lib::init_link_states(L);
    const auto rays = quadriga_lib::generate_rays(L);
    CHECK_NOTHROW(quadriga_lib::get_channels_from_rays(L, rays));
    CHECK(qd_layout_throws([&] { quadriga_lib::get_channels_from_rays(L, rays, "bogus"); }) ==
          "Input 'flags' has the unknown flag 'bogus'; allowed: 'rays', 'phase', 'drift', 'oxygen', 'absolute', 'nolinkgain', 'all'.");
    auto thr = [&](const std::vector<std::vector<quadriga_lib::gbsm_rays>> &r, const quadriga_lib::uint_list &i, const arma::vec &times,
                   const quadriga_lib::flag_list &flags, double overlap, const std::string &msg)
    { CHECK(qd_layout_throws([&] { quadriga_lib::get_channels_from_rays(L, r, flags, i, {}, times, overlap); }) == msg); };
    thr(rays, {0, 1}, {}, {}, 0.5, "Input 'rays' must have one entry per link of 'i_link'.");
    thr(rays, {}, {}, {"phase", "drift"}, 0.5, "Flags 'phase' and 'drift' cannot be combined.");
    thr(rays, {}, {}, {}, 1.5, "Input 'overlap' must be in [0, 1].");
    thr(rays, {}, arma::vec{0.0, arma::datum::nan}, {}, 0.5, "Input 'times' must be finite.");
    thr(rays, {}, {}, "drift", 0.5,
        "Channel 'BS1:0_UT1': Mobility 'drift' needs 'rays.fbs_pos' and 'rays.lbs_pos'; solve the scatterers first.");
    auto r2 = rays;
    r2[1].push_back(r2[1][0]);
    thr(r2, {}, {}, {}, 0.5, "Entry 1: Input 'rays' must have 1 or n_freq objects per link.");
    r2 = rays;
    r2[2][0].center_freq = {2.0e9};
    thr(r2, {}, {}, {}, 0.5, "Entry 2: The frequencies of 'rays' do not match 'center_freq' of the layout.");
    // Members outside the hash are checked where they address memory
    quadriga_lib::layout M = L;
    M.pairing = arma::umat{{0, 2}, {0, 0}};
    CHECK(qd_layout_throws([&] { quadriga_lib::get_channels_from_rays(M, rays); }) ==
          "Input 'layout' is not valid: member 'pairing' must have 2 rows with indices of sites and terminals.");
    CHECK(qd_layout_throws([&] { quadriga_lib::get_channels_layout(M); }) ==
          "Input 'layout' is not valid: member 'pairing' must have 2 rows with indices of sites and terminals.");
    M = L;
    M.rx.i_antenna[0] = 3;
    CHECK(qd_layout_throws([&] { quadriga_lib::get_channels_from_rays(M, rays); }) ==
          "Input 'layout' is not valid: rx: Member 'i_antenna' is larger than the number of antennas.");
    // Two tracks without times need equal row counts
    L.rx = qd_layout_points({"UT1"}, {0}, arma::mat{{10.0, 20.0, 30.0}, {100.0, 100.0, 100.0}, {1.5, 1.5, 1.5}});
    L.tx = qd_layout_points({"BS1"}, {0}, arma::mat{{0.0, 1.0}, {0.0, 0.0}, {25.0, 25.0}});
    L.tx.scenario = {"UMa", "UMa"};
    quadriga_lib::init_link_states(L);
    const auto r3 = quadriga_lib::generate_rays(L);
    CHECK(qd_layout_throws([&] { quadriga_lib::get_channels_from_rays(L, r3); }) ==
          "Channel 'BS1_UT1': the Tx and the Rx track have 2 and 3 rows; give 'times' or tracks with equal row counts.");
}

TEST_CASE("get_channels_from_rays - default quadriga run")
{
    quadriga_lib::layout L = two_sites(four_uts().cols(0, 1));
    L.center_freq = {3.5e9, 3.6e9};
    quadriga_lib::init_link_states(L, "quadriga");
    CHECK(L.links.sos_preset == "Comb256");
    const auto rays = quadriga_lib::generate_rays(L);
    REQUIRE(rays[0].size() == 1);
    CHECK(rays[0][0].n_freq() == 2);
    CHECK(rays[0][0].fbs_pos.n_cols == rays[0][0].n_ray());
    const auto ch = quadriga_lib::get_channels_from_rays(L, rays, {}, {}, {}, arma::vec{0.0, 0.5});
    REQUIRE(ch.size() == 3 * 2 * 2);
    for (const auto &c : ch)
    {
        CHECK(c.coeff.size() == 2);
        CHECK(c.coeff[0].is_finite());
        CHECK(arma::accu(arma::abs(c.coeff[0])) > 0.0);
    }
}

TEST_CASE("generate_rays - an edited indoor state equals the state fixed by the indoor column")
{
    // UT1 at 7.5 m (floor 3): its indoor state is edited in the links of one layout and fixed by the column in another,
    // both with NLOS links; the rays and the link gain of its links agree, in both directions (building to outdoor and
    // outdoor to building), so that the floor, the indoor distance and the O2I model follow the edited state
    arma::mat ut = four_uts();
    ut(2, 0) = 7.5;
    for (const char *method : {"38.901", "quadriga"})
        for (int to_building = 0; to_building < 2; ++to_building)
        {
            INFO(method << (to_building ? ", outdoor to building" : ", building to outdoor"));
            quadriga_lib::layout A = two_sites(ut), B = two_sites(ut);
            A.rx.indoor = {to_building ? 0 : 1, 0, 0, 0};
            B.rx.indoor = {to_building ? 1 : 0, 0, 0, 0};
            quadriga_lib::init_link_states(A, method);
            quadriga_lib::init_link_states(B, method);
            std::vector<arma::uword> ls;
            for (arma::uword l = 0; l < A.links.n_link(); ++l)
            {
                REQUIRE(A.links.i_rx[l] == B.links.i_rx[l]);
                A.links.los[l] = B.links.los[l]; // the LOS draw uses the drawn indoor distance; equal states for the comparison
                if (A.links.i_rx[l] == 0)
                    A.links.indoor[l] = to_building ? 1 : 0, A.links.los[l] = B.links.los[l] = 0, ls.push_back(l);
            }
            CHECK(A.links.floor_id[ls[0]] == (to_building ? 0u : 2u)); // the stored values are those of the drawn state
            const auto ra = quadriga_lib::generate_rays(A, ls), rb = quadriga_lib::generate_rays(B, ls);
            for (size_t j = 0; j < ls.size(); ++j)
                CHECK(qd_layout_diff_rays(ra[j][0], rb[j][0], 1e-12) == "");
            const auto ca = quadriga_lib::get_channels_from_rays(A, ra, {}, ls), cb = quadriga_lib::get_channels_from_rays(B, rb, {}, ls);
            REQUIRE(ca.size() == cb.size());
            for (size_t c = 0; c < ca.size(); ++c)
                CHECK(arma::approx_equal(qd_layout_par<arma::vec>(ca[c], "link_gain_dB"), qd_layout_par<arma::vec>(cb[c], "link_gain_dB"), "absdiff", 1e-9));
        }
}

TEST_CASE("init_link_states - a conf that several families list belongs to the family of the site")
{
    // InF_LOS is listed by all InF families; in a DH hall an edited NLOS state gets InF_NLOS_DH, as the exact name does
    quadriga_lib::layout L = two_sites(four_uts() * 0.1, "InF_DH"), M = L;
    L.tx.pos.row(2).fill(8.0), M.tx.pos.row(2).fill(8.0);
    L.rx.scenario = {"InF_LOS", "", "", ""};
    M.rx.scenario = {"InF_NLOS_DH", "", "", ""};
    quadriga_lib::init_link_states(L);
    quadriga_lib::init_link_states(M);
    const auto &C = L.links.conf_names;
    CHECK(std::count(C.begin(), C.end(), std::string("InF_NLOS_DH")) == 1);
    CHECK(std::count(C.begin(), C.end(), std::string("InF_NLOS_SL")) == 0);
    CHECK(L.links.los[0] == 1);
    L.links.los[0] = 0;
    // An exact name fixes the state, so the edit has no effect; the conf and seed stay those of InF_LOS
    CHECK(qd_layout_diff_rays(quadriga_lib::generate_rays(L, 0)[0][0], quadriga_lib::generate_rays(M, 0)[0][0], 1e-12) != "");
    L.rx.scenario = {"", "", "", ""}; // the family: the edit gives the NLOS conf of the DH hall
    quadriga_lib::init_link_states(L);
    L.links.los[0] = 0;
    CHECK(qd_layout_diff_rays(quadriga_lib::generate_rays(L, 0)[0][0], quadriga_lib::generate_rays(M, 0)[0][0], 1e-12) == "");
}

TEST_CASE("generate_rays - the ground reflection")
{
    // GR_enabled through the overrides of the sites; the chain with the ground permittivity of lsp_generate
    quadriga_lib::layout L = two_sites(four_uts());
    L.tx.scenpar_override["GR_enabled"] = {1.0, 1.0, 1.0};
    L.rx.scenario = {"UMa_NLOS", "UMa_NLOS", "UMa_NLOS", "UMa_NLOS"};
    conf_t nlos = conf("UMa_NLOS");
    nlos.sp["GR_enabled"] = 1.0;
    const arma::mat ut = four_uts();
    for (const char *method : {"38.901", "quadriga"})
    {
        quadriga_lib::init_link_states(L, method);
        const auto rays = quadriga_lib::generate_rays(L);
        const auto a = chain(method, nlos, qd_layout_oracle_seed(4711, "gbsm|BS1|0|UMa_NLOS"), col3(0.0, 0.0, 25.0), ut, arma::u32_vec(4, arma::fill::zeros),
                             arma::vec(4, arma::fill::zeros), std::vector<bool>(4, false), L.center_freq, ut);
        for (arma::uword t = 0; t < 4; ++t)
        {
            const arma::uword l = link_of(L.links, 0, t);
            CHECK(qd_layout_diff_rays(rays[l][0], a[t][0], 1e-12) == "");
            CHECK(arma::accu(rays[l][0].path_type == 1) == 1); // one GR ray
            CHECK(rays[l][0].gr_eps.n_elem == 1);
        }
    }
}

TEST_CASE("get_channels_from_rays - antennas that are not evaluated")
{
    // An antenna that is not evaluated uses the generic antenna, except one spaced in wavelengths, whose size in metres is
    // not defined
    quadriga_lib::layout L = two_sites(four_uts().cols(0, 0));
    quadriga_lib::init_link_states(L);
    const auto rays = quadriga_lib::generate_rays(L);
    quadriga_lib::set_antenna(L, "dipole", {}, "noeval", {2}, NAN);
    auto ch = quadriga_lib::get_channels_from_rays(L, rays);
    REQUIRE(ch.size() == 3);
    CHECK(ch[2].n_tx() == 2);
    quadriga_lib::set_antenna(L, "3gpp", {{"panel", {4, 1, 1, 1}}}, "noeval", {2}, NAN);
    CHECK(qd_layout_throws([&] { quadriga_lib::get_channels_from_rays(L, rays); }) ==
          "Tx node 'BS2' (sector 0): its antenna is spaced in wavelengths and not evaluated; call 'eval_antennas' of the layout.");
    L.eval_antennas();
    ch = quadriga_lib::get_channels_from_rays(L, rays);
    CHECK(ch[2].n_tx() == 4);
}

TEST_CASE("get_channels_from_rays - a layout without propagation links gives empty results")
{
    // The only pair is co-located: stage 1 gives an empty link table, the other stages and the one call empty results
    quadriga_lib::layout L = two_sites(col3(0.0, 0.0, 25.0));
    L.tx = qd_layout_points({"BS1"}, {0}, col3(0.0, 0.0, 25.0));
    L.tx.scenario = {"UMa"};
    arma::umat idx(1, 1);
    CHECK(quadriga_lib::get_channels_layout(L, {}, {}, {}, 0.5, "", -1, {}, &idx).empty());
    CHECK(idx.n_rows == 5);
    CHECK(idx.n_cols == 0);
    quadriga_lib::init_link_states(L);
    CHECK(L.links.n_link() == 0);
    const auto rays = quadriga_lib::generate_rays(L);
    CHECK(rays.empty());
    CHECK(quadriga_lib::get_channels_from_rays(L, rays, {}, {}, {}, {}, 0.5, &idx).empty());
    CHECK(idx.n_cols == 0);
    CHECK(quadriga_lib::get_channels_layout(L).empty());
}

TEST_CASE("get_channels_from_rays - i_tx_node selects one Tx node per terminal")
{
    // Oracle of the tests of 'i_tx_node': the part of the call with all Tx nodes that belongs to the selected Tx nodes
    quadriga_lib::layout L = qd_layout_sectors();
    quadriga_lib::init_link_states(L);
    const auto rays = quadriga_lib::generate_rays(L);
    arma::umat idx_all, idx, idx_ref;
    const auto all = quadriga_lib::get_channels_from_rays(L, rays, {}, {}, {}, {}, 0.5, &idx_all);
    REQUIRE(all.size() == 4 * 5 * 2);
    for (arma::uword a = 0; a < 5; ++a) // The sectors differ, so that a wrong one shows (first Rx node, first frequency)
        for (arma::uword b = 0; b < a; ++b)
            if (L.tx.name[a] == L.tx.name[b])
                CHECK(!qd_layout_same_data(arma::cube(arma::abs(all[a].coeff[0])), arma::cube(arma::abs(all[b].coeff[0])), 1e-2));

    const arma::uvec tx_node = {3, 0, 4}; // UT1: BS2:1, UT2: BS1:0, UT3: BS1:2
    const auto ch = quadriga_lib::get_channels_from_rays(L, rays, {}, {}, tx_node, {}, 0.5, &idx);
    REQUIRE(ch.size() == 4 * 2);
    CHECK(qd_layout_same_int(arma::umat(idx.rows(0, 2)), arma::umat{{3, 0, 3, 4, 3, 0, 3, 4}, {0, 1, 2, 3, 0, 1, 2, 3}, {0, 0, 0, 0, 1, 1, 1, 1}}));
    CHECK(arma::all(idx.row(4) == idx.row(0))); // the serving Tx node
    CHECK(ch[2].name == "BS2:1_UT1:1");
    CHECK(qd_layout_diff_channels(ch, qd_layout_serving(L, all, idx_all, tx_node, idx_ref)) == "");
    CHECK(qd_layout_same_int(idx, idx_ref));
    CHECK(qd_layout_diff_channels(quadriga_lib::get_channels_from_rays(L, rays, {}, {}, {3, 0, 4}), ch) == ""); // A hand-typed list
    CHECK(quadriga_lib::get_channels_from_rays(L, rays, {}, {}, arma::uvec(), {}, 0.5, &idx).size() == all.size());
    CHECK(qd_layout_same_int(idx, idx_all)); // Empty: all Tx nodes
}

TEST_CASE("get_channels_from_rays - i_tx_node on a track with two segments and all options")
{
    // 60 GHz (oxygen absorption), other values than the default for all options; each of them changes the selected
    // channels, so that a lost option would show
    quadriga_lib::layout L = qd_layout_sector_tracks(60.0e9);
    quadriga_lib::init_link_states(L);
    REQUIRE(L.links.n_link() == 2 * 2 * 2);
    const auto rays = quadriga_lib::generate_rays(L, {}, "scatterers");
    const arma::vec times = arma::regspace(0.0, 0.5, 7.0);
    const arma::uvec tx_node = {4, 1};
    arma::umat idx_all, idx, idx_ref;
    const auto all = quadriga_lib::get_channels_from_rays(L, rays, {"oxygen", "absolute", "nolinkgain", "rays", "drift"}, {}, {}, times, 0.25, &idx_all);
    auto call = [&](const char *output, const char *mobility, bool oxygen, bool absolute, double overlap, bool pathloss)
    { return quadriga_lib::get_channels_from_rays(L, rays, qdt_flags({{"oxygen", oxygen}, {"absolute", absolute}, {"nolinkgain", !pathloss}, {"rays", output == "rays"}, {"phase", mobility == "phase"}, {"drift", mobility == "drift"}}), {}, tx_node, times, overlap, &idx); };
    const auto ch = call("rays", "drift", true, true, 0.25, false);
    REQUIRE(ch.size() == 2);
    CHECK(ch[0].n_snap() == 15);
    CHECK(qd_layout_diff_channels(ch, qd_layout_serving(L, all, idx_all, tx_node, idx_ref)) == "");
    CHECK(qd_layout_same_int(idx, idx_ref));
    CHECK(qd_layout_same_int(arma::umat(idx.rows(0, 2)), arma::umat{{4, 1}, {0, 1}, {0, 0}}));
    CHECK(qd_layout_diff_channels(ch, call("taps", "drift", true, true, 0.25, false)) != "");
    CHECK(qd_layout_diff_channels(ch, call("rays", "phase", true, true, 0.25, false)) != "");
    CHECK(qd_layout_diff_channels(ch, call("rays", "drift", false, true, 0.25, false)) != "");
    CHECK(qd_layout_diff_channels(ch, call("rays", "drift", true, false, 0.25, false)) != "");
    CHECK(qd_layout_diff_channels(ch, call("rays", "drift", true, true, 0.5, false)) != "");
    CHECK(qd_layout_diff_channels(ch, call("rays", "drift", true, true, 0.25, true)) != "");
}

TEST_CASE("get_channels_from_rays - i_tx_node with i_link, pairing and terminals without channels, and its errors")
{
    quadriga_lib::layout L = qd_layout_sectors();
    L.center_freq = {3.5e9};
    quadriga_lib::init_link_states(L);
    const auto rays = quadriga_lib::generate_rays(L);
    const arma::uvec tx_node = {3, 0, 4};
    arma::umat idx_all, idx, idx_ref;
    const auto all = quadriga_lib::get_channels_from_rays(L, rays, {}, {}, {}, {}, 0.5, &idx_all);
    const auto ref = qd_layout_serving(L, all, idx_all, tx_node, idx_ref);
    REQUIRE(ref.size() == 4);
    auto call = [&](const quadriga_lib::layout &M, const std::vector<arma::uword> &links, const arma::uvec &node)
    {
        std::vector<std::vector<quadriga_lib::gbsm_rays>> r;
        for (arma::uword l : links)
            r.push_back(rays[l]);
        return quadriga_lib::get_channels_from_rays(M, links.empty() ? rays : r, {}, links, node, {}, 0.5, &idx);
    };
    auto link = [&](arma::uword s, arma::uword t) { return link_of(L.links, s, t); };

    // Unsorted i_link with both links of UT1, the link of UT2 to the other site (no channel) and the link of UT3 to its site
    CHECK(qd_layout_diff_channels(call(L, {link(0, 2), link(1, 1), link(0, 0), link(1, 0)}, tx_node), {ref[0], ref[2], ref[3]}) == "");
    CHECK(qd_layout_same_int(arma::umat(idx.rows(0, 2)), arma::umat{{3, 3, 4}, {0, 2, 3}, {0, 0, 0}}));
    CHECK(arma::all(idx.row(4) == idx.row(0)));

    // A pairing of UT1 with both sites and of UT2 with its site: UT3 has no pairs and is left out
    quadriga_lib::layout M = L;
    M.pairing = arma::umat{{0, 1, 0}, {0, 0, 1}};
    CHECK(qd_layout_diff_channels(call(M, {}, tx_node), {ref[0], ref[1], ref[2]}) == "");
    CHECK(qd_layout_same_int(arma::umat(idx.rows(0, 2)), arma::umat{{3, 0, 3}, {0, 1, 2}, {0, 0, 0}}));
    CHECK(arma::all(idx.row(4) == idx.row(0)));

    // UT1 has a pair, but not with the site of its Tx node: an error, also without its links in i_link
    M.pairing = arma::umat{{0, 0, 0}, {0, 1, 2}};
    const std::string conflict = "Terminal 'UT1': 'pairing' of the layout does not link it to the site 'BS2' of its Tx node in 'i_tx_node'.";
    CHECK(qd_layout_throws([&] { call(M, {}, tx_node); }) == conflict);
    CHECK(qd_layout_throws([&] { call(M, {link(0, 1)}, tx_node); }) == conflict);
    CHECK_NOTHROW(call(M, {}, {}));
    quadriga_lib::layout M3 = L; // The same for UT3, whose indices as terminal (2) and as Rx node (3) differ
    M3.pairing = arma::umat{{1, 0, 0}, {0, 1, 2}};
    CHECK(qd_layout_throws([&] { call(M3, {}, {3, 0, 3}); }) ==
          "Terminal 'UT3': 'pairing' of the layout does not link it to the site 'BS2' of its Tx node in 'i_tx_node'.");

    // One entry per terminal (not per Rx node); indices of Tx nodes (not of sites)
    const std::string length = "Input 'i_tx_node' must be empty or have one entry per Rx terminal.";
    CHECK(qd_layout_throws([&] { call(L, {}, {3, 0}); }) == length);
    CHECK(qd_layout_throws([&] { call(L, {}, {3, 0, 3, 4}); }) == length);
    CHECK(qd_layout_throws([&] { call(L, {}, {3, 5, 4}); }) == "Entry 1: Input 'i_tx_node' must be the index of a Tx node.");
    M3.pairing = arma::umat{{1, 0}, {0, 1}}; // Also the entry of a terminal without pairs is checked
    CHECK(qd_layout_throws([&] { call(M3, {}, {3, 0, 5}); }) == "Entry 2: Input 'i_tx_node' must be the index of a Tx node.");
    CHECK_THROWS_AS(call(L, {}, {3, 0}), std::invalid_argument);
    CHECK_THROWS_AS(call(L, {}, {3, 5, 4}), std::invalid_argument);
    CHECK_THROWS_AS(call(M, {}, tx_node), std::invalid_argument);
}

TEST_CASE("get_channels_from_rays - i_tx_node of a terminal at the position of all sites gives no channel")
{
    // UT2 is at the common position of both sites: no links, node 0 from attach_terminals
    quadriga_lib::layout L = qd_layout_sectors();
    L.tx.pos = arma::repmat(col3(0.0, 0.0, 25.0), 1, 5);
    L.rx.pos.col(1) = col3(0.0, 0.0, 25.0);
    quadriga_lib::init_link_states(L);
    REQUIRE(L.links.n_link() == 4);
    const auto rays = quadriga_lib::generate_rays(L);
    arma::uvec site;
    const arma::uvec node = quadriga_lib::attach_terminals(L, {}, {}, {}, &site);
    REQUIRE(node.n_elem == 3);
    CHECK(node[1] == 0);
    arma::umat idx;
    for (int paired = 0; paired < 2; ++paired) // All pairs, then the pairs with the serving sites
    {
        CHECK(quadriga_lib::get_channels_from_rays(L, rays, {}, {}, node, {}, 0.5, &idx).size() == 3 * 2);
        CHECK(qd_layout_same_int(arma::umat(idx.row(1)), arma::umat{{0, 2, 3, 0, 2, 3}}));
        CHECK(quadriga_lib::get_channels_layout(L, {}, node, {}, 0.5, "", -1, {}, &idx).size() == 3 * 2);
        CHECK(qd_layout_same_int(arma::umat(idx.row(1)), arma::umat{{0, 2, 3, 0, 2, 3}}));
        L.pairing = arma::join_cols(site.t(), arma::regspace<arma::urowvec>(0, 2));
    }

    // The check of the pairs uses only the pairing: a pair of UT2 with the other site is a conflict, although it has no links
    L.pairing = arma::umat(arma::uvec{1, 1}); // (BS2, UT2)
    const std::string conflict = "Terminal 'UT2': 'pairing' of the layout does not link it to the site 'BS1' of its Tx node in 'i_tx_node'.";
    CHECK(qd_layout_throws([&] { quadriga_lib::get_channels_from_rays(L, rays, {}, {}, node); }) == conflict);
    CHECK(qd_layout_throws([&] { quadriga_lib::get_channels_layout(L, {}, node); }) == conflict);
}

// A track of 6 rows along +x from (120, 40) in steps of 50 m (rows 0-1 the scenario of the site, UMa; rows 2-3 UMa_NLOS;
// rows 4-5 UMa: three segments) and a track of 3 rows from (-90, 150) with indoor 0, 1, 1 (two segments)
quadriga_lib::layout segment_layout()
{
    quadriga_lib::layout L = two_sites(four_uts().cols(0, 1));
    arma::mat p1(3, 6), p2 = {{-90.0, -80.0, -70.0}, {150.0, 150.0, 150.0}, {1.5, 1.5, 1.5}};
    for (arma::uword i = 0; i < 6; ++i)
        p1(0, i) = 120.0 + 50.0 * (double)i, p1(1, i) = 40.0, p1(2, i) = 1.5;
    L.rx = qd_layout_nodes_from({p1, p2});
    L.rx.scenario = {"", "", "UMa_NLOS", "UMa_NLOS", "", "", "", "", ""};
    L.rx.indoor = {0, 0, 0, 0, 0, 0, 0, 1, 1};
    return L;
}

TEST_CASE("init_link_states - a change of scenario or indoor starts a segment, the wrap image is kept")
{
    quadriga_lib::layout L = segment_layout();
    L.wrap = arma::mat{{500.0, 250.0}, {0.0, 433.0}};
    quadriga_lib::init_link_states(L);
    const auto &K = L.links;
    REQUIRE(K.n_link() == 3 * 2 + 2 * 2);
    // Order: terminal, site, segment
    CHECK(qd_layout_same_int(K.i_rx, arma::u32_vec{0, 0, 0, 0, 0, 0, 1, 1, 1, 1}));
    CHECK(qd_layout_same_int(K.i_tx, arma::u32_vec{0, 0, 0, 1, 1, 1, 0, 0, 1, 1}));
    CHECK(qd_layout_same_int(K.i_segment, arma::u32_vec{0, 1, 2, 0, 1, 2, 0, 1, 0, 1}));
    const arma::uword start[2][3] = {{0, 2, 4}, {6, 7, 0}};
    const char *site[2] = {"BS1", "BS2"};
    const double sx[2] = {0.0, 400.0}, sy[2] = {0.0, 30.0}, sz[2] = {25.0, 20.0};
    const double lambda = conf("UMa_NLOS").sp.at("LOS_state_lambda");
    arma::uword n_moved = 0; // links whose nearest image at the segment start is not that of the first row
    for (arma::uword l = 0; l < K.n_link(); ++l)
    {
        const arma::uword s = K.i_tx[l], t = K.i_rx[l], k = K.i_segment[l], r0 = start[t][0], r = start[t][k];
        const lattice_image I0 = nearest_lattice_image(L.wrap, L.rx.pos(0, r0) - sx[s], L.rx.pos(1, r0) - sy[s]);
        const arma::uword img = I0.index;
        CHECK(K.image[l] == img);
        n_moved += nearest_lattice_image(L.wrap, L.rx.pos(0, r) - sx[s], L.rx.pos(1, r) - sy[s]).index != img;
        const double x = L.rx.pos(0, r), y = L.rx.pos(1, r), vx = sx[s] + I0.dx, vy = sy[s] + I0.dy;
        const std::string img_s = std::to_string(img);
        if (t == 0 && k == 1) // the exact name fixes NLOS
            CHECK(K.los[l] == 0);
        else // drawn at the segment start from the field of the site and image
        {
            const double d2d = K.d2d_in[l];
            const arma::vec p = quadriga_lib::los_probability(
                    "UMa", arma::vec{sz[s]}, arma::vec{1.5},
                    arma::vec{std::max(std::hypot(x - vx, y - vy) - d2d, 0.0)});
            const double u = field(lambda, x, y, qd_layout_oracle_seed(4711, std::string("los|") + site[s] + "|" + img_s + "|UMa"));
            CHECK(K.los[l] == (u < p(0) ? 1u : 0u));
        }
        const bool building = t == 1 && k == 1;
        CHECK(K.indoor[l] == (building ? 1 : 0));
        if (building) // the O2I values of the first position of the terminal
        {
            const double c1 = field(25.0, -90.0, 150.0, qd_layout_oracle_seed(4711, "d2din1|UMa")), c2 = field(25.0, -90.0, 150.0, qd_layout_oracle_seed(4711, "d2din2|UMa"));
            CHECK(std::abs(K.o2i_rnd(1, 1) - c1) < 1e-12);
            CHECK(std::abs(K.d2d_in[l] - std::min(c1, c2) * 25.0) < 1e-9);
            CHECK(K.floor_id[l] == 0);
        }
        else
            CHECK(K.d2d_in[l] == 0.0);
        const std::string cname = std::string("UMa_") + (K.los[l] ? "LOS" : "NLOS") + (building ? "_O2I" : "");
        CHECK(K.conf_names[K.i_conf[l]] == cname);
        CHECK(K.gbsm_seed[l] == qd_layout_oracle_seed(4711, std::string("gbsm|") + site[s] + "|" + img_s + "|" + cname));
    }
    CHECK(n_moved > 0); // the kept image differs from the nearest one at some segment start
}

TEST_CASE("generate_rays - the rays of segment k refer to its first row")
{
    // Oracle: the same terminal as a point drop at the first row of the segment, with the scenario and indoor state of
    // the segment and the indoor distance of the link
    quadriga_lib::layout L = segment_layout();
    quadriga_lib::init_link_states(L);
    const auto &K = L.links;
    const auto rays = quadriga_lib::generate_rays(L);
    const arma::uword start[2][3] = {{0, 2, 4}, {6, 7, 0}};
    for (arma::uword l = 0; l < K.n_link(); ++l)
    {
        const arma::uword s = K.i_tx[l], t = K.i_rx[l], r = start[t][K.i_segment[l]];
        CHECK(arma::approx_equal(arma::vectorise(rays[l][0].rx_pos), L.rx.pos.col(r), "absdiff", 0.0));
        quadriga_lib::layout M = two_sites(L.rx.pos.col(r));
        M.rx.scenario = {L.rx.scenario[r]};
        M.rx.indoor = {L.rx.indoor[r]};
        if (K.indoor[l] == 1)
            M.rx.d2d_in = {K.d2d_in[l]};
        quadriga_lib::init_link_states(M);
        const arma::uword m = link_of(M.links, s, 0);
        CHECK(M.links.los[m] == K.los[l]);
        CHECK(qd_layout_diff_rays(rays[l][0], quadriga_lib::generate_rays(M, m)[0][0], 1e-12) == "");
    }
}

TEST_CASE("get_channels_from_rays - the cross-fade of a track with two segments is continuous in power")
{
    // One site, a track of 12 rows in steps of 1 m: rows 0-5 UMa_LOS, rows 6-11 UMa_NLOS. Oracle: the "rays" channel of
    // each segment from gbsm_channel with the link gain and K-factor ratio of its first row, over its rows and
    // those of the ramp (rows 5-7: floor(0.5 * 6 + 0.5) = 3 snapshots, one before row 6), each with delays relative to its
    // own LOS ("phase"), joined by crossfade_segments; "taps" of the pipeline come from the taps of the segments
    quadriga_lib::layout L = two_sites(col3(100.0, 20.0, 1.5));
    L.tx = qd_layout_points({"BS1"}, {0}, col3(0.0, 0.0, 25.0));
    L.tx.scenario = {"UMa"};
    for (const auto &kv : small_sets)
        L.tx.scenpar_override[kv.first] = arma::vec{kv.second};
    arma::mat R(3, 12);
    for (arma::uword i = 0; i < 12; ++i)
        R(0, i) = 100.0 + (double)i, R(1, i) = 20.0, R(2, i) = 1.5;
    L.rx = qd_layout_nodes_from({R});
    L.rx.scenario = {"UMa_LOS", "UMa_LOS", "UMa_LOS", "UMa_LOS", "UMa_LOS", "UMa_LOS", "UMa_NLOS", "UMa_NLOS", "UMa_NLOS", "UMa_NLOS", "UMa_NLOS", "UMa_NLOS"};
    L.rx.speed = arma::vec(12, arma::fill::ones);
    quadriga_lib::init_link_states(L);
    const auto &K = L.links;
    REQUIRE(K.n_link() == 2);
    const auto rays = quadriga_lib::generate_rays(L);
    const arma::mat t0 = col3(0.0, 0.0, 25.0), T = arma::repmat(t0, 1, 12), O(3, 1, arma::fill::zeros);
    const quadriga_lib::arrayant<double> xpol = quadriga_lib::generate_antenna<double>("xpol", NAN, 3.5e9);
    for (const char *output : {"taps", "rays"})
    {
        std::vector<quadriga_lib::channel<double>> part(2);
        for (arma::uword k = 0; k < 2; ++k)
        {
            const arma::uword a = k == 0 ? 0 : 5, b = k == 0 ? 7 : 11, r0 = k == 0 ? 0 : 6;
            arma::vec kf;
            const arma::vec g = gain("38.901", conf(k == 0 ? "UMa_LOS" : "UMa_NLOS"), K.gbsm_seed[k], t0, R.col(r0), T.cols(a, b), R.cols(a, b), 0.0, 0.0,
                                     L.center_freq, 0, "", {}, 25.0, 0, "", true, {}, &kf);
            part[k] = quadriga_lib::gbsm_channel(xpol, xpol, rays[k][0], "rays", 0, g, T.cols(a, b), R.cols(a, b), O, O,
                                                 kf);
        }
        const quadriga_lib::channel<double> X = quadriga_lib::crossfade_segments(part, qdt_flags({{"rays", output == "rays"}}), arma::uvec{0, 3});
        const auto C = quadriga_lib::get_channels_from_rays(L, rays, qdt_flags({{"rays", output == "rays"}}));
        REQUIRE(C.size() == 1);
        REQUIRE(C[0].n_snap() == 12);
        for (arma::uword s = 0; s < 12; ++s)
        {
            REQUIRE(arma::size(C[0].coeff[s]) == arma::size(X.coeff[s]));
            CHECK(arma::approx_equal(C[0].coeff[s], X.coeff[s], "absdiff", 1e-8 * arma::abs(X.coeff[s]).max()));
            CHECK(arma::approx_equal(C[0].delay[s], X.delay[s], "absdiff", 1e-15));
        }
        // Snapshot times at the rows (speed 1 m/s) give the same channel; the one call gives that of the manual path
        const auto Ct = quadriga_lib::get_channels_from_rays(L, rays, qdt_flags({{"rays", output == "rays"}}), {}, {}, arma::regspace(0.0, 11.0));
        const auto C1 = quadriga_lib::get_channels_layout(L, qdt_flags({{"rays", output == "rays"}}));
        for (arma::uword s = 0; s < 12; ++s)
        {
            CHECK(qd_layout_same_data(Ct[0].coeff[s], C[0].coeff[s], 1e-12));
            CHECK(qd_layout_same_data(C1[0].coeff[s], C[0].coeff[s], 1e-12));
            CHECK(qd_layout_same_data(C1[0].delay[s], C[0].delay[s], 1e-12));
        }
    }

    // A selected segment alone gives its own snapshots; non-consecutive selected segments throw
    const auto C0 = quadriga_lib::get_channels_from_rays(L, {rays[1]}, "rays", arma::uvec{1});
    CHECK(C0[0].n_snap() == 6);
    const arma::vec back = {0.0, 1.0, 8.0, 2.0};
    CHECK(qd_layout_throws([&] { quadriga_lib::get_channels_from_rays(L, rays, "rays", {}, {}, back); }) ==
          "Terminal 'N0': the snapshots of a segment are not consecutive; a track with several segments needs increasing 'times'.");
}

TEST_CASE("get_channels_from_rays - the cross-fade is centred on the row of the state change at the dB-mean level")
{
    // The track of the test above: rows 0-5 UMa_LOS, rows 6-11 UMa_NLOS. The ramp has floor(0.5 * min(6, 6) + 0.5) = 3
    // snapshots, centred on row 6 (rows 5, 6, 7 with w = 0.146, 0.5, 0.854); the level in the ramp is
    // P_LOS^(1 - w) P_NLOS^w, P the summed path gain of each segment's channel at the row (oracle: gbsm_channel
    // over all rows with the link gain and K-factor ratio of the segment's first row)
    quadriga_lib::layout L = two_sites(col3(100.0, 20.0, 1.5));
    L.tx = qd_layout_points({"BS1"}, {0}, col3(0.0, 0.0, 25.0));
    L.tx.scenario = {"UMa"};
    for (const auto &kv : small_sets)
        L.tx.scenpar_override[kv.first] = arma::vec{kv.second};
    arma::mat R(3, 12);
    for (arma::uword i = 0; i < 12; ++i)
        R(0, i) = 100.0 + (double)i, R(1, i) = 20.0, R(2, i) = 1.5;
    L.rx = qd_layout_nodes_from({R});
    L.rx.scenario = {"UMa_LOS", "UMa_LOS", "UMa_LOS", "UMa_LOS", "UMa_LOS", "UMa_LOS", "UMa_NLOS", "UMa_NLOS", "UMa_NLOS", "UMa_NLOS", "UMa_NLOS", "UMa_NLOS"};
    L.rx.speed = arma::vec(12, arma::fill::ones);
    quadriga_lib::init_link_states(L);
    const auto &K = L.links;
    REQUIRE(K.n_link() == 2);
    const auto rays = quadriga_lib::generate_rays(L);
    const arma::mat t0 = col3(0.0, 0.0, 25.0), T = arma::repmat(t0, 1, 12), O(3, 1, arma::fill::zeros);
    const quadriga_lib::arrayant<double> xpol = quadriga_lib::generate_antenna<double>("xpol", NAN, 3.5e9);
    std::vector<quadriga_lib::channel<double>> part(2);
    for (arma::uword k = 0; k < 2; ++k)
    {
        arma::vec kf;
        const arma::vec g = gain("38.901", conf(k == 0 ? "UMa_LOS" : "UMa_NLOS"), K.gbsm_seed[k], t0, R.col(k == 0 ? 0 : 6), T, R, 0.0, 0.0,
                                 L.center_freq, 0, "", {}, 25.0, 0, "", true, {}, &kf);
        part[k] = quadriga_lib::gbsm_channel(xpol, xpol, rays[k][0], "rays", 0, g, T, R, O, O, kf);
    }
    const auto C = quadriga_lib::get_channels_from_rays(L, rays, "rays");
    REQUIRE(C.size() == 1);
    REQUIRE(C[0].n_snap() == 12);
    auto pg = [](const quadriga_lib::channel<double> &c, arma::uword s) { return arma::accu(c.path_gain[s]); };
    const double w[3] = {0.5 * (1.0 - std::sin(0.25 * 3.14159265358979323846)), 0.5, 0.5 * (1.0 + std::sin(0.25 * 3.14159265358979323846))};
    for (arma::uword s = 0; s < 12; ++s)
    {
        const double expect = s < 5 ? pg(part[0], s) : (s > 7 ? pg(part[1], s) : std::pow(pg(part[0], s), 1.0 - w[s - 5]) * std::pow(pg(part[1], s), w[s - 5]));
        INFO("row " << s);
        CHECK(std::abs(pg(C[0], s) - expect) <= 1e-9 * expect);
    }
}

TEST_CASE("attach_terminals - a track with segments is attached by its first segment")
{
    // The same layout with the scenario of the first segment on all rows has the same links of segment 0
    quadriga_lib::layout L = segment_layout(), M = L;
    M.rx.scenario = {"", "", "", "", "", "", "", "", ""};
    M.rx.indoor = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    quadriga_lib::init_link_states(L), quadriga_lib::init_link_states(M);
    for (const std::string rule : {"large_scale", "rsrp"})
    {
        arma::mat ga, gb;
        const arma::uvec a = quadriga_lib::attach_terminals(L, qdt_flags({{"rsrp", rule == "rsrp"}}), {}, quadriga_lib::generate_rays(L), nullptr, &ga);
        const arma::uvec b = quadriga_lib::attach_terminals(M, qdt_flags({{"rsrp", rule == "rsrp"}}), {}, quadriga_lib::generate_rays(M), nullptr, &gb);
        CHECK(qd_layout_same_int(a, b));
        CHECK(arma::approx_equal(ga, gb, "absdiff", 1e-9));
    }
}

// One UMa site at (0, 0, 25) with the small random sets; a track of n rows along +x from (x0, 20, 1.5) in steps of
// 'step' m at 'step' m/s (row i at i s), the conf names 'scen' per row, 'indoor' per row (empty: not set)
quadriga_lib::layout track_layout(arma::uword n, double step, const std::vector<std::string> &scen, const std::vector<int> &indoor = {}, double x0 = 100.0)
{
    quadriga_lib::layout L = two_sites(col3(100.0, 20.0, 1.5));
    L.tx = qd_layout_points({"BS1"}, {0}, col3(0.0, 0.0, 25.0));
    L.tx.scenario = {"UMa"};
    for (const auto &kv : small_sets)
        L.tx.scenpar_override[kv.first] = arma::vec{kv.second};
    arma::mat R(3, n);
    for (arma::uword i = 0; i < n; ++i)
        R(0, i) = x0 + step * (double)i, R(1, i) = 20.0, R(2, i) = 1.5;
    L.rx = qd_layout_nodes_from({R});
    L.rx.scenario = scen;
    if (!indoor.empty())
    {
        L.rx.indoor.set_size(n);
        for (arma::uword i = 0; i < n; ++i)
            L.rx.indoor[i] = indoor[i];
    }
    L.rx.speed = arma::vec(n, arma::fill::value(step));
    return L;
}

// n1 rows of conf a, then n2 rows of conf b
std::vector<std::string> two_confs(arma::uword n1, const std::string &a, arma::uword n2, const std::string &b)
{
    std::vector<std::string> s(n1, a);
    s.insert(s.end(), n2, b);
    return s;
}

TEST_CASE("get_channels_from_rays - delays in the ramp are those of the paths' own segments")
{
    // A track away from the site, 20 rows 10 m apart, UMa_LOS then UMa_NLOS: the LOS distance grows by 100 m over the
    // old segment. In "phase" each segment's paths keep their delays relative to its own LOS, in "drift" to the LOS at
    // the snapshot; so in the ramp the old paths have the delays of the old segment alone, no powered path has a
    // negative relative delay, no delay (also of an empty tap slot) is negative, and in "drift" the absolute LOS delay
    // changes by at most the step of the Rx (10 m / c) from snapshot to snapshot
    quadriga_lib::layout L = track_layout(20, 10.0, two_confs(10, "UMa_LOS", 10, "UMa_NLOS"));
    quadriga_lib::init_link_states(L);
    REQUIRE(L.links.n_link() == 2);
    const auto rays = quadriga_lib::generate_rays(L, {}, "scatterers");
    const double c0 = 299792458.0;
    for (const char *mob : {"phase", "drift"})
        for (const char *out : {"taps", "rays"})
        {
            const auto C = quadriga_lib::get_channels_from_rays(L, rays, qdt_flags({{"rays", out == "rays"}, {"phase", mob == "phase"}, {"drift", mob == "drift"}}));
            const auto A = quadriga_lib::get_channels_from_rays(L, {rays[0]}, qdt_flags({{"rays", out == "rays"}, {"phase", mob == "phase"}, {"drift", mob == "drift"}}), arma::uvec{0}); // old segment alone
            REQUIRE(C[0].n_snap() == 20);
            REQUIRE(A[0].n_snap() == 10);
            for (arma::uword s = 0; s < 20; ++s)
            {
                const arma::cube &d = C[0].delay[s];
                CHECK(d.min() >= -1e-12);
                for (arma::uword p = 0; p < d.n_slices; ++p)
                    if (arma::accu(arma::abs(C[0].coeff[s].slice(p))) > 0.0)
                        CHECK(d.slice(p).min() >= -1e-12);
            }
            if (std::string(out) == "rays") // the old NLOS paths of the ramp (5 snapshots) follow LOS and GR in old order
                for (arma::uword s = 5; s < 10; ++s)
                    for (arma::uword p = 1; p < A[0].delay[s].n_slices; ++p)
                        CHECK(std::abs(C[0].delay[s](0, 0, p) - A[0].delay[s](0, 0, p)) <= 1e-15);
        }
    const auto D = quadriga_lib::get_channels_from_rays(L, rays, {"absolute", "rays", "drift"});
    for (arma::uword s = 1; s < 20; ++s)
        CHECK(std::abs(D[0].delay[s](0, 0, 0) - D[0].delay[s - 1](0, 0, 0)) <= 10.0 / c0 + 1e-15);
}

TEST_CASE("get_channels_from_rays - the O2I loss has no step at the first row of an indoor segment")
{
    // 200 rows 0.1 m apart, rows 0-99 outdoor (UMa_LOS), rows 100-199 in a building (UMa_LOS_O2I, indoor 1). The O2I
    // values are drawn at the first row of the track; the loss deviation follows the 10 m field at every other row.
    // Oracle: the link gain of segment 1 alone against path_loss, lsp_generate and o2i_loss with the deviation at each
    // position; and the total path gain changes by less than 3 dB per 0.1 m in the indoor segment (the deviation
    // decorrelates over 10 m: the difference over 0.1 m has a standard deviation of about 0.14 sigma, below 1 dB)
    std::vector<int> io(200, 0);
    std::fill(io.begin() + 100, io.end(), 1);
    quadriga_lib::layout L = track_layout(200, 0.1, two_confs(100, "UMa_LOS", 100, "UMa_LOS_O2I"), io);
    quadriga_lib::init_link_states(L);
    const auto &K = L.links;
    REQUIRE(K.n_link() == 2);
    REQUIRE(K.indoor[1] == 1);
    const auto rays = quadriga_lib::generate_rays(L);
    const auto S = quadriga_lib::get_channels_from_rays(L, {rays[1]}, {}, arma::uvec{1});
    REQUIRE(S[0].n_snap() == 100);
    const arma::mat R = L.rx.pos.cols(100, 199), T = arma::repmat(col3(0.0, 0.0, 25.0), 1, 100);
    const std::string model = K.o2i_model[0] == 0 ? "low" : "high";
    const arma::vec g = gain("38.901", conf("UMa_LOS_O2I"), K.gbsm_seed[1], col3(0.0, 0.0, 25.0), R.col(0), T, R, K.floor_id[1], K.d2d_in[1], L.center_freq, 0,
                             model, K.o2i_rnd.row(0), 25.0, 4711, "UMa", true, {}, nullptr, false, L.rx.pos.col(0));
    CHECK(arma::approx_equal(qd_layout_par<arma::vec>(S[0], "link_gain_dB"), g, "absdiff", 1e-9));
    const auto C = quadriga_lib::get_channels_from_rays(L, rays, "rays");
    for (arma::uword s = 100; s + 1 < 200; ++s)
        CHECK(std::abs(10.0 * std::log10(arma::accu(C[0].path_gain[s]) / arma::accu(C[0].path_gain[s + 1]))) < 3.0);
}

TEST_CASE("get_channels_from_rays - times that skip a short segment join its neighbours")
{
    // 11 rows at 1 s, a one-row middle segment (row 5); snapshots every 2 s hold segments 0 and 2 only
    std::vector<std::string> sc(11, "UMa_LOS");
    sc[5] = "UMa_NLOS";
    quadriga_lib::layout L = track_layout(11, 1.0, sc);
    quadriga_lib::init_link_states(L);
    REQUIRE(L.links.n_link() == 3);
    const auto rays = quadriga_lib::generate_rays(L);
    const arma::vec times = arma::regspace(0.0, 2.0, 10.0);
    std::vector<quadriga_lib::channel<double>> C;
    CHECK_NOTHROW(C = quadriga_lib::get_channels_from_rays(L, rays, "rays", {}, {}, times));
    REQUIRE(C.size() == 1);
    CHECK(C[0].n_snap() == 6);
    const auto A = quadriga_lib::get_channels_from_rays(L, {rays[0]}, "rays", arma::uvec{0}, {}, times); // segment 0 alone: t = 0, 2, 4
    REQUIRE(A[0].n_snap() == 3);
    CHECK(qd_layout_same_data(C[0].coeff[0], A[0].coeff[0], 1e-12));
}

TEST_CASE("generate_rays - with a moving site, segment k pairs its first row with the site at the same time")
{
    // BS1 moves at 2 m/s along azimuth 0.3; the Rx track (12 rows, 1 m at 1 m/s) changes from UMa_LOS to UMa_NLOS at
    // row 6, i.e. at 6 s. Oracle: the GBSM chain (dual mobility) at the Tx position of 6 s and the Rx at row 6; the link
    // gain of segment 1 alone at the times 6 ... 11 s with that drop
    quadriga_lib::layout L = track_layout(12, 1.0, two_confs(6, "UMa_LOS", 6, "UMa_NLOS"));
    L.tx.speed = {2.0};
    L.tx.direction = arma::mat(arma::vec{0.3, 0.0});
    quadriga_lib::init_link_states(L);
    const auto &K = L.links;
    REQUIRE(K.n_link() == 2);
    const auto rays = quadriga_lib::generate_rays(L);
    const arma::mat dir = col3(std::cos(0.3), std::sin(0.3), 0.0);
    for (arma::uword k = 0; k < 2; ++k)
    {
        const double t = 6.0 * (double)k;
        const arma::mat tx = col3(0.0, 0.0, 25.0) + 2.0 * t * dir, rx = L.rx.pos.col(6 * k);
        CHECK(arma::approx_equal(arma::vectorise(rays[k][0].tx_pos), arma::vectorise(tx), "absdiff", 1e-12));
        const auto ref = chain("38.901", conf(k == 0 ? "UMa_LOS" : "UMa_NLOS"), K.gbsm_seed[k], tx, rx, arma::u32_vec{0}, arma::vec{0.0}, {false}, L.center_freq,
                               {}, false, 2.0e9, false, true);
        CHECK(qd_layout_diff_rays(rays[k][0], ref[0][0], 1e-12) == "");
    }
    const arma::vec times = arma::regspace(6.0, 11.0);
    const auto S = quadriga_lib::get_channels_from_rays(L, {rays[1]}, {}, arma::uvec{1}, {}, times);
    REQUIRE(S[0].n_snap() == 6);
    arma::mat T(3, 6);
    for (arma::uword i = 0; i < 6; ++i)
        T.col(i) = col3(0.0, 0.0, 25.0) + 2.0 * times[i] * dir;
    const arma::vec g = gain("38.901", conf("UMa_NLOS"), K.gbsm_seed[1], T.col(0), L.rx.pos.col(6), T, L.rx.pos.cols(6, 11), 0.0, 0.0, L.center_freq, 0, "", {}, 25.0,
                             0, "", true, {}, nullptr, true);
    CHECK(arma::approx_equal(qd_layout_par<arma::vec>(S[0], "link_gain_dB"), g, "absdiff", 1e-9));
}

TEST_CASE("get_channels_layout - shared ray sets fade their clusters in the same order in all bands")
{
    // "quadriga" (one ray set for all frequencies), 3.5 and 28 GHz, a track of 200 rows 0.5 m apart: UMa_NLOS, then
    // UMa_NLOS_O2I (a level gap that depends on the frequency); ramp rows 75-124. "phase": a path keeps its delay, so the
    // paths of the two bands match by delay. For the old paths of both bands, the last ramp row at which they are present
    // has the same order in both bands. "drift" on a shorter track: "taps" and "rays" carry the same coefficient sum per
    // element pair
    auto track = [](arma::uword n, double step)
    {
        quadriga_lib::layout L;
        L.tx = qd_layout_points({"BS1"}, {0}, col3(0.0, 0.0, 25.0));
        L.tx.scenario = {"UMa"};
        arma::mat R(3, n);
        for (arma::uword i = 0; i < n; ++i)
            R(0, i) = 100.0 + step * (double)i, R(1, i) = 20.0, R(2, i) = 1.5;
        L.rx = qd_layout_nodes_from({R});
        L.rx.scenario.assign(n, "UMa_NLOS");
        for (arma::uword i = n / 2; i < n; ++i)
            L.rx.scenario[i] = "UMa_NLOS_O2I";
        L.rx.speed = arma::vec(n, arma::fill::ones);
        L.center_freq = {3.5e9, 28e9};
        L.seed = 4711;
        return L;
    };
    {
        const auto C = quadriga_lib::get_channels_layout(track(200, 0.5), {"rays", "phase"}, {}, {}, 0.5, "quadriga");
        REQUIRE(C.size() == 2);
        std::vector<std::map<double, arma::uword>> last(2); // delay of an old path -> last ramp row at which it is present
        for (arma::uword k = 0; k < 2; ++k)
        {
            REQUIRE(C[k].n_snap() == 200);
            for (arma::uword p = 0; p < C[k].delay[74].n_slices; ++p)
                last[k][C[k].delay[74](0, 0, p)] = 74;
            for (arma::uword s = 75; s < 125; ++s)
                for (arma::uword p = 0; p < C[k].delay[s].n_slices; ++p)
                {
                    auto it = last[k].find(C[k].delay[s](0, 0, p));
                    if (it != last[k].end())
                        it->second = s;
                }
        }
        std::vector<std::pair<arma::uword, arma::uword>> both;
        for (const auto &kv : last[0])
        {
            const auto it = last[1].find(kv.first);
            if (it != last[1].end())
                both.push_back({kv.second, it->second});
        }
        REQUIRE(both.size() > 100);
        arma::uword reversed = 0, faded = 0;
        for (size_t i = 0; i < both.size(); ++i)
        {
            faded += both[i].first > 74 && both[i].first < 124 ? 1 : 0;
            for (size_t j = 0; j < both.size(); ++j)
                reversed += both[i].first < both[j].first && both[i].second > both[j].second ? 1 : 0;
        }
        CHECK(faded > 100);
        CHECK(reversed == 0);
    }
    const quadriga_lib::layout L = track(40, 0.25);
    const auto C = quadriga_lib::get_channels_layout(L, "rays", {}, {}, 0.5, "quadriga");
    const auto Ct = quadriga_lib::get_channels_layout(L, {}, {}, {}, 0.5, "quadriga");
    REQUIRE(Ct.size() == 2);
    for (arma::uword k = 0; k < 2; ++k)
        for (arma::uword s = 0; s < 40; ++s)
        {
            const arma::cx_mat d = arma::sum(Ct[k].coeff[s], 2) - arma::sum(C[k].coeff[s], 2);
            CHECK(arma::abs(d).max() <= 1e-12 * arma::norm(arma::vectorise(C[k].coeff[s])));
        }
}

TEST_CASE("generate_rays - the _LB methods take the rays per cluster from the bandwidth and the BS array")
{
    // TR 38.901 eq. (7.6-8) with M_ZOD = 1 per site, conf and frequency: M = min(max(M_t·M_AOD, NumSubPaths), n_ray_max),
    // M_t = ceil(2·c_DS·B), M_AOD = ceil(2·c_ASD·D_h/lambda) (c_ASD in rad), each at least 1; NumSubPaths = 4 here
    quadriga_lib::layout L = two_sites(four_uts());
    L.center_freq = {3.5e9, 28e9};
    // Sector 1 of site BS1 has a wider array than the other nodes: the site takes the largest size
    const auto bs = quadriga_lib::generate_antenna<double>("3gpp", 10.0, 3.5e9, {}, {2, 16});
    const auto wide = quadriga_lib::generate_antenna<double>("3gpp", 10.0, 3.5e9, {}, {2, 40});
    quadriga_lib::set_antenna(L, bs, {});
    quadriga_lib::set_antenna(L, wide, {}, {1});
    double B = 4e8;
    const double pi = arma::datum::pi;
    const double d_site[2] = {quadriga_lib::calc_aperture(wide)[0], quadriga_lib::calc_aperture(bs)[0]};
    double d_h = d_site[0];
    auto expected = [&](const std::string &conf_name, arma::uword k, arma::uword n_max, arma::uword &N, arma::uword &G)
    {
        spmap sp = conf(conf_name).sp;
        quadriga_lib::scenpar_validate(sp);
        const double f = L.center_freq[k], ds = sp.at("PerClusterDS");
        const double c_ds = ds == 0.0 ? 3.91e-9 : 1e-9 * std::max(sp.at("PerClusterDS_min"), ds + sp.at("PerClusterDS_gamma") *
                                                                                                    std::log10(std::max(f / 1e9, sp.at("PerClusterDS_fc_min"))));
        const double m_t = std::max(1.0, std::ceil(2.0 * c_ds * B));
        const double m_a = std::max(1.0, std::ceil(2.0 * sp.at("PerClusterAS_D") * pi / 180.0 * d_h / (299792458.0 / f)));
        N = (arma::uword)sp.at("NumClusters") - 1, G = sp.at("GR_enabled") > 0.0 ? 1 : 0;
        return (arma::uword)std::min(std::max(m_t * m_a, sp.at("NumSubPaths")), (double)n_max);
    };
    for (arma::uword n_max : {100, 12})
    {
        INFO("n_ray_max " << n_max);
        quadriga_lib::init_link_states(L, "38.901_MF_LB", {}, {2e9, B, (double)n_max});
        CHECK(L.links.bandwidth == B);
        CHECK(L.links.n_ray_max == n_max);
        const auto rays = quadriga_lib::generate_rays(L);
        const quadriga_lib::layout_links &K = L.links;
        REQUIRE(rays.size() == K.n_link());
        arma::uword m_lo = 1000, m_hi = 0;
        for (arma::uword l = 0; l < K.n_link(); ++l)
            for (arma::uword k = 0; k < 2; ++k)
            {
                arma::uword N = 0, G = 0;
                d_h = d_site[K.i_tx[l]];
                const arma::uword M = expected(K.conf_names[K.i_conf[l]], k, n_max, N, G);
                INFO("link " << l << ", frequency " << k << ", M " << M);
                CHECK(rays[l][k].n_ray() == 1 + G + N * M);
                CHECK(rays[l][k].method == "38.901_MF_LB");
                m_lo = std::min(m_lo, M), m_hi = std::max(m_hi, M);
                // Every frequency reads its own "ray" values: the ray delays of a cluster differ
                if (M > 1 && rays[l][k].n_ray() == 1 + G + N * M)
                    CHECK(arma::var(rays[l][k].delay.subvec(1 + G, G + M)) > 0.0);
            }
        CHECK(m_hi > m_lo); // the count depends on the frequency (and the conf)
        CHECK(m_hi > 4);
    }

    // At an integer M_t: c_DS = 11 ns, B = 2 GHz gives M_t = 44 (4·0.5·c_DS·B is 44.00000000000001 in double, which a
    // plain ceil rounds up to 45); c_ASD = 0 gives M_AOD = 1
    for (const char *key : {"PerClusterDS", "PerClusterDS_gamma", "PerClusterAS_D"})
        L.tx.scenpar_override[key] = arma::vec(3, arma::fill::value(std::string(key) == "PerClusterDS" ? 11.0 : 0.0));
    quadriga_lib::init_link_states(L, "38.901_LB", {}, {2e9, 2e9});
    {
        const auto ri = quadriga_lib::generate_rays(L);
        arma::uword N = 0, G = 0;
        expected(L.links.conf_names[L.links.i_conf[0]], 0, 100, N, G);
        CHECK(ri[0][0].n_ray() == 1 + G + N * 44);
    }
    for (const char *key : {"PerClusterDS", "PerClusterDS_gamma", "PerClusterAS_D"})
        L.tx.scenpar_override.erase(key);

    // Validity of the stored settings
    {
        quadriga_lib::layout_links K = L.links;
        K.bandwidth = -1.0;
        CHECK(K.is_valid() == "Member 'bandwidth' must be finite and >= 0.");
        K.bandwidth = 0.0, K.n_ray_max = 0;
        CHECK(K.is_valid() == "Member 'n_ray_max' must be from 1 to 1000.");
    }

    // Without a bandwidth only the array size counts (M_t = 1); the stored settings reach the rays
    quadriga_lib::init_link_states(L, "38.901_LB");
    CHECK(L.links.bandwidth == 0.0);
    CHECK(L.links.n_ray_max == 100);
    const auto r0 = quadriga_lib::generate_rays(L);
    B = 0.0;
    for (arma::uword l = 0; l < L.links.n_link(); ++l)
        for (arma::uword k = 0; k < 2; ++k)
        {
            arma::uword N = 0, G = 0;
            d_h = d_site[L.links.i_tx[l]];
            const arma::uword M = expected(L.links.conf_names[L.links.i_conf[l]], k, 100, N, G);
            INFO("link " << l << ", frequency " << k << ", M " << M);
            CHECK(r0[l][k].n_ray() == 1 + G + N * M);
        }
    CHECK(r0[0][1].method == "38.901_LB");
}

TEST_CASE("init_link_states - a building UT above floor 1000 throws")
{
    // 'floor' -1 takes the floor from z: 1e10 m is far above floor 1000. Outdoors, the height needs no floor
    quadriga_lib::layout L = two_sites(four_uts());
    L.rx.pos(2, 0) = 1.0e10;
    L.rx.indoor = {1, 0, 0, 0};
    CHECK(qd_layout_throws([&] { quadriga_lib::init_link_states(L); }) == "Terminal 'UT1': in a building, its height gives a floor above 1000; set its 'floor'.");
    CHECK(L.links.empty());
    L.rx.indoor = {0, 0, 0, 0};
    quadriga_lib::init_link_states(L);
    // An edited building state of the links of UT1 throws in the later stages
    for (arma::uword l = 0; l < L.links.n_link(); ++l)
        if (L.links.i_rx[l] == 0)
            L.links.indoor[l] = 1;
    CHECK(qd_layout_throws([&] { quadriga_lib::generate_rays(L); }) == "Terminal 'UT1': in a building, its height gives a floor above 1000; set its 'floor'.");
}

// ---- Blockage model A (TR 38.901 clause 7.6.4.1) ----

namespace
{

// Oracle of the blocker regions of a terminal at (x, y) (init_link_states, Notes "Blockage"): per blocker k four SOS
// generators of the preset Exp256 at d_corr = v[6], seeded with "blockage|<k>|<purpose>|<state>" from the master seed:
// azimuth atan2(ay, ax) of two Gaussian fields (with a speed, v t as the position of a second device, not reciprocal),
// spans uniform between min and max, elevation 0, distance v[5]; [5, n_blocker]
arma::mat blk_oracle(long long master, const arma::vec &v, const std::string &state, double x, double y, double t = 0.0)
{
    const double deg = arma::datum::pi / 180.0;
    const arma::mat f10 = quadriga_lib::sos_preset<double>("Exp256");
    const arma::uword n = (arma::uword)v[0];
    const bool moving = v[7] > 0.0;
    auto f = [&](arma::uword k, const std::string &p, bool uniform, bool time)
    {
        arma::mat rot, val;
        const arma::mat ph = quadriga_lib::sos_init<double>(f10.n_rows, 1, qd_layout_oracle_seed(master, "blockage|" + std::to_string(k) + "|" + p + "|" + state), &rot);
        const arma::mat sf = f10 * rot.t() * (10.0 / v[6]);
        quadriga_lib::sos_val<double>(sf, ph, arma::mat{{x, y}}, val, {}, uniform ? quadriga_lib::flag_list{"directed", "uniform"} : quadriga_lib::flag_list{"directed"}, time ? arma::mat(1, 1, arma::fill::value(v[7] * t)) : arma::mat(), 1.0);
        return val(0, 0);
    };
    arma::mat B(5, n);
    for (arma::uword k = 0; k < n; ++k)
    {
        B(0, k) = std::atan2(f(k, "ay", false, moving), f(k, "ax", false, moving)), B(1, k) = 0.0;
        B(2, k) = (v[1] + f(k, "w", true, false) * (v[2] - v[1])) * deg, B(3, k) = (v[3] + f(k, "h", true, false) * (v[4] - v[3])) * deg;
        B(4, k) = v[5];
    }
    return B;
}

const double blk_deg = arma::datum::pi / 180.0;
const arma::vec blk_portrait = {260.0 * blk_deg, -10.0 * blk_deg, 120.0 * blk_deg, 80.0 * blk_deg};
const arma::vec blk_landscape = {40.0 * blk_deg, -20.0 * blk_deg, 160.0 * blk_deg, 75.0 * blk_deg};

// Per path of the "rays" channels of a layout with blockage against the same channels without: the power ratio equals
// the loss of blocker_loss with the oracle regions, the self-blocking region 'self' (none if empty) turned by the heading
// of the terminal, LOS from the geometry; 'src' = use the last-bounce scatterers of the rays as source. Returns the
// number of paths with a loss above 0.1 dB and with 30 dB or more
// The terminal's state: building if any of its links is (floor of that link); its family from the conf of its first link
std::pair<int, int> blk_check(const quadriga_lib::layout &L, const std::vector<std::vector<quadriga_lib::gbsm_rays>> &rays,
                              const std::vector<quadriga_lib::channel<double>> &ch, const std::vector<quadriga_lib::channel<double>> &ch0,
                              const arma::umat &ci, const arma::vec &values, const std::vector<arma::vec> &self, bool src, double time = 0.0)
{
    const quadriga_lib::layout_links &K = L.links;
    int n_loss = 0, n_self = 0;
    REQUIRE(ch.size() == ch0.size());
    for (size_t c = 0; c < ch.size(); ++c)
    {
        const arma::uword nt = ci(0, c), t = ci(1, c), s = L.tx.name[nt] == "BS1" ? 0 : 1, l = link_of(K, s, t);
        REQUIRE(l < K.n_link());
        std::string state = "out", fam;
        for (arma::uword m = 0; m < K.n_link(); ++m)
            if (K.i_rx[m] == t)
            {
                if (fam.empty())
                    fam = K.conf_names[K.i_conf[m]];
                if (state == "out" && (K.indoor[m] == 1 || K.indoor[m] == 3))
                    state = "in" + std::to_string(K.floor_id[m]);
            }
        const arma::vec v = qd_layout::blockage_values(values, fam, state != "out");
        const arma::mat B = blk_oracle(K.seed, v, state, L.rx.pos(0, t), L.rx.pos(1, t), time);
        const quadriga_lib::gbsm_rays &y = rays[l][0];
        const arma::vec T = L.tx.pos.col(nt), R = L.rx.pos.col(t);
        arma::uword i = 0;
        for (arma::uword r = 0; r < y.n_ray(); ++r)
        {
            if (y.path_type[r] == 2 && !(y.power(r, 0) > 0.0))
                continue;
            double az = y.aoa[r], el = y.eoa[r];
            const arma::vec d = T - R;
            if (y.path_type[r] == 0)
                az = std::atan2(d[1], d[0]), el = std::asin(d[2] / arma::norm(d));
            arma::vec sd;
            if (src)
                sd = {y.path_type[r] == 0 ? arma::norm(d) : arma::norm(y.lbs_pos.col(r) - R)};
            const double loss = quadriga_lib::blocker_loss({L.center_freq[0]}, arma::vec{az}, arma::vec{el}, B, self[t], L.rx.orientation(2, t), sd)(0, 0);
            REQUIRE(i < ch[c].coeff[0].n_slices);
            const double p = arma::accu(arma::square(arma::abs(ch[c].coeff[0].slice(i)))), p0 = arma::accu(arma::square(arma::abs(ch0[c].coeff[0].slice(i))));
            if (p0 > 0.0) // the LOS ray of a NLOS link is kept at zero power
                CHECK(std::abs(p / p0 - std::pow(10.0, -0.1 * loss)) <= 1e-9);
            else
                CHECK(p == 0.0);
            n_loss += loss > 0.1, n_self += loss >= 30.0;
            ++i;
        }
        CHECK(i == ch[c].coeff[0].n_slices);
    }
    return {n_loss, n_self};
}
} // namespace

TEST_CASE("init_link_states - blockage model A: stored state and input validation")
{
    quadriga_lib::layout L = two_sites(four_uts());
    quadriga_lib::init_link_states(L, "38.901", quadriga_lib::flag_list{"blockage", "selfblock"});
    REQUIRE(L.links.blockage.n_elem == 8);
    CHECK(L.links.blockage.has_nan());
    CHECK(arma::all(arma::vectorise(arma::conv_to<arma::uvec>::from(L.links.blockage != L.links.blockage)) == 1)); // all NaN: family values
    CHECK(L.links.selfblock);
    quadriga_lib::init_link_states(L, "38.901", "blockage", {}, {}, {2.0, NAN, 20.0});
    CHECK(L.links.blockage[0] == 2.0);
    CHECK(std::isnan(L.links.blockage[1]));
    CHECK(L.links.blockage[2] == 20.0);
    CHECK(std::isnan(L.links.blockage[7]));
    CHECK(!L.links.selfblock);
    quadriga_lib::init_link_states(L);
    CHECK(L.links.blockage.is_empty());
    CHECK(!L.links.selfblock);

    auto thr_flags = [](const arma::vec &b, const quadriga_lib::flag_list &flags)
    {
        quadriga_lib::layout M = two_sites(four_uts());
        return qd_layout_throws([&] { quadriga_lib::init_link_states(M, "38.901", flags, {}, {}, b); });
    };
    auto thr = [&](const arma::vec &b) { return thr_flags(b, quadriga_lib::flag_list{"blockage"}); };
    CHECK(thr_flags({4.0}, quadriga_lib::flag_list{}) == "Input 'blockage' needs the flag 'blockage'.");
    CHECK(thr({4.5}) == "Input 'blockage' is not valid: entry 'n_blocker' must be an integer from 0 to 100.");
    CHECK(thr({101.0}) == "Input 'blockage' is not valid: entry 'n_blocker' must be an integer from 0 to 100.");
    CHECK(thr({4.0, 0.0}) == "Input 'blockage' is not valid: the spans (entries 'width_min' to 'height_max') must be > 0 and < 60 degrees.");
    CHECK(thr({4.0, NAN, NAN, NAN, 60.0}) == "Input 'blockage' is not valid: the spans (entries 'width_min' to 'height_max') must be > 0 and < 60 degrees.");
    CHECK(thr({4.0, 20.0, 10.0}) == "Input 'blockage' is not valid: entry 'width_min' must not exceed 'width_max', and 'height_min' not 'height_max'.");
    CHECK(thr({4.0, 20.0}) == "Terminal 'UT1': Input 'blockage': entry 'width_min' must not exceed 'width_max', and 'height_min' not 'height_max' (with the family values).");
    CHECK(thr({4.0, NAN, NAN, NAN, NAN, 0.0}) == "Input 'blockage' is not valid: entries 'distance' and 'd_corr' must be > 0 and finite.");
    CHECK(thr({4.0, NAN, NAN, NAN, NAN, NAN, INFINITY}) == "Input 'blockage' is not valid: entries 'distance' and 'd_corr' must be > 0 and finite.");
    CHECK(thr({4.0, NAN, NAN, NAN, NAN, NAN, NAN, -1.0}) == "Input 'blockage' is not valid: entry 'speed' must be >= 0 and finite.");
    CHECK(thr(arma::vec(9, arma::fill::value(1.0))) == "Input 'blockage' must have at most 8 entries.");

    quadriga_lib::layout_links K = L.links;
    K.blockage = {1.0, 2.0};
    CHECK(K.is_valid() == "Member 'blockage' must be empty or have 8 entries.");
    K.blockage = arma::vec(8, arma::fill::value(NAN));
    K.blockage[0] = -1.0;
    CHECK(K.is_valid() == "Member 'blockage': entry 'n_blocker' must be an integer from 0 to 100.");
}

TEST_CASE("init_link_states - blockage model A: family values and blocker fields")
{
    // Family values: TR 38.901 Tables 7.6.4.1-2 (InH row also for InF) and 7.6.4.1-4
    const arma::vec none(8, arma::fill::value(NAN));
    CHECK(arma::approx_equal(qd_layout::blockage_values(none, "UMa", false), arma::vec{4, 5, 15, 5, 5, 10, 10, 0}, "absdiff", 0.0));
    CHECK(arma::approx_equal(qd_layout::blockage_values(none, "RMa", true), arma::vec{4, 5, 15, 5, 5, 10, 5, 0}, "absdiff", 0.0));
    CHECK(arma::approx_equal(qd_layout::blockage_values(none, "InH_Open", false), arma::vec{4, 15, 45, 5, 15, 2, 5, 0}, "absdiff", 0.0));
    CHECK(arma::approx_equal(qd_layout::blockage_values(none, "InF_SL", false), arma::vec{4, 15, 45, 5, 15, 2, 5, 0}, "absdiff", 0.0));
    CHECK(arma::approx_equal(qd_layout::blockage_values(arma::vec{2, NAN, 20, NAN, NAN, NAN, 7, 1.5}, "UMi", false), arma::vec{2, 5, 20, 5, 5, 10, 7, 1.5}, "absdiff", 0.0));
    CHECK_THROWS_AS(qd_layout::blockage_values(none, "", false), std::invalid_argument); // a user conf has no family values
    CHECK(arma::approx_equal(qd_layout::blockage_values(arma::vec{NAN, 5, 6, 7, 8, 9, 10, NAN}, "", false), arma::vec{4, 5, 6, 7, 8, 9, 10, 0}, "absdiff", 0.0));

    // The regions equal the oracle, also with moving blockers; time does not matter without a speed
    const arma::vec v = {6, 5, 15, 5, 12, 10, 10, 0}, vm = {6, 5, 15, 5, 12, 10, 10, 1.5};
    const arma::mat xy = {{12.0, -40.0}, {300.0, 7.5}};
    const arma::cube B = qd_layout::blockers_at(99, v, "out", xy, arma::vec{3.0}), Bm = qd_layout::blockers_at(99, vm, "in2", xy, arma::vec{0.0, 8.0});
    for (arma::uword i = 0; i < 2; ++i)
    {
        CHECK(arma::abs(B.slice(i) - blk_oracle(99, v, "out", xy(i, 0), xy(i, 1))).max() < 1e-12);
        CHECK(arma::abs(Bm.slice(i) - blk_oracle(99, vm, "in2", xy(i, 0), xy(i, 1), i == 0 ? 0.0 : 8.0)).max() < 1e-12);
    }
    CHECK(arma::abs(qd_layout::blockers_at(99, vm, "in2", xy, arma::vec{0.0}).slice(0) - qd_layout::blockers_at(99, v, "in2", xy, arma::vec{0.0}).slice(0)).max() < 1e-12);
    CHECK(arma::abs(qd_layout::blockers_at(99, vm, "in2", xy, arma::vec{20.0}).slice(0).row(0) - qd_layout::blockers_at(99, v, "in2", xy, arma::vec{20.0}).slice(0).row(0)).max() > 1e-3);
    CHECK(arma::abs(qd_layout::blockers_at(99, v, "out", xy, {}).slice(0).row(0) - qd_layout::blockers_at(99, v, "in1", xy, {}).slice(0).row(0)).max() > 1e-3);
    CHECK(arma::abs(qd_layout::blockers_at(99, v, "in1", xy, {}).slice(0).row(0) - qd_layout::blockers_at(99, v, "in2", xy, {}).slice(0).row(0)).max() > 1e-3);

    // Statistics over 2500 positions 100 m apart (independent at d_corr 10 m): uniform azimuth without a preferred
    // direction, spans uniform in their range; bounds of about 5 standard deviations of 2500 samples per blocker
    arma::mat P(2500, 2);
    for (arma::uword i = 0; i < 2500; ++i)
        P(i, 0) = 100.0 * double(i % 50), P(i, 1) = 100.0 * double(i / 50);
    const arma::cube S = qd_layout::blockers_at(5, v, "out", P, {});
    for (arma::uword k = 0; k < 6; ++k)
    {
        const arma::vec az = arma::vectorise(S.tube(0, k)), w = arma::vectorise(S.tube(2, k)) / blk_deg, h = arma::vectorise(S.tube(3, k)) / blk_deg;
        CHECK(std::abs(arma::mean(arma::cos(az))) < 0.08);
        CHECK(std::abs(arma::mean(arma::sin(az))) < 0.08);
        for (int q = 0; q < 4; ++q)
        {
            const double lo = -arma::datum::pi + q * arma::datum::pi / 2.0;
            const double share = (double)arma::accu(az >= lo && az < lo + arma::datum::pi / 2.0) / 2500.0;
            CHECK(std::abs(share - 0.25) < 0.05);
        }
        CHECK(w.min() >= 5.0);
        CHECK(w.max() <= 15.0);
        CHECK(std::abs(arma::mean(w) - 10.0) < 0.3);
        CHECK(h.min() >= 5.0);
        CHECK(h.max() <= 12.0);
        CHECK(arma::abs(S.tube(1, k)).max() == 0.0);
        CHECK(arma::abs(arma::vectorise(S.tube(4, k)) - 10.0).max() == 0.0);
    }

    // Spatial consistency: the azimuth phasor stays correlated at 1 m (d_corr / 10) and decorrelates at 50 m
    arma::mat P1 = P, P50 = P;
    P1.col(0) += 1.0, P50.col(0) += 50.0;
    const arma::cube S1 = qd_layout::blockers_at(5, v, "out", P1, {}), S50 = qd_layout::blockers_at(5, v, "out", P50, {});
    const arma::vec a0 = arma::vectorise(S.tube(0, 0)), a1 = arma::vectorise(S1.tube(0, 0)), a50 = arma::vectorise(S50.tube(0, 0));
    CHECK(arma::mean(arma::cos(a1 - a0)) > 0.75);
    CHECK(std::abs(arma::mean(arma::cos(a50 - a0))) < 0.1);
}

TEST_CASE("get_channels_from_rays - blockage model A per ray, the same in the attachment")
{
    quadriga_lib::layout L = two_sites(four_uts());
    L.rx.orientation.row(0).fill(0.3), L.rx.orientation.row(1).fill(0.5); // tilt and bank do not turn the body region
    L.rx.orientation(2, 0) = 1.0, L.rx.orientation(2, 2) = -2.0;
    L.rx.time = arma::vec(4, arma::fill::value(5.0)); // the row time moves the blockers (speed 2 m/s)
    quadriga_lib::layout L0 = L;
    const arma::vec values = {12, 40, 55, 30, 50, 10, NAN, 2.0}; // wide blockers, so that many rays are inside
    quadriga_lib::init_link_states(L0, "38.901");
    quadriga_lib::init_link_states(L, "38.901", quadriga_lib::flag_list{"blockage", "selfblock"}, {}, {}, values);
    auto rays = quadriga_lib::generate_rays(L);
    for (auto &r : rays) // LOS rays arrive from the Tx, whatever the ray data say
        for (arma::uword i = 0; i < r[0].n_ray(); ++i)
            if (r[0].path_type[i] == 0)
                r[0].aoa[i] += 1.0, r[0].eoa[i] -= 0.2;
    arma::umat ci, ci0;
    const auto ch = quadriga_lib::get_channels_from_rays(L, rays, "rays", {}, {}, {}, 0.5, &ci);
    const auto ch0 = quadriga_lib::get_channels_from_rays(L0, rays, "rays", {}, {}, {}, 0.5, &ci0);
    CHECK(arma::all(arma::vectorise(ci == ci0)));
    const std::vector<arma::vec> self(4, blk_landscape); // the generic antenna has no grip: landscape
    const auto [n_loss, n_self] = blk_check(L, rays, ch, ch0, ci, values, self, false, 5.0);
    CHECK(n_loss > 20);
    CHECK(n_self > 5);

    // The "rsrp" attachment sees the same losses: the change of the gain equals the change of the channel power
    arma::mat g, g0;
    quadriga_lib::attach_terminals(L, "rsrp", {}, rays, nullptr, &g);
    quadriga_lib::attach_terminals(L0, "rsrp", {}, rays, nullptr, &g0);
    for (size_t c = 0; c < ch.size(); ++c)
    {
        auto rsrp = [](const quadriga_lib::channel<double> &x)
        {
            const arma::cx_cube &C = x.coeff[0];
            double sum = 0.0;
            for (arma::uword i = 0; i < C.n_slices; ++i)
                for (arma::uword r = 0; r < C.n_rows; ++r)
                    sum += std::norm(C(r, 0, i));
            return sum;
        };
        CHECK(std::abs((g(ci(1, c), ci(0, c)) - g0(ci(1, c), ci(0, c))) - 10.0 * std::log10(rsrp(ch[c]) / rsrp(ch0[c]))) < 1e-9);
    }
    CHECK(arma::accu(g < g0 - 0.01) > 0);

    // Rays with scatterers: the last-bounce scatterer is the source, and blockers beyond it do not block
    L.rx.time.reset(), L0.rx.time.reset();
    quadriga_lib::init_link_states(L0, "38.901");
    const arma::vec far = {12, 40, 55, 30, 50, 40, NAN, 0};
    quadriga_lib::init_link_states(L, "38.901", quadriga_lib::flag_list{"blockage", "selfblock"}, {}, {}, far);
    const auto rs = quadriga_lib::generate_rays(L, {}, "scatterers");
    const auto cs = quadriga_lib::get_channels_from_rays(L, rs, "rays", {}, {}, {}, 0.5, &ci);
    const auto cs0 = quadriga_lib::get_channels_from_rays(L0, rs, "rays", {}, {}, {}, 0.5, &ci0);
    blk_check(L, rs, cs, cs0, ci, far, self, true);

    // SMa residential buildings (indoor 3) and a terminal whose sites have different families (InH first: the InH values;
    // the building state of the UMa link holds for the InH link as well)
    for (int run = 0; run < 2; ++run)
    {
        quadriga_lib::layout M = two_sites(four_uts(), run == 0 ? "SMa" : "UMa");
        if (run == 0)
            M.rx.indoor = arma::s32_vec(4, arma::fill::value(3));
        else
            M.tx.scenario = {"InH_Open", "InH_Open", "UMa"};
        quadriga_lib::layout M0 = M;
        quadriga_lib::init_link_states(M0, "38.901");
        quadriga_lib::init_link_states(M, "38.901", "blockage", {}, {}, {12.0});
        const auto ry = quadriga_lib::generate_rays(M);
        const auto cm = quadriga_lib::get_channels_from_rays(M, ry, "rays", {}, {}, {}, 0.5, &ci);
        const auto cm0 = quadriga_lib::get_channels_from_rays(M0, ry, "rays", {}, {}, {}, 0.5);
        const auto [nl, ns] = blk_check(M, ry, cm, cm0, ci, {12.0}, std::vector<arma::vec>(4), false);
        CHECK(nl > 0);
        CHECK(ns == 0);
    }
}

TEST_CASE("get_channels_from_rays - the grip sets the self-blocking mode")
{
    // share: all terminals with one grip; one hand and head with one hand: portrait; dual hand and no grip: landscape
    const std::vector<std::pair<arma::vec, arma::vec>> cases = {{{0, 1, 0, 0}, blk_portrait}, {{0, 0, 1, 0}, blk_landscape},
                                                                 {{0, 0, 0, 1}, blk_portrait}, {{1, 0, 0, 0}, blk_landscape}};
    for (const auto &[share, region] : cases)
    {
        INFO("share " << share.t());
        quadriga_lib::layout L = two_sites(four_uts());
        L.rx.orientation(2, 1) = 2.5;
        quadriga_lib::set_grip(L, {{"locations", {1.0, 7.0}}}, {}, share);
        quadriga_lib::layout L0 = L;
        quadriga_lib::init_link_states(L0, "38.901");
        quadriga_lib::init_link_states(L, "38.901", "selfblock");
        const auto rays = quadriga_lib::generate_rays(L);
        arma::umat ci;
        const auto ch = quadriga_lib::get_channels_from_rays(L, rays, "rays", {}, {}, {}, 0.5, &ci);
        const auto ch0 = quadriga_lib::get_channels_from_rays(L0, rays, "rays", {}, {}, {}, 0.5);
        const auto [n_loss, n_self] = blk_check(L, rays, ch, ch0, ci, arma::vec{0, 5, 15, 5, 5, 10, NAN, 0}, std::vector<arma::vec>(4, region), false);
        CHECK(n_self > 5);
        CHECK(n_loss == n_self);
    }
}
