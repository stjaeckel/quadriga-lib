// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Stochastic channel chain on small fuzzed inputs: conf_file_read of a shipped 3GPP conf file (cached), fuzzed changes
// of scenario keys, scenpar_validate, gbsm_init / gbsm_draw for the "lsf", "cluster" and "ray" sets, path_loss,
// lsp_generate, los_probability, o2i_loss, ssf_clusters, ssf_rays, ssf_scatterers, ssf_paths, gbsm_channel
// screen_loss and blocker_loss with fuzzed positions, frequencies, counts and options. In a valid mode (3 inputs of 4) all sizes
// match and names, values and frequencies are valid; otherwise sizes, names and values are mangled.

#include "fuzz_target.hpp"
#include <map>
#include <unordered_map>
#include "../../catch2_tests/qd_test_flags.hpp"

typedef std::unordered_map<std::string, double> spmap;
typedef std::unordered_map<std::string, std::vector<double>> plmap;

// Seed inputs: short printable texts of different lengths and byte patterns; the call chain consumes several hundred
// bytes before it reaches ssf_rays and ssf_paths, and an empty corpus reaches them only slowly
void fuzz_seeds(const fz::seeds &s)
{
    const std::string patterns[] = {"abcdefghijklmnopqrstuvwxyz", "0123456789ABCDEF", "Qd~ !Zm3#w(Ke8", "zyxwvutsrq"};
    for (int k = 0; k < 6; ++k)
    {
        const std::string &p = patterns[k % 4];
        std::string t;
        while (t.size() < size_t(400 + 120 * k))
            t += p;
        s.text("text_" + std::to_string(k), t);
    }
}

static const char *confs[] = {"UMi_LOS", "UMi_NLOS", "UMa_LOS", "UMa_NLOS_O2I", "RMa_LOS", "RMa_NLOS", "SMa_LOS",
                              "SMa_NLOS_O2I", "InF_LOS", "InF_NLOS_DH", "InH_LOS", "InH_NLOS", "UMi_LOS_O2I"};
static const int n_confs = sizeof(confs) / sizeof(confs[0]);

struct conf_t
{
    spmap sp;
    std::string pl_model;
    plmap plpar;
    std::vector<std::string> keys;
};

// Scenario parameters of conf file i, read once per process
static const conf_t &conf(int i)
{
    static std::map<int, conf_t> cache;
    auto it = cache.find(i);
    if (it != cache.end())
        return it->second;
    conf_t c;
    c.sp = quadriga_lib::conf_file_read(std::string(QD_SOURCE_DIR) + "/data/config/3GPP_38.901_v19_" + confs[i] + ".conf", {}, {},
                                        &c.pl_model, &c.plpar, nullptr, nullptr, &c.keys);
    return cache.emplace(i, c).first->second;
}

static bool g_ok = false; // valid mode: no mismatched sizes, special values or unknown names

// A coordinate in [-scale, scale]; outside valid mode sometimes a small integer or a fuzzed value
static double coord(fz::input &in, double scale)
{
    if (g_ok)
        return in.ConsumeFloatingPointInRange<double>(-scale, scale);
    switch (in.ConsumeIntegralInRange<int>(0, 5))
    {
    case 0:
        return in.value<double>();
    case 1:
        return double(in.ConsumeIntegralInRange<int>(-3, 3));
    default:
        return in.ConsumeFloatingPointInRange<double>(-scale, scale);
    }
}

// Positions [3, n] with heights mostly positive
static arma::mat positions(fz::input &in, arma::uword n, double h)
{
    arma::mat p(3, n);
    for (arma::uword i = 0; i < n; ++i)
    {
        p(0, i) = coord(in, 300.0), p(1, i) = coord(in, 300.0);
        p(2, i) = in.ConsumeIntegralInRange<int>(0, 3) == 0 ? coord(in, 50.0) : h;
    }
    return p;
}

// A size: n in valid mode, else mostly n, sometimes 0, n - 1 or n + 1
static arma::uword near(fz::input &in, arma::uword n)
{
    if (g_ok)
        return n;
    switch (in.ConsumeIntegralInRange<int>(0, 11))
    {
    case 0:
        return 0;
    case 1:
        return n == 0 ? 0 : n - 1;
    case 2:
        return n + 1;
    default:
        return n;
    }
}

// n frequencies, mostly typical ones, sorted and unique in most inputs
static arma::vec freqs(fz::input &in, arma::uword n)
{
    static const double typ[] = {0.5e9, 2e9, 3.5e9, 6e9, 28e9, 60e9, 100e9};
    arma::vec f(n);
    for (auto &v : f)
        v = (!g_ok && in.ConsumeIntegralInRange<int>(0, 5) == 0) ? in.value<double>() : typ[in.ConsumeIntegralInRange<int>(0, 6)];
    if ((g_ok || in.ConsumeIntegralInRange<int>(0, 3) != 0) && !f.has_nan())
        f = arma::sort(arma::unique(f));
    return f;
}

static std::string pick(fz::input &in, const std::vector<std::string> &list)
{
    // The last entry is an invalid name, not used in valid mode
    return list[in.ConsumeIntegralInRange<size_t>(0, list.size() - (g_ok ? 2 : 1))];
}

// Sometimes one element replaced by a fuzzed value (not in valid mode)
static void mangle(fz::input &in, arma::mat &x)
{
    if (!g_ok && x.n_elem != 0 && in.ConsumeIntegralInRange<int>(0, 7) == 0)
        x(in.ConsumeIntegralInRange<arma::uword>(0, x.n_elem - 1)) = in.value<double>();
}
static void mangle(fz::input &in, arma::cube &x)
{
    if (!g_ok && x.n_elem != 0 && in.ConsumeIntegralInRange<int>(0, 7) == 0)
        x(in.ConsumeIntegralInRange<arma::uword>(0, x.n_elem - 1)) = in.value<double>();
}

void fuzz_one(const uint8_t *data, size_t size)
{
    fz::input in(data, size);
    g_ok = in.ConsumeIntegralInRange<int>(0, 3) != 0;
    const conf_t *cp = nullptr;
    const int ic = in.ConsumeIntegralInRange<int>(0, n_confs - 1);
    fz::clean([&] { cp = &conf(ic); });
    if (!cp)
        return;
    spmap sp = cp->sp;

    // Fewer clusters and rays in most inputs (the "ray" set has NumClusters * NumSubPaths generators)
    if (in.ConsumeIntegralInRange<int>(0, 3) != 0)
    {
        sp["NumClusters"] = double(in.ConsumeIntegralInRange<int>(2, 6));
        sp["NumSubPaths"] = double(in.ConsumeIntegralInRange<int>(1, 4));
        if (sp.count("NumClusters_min"))
            sp["NumClusters_min"] = std::min(sp["NumClusters_min"], sp["NumClusters"]);
    }

    // Changes of scenario keys: counts small, other values moderate or special
    const arma::uword n_change = (!g_ok && in.ConsumeIntegralInRange<int>(0, 3) == 0) ? in.size(4) : 0;
    for (arma::uword i = 0; i < n_change && !cp->keys.empty(); ++i)
    {
        const std::string &k = pick(in, cp->keys);
        if (k == "NumClusters" || k == "NumSubPaths")
            sp[k] = in.ConsumeBool() ? double(in.ConsumeIntegralInRange<int>(-1, 30)) : in.value<double>();
        else
            sp[k] = in.value<double>();
    }
    if (!g_ok && in.ConsumeIntegralInRange<int>(0, 15) == 0)
        sp.erase(pick(in, cp->keys));
    if (in.ConsumeBool())
        fz::clean([&] { spmap s2 = sp; quadriga_lib::scenpar_validate(s2); });

    // Geometry
    const arma::uword n_link = in.size(4);
    const bool multi_tx = in.ConsumeIntegralInRange<int>(0, 3) == 0 && !(g_ok && n_link == 0);
    arma::mat tx = positions(in, multi_tx ? near(in, n_link) : 1, 25.0);
    if (!g_ok && !multi_tx && in.ConsumeIntegralInRange<int>(0, 5) == 0)
        tx = tx.t();
    arma::mat rx = positions(in, n_link, 1.5);
    if (!g_ok && in.ConsumeIntegralInRange<int>(0, 15) == 0 && n_link != 0)
        rx = arma::mat(positions(in, n_link, 1.5).t());
    const std::vector<std::string> methods = {"38.901", "38.901_MF", "38.901_LB", "38.901_MF_LB", "quadriga", "x"};
    const std::string method = pick(in, methods);
    const bool qd = method == "quadriga", mf = method.find("MF") != std::string::npos;
    const arma::vec fc = freqs(in, g_ok ? (mf || qd ? 1 + in.size(2) : 1) : (in.ConsumeIntegralInRange<int>(0, 7) == 0 ? in.size(4) : 1 + in.size(2)));
    const arma::sword seed = in.ConsumeIntegralInRange<int>(0, 7) == 0 ? -1 : in.ConsumeIntegralInRange<int>(0, 1000);
    const std::vector<std::string> presets = {"Comb256", "Exp256", "x"};
    const std::string preset = pick(in, presets);
    const bool dual = in.ConsumeIntegralInRange<int>(0, 5) == 0, horizontal = in.ConsumeIntegralInRange<int>(0, 5) != 0;
    arma::u32_vec floor_id;
    if (in.ConsumeIntegralInRange<int>(0, 3) == 0 && !(g_ok && !horizontal))
    {
        floor_id.set_size(near(in, n_link));
        for (auto &v : floor_id)
            v = in.ConsumeIntegralInRange<unsigned>(0, 5);
    }

    // Large-scale set
    arma::cube ph;
    arma::mat rot, rnd_l;
    const bool use_rot = in.ConsumeBool(), debias = in.ConsumeBool();
    fz::clean([&] { ph = quadriga_lib::gbsm_init(sp, "lsf", qdt_flags({{"dual", dual}, {"3d", !(horizontal)}}), -1, seed, preset, (debias) ? arma::mat(in.ConsumeBool() ? tx : arma::mat()) : arma::mat(), (debias) ? arma::mat(in.ConsumeBool() ? rx : arma::mat()) : arma::mat(),
                                                 use_rot ? &rot : nullptr); });
    fz::clean([&] { rnd_l = quadriga_lib::gbsm_draw(sp, "lsf", ph, tx, rx, qdt_flags({{"dual", dual}, {"3d", !(horizontal)}}), -1, rot, preset, floor_id); });
    mangle(in, rnd_l);

    // Path loss
    arma::mat pl, sf;
    {
        arma::vec d2d_in, rnd_he;
        if (in.ConsumeIntegralInRange<int>(0, 3) == 0)
        {
            d2d_in.set_size(near(in, n_link));
            for (auto &v : d2d_in)
                v = (g_ok || in.ConsumeBool()) ? double(in.ConsumeIntegralInRange<int>(0, 25)) : in.value<double>();
        }
        if (in.ConsumeBool() && rnd_l.n_cols > 10 && rnd_l.n_rows > 0)
            rnd_he = rnd_l.col(10);
        else if (!g_ok && in.ConsumeIntegralInRange<int>(0, 3) == 0)
            rnd_he = in.col<double>(near(in, n_link));
        std::string plm = cp->pl_model;
        plmap plp = cp->plpar;
        if (!g_ok && in.ConsumeIntegralInRange<int>(0, 3) == 0)
        {
            const std::vector<std::string> models = {"logdist", "logdist_simple", "constant", "winner_los", "winner_nlos",
                                                     "winner_pathloss", "dual_slope", "tripple_slope", "nlos", "satellite", "", "x"};
            plm = pick(in, models);
        }
        if (!g_ok && !plp.empty() && in.ConsumeIntegralInRange<int>(0, 3) == 0)
        {
            auto it = plp.begin();
            std::advance(it, in.ConsumeIntegralInRange<size_t>(0, plp.size() - 1));
            if (in.ConsumeIntegralInRange<int>(0, 3) == 0)
                it->second.resize(in.size(6), 1.0);
            for (auto &v : it->second)
                if (in.ConsumeBool())
                    v = in.value<double>();
        }
        fz::clean([&] { pl = quadriga_lib::path_loss(plm, plp, sp, fc, tx, rx, &sf, d2d_in, rnd_he); });
    }

    // LSPs
    arma::cube lsp, lsp_mu, lsp_sigma;
    arma::vec toa;
    arma::cx_mat gr_eps;
    arma::mat eod_off;
    const bool chol = in.ConsumeIntegralInRange<int>(0, 5) != 0, clip = in.ConsumeIntegralInRange<int>(0, 5) != 0;
    const int lmask = in.ConsumeIntegralInRange<int>(0, 31);
    fz::clean([&] { lsp = quadriga_lib::lsp_generate(sp, fc, tx, rx, rnd_l, in.ConsumeBool() ? sf : arma::mat(), qdt_flags({{"sqrtm", !chol}, {"noclip", !clip}}),
                                               (g_ok || (lmask & 1)) ? &toa : nullptr, (lmask & 2) ? &gr_eps : nullptr,
                                               (lmask & 4) ? &eod_off : nullptr, &lsp_mu, &lsp_sigma); });
    mangle(in, lsp);

    // LOS probability
    {
        const std::vector<std::string> models = {"RMa", "UMi", "UMa", "InH_Mixed", "InH_Open",
                                                 "InF_SL", "InF_DL", "InF_SH", "InF_DH", "InF_HH",
                                                 "SMa", "38.811_DenseUrban", "38.811_Urban", "38.811_Suburban", "38.811_Rural",
                                                 "QuaDRiGa_Industrial", "LOS", "NLOS", "x"};
        const std::string m = pick(in, models);
        arma::vec d2d(n_link);
        for (auto &v : d2d)
            v = (g_ok || in.ConsumeBool()) ? in.ConsumeFloatingPointInRange<double>(0.0, 5000.0) : in.value<double>();
        arma::vec hbs = in.ConsumeBool() ? arma::vec{in.ConsumeBool() ? 25.0 : in.value<double>()} : arma::vec(near(in, n_link), arma::fill::value(10.0));
        arma::vec hut = in.ConsumeBool() ? arma::vec{in.ConsumeBool() ? 1.5 : in.value<double>()} : arma::vec(near(in, n_link), arma::fill::value(1.5));
        if (!g_ok && hut.n_elem && in.ConsumeBool())
            hut(0) = in.value<double>();
        const double dc = (g_ok || in.ConsumeBool()) ? NAN : in.value<double>(), rc = (g_ok || in.ConsumeBool()) ? NAN : in.value<double>(),
                     hc = (g_ok || in.ConsumeBool()) ? NAN : in.value<double>();
        arma::vec rnd_g;
        arma::vec f2;
        arma::mat soft;
        const bool use_soft = in.ConsumeBool();
        if (use_soft)
            rnd_g = in.col<double>(near(in, n_link)), f2 = fc;
        fz::clean([&] { quadriga_lib::los_probability(m, hbs, hut, d2d, {dc, rc, hc}, rnd_g, f2, use_soft && in.ConsumeBool() ? &soft : nullptr); });
    }

    // O2I loss
    {
        const std::vector<std::string> models = {"low", "high", "low_A", "36.873", "car", "car_metal", "x"};
        const arma::uword n_ut = in.size(4), n_m = in.size(3);
        arma::mat rnd(n_ut, near(in, 4));
        for (auto &v : rnd)
            v = (g_ok || in.ConsumeBool()) ? in.ConsumeFloatingPointInRange<double>(0.0, 1.0) : in.value<double>();
        std::vector<std::string> ms(n_m);
        for (auto &s : ms)
            s = pick(in, models);
        arma::vec w(near(in, n_m), arma::fill::value(n_m ? 1.0 / double(n_m) : 1.0));
        if (!g_ok && w.n_elem && in.ConsumeIntegralInRange<int>(0, 3) == 0)
            w(0) = in.value<double>();
        const double dmax = (g_ok || in.ConsumeBool()) ? 25.0 : in.value<double>();
        arma::vec d2d_in;
        arma::uvec ind;
        fz::clean([&] { quadriga_lib::o2i_loss(fc, rnd, ms, w, dmax, &d2d_in, &ind); });
    }

    // Clusters
    arma::mat rnd_c;
    arma::cube rnd_cf;
    fz::clean([&] { ph = quadriga_lib::gbsm_init(sp, "cluster", {}, -1, seed, preset);
                    rnd_c = quadriga_lib::gbsm_draw(sp, "cluster", ph, tx, rx, qdt_flags({{"dual", dual}, {"3d", !(horizontal)}}), -1, {}, preset, floor_id); });
    mangle(in, rnd_c);
    if (!qd || in.ConsumeIntegralInRange<int>(0, 7) == 0)
    {
        const arma::uword nf = near(in, fc.n_elem);
        for (arma::uword k = 0; k < nf; ++k)
            fz::clean([&] {
                ph = quadriga_lib::gbsm_init(sp, ((arma::sword)k < 0 ? "cluster" : "clsf"), {}, (arma::sword)k, seed, preset);
                arma::mat x = quadriga_lib::gbsm_draw(sp, ((arma::sword)k < 0 ? "cluster" : "clsf"), ph, tx, rx, qdt_flags({{"dual", dual}, {"3d", !(horizontal)}}), (arma::sword)k, {}, preset, floor_id);
                if (k == 0)
                    rnd_cf.set_size(x.n_rows, x.n_cols, nf);
                if (x.n_rows == rnd_cf.n_rows && x.n_cols == rnd_cf.n_cols)
                    rnd_cf.slice(k) = x;
            });
        mangle(in, rnd_cf);
    }
    arma::cube lsp_anchor;
    if (mf || in.ConsumeIntegralInRange<int>(0, 7) == 0)
    {
        if (in.ConsumeBool() && lsp.n_cols > 0)
            lsp_anchor = lsp.cols(0, 0);
        else
            fz::clean([&] { lsp_anchor = quadriga_lib::lsp_generate(sp, arma::vec{2e9}, tx, rx, rnd_l); });
    }
    std::vector<bool> o2i;
    if (in.ConsumeIntegralInRange<int>(0, 3) == 0)
    {
        o2i.resize(near(in, n_link));
        for (size_t i = 0; i < o2i.size(); ++i)
            o2i[i] = in.ConsumeBool();
    }
    arma::u32_vec n_cluster;
    if (in.ConsumeIntegralInRange<int>(0, 3) == 0)
    {
        n_cluster.set_size(near(in, n_link));
        for (auto &v : n_cluster)
            v = g_ok ? in.ConsumeIntegralInRange<unsigned>(1, (unsigned)std::max(1.0, std::min(15.0, sp["NumClusters"] - 1.0))) : in.ConsumeIntegralInRange<unsigned>(0, 25);
    }
    arma::cube delay, power, aod, eod, aoa, eoa;
    arma::u32_vec n_active;
    fz::clean([&] { quadriga_lib::ssf_clusters(sp, tx, rx, lsp, rnd_c, delay, power, aod, eod, aoa, eoa, method, rnd_cf,
                                               lsp_anchor, in.ConsumeBool() ? eod_off : arma::mat(), toa, gr_eps, o2i,
                                               n_cluster, in.ConsumeBool() ? &n_active : nullptr); });
    mangle(in, delay);
    mangle(in, power);

    // Rays
    const arma::uword i_freq = qd ? 0 : near(in, in.size(fc.n_elem == 0 ? 0 : fc.n_elem - 1));
    arma::cube rnd_r;
    const bool all_slices = !qd && in.ConsumeBool();
    if (all_slices)
    {
        for (arma::uword k = 0; k < fc.n_elem; ++k)
            fz::clean([&] {
                ph = quadriga_lib::gbsm_init(sp, "ray", {}, (arma::sword)k, seed, preset);
                arma::mat x = quadriga_lib::gbsm_draw(sp, "ray", ph, tx, rx, qdt_flags({{"dual", dual}, {"3d", !(horizontal)}}), (arma::sword)k, {}, preset, floor_id, fc);
                if (k == 0)
                    rnd_r.set_size(x.n_rows, x.n_cols, fc.n_elem);
                if (x.n_rows == rnd_r.n_rows && x.n_cols == rnd_r.n_cols)
                    rnd_r.slice(k) = x;
            });
    }
    else
        fz::clean([&] {
            const arma::sword sid = qd ? -1 : (arma::sword)i_freq;
            ph = quadriga_lib::gbsm_init(sp, "ray", {}, sid, seed, preset);
            arma::mat x = quadriga_lib::gbsm_draw(sp, "ray", ph, tx, rx, qdt_flags({{"dual", dual}, {"3d", !(horizontal)}}), sid, {}, preset, floor_id, fc);
            rnd_r = arma::cube(x.memptr(), x.n_rows, x.n_cols, 1);
        });
    mangle(in, rnd_r);
    std::vector<quadriga_lib::gbsm_rays> rays;
    const bool polvar = in.ConsumeBool() && !(g_ok && qd), rphase = in.ConsumeIntegralInRange<int>(0, 3) != 0;
    fz::clean([&] { rays = quadriga_lib::ssf_rays(sp, tx, rx, fc, lsp, lsp_mu, lsp_sigma, delay, power, aod, eod, aoa,
                                                  eoa, rnd_r, qdt_flags({{"nophase", !rphase}, {"polvar", polvar}}),
                                                  method, i_freq, gr_eps); });

    // Paths and channels of the first links
    const arma::uword n_use = std::min<arma::uword>(rays.size(), 2);
    for (arma::uword l = 0; l < n_use; ++l)
    {
        quadriga_lib::gbsm_rays &r = rays[l];
        const bool scat = in.ConsumeBool();
        if (scat)
            fz::clean([&] { quadriga_lib::ssf_scatterers(r, (g_ok || in.ConsumeBool()) ? 2.0 : in.value<double>()); });
        const std::vector<std::string> mobs = {"", "phase", "drift", "x"}; // "": mobility by the method
        const std::string mob = pick(in, mobs);
        const arma::uword nf = r.n_freq();
        arma::vec lg = g_ok ? arma::vec(nf).transform([&](double) { return coord(in, 150.0); }) : in.col<double>(near(in, nf)), kf;
        if (in.ConsumeIntegralInRange<int>(0, 3) == 0)
            kf = g_ok ? arma::vec(nf).transform([&](double) { return in.ConsumeFloatingPointInRange<double>(0.0, 3.0); }) : in.col<double>(near(in, nf));
        arma::mat tpos, rpos;
        if (in.ConsumeIntegralInRange<int>(0, 3) == 0)
            tpos = r.tx_pos + positions(in, 1, 0.0) * 0.01;
        if (in.ConsumeIntegralInRange<int>(0, 3) == 0)
            rpos = r.rx_pos + positions(in, 1, 0.0) * 0.01;
        arma::mat pg, fbs, lbs;
        arma::vec plen, a1, a2, a3, a4;
        arma::cube pm;
        arma::u32_vec pt;
        arma::uvec ri;
        const bool oxy = in.ConsumeBool();
        std::vector<std::string> fl;
        if (!mob.empty())
            fl.push_back(mob);
        if (oxy)
            fl.push_back("oxygen");
        fz::clean([&] { quadriga_lib::ssf_paths(r, pg, plen, pm, fl, lg, tpos, rpos, kf, &a1, &a2, &a3, &a4, &fbs, &lbs,
                                                &pt, &ri); });

        if (in.ConsumeIntegralInRange<int>(0, 2) == 0)
        {
            const std::vector<std::string> types = {"omni", "xpol", "dipole"};
            quadriga_lib::arrayant<double> ta, ra;
            fz::clean([&] { ta = quadriga_lib::generate_antenna<double>(pick(in, types), 30.0);
                            ra = quadriga_lib::generate_antenna<double>(pick(in, types), 30.0); });
            const arma::uword n_snap = in.size(3);
            arma::vec lg2 = g_ok ? arma::vec(n_snap ? n_snap : 1).transform([&](double) { return coord(in, 150.0); }) : in.col<double>(n_snap ? n_snap : 1);
            arma::mat tp, rp, to, ro, rl;
            if (in.ConsumeBool())
                rp = arma::repmat(r.rx_pos, 1, std::max<arma::uword>(n_snap, 1)) + positions(in, std::max<arma::uword>(n_snap, 1), 0.0) * 0.01;
            if (in.ConsumeBool())
                ro = g_ok ? arma::mat(3, std::max<arma::uword>(n_snap, 1)).transform([&](double) { return coord(in, 3.0); }) : in.mat<double>(3, near(in, std::max<arma::uword>(n_snap, 1)));
            if (in.ConsumeIntegralInRange<int>(0, 3) == 0)
                rl = g_ok ? arma::mat(r.n_ray(), 1).transform([&](double) { return in.ConsumeFloatingPointInRange<double>(0.0, 30.0); }) : in.mat<double>(near(in, r.n_ray()), 1);
            const std::vector<std::string> outs = {"taps", "rays", "x"};
            const std::string outp = pick(in, outs);
            const bool absd = in.ConsumeBool();
            fz::clean([&] { quadriga_lib::gbsm_channel(ta, ra, r, qdt_flags({{"oxygen", oxy}, {"absolute", absd}, {"rays", outp == "rays"}, {"phase", mob == "phase"}, {"drift", mob == "drift"}}), near(in, 0), lg2, tp, rp, to, ro, arma::vec(), rl); });
        }
    }

    // Screen loss
    {
        const arma::uword n_ray = in.size(6), n_scr = in.size(3);
        arma::vec aoa_s = g_ok ? arma::vec(n_ray).transform([&](double) { return coord(in, 3.0); }) : in.col<double>(n_ray);
        arma::vec eoa_s = g_ok ? arma::vec(n_ray).transform([&](double) { return coord(in, 1.5); }) : in.col<double>(near(in, n_ray));
        arma::mat sp_pos = positions(in, n_scr, 1.0), sp_size(2, near(in, n_scr));
        for (auto &v : sp_size)
            v = (g_ok || in.ConsumeBool()) ? in.ConsumeFloatingPointInRange<double>(0.1, 3.0) : in.value<double>();
        arma::u32_vec ptype;
        if (in.ConsumeBool())
        {
            ptype.set_size(near(in, n_ray));
            for (auto &v : ptype)
                v = in.ConsumeIntegralInRange<unsigned>(0, g_ok ? 2 : 3);
        }
        arma::mat lbs;
        if (in.ConsumeBool())
            lbs = positions(in, near(in, n_ray), 5.0);
        arma::vec f2 = freqs(in, in.size(3));
        arma::mat t1 = positions(in, 1, 25.0), r1 = positions(in, 1, 1.5);
        fz::clean([&] { quadriga_lib::screen_loss(f2, t1, r1, aoa_s, eoa_s, sp_pos, sp_size, ptype, lbs); });

        // Blocker loss (model A): regions [5, n] with spans up to and beyond 60 degrees, optional self region and
        // source distances
        const arma::uword n_blk = in.size(4);
        arma::mat blk(near(in, 5), n_blk);
        for (arma::uword b = 0; b < blk.n_cols; ++b)
            for (arma::uword k = 0; k < blk.n_rows; ++k)
                blk(k, b) = (g_ok || in.ConsumeBool()) ? (k < 2 ? coord(in, 3.0) : k < 4 ? in.ConsumeFloatingPointInRange<double>(0.01, 1.2) : in.ConsumeFloatingPointInRange<double>(0.1, 20.0))
                                                     : in.value<double>();
        arma::vec self, src;
        if (in.ConsumeBool())
            self = {coord(in, 3.0), coord(in, 1.5), in.ConsumeFloatingPointInRange<double>(0.1, 6.3), in.ConsumeFloatingPointInRange<double>(0.1, 3.2)};
        if (in.ConsumeBool())
        {
            src.set_size(near(in, n_ray));
            for (auto &v : src)
                v = g_ok ? in.ConsumeFloatingPointInRange<double>(0.01, 100.0) : in.value<double>();
        }
        const double heading = g_ok ? coord(in, 3.0) : in.value<double>();
        fz::clean([&] { quadriga_lib::blocker_loss(f2, aoa_s, eoa_s, blk, self, heading, src); });
    }
}
