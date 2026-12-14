// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Layouts and the 3GPP channel generators with small sizes: generate_layout (all presets, few UTs, fuzzed tuples,
// options and site positions), drop_terminals, generate_track, set_orientation, sample_track, set_grip and layout::is_valid;
// get_channels_tr38901 (one site, a few UTs, at most 3 snapshots, few frequencies), get_channels_cdl and
// get_channels_tdl (with spatial_correlation or a fuzzed correlation matrix)

#include "fuzz_target.hpp"
#include <cmath>
#include <unordered_map>
#include "../../catch2_tests/qd_test_flags.hpp"

typedef std::unordered_map<std::string, double> optmap;

void fuzz_seeds(const fz::seeds &) {}

// A bounded number: mostly in [lo, hi], sometimes a special value (no huge magnitudes: sizes follow from them)
static double num(fz::input &in, double lo, double hi)
{
    static const double special[] = {NAN, 0.0, -1.0, INFINITY, -0.0, -INFINITY, 1e-9};
    if (in.ConsumeIntegralInRange<int>(0, 9) == 0)
        return special[in.ConsumeIntegralInRange<int>(0, 6)];
    return in.ConsumeFloatingPointInRange<double>(lo, hi);
}

static std::string pick(fz::input &in, const std::vector<std::string> &list)
{
    return list[in.ConsumeIntegralInRange<size_t>(0, list.size() - 1)];
}

// A tuple of n entries (0 to max) from per-entry ranges; NaN entries take the default
static arma::vec tuple(fz::input &in, const std::vector<std::pair<double, double>> &range)
{
    if (in.ConsumeIntegralInRange<int>(0, 2) != 0)
        return arma::vec();
    const arma::uword n = in.ConsumeIntegralInRange<arma::uword>(0, range.size() + 1);
    arma::vec t(n);
    for (arma::uword i = 0; i < n; ++i)
    {
        const auto r = range[std::min<size_t>(i, range.size() - 1)];
        t(i) = in.ConsumeBool() ? NAN : (r.first == r.second ? r.first : num(in, r.first, r.second));
    }
    return t;
}

static arma::vec int_tuple(fz::input &in, const std::vector<std::pair<int, int>> &range)
{
    if (in.ConsumeIntegralInRange<int>(0, 2) != 0)
        return arma::vec();
    const arma::uword n = in.ConsumeIntegralInRange<arma::uword>(0, range.size());
    arma::vec t(n);
    for (arma::uword i = 0; i < n; ++i)
        t(i) = in.ConsumeIntegralInRange<int>(0, 5) == 0 ? NAN : double(in.ConsumeIntegralInRange<int>(range[i].first, range[i].second));
    return t;
}

static arma::vec freqs(fz::input &in, arma::uword n)
{
    static const double typ[] = {0.7e9, 2e9, 3.5e9, 6e9, 28e9};
    arma::vec f(n);
    for (auto &v : f)
        v = in.ConsumeIntegralInRange<int>(0, 7) == 0 ? num(in, 1e8, 1e11) : typ[in.ConsumeIntegralInRange<int>(0, 4)];
    if (in.ConsumeIntegralInRange<int>(0, 3) != 0 && !f.has_nan())
        f = arma::sort(arma::unique(f));
    return f;
}

static optmap options(fz::input &in)
{
    optmap o;
    if (in.ConsumeIntegralInRange<int>(0, 3) != 0)
        return o;
    const std::vector<std::string> keys = {"p_residential", "p_truck", "n_lane", "lane_width", "h_micro", "service", "config", "x"};
    for (int k = in.ConsumeIntegralInRange<int>(1, 2); k > 0; --k)
        o[pick(in, keys)] = in.ConsumeBool() ? double(in.ConsumeIntegralInRange<int>(0, 4)) : num(in, -1.0, 100.0);
    return o;
}

// The street values of generate_track: 0 to 6 entries, some NaN
static arma::vec street_values(fz::input &in)
{
    arma::vec v(in.ConsumeIntegralInRange<int>(0, 3) == 0 ? (arma::uword)in.ConsumeIntegralInRange<int>(0, 6) : 0);
    for (auto &x : v)
        x = in.ConsumeBool() ? NAN : in.ConsumeBool() ? double(in.ConsumeIntegralInRange<int>(0, 4)) : num(in, -1.0, 300.0);
    return v;
}

// A size that mostly matches n: n, sometimes 0, n - 1 or n + 1
static arma::uword near(fz::input &in, arma::uword n)
{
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

static void stage_layout(fz::input &in)
{
    const std::vector<std::string> presets = {"UMi", "UMa", "RMa", "SMa", "InH_Open",
                                              "InH_Mixed", "InF_SL", "InF_DL", "InF_SH", "InF_DH",
                                              "InF_HH", "M.2412_InH", "M.2412_DenseUrban", "M.2412_Rural", "M.2412_UrbanMacro",
                                              "37.885_Urban", "37.885_Highway", "x"};
    const std::string type = pick(in, presets);
    const arma::uword n_ut = in.ConsumeIntegralInRange<int>(0, 3) == 0 ? 0 : in.size(3);
    const arma::vec fc = in.ConsumeBool() ? arma::vec() : freqs(in, in.size(3));
    const arma::vec spacing = tuple(in, {{5.0, 500.0}, {5.0, 200.0}});
    const arma::vec grid = int_tuple(in, {{0, 2}, {0, 3}, {0, 4}});
    const arma::vec area = tuple(in, {{5.0, 300.0}, {5.0, 200.0}, {1.0, 30.0}});
    const arma::vec bs = tuple(in, {{-5.0, 60.0}, {-90.0, 90.0}, {-360.0, 360.0}});
    const arma::vec ut = tuple(in, {{-2.0, 30.0}, {0.0, 100.0}, {-5.0, 50.0}, {-180.0, 180.0}, {-180.0, 180.0}, {-360.0, 360.0}, {-360.0, 360.0}});
    const arma::vec indoor = tuple(in, {{0.0, 1.0}, {0.0, 8.0}, {0.0, 8.0}, {0.0, 5.0}});
    const optmap opt = options(in);
    const bool per_cell = in.ConsumeBool();
    const arma::sword seed = in.ConsumeIntegralInRange<int>(-1, 100);
    arma::mat bs_pos; // Sites at given positions, sometimes; a NaN z or x now and then
    if (in.ConsumeIntegralInRange<int>(0, 3) == 0)
    {
        bs_pos.set_size(near(in, 3), in.size(3));
        for (auto &v : bs_pos)
            v = in.ConsumeIntegralInRange<int>(0, 7) == 0 ? arma::datum::nan : num(in, -200.0, 200.0);
    }

    quadriga_lib::layout L;
    bool ok = false;
    fz::clean([&] { L = quadriga_lib::generate_layout(type, n_ut, fc, spacing, grid, area, bs, ut, indoor, {}, bs_pos, qdt_flags({{"global", !per_cell}}), opt, {}, seed); ok = true; });
    if (!ok)
        return;
    fz::clean([&] { L.is_valid(); });

    // Drop terminals again
    if (in.ConsumeBool())
    {
        const arma::vec bounds = tuple(in, {{-500.0, 500.0}});
        arma::mat ut_pos;
        if (in.ConsumeIntegralInRange<int>(0, 3) == 0)
        {
            ut_pos.set_size(near(in, 3), in.size(3));
            for (auto &v : ut_pos)
                v = num(in, -200.0, 200.0);
        }
        const arma::vec ut2 = tuple(in, {{-2.0, 30.0}, {0.0, 100.0}, {-5.0, 50.0}, {-180.0, 180.0}, {-180.0, 180.0}, {-360.0, 360.0}, {-360.0, 360.0}});
        const arma::vec ind2 = tuple(in, {{0.0, 1.0}, {0.0, 8.0}, {0.0, 8.0}, {0.0, 5.0}});
        const arma::uword n2 = in.size(3);
        const optmap opt2 = options(in);
        if (in.ConsumeIntegralInRange<int>(0, 3) == 0 && L.tx.n_node() > 0)
        {
            L.tx.cell.set_size(near(in, L.tx.n_node()));
            for (auto &v : L.tx.cell)
                v = in.ConsumeIntegralInRange<unsigned>(0, 2);
        }
        fz::clean([&] { quadriga_lib::drop_terminals(L, n2, bounds, ut2, ind2, ut_pos, qdt_flags({{"global", in.ConsumeBool()}}), opt2, in.ConsumeIntegralInRange<int>(-1, 50)); });
        fz::clean([&] { L.is_valid(); });
    }

    // Tracks
    const arma::uword n_rx = L.rx.n_node();
    for (int k = in.ConsumeIntegralInRange<int>(0, 2); k > 0; --k)
    {
        const std::vector<std::string> types = {"point", "linear", "circular", "street", "x"};
        arma::uvec idx;
        if (in.ConsumeIntegralInRange<int>(0, 3) != 0)
        {
            idx.set_size(1 + in.size(1));
            for (auto &v : idx)
                v = in.index(n_rx);
        }
        const std::string t = pick(in, types);
        const arma::vec length = in.ConsumeBool() ? arma::vec() : arma::vec(near(in, idx.n_elem ? idx.n_elem : 1)).transform([&](double) { return num(in, -10.0, 300.0); });
        const arma::vec speed = in.ConsumeBool() ? arma::vec() : arma::vec(near(in, idx.n_elem ? idx.n_elem : 1)).transform([&](double) { return num(in, -5.0, 40.0); });
        arma::vec dir;
        if (in.ConsumeBool())
            dir = arma::vec(near(in, idx.n_elem ? idx.n_elem : 1)).transform([&](double) { return num(in, -7.0, 7.0); });
        const arma::vec spacing2 = in.ConsumeBool() ? arma::vec() : arma::vec{num(in, 0.05, 20.0)};
        const arma::vec street = street_values(in);
        arma::mat start;
        if (in.ConsumeBool())
            start = arma::mat(near(in, 3), near(in, idx.n_elem ? idx.n_elem : 1)).transform([&](double) { return num(in, -100.0, 100.0); });
        const std::string name = in.ConsumeBool() ? "" : "trk";
        fz::clean([&] { quadriga_lib::generate_track(L.rx, quadriga_lib::uint_list(idx), t, start, length, spacing2, speed, dir, street, name,
                                                     in.ConsumeIntegralInRange<int>(-1, 50)); });
    }
    if (in.ConsumeBool())
    {
        arma::vec ori;
        if (in.ConsumeBool())
            ori = arma::vec(near(in, 3)).transform([&](double) { return num(in, -7.0, 7.0); });
        fz::clean([&] { quadriga_lib::set_orientation(L.rx, ori, {}, qdt_flags({{"force", in.ConsumeBool()}})); });
    }
    fz::clean([&] { L.is_valid(); });

    // Sample the tracks
    for (arma::uword i = 0; i < std::min<arma::uword>(L.rx.n_node(), 3); ++i)
    {
        arma::vec times;
        if (in.ConsumeBool())
        {
            times.set_size(in.size(4));
            for (auto &v : times)
                v = num(in, -1.0, 20.0);
        }
        arma::mat pos, ori;
        arma::uvec i_row;
        fz::clean([&] { quadriga_lib::sample_track(L.rx, in.ConsumeIntegralInRange<int>(0, 7) == 0 ? in.index(L.rx.n_node()) : i, times, pos, ori, &i_row); });
    }
    for (arma::uword i = 0; i < std::min<arma::uword>(L.tx.n_node(), 2); ++i)
    {
        arma::mat pos, ori;
        fz::clean([&] { quadriga_lib::sample_track(L.tx, i, arma::vec{0.0, num(in, 0.0, 5.0)}, pos, ori); });
    }

    // Grip
    if (in.ConsumeBool() && L.rx.n_node() > 0)
    {
        arma::vec share;
        if (in.ConsumeBool())
            share = arma::vec(near(in, 4)).transform([&](double) { return num(in, 0.0, 1.0); });
        arma::uvec idx;
        if (in.ConsumeBool())
            idx = arma::uvec{in.index(L.rx.n_node())};
        // Coarse grid: the default 1-degree 3GPP-UT pattern takes about 0.3 s per antenna (plain build), 10 s or more here
        std::unordered_map<std::string, arma::mat> grip_args = {{"res", arma::mat{in.ConsumeBool() ? 15.0 : 30.0}}};
        if (in.ConsumeIntegralInRange<int>(0, 7) == 0)
            grip_args[in.ConsumeBool() ? "device_size" : "x"] = arma::mat{num(in, 0.0, 0.3), num(in, 0.0, 0.3), num(in, 0.0, 0.3)};
        if (L.center_freq.n_elem == 0 && in.ConsumeBool())
            L.center_freq = arma::vec{3.5e9};
        fz::clean([&] { quadriga_lib::set_grip(L, grip_args, quadriga_lib::uint_list(idx), share, qdt_flags({{"fixed", in.ConsumeBool()}}), in.ConsumeIntegralInRange<int>(-1, 50)); });
        fz::clean([&] { L.is_valid(); });
    }
}

static quadriga_lib::arrayant<double> small_array(fz::input &in)
{
    quadriga_lib::arrayant<double> a;
    const std::vector<std::string> types = {"omni", "xpol", "dipole", "3GPP", "3GPP-UT"};
    const std::string t = pick(in, types);
    fz::clean([&] {
        if (t == "3GPP")
            a = quadriga_lib::generate_antenna<double>(t, 30.0, 3.5e9, {}, quadriga_lib::uint_list{1u + (unsigned)in.size(1), 1u + (unsigned)in.size(1)});
        else if (t == "3GPP-UT") // the handheld of the flag "grip"
            a = quadriga_lib::generate_antenna<double>(t, 30.0, 3.5e9, {}, {}, {}, {}, {}, {}, {}, quadriga_lib::uint_list{1u, 7u, 3u, 5u});
        else
            a = quadriga_lib::generate_antenna<double>(t, 30.0, 3.5e9);
    });
    if (in.ConsumeIntegralInRange<int>(0, 15) == 0)
        a = fz::arrayant<double>(in);
    return a;
}

static arma::vec time_grid(fz::input &in)
{
    switch (in.ConsumeIntegralInRange<int>(0, 5))
    {
    case 0:
        return arma::vec{num(in, 0.0, 0.003)};
    case 1:
        return arma::vec{num(in, 0.0, 0.003), num(in, 0.001, 0.01)};
    case 2:
        return arma::vec{in.value<double>(), in.value<double>()}; // invalid grids must throw, sizes may be large: bounded below
    default:
        return arma::vec();
    }
}

static bool small_grid(const arma::vec &tg)
{
    // At most a few snapshots: T / dt <= 3, else skipped (an allocation the caller asked for)
    if (tg.n_elem == 0)
        return true;
    const double dt = tg.n_elem > 1 ? tg(1) : 1e-3;
    const double r = tg(0) / dt;
    return !(r > 3.0); // NaN passes: must throw
}

static void stage_tr38901(fz::input &in)
{
    std::vector<quadriga_lib::arrayant<double>> bs{small_array(in)}, ut{small_array(in)};
    const std::vector<std::string> fam = {"UMa", "UMi", "RMa", "SMa", "InH_Open", "InH_Mixed", "InF_SL", "InF_DH", "InF_HH", "x"};
    const std::string scen = pick(in, fam);
    const arma::vec fc = freqs(in, in.ConsumeIntegralInRange<int>(0, 7) == 0 ? in.size(3) : 1);
    if (in.ConsumeIntegralInRange<int>(0, 7) == 0)
        bs.resize(near(in, fc.n_elem), bs[0]);
    const arma::uword n_ut = in.size(2);
    const arma::vec grid = in.ConsumeBool() ? arma::vec{0.0, NAN, double(in.ConsumeIntegralInRange<int>(1, 3))} : arma::vec{0.0};
    const arma::vec tg = time_grid(in);
    if (!small_grid(tg))
        return;
    const std::vector<std::string> methods = {"", "38.901", "38.901_MF", "38.901_LB", "quadriga", "x"};
    const std::vector<std::string> outs = {"taps", "rays", "x"}, att = {"large_scale", "rsrp", "x"};
    const std::string m = pick(in, methods), o = pick(in, outs), a = pick(in, att);
    const bool f_los = in.ConsumeBool(), f_nlos = in.ConsumeBool(), f_site = in.ConsumeBool(), f_all = in.ConsumeBool();
    const bool lg = in.ConsumeBool(), up = in.ConsumeBool(), oxy = in.ConsumeBool(), wrap = in.ConsumeBool();
    const bool blk = in.ConsumeBool(), self = in.ConsumeBool(), grip = in.ConsumeBool();
    const double o2i = in.ConsumeBool() ? NAN : num(in, 0.0, 1.0), bw = in.ConsumeBool() ? 0.0 : num(in, 0.0, 1e9);
    const arma::uword n_ray_max = in.ConsumeBool() ? 100 : in.size(20);
    arma::mat ut_pos;
    if (in.ConsumeIntegralInRange<int>(0, 3) == 0)
    {
        ut_pos.set_size(near(in, 3), in.size(2));
        for (auto &v : ut_pos)
            v = num(in, -300.0, 300.0);
    }
    const arma::vec ut_t = tuple(in, {{-2.0, 30.0}, {0.0, 100.0}, {-5.0, 50.0}, {-180.0, 180.0}, {-180.0, 180.0}, {-360.0, 360.0}, {-360.0, 360.0}});
    const arma::vec ind_t = tuple(in, {{0.0, 1.0}, {0.0, 8.0}, {0.0, 8.0}, {0.0, 5.0}});
    arma::mat gain;
    quadriga_lib::layout Lo;
    arma::umat ci;
    const int omask = in.ConsumeIntegralInRange<int>(0, 7);
    fz::clean([&] { quadriga_lib::get_channels_tr38901(bs, ut, scen, fc, n_ut, in.ConsumeIntegralInRange<int>(0, 100), {}, grid, {}, {},
                                                       ut_t, ind_t, tg, m, qdt_flags({{"los", f_los}, {"nlos", f_nlos}, {"site", f_site}, {"all", f_all}, {"rays", o == "rays"}, {"rsrp", a == "rsrp"}, {"nolinkgain", lg}, {"uplink", up}, {"oxygen", oxy}, {"wrap", wrap}, {"blockage", blk}, {"selfblock", self}, {"grip", grip}}), o2i, {2e9, bw, (double)n_ray_max}, ut_pos, {}, {}, {},
                                                       (omask & 1) ? &gain : nullptr, (omask & 2) ? &Lo : nullptr, (omask & 4) ? &ci : nullptr); });
}

static void stage_cdl_tdl(fz::input &in)
{
    const arma::vec tg = time_grid(in);
    if (!small_grid(tg))
        return;
    const arma::uword n_drop = in.ConsumeIntegralInRange<int>(0, 7) == 0 ? 0 : 1 + in.size(1);
    const double fc = in.ConsumeBool() ? 3.5e9 : num(in, 1e8, 1e11);
    const arma::sword seed = in.ConsumeIntegralInRange<int>(-1, 100);
    arma::vec ds_kf;
    if (in.ConsumeBool())
        ds_kf = arma::vec(1 + in.size(1)).transform([&](double) { return in.ConsumeBool() ? NAN : num(in, -30.0, 30.0) * (in.ConsumeBool() ? 1e-8 : 1.0); });
    arma::vec window;
    if (in.ConsumeIntegralInRange<int>(0, 3) == 0)
        window = arma::vec(near(in, 2)).transform([&](double) { return num(in, 0.0, 1e-6); });
    const bool up = in.ConsumeBool(), norm = in.ConsumeBool();
    if (in.ConsumeBool())
    {
        const std::vector<std::string> models = {"CDL-A", "CDL-B", "CDL-C", "CDL-D", "CDL-E", "NTN-CDL-A", "NTN-CDL-B", "NTN-CDL-C", "NTN-CDL-D", "x"};
        quadriga_lib::arrayant<double> ta = small_array(in), ra = small_array(in);
        const std::string model = pick(in, models);
        arma::mat tv, rv, to, ro;
        if (in.ConsumeBool())
            rv = arma::mat(near(in, 3), 1).transform([&](double) { return num(in, -50.0, 50.0); });
        if (in.ConsumeIntegralInRange<int>(0, 3) == 0)
            tv = arma::mat(1, near(in, 3)).transform([&](double) { return num(in, -50.0, 50.0); });
        if (in.ConsumeIntegralInRange<int>(0, 3) == 0)
            ro = arma::mat(near(in, 3), 1).transform([&](double) { return num(in, -7.0, 7.0); });
        arma::vec spread, mean;
        if (in.ConsumeIntegralInRange<int>(0, 3) == 0)
            spread = arma::vec(near(in, 4)).transform([&](double) { return num(in, 0.0, 60.0); });
        if (in.ConsumeIntegralInRange<int>(0, 3) == 0)
            mean = arma::vec(near(in, 4)).transform([&](double) { return num(in, -180.0, 180.0); });
        const bool keep_los = in.ConsumeBool(), scale_rays = in.ConsumeBool();
        arma::cx_cube corr;
        const bool use_corr = in.ConsumeIntegralInRange<int>(0, 3) == 0;
        fz::clean([&] { quadriga_lib::get_channels_cdl(ta, ra, model, fc, n_drop, seed, ds_kf, tg, tv, rv, to, ro, spread, mean, window,
                                                       qdt_flags({{"uplink", up}, {"raw", !norm}, {"keeplos", keep_los}, {"scale", scale_rays}}),
                                                       use_corr ? &corr : nullptr); });
    }
    else
    {
        const std::vector<std::string> models = {"TDL-A", "TDL-B", "TDL-C", "TDL-D", "TDL-E", "NTN-TDL-A", "NTN-TDL-B", "NTN-TDL-C",
                                                 "NTN-TDL-D", "TDLA30", "TDLB100", "TDLC300", "TDLC60", "TDLD30", "TDLA10", "TDLD10",
                                                 "EPA", "EVA", "ETU", "NTN-TDLA100", "NTN-TDLC5", "x"};
        const std::string model = pick(in, models);
        const arma::uword n_tx = in.ConsumeIntegralInRange<int>(0, 7) == 0 ? 0 : 1 + in.size(3);
        const arma::uword n_rx = in.ConsumeIntegralInRange<int>(0, 7) == 0 ? 0 : 1 + in.size(3);
        const double fd = in.ConsumeBool() ? 0.0 : num(in, 0.0, 500.0), fs = in.ConsumeBool() ? 0.0 : num(in, -500.0, 500.0);
        arma::cx_cube corr;
        switch (in.ConsumeIntegralInRange<int>(0, 4))
        {
        case 0:
            fz::clean([&] { corr = quadriga_lib::spatial_correlation(quadriga_lib::uint_list{1u, (unsigned)std::max<arma::uword>(n_tx, 1), 1u},
                                                                     quadriga_lib::uint_list{1u, (unsigned)std::max<arma::uword>(n_rx, 1), 1u},
                                                                     arma::vec{num(in, 0.0, 1.0)}, arma::vec{num(in, 0.0, 1.0)}, num(in, -1.0, 1.0)); });
            break;
        case 1:
        {
            const arma::uword n = near(in, n_tx * n_rx);
            corr = in.cx_cube<double>(n, near(in, n), 1 + in.size(1));
            break;
        }
        default:
            break;
        }
        arma::cx_mat los;
        if (in.ConsumeIntegralInRange<int>(0, 3) == 0)
            los = in.cx_mat<double>(near(in, n_rx), near(in, n_tx));
        arma::vec txb, rxb, bdir;
        if (in.ConsumeIntegralInRange<int>(0, 3) == 0)
            txb = arma::vec(1 + in.size(2)).transform([&](double) { return num(in, 0.0, 360.0); });
        if (in.ConsumeIntegralInRange<int>(0, 3) == 0)
            rxb = arma::vec(1 + in.size(2)).transform([&](double) { return num(in, 0.0, 360.0); });
        if (in.ConsumeIntegralInRange<int>(0, 3) == 0)
            bdir = arma::vec(near(in, 4)).transform([&](double) { return num(in, -180.0, 180.0); });
        const arma::uword n_sin = in.ConsumeBool() ? 32 : in.size(40);
        fz::clean([&] { quadriga_lib::get_channels_tdl(model, n_tx, n_rx, fc, n_drop, seed, ds_kf, tg, fd, fs, corr, los, txb, rxb, bdir,
                                                       window, n_sin, qdt_flags({{"uplink", up}, {"raw", !norm}})); });
    }
}

void fuzz_one(const uint8_t *data, size_t size)
{
    fz::input in(data, size);
    switch (in.ConsumeIntegralInRange<int>(0, 3))
    {
    case 0:
    case 1:
        stage_layout(in);
        break;
    case 2:
        stage_tr38901(in);
        break;
    default:
        stage_cdl_tdl(in);
        break;
    }
}
