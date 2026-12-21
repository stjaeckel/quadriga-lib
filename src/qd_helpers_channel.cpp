// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_channel.hpp"
#include "quadriga_generators.hpp"
#include "quadriga_tools.hpp"
#include "qd_helpers_channel.hpp"
#include "qd_helpers_gbsm.hpp"
#include "qd_number_format.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <complex>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
using qd_ch = quadriga_lib::channel<double>;
using qd_cx = std::complex<double>;
constexpr double qd_xf_rho = 0.25;     // Part of the exchange over which one cluster fades
constexpr double qd_xf_excess = 10.0;  // Largest power of a cluster above its own power in [dB]
constexpr double qd_xf_tie = 1e-9;     // Relative cost difference below which the earlier position of the order search stays
constexpr arma::uword qd_xf_n_eval = 16; // Evaluation points of the order search
constexpr size_t qd_xf_max_search = 32; // Segments with more clusters keep their cluster order (the search grows with n^3)

// An entry of par_data as arma::u32_vec, or nullptr
const arma::u32_vec *qd_xf_par(const qd_ch &c, const char *name, arma::uword k)
{
    for (size_t i = 0; i < c.par_names.size() && i < c.par_data.size(); ++i)
        if (c.par_names[i] == name)
        {
            const arma::u32_vec *v = std::any_cast<arma::u32_vec>(&c.par_data[i]);
            if (v == nullptr)
                throw std::invalid_argument("Entry " + std::to_string(k) + ": the par_data entry '" + name + "' of 'segments' must be an arma::u32_vec.");
            return v;
        }
    return nullptr;
}

// Paths of a segment: LOS and GR (-1 = none), the NLOS paths and their cluster (index into 'keys', the sorted clusters)
struct qd_xf_seg
{
    long long los = -1, gr = -1;
    std::vector<arma::uword> nlos, cluster;
    std::vector<unsigned> keys;
    arma::uword n_path = 0;
};

// Classifies the paths of segment k: types from "path_type", else from "tap" (LOS tap 0; GR a tap 3 held by one path
// without the taps 4 and 5), else all NLOS; clusters from "cluster", else "tap", else one per path
qd_xf_seg qd_xf_classify(const qd_ch &c, arma::uword k)
{
    qd_xf_seg g;
    const arma::uword n = c.coeff[0].n_slices;
    g.n_path = n;
    for (const arma::cx_cube &x : c.coeff)
        if (x.n_slices != n)
            throw std::invalid_argument("Entry " + std::to_string(k) + ": 'segments' must have the same number of paths in every snapshot.");
    const arma::u32_vec *type = qd_xf_par(c, "path_type", k), *tap = qd_xf_par(c, "tap", k), *cl = qd_xf_par(c, "cluster", k);
    for (const auto &e : {std::make_pair("path_type", type), std::make_pair("tap", tap), std::make_pair("cluster", cl)})
        if (e.second != nullptr && e.second->n_elem != n)
            throw std::invalid_argument("Entry " + std::to_string(k) + ": the par_data entry '" + e.first + "' of 'segments' must have one value per path in every snapshot.");
    if (type != nullptr && arma::any(*type > 2))
        throw std::invalid_argument("Entry " + std::to_string(k) + ": the par_data entry 'path_type' of 'segments' must hold 0 (LOS), 1 (GR) or 2 (NLOS).");
    arma::uword n3 = 0;
    bool sub3 = false;
    if (type == nullptr && tap != nullptr)
        for (arma::uword p = 0; p < n; ++p)
            n3 += (*tap)[p] == 3 ? 1 : 0, sub3 = sub3 || (*tap)[p] == 4 || (*tap)[p] == 5;
    std::vector<unsigned> key;
    for (arma::uword p = 0; p < n; ++p)
    {
        const unsigned t = type != nullptr ? (*type)[p] : (tap == nullptr ? 2u : ((*tap)[p] == 0 ? 0u : ((*tap)[p] == 3 && n3 == 1 && !sub3 ? 1u : 2u)));
        if (t == 0 && g.los < 0)
            g.los = (long long)p;
        else if (t == 1 && g.gr < 0)
            g.gr = (long long)p;
        else
            g.nlos.push_back(p), key.push_back(cl != nullptr ? (*cl)[p] : (tap != nullptr ? (*tap)[p] : (unsigned)p));
    }
    g.keys = key;
    std::sort(g.keys.begin(), g.keys.end());
    g.keys.erase(std::unique(g.keys.begin(), g.keys.end()), g.keys.end());
    for (unsigned x : key)
        g.cluster.push_back((arma::uword)(std::lower_bound(g.keys.begin(), g.keys.end(), x) - g.keys.begin()));
    return g;
}

// Mean delay of path p of a delay snapshot over the element pairs
double qd_xf_delay(const arma::cube &d, arma::uword p)
{
    return arma::accu(d.slice(p)) / (double)(d.n_rows * d.n_cols);
}

// Additive moments: power, power x delay, power x delay^2, power x exp(j angle) for AOD, EOD, AOA, EOA
struct qd_xf_m
{
    double m0 = 0.0, m1 = 0.0, m2 = 0.0;
    std::array<qd_cx, 4> z{};
    void add(const qd_xf_m &x, double w)
    {
        m0 += w * x.m0, m1 += w * x.m1, m2 += w * x.m2;
        for (int i = 0; i < 4; ++i)
            z[i] += w * x.z[i];
    }
};

// Ray statistics of one side of a transition: per ramp snapshot the level P and the path gains of LOS and GR; the moments
// of each cluster (of the data segment) and of LOS + GR, means over the ramp divided by the mean of P
struct qd_xf_stat
{
    std::vector<double> P, g_los, g_gr;
    std::vector<qd_xf_m> cluster;
    qd_xf_m det;
    bool angles = false;
};

// Statistics of the snapshots [s0, s0 + n_r) of the "rays" channel c for the clusters 'keys' of the data segment
qd_xf_stat qd_xf_stats(const qd_ch &c, arma::uword k, arma::uword s0, arma::uword n_r, const std::vector<unsigned> &keys)
{
    if (c.path_gain.size() != c.n_snap() || s0 + n_r > c.n_snap())
        throw std::invalid_argument("Entry " + std::to_string(k) + ": the ray statistics of 'segments' do not cover the ramp.");
    const qd_xf_seg g = qd_xf_classify(c, k);
    qd_xf_stat st;
    st.angles = c.path_angles.size() == c.n_snap();
    st.P.assign(n_r, 0.0), st.g_los.assign(n_r, 0.0), st.g_gr.assign(n_r, 0.0);
    st.cluster.assign(keys.size(), qd_xf_m());
    std::vector<long long> c_of(g.nlos.size(), -1); // cluster of each NLOS path of c in 'keys'
    for (size_t j = 0; j < g.nlos.size(); ++j)
    {
        const unsigned key = g.keys[g.cluster[j]];
        const auto it = std::lower_bound(keys.begin(), keys.end(), key);
        if (it != keys.end() && *it == key)
            c_of[j] = (long long)(it - keys.begin());
    }
    auto moment = [&](arma::uword s, arma::uword p)
    {
        qd_xf_m m;
        const double pg = c.path_gain[s][p], d = qd_xf_delay(c.delay[s], p);
        m.m0 = pg, m.m1 = pg * d, m.m2 = pg * d * d;
        for (int i = 0; st.angles && i < 4; ++i)
            m.z[i] = pg * std::polar(1.0, c.path_angles[s](p, (arma::uword)i));
        return m;
    };
    for (arma::uword r = 0; r < n_r; ++r)
    {
        const arma::uword s = s0 + r;
        st.P[r] = arma::accu(c.path_gain[s]);
        if (g.los >= 0)
            st.g_los[r] = c.path_gain[s][(arma::uword)g.los], st.det.add(moment(s, (arma::uword)g.los), 1.0);
        if (g.gr >= 0)
            st.g_gr[r] = c.path_gain[s][(arma::uword)g.gr], st.det.add(moment(s, (arma::uword)g.gr), 1.0);
        for (size_t j = 0; j < g.nlos.size(); ++j)
            if (c_of[j] >= 0)
                st.cluster[(size_t)c_of[j]].add(moment(s, g.nlos[j]), 1.0);
    }
    double Pm = 0.0;
    for (double x : st.P)
        Pm += x / (double)n_r;
    const double f = Pm > 0.0 ? 1.0 / (Pm * (double)n_r) : 0.0;
    for (qd_xf_m &m : st.cluster)
    {
        qd_xf_m x;
        x.add(m, f), m = x;
    }
    qd_xf_m x;
    x.add(st.det, f), st.det = x;
    return st;
}

// Exchanged part e of each cluster for the shares s (in fade order) at the exchanged share t: cluster i of the order fades over
// the window [(1 - rho) F0, (1 - rho) F1 + rho] of a parameter v (F0, F1: cumulative shares before and with it), v such
// that the sum of s e is t; e[i] in the order of s
void qd_xf_exchange(const std::vector<double> &s, double t, std::vector<double> &e)
{
    const size_t n = s.size();
    e.assign(n, 0.0);
    if (n == 0)
        return;
    std::vector<double> lo(n), hi(n), v{0.0, 1.0};
    double F = 0.0;
    for (size_t i = 0; i < n; ++i)
        lo[i] = (1.0 - qd_xf_rho) * F, F += s[i], hi[i] = (1.0 - qd_xf_rho) * F + qd_xf_rho, v.push_back(lo[i]), v.push_back(hi[i]);
    auto part = [&](size_t i, double x) { return std::min(std::max((x - lo[i]) / (hi[i] - lo[i]), 0.0), 1.0); };
    auto E = [&](double x)
    {
        double y = 0.0;
        for (size_t i = 0; i < n; ++i)
            y += s[i] * part(i, x);
        return y;
    };
    double x = 0.0;
    if (t >= 1.0)
        x = 1.0;
    else if (t > 0.0) // E is non-decreasing and linear between the breakpoints: the first breakpoint with E >= t
    {
        std::sort(v.begin(), v.end());
        size_t a = 0, b = v.size() - 1; // E(v[a]) < t <= E(v[b]) = 1
        while (b - a > 1)
        {
            const size_t m = (a + b) / 2;
            (E(v[m]) >= t ? b : a) = m;
        }
        const double E0 = E(v[a]), E1 = E(v[b]);
        x = E1 > E0 ? v[a] + (t - E0) / (E1 - E0) * (v[b] - v[a]) : v[a];
    }
    for (size_t i = 0; i < n; ++i)
        e[i] = part(i, x);
}

// Delay spread and the four circular angular spreads (TR 38.901 Annex A.1) of summed moments; n_m = 5 or 1 (DS only)
std::array<double, 5> qd_xf_spreads(const qd_xf_m &m, int n_m)
{
    std::array<double, 5> y{};
    const double s = std::max(m.m0, 1e-300);
    y[0] = std::sqrt(std::max(m.m2 / s - (m.m1 / s) * (m.m1 / s), 0.0));
    for (int i = 1; i < n_m; ++i)
        y[(size_t)i] = std::sqrt(-2.0 * std::log(std::min(std::max(std::abs(m.z[(size_t)i - 1]) / s, 1e-300), 1.0)));
    return y;
}

// Exchanged share of the new segment at the ramp value w: the part f of the ramp in which the level is within X dB of the
// weaker segment, at its end (new segment weaker) or start
double qd_xf_share(double w, double f, bool new_weaker)
{
    return std::min(std::max(new_weaker ? (w - (1.0 - f)) / f : w / f, 0.0), 1.0);
}

// Part (u) of each cluster present at the share t for the fade order O and the cluster powers m0: old clusters 1 - e, new ones e
void qd_xf_present(const std::vector<qd_xf_m> &m, const std::vector<arma::uword> &O, double t, bool old, std::vector<double> &u)
{
    const size_t n = O.size();
    double P = 0.0;
    for (const qd_xf_m &x : m)
        P += x.m0;
    u.assign(n, old ? 1.0 - t : t);
    if (P <= 0.0)
        return;
    std::vector<double> s(n), e;
    for (size_t i = 0; i < n; ++i)
        s[i] = m[O[i]].m0 / P;
    qd_xf_exchange(s, t, e);
    for (size_t i = 0; i < n; ++i)
        u[O[i]] = old ? 1.0 - e[i] : e[i];
}

// Fade orders of the old (a) and new (b) clusters: keeps the spreads of the present clusters close to those of the
// superposition of both sets at 16 points of the ramp; start in cluster order, two passes of moving each cluster to its best
// position, of positions within the relative tie tolerance the earlier one; a segment with more than 32 clusters keeps
// the cluster order
void qd_xf_order(const qd_xf_stat &a, const qd_xf_stat &b, double f, bool new_weaker, std::vector<arma::uword> &oa, std::vector<arma::uword> &ob)
{
    const size_t na = a.cluster.size(), nb = b.cluster.size();
    oa.resize(na), ob.resize(nb);
    for (size_t i = 0; i < na; ++i)
        oa[i] = i;
    for (size_t i = 0; i < nb; ++i)
        ob[i] = i;
    if (na < 2 && nb < 2)
        return;
    const int n_m = a.angles && b.angles ? 5 : 1;
    qd_xf_m Sa = a.det, Sb = b.det;
    for (const qd_xf_m &x : a.cluster)
        Sa.add(x, 1.0);
    for (const qd_xf_m &x : b.cluster)
        Sb.add(x, 1.0);
    std::vector<double> q(qd_xf_n_eval);
    std::vector<std::array<double, 5>> T(qd_xf_n_eval);
    std::array<double, 5> T2{}, T2_min{0.0, 1e-12, 1e-12, 1e-12, 1e-12};
    const double pi = arma::datum::pi;
    for (arma::uword i = 0; i < qd_xf_n_eval; ++i)
    {
        const double x = ((double)i + 0.5) / (double)qd_xf_n_eval, w = 0.5 * (1.0 + std::sin((x - 0.5) * pi));
        q[i] = qd_xf_share(w, f, new_weaker);
        qd_xf_m M;
        M.add(Sa, 1.0 - q[i]), M.add(Sb, q[i]);
        T[i] = qd_xf_spreads(M, n_m);
        for (int j = 0; j < n_m; ++j)
            T2[(size_t)j] += T[i][(size_t)j] * T[i][(size_t)j] / (double)qd_xf_n_eval;
        T2_min[0] += 1e-12 * M.m2 / std::max(M.m0, 1e-300) / (double)qd_xf_n_eval;
    }
    std::vector<double> ua, ub;
    auto cost = [&](const std::vector<arma::uword> &A, const std::vector<arma::uword> &B)
    {
        std::array<double, 5> err{};
        for (arma::uword i = 0; i < qd_xf_n_eval; ++i)
        {
            qd_xf_present(a.cluster, A, q[i], true, ua), qd_xf_present(b.cluster, B, q[i], false, ub);
            qd_xf_m M;
            M.add(a.det, 1.0 - q[i]), M.add(b.det, q[i]);
            for (size_t j = 0; j < na; ++j)
                M.add(a.cluster[j], ua[j]);
            for (size_t j = 0; j < nb; ++j)
                M.add(b.cluster[j], ub[j]);
            const std::array<double, 5> Y = qd_xf_spreads(M, n_m);
            for (int j = 0; j < n_m; ++j)
                err[(size_t)j] += (Y[(size_t)j] - T[i][(size_t)j]) * (Y[(size_t)j] - T[i][(size_t)j]) / (double)qd_xf_n_eval;
        }
        double c = 0.0;
        for (int j = 0; j < n_m; ++j) // A zero spread of the superposition is zero for every order: leave out its rounding noise
            if (T2[(size_t)j] > T2_min[(size_t)j])
                c += err[(size_t)j] / T2[(size_t)j];
        return c;
    };
    auto improve = [&](std::vector<arma::uword> &O, bool old)
    {
        const size_t n = O.size();
        if (n < 2 || n > qd_xf_max_search)
            return;
        for (arma::uword c = 0; c < n; ++c)
        {
            std::vector<arma::uword> rest;
            for (arma::uword x : O)
                if (x != c)
                    rest.push_back(x);
            double best = 0.0;
            size_t at = 0;
            for (size_t pos = 0; pos < n; ++pos)
            {
                std::vector<arma::uword> X(rest.begin(), rest.begin() + (std::ptrdiff_t)pos);
                X.push_back(c);
                X.insert(X.end(), rest.begin() + (std::ptrdiff_t)pos, rest.end());
                const double v = old ? cost(X, ob) : cost(oa, X);
                if (pos == 0 || v < best - qd_xf_tie * best)
                    best = v, at = pos;
            }
            O.assign(rest.begin(), rest.begin() + (std::ptrdiff_t)at);
            O.push_back(c);
            O.insert(O.end(), rest.begin() + (std::ptrdiff_t)at, rest.end());
        }
    };
    for (int pass = 0; pass < 2; ++pass)
        improve(oa, true), improve(ob, false);
}

// Schedule of one transition: power weights of the clusters of the old (wa) and new (wb) segment, [cluster][r]; LOS and GR:
// source (new segment) and amplitude scale per ramp snapshot
struct qd_xf_sched
{
    std::vector<std::vector<double>> wa, wb;
    std::vector<char> los_b, gr_b;
    std::vector<double> los_a, gr_a;
};

// The schedule from the statistics of the two sides (sa, sb) and those for the fade order (oa_s, ob_s); da, db: the data
// segments; w: the ramp
qd_xf_sched qd_xf_schedule(const qd_xf_stat &sa, const qd_xf_stat &sb, const qd_xf_stat &oa_s, const qd_xf_stat &ob_s,
                           const qd_xf_seg &da, const qd_xf_seg &db, const std::vector<double> &w)
{
    const size_t n_r = w.size(), na = da.keys.size(), nb = db.keys.size();
    qd_xf_sched S;
    S.wa.assign(na, std::vector<double>(n_r)), S.wb.assign(nb, std::vector<double>(n_r));
    S.los_b.assign(n_r, 0), S.gr_b.assign(n_r, 0), S.los_a.assign(n_r, 0.0), S.gr_a.assign(n_r, 0.0);
    // Exchange range from the levels of two sides: false if a side has no power at a ramp snapshot, else the part f of the
    // ramp in which the level is within X dB of the weaker segment and whether that is the new one
    auto range = [n_r](const qd_xf_stat &x, const qd_xf_stat &y, double &f, bool &new_weaker)
    {
        double d_max = 0.0, d_mean = 0.0;
        for (size_t r = 0; r < n_r; ++r)
        {
            if (!(x.P[r] > 0.0) || !(y.P[r] > 0.0))
                return false;
            const double d = 10.0 * std::log10(y.P[r] / x.P[r]);
            d_max = std::max(d_max, std::abs(d)), d_mean += d / (double)n_r;
        }
        f = d_max <= qd_xf_excess ? 1.0 : qd_xf_excess / d_max, new_weaker = d_mean < 0.0;
        return true;
    };
    double f = 1.0, f_o = 1.0;
    bool new_weaker = false, new_weaker_o = false;
    const bool fallback = !range(sa, sb, f, new_weaker);
    std::vector<double> G(n_r), q(n_r);
    std::vector<arma::uword> oa, ob;
    if (!fallback) // the order from the statistics for the order (of frequency 0 for ray sets shared by all frequencies)
        range(oa_s, ob_s, f_o, new_weaker_o) ? qd_xf_order(oa_s, ob_s, f_o, new_weaker_o, oa, ob) : qd_xf_order(sa, sb, f, new_weaker, oa, ob);
    std::vector<double> ua, ub;
    for (size_t r = 0; r < n_r; ++r)
    {
        if (fallback) // the union at own levels
        {
            for (size_t j = 0; j < na; ++j)
                S.wa[j][r] = 1.0 - w[r];
            for (size_t j = 0; j < nb; ++j)
                S.wb[j][r] = w[r];
        }
        else
        {
            G[r] = std::pow(sa.P[r], 1.0 - w[r]) * std::pow(sb.P[r], w[r]), q[r] = qd_xf_share(w[r], f, new_weaker);
            qd_xf_present(sa.cluster, oa, q[r], true, ua), qd_xf_present(sb.cluster, ob, q[r], false, ub);
            for (size_t j = 0; j < na; ++j)
                S.wa[j][r] = G[r] / sa.P[r] * ua[j];
            for (size_t j = 0; j < nb; ++j)
                S.wb[j][r] = G[r] / sb.P[r] * ub[j];
        }
        // LOS and GR: one path with the data of the new segment where it has power, scaled to the target power
        auto det = [&](long long pa, long long pb, double ga, double gb, char &from_b, double &amp_)
        {
            if (pa < 0 && pb < 0)
                return;
            const double target = fallback ? (1.0 - w[r]) * ga + w[r] * gb : G[r] * ((1.0 - q[r]) * ga / sa.P[r] + q[r] * gb / sb.P[r]);
            from_b = pb >= 0 && (gb > 0.0 || pa < 0);
            const double g = from_b ? gb : ga;
            amp_ = g > 0.0 ? std::sqrt(target / g) : 0.0;
        };
        det(da.los, db.los, sa.g_los[r], sb.g_los[r], S.los_b[r], S.los_a[r]);
        det(da.gr, db.gr, sa.g_gr[r], sb.g_gr[r], S.gr_b[r], S.gr_a[r]);
    }
    return S;
}

// "taps" of a "rays" channel: the paths summed per tap index (ascending; without "tap": one tap per path), the delay per
// element pair the mean of the paths' delays weighted by their path gains (equal weights where these sum to 0); par_data:
// tap, path_type (the type of its paths, 2 if they differ), cluster (of its first path)
qd_ch qd_xf_taps(const qd_ch &c, arma::uword k)
{
    const qd_xf_seg g = qd_xf_classify(c, k);
    const arma::uword n = g.n_path;
    const arma::u32_vec *tp = qd_xf_par(c, "tap", k), *cl = qd_xf_par(c, "cluster", k);
    arma::u32_vec tap = tp != nullptr ? *tp : arma::regspace<arma::u32_vec>(0, (unsigned)n - 1);
    arma::u32_vec type(n, arma::fill::value(2)), clus(n);
    if (g.los >= 0)
        type[(arma::uword)g.los] = 0;
    if (g.gr >= 0)
        type[(arma::uword)g.gr] = 1;
    for (arma::uword p = 0; p < n; ++p)
        clus[p] = cl != nullptr ? (*cl)[p] : tap[p];
    const arma::u32_vec val = arma::unique(tap);
    const arma::uword nt = val.n_elem;
    arma::uvec q_of(n);
    arma::u32_vec t_type(nt), t_clus(nt), cnt(nt, arma::fill::zeros);
    for (arma::uword p = 0; p < n; ++p)
    {
        const arma::uword q = (arma::uword)(std::lower_bound(val.begin(), val.end(), tap[p]) - val.begin());
        q_of[p] = q;
        t_type[q] = cnt[q] == 0 || t_type[q] == type[p] ? type[p] : 2;
        if (cnt[q] == 0)
            t_clus[q] = clus[p];
        ++cnt[q];
    }
    qd_ch t;
    t.name = c.name, t.center_freq = c.center_freq;
    t.tx_pos = c.tx_pos, t.rx_pos = c.rx_pos, t.tx_orientation = c.tx_orientation, t.rx_orientation = c.rx_orientation;
    const arma::uword n_rx = c.n_rx(), n_tx = c.n_tx();
    for (arma::uword s = 0; s < c.n_snap(); ++s)
    {
        const arma::cube &d = c.delay[s];
        arma::cx_cube cf(n_rx, n_tx, nt, arma::fill::zeros);
        arma::cube dl(d.n_rows, d.n_cols, nt, arma::fill::zeros);
        arma::vec ws(nt, arma::fill::zeros);
        for (arma::uword p = 0; p < n; ++p)
            ws[q_of[p]] += c.path_gain[s][p];
        for (arma::uword p = 0; p < n; ++p)
        {
            const arma::uword q = q_of[p];
            cf.slice(q) += c.coeff[s].slice(p);
            dl.slice(q) += (ws[q] > 0.0 ? c.path_gain[s][p] / ws[q] : 1.0 / (double)cnt[q]) * d.slice(p);
        }
        t.coeff.push_back(std::move(cf)), t.delay.push_back(std::move(dl));
    }
    t.par_names = {"tap", "path_type", "cluster"}, t.par_data = {val, t_type, t_clus};
    return t;
}

// One output snapshot: snapshot ia of segment a, or ramp snapshot r between a and b = a + 1 (snapshot ib of b)
struct qd_xf_snap
{
    arma::uword a, ia;
    long long b;
    arma::uword ib, r;
};
} // namespace

quadriga_lib::channel<double> qd_crossfade(const std::vector<const quadriga_lib::channel<double> *> &data,
                                           const std::vector<const quadriga_lib::channel<double> *> &stats,
                                           const std::vector<const quadriga_lib::channel<double> *> *order_stats,
                                           const arma::uvec &trail0, const arma::uvec &order_trail0, const arma::uvec &n_overlap, bool taps)
{
    const arma::uword n_seg = (arma::uword)data.size();
    const double pi = arma::datum::pi;

    // Data in the output form ("taps" from "rays" by summing per tap), path classes
    std::vector<qd_ch> own;
    std::vector<const qd_ch *> D(data);
    if (taps)
        for (arma::uword k = 0; k < n_seg; ++k)
            if (!data[k]->path_gain.empty())
                own.reserve(n_seg), own.push_back(qd_xf_taps(*data[k], k)), D[k] = &own.back();
    std::vector<qd_xf_seg> info(n_seg);
    for (arma::uword k = 0; k < n_seg; ++k)
        info[k] = qd_xf_classify(*D[k], k);

    // Schedules of the transitions (k from k - 1 to k)
    std::vector<qd_xf_sched> sched(n_seg);
    std::vector<std::vector<double>> ramp_w(n_seg);
    for (arma::uword k = 1; k < n_seg; ++k)
    {
        const arma::uword n_r = n_overlap[k];
        if (n_r == 0)
            continue;
        for (arma::uword r = 0; r < n_r; ++r)
            ramp_w[k].push_back(0.5 * (1.0 + std::sin(((double)(r + 1) / (double)(n_r + 1) - 0.5) * pi)));
        const qd_xf_stat sa = qd_xf_stats(*stats[k - 1], k - 1, trail0[k - 1], n_r, info[k - 1].keys), sb = qd_xf_stats(*stats[k], k, 0, n_r, info[k].keys);
        if (order_stats == nullptr)
            sched[k] = qd_xf_schedule(sa, sb, sa, sb, info[k - 1], info[k], ramp_w[k]);
        else
        {
            const qd_xf_stat oa = qd_xf_stats(*(*order_stats)[k - 1], k - 1, order_trail0[k - 1], n_r, info[k - 1].keys),
                             ob = qd_xf_stats(*(*order_stats)[k], k, 0, n_r, info[k].keys);
            sched[k] = qd_xf_schedule(sa, sb, oa, ob, info[k - 1], info[k], ramp_w[k]);
        }
    }

    // Output snapshots
    std::vector<qd_xf_snap> out;
    for (arma::uword k = 0; k < n_seg; ++k)
    {
        const arma::uword S = D[k]->n_snap(), nr = k + 1 < n_seg ? n_overlap[k + 1] : 0;
        for (arma::uword i = n_overlap[k]; i < S - nr; ++i)
            out.push_back({k, i, -1, 0, 0});
        for (arma::uword r = 0; r < nr; ++r)
            out.push_back({k, S - nr + r, (long long)k + 1, r, r});
    }
    const arma::uword n_out = (arma::uword)out.size();

    // Output object: positions and orientations of the old segment
    qd_ch c;
    c.name = data[0]->name;
    c.center_freq = data[0]->center_freq;
    bool has_to = false, has_ro = false;
    for (const qd_ch *s : D)
        has_to = has_to || !s->tx_orientation.is_empty(), has_ro = has_ro || !s->rx_orientation.is_empty();
    c.tx_pos.set_size(3, n_out), c.rx_pos.set_size(3, n_out);
    if (has_to)
        c.tx_orientation.set_size(3, n_out);
    if (has_ro)
        c.rx_orientation.set_size(3, n_out);
    for (arma::uword s = 0; s < n_out; ++s)
    {
        const qd_ch &A = *D[out[s].a];
        c.tx_pos.col(s) = qd_xf_col(A.tx_pos, out[s].ia), c.rx_pos.col(s) = qd_xf_col(A.rx_pos, out[s].ia);
        if (has_to)
            c.tx_orientation.col(s) = qd_xf_col(A.tx_orientation, out[s].ia);
        if (has_ro)
            c.rx_orientation.col(s) = qd_xf_col(A.rx_orientation, out[s].ia);
    }
    const arma::uword n_rx = D[0]->n_rx(), n_tx = D[0]->n_tx();
    c.coeff.resize(n_out), c.delay.resize(n_out);

    // A path of the output: segment, snapshot, path and amplitude scale
    struct src
    {
        const qd_ch *c;
        arma::uword s, p;
        double a;
    };
    // The paths of output snapshot o with their scales (LOS, GR, NLOS of the old segment, NLOS of the new one); a slot per
    // path from 'slot' (taps), weight-0 NLOS paths left out (rays)
    auto paths = [&](const qd_xf_snap &o, std::vector<src> &v, std::vector<long long> &kind)
    {
        v.clear(), kind.clear();
        const qd_ch &A = *D[o.a];
        const qd_xf_seg &ia = info[o.a];
        if (o.b < 0)
        {
            if (ia.los >= 0)
                v.push_back({&A, o.ia, (arma::uword)ia.los, 1.0}), kind.push_back(-1);
            if (ia.gr >= 0)
                v.push_back({&A, o.ia, (arma::uword)ia.gr, 1.0}), kind.push_back(-2);
            for (size_t j = 0; j < ia.nlos.size(); ++j)
                v.push_back({&A, o.ia, ia.nlos[j], 1.0}), kind.push_back((long long)j);
            return;
        }
        const arma::uword kb = (arma::uword)o.b;
        const qd_ch &B = *D[kb];
        const qd_xf_seg &ib = info[kb];
        const qd_xf_sched &S = sched[kb];
        if (ia.los >= 0 || ib.los >= 0)
            v.push_back(S.los_b[o.r] ? src{&B, o.ib, (arma::uword)ib.los, S.los_a[o.r]} : src{&A, o.ia, (arma::uword)ia.los, S.los_a[o.r]}), kind.push_back(-1);
        if (ia.gr >= 0 || ib.gr >= 0)
            v.push_back(S.gr_b[o.r] ? src{&B, o.ib, (arma::uword)ib.gr, S.gr_a[o.r]} : src{&A, o.ia, (arma::uword)ia.gr, S.gr_a[o.r]}), kind.push_back(-2);
        for (size_t j = 0; j < ia.nlos.size(); ++j)
            v.push_back({&A, o.ia, ia.nlos[j], std::sqrt(S.wa[ia.cluster[j]][o.r])}), kind.push_back((long long)j);
        for (size_t j = 0; j < ib.nlos.size(); ++j)
            v.push_back({&B, o.ib, ib.nlos[j], std::sqrt(S.wb[ib.cluster[j]][o.r])}), kind.push_back((long long)(ia.nlos.size() + j));
    };
    std::vector<src> v;
    std::vector<long long> kind;

    if (!taps)
    {
        bool has_len = true, has_pm = true, has_ang = true, has_fbs = true, has_lbs = true;
        for (const qd_ch *s : D)
        {
            const size_t n = (size_t)s->n_snap();
            has_len = has_len && s->path_length.size() == n, has_pm = has_pm && s->polmat.size() == n;
            has_ang = has_ang && s->path_angles.size() == n, has_fbs = has_fbs && s->fbs_pos.size() == n, has_lbs = has_lbs && s->lbs_pos.size() == n;
        }
        c.path_gain.resize(n_out);
        if (has_len)
            c.path_length.resize(n_out);
        if (has_pm)
            c.polmat.resize(n_out);
        if (has_ang)
            c.path_angles.resize(n_out);
        if (has_fbs)
            c.fbs_pos.resize(n_out);
        if (has_lbs)
            c.lbs_pos.resize(n_out);
        for (arma::uword s = 0; s < n_out; ++s)
        {
            const qd_xf_snap &o = out[s];
            if (o.b < 0) // a snapshot of one segment
            {
                const qd_ch &A = *D[o.a];
                c.coeff[s] = A.coeff[o.ia], c.delay[s] = A.delay[o.ia], c.path_gain[s] = A.path_gain[o.ia];
                if (has_len)
                    c.path_length[s] = A.path_length[o.ia];
                if (has_pm)
                    c.polmat[s] = A.polmat[o.ia];
                if (has_ang)
                    c.path_angles[s] = A.path_angles[o.ia];
                if (has_fbs)
                    c.fbs_pos[s] = A.fbs_pos[o.ia];
                if (has_lbs)
                    c.lbs_pos[s] = A.lbs_pos[o.ia];
                continue;
            }
            paths(o, v, kind);
            std::vector<src> u;
            for (size_t i = 0; i < v.size(); ++i)
                if (v[i].a > 0.0 || kind[i] < 0) // LOS and GR are kept, also at zero power
                    u.push_back(v[i]);
            const arma::uword n = (arma::uword)u.size();
            bool flat = true;
            for (const src &x : u)
                flat = flat && x.c->delay[x.s].n_rows == 1 && x.c->delay[x.s].n_cols == 1;
            arma::cx_cube cf(n_rx, n_tx, n);
            arma::cube dl(flat ? 1 : n_rx, flat ? 1 : n_tx, n);
            arma::vec pg(n), len(has_len ? n : 0);
            arma::mat pm(has_pm ? 8 : 0, has_pm ? n : 0), ang(has_ang ? n : 0, has_ang ? 4 : 0), fbs(has_fbs ? 3 : 0, has_fbs ? n : 0),
                lbs(has_lbs ? 3 : 0, has_lbs ? n : 0);
            const arma::uword n_e = n_rx * n_tx, n_d = flat ? 1 : n_e;
            for (arma::uword q = 0; q < n; ++q) // raw copies: a ramp snapshot of "rays" has some hundred paths
            {
                const src &x = u[q];
                const std::complex<double> *a = x.c->coeff[x.s].slice_memptr(x.p);
                std::complex<double> *y = cf.slice_memptr(q);
                double *w = dl.slice_memptr(q);
                for (arma::uword e = 0; e < n_e; ++e)
                    y[e] = x.a * a[e];
                const arma::cube &d = x.c->delay[x.s];
                const bool full = d.n_rows == n_rx && d.n_cols == n_tx;
                for (arma::uword e = 0; e < n_d; ++e)
                    w[e] = d.slice_memptr(x.p)[full ? e : 0];
                pg[q] = x.a * x.a * x.c->path_gain[x.s].at(x.p);
                if (has_len)
                    len[q] = x.c->path_length[x.s].at(x.p);
                for (arma::uword m = 0; has_pm && m < 8; ++m)
                    pm.at(m, q) = x.a * x.c->polmat[x.s].at(m, x.p);
                for (arma::uword m = 0; has_ang && m < 4; ++m)
                    ang.at(q, m) = x.c->path_angles[x.s].at(x.p, m);
                for (arma::uword m = 0; m < 3; ++m)
                {
                    if (has_fbs)
                        fbs.at(m, q) = x.c->fbs_pos[x.s].at(m, x.p);
                    if (has_lbs)
                        lbs.at(m, q) = x.c->lbs_pos[x.s].at(m, x.p);
                }
            }
            c.coeff[s] = std::move(cf), c.delay[s] = std::move(dl), c.path_gain[s] = std::move(pg);
            if (has_len)
                c.path_length[s] = std::move(len);
            if (has_pm)
                c.polmat[s] = std::move(pm);
            if (has_ang)
                c.path_angles[s] = std::move(ang);
            if (has_fbs)
                c.fbs_pos[s] = std::move(fbs);
            if (has_lbs)
                c.lbs_pos[s] = std::move(lbs);
        }
        return c;
    }

    // Taps: slots of the NLOS taps of each segment. A new tap takes the lowest slot of an old tap whose weight is 0 from
    // the first ramp snapshot on at which the new tap has a weight > 0, else a slot that the old segment does not use, else
    // a new slot; new taps in the order of their entry (then of their index)
    std::vector<std::vector<arma::uword>> slot(n_seg);
    arma::uword n_slot = (arma::uword)info[0].nlos.size();
    for (arma::uword j = 0; j < n_slot; ++j)
        slot[0].push_back(j);
    for (arma::uword k = 1; k < n_seg; ++k)
    {
        const qd_xf_seg &ia = info[k - 1], &ib = info[k];
        const arma::uword nr = n_overlap[k], na = (arma::uword)ia.nlos.size(), nb = (arma::uword)ib.nlos.size();
        std::vector<arma::uword> exit_r(na, nr), entry_r(nb, 0);
        for (arma::uword m = 0; m < na; ++m)
            for (arma::uword r = nr; r-- > 0;)
                if (sched[k].wa[ia.cluster[m]][r] == 0.0)
                    exit_r[m] = r;
                else
                    break;
        for (arma::uword j = 0; j < nb; ++j)
        {
            entry_r[j] = nr;
            for (arma::uword r = 0; r < nr; ++r)
                if (sched[k].wb[ib.cluster[j]][r] > 0.0)
                {
                    entry_r[j] = r;
                    break;
                }
        }
        std::vector<arma::uword> ord(nb);
        for (arma::uword j = 0; j < nb; ++j)
            ord[j] = j;
        std::stable_sort(ord.begin(), ord.end(), [&](arma::uword x, arma::uword y) { return entry_r[x] < entry_r[y]; });
        std::vector<char> used(n_slot, 0), taken(n_slot, 0);
        for (arma::uword m = 0; m < na; ++m)
            used[slot[k - 1][m]] = 1;
        slot[k].assign(nb, 0);
        for (arma::uword j : ord)
        {
            long long best = -1;
            for (arma::uword m = 0; m < na; ++m)
                if (!taken[slot[k - 1][m]] && exit_r[m] <= entry_r[j] && (best < 0 || slot[k - 1][m] < (arma::uword)best))
                    best = (long long)slot[k - 1][m];
            for (arma::uword s = 0; best < 0 && s < n_slot; ++s)
                if (!used[s] && !taken[s])
                    best = (long long)s;
            if (best < 0)
            {
                best = (long long)n_slot++;
                used.push_back(0), taken.push_back(0);
            }
            taken[(arma::uword)best] = 1, slot[k][j] = (arma::uword)best;
        }
    }

    // Slots: LOS, GR (if a segment has them), then the NLOS slots; NLOS slots without power are removed
    bool any_los = false, any_gr = false, flat_delay = true;
    for (const qd_xf_seg &g : info)
        any_los = any_los || g.los >= 0, any_gr = any_gr || g.gr >= 0;
    for (const qd_ch *s : D)
        for (const arma::cube &d : s->delay)
            flat_delay = flat_delay && d.n_rows == 1 && d.n_cols == 1;
    const arma::uword s_gr = any_los ? 1 : 0, n_det = s_gr + (any_gr ? 1 : 0), n_all = n_det + n_slot;
    std::vector<char> power(n_slot, 0);
    for (arma::uword s = 0; s < n_out; ++s)
    {
        const qd_xf_snap &o = out[s];
        arma::cx_cube cf(n_rx, n_tx, n_all, arma::fill::zeros);
        arma::cube dl(flat_delay ? 1 : n_rx, flat_delay ? 1 : n_tx, n_all, arma::fill::zeros);
        paths(o, v, kind);
        const arma::uword na = (arma::uword)info[o.a].nlos.size();
        for (size_t i = 0; i < v.size(); ++i)
        {
            const src &x = v[i];
            if (x.a == 0.0)
                continue;
            const arma::uword q = kind[i] == -1 ? 0 : (kind[i] == -2 ? s_gr : n_det + ((arma::uword)kind[i] < na ? slot[o.a][(arma::uword)kind[i]] : slot[(arma::uword)o.b][(arma::uword)kind[i] - na]));
            const std::complex<double> *a = x.c->coeff[x.s].slice_memptr(x.p);
            std::complex<double> *y = cf.slice_memptr(q);
            for (arma::uword e = 0; e < n_rx * n_tx; ++e)
                y[e] = x.a * a[e];
            const arma::cube &d = x.c->delay[x.s];
            if (flat_delay || (d.n_rows == n_rx && d.n_cols == n_tx))
                dl.slice(q) = d.slice(x.p);
            else
                dl.slice(q).fill(d(0, 0, x.p));
        }
        // Slots without power take the smallest delay of the taps with power, a delay valid in any delay form
        std::vector<char> on(n_all, 0);
        for (arma::uword q = 0; q < n_all; ++q)
        {
            const std::complex<double> *a = cf.slice_memptr(q);
            for (arma::uword e = 0; e < n_rx * n_tx && !on[q]; ++e)
                on[q] = a[e] != 0.0;
            if (q >= n_det && on[q])
                power[q - n_det] = 1;
        }
        arma::mat d_min(dl.n_rows, dl.n_cols, arma::fill::value(arma::datum::inf));
        for (arma::uword q = 0; q < n_all; ++q)
            if (on[q])
                d_min = arma::min(d_min, dl.slice(q));
        if (d_min.is_finite())
            for (arma::uword q = 0; q < n_all; ++q)
                if (!on[q])
                    dl.slice(q) = d_min;
        c.coeff[s] = std::move(cf), c.delay[s] = std::move(dl);
    }
    std::vector<arma::uword> keep;
    for (arma::uword q = 0; q < n_all; ++q)
        if (q < n_det || power[q - n_det])
            keep.push_back(q);
    if (keep.size() != n_all)
        for (arma::uword s = 0; s < n_out; ++s)
        {
            auto keep_slices = [&](auto &y)
            {
                std::decay_t<decltype(y)> z(y.n_rows, y.n_cols, keep.size());
                for (size_t q = 0; q < keep.size(); ++q)
                    z.slice(q) = y.slice(keep[q]);
                y = std::move(z);
            };
            keep_slices(c.coeff[s]), keep_slices(c.delay[s]);
        }
    return c;
}

// Link-level channel models of TR 38.901 clause 7.7 and TR 38.811 clause 6.9 (CDL and TDL): model tables and the
// table of a call

// ---- Model tables of TR 38.901 v19.5.0 ----
// Each row: normalized delay, power in [dB], AOD, AOA, ZOD, ZOA in [deg]. The TDL tables 7.7.2-1 to 7.7.2-5 have the
// same rows (delays, powers, LOS row) as the CDL tables, except the last delay of TDL-E (see qd_link_level_get_table).

// Table 7.7.1-1, CDL-A
static const double qd_cdl_a[23][6] = {
    {0, -13.4, -178.1, 51.3, 50.2, 125.4},
    {0.3819, 0, -4.2, -152.7, 93.2, 91.3},
    {0.4025, -2.2, -4.2, -152.7, 93.2, 91.3},
    {0.5868, -4, -4.2, -152.7, 93.2, 91.3},
    {0.461, -6, 90.2, 76.6, 122, 94},
    {0.5375, -8.2, 90.2, 76.6, 122, 94},
    {0.6708, -9.9, 90.2, 76.6, 122, 94},
    {0.575, -10.5, 121.5, -1.8, 150.2, 47.1},
    {0.7618, -7.5, -81.7, -41.9, 55.2, 56},
    {1.5375, -15.9, 158.4, 94.2, 26.4, 30.1},
    {1.8978, -6.6, -83, 51.9, 126.4, 58.8},
    {2.2242, -16.7, 134.8, -115.9, 171.6, 26},
    {2.1718, -12.4, -153, 26.6, 151.4, 49.2},
    {2.4942, -15.2, -172, 76.6, 157.2, 143.1},
    {2.5119, -10.8, -129.9, -7, 47.2, 117.4},
    {3.0582, -11.3, -136, -23, 40.4, 122.7},
    {4.081, -12.7, 165.4, -47.2, 43.3, 123.2},
    {4.4579, -16.2, 148.4, 110.4, 161.8, 32.6},
    {4.5695, -18.3, 132.7, 144.5, 10.8, 27.2},
    {4.7966, -18.9, -118.6, 155.3, 16.7, 15.2},
    {5.0066, -16.6, -154.1, 102, 171.7, 146},
    {5.3043, -19.9, 126.5, -151.8, 22.7, 150.7},
    {9.6586, -29.7, -56.2, 55.2, 144.9, 156.1},
};

// Table 7.7.1-2, CDL-B
static const double qd_cdl_b[23][6] = {
    {0, 0, 9.3, -173.3, 105.8, 78.9},
    {0.1072, -2.2, 9.3, -173.3, 105.8, 78.9},
    {0.2155, -4, 9.3, -173.3, 105.8, 78.9},
    {0.2095, -3.2, -34.1, 125.5, 115.3, 63.3},
    {0.287, -9.8, -65.4, -88, 119.3, 59.9},
    {0.2986, -1.2, -11.4, 155.1, 103.2, 67.5},
    {0.3752, -3.4, -11.4, 155.1, 103.2, 67.5},
    {0.5055, -5.2, -11.4, 155.1, 103.2, 67.5},
    {0.3681, -7.6, -67.2, -89.8, 118.2, 82.6},
    {0.3697, -3, 52.5, 132.1, 102, 66.3},
    {0.57, -8.9, -72, -83.6, 100.4, 61.6},
    {0.5283, -9, 74.3, 95.3, 98.3, 58},
    {1.1021, -4.8, -52.2, 103.7, 103.4, 78.2},
    {1.2756, -5.7, -50.5, -87.8, 102.5, 82},
    {1.5474, -7.5, 61.4, -92.5, 101.4, 62.4},
    {1.7842, -1.9, 30.6, -139.1, 103, 78},
    {2.0169, -7.6, -72.5, -90.6, 100, 60.9},
    {2.8294, -12.2, -90.6, 58.6, 115.2, 82.9},
    {3.0219, -9.8, -77.6, -79, 100.5, 60.8},
    {3.6187, -11.4, -82.6, 65.8, 119.6, 57.3},
    {4.1067, -14.9, -103.6, 52.7, 118.7, 59.9},
    {4.279, -9.2, 75.6, 88.7, 117.8, 60.1},
    {4.7834, -11.3, -77.6, -60.4, 115.7, 62.3},
};

// Table 7.7.1-3, CDL-C
static const double qd_cdl_c[24][6] = {
    {0, -4.4, -46.6, -101, 97.2, 87.6},
    {0.2099, -1.2, -22.8, 120, 98.6, 72.1},
    {0.2219, -3.5, -22.8, 120, 98.6, 72.1},
    {0.2329, -5.2, -22.8, 120, 98.6, 72.1},
    {0.2176, -2.5, -40.7, -127.5, 100.6, 70.1},
    {0.6366, 0, 0.3, 170.4, 99.2, 75.3},
    {0.6448, -2.2, 0.3, 170.4, 99.2, 75.3},
    {0.656, -3.9, 0.3, 170.4, 99.2, 75.3},
    {0.6584, -7.4, 73.1, 55.4, 105.2, 67.4},
    {0.7935, -7.1, -64.5, 66.5, 95.3, 63.8},
    {0.8213, -10.7, 80.2, -48.1, 106.1, 71.4},
    {0.9336, -11.1, -97.1, 46.9, 93.5, 60.5},
    {1.2285, -5.1, -55.3, 68.1, 103.7, 90.6},
    {1.3083, -6.8, -64.3, -68.7, 104.2, 60.1},
    {2.1704, -8.7, -78.5, 81.5, 93, 61},
    {2.7105, -13.2, 102.7, 30.7, 104.2, 100.7},
    {4.2589, -13.9, 99.2, -16.4, 94.9, 62.3},
    {4.6003, -13.9, 88.8, 3.8, 93.1, 66.7},
    {5.4902, -15.8, -101.9, -13.7, 92.2, 52.9},
    {5.6077, -17.1, 92.2, 9.7, 106.7, 61.8},
    {6.3065, -16, 93.3, 5.6, 93, 51.9},
    {6.6374, -15.7, 106.6, 0.7, 92.9, 61.7},
    {7.0427, -21.6, 119.5, -21.9, 105.2, 58},
    {8.6523, -22.8, -123.8, 33.6, 107.8, 57},
};

// Table 7.7.1-4, CDL-D (row 0: LOS)
static const double qd_cdl_d[14][6] = {
    {0, -0.2, 0, -180, 98.5, 81.5},
    {0, -13.5, 0, -180, 98.5, 81.5},
    {0.035, -18.8, 89.2, 89.2, 85.5, 86.9},
    {0.612, -21, 89.2, 89.2, 85.5, 86.9},
    {1.363, -22.8, 89.2, 89.2, 85.5, 86.9},
    {1.405, -17.9, 13, 163, 97.5, 79.4},
    {1.804, -20.1, 13, 163, 97.5, 79.4},
    {2.596, -21.9, 13, 163, 97.5, 79.4},
    {1.775, -22.9, 34.6, -137, 98.5, 78.2},
    {4.042, -27.8, -64.5, 74.5, 88.4, 73.6},
    {7.937, -23.6, -32.9, 127.7, 91.3, 78.3},
    {9.424, -24.8, 52.6, -119.6, 103.8, 87},
    {9.708, -30, -132.1, -9.1, 80.3, 70.6},
    {12.525, -27.7, 77.2, -83.8, 86.5, 72.9},
};

// Table 7.7.1-5, CDL-E (row 0: LOS)
static const double qd_cdl_e[15][6] = {
    {0, -0.03, 0, -180, 99.6, 80.4},
    {0, -22.03, 0, -180, 99.6, 80.4},
    {0.5133, -15.8, 57.5, 18.2, 104.2, 80.4},
    {0.544, -18.1, 57.5, 18.2, 104.2, 80.4},
    {0.563, -19.8, 57.5, 18.2, 104.2, 80.4},
    {0.544, -22.9, -20.1, 101.8, 99.4, 80.8},
    {0.7112, -22.4, 16.2, 112.9, 100.8, 86.3},
    {1.9092, -18.6, 9.3, -155.5, 98.8, 82.7},
    {1.9293, -20.8, 9.3, -155.5, 98.8, 82.7},
    {1.9589, -22.6, 9.3, -155.5, 98.8, 82.7},
    {2.6426, -22.3, 19, -143.3, 100.8, 82.9},
    {3.7136, -25.6, 32.7, -94.7, 96.4, 88},
    {5.4524, -20.2, 0.5, 147, 98.9, 81},
    {12.0034, -29.8, 55.9, -36.2, 95.6, 88.6},
    {20.6419, -29.2, 57.6, -26, 104.6, 78.3},
};

// ---- Model tables of TR 38.811 v15.4.0 (NTN) ----
// Tables 6.9.1-1 to 6.9.1-4 (NTN-CDL) in the same form; Tables 6.9.2-1 to 6.9.2-4 (NTN-TDL) have the same rows. The
// tables hold a satellite elevation of 50 deg: all departures at AOD 0 and ZOD 140 = 90 + 50 deg (clause 6.9.1, eq.
// 6.9-1; its text says the tables give ZODs of 190 deg, which they do not). The departure spreads c_ASD and c_ZSD are 0.

// Table 6.9.1-1, NTN-CDL-A
static const double qd_ntn_cdl_a[3][6] = {
    {0, 0, 0, 178.8, 140, 35.6},
    {1.0811, -4.675, 0, -115.7, 140, 22.9},
    {2.8416, -6.482, 0, 111.5, 140, 127.4},
};

// Table 6.9.1-2, NTN-CDL-B
static const double qd_ntn_cdl_b[4][6] = {
    {0, 0, 0, -174.6, 140, 42.2},
    {0.7249, -1.973, 0, 144.9, 140, 63.4},
    {0.7410, -4.332, 0, -119.8, 140, 89.7},
    {5.7392, -11.914, 0, -88.8, 140, 174.1},
};

// Table 6.9.1-3, NTN-CDL-C (row 0: LOS)
static const double qd_ntn_cdl_c[3][6] = {
    {0, -0.394, 0, -180, 140, 40},
    {0, -10.618, 0, -180, 140, 40},
    {14.8124, -23.373, 0, -75.9, 140, 87.1},
};

// Table 6.9.1-4, NTN-CDL-D (row 0: LOS)
static const double qd_ntn_cdl_d[4][6] = {
    {0, -0.284, 0, -180, 140, 40},
    {0, -11.991, 0, -180, 140, 40},
    {0.5596, -9.887, 0, -135.4, 140, 146.2},
    {7.3340, -16.771, 0, -121.5, 140, 136.0},
};

struct qd_ll_model
{
    bool ntn;        // NTN model of TR 38.811 ("NTN-CDL-A", ...)
    char letter;
    const double (*row)[6];
    arma::uword n_row;
    bool los;        // Row 0 is the LOS path (specular component)
    double width[4]; // Cluster parameters c_ASD, c_ASA, c_ZSD, c_ZSA in [deg]
    double xpr_dB;   // Cluster XPR in [dB]
};

static const qd_ll_model qd_ll_models[9] = {
    {false, 'A', qd_cdl_a, 23, false, {5.0, 11.0, 3.0, 3.0}, 10.0},
    {false, 'B', qd_cdl_b, 23, false, {10.0, 22.0, 3.0, 7.0}, 8.0},
    {false, 'C', qd_cdl_c, 24, false, {2.0, 15.0, 3.0, 7.0}, 7.0},
    {false, 'D', qd_cdl_d, 14, true, {5.0, 8.0, 3.0, 3.0}, 11.0},
    {false, 'E', qd_cdl_e, 15, true, {5.0, 11.0, 3.0, 7.0}, 8.0},
    {true, 'A', qd_ntn_cdl_a, 3, false, {0.0, 15.0, 0.0, 7.0}, 10.0},
    {true, 'B', qd_ntn_cdl_b, 4, false, {0.0, 15.0, 0.0, 7.0}, 10.0},
    {true, 'C', qd_ntn_cdl_c, 3, true, {0.0, 11.0, 0.0, 7.0}, 16.0},
    {true, 'D', qd_ntn_cdl_d, 4, true, {0.0, 11.0, 0.0, 7.0}, 16.0}};

// ---- Fixed TDL profiles of the 3GPP test specifications ----
// Each row: delay in [ns], power in [dB], as printed. They are used as they are: no delay scaling and no K-factor, and
// they have no angles. The first tap of TDLD30, TDLD10 and NTN-TDLC5 (Ricean in the TS) is stored as a LOS row and a
// fading row.

// TS 38.101-4 v19.4.0, Table B.2.1.1-2 (FR1); Table B.2.1.2-2 (FR2) prints the same values
static const double qd_tdla30[12][2] = {
    {0, -15.5}, {10, 0}, {15, -5.1}, {20, -5.1}, {25, -9.6}, {50, -8.2}, {65, -13.1}, {75, -11.5}, {105, -11},
    {135, -16.2}, {150, -16.6}, {290, -26.2}};

// TS 38.101-4 v19.4.0, Table B.2.1.1-3
static const double qd_tdlb100[12][2] = {
    {0, 0}, {10, -2.2}, {20, -0.6}, {30, -0.6}, {35, -0.3}, {45, -1.2}, {55, -5.9}, {120, -2.2}, {170, -0.8},
    {245, -6.3}, {330, -7.5}, {480, -7.1}};

// TS 38.101-4 v19.4.0, Table B.2.1.1-4
static const double qd_tdlc300[12][2] = {
    {0, -6.9}, {65, 0}, {70, -7.7}, {190, -2.5}, {195, -2.4}, {200, -9.9}, {240, -8}, {325, -6.6}, {520, -7.1},
    {1045, -13}, {1510, -14.2}, {2595, -16}};

// TS 38.101-4 v19.4.0, Table B.2.1.2-3
static const double qd_tdlc60[12][2] = {
    {0, -7.8}, {15, -0.3}, {40, 0}, {50, -8.9}, {55, -14.5}, {75, -8.5}, {80, -10.2}, {130, -12.1}, {210, -13.9},
    {300, -15.2}, {360, -16.9}, {520, -19.4}};

// TS 38.101-4 v19.4.0, Table B.2.1.1-5 (FR1); Table B.2.1.2-4 (FR2) prints the same values. Row 0: LOS
static const double qd_tdld30[11][2] = {
    {0, -0.2}, {0, -12.4}, {20, -21}, {40, -16.7}, {55, -18.3}, {80, -21.9}, {120, -27.8}, {240, -23.6}, {285, -24.8},
    {290, -30}, {375, -27.6}};

// TS 38.101-4 v19.4.0, Table B.2.1.2-5
static const double qd_tdla10[16][2] = {
    {0, -16.1}, {4, 0}, {6, -4}, {8, -10.2}, {16, -18.6}, {18, -9.3}, {22, -13.7}, {24, -17.9}, {26, -13.5},
    {30, -14}, {40, -15.4}, {44, -18.9}, {46, -21}, {48, -21.6}, {50, -19.3}, {96, -25.9}};

// TS 38.101-4 v19.4.0, Table B.2.1.2-6. Row 0: LOS. Tap 3 (row 3) is -16.7 dB as in TS 38.101-4; TS 38.104 v19.6.0
// Table G.2.1.2-4 prints -16.75 dB
static const double qd_tdld10[11][2] = {
    {0, -0.2}, {0, -12.4}, {6, -21.1}, {14, -16.7}, {18, -18.3}, {26, -22}, {40, -27.9}, {80, -23.7}, {94, -24.9},
    {98, -30}, {126, -27.7}};

// TS 36.101 v19.6.0, Table B.2.1-2, Extended Pedestrian A
static const double qd_epa[7][2] = {
    {0, 0}, {30, -1}, {70, -2}, {90, -3}, {110, -8}, {190, -17.2}, {410, -20.8}};

// TS 36.101 v19.6.0, Table B.2.1-3, Extended Vehicular A
static const double qd_eva[9][2] = {
    {0, 0}, {30, -1.5}, {150, -1.4}, {310, -3.6}, {370, -0.6}, {710, -9.1}, {1090, -7}, {1730, -12}, {2510, -16.9}};

// TS 36.101 v19.6.0, Table B.2.1-4, Extended Typical Urban
static const double qd_etu[9][2] = {
    {0, -1}, {50, -1}, {120, -1}, {200, 0}, {230, 0}, {500, 0}, {1600, -3}, {2300, -5}, {5000, -7}};

// TS 38.101-5 v20.1.0, Table B.2.1-2, derived from NTN-TDL-A of TR 38.811; TS 38.108 v20.0.0 Table D.2.1.1-2 and
// TS 38.181 v19.4.0 Table G.2.1.1-2 print the same values. Their derivation steps (TS 38.108 D.2.1, TS 38.181 G.2.1)
// cite clause 7.7.2 of TR 38.901 for the delay scaling, which is clause 7.7.3
static const double qd_ntn_tdla100[3][2] = {{0, 0}, {110, -4.7}, {285, -6.5}};

// TS 38.101-5 v20.1.0, Table B.2.1-3, derived from NTN-TDL-C; TS 38.108 Tables D.2.1.1-3 and D.2.1.2-2 and TS 38.181
// Tables G.2.1.1-3 and G.2.1.2-2 print the same values. Row 0: LOS. TS 38.181 notes K = 8.05 dB for the first tap; the
// printed powers give 8.30 dB for the first tap and 8.07 dB over all fading power
static const double qd_ntn_tdlc5[3][2] = {{0, -0.6}, {0, -8.9}, {60, -21.5}};

struct qd_ll_profile
{
    const char *name;
    const double (*row)[2];
    arma::uword n_row;
    bool los; // Row 0 is the LOS path
};

static const qd_ll_profile qd_ll_profiles[12] = {
    {"TDLA30", qd_tdla30, 12, false}, {"TDLB100", qd_tdlb100, 12, false}, {"TDLC300", qd_tdlc300, 12, false},
    {"TDLC60", qd_tdlc60, 12, false}, {"TDLD30", qd_tdld30, 11, true}, {"TDLA10", qd_tdla10, 16, false},
    {"TDLD10", qd_tdld10, 11, true}, {"EPA", qd_epa, 7, false}, {"EVA", qd_eva, 9, false}, {"ETU", qd_etu, 9, false},
    {"NTN-TDLA100", qd_ntn_tdla100, 3, false}, {"NTN-TDLC5", qd_ntn_tdlc5, 3, true}};

// Widths {azimuth, elevation} in [deg] of a beam input; 0 = no beam
static inline void qd_ll_beam_widths(const arma::vec &b, const char *name, double &w_az, double &w_el)
{
    w_az = 0.0, w_el = 0.0;
    if (b.n_elem == 0)
        return;
    if (b.n_elem > 2 || !b.is_finite() || arma::any(b <= 0.0))
        throw std::invalid_argument("Input '" + std::string(name) + "' must be empty or hold 1 or 2 finite widths > 0 in [deg].");
    w_az = b[0], w_el = b[b.n_elem - 1];
}

// Copies a tuple input of at most 4 values to x, missing values as NaN; 'list' names the entries in the message
static inline void qd_ll_tuple4(const arma::vec &v, const char *name, const char *list, double x[4])
{
    if (v.n_elem > 4)
        throw std::invalid_argument("Input '" + std::string(name) + "' must have at most 4 entries: " + list + ".");
    for (arma::uword k = 0; k < 4; ++k)
        x[k] = k < v.n_elem ? v[k] : arma::datum::nan;
}

static inline std::string qd_ll_num(double x) { return qd_num::format_message(x, 6); } // For messages

// Power-weighted mean phasor of the angles x * a [deg], normalized by the total power: its argument is the mean angle
// of Annex A.4, its magnitude r gives the angular spread of Annex A.3, sqrt(-2 ln r), in [rad]
static inline std::complex<double> qd_ll_phasor(const arma::vec &a, const arma::vec &p, double x)
{
    const double d = x * arma::datum::pi / 180.0;
    std::complex<double> z = 0.0;
    for (arma::uword i = 0; i < a.n_elem; ++i)
        z += p[i] * std::polar(1.0, d * a[i]);
    return z / arma::accu(p);
}

static inline double qd_ll_mean(const arma::vec &a, const arma::vec &p) // Annex A.4, [deg]
{
    return std::arg(qd_ll_phasor(a, p, 1.0)) * 180.0 / arma::datum::pi;
}

static inline double qd_ll_spread(const arma::vec &a, const arma::vec &p, double x) // Annex A.3 / eq. A-6, [deg]
{
    const double r = std::min(1.0, std::abs(qd_ll_phasor(a, p, x))); // r may pass 1 by rounding
    return std::sqrt(-2.0 * std::log(r)) * 180.0 / arma::datum::pi;
}

// Scale factor s of Annex A.5: the smallest x >= 0 with AS(x) = target (eq. A-6), for the centered angles d [deg].
// AS(x) is not monotonic, so a plain bisection may find a later crossing or none. Instead, x is sampled in steps of
// 0.002, and the first step that reaches the target is refined by bisection. The search ends at x = 60 (Table
// 7.7.5.1-1 needs up to 27.3, other K-factors more); then -1 is returned, with the largest spread found in as_max.
static inline double qd_ll_scale_factor(const arma::vec &d, const arma::vec &p, double target, double &as_max)
{
    as_max = 0.0;
    if (target == 0.0)
        return 0.0;
    const double step = 0.002;
    for (int i = 1; i <= 30000; ++i)
    {
        const double as = qd_ll_spread(d, p, i * step);
        as_max = std::max(as_max, as);
        if (as < target)
            continue;
        double lo = (i - 1) * step, hi = i * step;
        for (int j = 0; j < 60; ++j)
        {
            const double mid = 0.5 * (lo + hi);
            (qd_ll_spread(d, p, mid) < target ? lo : hi) = mid;
        }
        return hi;
    }
    return -1.0;
}

// Sets the power of the rows outside a beam to 0: each row direction (cluster angles in [deg], columns c_az and c_el
// of 'angles') is turned into the frame of the beam (heading = azimuth, tilt = -elevation, bank = 0), and the row is
// inside if both local angles are within half the widths (with a tolerance of 1e-9 rad), edges included (eq. 7.7-3)
// - An elevation beyond +-90 deg needs no fold: the frame of the folded direction differs by a 180 deg roll about the
//   beam axis, which maps the local angles (a, e) to (-a, -e), and the mask uses only their absolute values
static inline void qd_ll_beam_mask(const arma::mat &angles, arma::uword c_az, arma::uword c_el, double az, double el,
                                   double w_az, double w_el, arma::vec &power)
{
    const double d = arma::datum::pi / 180.0, tol = 1e-9;
    const double lim_az = 0.5 * w_az * d + tol, lim_el = 0.5 * w_el * d + tol; // 360 and 180 deg set no limit
    const double O[3] = {0.0, -el * d, az * d};
    double R[9]; // Columns: beam axes in the global frame
    qd_rotation_matrix(O, R);
    for (arma::uword i = 0; i < power.n_elem; ++i)
    {
        const double a = angles(i, c_az) * d, e = angles(i, c_el) * d;
        const double v[3] = {std::cos(e) * std::cos(a), std::cos(e) * std::sin(a), std::sin(e)};
        const double x = R[0] * v[0] + R[1] * v[1] + R[2] * v[2];
        const double y = R[3] * v[0] + R[4] * v[1] + R[5] * v[2];
        const double z = R[6] * v[0] + R[7] * v[1] + R[8] * v[2];
        const double zc = z > 1.0 ? 1.0 : (z < -1.0 ? -1.0 : z); // z may pass +-1 by rounding
        const double la = std::atan2(y, x), le = std::asin(zc);
        if (std::abs(la) > lim_az || std::abs(le) > lim_el)
            power[i] = 0.0;
    }
}

qd_link_level_table qd_link_level_get_table(const std::string &model, bool tdl, const arma::vec &ds_kf,
                                            const arma::vec &tx_beam_deg, const arma::vec &rx_beam_deg,
                                            const arma::vec &beam_dir_deg, const arma::vec &spread_deg,
                                            const arma::vec &mean_deg, const arma::vec &window, bool normalize,
                                            bool keep_los, bool scale_rays)
{
    const double nan = arma::datum::nan, inf = arma::datum::inf;

    // Model: a TR model (TR 38.901 or, with "NTN-", TR 38.811), or for TDL a fixed profile
    const std::string prefix = tdl ? "TDL-" : "CDL-";
    const qd_ll_model *m = nullptr;
    const qd_ll_profile *f = nullptr;
    std::string names;
    for (const qd_ll_model &x : qd_ll_models)
    {
        const std::string name = (x.ntn ? "NTN-" : "") + prefix + x.letter;
        m = model == name ? &x : m;
        names += (names.empty() ? "'" : ", '") + name + "'";
    }
    if (tdl)
        for (const qd_ll_profile &x : qd_ll_profiles)
        {
            f = model == x.name ? &x : f;
            names += ", '" + std::string(x.name) + "'";
        }
    if (m == nullptr && f == nullptr)
        throw std::invalid_argument("Input 'model' must be one of " + names + ".");
    const bool los = f ? f->los : m->los, ntn = m && m->ntn;

    // Beams act on TDL models only, angle scaling on CDL models only; the two never meet
    if (!tdl && (tx_beam_deg.n_elem != 0 || rx_beam_deg.n_elem != 0 || beam_dir_deg.n_elem != 0))
        throw std::logic_error("Beams apply to TDL models only.");
    if (tdl && (spread_deg.n_elem != 0 || mean_deg.n_elem != 0 || keep_los || scale_rays))
        throw std::logic_error("Angle scaling applies to CDL models only.");

    // ds_kf = {ds, kf_dB}; NaN or missing = model default
    if (ds_kf.n_elem > 2)
        throw std::invalid_argument("Input 'ds_kf' must have at most 2 entries: {ds, kf_dB}.");
    double ds = ds_kf.n_elem > 0 ? ds_kf[0] : nan;
    const double kf_dB = ds_kf.n_elem > 1 ? ds_kf[1] : nan;
    if (f && !std::isnan(ds))
        throw std::invalid_argument("Input 'ds_kf' must not set 'ds' for '" + model + "', which keeps its printed delays.");
    if (f && !std::isnan(kf_dB))
        throw std::invalid_argument("Input 'ds_kf' must not set 'kf_dB' for '" + model + "', which keeps its printed powers.");
    ds = std::isnan(ds) ? 100.0e-9 : ds;
    if (!std::isfinite(ds) || ds <= 0.0)
        throw std::invalid_argument("Input 'ds_kf' must hold a finite delay spread 'ds' > 0, or NaN.");
    if (ds > 1.0e-4)
        throw std::invalid_argument("Input 'ds_kf' must give 'ds' in s, at most 1e-4, e.g. 300e-9.");
    if (!std::isnan(kf_dB) && !los)
        throw std::invalid_argument("Input 'ds_kf' must not set 'kf_dB' for '" + model + "', which has no LOS path.");

    // Angle inputs: spreads {ASD, ASA, ESD, ESA} and means {AOD, AOA, EOD, EOA} in [deg]; NaN or missing = not given
    double spread[4], mean[4];
    qd_ll_tuple4(spread_deg, "spread_deg", "{ASD, ASA, ESD, ESA}", spread);
    for (double x : spread)
        if (!std::isnan(x) && (!std::isfinite(x) || x < 0.0))
            throw std::invalid_argument("Input 'spread_deg' must hold finite values >= 0 in [deg], or NaN.");
    qd_ll_tuple4(mean_deg, "mean_deg", "{AOD, AOA, EOD, EOA}", mean);
    for (double x : mean)
        if (std::isinf(x))
            throw std::invalid_argument("Input 'mean_deg' must hold finite values in [deg], or NaN.");
    if (keep_los && !los)
        throw std::invalid_argument("Flag 'keeplos' cannot be set for '" + model + "', which has no LOS path.");
    if (keep_los && !(std::isnan(mean[0]) && std::isnan(mean[1]) && (ntn || std::isnan(mean[2])) && std::isnan(mean[3])))
        throw std::invalid_argument("Flag 'keeplos' and input 'mean_deg' cannot be combined: 'keeplos' keeps the LOS direction.");
    if (ntn && !std::isnan(mean[2]) && !(mean[2] >= -90.0 && mean[2] < 0.0)) // NTN: EOD = minus the satellite elevation
        throw std::invalid_argument("Input 'mean_deg' must hold an EOD in [-90, 0) deg for '" + model +
                                    "': minus the satellite elevation, which must be in (0, 90] deg.");

    // Window
    if (window.n_elem != 0 && (window.n_elem != 2 || !window.is_finite() || window[0] < 0.0 || window[0] > window[1]))
        throw std::invalid_argument("Input 'window' must be empty or hold 2 finite values {start, end} in [s] with 0 <= start <= end.");

    // Beams and their directions {AOD, AOA, EOD, EOA}; NaN or missing = strongest row; the fixed profiles have no angles
    for (const auto &b : {std::make_pair(&tx_beam_deg, "tx_beam_deg"), std::make_pair(&rx_beam_deg, "rx_beam_deg"),
                          std::make_pair(&beam_dir_deg, "beam_dir_deg")})
        if (f && std::any_of(b.first->begin(), b.first->end(), [](double x) { return !std::isnan(x); }))
            throw std::invalid_argument("Input '" + std::string(b.second) + "' must be empty for '" + model + "', which has no angles.");
    double tx_az, tx_el, rx_az, rx_el, dir[4];
    qd_ll_beam_widths(tx_beam_deg, "tx_beam_deg", tx_az, tx_el);
    qd_ll_beam_widths(rx_beam_deg, "rx_beam_deg", rx_az, rx_el);
    qd_ll_tuple4(beam_dir_deg, "beam_dir_deg", "{AOD, AOA, EOD, EOA}", dir);
    for (double x : dir)
        if (std::isinf(x))
            throw std::invalid_argument("Input 'beam_dir_deg' must hold finite values or NaN.");
    if (std::isnan(dir[0]) != std::isnan(dir[2]))
        throw std::invalid_argument("Input 'beam_dir_deg' must give AOD and EOD together.");
    if (std::isnan(dir[1]) != std::isnan(dir[3]))
        throw std::invalid_argument("Input 'beam_dir_deg' must give AOA and EOA together.");
    if (!std::isnan(dir[0]) && tx_az == 0.0)
        throw std::invalid_argument("Input 'beam_dir_deg' gives a Tx direction, but 'tx_beam_deg' is empty.");
    if (!std::isnan(dir[1]) && rx_az == 0.0)
        throw std::invalid_argument("Input 'beam_dir_deg' gives an Rx direction, but 'rx_beam_deg' is empty.");

    // Table as printed; elevation = 90 deg - zenith angle. Fixed profiles: delays in [ns], divided by 1e9 so that a
    // printed delay equals the value typed in seconds (e.g. as a window limit); no angles (NaN), widths 0
    const arma::uword n = f ? f->n_row : m->n_row;
    qd_link_level_table t;
    t.type.set_size(n), t.delay.set_size(n), t.power.set_size(n), t.angles.set_size(n, 4);
    t.los_model = los;
    if (f)
    {
        for (arma::uword i = 0; i < n; ++i)
        {
            t.type[i] = (los && i == 0) ? 0 : 2;
            t.delay[i] = f->row[i][0] / 1.0e9, t.power[i] = std::pow(10.0, 0.1 * f->row[i][1]);
        }
        t.angles.fill(nan), t.width.zeros(4);
    }
    else
    {
        for (arma::uword i = 0; i < n; ++i)
        {
            const double *r = m->row[i];
            t.type[i] = (los && i == 0) ? 0 : 2;
            t.delay[i] = r[0], t.power[i] = std::pow(10.0, 0.1 * r[1]);
            t.angles(i, 0) = r[2], t.angles(i, 1) = r[3], t.angles(i, 2) = 90.0 - r[4], t.angles(i, 3) = 90.0 - r[5];
        }
        // TR 38.901 prints the last delay of E as 20.6419 in Table 7.7.1-5 (CDL) and as 20.6519 in Table 7.7.2-5 (TDL)
        if (tdl && m->letter == 'E')
            t.delay[n - 1] = 20.6519;
        t.width = arma::vec(m->width, 4), t.xpr_dB = m->xpr_dB;
    }

    // K-factor (eq. 7.7.6-1): the fading powers change by K_model - K in dB, the LOS power stays. If one side is at
    // most 2^-53 times the other (|K| >= 10 log10 2^53 = 159.5 dB), it is set to 0. With normalize, the common factor of
    // the fading powers drops out, so they keep the table values when the LOS is removed.
    if (!std::isnan(kf_dB))
    {
        const double limit_dB = 530.0 * std::log10(2.0);
        const double k_model = 10.0 * std::log10(t.power[0] / (arma::accu(t.power) - t.power[0]));
        double f = std::pow(10.0, 0.1 * (k_model - kf_dB));
        if (kf_dB >= limit_dB)
            f = 0.0;
        else if (normalize && kf_dB <= -limit_dB)
            f = 1.0;
        t.power.tail(n - 1) *= f;
        if (kf_dB <= -limit_dB)
            t.power[0] = 0.0;
        if (!std::isfinite(arma::accu(t.power)))
            throw std::invalid_argument("Input 'ds_kf' gives a 'kf_dB' that makes the fading power infinite unless the path powers are normalized.");
    }

    // Delays: divided by the RMS delay spread over all rows (LOS included), times ds; with only the LOS left, there is
    // no delay spread to normalize. The fixed profiles keep their delays.
    if (!f)
    {
        // Threshold Inf: the default leaves out rows 100 dB below the peak, which gives wrong spreads from K about 80 dB
        // and 0 from 100 dB
        const double ds_model = quadriga_lib::calc_delay_spread<double>({t.delay}, {t.power}, inf)[0];
        if (ds_model > 0.0)
            t.delay *= ds / ds_model;
    }

    // Angle translation and scaling (7.7.5.1), each angle on its own, with the powers after K and the LOS row (row 0)
    // included; elevation (= 90 - zenith) is not wrapped, so rays may continue over the poles
    for (arma::uword k = 0; k < 4; ++k)
    {
        if (std::isnan(spread[k]) && std::isnan(mean[k])) // Table angle; with keep_los, also without a spread
            continue;
        arma::vec a = t.angles.col(k);
        const double mu = qd_ll_mean(a, t.power); // Model mean
        // A.5 needs centered angles: the printed CDL-B AOA give s = 0.2100 instead of the 0.5417 of Table 7.7.5.1-1
        arma::vec d = a - mu;
        d -= 360.0 * arma::ceil((d - 180.0) / 360.0); // WrapTo180: (-180, 180]

        double s = 1.0; // Mean only
        if (!std::isnan(spread[k]))
        {
            double as_max;
            s = qd_ll_scale_factor(d, t.power, spread[k], as_max);
            if (s < 0.0)
            {
                static const char *name[4] = {"ASD", "ASA", "ESD", "ESA"};
                const bool los_only = arma::accu(t.power > 0.0) == 1; // kf_dB = Inf
                throw std::invalid_argument("Input 'spread_deg' asks for an " + std::string(name[k]) + " of " +
                                            qd_ll_num(spread[k]) + " deg, but '" + model + "' reaches at most " +
                                            qd_ll_num(as_max) + " deg" +
                                            (los_only ? "; the LOS path alone has no spread." : "."));
            }
            if (scale_rays)
                t.width[k] *= s;
        }
        d *= s; // Intermediate angles (eq. 7.7-5b, 7.7-5c)
        if (keep_los) // eq. 7.7-6
            a = d - d[0] + a[0];
        else // eq. 7.7-5, with the requested or the model mean
            a = d - qd_ll_mean(d, t.power) + (std::isnan(mean[k]) ? mu : mean[k]);
        if (k < 2) // Azimuth to [-180, 180)
            a -= 360.0 * arma::floor((a + 180.0) / 360.0);
        t.angles.col(k) = a;
    }

    // NTN (TR 38.811 clause 6.9.1): the EOD entry e of mean_deg is minus the satellite elevation alpha. All EOD become e
    // (eq. 6.9-1), also with keep_los. Without an EOA mean, all EOA (the LOS included) move by alpha - 50 deg, the
    // elevation of the tables (eq. 6.9-2: the ZOA decrease by alpha - 50 deg). A given EOA mean is the final mean
    // (eq. 7.7-5); eq. 6.9-2 read literally would subtract alpha - 50 deg from it too. TR 38.811 mirrors a ZOA in
    // [180, 360] deg back into [0, 180] (360 deg - ZOA); here, as for TR 38.901, rays continue over the poles.
    if (ntn && !std::isnan(mean[2]))
    {
        t.angles.col(2).fill(mean[2]);
        if (std::isnan(mean[3]))
            t.angles.col(3) += -mean[2] - 50.0;
    }

    // Beams: the default direction is that of the strongest row (the first of equal ones), for both ends
    if (tx_az != 0.0 || rx_az != 0.0)
    {
        const arma::uword s = t.power.index_max();
        for (arma::uword k = 0; k < 4; ++k)
            dir[k] = std::isnan(dir[k]) ? t.angles(s, k) : dir[k];
        if (tx_az != 0.0)
            qd_ll_beam_mask(t.angles, 0, 2, dir[0], dir[2], tx_az, tx_el, t.power);
        if (rx_az != 0.0)
            qd_ll_beam_mask(t.angles, 1, 3, dir[1], dir[3], rx_az, rx_el, t.power);
        if (arma::accu(t.power) <= 0.0)
            throw std::invalid_argument("Inputs 'tx_beam_deg' and 'rx_beam_deg' leave no path with power > 0.");
    }

    // Window, both limits included
    if (window.n_elem == 2)
    {
        for (arma::uword i = 0; i < n; ++i)
            t.power[i] = (t.delay[i] < window[0] || t.delay[i] > window[1]) ? 0.0 : t.power[i];
        if (arma::accu(t.power) <= 0.0)
            throw std::invalid_argument("Input 'window' leaves no path with power > 0.");
    }

    // Power: sum 1, then rows with zero power removed
    if (normalize)
        t.power /= arma::accu(t.power);
    const arma::uvec keep = arma::find(t.power > 0.0);
    t.type = t.type.elem(keep), t.delay = t.delay.elem(keep), t.power = t.power.elem(keep), t.angles = t.angles.rows(keep), t.row = keep;
    return t;
}

std::vector<quadriga_lib::channel<double>> qd_link_level_cdl(const quadriga_lib::arrayant<double> &tx_array,
                                                             const quadriga_lib::arrayant<double> &rx_array,
                                                             const qd_link_level_table &t, double center_freq,
                                                             arma::uword n_drop, arma::sword seed, const arma::vec &times,
                                                             const arma::vec &tx_velocity, const arma::vec &rx_velocity,
                                                             const arma::vec &tx_orientation,
                                                             const arma::vec &rx_orientation,
                                                             arma::cx_cube *corr)
{
    const double d = arma::datum::pi / 180.0, pi = arma::datum::pi;
    const arma::uword n_row = t.power.n_elem, n_snap = times.n_elem > 0 ? times.n_elem : 1;
    assert(t.delay.n_elem == n_row && t.type.n_elem == n_row && t.angles.n_rows == n_row && t.width.n_elem == 4);
    assert(t.row.n_elem == n_row);
    assert(arma::accu(t.type == 0) <= 1);

    // Virtual positions of the ends: from the origin with their velocities
    const arma::vec T = times.n_elem > 0 ? times : arma::vec{0.0};
    arma::mat tx_pos(3, n_snap, arma::fill::zeros), rx_pos(3, n_snap, arma::fill::zeros);
    for (arma::uword s = 0; s < n_snap; ++s)
        for (arma::uword j = 0; j < 3 && tx_velocity.n_elem == 3; ++j)
            tx_pos(j, s) = tx_velocity[j] * T[s];
    for (arma::uword s = 0; s < n_snap; ++s)
        for (arma::uword j = 0; j < 3 && rx_velocity.n_elem == 3; ++j)
            rx_pos(j, s) = rx_velocity[j] * T[s];

    // Ray offsets of Table 7.5-3 (+a_k, -a_k) and the amplitude of the cross-polar entries, sqrt(1 / kappa)
    double o[20];
    for (int k = 0; k < 10; ++k)
        o[2 * k] = qd_table_7_5_3[k], o[2 * k + 1] = -qd_table_7_5_3[k];
    const double a_x = std::sqrt(std::pow(10.0, -0.1 * t.xpr_dB)); // XPR = Inf: 0
    arma::uword n_ray = 0;
    for (arma::uword i = 0; i < n_row; ++i)
        n_ray += t.type[i] == 0 ? 1 : 20;

    // Per-snapshot data of all realizations: profile powers and cluster angles {AOD, EOD, AOA, EOA} in [rad]
    arma::mat path_angles(n_row, 4);
    path_angles.col(0) = t.angles.col(0) * d, path_angles.col(1) = t.angles.col(2) * d;
    path_angles.col(2) = t.angles.col(1) * d, path_angles.col(3) = t.angles.col(3) * d;

    // Random numbers: one seed per realization (the raw outputs of one generator in order, so that realization i does
    // not depend on n_drop); per realization, one seed per row of the printed table, so that a cluster keeps its random
    // numbers when the window or the K-factor removes other rows
    std::mt19937_64 rng0 = qd_rng(seed);
    const arma::uword n_seed = t.row.max() + 1;
    std::vector<arma::sword> row_seed(n_drop * n_seed);
    for (arma::uword r = 0; r < n_drop; ++r)
    {
        std::mt19937_64 rng = qd_rng((arma::sword)(rng0() & 0x7FFFFFFFFFFFFFFFULL));
        for (arma::uword i = 0; i < n_seed; ++i)
            row_seed[r * n_seed + i] = (arma::sword)(rng() & 0x7FFFFFFFFFFFFFFFULL);
    }

    // Realizations in parallel from 4 on (measured: 0.5 ms each with 1 x 1 ports and CDL-A, 2.2 times faster with 4
    // than serial; 6.5 ms each with 32 x 2 ports and CDL-C); each has its own generator, so the result does not
    // depend on the number of threads
    std::vector<quadriga_lib::channel<double>> out(n_drop);
    qd_batch_loop(n_drop, n_drop >= 4, nullptr, [&](size_t r)
    {
        quadriga_lib::gbsm_rays R;
        R.method = "38.901", R.tx_pos.zeros(3, 1), R.rx_pos.zeros(3, 1), R.center_freq = {center_freq};
        R.delay.set_size(n_ray), R.power.set_size(n_ray, 1), R.aod.set_size(n_ray), R.eod.set_size(n_ray);
        R.aoa.set_size(n_ray), R.eoa.set_size(n_ray), R.polmat.zeros(8, n_ray, 1), R.path_type.set_size(n_ray);
        R.tap.set_size(n_ray);
        arma::uword q = 0;
        for (arma::uword i = 0; i < n_row; ++i)
        {
            const double aod = t.angles(i, 0), aoa = t.angles(i, 1), eod = t.angles(i, 2), eoa = t.angles(i, 3);
            if (t.type[i] == 0) // LOS: one ray, diag(1, -1), no random phase
            {
                R.delay[q] = t.delay[i], R.power(q, 0) = t.power[i], R.path_type[q] = 0, R.tap[q] = (unsigned)i;
                R.aod[q] = qd_gbsm_wrap(aod * d), R.aoa[q] = qd_gbsm_wrap(aoa * d), R.eod[q] = eod * d, R.eoa[q] = eoa * d;
                R.polmat(0, q, 0) = 1.0, R.polmat(6, q, 0) = -1.0;
                ++q;
                continue;
            }

            // Random coupling (step 2): AOA keeps the order of the offsets, AOD, EOD and EOA are shuffled independently
            std::mt19937_64 rng = qd_rng(row_seed[r * n_seed + t.row[i]]);
            int p_aod[20], p_eod[20], p_eoa[20];
            for (int m = 0; m < 20; ++m)
                p_aod[m] = m, p_eod[m] = m, p_eoa[m] = m;
            qd_rng_shuffle(rng, p_aod, 20), qd_rng_shuffle(rng, p_eod, 20), qd_rng_shuffle(rng, p_eoa, 20);
            for (int m = 0; m < 20; ++m, ++q)
            {
                // Step 1: offsets times the cluster widths; elevation = 90 - zenith, so a zenith offset counts negative
                R.delay[q] = t.delay[i], R.power(q, 0) = t.power[i] / 20.0, R.path_type[q] = 2, R.tap[q] = (unsigned)i;
                R.aod[q] = qd_gbsm_wrap((aod + t.width[0] * o[p_aod[m]]) * d);
                R.aoa[q] = qd_gbsm_wrap((aoa + t.width[1] * o[m]) * d);
                R.eod[q] = (eod - t.width[2] * o[p_eod[m]]) * d; // Not folded: rays may continue over the poles
                R.eoa[q] = (eoa - t.width[3] * o[p_eoa[m]]) * d;

                // Step 3: four random phases in [-pi, pi), XPR on the cross-polar entries (eq. 7.5-28)
                const double amp[4] = {1.0, a_x, a_x, 1.0};
                for (int e = 0; e < 4; ++e)
                {
                    const double ph = 2.0 * pi * qd_rng_uniform(rng) - pi;
                    R.polmat(2 * e, q, 0) = amp[e] * std::cos(ph), R.polmat(2 * e + 1, q, 0) = amp[e] * std::sin(ph);
                }
            }
        }

        // Step 4: coefficients of the moving ends, rays summed per row
        quadriga_lib::channel<double> &c = out[r];
        c = quadriga_lib::gbsm_channel(tx_array, rx_array, R, "phase", 0, {0.0}, tx_pos, rx_pos, tx_orientation,
                                       rx_orientation);
        c.par_names.clear(), c.par_data.clear(); // The validity report does not apply to a CDL model
        c.path_gain.assign(n_snap, t.power);
        c.path_angles.assign(n_snap, path_angles);
    });
    if (corr == nullptr)
        return out;
    assert(n_drop > 0); // The LOS slice reads realization 0

    // Spatial correlation (see get_channels_cdl): for each fading row, the mean of h h^H / P over the random coupling
    // and the random phases. The phases make the rays, the four polarization entries and the two polarizations of
    // each end uncorrelated, and the coupling gives each ray independent departure (AOD, EOD) and arrival (AOA, EOA)
    // offsets, each uniform over the 20 x 20 combinations of Table 7.5-3. So the mean is sum over x, y of
    // w_xy kron(T_y, R_x), with T_y = G_y G_y^H / 400 of the Tx ports in polarization y over the 400 departure
    // directions, R_x likewise at the Rx, and w_xy = 1 for x = y, 1 / kappa otherwise.
    // G_y comes from get_channels_planar, the call that gives the coefficients in gbsm_channel: one end
    // with its orientation, the other a vertical isotropic element at the origin (V = 1, H = 0 in every direction,
    // no element phase), and a polarization matrix that passes only polarization y of the end. The patterns, element
    // phases, port weights and directions beyond the poles are then those of the channel. The isotropic end and the
    // phases common to all ports of one direction (path length, Doppler, random phases) drop out of G_y G_y^H.
    const arma::uword n_tx = tx_array.n_ports(), n_rx = rx_array.n_ports(), n_dir = 400;
    const quadriga_lib::arrayant<double> iso = quadriga_lib::generate_antenna<double>("iso", 90.0);
    const arma::vec zero3(3, arma::fill::zeros), zero(2 * n_dir, arma::fill::zeros), one(2 * n_dir, arma::fill::ones);
    const arma::vec tx_o = tx_orientation.n_elem == 3 ? tx_orientation : zero3;
    const arma::vec rx_o = rx_orientation.n_elem == 3 ? rx_orientation : zero3;
    const double w_x = std::pow(10.0, -0.1 * t.xpr_dB); // 1 / kappa; XPR = Inf: 0
    auto cov = [&](bool tx_end, double az, double el, double c_az, double c_el, arma::cx_mat &C_v, arma::cx_mat &C_h)
    {
        arma::vec a(2 * n_dir), e(2 * n_dir);
        for (arma::uword k = 0; k < 20; ++k)
            for (arma::uword m = 0; m < 20; ++m)
            {
                a[m + 20 * k] = qd_gbsm_wrap((az + c_az * o[m]) * d); // As the rays above
                e[m + 20 * k] = (el - c_el * o[k]) * d;
            }
        a.tail(n_dir) = a.head(n_dir), e.tail(n_dir) = e.head(n_dir);
        arma::mat M(8, 2 * n_dir, arma::fill::zeros); // Entries 0, 1 = VV, 2, 3 = HV, 4, 5 = VH (qd_jones)
        M.row(0).head(n_dir).ones();                  // First half: polarization V (theta) of the end
        M.row(tx_end ? 4 : 2).tail(n_dir).ones();      // Second half: H (phi)
        arma::cx_cube c;
        arma::cube dl;
        if (tx_end)
            quadriga_lib::get_channels_planar(tx_array, iso, zero3, tx_o, zero3, zero3, a, e, zero, zero, one, zero, M, c,
                                              dl, center_freq);
        else
            quadriga_lib::get_channels_planar(iso, rx_array, zero3, zero3, zero3, rx_o, zero, zero, a, e, one, zero, M, c,
                                              dl, center_freq);
        const arma::uword n = tx_end ? n_tx : n_rx;
        const arma::cx_mat G(c.memptr(), n, 2 * n_dir, false, true); // [1, n_tx, 800] or [n_rx, 1, 800]
        C_v = G.head_cols(n_dir) * G.head_cols(n_dir).t() / (double)n_dir;
        C_h = G.tail_cols(n_dir) * G.tail_cols(n_dir).t() / (double)n_dir;
    };
    // Rows in parallel (measured with 64 x 4 ports and CDL-C: about 20 ms per row, mostly get_channels_planar); each
    // writes its own slice through a pointer, since Cube::slice() takes a lock
    const arma::uword n_pair = n_tx * n_rx;
    corr->set_size(n_pair, n_pair, n_row);
    qd_batch_loop(n_row, n_row > 1, nullptr, [&](size_t i)
    {
        arma::cx_mat S(corr->slice_memptr(i), n_pair, n_pair, false, true);
        if (t.type[i] == 0) // LOS: vec(l) vec(l)^H, l the coefficients at the first snapshot over sqrt(P_LOS)
        {
            const arma::cx_vec l(out[0].coeff[0].slice_memptr(i), n_pair);
            S = l * l.t() / t.power[i];
            return;
        }
        arma::cx_mat T_v, T_h, R_v, R_h;
        cov(true, t.angles(i, 0), t.angles(i, 2), t.width[0], t.width[2], T_v, T_h);
        cov(false, t.angles(i, 1), t.angles(i, 3), t.width[1], t.width[3], R_v, R_h);
        S = arma::kron(T_v + w_x * T_h, R_v) + arma::kron(T_h + w_x * T_v, R_h); // Pair index i_rx + n_rx * i_tx
    });
    return out;
}
