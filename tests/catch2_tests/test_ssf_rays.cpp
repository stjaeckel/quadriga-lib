// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Diagnostic output: off by default. QD_DIAG_GBSM=1 prints the tables of this file (see qd_test_diag.hpp).

// Tests of ssf_rays with the TR methods "38.901" and "38.901_MF" (additive angle model, TR polarisation model): the
// transcription of TR 38.901 clause 7.5 steps 7 to 11 (antenna-free part) for all attributes of all rays, the
// sub-clusters of Table 7.5-5 with the c_DS of Table 7.5-6, the coupling of step 8, the offsets for NumSubPaths other
// than 20, the per-frequency slices of "38.901_MF", the LOS and ground-reflection rays, the delay spread, pre-sized
// outputs, zero initial phases, the edge cases N = 0, M = 1, no link, zero cluster spread and the zenith fold at the
// poles; with all three methods: the ray layout, batch independence, thread count and the input validation. The
// QuaDRiGa models and clause 7.6.16 are tested in test_ssf_rays_quadriga.cpp.
// Oracles: ref_rays_tr and tr_offsets of qd_test_rays.hpp (typed from the TR text), the Fresnel oracle of the
// ssf_clusters tests, closed forms in the cases. Inputs: clusters of ssf_clusters on make_fix (qd_test_ssf.hpp, v19
// UMi LOS, UMi NLOS, UMa LOS with the ground reflection), make_lsp_stats and make_rnd_ray (distinct values).
// Tolerances: values formed by the same operations are compared exactly; transcribed angles 1e-12 rad (other order
// of the operations), delays and powers 1e-12 relative, Jones entries 1e-12 absolute; offsets recovered from the
// angles 1e-9 (inversion of the angle formula) and their mean and rms 1e-12.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_exception.hpp>

#include "quadriga_gbsm.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <functional>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "qd_test_diag.hpp"
#include "qd_test_rays.hpp"
QD_TEST_DIAG_SWITCH("QD_DIAG_GBSM")

using Catch::Matchers::Message;

namespace
{
    // Link l against the transcription at frequency in.i_freq
    void check_link(const quadriga_lib::gbsm_rays &r, const rays_in_t &in, arma::uword l)
    {
        const bool mf = in.method == "38.901_MF" || in.method == "38.901_MF_LB";
        const bool lb = in.method == "38.901_LB" || in.method == "38.901_MF_LB";
        const ref_rays_t e = lb ? ref_rays_lb(in.sp, in.f, in.cl, in.st, in.rnd, in.fc, l, in.i_freq, mf, in.random)
                                : ref_rays_tr(in.sp, in.f, in.cl, in.st, in.rnd, in.fc, l, in.i_freq, mf, in.random);
        REQUIRE(r.n_ray() == e.delay.size());
        const arma::vec *ang[4] = {&r.aod, &r.aoa, &r.eod, &r.eoa};
        double d_ang = 0.0, d_rel = 0.0, d_J = 0.0;
        for (arma::uword i = 0; i < r.n_ray(); ++i)
        {
            INFO("link " << l << ", ray " << i);
            CHECK(r.path_type(i) == e.path_type[i]);
            CHECK(r.tap(i) == e.tap[i]);
            d_rel = std::max(d_rel, std::abs(r.delay(i) - e.delay[i]) / std::max(e.delay[i], 1e-9));
            d_rel = std::max(d_rel, std::abs(r.power(i, 0) - e.power[i]) / std::max(e.power[i], 1e-300));
            for (int q = 0; q < 4; ++q)
            {
                const double d = (*ang[q])(i)-e.ang[q][i];
                d_ang = std::max(d_ang, std::abs(q < 2 ? wrap_rad(d) : d));
            }
            const std::complex<double> J[4] = {e.J[4 * i], e.J[4 * i + 2], e.J[4 * i + 1], e.J[4 * i + 3]};
            for (int j = 0; j < 4; ++j) // rows tt, pt, tp, pp of the 8-row layout
                d_J = std::max(d_J, std::abs(std::complex<double>(r.polmat(2 * j, i, 0), r.polmat(2 * j + 1, i, 0)) - J[j]));
        }
        QD_DIAG("%s,%llu,%llu,%.3e,%.3e,%.3e\n", in.method.c_str(), (unsigned long long)l,
                (unsigned long long)r.n_ray(), d_rel, d_ang, d_J);
        CHECK(d_rel < 1e-12);
        CHECK(d_ang < 1e-12);
        CHECK(d_J < 1e-12);
    }

    // Inputs of the links 'rows' only
    rays_in_t subset(const rays_in_t &in, const arma::uvec &rows)
    {
        rays_in_t s = in;
        s.f.tx = in.f.tx.cols(rows), s.f.rx = in.f.rx.cols(rows);
        s.f.eps = in.f.eps.rows(rows);
        for (auto p : {std::make_pair(&s.f.lsp, &in.f.lsp), std::make_pair(&s.st.mu, &in.st.mu),
                       std::make_pair(&s.st.sigma, &in.st.sigma), std::make_pair(&s.cl.delay, &in.cl.delay),
                       std::make_pair(&s.cl.power, &in.cl.power), std::make_pair(&s.cl.aod, &in.cl.aod),
                       std::make_pair(&s.cl.eod, &in.cl.eod), std::make_pair(&s.cl.aoa, &in.cl.aoa),
                       std::make_pair(&s.cl.eoa, &in.cl.eoa), std::make_pair(&s.rnd, &in.rnd)})
        {
            p.first->set_size(rows.n_elem, p.second->n_cols, p.second->n_slices);
            for (arma::uword i = 0; i < rows.n_elem; ++i)
                p.first->row(i) = p.second->row(rows(i));
        }
        return s;
    }

    // Offset of ray i of NLOS cluster n per unit spread, recovered from the azimuth (q = 0 AOD, 1 AOA) or, without
    // a zenith fold, the elevation (q = 2 ZOD, 3 ZOA): alpha = (angle - centre) / c, in degrees
    double offset_of(const quadriga_lib::gbsm_rays &r, const rays_in_t &in, arma::uword l, arma::uword n, arma::uword i,
                     int q, double c)
    {
        const arma::uword s = 1 + in.G + n;
        const double d2r = pi / 180.0;
        switch (q)
        {
        case 0:
            return wrap_rad(r.aod(i) - in.cl.aod(l, s, 0)) / d2r / c;
        case 1:
            return wrap_rad(r.aoa(i) - in.cl.aoa(l, s, 0)) / d2r / c;
        case 2:
            return (in.cl.eod(l, s, 0) - r.eod(i)) / d2r / c;
        default:
            return (in.cl.eoa(l, s, 0) - r.eoa(i)) / d2r / c;
        }
    }
}

TEST_CASE("ssf_rays - output layout: entries, sizes, path types, taps and empty scatterers")
{
    // TR methods: frequency i_freq = n_freq - 1 only; "quadriga": all frequencies, no sub-clusters
    for (const char *method : qd_methods)
    {
        for (bool gr : {false, true})
        {
            const bool qd = std::string(method) == "quadriga";
            const arma::uword F = std::string(method) == "38.901" ? 1 : 2, Fo = qd ? F : 1;
            rays_in_t in = make_rays_in(scen("UMa_LOS", gr), 3, method, 11, F);
            in.i_freq = qd ? 0 : F - 1;
            const auto rays = call(in);
            INFO("method " << method << ", GR " << gr);
            REQUIRE(rays.size() == 3);
            const arma::uword N = in.N, M = in.M, G = in.G, n_ray = 1 + G + N * M;
            for (arma::uword l = 0; l < 3; ++l)
            {
                const quadriga_lib::gbsm_rays &r = rays[l];
                CHECK(r.is_valid() == "");
                CHECK(r.method == method);
                CHECK(arma::all(r.tx_pos == in.f.tx.col(l)));
                CHECK(arma::all(r.rx_pos == in.f.rx.col(l)));
                CHECK(arma::all(r.center_freq == (qd ? in.fc : arma::vec{in.fc(F - 1)})));
                CHECK(r.n_ray() == n_ray);
                CHECK(arma::size(r.power) == arma::size(n_ray, Fo));
                CHECK(arma::size(r.polmat) == arma::size(8, n_ray, Fo));
                for (const arma::vec *a : {&r.aod, &r.eod, &r.aoa, &r.eoa})
                    CHECK(a->n_elem == n_ray);
                REQUIRE((r.path_type.n_elem == n_ray && r.tap.n_elem == n_ray));
                CHECK(r.path_type(0) == 0);
                CHECK(r.tap(0) == 0);
                if (G)
                {
                    CHECK(r.path_type(1) == 1);
                    CHECK(r.tap(1) == 3);
                    const arma::uword k0 = qd ? 0 : F - 1;
                    CHECK(arma::all(r.gr_eps == in.f.eps(arma::span(l), arma::span(k0, F - 1)).st()));
                }
                CHECK(r.gr_eps.n_elem == G * Fo);
                for (arma::uword n = 0; n < N; ++n)
                    for (arma::uword m = 0; m < M; ++m)
                    {
                        const arma::uword i = 1 + G + n * M + m, base = 3 * (1 + G + n);
                        CHECK(r.path_type(i) == 2);
                        CHECK((r.tap(i) >= base && r.tap(i) <= base + (qd ? 0 : 2)));
                        CHECK((m == 0 || r.tap(i) >= r.tap(i - 1))); // every tap a contiguous block
                    }
                CHECK(r.fbs_pos.empty());
                CHECK(r.lbs_pos.empty());
                CHECK(r.fallback.empty());
            }
        }
    }
}

TEST_CASE("ssf_rays - 38.901 matches TR 7.5 steps 7 to 10")
{
    QD_DIAG("\n# diag: ssf_rays against the transcription (max relative delay/power error, angle, Jones)\n");
    QD_DIAG("method,link,n_ray,d_rel,d_ang,d_J\n");
    const std::pair<const char *, bool> cases[3] = {{"UMi_NLOS", false}, {"UMi_LOS", false}, {"UMa_LOS", true}};
    unsigned seed = 21;
    for (const auto &c : cases)
    {
        INFO("scenario " << c.first);
        const rays_in_t in = make_rays_in(scen(c.first, c.second), 6, "38.901", seed++);
        const auto rays = call(in);
        REQUIRE(rays.size() == 6);
        for (arma::uword l = 0; l < 6; ++l)
            check_link(rays[l], in, l);
    }
}

TEST_CASE("ssf_rays - 38.901_LB and 38.901_MF_LB match TR 7.6.2.2 items 1 to 3")
{
    // All attributes of all rays against ref_rays_lb; M = 1, 20, 40; with and without GR; 38.901_MF_LB at the second
    // of two frequencies with its own slices
    struct case_t
    {
        const char *scen, *method;
        bool gr;
        double M;
        arma::uword F;
    };
    const case_t cases[] = {{"UMi_NLOS", "38.901_LB", false, 20.0, 1}, {"UMa_LOS", "38.901_LB", true, 20.0, 1},
                            {"UMi_NLOS", "38.901_LB", false, 40.0, 1}, {"UMi_LOS", "38.901_LB", false, 1.0, 1},
                            {"UMi_NLOS", "38.901_MF_LB", false, 20.0, 2}, {"UMa_LOS", "38.901_MF_LB", true, 7.0, 2}};
    unsigned seed = 71;
    for (const auto &c : cases)
    {
        INFO("scenario " << c.scen << ", method " << c.method << ", M " << c.M);
        spmap sp = scen(c.scen, c.gr);
        sp["NumSubPaths"] = c.M;
        rays_in_t in = make_rays_in(sp, 5, c.method, seed++, c.F);
        in.i_freq = c.F - 1;
        const auto rays = call(in);
        REQUIRE(rays.size() == 5);
        for (arma::uword l = 0; l < 5; ++l)
        {
            check_link(rays[l], in, l);
            CHECK(rays[l].method == c.method);
        }
    }
}

TEST_CASE("ssf_rays - 38.901_LB: delays, powers and taps of each cluster")
{
    // Direct properties: the earliest ray at the cluster delay, span below 2·c_DS, cluster power kept, one tap per
    // cluster at 3·slot
    const rays_in_t in = make_rays_in(scen("UMi_NLOS"), 4, "38.901_LB", 91);
    const auto rays = call(in);
    const double c_ds = ref_cds([&] { spmap s = in.sp; quadriga_lib::scenpar_validate(s); return s; }(), in.fc(0));
    for (arma::uword l = 0; l < 4; ++l)
        for (arma::uword n = 0; n < in.N; ++n)
        {
            const arma::uword s = 1 + in.G + n, i0 = 1 + in.G + n * in.M;
            const arma::vec d = rays[l].delay.subvec(i0, i0 + in.M - 1);
            const arma::vec p = rays[l].power.col(0).subvec(i0, i0 + in.M - 1);
            CHECK(std::abs(d.min() - in.cl.delay(l, s, 0)) < 1e-18);
            CHECK(d.max() - d.min() < 2.0 * c_ds);
            CHECK(std::abs(arma::accu(p) - in.cl.power(l, s, 0)) <= 1e-12 * in.cl.power(l, s, 0));
            CHECK(arma::all(rays[l].tap.subvec(i0, i0 + in.M - 1) == 3 * s));
            if (in.cl.power(l, s, 0) > 0.0)
                CHECK(p.max() > 1.5 * p.min()); // unequal powers
        }
}

TEST_CASE("ssf_rays - 38.901 splits the two strongest clusters into the sub-clusters of Table 7.5-5")
{
    // Expected split set: given clusters, checked by delays (slot delay + 0, 1.28, 2.56 c_DS at the positions 0-9,
    // 10-15, 16-19), taps (3·slot + sub-cluster) and the unsplit clusters (slot delay, 3·slot)
    auto check = [](const quadriga_lib::gbsm_rays &r, const rays_in_t &in, arma::uword l,
                    std::vector<arma::uword> split, double c_ds)
    {
        const arma::uword g = in.method == "38.901_MF" ? in.i_freq : 0;
        for (arma::uword n = 0; n < in.N; ++n)
        {
            const bool sp = std::find(split.begin(), split.end(), n) != split.end();
            for (arma::uword m = 0; m < in.M; ++m)
            {
                const arma::uword i = 1 + in.G + n * in.M + m, s = 1 + in.G + n;
                const arma::uword sub = sp ? (m < 10 ? 0 : m < 16 ? 1 : 2) : 0;
                INFO("link " << l << ", cluster " << n << ", ray " << m);
                CHECK(r.tap(i) == 3 * s + sub);
                CHECK(std::abs(r.delay(i) - in.cl.delay(l, s, g) - 1.28 * (double)sub * c_ds) < 1e-12 * 1e-6);
            }
        }
    };

    // c_DS of Table 7.5-6 against the values of the TR (UMi NLOS 11 ns; UMa 3.91 ns at 3.5 GHz with the 6 GHz
    // limit of note 6)
    spmap umi = scen("UMi_NLOS"), uma = scen("UMa_LOS"), def;
    for (spmap *s : {&umi, &uma, &def})
        quadriga_lib::scenpar_validate(*s);
    CHECK(std::abs(ref_cds(umi, 3.5e9) - 11e-9) < 1e-15);
    CHECK(std::abs(ref_cds(uma, 3.5e9) - 3.9099e-9) < 1e-13);

    SECTION("two strongest by coefficient power")
    {
        const rays_in_t in = make_rays_in(scen("UMi_NLOS"), 4, "38.901", 31);
        const auto rays = call(in);
        for (arma::uword l = 0; l < 4; ++l)
        {
            arma::vec P = arma::vec(in.N);
            for (arma::uword n = 0; n < in.N; ++n)
                P(n) = in.cl.power(l, 1 + in.G + n, 0);
            const arma::uvec o = arma::sort_index(P, "descend");
            check(rays[l], in, l, {o(0), o(1)}, 11e-9);
        }
    }
    SECTION("equal powers: lower index first; one active cluster; no active cluster")
    {
        rays_in_t in = make_rays_in(scen("UMi_NLOS"), 3, "38.901", 32);
        for (arma::uword n = 0; n < in.N; ++n)
        {
            const arma::uword s = 1 + in.G + n;
            in.cl.power(0, s, 0) = (n == 2 || n == 5 || n == 9) ? 0.2 : 0.01;
            in.cl.power(1, s, 0) = (n == 4) ? 0.3 : 0.0;
            in.cl.power(2, s, 0) = 0.0;
        }
        const auto rays = call(in);
        check(rays[0], in, 0, {2, 5}, 11e-9);
        check(rays[1], in, 1, {4}, 11e-9);
        check(rays[2], in, 2, {}, 11e-9);
        for (arma::uword i = 1; i < rays[2].n_ray(); ++i)
            CHECK(rays[2].power(i, 0) == 0.0); // zero-power clusters keep their rays at power 0
    }
    SECTION("NumSubPaths other than 20: no split")
    {
        spmap sp = scen("UMi_NLOS");
        sp["NumSubPaths"] = 19.0;
        const rays_in_t in = make_rays_in(sp, 2, "38.901", 33);
        const auto rays = call(in);
        for (arma::uword l = 0; l < 2; ++l)
            check(rays[l], in, l, {}, 11e-9);
    }
    SECTION("PerClusterDS = 0 uses 3.91 ns")
    {
        spmap sp = scen("UMi_NLOS");
        sp["PerClusterDS"] = 0.0;
        const rays_in_t in = make_rays_in(sp, 2, "38.901", 34);
        const auto rays = call(in);
        for (arma::uword l = 0; l < 2; ++l)
        {
            arma::vec P = arma::vec(in.N);
            for (arma::uword n = 0; n < in.N; ++n)
                P(n) = in.cl.power(l, 1 + in.G + n, 0);
            const arma::uvec o = arma::sort_index(P, "descend");
            check(rays[l], in, l, {o(0), o(1)}, 3.91e-9);
        }
    }
    SECTION("UMa: c_DS at 3.5 and 28 GHz, split per frequency")
    {
        rays_in_t in = make_rays_in(scen("UMa_LOS"), 3, "38.901_MF", 35, 2);
        for (arma::uword k = 0; k < 2; ++k)
        {
            in.i_freq = k;
            const auto rays = call(in);
            for (arma::uword l = 0; l < 3; ++l)
            {
                arma::vec P = arma::vec(in.N);
                for (arma::uword n = 0; n < in.N; ++n)
                    P(n) = in.cl.power(l, 1 + in.G + n, k);
                const arma::uvec o = arma::sort_index(P, "descend");
                check(rays[l], in, l, {o(0), o(1)}, ref_cds(uma, in.fc(k)));
            }
        }
    }
    SECTION("UMa NLOS at 100 GHz: c_DS limited to PerClusterDS_min = 0.25 ns")
    {
        rays_in_t in = make_rays_in(scen("UMa_NLOS"), 2, "38.901", 36);
        in.fc = arma::vec{100e9};
        const auto rays = call(in);
        for (arma::uword l = 0; l < 2; ++l)
        {
            arma::vec P = arma::vec(in.N);
            for (arma::uword n = 0; n < in.N; ++n)
                P(n) = in.cl.power(l, 1 + in.G + n, 0);
            const arma::uvec o = arma::sort_index(P, "descend");
            check(rays[l], in, l, {o(0), o(1)}, 0.25e-9);
        }
    }
}

TEST_CASE("ssf_rays - coupling gives each quantity a permutation of the offsets within each group")
{
    // Cluster elevations 0.1 rad, so that no zenith fold occurs and the offsets follow from the angles. Per group and
    // quantity: each recovered offset is one of the group's offsets (1e-9), each offset is used once, and the k-th
    // smallest value of the rank block gets the k-th smallest offset (exact); link 2 has equal values in the rank
    // blocks, where the lower position comes first
    rays_in_t in = make_rays_in(scen("UMi_NLOS"), 3, "38.901", 41);
    in.cl.eod.fill(0.1), in.cl.eoa.fill(0.1);
    in.rnd(arma::span(2), arma::span(0, 4 * in.N * in.M - 1), arma::span(0)).fill(0.5);
    const auto rays = call(in);
    spmap sp = in.sp;
    quadriga_lib::scenpar_validate(sp);
    const offsets_t off = tr_offsets(in.M);
    arma::uword n_split = 0;
    for (arma::uword l = 0; l < 3; ++l)
    {
        const double c[4] = {sp.at("PerClusterAS_D"), sp.at("PerClusterAS_A"),
                             sp.at("PerClusterES_D_scale") * std::pow(10.0, in.st.mu(l, 0, 5)),
                             sp.at("PerClusterES_A")};
        for (arma::uword n = 0; n < in.N; ++n)
        {
            const arma::uword i0 = 1 + in.G + n * in.M;
            const bool split = rays[l].tap(i0 + in.M - 1) != rays[l].tap(i0);
            n_split += split ? 1 : 0;
            const arma::uword n_grp = split ? 3 : 1, first[3] = {0, 10, 16}, size[3] = {split ? 10 : in.M, 6, 4};
            for (arma::uword gi = 0; gi < n_grp; ++gi)
            {
                const std::vector<double> &A = split ? off.groups[gi] : off.asc;
                for (int q = 0; q < 4; ++q)
                {
                    INFO("link " << l << ", cluster " << n << ", group " << gi << ", quantity " << q);
                    std::vector<arma::uword> used(A.size(), 0), idx(size[gi]);
                    arma::vec x(size[gi]);
                    for (arma::uword j = 0; j < size[gi]; ++j)
                    {
                        const arma::uword m = first[gi] + j;
                        const double a = offset_of(rays[l], in, l, n, i0 + m, q, c[q]);
                        arma::uword best = 0;
                        for (arma::uword o = 1; o < A.size(); ++o)
                            best = std::abs(A[o] - a) < std::abs(A[best] - a) ? o : best;
                        CHECK(std::abs(A[best] - a) < 1e-9);
                        used[best] += 1, idx[j] = best;
                        x(j) = in.rnd(l, q * in.N * in.M + n * in.M + m, 0);
                    }
                    CHECK(std::all_of(used.begin(), used.end(), [](arma::uword u) { return u == 1; }));
                    const arma::uvec order = arma::stable_sort_index(x);
                    for (arma::uword k = 0; k < size[gi]; ++k)
                        CHECK(idx[order(k)] == k);
                }
            }
        }
    }
    CHECK(n_split == 6);
}

TEST_CASE("ssf_rays - ray offsets for M other than 20")
{
    // Offsets of the AOA (the rank block 1 orders them), against the 6-decimal values of the rule for M < 20 and the
    // Laplacian quantiles for M > 20; mean 0 and rms 1 (M < 20) or the rms of Table 7.5-3 (M > 20)
    const std::vector<std::vector<double>> quoted = {
        {0.0},
        {-1.0, 1.0},
        {-1.379551, 0.420279, 0.959273},
        {-1.115204, -0.847110, 0.743054, 1.219260},
        {-1.197040, -0.945308, -0.749898, 0.547806, 0.994948, 1.349492},
        {-2.179417, -1.549424, -1.180902, -0.919431, -0.716619, -0.550909, -0.410804, -0.289439, -0.182387,
         -0.086626, 0.0},
        {-2.288001, -1.678661, -1.322221, -1.069322, -0.873159, -0.712881, -0.577369, -0.459983, -0.356441,
         -0.263819, -0.180033, -0.103542, -0.033177},
        {-1.620801, -1.206300, -0.911998, -0.683543, -0.497386, -0.203084, 0.025148, 0.489648, 0.647457, 0.833614,
         1.356372, 1.770873},
        {-2.091088, -1.470590, -1.108015, -0.850581, -0.650745, -0.487909, -0.349868, -0.230475, -0.125138, -0.030834,
         0.056442, 0.150747, 0.375477, 0.513517, 0.676353, 0.876190, 1.133624, 1.496199, 2.116696}};
    const arma::uword Ms[9] = {1, 2, 3, 4, 6, 21, 26, 12, 19};
    for (int t = 0; t < 9; ++t)
    {
        const arma::uword M = Ms[t];
        std::vector<double> asc = quoted[t];
        for (size_t j = asc.size(); M > 20 && j-- > 0;) // the positive half of the symmetric sets
            if (asc[j] < 0.0)
                asc.push_back(-asc[j]);
        REQUIRE(asc.size() == M);
        spmap sp = scen("UMi_NLOS");
        sp["NumClusters"] = sp["NumClusters_min"] = 4.0, sp["NumSubPaths"] = (double)M;
        const rays_in_t in = make_rays_in(sp, 2, "38.901", 50 + t);
        const auto rays = call(in);
        const double rms_target = M < 20 ? 1.0 : tr_offsets(20).rms_table;
        for (arma::uword l = 0; l < 2; ++l)
            for (arma::uword n = 0; n < in.N; ++n)
            {
                INFO("M " << M << ", link " << l << ", cluster " << n);
                const arma::uword i0 = 1 + in.G + n * M;
                arma::vec a(M), x(M);
                for (arma::uword m = 0; m < M; ++m)
                {
                    a(m) = offset_of(rays[l], in, l, n, i0 + m, 1, 22.0); // UMi NLOS: c_ASA = 22 deg
                    x(m) = in.rnd(l, in.N * M + n * M + m, 0);
                    CHECK(rays[l].tap(i0 + m) == 3 * (1 + in.G + n));
                    CHECK(rays[l].delay(i0 + m) == in.cl.delay(l, 1 + in.G + n, 0));
                }
                const arma::vec r = a(arma::sort_index(x));
                double mean = 0.0, ms = 0.0;
                for (arma::uword m = 0; m < M; ++m)
                {
                    CHECK(std::abs(r(m) - asc[m]) < 1e-6);
                    mean += r(m) / (double)M, ms += r(m) * r(m) / (double)M;
                }
                CHECK(std::abs(mean) < 1e-12);
                CHECK(std::abs(std::sqrt(ms) - (M == 1 ? 0.0 : rms_target)) < 1e-12);
                if (M == 21)
                    CHECK(std::abs(r(10)) < 1e-12); // the middle rank of an odd M > 20
            }
    }
}

TEST_CASE("ssf_rays - 38.901_MF computes frequency i_freq with its own slices")
{
    // UMa NLOS at 3.5 and 28 GHz with the ground reflection; frequency 1 equals a call with only the slices and
    // columns of frequency 1, and the split clusters differ between the frequencies
    rays_in_t in = make_rays_in(scen("UMa_NLOS", true), 4, "38.901_MF", 61, 2);
    in.i_freq = 1;
    const auto r1 = call(in);
    rays_in_t one = in;
    one.fc = arma::vec{28e9}, one.i_freq = 0;
    for (auto p : {std::make_pair(&one.f.lsp, &in.f.lsp), std::make_pair(&one.st.mu, &in.st.mu),
                   std::make_pair(&one.st.sigma, &in.st.sigma)})
        *p.first = p.second->cols(1, 1);
    for (auto p : {std::make_pair(&one.cl.delay, &in.cl.delay), std::make_pair(&one.cl.power, &in.cl.power),
                   std::make_pair(&one.cl.aod, &in.cl.aod), std::make_pair(&one.cl.eod, &in.cl.eod),
                   std::make_pair(&one.cl.aoa, &in.cl.aoa), std::make_pair(&one.cl.eoa, &in.cl.eoa),
                   std::make_pair(&one.rnd, &in.rnd)})
        *p.first = p.second->slices(1, 1);
    one.f.eps = in.f.eps.col(1);
    const auto r1b = call(one);
    in.i_freq = 0;
    const auto r0 = call(in);
    arma::uword n_diff = 0;
    for (arma::uword l = 0; l < 4; ++l)
    {
        INFO("link " << l);
        CHECK(same(r1[l], r1b[l]));
        CHECK(r1[l].center_freq(0) == 28e9);
        CHECK(r0[l].center_freq(0) == 3.5e9);
        n_diff += arma::any(r0[l].tap != r1[l].tap) ? 1 : 0;
        check_link(r0[l], in, l);
    }
    in.i_freq = 1;
    for (arma::uword l = 0; l < 4; ++l)
        check_link(r1[l], in, l);
    CHECK(n_diff > 0);
}

TEST_CASE("ssf_rays - LOS and GR rays carry the slot values and the TR Jones matrices")
{
    for (const char *name : {"UMa_LOS", "UMi_NLOS"})
    {
        const rays_in_t in = make_rays_in(scen(name, true), 4, "38.901", 71);
        const auto rays = call(in);
        const bool los = std::string(name) == "UMa_LOS";
        for (arma::uword l = 0; l < 4; ++l)
        {
            INFO(name << ", link " << l);
            const quadriga_lib::gbsm_rays &r = rays[l];
            REQUIRE(r.n_ray() == 2 + in.N * in.M);
            for (arma::uword s = 0; s < 2; ++s)
            {
                CHECK(r.delay(s) == in.cl.delay(l, s, 0));
                CHECK(r.power(s, 0) == in.cl.power(l, s, 0));
                CHECK(r.aod(s) == in.cl.aod(l, s, 0));
                CHECK(r.eod(s) == in.cl.eod(l, s, 0));
                CHECK(r.aoa(s) == in.cl.aoa(l, s, 0));
                CHECK(r.eoa(s) == in.cl.eoa(l, s, 0));
                CHECK((los ? r.power(s, 0) > 0.0 : r.power(s, 0) == 0.0)); // NLOS: kept at power 0
            }
            CHECK(arma::all(r.polmat.slice(0).col(0) == arma::vec{1, 0, 0, 0, 0, 0, -1, 0}));
            const geo_t geo = geometry(in.f, l);
            std::complex<double> R_par, R_perp;
            fresnel(in.f.eps(l, 0), geo.h_t, geo.h_r, geo.d2D, R_par, R_perp);
            const double R = std::sqrt(geo.R2[0]);
            const arma::vec e = {R_par.real() / R, R_par.imag() / R, 0, 0, 0, 0, -R_perp.real() / R,
                                 -R_perp.imag() / R};
            CHECK(arma::approx_equal(r.polmat.slice(0).col(1), e, "absdiff", 1e-12));
        }
    }
}

TEST_CASE("ssf_rays - ray delay spread with sub-clusters equals the analytic value")
{
    // Analytic: each split cluster as three paths of power 10/20, 6/20, 4/20 of P_n at delays tau_n + 0, 1.28, 2.56
    // c_DS (UMi LOS 3.5 GHz: c_DS = 5 ns), the other slots as one path each
    const rays_in_t in = make_rays_in(scen("UMi_LOS"), 6, "38.901", 81);
    const auto rays = call(in);
    auto ds = [](const std::vector<double> &p, const std::vector<double> &t)
    {
        double s0 = 0.0, s1 = 0.0, s2 = 0.0;
        for (size_t i = 0; i < p.size(); ++i)
            s0 += p[i], s1 += p[i] * t[i], s2 += p[i] * t[i] * t[i];
        return std::sqrt(s2 / s0 - (s1 / s0) * (s1 / s0));
    };
    for (arma::uword l = 0; l < 6; ++l)
    {
        std::vector<double> p, t, pr, tr;
        arma::vec P(in.N);
        for (arma::uword n = 0; n < in.N; ++n)
            P(n) = in.cl.power(l, 1 + n, 0);
        const arma::uvec o = arma::sort_index(P, "descend");
        for (arma::uword s = 0; s < 1 + in.N; ++s)
        {
            const bool split = s > 0 && (s - 1 == o(0) || s - 1 == o(1));
            for (int i = 0; i < (split ? 3 : 1); ++i)
                p.push_back(in.cl.power(l, s, 0) * (split ? (i == 0 ? 0.5 : i == 1 ? 0.3 : 0.2) : 1.0)),
                    t.push_back(in.cl.delay(l, s, 0) + 1.28 * i * 5e-9);
        }
        for (arma::uword i = 0; i < rays[l].n_ray(); ++i)
            pr.push_back(rays[l].power(i, 0)), tr.push_back(rays[l].delay(i));
        INFO("link " << l);
        CHECK(std::abs(ds(pr, tr) / ds(p, t) - 1.0) < 1e-12);
    }
}

TEST_CASE("ssf_rays - a link does not depend on the other links")
{
    for (const char *method : qd_methods)
    {
        const arma::uword F = std::string(method) == "38.901" ? 1 : 2;
        rays_in_t in = make_rays_in(scen("UMa_LOS", true), 5, method, 91, F);
        in.i_freq = std::string(method) == "quadriga" ? 0 : F - 1;
        const auto all = call(in);
        const auto sub = call(subset(in, arma::uvec{3, 1}));
        INFO("method " << method);
        CHECK(same(sub[0], all[3]));
        CHECK(same(sub[1], all[1]));
    }
}

TEST_CASE("ssf_rays - nophase gives zero initial phases, the default random ones")
{
    rays_in_t in = make_rays_in(scen("UMi_NLOS", true), 3, "38.901", 111);

    // Default (no flag): random initial phases, so the NLOS rays have imaginary parts
    for (const auto &r : call(in))
    {
        double im = 0.0;
        for (arma::uword i = 2; i < r.n_ray(); ++i)
            im = std::max(im, std::abs(r.polmat(1, i, 0)) + std::abs(r.polmat(7, i, 0)));
        CHECK(im > 0.1);
    }

    in.random = false; // flag "nophase"
    const auto rays = call(in);
    for (arma::uword l = 0; l < 3; ++l)
    {
        const quadriga_lib::gbsm_rays &r = rays[l];
        for (arma::uword i = 2; i < r.n_ray(); ++i)
        {
            INFO("link " << l << ", ray " << i);
            CHECK((r.polmat(1, i, 0) == 0.0 && r.polmat(3, i, 0) == 0.0 && r.polmat(5, i, 0) == 0.0 && r.polmat(7, i, 0) == 0.0));
            CHECK((r.polmat(0, i, 0) == 1.0 && r.polmat(6, i, 0) == 1.0));
            CHECK((r.polmat(2, i, 0) > 0.0 && r.polmat(2, i, 0) == r.polmat(4, i, 0)));
        }
        check_link(r, in, l);
    }
}

TEST_CASE("ssf_rays - N = 0, M = 1 and n_link = 0")
{
    // N = 0: the LOS and GR rays only
    spmap sp = scen("UMa_LOS", true);
    sp["NumClusters"] = sp["NumClusters_min"] = 1.0;
    const rays_in_t in0 = make_rays_in(sp, 2, "38.901", 121);
    REQUIRE(in0.rnd.n_cols == 0);
    const auto r0 = call(in0);
    REQUIRE(r0.size() == 2);
    for (arma::uword l = 0; l < 2; ++l)
    {
        CHECK(r0[l].n_ray() == 2);
        CHECK(r0[l].is_valid() == "");
        CHECK(r0[l].power(0, 0) == in0.cl.power(l, 0, 0));
        CHECK(arma::all(r0[l].tap == arma::u32_vec{0, 3}));
    }

    // M = 1: one ray per cluster at the cluster angles, delay and power
    sp = scen("UMi_LOS");
    sp["NumSubPaths"] = 1.0;
    const rays_in_t in1 = make_rays_in(sp, 2, "38.901", 122);
    const auto r1 = call(in1);
    for (arma::uword l = 0; l < 2; ++l)
    {
        REQUIRE(r1[l].n_ray() == 1 + in1.N);
        for (arma::uword n = 0; n < in1.N; ++n)
        {
            const arma::uword s = 1 + n;
            INFO("link " << l << ", cluster " << n);
            CHECK(r1[l].delay(s) == in1.cl.delay(l, s, 0));
            CHECK(r1[l].power(s, 0) == in1.cl.power(l, s, 0));
            CHECK(r1[l].tap(s) == 3 * s);
            CHECK(r1[l].aod(s) == in1.cl.aod(l, s, 0));
            CHECK(r1[l].aoa(s) == in1.cl.aoa(l, s, 0));
            CHECK(std::abs(r1[l].eod(s) - in1.cl.eod(l, s, 0)) < 1e-12);
            CHECK(std::abs(r1[l].eoa(s) - in1.cl.eoa(l, s, 0)) < 1e-12);
        }
    }

    // No link: an empty vector
    const rays_in_t e = make_rays_in(scen("UMi_LOS"), 0, "38.901", 123);
    CHECK(call(e).empty());
}

TEST_CASE("ssf_rays - c_ASA = 0 gives AOA offsets 0")
{
    spmap sp = scen("UMi_NLOS");
    sp["PerClusterAS_A"] = 0.0;
    const rays_in_t in = make_rays_in(sp, 3, "38.901", 131);
    const auto rays = call(in);
    for (arma::uword l = 0; l < 3; ++l)
        for (arma::uword i = 1; i < rays[l].n_ray(); ++i)
            CHECK(rays[l].aoa(i) == in.cl.aoa(l, 1 + (i - 1) / in.M, 0));
}

TEST_CASE("ssf_rays - results do not depend on the thread count")
{
#ifdef _OPENMP
    for (const char *method : qd_methods)
    {
        const arma::uword F = std::string(method) == "38.901" ? 1 : 2;
        const rays_in_t in = make_rays_in(scen("UMa_LOS", true), 24, method, 141, F);
        const int n_threads = omp_get_max_threads();
        omp_set_num_threads(1);
        const auto serial = call(in);
        omp_set_num_threads(n_threads);
        const auto parallel = call(in);
        for (arma::uword l = 0; l < 24; ++l)
            CHECK(same(serial[l], parallel[l]));
    }
#endif
}

TEST_CASE("ssf_rays - zenith fold at the poles")
{
    // Cluster elevations +-89 deg (ZOA and ZOD of opposite sign): offsets up to 15 deg (c_ZSA = 7 deg) cross the
    // pole. All rays against the transcription; in addition, per cluster, the zenith angles of arrival form the set
    // fold(90 - el_c + c_ZSA·alpha) over the 20 offsets of Table 7.5-3 (the sub-cluster groups together hold all 20),
    // with fold(t) = t mod 360, then 360 - t above 180 deg
    rays_in_t in = make_rays_in(scen("UMi_NLOS"), 2, "38.901", 151);
    for (arma::uword s = 1; s < 1 + in.N; ++s)
        for (arma::uword l = 0; l < 2; ++l)
            in.cl.eoa(l, s, 0) = (s % 2 ? 89.0 : -89.0) * pi / 180.0, in.cl.eod(l, s, 0) = -in.cl.eoa(l, s, 0);
    const auto rays = call(in);
    const std::vector<double> A = tr_offsets(20).asc;
    arma::uword n_fold = 0;
    for (arma::uword l = 0; l < 2; ++l)
    {
        check_link(rays[l], in, l);
        for (arma::uword n = 0; n < in.N; ++n)
        {
            const double el_c = in.cl.eoa(l, 1 + n, 0) * 180.0 / pi;
            arma::vec z(20), e(20);
            for (arma::uword m = 0; m < 20; ++m)
            {
                double t = 90.0 - el_c + 7.0 * A[m];
                n_fold += (t < 0.0 || t > 180.0) ? 1 : 0;
                t -= 360.0 * std::floor(t / 360.0);
                e(m) = t >= 180.0 ? 360.0 - t : t;
                z(m) = 90.0 - rays[l].eoa(1 + n * 20 + m) * 180.0 / pi;
            }
            INFO("link " << l << ", cluster " << n);
            CHECK(arma::approx_equal(arma::sort(z), arma::sort(e), "absdiff", 1e-9));
        }
    }
    CHECK(n_fold > 0);
}

TEST_CASE("ssf_rays - input validation")
{
    // UMa LOS (N = 12, M = 20, n_gen = 3372) with the ground reflection, 3 links; "38.901" with one frequency,
    // "38.901_MF" with two and i_freq = 1, "quadriga" with two. Each case changes one thing and expects the message
    typedef std::function<void(rays_in_t &)> mut_t;
    for (const char *method : qd_methods)
    {
        const bool mf = std::string(method) == "38.901_MF", is_qd = std::string(method) == "quadriga";
        rays_in_t base = make_rays_in(scen("UMa_LOS", true), 3, method, 161, std::string(method) == "38.901" ? 1 : 2);
        base.i_freq = mf ? 1 : 0;
        {
            CHECK_THROWS_WITH(quadriga_lib::ssf_rays(base.sp, base.f.tx, base.f.rx, base.fc, base.f.lsp, base.st.mu,
                                                     base.st.sigma, base.cl.delay, base.cl.power, base.cl.aod,
                                                     base.cl.eod, base.cl.aoa, base.cl.eoa, base.rnd, "bogus",
                                                     base.method, base.i_freq,
                                                     base.f.use_eps ? base.f.eps : arma::cx_mat()),
                              "Input 'flags' has the unknown flag 'bogus'; allowed: 'nophase', 'polvar', 'sns', 'nearfield'.");
        }
        auto qd = [](rays_in_t &x) { x.method = "quadriga", x.i_freq = 0, x.rnd = x.rnd.slices(0, 0); };
        std::vector<std::pair<mut_t, std::string>> bad = {
            {[](rays_in_t &x) { x.method = "QuaDRiGa"; },
             "Input 'method' must be '38.901', '38.901_MF', '38.901_LB', '38.901_MF_LB' or 'quadriga'."},
            {[](rays_in_t &x) { x.sp["NumSubPaths"] = 0.0; },
             "Value of 'NumSubPaths' must be an integer from 1 to 1000."},
            {[](rays_in_t &x) { x.f.rx = x.f.rx.rows(0, 1); }, "Input 'rx_pos' must have 3 rows."},
            {[](rays_in_t &x) { x.f.tx = x.f.tx.cols(0, 1); },
             "Number of columns in 'tx_pos' must be 1 or match the number of columns in 'rx_pos'."},
            {[](rays_in_t &x) { x.fc.reset(); }, "Input 'center_freq' cannot be empty."},
            {[](rays_in_t &x) { x.fc(0) = 0.0; }, "Input 'center_freq' must be finite and > 0."},
            {[](rays_in_t &x) { x.i_freq = x.fc.n_elem; },
             is_qd ? "Input 'i_freq' must select the first frequency for method 'quadriga'."
                   : "Input 'i_freq' is out of range for " + std::to_string(base.fc.n_elem) + " frequencies."},
            {[qd](rays_in_t &x) { qd(x), x.i_freq = 1, x.fc = arma::vec{3.5e9, 28e9}; },
             "Input 'i_freq' must select the first frequency for method 'quadriga'."},
            {[](rays_in_t &x) { x.f.lsp = x.f.lsp.rows(0, 1); }, "Input 'lsp' must have size [n_link, n_freq, 8]."},
            {[](rays_in_t &x) { x.st.mu = x.st.mu.slices(0, 6); },
             "Input 'lsp_mu' must have size [n_link, n_freq, 8]."},
            {[](rays_in_t &x) { x.st.sigma = x.st.sigma.rows(1, 2); },
             "Input 'lsp_sigma' must have size [n_link, n_freq, 8]."},
            {[](rays_in_t &x) { x.cl.power = x.cl.power.cols(0, 5); },
             "Input 'power' must have size [n_link, n_slot, n_freq]."},
            {[](rays_in_t &x) { x.rnd = x.rnd.cols(0, 3370); },
             "Input 'rnd_ray' must have size [n_link, 3372, n_freq] or [n_link, 3372, 1] for the TR methods or "
             "[n_link, 3372, 1] for 'quadriga'."},
            {[](rays_in_t &x) { x.f.use_eps = false; },
             "Input 'gr_eps' is required when 'GR_enabled' is set."},
            {[](rays_in_t &x) { x.f.eps = x.f.eps.rows(0, 1); }, "Input 'gr_eps' must have size [n_link, n_freq]."},
            {[](rays_in_t &x) { x.f.eps(0, 0).real(NAN); }, "Ground permittivity 'gr_eps' must be finite, with real part >= 1 and imaginary part <= 0."},
            {[](rays_in_t &x) { x.f.eps(1, 0).real(0.99); }, "Ground permittivity 'gr_eps' must be finite, with real part >= 1 and imaginary part <= 0."},
            {[](rays_in_t &x) { x.f.eps(2, 0).imag(1e-9); }, "Ground permittivity 'gr_eps' must be finite, with real part >= 1 and imaginary part <= 0."},
            {[](rays_in_t &x) { x.f.eps(0, 0).imag(INFINITY); }, "Ground permittivity 'gr_eps' must be finite, with real part >= 1 and imaginary part <= 0."},
            {[](rays_in_t &x) { x.f.rx(2, 1) = -0.1; }, "Ground reflection requires z >= 0 in 'tx_pos' and 'rx_pos'."},
            {[](rays_in_t &x) { x.f.tx(2, 1) = -0.1; }, "Ground reflection requires z >= 0 in 'tx_pos' and 'rx_pos'."},
            {[](rays_in_t &x) { x.cl.power(1, 4, x.i_freq) = -1e-12; }, "Input 'power' must be finite and >= 0."},
            {[](rays_in_t &x) { x.st.mu(2, x.i_freq, 5) = NAN; }, "Input 'lsp_mu' must be finite."},
            {[](rays_in_t &x) { x.st.mu(0, x.i_freq, 7) = INFINITY; }, "Input 'lsp_mu' must be finite."},
            {[](rays_in_t &x) { x.st.sigma(1, x.i_freq, 7) = -0.1; }, "Input 'lsp_sigma' must be finite and >= 0."},
            {[](rays_in_t &x) { x.rnd(2, 1000, x.i_freq) = NAN; }, "Input 'rnd_ray' must be finite."}};
        const char *geo[5] = {"delay", "aod", "eod", "aoa", "eoa"};
        for (int a = 0; a < 5; ++a)
        {
            bad.push_back({[a](rays_in_t &x)
                           {
                               arma::cube *c[5] = {&x.cl.delay, &x.cl.aod, &x.cl.eod, &x.cl.aoa, &x.cl.eoa};
                               *c[a] = c[a]->cols(0, 5);
                           },
                           "Input '" + std::string(geo[a]) +
                               "' must have size [n_link, n_slot, n_freq] for the methods '38.901_MF' and "
                               "'38.901_MF_LB', else [n_link, n_slot, 1]."});
            bad.push_back({[a](rays_in_t &x)
                           {
                               arma::cube *c[5] = {&x.cl.delay, &x.cl.aod, &x.cl.eod, &x.cl.aoa, &x.cl.eoa};
                               (*c[a])(2, 7, x.method == "38.901_MF" ? x.i_freq : 0) = NAN;
                           },
                           "Input '" + std::string(geo[a]) + "' must be finite."});
        }
        if (mf)
            bad.push_back({[](rays_in_t &x) { x.cl.delay = x.cl.delay.slices(0, 0); },
                           "Input 'delay' must have size [n_link, n_slot, n_freq] for the methods '38.901_MF' and "
                           "'38.901_MF_LB', else [n_link, n_slot, 1]."});
        else if (!is_qd) // "quadriga" takes the one-frequency inputs of the "38.901" base as they are
        {
            bad.push_back({[](rays_in_t &x) { x.fc = arma::vec{3.5e9, 28e9}; },
                           "Input 'center_freq' must have one element for method '38.901'; use a multi-frequency method for "
                           "several frequencies."});
            bad.push_back({[qd](rays_in_t &x) { qd(x), x.rnd(0, 3371, 0) = 1.5; },
                           "Values of block 14 of 'rnd_ray' must be in [0, 1]."});
        }
        else // all frequencies are used
        {
            bad.push_back({[](rays_in_t &x) { x.polvar = true; },
                           "Flag 'polvar' applies to the TR methods only."});
            bad.push_back({[](rays_in_t &x) { x.f.lsp(1, 0, 7) = 0.0; }, "Input 'lsp' must be finite and > 0."});
            bad.push_back({[](rays_in_t &x) { x.rnd = arma::join_slices(x.rnd, x.rnd); },
                           "Input 'rnd_ray' must have size [n_link, 3372, n_freq] or [n_link, 3372, 1] for the TR "
                           "methods or [n_link, 3372, 1] for 'quadriga'."});
            bad.push_back({[](rays_in_t &x) { x.cl.power(1, 4, 1) = NAN; }, "Input 'power' must be finite and >= 0."});
            bad.push_back({[](rays_in_t &x) { x.st.mu(2, 1, 5) = NAN; }, "Input 'lsp_mu' must be finite."});
            bad.push_back({[](rays_in_t &x) { x.st.sigma(1, 1, 7) = -1.0; },
                           "Input 'lsp_sigma' must be finite and >= 0."});
        }

        // Values that are not used: other frequencies and block 14 for the TR methods, other LSP slices, heights and
        // permittivity without the ground reflection
        const std::vector<mut_t> good = {
            [](rays_in_t &) {},
            [](rays_in_t &x)
            {
                const arma::uword k = 1 - x.i_freq;
                if (x.fc.n_elem == 2 && x.method != "quadriga")
                    x.cl.power(1, 4, k) = NAN, x.st.mu(2, k, 5) = NAN, x.st.sigma(1, k, 7) = -1.0,
                    x.rnd(2, 1000, k) = NAN, x.cl.delay(2, 7, k) = NAN;
            },
            [](rays_in_t &x)
            {
                x.st.mu(0, x.i_freq, 0) = NAN, x.st.sigma(0, x.i_freq, 3) = NAN;
                if (x.method != "quadriga") // the TR methods do not read the XPR LSP
                    x.f.lsp(1, 0, 7) = NAN;
            },
            [](rays_in_t &x) { x.rnd(0, 3371, x.i_freq) = (x.method == "quadriga") ? 1.0 : 1.5; },
            [](rays_in_t &x) { x.sp["GR_enabled"] = 0.0, x.f.use_eps = false, x.f.rx(2, 1) = -0.1; },
            [](rays_in_t &x) { x.sp["GR_enabled"] = 0.0, x.f.eps = arma::cx_mat(1, 1, arma::fill::zeros); }};
        for (size_t i = 0; i < bad.size() + good.size(); ++i)
        {
            rays_in_t x = base;
            if (i < bad.size())
                bad[i].first(x);
            else
                good[i - bad.size()](x);
            INFO("method " << method << ", case " << i);
            if (i < bad.size())
                CHECK_THROWS_MATCHES(call(x), std::invalid_argument, Message(bad[i].second));
            else
            {
                if (x.sp["GR_enabled"] == 0.0) // the slots of ssf_clusters change with the ground reflection
                    x.cl = run(x.sp, x.f, x.method);
                CHECK_NOTHROW(call(x));
            }
        }
    }
}

TEST_CASE("ssf_rays - 38.901_LB decorrelates the taps of separately dropped UTs (TR 38.901 clause 7.6.2.2 item 2)")
{
    // UMi NLOS at 3.5 GHz, Tx at (0, 0, 10), n UT pairs 5 lambda apart at 50 to 300 m, every UT its own drop (one
    // batch). Tap power per cluster: |sum over its rays of sqrt(P_m)·J_tt·exp(-j·2·pi·(d3D + c·tau_m)/lambda)|^2 / P_n,
    // correlated over all pairs and clusters. "38.901": the rays of a cluster share their delay and their phases vary
    // over SC_lambda, so the taps stay correlated; "38.901_LB": the ray delays vary over lambda_tau, so they do not
    const spmap sp = read_v19("UMi_NLOS");
    const arma::vec fc = {3.5e9};
    const double c0 = 299792458.0, lambda = c0 / fc[0], pi = arma::datum::pi;
    const arma::uword n = 150;
    qd_uniform U(91);
    arma::mat rx(3, 2 * n), tx = {0.0, 0.0, 10.0};
    tx = tx.t();
    for (arma::uword i = 0; i < n; ++i)
    {
        const double phi = U(-pi, pi), r = U(50.0, 300.0), az = U(-pi, pi);
        rx(0, i) = r * std::cos(phi), rx(1, i) = r * std::sin(phi), rx(2, i) = 1.5;
        rx(0, n + i) = rx(0, i) + 5.0 * lambda * std::cos(az), rx(1, n + i) = rx(1, i) + 5.0 * lambda * std::sin(az);
        rx(2, n + i) = 1.5;
    }
    auto taps = [&](const std::string &method)
    {
        arma::cube ph;
        arma::mat rnd, rc, rf, rr, eod;
        arma::cube lsp, mu, sg, D, P, AOD, EOD, AOA, EOA;
        arma::vec toa;
        ph = quadriga_lib::gbsm_init(sp, "lsf", {}, -1, 7, "Exp256");
        rnd = quadriga_lib::gbsm_draw(sp, "lsf", ph, tx, rx, {}, -1, {}, "Exp256");
        lsp = quadriga_lib::lsp_generate(sp, fc, tx, rx, rnd, arma::mat(), {}, &toa, nullptr, &eod, &mu, &sg);
        ph = quadriga_lib::gbsm_init(sp, "cluster", {}, -1, 7, "Exp256");
        rc = quadriga_lib::gbsm_draw(sp, "cluster", ph, tx, rx, {}, -1, {}, "Exp256");
        ph = quadriga_lib::gbsm_init(sp, "clsf", {}, 0, 7, "Exp256");
        rf = quadriga_lib::gbsm_draw(sp, "clsf", ph, tx, rx, {}, 0, {}, "Exp256");
        ph = quadriga_lib::gbsm_init(sp, "ray", {}, 0, 7, "Exp256");
        rr = quadriga_lib::gbsm_draw(sp, "ray", ph, tx, rx, {}, 0, {}, "Exp256", {}, fc);
        quadriga_lib::ssf_clusters(sp, tx, rx, lsp, rc, D, P, AOD, EOD, AOA, EOA, method, arma::cube(rf.memptr(), rf.n_rows, rf.n_cols, 1),
                                   {}, eod, toa);
        const std::vector<quadriga_lib::gbsm_rays> rays =
            quadriga_lib::ssf_rays(sp, tx, rx, fc, lsp, mu, sg, D, P, AOD, EOD, AOA, EOA,
                                   arma::cube(rr.memptr(), rr.n_rows, rr.n_cols, 1), {}, method);
        const arma::uword N = (arma::uword)sp.at("NumClusters") - 1, M = (arma::uword)sp.at("NumSubPaths");
        arma::mat t(2 * n, N);
        for (arma::uword l = 0; l < 2 * n; ++l)
        {
            const double d3 = arma::norm(rx.col(l) - tx);
            for (arma::uword c = 0; c < N; ++c)
            {
                std::complex<double> s = 0.0;
                double p = 0.0;
                for (arma::uword m = 0; m < M; ++m)
                {
                    const arma::uword i = 1 + c * M + m;
                    const std::complex<double> J(rays[l].polmat(0, i, 0), rays[l].polmat(1, i, 0));
                    s += std::sqrt(rays[l].power(i, 0)) * J * std::polar(1.0, -2.0 * pi * (d3 + c0 * rays[l].delay(i)) / lambda);
                    p += rays[l].power(i, 0);
                }
                t(l, c) = p > 0.0 ? std::norm(s) / p : arma::datum::nan;
            }
        }
        // Correlation of the pairs over the clusters with power at both UTs
        std::vector<double> a, b;
        for (arma::uword i = 0; i < n; ++i)
            for (arma::uword c = 0; c < N; ++c)
                if (std::isfinite(t(i, c)) && std::isfinite(t(n + i, c)))
                    a.push_back(t(i, c)), b.push_back(t(n + i, c));
        return arma::as_scalar(arma::cor(arma::vec(a), arma::vec(b)));
    };
    const double r_tr = taps("38.901"), r_lb = taps("38.901_LB");
    QD_DIAG("\n# diag: tap-power correlation of separate drops 5 lambda apart: 38.901 %.3f, 38.901_LB %.3f\n", r_tr, r_lb);
    INFO("38.901 " << r_tr << ", 38.901_LB " << r_lb);
    CHECK(r_tr > 0.8);
    CHECK(std::abs(r_lb) < 0.2);
}

TEST_CASE("ssf_rays - 38.901_LB checks the range of block 14")
{
    rays_in_t x = make_rays_in(scen("UMi_NLOS"), 2, "38.901_LB", 97);
    const arma::uword b14 = 13 * x.N * x.M + x.N;
    x.rnd(1, b14 + 3, 0) = 1.0 + 1e-12;
    CHECK_THROWS_MATCHES(call(x), std::invalid_argument, Message("Values of block 14 of 'rnd_ray' must be in [0, 1]."));
}

TEST_CASE("ssf_rays - the TR methods take one slice of rnd_ray as the set of i_freq")
{
    for (const char *method : {"38.901_MF", "38.901_MF_LB"})
    {
        rays_in_t in = make_rays_in(scen("UMa_LOS", true), 3, method, 101, 2);
        in.i_freq = 1;
        const auto full = call(in);
        rays_in_t one = in;
        one.rnd = in.rnd.slices(1, 1);
        const auto r1 = call(one);
        INFO("method " << method);
        for (arma::uword l = 0; l < 3; ++l)
            CHECK(same(full[l], r1[l]));
        one.rnd = in.rnd.slices(0, 0); // another set gives other rays
        CHECK_FALSE(same(call(one)[0], full[0]));
    }
}

// TR 38.901 clause 7.6.14.1.3 (stochastic model of spatial non-stationarity at the TRP): the regions of 'sns'
// against a transcription of steps I and II with an inverse CDF by bisection, the GR and sub-cluster sharing, the
// shared draws of the multi-frequency method, the distribution of the affected share and of the corners (bounds of
// 5 standard deviations for independent links), the clip of V, and the checks of 'rnd_cluster'
TEST_CASE("ssf_rays - sns: visibility regions of TR 38.901 clause 7.6.14.1.3")
{
    const arma::uword n_link = 2000;
    auto cluster_set = [](arma::uword n, arma::uword N, unsigned seed)
    {
        arma::arma_rng::set_seed(seed);
        arma::mat x(n, 14 * N + 5, arma::fill::randu); // the "cluster" set: SNS columns from 10·N
        x.cols(11 * N, 12 * N - 1) = arma::randn<arma::mat>(n, N);
        x.col(14 * N + 1) = arma::randn<arma::vec>(n);
        return x;
    };
    auto cdf = [](double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); };
    auto tn_inv = [&](double u, double mu, double sd) // truncated normal on [0, 1] by bisection of its CDF
    {
        const double lo = cdf(-mu / sd), hi = cdf((1.0 - mu) / sd), target = lo + u * (hi - lo);
        double a = 0.0, b = 1.0;
        for (int i = 0; i < 200; ++i)
        {
            const double m = 0.5 * (a + b);
            (cdf((m - mu) / sd) < target ? a : b) = m;
        }
        return 0.5 * (a + b);
    };
    auto run_sns = [](const rays_in_t &in, const arma::mat &rc)
    {
        return quadriga_lib::ssf_rays(in.sp, in.f.tx, in.f.rx, in.fc, in.f.lsp, in.st.mu, in.st.sigma, in.cl.delay,
                                      in.cl.power, in.cl.aod, in.cl.eod, in.cl.aoa, in.cl.eoa, in.rnd, "sns", in.method,
                                      in.i_freq, in.f.use_eps ? in.f.eps : arma::cx_mat(), rc);
    };

    // UMa LOS with the ground reflection (TR method and "quadriga" at two frequencies) and InH NLOS (A = 0)
    for (const char *name : {"UMa_LOS", "UMa_LOS_qd", "InH_NLOS"})
    {
        INFO("case " << name);
        const bool qd = std::string(name) == "UMa_LOS_qd", gr = std::string(name) != "InH_NLOS";
        rays_in_t in = make_rays_in(scen(qd ? "UMa_LOS" : name, gr), n_link, qd ? "quadriga" : "38.901", 21, qd ? 2 : 1);
        spmap c = in.sp;
        quadriga_lib::scenpar_validate(c);
        const double mu = c.at("SNS_mu"), sd = c.at("SNS_sigma"), A = c.at("SNS_A"), B = c.at("SNS_B");
        const double R = c.at("SNS_R"), dsd = std::sqrt(c.at("SNS_delta_var"));
        const arma::uword N = in.N, M = in.M, G = in.G, n_ray = 1 + G + N * M, F = qd ? 2 : 1;
        const arma::mat rc = cluster_set(n_link, N, 7);
        const auto rays = run_sns(in, rc);
        REQUIRE(rays.size() == n_link);

        double d_max = 0.0, n_aff = 0.0, n_cl = 0.0, n_left = 0.0, n_up = 0.0, pr_sum = 0.0;
        for (arma::uword l = 0; l < n_link; ++l)
        {
            const quadriga_lib::gbsm_rays &r = rays[l];
            REQUIRE(r.is_valid() == "");
            REQUIRE(arma::size(r.vis_region) == arma::size(4, n_ray, F));
            const double pr = tn_inv(rc(l, 14 * N + 4), mu, sd);
            pr_sum += pr;
            for (arma::uword k = 0; k < F; ++k)
            {
                // Cluster power of a slot: LOS with the whole K-factor share (LOS and GR rays), the GR slot not a cluster
                auto Pk = [&](arma::uword s) { return (s == 0 && G) ? in.cl.power(l, 0, k) + in.cl.power(l, 1, k) : in.cl.power(l, s, k); };
                double p_max = 0.0;
                for (arma::uword s = 0; s < 1 + G + N; ++s)
                    if (s != 1 || !G)
                        p_max = std::max(p_max, Pk(s));
                for (arma::uword s = 0; s < 1 + G + N; ++s)
                {
                    const bool los = s == 0, is_gr = G && s == 1;
                    const arma::uword cs = is_gr ? 0 : s, n = los || is_gr ? 0 : s - 1 - G; // the cluster of the slot
                    auto col = [&](arma::uword j) { return los || is_gr ? 14 * N + j : (10 + j) * N + n; };
                    const double P = Pk(cs);
                    double e[4] = {0.0, 1.0, 1.0, 1.0};
                    if (rc(l, col(0)) < pr)
                    {
                        double V = B + dsd * rc(l, col(1));
                        if (A != 0.0 && P > 0.0)
                            V += A * std::exp(-(10.0 * std::log10(p_max) - 10.0 * std::log10(P)) / R);
                        V = std::min(std::max(V, 0.0), 1.0);
                        e[2] = V + (1.0 - V) * rc(l, col(2));
                        e[3] = e[2] > 0.0 ? std::min(V / e[2], 1.0) : 0.0;
                        const double uc = rc(l, col(3));
                        const bool left = uc < 0.5, up = std::fmod(2.0 * uc, 1.0) < 0.5;
                        e[0] = in.cl.aod(l, cs, 0) + (left ? 0.5 : -0.5) * arma::datum::pi;
                        e[1] = up ? 1.0 : -1.0;
                        if (!is_gr && P > 0.0 && k == 0)
                            n_aff += 1.0, n_left += left, n_up += up;
                    }
                    if (!is_gr && P > 0.0 && k == 0)
                        n_cl += 1.0;
                    // Every ray of the slot carries the region (LOS 0, GR 1, NLOS 1 + G + n·M + m)
                    const arma::uword i0 = (s < 1 + G) ? s : 1 + G + n * M, i1 = (s < 1 + G) ? s : i0 + M - 1;
                    for (arma::uword i = i0; i <= i1; ++i)
                    {
                        d_max = std::max(d_max, std::abs(wrap_rad(r.vis_region(0, i, k) - e[0])));
                        for (int j = 1; j < 4; ++j)
                            d_max = std::max(d_max, std::abs(r.vis_region(j, i, k) - e[j]));
                    }
                }
            }
        }
        CHECK(d_max < 1e-9);

        // Share of the affected clusters: E[Pr_sns] of the truncated normal; the per-link share has a standard
        // deviation below 0.5, so 5 sigma of the mean over n_link links is below 2.5 / sqrt(n_link)
        const double a0 = -mu / sd, b0 = (1.0 - mu) / sd;
        auto pdf = [](double x) { return std::exp(-0.5 * x * x) / std::sqrt(2.0 * arma::datum::pi); };
        const double mean_pr = mu + sd * (pdf(a0) - pdf(b0)) / (cdf(b0) - cdf(a0));
        CHECK(std::abs(pr_sum / (double)n_link - mean_pr) < 2.5 / std::sqrt((double)n_link));
        CHECK(std::abs(n_aff / n_cl - mean_pr) < 2.5 / std::sqrt((double)n_link));
        CHECK(std::abs(n_left / n_aff - 0.5) < 2.5 / std::sqrt(n_aff));
        CHECK(std::abs(n_up / n_aff - 0.5) < 2.5 / std::sqrt(n_aff));
    }

    // V above 1 is clipped: B = 0.95 with a large delta variance; clipped regions are the whole array
    {
        spmap sp = scen("UMa_NLOS");
        sp["SNS_B"] = 0.95, sp["SNS_delta_var"] = 0.01, sp["SNS_mu"] = 1.0, sp["SNS_sigma"] = 0.0;
        rays_in_t in = make_rays_in(sp, 200, "38.901", 5);
        const arma::mat rc = cluster_set(200, in.N, 8);
        const auto rays = run_sns(in, rc);
        arma::uword n_full = 0;
        for (const auto &r : rays)
            n_full += arma::accu(r.vis_region.row(2) == 1.0 && r.vis_region.row(3) == 1.0);
        CHECK(n_full > 0);
    }

    // Multi-frequency method: the same draws at both frequencies (affected flag, sides), V from each frequency
    {
        rays_in_t in = make_rays_in(scen("UMi_NLOS"), 50, "38.901_MF", 9, 2);
        const arma::mat rc = cluster_set(50, in.N, 10);
        in.i_freq = 0;
        const auto r0 = run_sns(in, rc);
        in.i_freq = 1;
        const auto r1 = run_sns(in, rc);
        bool same_sides = true;
        for (arma::uword l = 0; l < 50; ++l)
            same_sides = same_sides && arma::approx_equal(r0[l].vis_region.slice(0).rows(0, 1), r1[l].vis_region.slice(0).rows(0, 1), "absdiff", 0.0) &&
                         arma::all(arma::vectorise((r0[l].vis_region.slice(0).row(2) < 1.0) == (r1[l].vis_region.slice(0).row(2) < 1.0)));
        CHECK(same_sides);
    }

    // Without sns: no regions; the checks of rnd_cluster
    {
        rays_in_t in = make_rays_in(scen("UMa_NLOS"), 4, "38.901", 3);
        for (const auto &r : call(in))
            CHECK(r.vis_region.empty());
        arma::mat rc = cluster_set(4, in.N, 11);
        CHECK_THROWS_AS(run_sns(in, rc.cols(0, rc.n_cols - 2)), std::invalid_argument);
        rc(0, 10 * in.N) = 1.5;
        CHECK_THROWS_AS(run_sns(in, rc), std::invalid_argument);
    }
}

// TR 38.901 clause 7.6.13 (near field): 'nearfield' writes nf_scale = 1 for LOS and GR, s = 1 for the NF_k1 clusters
// of largest coefficient power at each frequency (equal powers: lower index first) and s = F^-1(u_n) of
// Beta(NF_alpha, NF_beta) for the other clusters, u_n the column 9·N + n of the "cluster" set, shared by all rays of a
// cluster and by all frequencies; without NF values the NLOS rays get NaN (plane wave). Oracles: closed-form inverse
// CDFs (Beta(1, 1): u; Beta(2, 1): sqrt(u); Beta(1, 2): 1 - sqrt(1 - u)), and the Beta moments for the v19 values
// (bounds of 6 standard deviations for independent links)
TEST_CASE("ssf_rays - nearfield: near-field scale of TR 38.901 clause 7.6.13")
{
    auto cluster_set = [](arma::uword n, arma::uword N, unsigned seed)
    {
        arma::arma_rng::set_seed(seed);
        arma::mat x(n, 14 * N + 5, arma::fill::randu);
        x.cols(11 * N, 12 * N - 1) = arma::randn<arma::mat>(n, N); // SNS delta values
        x.col(14 * N + 1) = arma::randn<arma::vec>(n);
        return x;
    };
    auto run_nf = [](const rays_in_t &in, const arma::mat &rc)
    {
        return quadriga_lib::ssf_rays(in.sp, in.f.tx, in.f.rx, in.fc, in.f.lsp, in.st.mu, in.st.sigma, in.cl.delay,
                                      in.cl.power, in.cl.aod, in.cl.eod, in.cl.aoa, in.cl.eoa, in.rnd, "nearfield", in.method,
                                      in.i_freq, in.f.use_eps ? in.f.eps : arma::cx_mat(), rc);
    };
    // Checks every ray of every link against the rule; inv: the inverse CDF; returns the s of the non-k1 clusters
    auto check = [](const rays_in_t &in, const std::vector<quadriga_lib::gbsm_rays> &rays, const arma::mat &rc,
                    arma::uword k1, const std::function<double(double)> &inv, arma::uword F, bool &k1_not_first)
    {
        const arma::uword N = in.N, M = in.M, G = in.G;
        std::vector<double> s_out;
        double d_max = 0.0;
        for (arma::uword l = 0; l < rays.size(); ++l)
        {
            const quadriga_lib::gbsm_rays &r = rays[l];
            REQUIRE(r.is_valid() == "");
            REQUIRE(arma::size(r.nf_scale) == arma::size(1 + G + N * M, F));
            for (arma::uword k = 0; k < F; ++k)
            {
                const arma::uword kp = F > 1 ? k : in.i_freq; // power slice of the output frequency
                std::vector<arma::uword> ord(N);
                for (arma::uword n = 0; n < N; ++n)
                    ord[n] = n;
                std::stable_sort(ord.begin(), ord.end(), [&](arma::uword a, arma::uword b)
                                 { return in.cl.power(l, 1 + G + a, kp) > in.cl.power(l, 1 + G + b, kp); });
                for (arma::uword s = 0; s < 1 + G; ++s) // NaN counts as a mismatch
                    d_max = std::max(d_max, std::abs(r.nf_scale(s, k) - 1.0) <= 1e-12 ? 0.0 : 1.0);
                for (arma::uword j = 0; j < N; ++j)
                {
                    const arma::uword n = ord[j];
                    const double e = j < k1 ? 1.0 : inv(rc(l, 9 * N + n));
                    if (j < k1 && n >= k1)
                        k1_not_first = true;
                    if (j >= k1 && k == 0)
                        s_out.push_back(e);
                    for (arma::uword m = 0; m < M; ++m)
                    {
                        const double v = r.nf_scale(1 + G + n * M + m, k);
                        d_max = std::max(d_max, std::isnan(e) ? (std::isnan(v) ? 0.0 : 1.0) : (std::abs(v - e) <= 1e-9 ? 0.0 : 1.0));
                    }
                }
            }
        }
        CHECK(d_max < 1e-9);
        return s_out;
    };

    // Closed-form inverse CDFs: UMi NLOS ("38.901"), UMa LOS with the ground reflection ("38.901"), and "quadriga"
    // at two frequencies
    for (const char *name : {"UMi_NLOS", "UMa_LOS", "UMa_LOS_qd"})
    {
        INFO("case " << name);
        const bool qd = std::string(name) == "UMa_LOS_qd";
        for (const auto &ab : std::vector<std::pair<double, double>>{{1.0, 1.0}, {2.0, 1.0}, {1.0, 2.0}})
        {
            INFO("Beta(" << ab.first << ", " << ab.second << ")");
            spmap sp = scen(qd ? "UMa_LOS" : name, !qd && std::string(name) == "UMa_LOS");
            sp["NF_alpha"] = ab.first, sp["NF_beta"] = ab.second;
            const arma::uword F = qd ? 2 : 1;
            rays_in_t in = make_rays_in(sp, 300, qd ? "quadriga" : "38.901", 31, F);
            const arma::mat rc = cluster_set(300, in.N, 5);
            const auto rays = run_nf(in, rc);
            const double a = ab.first, b = ab.second;
            const std::function<double(double)> inv = [a, b](double u)
            { return a == b ? u : (a > b ? std::sqrt(u) : 1.0 - std::sqrt(1.0 - u)); };
            bool k1_not_first = false;
            spmap c = sp;
            quadriga_lib::scenpar_validate(c);
            check(in, rays, rc, (arma::uword)c.at("NF_k1"), inv, F, k1_not_first);
            CHECK(k1_not_first); // the ranking follows the powers, not the cluster index
        }
    }

    // v19 values: moments of Beta(NF_alpha, NF_beta) over 2000 independent links
    for (const char *name : {"UMi_NLOS", "InH_NLOS"})
    {
        INFO("case " << name);
        rays_in_t in = make_rays_in(scen(name), 2000, "38.901", 17);
        spmap c = in.sp;
        quadriga_lib::scenpar_validate(c);
        const double a = c.at("NF_alpha"), b = c.at("NF_beta");
        const arma::mat rc = cluster_set(2000, in.N, 6);
        const auto rays = run_nf(in, rc);
        std::vector<double> s; // the library values of the non-k1 clusters with power > 0
        for (arma::uword l = 0; l < rays.size(); ++l)
        {
            std::vector<arma::uword> ord(in.N);
            for (arma::uword n = 0; n < in.N; ++n)
                ord[n] = n;
            std::stable_sort(ord.begin(), ord.end(), [&](arma::uword x, arma::uword y)
                             { return in.cl.power(l, 1 + in.G + x, 0) > in.cl.power(l, 1 + in.G + y, 0); });
            for (arma::uword j = (arma::uword)c.at("NF_k1"); j < in.N; ++j)
                if (in.cl.power(l, 1 + in.G + ord[j], 0) > 0.0)
                    s.push_back(rays[l].nf_scale(1 + in.G + ord[j] * in.M, 0));
        }
        const arma::vec x(s);
        const double mean = a / (a + b), var = a * b / ((a + b) * (a + b) * (a + b + 1.0));
        CHECK(x.min() > 0.0);
        CHECK(x.max() <= 1.0);
        CHECK(std::abs(arma::mean(x) - mean) < 6.0 * std::sqrt(var / (double)x.n_elem));
        CHECK(std::abs(arma::var(x) - var) < 0.05 * var);
    }

    // Equal powers: the lower cluster index first (k1 = 2 in UMi: clusters 0 and 1 get s = 1)
    {
        rays_in_t in = make_rays_in(scen("UMi_NLOS"), 20, "38.901", 13);
        for (arma::uword n = 0; n < in.N; ++n)
            in.cl.power.col(1 + in.G + n).fill(1.0 / (double)in.N);
        const arma::mat rc = cluster_set(20, in.N, 9);
        for (const auto &r : run_nf(in, rc))
            for (arma::uword n = 0; n < in.N; ++n)
                CHECK((r.nf_scale(1 + in.G + n * in.M, 0) == 1.0) == (n < 2));
    }

    // Without NF values: LOS and GR 1, NLOS NaN; without the flag: empty; rnd_cluster checks
    {
        spmap sp = scen("UMa_LOS", true);
        sp["NF_alpha"] = 0.0, sp["NF_beta"] = 0.0;
        rays_in_t in = make_rays_in(sp, 20, "38.901", 3);
        const arma::mat rc = cluster_set(20, in.N, 7);
        bool unused = false;
        check(in, run_nf(in, rc), rc, 0, [](double) { return arma::datum::nan; }, 1, unused);
        for (const auto &r : call(in))
            CHECK(r.nf_scale.empty());
        CHECK_THROWS_AS(run_nf(in, rc.cols(0, rc.n_cols - 2)), std::invalid_argument);
        arma::mat bad = rc;
        bad(0, 9 * in.N) = 1.5;
        CHECK_THROWS_AS(run_nf(in, bad), std::invalid_argument);
    }
}
