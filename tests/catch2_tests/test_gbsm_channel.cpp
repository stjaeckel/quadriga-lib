// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Tests of gbsm_channel: channel coefficients per snapshot for the mobilities "phase" and "drift", the
// outputs "taps" and "rays", the frequency index, the validity report in 'par', the snapshot count, the QRT route,
// thread independence and validation.
// Oracles in this file: per snapshot the paths of ssf_paths at the snapshot positions, restricted to the rays with
// power > 0 at i_freq plus LOS and GR, passed to get_channels_planar (arrays at the ray-data positions) or
// get_channels_spherical (arrays at the snapshot positions); the tap sums with per-element delays weighted by the ray
// powers; b_med (lower weighted median) and b_eff = (sum P / sum (P / b²))^(1/2) from the scatterers; the limits
// sqrt(lambda·b_eff / 8) and 0.2·b_med and the displacement ratios; ray_loss_dB as a factor on the path gains of
// ssf_paths (after its K rescale). Fixture: make_rays of qd_test_rays.hpp (Tx (3,
// -4, 25), Rx (120, 45, 1.5)). Supporting tasks: ssf_paths, get_channels_planar, get_channels_spherical,
// generate_antenna, ssf_scatterers, gbsm_paths2rays, qrt_paths_from_scatterers, qrt_file_*.
// Units: [m], [s], [rad], [Hz].
// Tolerances: coefficients 1e-12 relative to the largest coefficient of the snapshot (sums over rays can cancel), 1e-5
// where the library interpolates the antennas in single precision (AVX2, the default kernel); phases 2e-5 rad there;
// delays 1e-12 relative to the largest delay; displacements up to 1 m, so that different evaluation orders of the
// displacement phase agree within 1e-12; QRT route: float32 storage, per path the length bound
// dL = 1e-7·(sum of the absolute coordinates of Tx, FBS, LBS, Rx), coefficients (k·dL + 1e-6)·abs(c).

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_exception.hpp>

#include "quadriga_lib.hpp"
#include "quadriga_gbsm.hpp"
#include "qd_test_diag.hpp"
#include "qd_test_rays.hpp"

#include <algorithm>
#include <any>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#include "qd_test_flags.hpp"
#endif

using Catch::Matchers::Message;

QD_TEST_DIAG_SWITCH("QD_DIAG_GBSM")

namespace
{
    using rays_t = quadriga_lib::gbsm_rays;
    using arr_t = quadriga_lib::arrayant<double>;
    using chan_t = quadriga_lib::channel<double>;
    const double nan_v = std::numeric_limits<double>::quiet_NaN();

    // Dual-polarised (+-45 deg) 2x2 panel, 8 ports, 5 deg pattern grid
    arr_t panel(double f)
    {
        return quadriga_lib::generate_antenna<double>("3GPP", 5.0, f, {}, {2, 2}, {}, {3});
    }

    arma::vec mirror(const arma::vec &x) { return arma::vec{x(0), x(1), -x(2)}; }

    // Arguments of one call; an empty matrix or vector is passed as nullptr
    struct args_t
    {
        const arr_t *tx, *rx;
        const rays_t *r;
        arma::vec lg = {0.0}, kf;
        arma::mat loss; // ray_loss_dB, [n_ray, n_snap] or [n_ray, 1]
        std::string mob = "auto", out = "rays";
        arma::uword i_freq = 0;
        arma::mat T, R, To, Ro;
        bool o2 = false, abs = false;

        chan_t run() const
        {
            return quadriga_lib::gbsm_channel(
                    *tx, *rx, *r,
                    qdt_flags({{"oxygen", o2}, {"absolute", abs}, {"rays", out == "rays"}, {"phase", mob == "phase"}, {"drift", mob == "drift"}}),
                    i_freq, lg, T, R, To, Ro, kf, loss);
        }
        arma::uword n_snap() const
        {
            return std::max({(arma::uword)1, T.n_cols, R.n_cols, To.n_cols, Ro.n_cols});
        }
        bool drift() const { return mob == "drift" || (mob == "auto" && r->method == "quadriga"); }
        arma::vec col(const arma::mat &m, arma::uword t, const arma::vec &d) const
        {
            return m.empty() ? d : arma::vec(m.col(m.n_cols == 1 ? 0 : t));
        }
    };

    // Expected rays of one snapshot: ssf_paths at the snapshot positions, kept rays at i_freq, get_channels_*
    struct snap_t
    {
        arma::cx_cube coeff;
        arma::cube dl;
        arma::vec gain, len;
        arma::mat M, ang, fbs, lbs;
        arma::uvec ind;
    };
    std::vector<snap_t> ref(const args_t &a)
    {
        const rays_t &r = *a.r;
        const arma::uword n_freq = r.n_freq(), f = a.i_freq;
        const arma::vec z3(3, arma::fill::zeros);
        std::vector<snap_t> out;
        for (arma::uword t = 0; t < a.n_snap(); ++t)
        {
            const arma::vec T = a.col(a.T, t, r.tx_pos), R = a.col(a.R, t, r.rx_pos);
            const arma::vec To = a.col(a.To, t, z3), Ro = a.col(a.Ro, t, z3);
            arma::vec lgv(n_freq, arma::fill::zeros), kfv(n_freq, arma::fill::ones);
            lgv(f) = a.lg(a.lg.n_elem == 1 ? 0 : t);
            if (!a.kf.empty())
                kfv(f) = a.kf(a.kf.n_elem == 1 ? 0 : t);
            arma::mat pg, fbs, lbs;
            arma::vec pl, aod, eod, aoa, eoa;
            arma::cube M;
            arma::u32_vec type;
            arma::uvec ind;
            quadriga_lib::ssf_paths(r, pg, pl, M, qdt_flags({{a.drift() ? "drift" : "phase", true}, {"oxygen", a.o2}}),
                                    lgv, T, R, a.kf.empty() ? arma::vec() : kfv, &aod, &eod, &aoa, &eoa, &fbs, &lbs,
                                    &type, &ind);
            std::vector<arma::uword> v;
            for (arma::uword p = 0; p < ind.n_elem; ++p)
                if (type(p) != 2 || r.power(ind(p), f) > 0.0)
                    v.push_back(p);
            const arma::uvec sel(v);
            snap_t s;
            s.ind = ind.elem(sel), s.gain = pg.col(f), s.gain = s.gain.elem(sel), s.len = pl.elem(sel);
            for (arma::uword j = 0; j < s.ind.n_elem && !a.loss.empty(); ++j) // ray loss after the K rescale
                s.gain(j) *= std::pow(10.0, -0.1 * a.loss(s.ind(j), a.loss.n_cols == 1 ? 0 : t));
            s.M = M.slice(f).cols(sel);
            s.ang = arma::join_rows(arma::join_rows(aod.elem(sel), eod.elem(sel)),
                                    arma::join_rows(aoa.elem(sel), eoa.elem(sel)));
            const double fc = r.center_freq(f);
            if (a.drift())
            {
                s.fbs = fbs.cols(sel), s.lbs = lbs.cols(sel);
                quadriga_lib::get_channels_spherical<double>(*a.tx, *a.rx, T, To, R, Ro, s.fbs, s.lbs, s.gain, s.len, s.M,
                                                             s.coeff, s.dl, fc, qdt_flags({{"absolute", a.abs}}));
            }
            else
            {
                const arma::vec a0 = s.ang.col(0), a1 = s.ang.col(1), a2 = s.ang.col(2), a3 = s.ang.col(3);
                quadriga_lib::get_channels_planar<double>(*a.tx, *a.rx, r.tx_pos, To, r.rx_pos, Ro, a0, a1, a2, a3, s.gain,
                                                          s.len, s.M, s.coeff, s.dl, fc, qdt_flags({{"absolute", a.abs}}));
            }
            out.push_back(s);
        }
        return out;
    }

    // Expected taps of one snapshot: sums per tap index, delays weighted by w (default: rays.power at i_freq; equal
    // weights in a tap whose weight sum is 0); taps ascending
    struct tap_t
    {
        arma::cx_cube coeff;
        arma::cube dl;
        arma::u32_vec tap, n, type; // type: the path type of the rays of the tap, 2 (NLOS) if they differ
    };
    tap_t ref_taps(const rays_t &r, arma::uword f, const snap_t &s, const arma::vec *w_in = nullptr)
    {
        const arma::u32_vec tp = r.tap.elem(s.ind);
        tap_t o;
        o.tap = arma::unique(tp), o.n.zeros(o.tap.n_elem), o.type.zeros(o.tap.n_elem);
        o.coeff.zeros(s.coeff.n_rows, s.coeff.n_cols, o.tap.n_elem), o.dl.zeros(arma::size(o.coeff));
        for (arma::uword q = 0; q < o.tap.n_elem; ++q)
        {
            const arma::uvec in = arma::find(tp == o.tap(q));
            arma::vec w(in.n_elem);
            for (arma::uword j = 0; j < in.n_elem; ++j)
                w(j) = (w_in != nullptr) ? (*w_in)(in(j)) : r.power(s.ind(in(j)), f);
            if (arma::accu(w) == 0.0)
                w.ones();
            for (arma::uword j = 0; j < in.n_elem; ++j)
                o.coeff.slice(q) += s.coeff.slice(in(j)), o.dl.slice(q) += w(j) * s.dl.slice(in(j));
            o.dl.slice(q) /= arma::accu(w), o.n(q) = in.n_elem;
            const arma::u32_vec ty = r.path_type.elem(s.ind.elem(in));
            o.type(q) = arma::all(ty == ty(0)) ? ty(0) : 2;
        }
        return o;
    }

    // Largest abs(a - b) of complex cubes relative to the largest abs(b)
    double cdiff(const arma::cx_cube &a, const arma::cx_cube &b)
    {
        if (arma::size(a) != arma::size(b))
            return 1e300;
        if (b.empty())
            return 0.0;
        const double m = arma::abs(b).max(), d = arma::abs(a - b).max();
        return (m > 0.0) ? d / m : d;
    }

    // Largest abs(a - b) relative to the largest abs(b), for delays, gains and lengths
    template <typename T>
    double rdiff(const T &a, const T &b)
    {
        if (arma::size(a) != arma::size(b))
            return 1e300;
        if (b.empty())
            return 0.0;
        const double m = arma::abs(b).max(), d = arma::abs(a - b).max();
        return (m > 0.0) ? d / m : d;
    }

    // par entry by name; throws if absent
    template <typename T>
    T par(const chan_t &c, const std::string &name)
    {
        for (size_t i = 0; i < c.par_names.size(); ++i)
            if (c.par_names[i] == name)
                return std::any_cast<T>(c.par_data[i]);
        throw std::runtime_error("par entry '" + name + "' not found");
    }
    bool has_par(const chan_t &c, const std::string &name)
    {
        return std::find(c.par_names.begin(), c.par_names.end(), name) != c.par_names.end();
    }

    // Channel of rays output against the oracle: coefficients, delays, path data, tap labels
    void check_rays(const chan_t &c, const args_t &a, const std::vector<snap_t> &e)
    {
        REQUIRE(c.n_snap() == e.size());
        QD_DIAG("\n# diag: rays output vs oracle, %s\nsnapshot,coeff_err,delay_err\n", a.drift() ? "drift" : "phase");
        for (arma::uword t = 0; t < e.size(); ++t)
        {
            INFO("snapshot " << t);
            const double dc = cdiff(c.coeff[t], e[t].coeff), dd = rdiff(c.delay[t], e[t].dl);
            QD_DIAG("%d,%.2e,%.2e\n", (int)t, dc, dd);
            CHECK(dc <= 1e-5);
            CHECK(dd <= 1e-12);
            CHECK(rdiff(c.path_gain[t], e[t].gain) <= 1e-12);
            CHECK(rdiff(c.path_length[t], e[t].len) <= 1e-12);
            CHECK(arma::approx_equal(c.polmat[t], e[t].M, "absdiff", 1e-12));
            CHECK(arma::approx_equal(c.path_angles[t], e[t].ang, "absdiff", 1e-12));
            if (a.drift())
                CHECK((arma::approx_equal(c.fbs_pos[t], e[t].fbs, "absdiff", 1e-12) &&
                       arma::approx_equal(c.lbs_pos[t], e[t].lbs, "absdiff", 1e-12)));
            else
                CHECK((c.fbs_pos.empty() && c.lbs_pos.empty()));
        }
        if (!e.empty())
            CHECK(arma::all(par<arma::u32_vec>(c, "tap") == a.r->tap.elem(e[0].ind)));
        if (!e.empty())
            CHECK(arma::all(par<arma::u32_vec>(c, "path_type") == a.r->path_type.elem(e[0].ind)));
    }

    // Channel of taps output against the tap oracle
    void check_taps(const chan_t &c, const args_t &a, const std::vector<snap_t> &e)
    {
        REQUIRE(c.n_snap() == e.size());
        QD_DIAG("\n# diag: taps output vs oracle, %s\nsnapshot,coeff_err,delay_err\n", a.drift() ? "drift" : "phase");
        for (arma::uword t = 0; t < e.size(); ++t)
        {
            INFO("snapshot " << t);
            const tap_t x = ref_taps(*a.r, a.i_freq, e[t]);
            const double dc = cdiff(c.coeff[t], x.coeff), dd = rdiff(c.delay[t], x.dl);
            QD_DIAG("%d,%.2e,%.2e\n", (int)t, dc, dd);
            CHECK(dc <= 1e-5);
            CHECK(dd <= 1e-12);
            CHECK(arma::all(par<arma::u32_vec>(c, "tap") == x.tap));
            CHECK(arma::all(par<arma::u32_vec>(c, "n_ray_tap") == x.n));
            CHECK(arma::all(par<arma::u32_vec>(c, "path_type") == x.type));
            CHECK(c.path_gain.empty());
        }
    }

    // b_med (lower weighted median over the NLOS rays with P > 0) and b_eff (over all rays with P > 0) per end, at
    // the ray-data positions; NaN where undefined
    void ref_b(const rays_t &r, arma::uword f, double bm[2], double be[2])
    {
        const arma::vec &T = r.tx_pos, &R = r.rx_pos;
        const double d3D = len3(R - T), d_gr = len3(R - mirror(T));
        for (int e = 0; e < 2; ++e)
        {
            std::vector<std::pair<double, double>> nl; // (b, P), ray order
            double sP = 0.0, sQ = 0.0, sN = 0.0;
            for (arma::uword i = 0; i < r.n_ray(); ++i)
            {
                const double P = r.power(i, f);
                if (!(P > 0.0))
                    continue;
                const arma::uword y = r.path_type(i);
                const double b = (y == 0)   ? d3D
                                 : (y == 1) ? d_gr
                                            : len3(e == 0 ? arma::vec(r.fbs_pos.col(i) - T)
                                                          : arma::vec(r.lbs_pos.col(i) - R));
                sP += P, sQ += P / (b * b);
                if (y == 2)
                    nl.push_back({b, P}), sN += P;
            }
            be[e] = (sP > 0.0) ? std::sqrt(sP / sQ) : nan_v;
            std::stable_sort(nl.begin(), nl.end(), [](const auto &x, const auto &y) { return x.first < y.first; });
            bm[e] = nan_v;
            double acc = 0.0;
            for (const auto &x : nl)
                if ((acc += x.second) >= 0.5 * sN)
                {
                    bm[e] = x.first;
                    break;
                }
        }
    }

    // NaN-aware equality within a relative tolerance
    bool same(double a, double b, double tol = 1e-12)
    {
        return (std::isnan(a) && std::isnan(b)) || a == b || std::abs(a - b) <= tol * std::abs(b);
    }
}

TEST_CASE("gbsm_channel - rays output equals get_channels with the paths of ssf_paths")
{
    rays_t r = make_rays(51, true, true, 6, 1, "38.901", true);
    const arr_t tx = panel(3.5e9), rx = panel(3.5e9);
    args_t a{&tx, &rx, &r};
    a.T = arma::mat{{3.0, -4.0, 25.0}, {3.2, -4.1, 25.0}, {3.4, -4.3, 25.1}, {3.5, -4.6, 25.1}}.t();
    a.R = arma::mat{{120.0, 45.0, 1.5}, {120.3, 45.2, 1.5}, {120.6, 45.3, 1.6}, {120.9, 45.5, 1.4}}.t();
    a.To = arma::vec{0.1, -0.2, 0.7};
    a.Ro = arma::vec{0.0, 0.3, -2.0};
    a.lg = {-87.5};

    SECTION("static link gain") {}
    SECTION("oxygen at 60 GHz")
    {
        r.center_freq(0) = 60e9, a.o2 = true;
    }
    SECTION("link gain and K ratio per snapshot")
    {
        a.lg = {-80.0, -80.0, -82.5, -79.0}, a.kf = {1.0, 1.0, 2.5, 0.0};
    }
    SECTION("ray loss per snapshot with K ratios; Inf, a negative loss and the row of the dropped ray")
    {
        a.kf = {0.5, 1.0, 2.0, 2.0};
        a.loss.zeros(r.n_ray(), 4);
        a.loss.row(0) = arma::rowvec{20.0, 0.0, 3.5, arma::datum::inf};            // LOS
        a.loss.row(2) = arma::rowvec{0.0, 12.0, -2.0, 7.0};                        // NLOS
        for (arma::uword i = 0; i < r.n_ray(); ++i)
            if (r.path_type(i) == 2 && r.power(i, 0) == 0.0)
                a.loss.row(i).fill(arma::datum::inf);                              // dropped: ignored
    }
    SECTION("ray loss as [n_ray, 1]")
    {
        a.loss.zeros(r.n_ray(), 1), a.loss(1) = 6.0, a.loss(3) = 30.0;
    }
    for (const char *mob : {"phase", "drift"})
    {
        INFO("mobility " << mob);
        a.mob = mob, a.out = "rays";
        const std::vector<snap_t> e = ref(a);
        REQUIRE(e[0].ind.n_elem == 7); // the zero-power ray is dropped
        check_rays(a.run(), a, e);
        a.out = "taps";
        check_taps(a.run(), a, e);
    }
}

TEST_CASE("gbsm_channel - ray_loss_dB scales single rays after the K rescale")
{
    const rays_t r = make_rays(53, true, true, 6, 1, "38.901", true);
    const arr_t tx = panel(3.5e9), rx = panel(3.5e9);
    for (const char *mob : {"phase", "drift"})
        for (double kf : {0.5, 2.0})
        {
            INFO("mobility " << mob << ", K ratio " << kf);
            args_t a{&tx, &rx, &r};
            a.mob = mob, a.kf = {kf}, a.R = arma::mat{{120.0, 45.0, 1.5}, {120.4, 45.1, 1.5}}.t();
            const chan_t c0 = a.run();
            a.loss.zeros(r.n_ray(), 1), a.loss(0) = 20.0, a.loss(2) = arma::datum::inf; // LOS and one NLOS ray
            const chan_t c1 = a.run();
            REQUIRE(c1.n_snap() == 2);
            for (arma::uword t = 0; t < 2; ++t)
            {
                REQUIRE(c1.coeff[t].n_slices == c0.coeff[t].n_slices); // kept rays and taps do not change
                const arma::uvec kept = arma::find(r.path_type != 2 || r.power.col(0) > 0.0);
                REQUIRE((kept.n_elem == c0.coeff[t].n_slices && kept(0) == 0 && kept(2) == 2));
                for (arma::uword p = 0; p < kept.n_elem; ++p)
                {
                    const double f = (p == 0) ? 0.1 : (p == 2 ? 0.0 : 1.0);
                    const arma::cx_mat d = c1.coeff[t].slice(p) - f * c0.coeff[t].slice(p);
                    CHECK(arma::abs(d).max() <= 1e-5 * arma::abs(c0.coeff[t]).max());
                    CHECK(std::abs(c1.path_gain[t](p) - f * f * c0.path_gain[t](p)) <= 1e-12 * c0.path_gain[t](p));
                }
                CHECK(rdiff(c1.delay[t], c0.delay[t]) <= 1e-12);
            }
            a.out = "taps";
            const chan_t t1 = a.run();
            a.loss.reset();
            const chan_t t0 = a.run();
            CHECK(rdiff(t1.delay[1], t0.delay[1]) <= 1e-12); // tap delays keep the ray powers
        }
}

TEST_CASE("gbsm_channel - taps sum the rays per tap with power-weighted per-element delays")
{
    rays_t r = make_rays(52, true, true, 6, 1, "38.901");
    const arr_t tx = panel(3.5e9), rx = panel(3.5e9);
    args_t a{&tx, &rx, &r};
    a.out = "taps", a.R = arma::vec{120.4, 45.1, 1.5};
    const arma::uword i0 = 2, i1 = 3, q6 = 2; // the rays of tap 6 (powers 1 : 4) and its output index
    REQUIRE((r.tap(i0) == 6 && r.tap(i1) == 6 && std::abs(r.power(i1, 0) - 4.0 * r.power(i0, 0)) < 1e-15));

    SECTION("power weights 1 : 4")
    {
        const std::vector<snap_t> e = ref(a);
        const chan_t c = a.run();
        check_taps(c, a, e);
        const tap_t x = ref_taps(r, 0, e[0]);
        const arma::vec eq(e[0].ind.n_elem, arma::fill::ones);
        const tap_t u = ref_taps(r, 0, e[0], &eq);
        CHECK(arma::abs(u.dl.slice(q6) - x.dl.slice(q6)).min() > 100.0 * 1e-12 * arma::abs(x.dl).max());
    }
    SECTION("LOS and GR taps of an NLOS scenario have their ray's delay")
    {
        r.power(0, 0) = 0.0, r.power(1, 0) = 0.0;
        const std::vector<snap_t> e = ref(a);
        const chan_t c = a.run();
        check_taps(c, a, e);
        for (arma::uword q = 0; q < 2; ++q)
        {
            CHECK(c.delay[0].slice(q).is_finite());
            CHECK(rdiff(arma::mat(c.delay[0].slice(q)), arma::mat(e[0].dl.slice(q))) <= 1e-12);
            CHECK(arma::abs(c.coeff[0].slice(q)).max() == 0.0);
        }
    }
    SECTION("oxygen: the weights are the ray powers, not the path gains")
    {
        r.center_freq(0) = 60e9, r.delay(i0) = 50e-9, r.delay(i1) = 250e-9, a.o2 = true; // 60 m apart
        const std::vector<snap_t> e = ref(a);
        check_taps(a.run(), a, e);
        const tap_t x = ref_taps(r, 0, e[0]), g = ref_taps(r, 0, e[0], &e[0].gain);
        CHECK(arma::abs(g.dl.slice(q6) - x.dl.slice(q6)).min() > 100.0 * 1e-12 * arma::abs(x.dl).max());
    }
}

TEST_CASE("gbsm_channel - taps of data from paths use the default taps")
{
    rays_t s = make_rays(53, true, true, 6, 1, "quadriga", true);
    arma::mat pg, fbs, lbs;
    arma::vec pl;
    arma::cube M;
    arma::u32_vec type;
    quadriga_lib::ssf_paths(s, pg, pl, M, "drift", arma::vec{-90.0}, {}, {}, {}, nullptr, nullptr, nullptr, nullptr,
                            &fbs, &lbs, &type);
    rays_t d;
    d = quadriga_lib::gbsm_paths2rays(s.center_freq, s.tx_pos, s.rx_pos, fbs, lbs, pg, pl, M, "quadriga", type, {},
                                      s.gr_eps);
    const arr_t tx = panel(3.5e9), rx = panel(3.5e9);
    args_t a{&tx, &rx, &d};
    a.R = arma::mat{{120.2, 45.1, 1.5}, {120.4, 45.2, 1.5}}.t();
    a.out = "taps";
    const chan_t c = a.run();
    REQUIRE(c.n_snap() == 2);
    const arma::uword n = pg.n_rows;
    CHECK(arma::all(par<arma::u32_vec>(c, "tap") == arma::regspace<arma::u32_vec>(0, 3, 3 * (n - 1))));
    CHECK(arma::all(par<arma::u32_vec>(c, "n_ray_tap") == 1));
    a.out = "rays";
    const chan_t cr = a.run();
    REQUIRE(cr.n_snap() == 2);
    for (arma::uword t = 0; t < 2; ++t)
        CHECK(cdiff(c.coeff[t], cr.coeff[t]) == 0.0);
    check_rays(cr, a, ref(a));
}

TEST_CASE("gbsm_channel - the phase speed-up equals per-snapshot planar calls")
{
    const rays_t r = make_rays(54, true, true, 8, 1, "38.901");
    const arr_t tx = panel(3.5e9), rx = panel(3.5e9);
    args_t a{&tx, &rx, &r};
    a.mob = "phase";
    a.T = arma::mat{{3.0, -4.0, 25.0}, {3.1, -4.2, 25.0}, {3.3, -4.4, 25.2}, {3.5, -4.5, 25.2}, {3.6, -4.7, 25.3}}.t();
    a.R = arma::mat{{120.1, 45.0, 1.5}, {120.3, 45.4, 1.5}, {120.5, 45.6, 1.7}, {120.7, 45.7, 1.5}, {120.9, 45.9, 1.5}}.t();
    a.To = arma::mat{{0.0, 0.1, 0.5}, {0.0, 0.1, 0.5}, {0.0, 0.1, 0.9}, {0.0, 0.1, 0.9}, {0.2, 0.1, 0.9}}.t();
    // Orientation changes: snapshot 1 Rx only, 2 Tx only, 4 both
    a.Ro = arma::mat{{0.0, 0.0, 1.0}, {0.0, 0.0, 1.4}, {0.0, 0.0, 1.4}, {0.0, 0.0, 1.4}, {0.0, 0.0, -2.5}}.t();
    a.lg = {-70.0, -71.0, -71.0, -72.0, -72.0};
    a.kf = {1.0, 1.0, 2.0, 2.0, 2.0}; // snapshot 2: the K ratio changes alone
    const std::vector<snap_t> e = ref(a);
    check_rays(a.run(), a, e);
    a.out = "taps";
    check_taps(a.run(), a, e);
}

TEST_CASE("gbsm_channel - i_freq selects powers, M, kept rays, weights and frequency")
{
    rays_t r = make_rays(55, true, true, 6, 2, "quadriga", true);
    r.power(5, 1) = 0.0; // NLOS ray with power at frequency 0 only: dropped at i_freq = 1
    r.power(6, 0) = 0.0; // NLOS ray with power at frequency 1 only: kept
    r.power(3, 1) = 3.0 * r.power(2, 1);
    const arr_t tx = panel(8e9), rx = panel(8e9);
    args_t a{&tx, &rx, &r};
    a.i_freq = 1, a.lg = {-75.0}, a.kf = {0.7};
    a.R = arma::mat{{120.2, 45.3, 1.5}, {120.5, 45.4, 1.6}}.t();
    for (const char *mob : {"auto", "phase"})
    {
        INFO("mobility " << mob);
        a.mob = mob, a.out = "rays";
        const std::vector<snap_t> e = ref(a);
        CHECK(arma::all(e[0].ind == arma::uvec{0, 1, 2, 3, 6, 7}));
        const chan_t c = a.run();
        check_rays(c, a, e);
        CHECK(c.center_freq(0) == r.center_freq(1));
        a.out = "taps";
        check_taps(a.run(), a, e);
    }
}

TEST_CASE("gbsm_channel - absolute in phase and drift")
{
    const rays_t r = make_rays(56, true, true, 6, 1, "38.901", true);
    const arr_t tx = panel(3.5e9), rx = panel(3.5e9);
    args_t a{&tx, &rx, &r};
    a.R = arma::mat{{120.5, 45.2, 1.5}, {121.0, 45.4, 1.5}}.t();
    for (const char *mob : {"phase", "drift"})
    {
        INFO("mobility " << mob);
        a.mob = mob, a.abs = false;
        const chan_t ca = a.run();
        a.abs = true;
        const chan_t cb = a.run();
        check_rays(cb, a, ref(a));
        if (a.mob == "phase") // LOS delay of the ray-data positions added
            for (arma::uword t = 0; t < 2; ++t)
                CHECK(rdiff(cb.delay[t], arma::cube(ca.delay[t] + len3(r.rx_pos - r.tx_pos) / c0)) <= 1e-12);
    }
}

TEST_CASE("gbsm_channel - n_ray = 0 and a single kept ray")
{
    const arr_t tx = panel(3.5e9), rx = quadriga_lib::generate_antenna<double>("xpol", 5.0);
    const rays_t e0 = make_rays(57, false, false, 0, 1, "38.901");
    rays_t one = make_rays(57, false, false, 3, 1, "38.901", true);
    one.power(1, 0) = 0.0; // rays 1 and 2 have power 0: only ray 0 is kept
    for (const char *mob : {"phase", "drift"})
        for (const char *out : {"taps", "rays"})
        {
            INFO(mob << ", " << out);
            args_t a{&tx, &rx, &e0};
            a.mob = mob, a.out = out, a.R = arma::mat{{120.0, 45.0, 1.5}, {120.1, 45.0, 1.5}}.t();
            const chan_t c = a.run();
            REQUIRE(c.n_snap() == 2);
            CHECK(arma::size(c.coeff[1]) == arma::size(2, 8, 0));
            CHECK(arma::size(c.delay[1]) == arma::size(2, 8, 0));
            CHECK(par<arma::u32_vec>(c, "tap").n_elem == 0);
            CHECK(c.is_valid().empty());

            rays_t none = one; // n_ray = 3, n_kept = 0, with a ray loss
            none.power.zeros();
            a.r = &none, a.loss = arma::mat(3, 2, arma::fill::value(3.0));
            const chan_t z = a.run();
            CHECK(arma::size(z.coeff[1]) == arma::size(2, 8, 0));

            a.r = &one, a.loss(0, 1) = 20.0;
            const chan_t d = a.run();
            const std::vector<snap_t> e = ref(a);
            REQUIRE(e[0].ind.n_elem == 1);
            CHECK(d.coeff[1].n_slices == 1);
            CHECK(cdiff(d.coeff[1], e[1].coeff) <= 1e-5);
            CHECK(rdiff(d.delay[1], e[1].dl) <= 1e-12);
        }
}

TEST_CASE("gbsm_channel - LOS and GR taps are always present and taps are ascending")
{
    const auto omni = quadriga_lib::generate_antenna<double>("omni", 1.0);
    rays_t r = make_rays(58, true, true, 6, 1, "38.901");
    args_t a{&omni, &omni, &r};
    a.out = "taps";
    SECTION("NLOS scenario")
    {
        r.power(0, 0) = 0.0, r.power(1, 0) = 0.0;
        r.tap(2) = r.tap(3) = 20, r.tap(5) = 9, r.tap(6) = 15, r.tap(7) = 11; // labels out of order
        const chan_t c = a.run();
        REQUIRE(c.n_snap() == 1);
        CHECK(arma::all(par<arma::u32_vec>(c, "tap") == arma::u32_vec{0, 3, 9, 11, 15, 20}));
        CHECK((c.coeff[0](0, 0, 0) == 0.0 && c.coeff[0](0, 0, 1) == 0.0));
        check_taps(c, a, ref(a));
    }
    SECTION("TR LOS: the LOS tap and a tap of zero excess delay")
    {
        REQUIRE(r.delay(5) == 0.0); // make_rays: zero-excess ray in its own tap
        const chan_t c = a.run();
        REQUIRE(c.n_snap() == 1);
        const arma::u32_vec tp = par<arma::u32_vec>(c, "tap");
        CHECK(arma::all(tp == arma::u32_vec{0, 3, 6, 12, 15, 18}));
        CHECK((std::abs(c.delay[0](0, 0, 0)) < 1e-15 && std::abs(c.delay[0](0, 0, 3)) < 1e-15));
        CHECK(arma::accu(arma::abs(arma::vectorise(c.delay[0])) < 1e-15) == 2);
    }
}

TEST_CASE("gbsm_channel - par holds the validity report")
{
    const auto omni = quadriga_lib::generate_antenna<double>("omni", 1.0);
    rays_t s = make_rays(59, true, true, 6, 1, "38.901", true); // given scatterers, Tx and Rx distances differ
    const double lam = c0 / s.center_freq(0);
    double bm[2], be[2];
    ref_b(s, 0, bm, be);
    REQUIRE(std::abs(bm[0] - bm[1]) > 1.0);

    // Positions of the snapshots: none at the ray-data positions
    args_t a{&omni, &omni, &s};
    a.T = arma::mat{{3.3, -4.0, 25.0}, {3.2, -4.4, 25.0}}.t();
    a.R = arma::mat{{120.5, 45.0, 1.5}, {120.1, 45.0, 1.5}, {119.0, 45.0, 2.5}}.t(); // snapshot 2 also moves in z
    a.T = arma::join_rows(a.T, a.T.col(1));
    a.lg = {-80.0, -81.0, -82.0};
    const double d_tx = len3(arma::vec(a.T.col(1)) - s.tx_pos), d_rx = len3(arma::vec(a.R.col(2)) - s.rx_pos);
    REQUIRE(std::abs(d_rx - len3(arma::vec(a.R.col(2) - a.R.col(0)))) > 0.1); // relative to snapshot 0 differs

    auto check = [&](const chan_t &c, const double b_med[2], const double b_eff[2], bool drift)
    {
        const arma::vec pm = par<arma::vec>(c, "b_med"), pe = par<arma::vec>(c, "b_eff");
        const arma::vec lim = par<arma::vec>(c, "limit"), rat = par<arma::vec>(c, "ratio");
        const double d[2] = {d_tx, d_rx};
        QD_DIAG("\n# diag: validity report, %s\nend,b_med,b_eff,limit,ratio\n", drift ? "drift" : "phase");
        for (int e = 0; e < 2; ++e)
        {
            INFO("end " << e);
            QD_DIAG("%s,%.4f,%.4f,%.4f,%.4f\n", e == 0 ? "Tx" : "Rx", pm(e), pe(e), lim(e), rat(e));
            CHECK(same(pm(e), b_med[e]));
            CHECK(same(pe(e), b_eff[e]));
            const double l = drift ? 0.2 * b_med[e] : std::sqrt(lam * b_eff[e] / 8.0);
            CHECK(same(lim(e), std::isnan(l) ? arma::datum::inf : l));
            CHECK(same(rat(e), std::isnan(l) ? 0.0 : d[e] / l));
        }
        CHECK(same(par<double>(c, "ratio_total"), std::sqrt(rat(0) * rat(0) + rat(1) * rat(1))));
        CHECK(arma::approx_equal(par<arma::vec>(c, "link_gain_dB"), a.lg, "absdiff", 0.0));
    };
    SECTION("phase and drift with given scatterers")
    {
        a.mob = "phase";
        check(a.run(), bm, be, false);
        a.mob = "drift";
        check(a.run(), bm, be, true);
    }
    SECTION("phase without scatterers: from a solved copy")
    {
        rays_t u = make_rays(59, true, true, 6, 1, "38.901"), v = u;
        quadriga_lib::ssf_scatterers(v);
        ref_b(v, 0, bm, be);
        a.r = &u, a.mob = "phase";
        check(a.run(), bm, be, false);
    }
    SECTION("phase without scatterers, Tx or Rx below z = 0, with and without GR ray: b from a solved copy")
    {
        for (int e = 0; e < 2; ++e)
            for (bool gr : {true, false})
            {
                INFO("end " << e << " below z = 0, GR ray " << gr);
                rays_t u = make_rays(59, true, gr, 6, 1, "38.901");
                arma::mat &P0 = (e == 0) ? u.tx_pos : u.rx_pos;
                const double dz = -1.0 - P0(2);
                P0(2) = -1.0; // hand-made object: valid, but the GR ray has no specular point
                REQUIRE(u.is_valid().empty());

                // Oracle: the NLOS scatterers do not depend on the GR ray, whose scatterers b does not use (b of the
                // GR ray is its image-method length); the solver rejects the GR ray, so it is solved as an NLOS ray
                rays_t v = u;
                v.path_type.replace(1, 2);
                quadriga_lib::ssf_scatterers(v);
                v.path_type = u.path_type;
                ref_b(v, 0, bm, be);
                REQUIRE((std::isfinite(bm[e]) && std::isfinite(be[e])));

                args_t b = a; // snapshot positions moved with the end, so that the displacements stay
                b.r = &u, b.mob = "phase";
                (e == 0 ? b.T : b.R).row(2) += dz;
                check(b.run(), bm, be, false);
            }
    }
    SECTION("LOS-only link, d3D = 100 m: limits 1.0347 m at 3.5 GHz and 0.3658 m at 28 GHz")
    {
        rays_t l = make_rays(59, true, false, 0, 2, "quadriga", true);
        l.rx_pos = l.tx_pos + arma::vec{60.0, 80.0, 0.0};
        l.fbs_pos.col(0) = l.tx_pos + arma::vec{30.0, 40.0, 0.0}, l.lbs_pos.col(0) = l.fbs_pos.col(0);
        l.center_freq(1) = 28e9;
        args_t b{&omni, &omni, &l};
        b.mob = "phase", b.R = arma::vec{l.rx_pos(0) + 0.5, l.rx_pos(1), l.rx_pos(2)};
        const double expect[2] = {1.0347, 0.3658};
        for (arma::uword f = 0; f < 2; ++f)
        {
            b.i_freq = f;
            const chan_t c = b.run();
            const arma::vec lim = par<arma::vec>(c, "limit"), rat = par<arma::vec>(c, "ratio");
            CHECK(std::isnan(par<arma::vec>(c, "b_med")(0)));
            CHECK((std::abs(lim(0) - expect[f]) < 1e-4 && std::abs(lim(1) - expect[f]) < 1e-4));
            CHECK((rat(0) == 0.0 && std::abs(rat(1) - 0.5 / lim(1)) < 1e-12));
        }
        b.mob = "drift";
        const chan_t c = b.run();
        CHECK(arma::all(par<arma::vec>(c, "limit") == arma::datum::inf));
        CHECK((par<arma::vec>(c, "ratio")(1) == 0.0 && par<double>(c, "ratio_total") == 0.0));
    }
}

TEST_CASE("gbsm_channel - par entries are present by mode and output")
{
    const auto omni = quadriga_lib::generate_antenna<double>("omni", 1.0);
    const rays_t g = make_rays(60, true, true, 6, 1, "38.901", true);
    const rays_t n = make_rays(60, true, false, 6, 1, "38.901", true);
    for (const rays_t *r : {&g, &n})
        for (const char *mob : {"phase", "drift"})
            for (const char *out : {"taps", "rays"})
            {
                const bool drift = std::string(mob) == "drift", taps = std::string(out) == "taps", gr = r == &g;
                INFO(mob << ", " << out << ", GR " << gr);
                args_t a{&omni, &omni, r};
                a.mob = mob, a.out = out, a.R = arma::mat{{120.0, 45.0, 1.5}, {120.2, 45.0, 1.5}, {120.4, 45.0, 1.5}}.t();
                const chan_t c = a.run();
                const arma::uword n_kept = r->n_ray() - 1, n_tap = gr ? 6 : 5;
                std::vector<std::string> names = {"tap", "path_type", "cluster"};
                if (taps)
                    names.push_back("n_ray_tap");
                if (drift && taps)
                    names.push_back("fbs_pos"), names.push_back("lbs_pos");
                if (drift && taps && gr)
                    names.push_back("gr_pos");
                for (const char *x : {"link_gain_dB", "b_med", "b_eff", "limit", "ratio", "ratio_total"})
                    names.push_back(x);
                CHECK(c.par_names == names);
                CHECK(par<arma::u32_vec>(c, "tap").n_elem == (taps ? n_tap : n_kept));
                CHECK(par<arma::u32_vec>(c, "path_type").n_elem == (taps ? n_tap : n_kept));
                CHECK(arma::all(par<arma::u32_vec>(c, "cluster") == par<arma::u32_vec>(c, "tap") / 3u));
                if (taps)
                    CHECK(par<arma::u32_vec>(c, "n_ray_tap").n_elem == n_tap);
                if (drift && taps)
                {
                    const arma::uvec kk = gr ? arma::uvec{0, 1, 2, 3, 5, 6, 7} : arma::uvec{0, 1, 2, 4, 5, 6};
                    // float32 copies of the kept scatterers
                    const arma::fmat F = arma::conv_to<arma::fmat>::from(r->fbs_pos.cols(kk));
                    const arma::fmat L = arma::conv_to<arma::fmat>::from(r->lbs_pos.cols(kk));
                    CHECK(arma::approx_equal(par<arma::fmat>(c, "fbs_pos"), F, "absdiff", 0.0f));
                    CHECK(arma::approx_equal(par<arma::fmat>(c, "lbs_pos"), L, "absdiff", 0.0f));
                }
                if (drift && taps && gr)
                {
                    const arma::mat G = arma::conv_to<arma::mat>::from(par<arma::fmat>(c, "gr_pos"));
                    REQUIRE(arma::size(G) == arma::size(3, 3));
                    for (arma::uword t = 0; t < 3; ++t) // float32 rounding: relative 2^-24
                        CHECK(arma::approx_equal(G.col(t), specular_point(r->tx_pos, a.R.col(t)), "both", 1e-12,
                                                 std::ldexp(1.0, -24)));
                }
                CHECK(par<arma::vec>(c, "link_gain_dB").n_elem == 3);
                for (const char *x : {"b_med", "b_eff", "limit", "ratio"})
                    CHECK(par<arma::vec>(c, x).n_elem == 2);
            }
}

TEST_CASE("gbsm_channel - the snapshot count follows the positions and orientations")
{
    const auto omni = quadriga_lib::generate_antenna<double>("omni", 1.0);
    const rays_t r = make_rays(61, true, true, 6, 1, "38.901");
    const arma::mat one = arma::vec{120.0, 45.0, 1.5}, four = arma::repmat(one, 1, 4), ori4(3, 4, arma::fill::zeros);
    const arma::mat ori3(3, 3, arma::fill::zeros), two = arma::repmat(one, 1, 2);
    const arma::vec lg1 = {-80.0}, lg2 = {-80.0, -81.0}, lg4 = {-80.0, -81.0, -82.0, -83.0}, kf2 = {1.0, 2.0};
    const arma::vec kf4 = {1.0, 2.0, 0.5, 0.0};
    auto call = [&](const arma::mat &T, const arma::mat &R, const arma::mat &To, const arma::mat &Ro,
                    const arma::vec &lg, const arma::vec &kf = arma::vec())
    { return quadriga_lib::gbsm_channel(omni, omni, r, "phase", 0, lg, T, R, To, Ro, kf); };
    CHECK(call({}, {}, {}, {}, lg1).n_snap() == 1);
    CHECK(call(one, four, {}, {}, lg1).n_snap() == 4);
    CHECK(call({}, {}, {}, ori4, lg4).n_snap() == 4);
    CHECK(call(one, {}, ori4, {}, lg1, kf4).n_snap() == 4);
    const chan_t c = call(one, four, {}, {}, lg4);
    CHECK(arma::approx_equal(c.tx_pos, arma::repmat(one, 1, 4), "absdiff", 0.0));
    CHECK_THROWS_MATCHES(call(two, four, {}, {}, lg1), std::invalid_argument,
                         Message("Number of snapshots in 'tx_pos' must be 1 or 4."));
    CHECK_THROWS_MATCHES(call({}, four, ori3, {}, lg1), std::invalid_argument,
                         Message("Number of snapshots in 'tx_orientation' must be 1 or 4."));
    CHECK_THROWS_MATCHES(call({}, {}, {}, {}, lg2), std::invalid_argument,
                         Message("Number of snapshots in 'link_gain_dB' must be 1 or 1."));
    CHECK_THROWS_MATCHES(call({}, four, {}, {}, lg1, kf2), std::invalid_argument,
                         Message("Number of snapshots in 'kf_ratio' must be 1 or 4."));
    const arma::vec v2 = {3.0, -4.0}; // a vector binds to const arma::mat *
    CHECK_THROWS_MATCHES(call(v2, {}, {}, {}, lg1), std::invalid_argument,
                         Message("Input 'tx_pos' must have 3 rows."));
}

TEST_CASE("gbsm_channel - the QRT route equals the direct route in drift")
{
    rays_t r = make_rays(62, true, true, 6, 1, "quadriga");
    quadriga_lib::ssf_scatterers(r);
    const arr_t a2 = panel(3.5e9);
    args_t a{&a2, &a2, &r};
    a.mob = "drift", a.out = "rays", a.lg = {-3.0};
    a.R = arma::mat{{120.0, 45.0, 1.5}, {120.4, 44.7, 1.6}, {120.8, 44.4, 1.7}}.t();
    const chan_t cd = a.run();
    REQUIRE(cd.n_snap() == 3);
    const std::vector<snap_t> e = ref(a);
    REQUIRE(e[0].ind.n_elem == 7);

    const std::string fn = "test_gbsm_channel_qrt_route.qrt";
    quadriga_lib::qrt_file_init(fn, r.center_freq, a.R.t(), arma::mat(3, 3, arma::fill::zeros));
    std::vector<quadriga_lib::path> all;
    for (arma::uword t = 0; t < 3; ++t)
    {
        const arma::vec R = a.R.col(t);
        arma::mat pg = e[t].gain;
        arma::cube M(8, e[t].ind.n_elem, 1);
        M.slice(0) = e[t].M;
        const arma::u32_vec type = r.path_type.elem(e[t].ind);
        const auto p = quadriga_lib::qrt_paths_from_scatterers(r.center_freq, r.tx_pos, R, e[t].fbs, e[t].lbs,
                                                               pg, M, type, t);
        all.insert(all.end(), p.begin(), p.end());
    }
    quadriga_lib::qrt_file_append(fn, all, r.tx_pos);

    const double k = 2.0 * pi * r.center_freq(0) / c0;
    for (arma::uword t = 0; t < 3; ++t)
    {
        INFO("snapshot " << t);
        arma::vec cf;
        arma::mat T, R;
        std::vector<arma::mat> v_fbs, v_lbs, v_pg;
        std::vector<arma::vec> v_pl;
        std::vector<arma::cube> v_M;
        std::vector<arma::u32_vec> v_ni;
        quadriga_lib::qrt_file_read<double>(fn, {t}, 0, {}, &cf, &T, nullptr, &R, nullptr, &v_fbs, &v_lbs, &v_pg,
                                            &v_pl, &v_M, nullptr, nullptr, nullptr, nullptr, nullptr, &v_ni);
        const arma::mat fbs = v_fbs[0], lbs = v_lbs[0], pg = v_pg[0];
        const arma::vec pl = v_pl[0];
        const arma::cube M = v_M[0];
        const arma::u32_vec n_interact = v_ni[0];
        const arma::u32_vec tap = r.tap.elem(e[t].ind);
        rays_t q;
        q = quadriga_lib::gbsm_paths2rays(cf, T, R, fbs, lbs, pg, pl, M, "quadriga", n_interact, tap, r.gr_eps);
        const chan_t cq = quadriga_lib::gbsm_channel(a2, a2, q, {"rays", "drift"});
        REQUIRE(cq.coeff[0].n_slices == e[t].ind.n_elem);
        for (arma::uword p = 0; p < e[t].ind.n_elem; ++p)
        {
            INFO("path " << p);
            const arma::vec F = e[t].fbs.col(p), L = e[t].lbs.col(p), Tt = r.tx_pos, Rt = a.R.col(t);
            const double dL = 1e-7 * (arma::accu(arma::abs(Tt)) + arma::accu(arma::abs(F)) +
                                      arma::accu(arma::abs(L)) + arma::accu(arma::abs(Rt)));
            const arma::cx_mat &cx_d = cd.coeff[t].slice(p), &cx_q = cq.coeff[0].slice(p);
            CHECK(arma::all(arma::vectorise(arma::abs(cx_q - cx_d) <= (k * dL + 1e-6) * arma::abs(cx_d))));
            CHECK(std::abs(cq.path_length[0](p) - cd.path_length[t](p)) <= dL);
            CHECK(arma::abs(cq.delay[0].slice(p) - cd.delay[t].slice(p)).max() <= dL / c0);
        }
    }
    std::remove(fn.c_str());
}

TEST_CASE("gbsm_channel - results do not depend on the thread count")
{
#ifdef _OPENMP
    const rays_t r = make_rays(63, true, true, 8, 1, "38.901", true);
    const arr_t tx = panel(3.5e9), rx = panel(3.5e9);
    args_t a{&tx, &rx, &r};
    const arma::uword n_snap = 200; // n_snap · 9 kept rays · 64 element pairs = 115200
    a.R.set_size(3, n_snap), a.To.zeros(3, n_snap);
    for (arma::uword t = 0; t < n_snap; ++t)
    {
        a.R.col(t) = arma::vec{120.0 + 0.01 * (double)t, 45.0, 1.5};
        a.To(2, t) = (t % 7 == 0) ? 0.01 * (double)t : 0.0; // orientation changes at every 7th snapshot
    }
    const int n_thr = omp_get_max_threads();
    for (const char *mob : {"phase", "drift"})
        for (const char *out : {"taps", "rays"})
        {
            INFO(mob << ", " << out);
            a.mob = mob, a.out = out;
            omp_set_num_threads(1);
            const chan_t c1 = a.run();
            omp_set_num_threads(n_thr);
            const chan_t cn = a.run();
            REQUIRE((c1.n_snap() == n_snap && cn.n_snap() == n_snap));
            for (arma::uword t = 0; t < n_snap; ++t)
                CHECK((arma::approx_equal(c1.coeff[t], cn.coeff[t], "absdiff", 0.0) &&
                       arma::approx_equal(c1.delay[t], cn.delay[t], "absdiff", 0.0)));
        }
#endif
}

TEST_CASE("gbsm_channel - the channel is valid and stores the positions as columns")
{
    const arr_t tx = panel(3.5e9), rx = quadriga_lib::generate_antenna<double>("xpol", 5.0);
    rays_t r = make_rays(64, true, true, 6, 1, "38.901", true);
    args_t a{&tx, &rx, &r};
    a.R = arma::mat{{120.0, 45.0, 1.5}, {120.1, 45.0, 1.5}}.t(), a.Ro = arma::vec{0.1, 0.2, 0.3};
    for (const char *mob : {"phase", "drift"})
        for (const char *out : {"taps", "rays"})
        {
            INFO(mob << ", " << out);
            a.mob = mob, a.out = out;
            const chan_t c = a.run();
            CHECK(c.is_valid().empty());
            CHECK(arma::approx_equal(c.tx_pos, arma::repmat(r.tx_pos, 1, 2), "absdiff", 0.0));
            CHECK(arma::approx_equal(c.rx_pos, a.R, "absdiff", 0.0));
            CHECK(arma::approx_equal(c.tx_orientation, arma::mat(3, 2, arma::fill::zeros), "absdiff", 0.0));
            CHECK(arma::approx_equal(c.rx_orientation, arma::repmat(a.Ro, 1, 2), "absdiff", 0.0));
            CHECK((c.center_freq.n_elem == 1 && c.center_freq(0) == r.center_freq(0)));
            CHECK((c.n_rx() == 2 && c.n_tx() == 8 && c.initial_position == 0 && c.name == chan_t().name));
        }
}

TEST_CASE("gbsm_channel - input validation")
{
    const auto omni = quadriga_lib::generate_antenna<double>("omni", 1.0);
    rays_t r = make_rays(65, true, true, 6, 1, "quadriga", true), u = make_rays(65, true, true, 6, 1, "quadriga");
    const arma::vec lg = {-80.0};
    auto call = [&](const arr_t &tx, const arr_t &rx, const rays_t &x, const arma::vec &g,
                    const quadriga_lib::flag_list &fl, arma::uword f, const arma::mat &T, const arma::mat &R,
                    const arma::mat &To, const arma::mat &Ro, const arma::vec &kf)
    { return quadriga_lib::gbsm_channel(tx, rx, x, fl, f, g, T, R, To, Ro, kf); };
    auto msg = [&](const std::string &m, const arr_t &tx, const arr_t &rx, const rays_t &x, const arma::vec &g,
                   const quadriga_lib::flag_list &fl, arma::uword f, const arma::mat &T = arma::mat(),
                   const arma::mat &R = arma::mat(), const arma::mat &To = arma::mat(), const arma::mat &Ro = arma::mat(),
                   const arma::vec &kf = arma::vec())
    { CHECK_THROWS_MATCHES(call(tx, rx, x, g, fl, f, T, R, To, Ro, kf), std::invalid_argument, Message(m)); };
    CHECK_NOTHROW(call(omni, omni, r, lg, {}, 0, {}, {}, {}, {}, {}));
    CHECK_THROWS_MATCHES(quadriga_lib::gbsm_channel(omni, omni, r, "bogus", 0, lg),
                         std::invalid_argument, Message("Input 'flags' has the unknown flag 'bogus'; allowed: 'rays', 'phase', 'drift', 'oxygen', 'absolute'."));

    SECTION("arrays and rays")
    {
        arr_t bad = omni;
        bad.e_theta.reset();
        const std::string m = bad.is_valid();
        REQUIRE(!m.empty());
        msg("Input 'tx_array' is not valid: " + m, bad, omni, r, lg, {}, 0);
        msg("Input 'rx_array' is not valid: " + m, omni, bad, r, lg, {}, 0);
        rays_t x = r;
        x.method = "x";
        msg("Input 'rays.method' must be '38.901', '38.901_MF', '38.901_LB', '38.901_MF_LB' or 'quadriga'.", omni, omni, x, lg, {}, 0);
    }
    SECTION("options")
    {
        msg("Flags 'phase' and 'drift' cannot be combined.", omni, omni, r, lg, {"phase", "drift"}, 0);
        msg("Input 'i_freq' is out of range for 1 frequencies.", omni, omni, r, lg, {}, 1);
    }
    SECTION("link gain, positions, orientations, K ratio")
    {
        const auto c0 = quadriga_lib::gbsm_channel(omni, omni, r), c1 = call(
                omni, omni, r, {0.0}, {}, 0, {}, {}, {}, {}, {});
        CHECK(arma::approx_equal(c0.coeff[0], c1.coeff[0], "absdiff", 1e-15)); // omitted = 0 dB
        msg("Input 'link_gain_dB' must be finite.", omni, omni, r, arma::vec{nan_v}, {}, 0);
        const arma::mat m2(2, 1, arma::fill::zeros), mn = arma::vec{0.0, nan_v, 0.0};
        const char *names[4] = {"tx_pos", "rx_pos", "tx_orientation", "rx_orientation"};
        for (int i = 0; i < 4; ++i)
        {
            const arma::mat none, *p[4] = {&none, &none, &none, &none};
            p[i] = &m2;
            msg("Input '" + std::string(names[i]) + "' must have 3 rows.", omni, omni, r, lg, {}, 0,
                *p[0], *p[1], *p[2], *p[3]);
            p[i] = &mn;
            msg("Input '" + std::string(names[i]) + "' must be finite.", omni, omni, r, lg, {}, 0, *p[0],
                *p[1], *p[2], *p[3]);
        }
        const arma::vec kn = {-0.1}, ki = {arma::datum::inf};
        for (const arma::vec *k : {&kn, &ki})
            msg("Input 'kf_ratio' must be finite and >= 0.", omni, omni, r, lg, {}, 0, {}, {},
                {}, {}, *k);
        const arma::mat R2 = arma::mat{{120.0, 45.0, 1.5}, {120.1, 45.0, 1.5}}.t(), R3 = arma::join_rows(R2, R2.col(0));
        msg("Number of snapshots in 'rx_pos' must be 1 or 3.", omni, omni, r, lg, {}, 0, R3, R2);
        msg("Number of snapshots in 'rx_orientation' must be 1 or 3.", omni, omni, r, lg, {}, 0, R3,
            {}, {}, R2);
    }
    SECTION("ray loss")
    {
        const arma::uword n = r.n_ray();
        const arma::mat R2 = arma::mat{{120.0, 45.0, 1.5}, {120.1, 45.0, 1.5}}.t();
        auto lm = [&](const std::string &m, const arma::mat &L, const arma::mat &R = arma::mat())
        {
            CHECK_THROWS_MATCHES(quadriga_lib::gbsm_channel(omni, omni, r, {}, 0, lg, {}, R, {}, {}, {}, L),
                                 std::invalid_argument, Message(m));
        };
        lm("Input 'ray_loss_dB' must have " + std::to_string(n) + " rows.", arma::mat(n + 1, 1, arma::fill::zeros));
        lm("Number of snapshots in 'ray_loss_dB' must be 1 or 2.", arma::mat(n, 3, arma::fill::zeros), R2);
        arma::mat L(n, 1, arma::fill::zeros);
        L(1) = nan_v;
        lm("Input 'ray_loss_dB' must not be NaN or -Inf.", L);
        L(1) = -arma::datum::inf;
        lm("Input 'ray_loss_dB' must not be NaN or -Inf.", L);
        L(1) = arma::datum::inf, L(2) = -3.0;
        CHECK_NOTHROW(quadriga_lib::gbsm_channel(omni, omni, r, {}, 0, lg, {}, {}, {}, {}, {}, L));
        CHECK_NOTHROW(quadriga_lib::gbsm_channel(omni, omni, r, {}, 0, lg, {}, R2, {}, {}, {}, arma::mat(n, 2, arma::fill::zeros)));
    }
    SECTION("drift")
    {
        msg("Mobility 'drift' needs 'rays.fbs_pos' and 'rays.lbs_pos'; solve the scatterers first.", omni, omni, u,
            lg, {}, 0);
        CHECK_NOTHROW(call(omni, omni, u, lg, "phase", 0, {}, {}, {}, {}, {}));
        const arma::mat R2 = arma::mat{{120.0, 45.0, 1.5}, {120.1, 45.0, 1.5}}.t();
        const arma::mat Rb = arma::mat{{120.0, 45.0, 1.5}, {120.1, 45.0, -0.1}}.t();
        rays_t x = r;
        x.gr_eps.reset();
        msg("Input 'rays.gr_eps' is required to recompute the ground reflection away from the positions of "
            "'rays'.", omni, omni, x, lg, {"rays", "drift"}, 0, {}, R2);
        msg("Ground reflection requires z >= 0 in 'tx_pos' and 'rx_pos'.", omni, omni, r, lg, {"rays", "drift"}, 0,
            {}, Rb);
        CHECK_NOTHROW(call(omni, omni, r, lg, {"rays", "phase"}, 0, {}, Rb, {}, {}, {}));
    }
}

TEST_CASE("gbsm_channel - a positive tilt points down (3GPP TR 38.901)")
{
    // LOS only, the Rx 10.5 degree below the Tx: a Tx beam along x, turned to the Rx heading, reaches the Rx when
    // tilted down by +10.5 degree and misses it when tilted up by the same angle
    const rays_t r = make_rays(5, true, false, 0, 1, "38.901");
    const arr_t beam = quadriga_lib::generate_antenna<double>("custom", 5.0, NAN, {20.0, 20.0});
    const arr_t omni = quadriga_lib::generate_antenna<double>("omni", 5.0);
    const double h = std::atan2(49.0, 117.0), e = std::atan2(23.5, std::hypot(117.0, 49.0));
    args_t a{&beam, &omni, &r};
    auto power = [&](double tilt)
    {
        a.To = arma::vec{0.0, tilt, h};
        const chan_t c = a.run();
        return arma::accu(arma::square(arma::abs(c.coeff[0])));
    };
    CHECK(power(e) > 10.0 * power(-e));
}

TEST_CASE("gbsm_channel - ray-data positions as [1, 3]")
{
    // rays.tx_pos = {x, y, z} stores a [1, 3] member; the channel equals the one of the [3, 1] member
    const rays_t r = make_rays(58, true, true, 6, 1, "38.901", true);
    rays_t r_row = r;
    r_row.tx_pos = arma::mat(r.tx_pos.t()), r_row.rx_pos = arma::mat(r.rx_pos.t());
    const arr_t tx = panel(3.5e9), rx = panel(3.5e9);
    args_t a{&tx, &rx, &r}, b{&tx, &rx, &r_row};
    a.R = b.R = arma::mat{{120.5, 45.2, 1.5}, {121.0, 45.4, 1.5}}.t();
    for (const char *mob : {"phase", "drift"})
    {
        INFO("mobility " << mob);
        a.mob = b.mob = mob;
        const chan_t ca = a.run(), cb = b.run();
        REQUIRE(ca.coeff.size() == cb.coeff.size());
        for (size_t t = 0; t < ca.coeff.size(); ++t)
        {
            CHECK(arma::approx_equal(ca.coeff[t], cb.coeff[t], "absdiff", 0.0));
            CHECK(arma::approx_equal(ca.delay[t], cb.delay[t], "absdiff", 0.0));
        }
        CHECK(arma::approx_equal(ca.tx_pos, cb.tx_pos, "absdiff", 0.0));
    }
}

TEST_CASE("gbsm_channel - [1, 3] positions and orientations equal the [3, 1] form")
{
    const rays_t r = make_rays(66, true, true, 6, 1, "38.901", true);
    const arr_t tx = panel(3.5e9);
    const auto omni = quadriga_lib::generate_antenna<double>("omni", 1.0);
    const arma::vec lg = {-80.0};
    const arma::mat T = arma::vec{3.2, -4.1, 25.0}, R = arma::vec{120.3, 45.2, 1.5};
    const arma::mat To = arma::vec{0.1, -0.2, 0.7}, Ro = arma::vec{0.0, 0.3, -2.0};
    const arma::mat Tr = T.t(), Rr = R.t(), Tor = To.t(), Ror = Ro.t();
    for (const char *mob : {"phase", "drift"})
    {
        INFO("mobility " << mob);
        const chan_t c = quadriga_lib::gbsm_channel(
                tx, omni, r, qdt_flags({{"rays", true}, {"phase", mob == "phase"}, {"drift", mob == "drift"}}), 0, lg,
                T, R, To, Ro);
        const chan_t d = quadriga_lib::gbsm_channel(
                tx, omni, r, qdt_flags({{"rays", true}, {"phase", mob == "phase"}, {"drift", mob == "drift"}}), 0, lg,
                Tr, Rr, Tor, Ror);
        REQUIRE((c.n_snap() == 1 && d.n_snap() == 1));
        CHECK(arma::approx_equal(c.coeff[0], d.coeff[0], "absdiff", 0.0));
        CHECK(arma::approx_equal(c.delay[0], d.delay[0], "absdiff", 0.0));
        CHECK((arma::approx_equal(d.tx_pos, T, "absdiff", 0.0) && arma::approx_equal(d.rx_pos, R, "absdiff", 0.0)));
        CHECK((arma::approx_equal(d.tx_orientation, To, "absdiff", 0.0) &&
               arma::approx_equal(d.rx_orientation, Ro, "absdiff", 0.0)));
    }
}

TEST_CASE("gbsm_channel - an empty position or orientation counts as omitted")
{
    const rays_t r = make_rays(67, true, true, 6, 1, "38.901", true);
    const arr_t tx = panel(3.5e9);
    const auto omni = quadriga_lib::generate_antenna<double>("omni", 1.0);
    const arma::vec lg = {-80.0};
    const arma::mat e, R = arma::mat{{120.3, 45.2, 1.5}, {120.6, 45.3, 1.6}}.t();
    for (const char *mob : {"phase", "drift"})
        for (const arma::mat *Rp : {&e, &R})
        {
            INFO("mobility " << mob << ", rx_pos given " << !Rp->empty());
            const chan_t c = quadriga_lib::gbsm_channel(
                    tx, omni, r, qdt_flags({{"rays", true}, {"phase", mob == "phase"}, {"drift", mob == "drift"}}), 0,
                    lg, {}, *Rp);
            const chan_t d = quadriga_lib::gbsm_channel(
                    tx, omni, r, qdt_flags({{"rays", true}, {"phase", mob == "phase"}, {"drift", mob == "drift"}}), 0,
                    lg, e, *Rp, e, e);
            REQUIRE(c.n_snap() == d.n_snap());
            for (arma::uword t = 0; t < c.n_snap(); ++t)
            {
                CHECK(arma::approx_equal(c.coeff[t], d.coeff[t], "absdiff", 0.0));
                CHECK(arma::approx_equal(c.delay[t], d.delay[t], "absdiff", 0.0));
            }
            CHECK((arma::approx_equal(c.tx_pos, d.tx_pos, "absdiff", 0.0) &&
                   arma::approx_equal(c.rx_pos, d.rx_pos, "absdiff", 0.0) &&
                   arma::approx_equal(c.rx_orientation, d.rx_orientation, "absdiff", 0.0)));
        }
}

// Visibility regions at the Tx (TR 38.901 clause 7.6.14.1.3): a 2 x 3 array (two columns of three elements, one port
// per column) with hand-set regions on ray 1; coefficients and delays of the ports against the element-level channel
// of the same rays without regions, combined with sqrt(alpha) of eq. (7.6-58) evaluated here. Mobilities "phase" and
// "drift"; two snapshots with the array turned by 180 deg in heading (the region maps to the mirrored horizontal
// corner) and an array turned upside down (bank 180 deg: mirrored vertical corner); several regions (corner, edge);
// the region slice of the frequency i_freq; ray 0 (no region) and an array of one element are not changed
TEST_CASE("gbsm_channel - vis_region applies sqrt(alpha) per Tx element before the port weights")
{
    const double fc = 3.5e9, lam = 299792458.0 / fc, d = 0.5 * lam, pi = arma::datum::pi;
    arr_t el = quadriga_lib::generate_antenna<double>("omni", 10.0);
    quadriga_lib::copy_element(el, 0, {1, 2, 3, 4, 5});
    el.element_pos.zeros(3, 6);
    for (arma::uword e = 0; e < 6; ++e)
        el.element_pos(1, e) = (e < 3 ? -0.5 : 0.5) * d, el.element_pos(2, e) = ((double)(e % 3) - 1.0) * d;
    el.center_freq = fc;
    arr_t ports = el;
    ports.port_weights.zeros(6, 2);
    for (arma::uword e = 0; e < 6; ++e)
        ports.port_weights(e, e < 3 ? 0 : 1) = 1.0 / std::sqrt(3.0);
    const arr_t rx = quadriga_lib::generate_antenna<double>("omni", 10.0);

    rays_t r;
    r.method = "38.901";
    r.tx_pos = arma::vec{0.0, 0.0, 10.0}, r.rx_pos = arma::vec{80.0, 30.0, 1.5}, r.center_freq = {fc, 2.0 * fc};
    r.delay = {20e-9, 55e-9}, r.power = arma::mat({{0.6, 0.6}, {0.4, 0.4}});
    r.aod = {0.3, -0.5}, r.eod = {-0.1, 0.05}, r.aoa = {2.9, 2.2}, r.eoa = {0.1, -0.02};
    r.polmat.zeros(8, 2, 2);
    for (arma::uword i = 0; i < 2; ++i)
        for (arma::uword k = 0; k < 2; ++k)
            r.polmat(0, i, k) = 1.0, r.polmat(6, i, k) = -1.0;
    r.path_type = {2, 2}, r.tap = {9, 12};
    quadriga_lib::ssf_scatterers(r);

    // sqrt(alpha) of eq. (7.6-58); region (side +y in the GCS or -y, upper or lower, a/W, b/H); the array is mirrored
    // horizontally by a heading of 180 deg and vertically by a bank of 180 deg (which also mirrors y)
    auto amp = [&](double side_y, double up, double aw, double bh, bool mirror_h, bool mirror_v)
    {
        const double W = d, H = 2.0 * d, a = aw * W, b = bh * H, C = 13.0;
        const bool hi_h = (side_y > 0.0) != mirror_h, hi_v = (up > 0.0) != mirror_v;
        const double x0 = hi_h ? 0.5 * d : -0.5 * d, xa = hi_h ? x0 - a : x0 + a, xA = -x0;
        const double y0 = hi_v ? d : -d, yb = hi_v ? y0 - b : y0 + b, yB = -y0;
        const double D = std::hypot(xA - xa, yB - yb);
        arma::vec g(6, arma::fill::ones);
        if (!(D > 0.0))
            return g;
        for (arma::uword e = 0; e < 6; ++e)
        {
            const double x = el.element_pos(1, e), y = el.element_pos(2, e);
            const bool in_x = std::abs(x - x0) <= a + 1e-12, in_y = std::abs(y - y0) <= b + 1e-12;
            const double dist = (in_x && in_y) ? 0.0 : (!in_x && in_y) ? std::abs(x - xa) : (in_x && !in_y) ? std::abs(y - yb) : std::hypot(x - xa, y - yb);
            g(e) = std::exp(-0.5 * C * dist / D);
        }
        return g;
    };
    const std::vector<std::vector<double>> regions = {{1.0, 1.0, 0.5, 0.4}, {-1.0, -1.0, 1.0, 0.5}, {1.0, -1.0, 0.3, 1.0}, {-1.0, 1.0, 0.0, 0.0}};
    for (const auto &q : regions)
        for (const char *mob : {"phase", "drift"})
            for (const arma::uword k : {0, 1})
            {
                INFO("region " << q[0] << " " << q[1] << " " << q[2] << " " << q[3] << ", mobility " << mob << ", i_freq " << k);
                rays_t rv = r;
                rv.vis_region.ones(4, 2, 2);
                rv.vis_region(0, 0, 0) = rv.vis_region(0, 0, 1) = 0.0;
                // slice k holds the region, the other slice none
                rv.vis_region(0, 1, k) = q[0] * 0.5 * pi, rv.vis_region(1, 1, k) = q[1], rv.vis_region(2, 1, k) = q[2], rv.vis_region(3, 1, k) = q[3];
                REQUIRE(rv.is_valid() == "");
                for (const int turn : {0, 1}) // 0: heading 0 and 180 deg in two snapshots; 1: bank 180 deg
                {
                    const arma::mat ori = turn == 0 ? arma::mat({{0.0, 0.0}, {0.0, 0.0}, {0.0, pi}}) : arma::mat({pi, 0.0, 0.0}).t();
                    const arma::mat tx_p = arma::repmat(arma::mat(r.tx_pos), 1, ori.n_cols);
                    for (arma::uword i_f : {(arma::uword)0, (arma::uword)1})
                    {
                        const chan_t ce = quadriga_lib::gbsm_channel(
                                el, rx, r,
                                qdt_flags({{"rays", true}, {"phase", mob == "phase"}, {"drift", mob == "drift"}}), i_f,
                                {0.0}, tx_p, {}, ori);
                        const chan_t cp = quadriga_lib::gbsm_channel(
                                ports, rx, rv,
                                qdt_flags({{"rays", true}, {"phase", mob == "phase"}, {"drift", mob == "drift"}}), i_f,
                                {0.0}, tx_p, {}, ori);
                        for (arma::uword t = 0; t < ori.n_cols; ++t)
                        {
                            const bool mh = (turn == 0 && t == 1) || turn == 1, mv = turn == 1;
                            const arma::vec g = (i_f == k) ? amp(q[0], q[1], q[2], q[3], mh, mv) : arma::vec(6, arma::fill::ones);
                            double d_c = 0.0, d_d = 0.0;
                            for (arma::uword i = 0; i < 2; ++i)
                                for (arma::uword p = 0; p < 2; ++p)
                                {
                                    std::complex<double> c = 0.0;
                                    double wd = 0.0, ws = 0.0;
                                    for (arma::uword e = 3 * p; e < 3 * p + 3; ++e)
                                    {
                                        const double ge = (i == 1) ? g(e) : 1.0;
                                        c += ce.coeff[t](0, e, i) * ge / std::sqrt(3.0);
                                        wd += ge * ge * ce.delay[t](0, e, i), ws += ge * ge;
                                    }
                                    d_c = std::max(d_c, std::abs(cp.coeff[t](0, p, i) - c) / std::abs(ce.coeff[t](0, 0, 0)));
                                    d_d = std::max(d_d, std::abs(cp.delay[t](0, p, i) - wd / ws) / 55e-9);
                                }
                            INFO("turn " << turn << ", snapshot " << t << ", channel frequency " << i_f);
                            CHECK(d_c < 1e-12);
                            CHECK(d_d < 1e-12);
                        }
                    }
                }
            }

    // One element: alpha = 1
    rays_t rv = r;
    rv.vis_region.ones(4, 2, 2);
    rv.vis_region(2, 1, 0) = 0.5, rv.vis_region(3, 1, 0) = 0.4;
    const chan_t c1 = quadriga_lib::gbsm_channel(rx, rx, rv, {"rays", "phase"});
    const chan_t c0 = quadriga_lib::gbsm_channel(rx, rx, r, {"rays", "phase"});
    CHECK(arma::approx_equal(c1.coeff[0], c0.coeff[0], "absdiff", 0.0));
}

// Near field (TR 38.901 clause 7.6.13) with nf_scale in "phase": LOS and GR per element pair from the exact distances
// (GR: image of the Tx element), NLOS with a source at d1 = s·L from the Tx centre along the departure direction
// (eq. 7.6-47) and a plane wave at the Rx; NaN keeps the plane wave of that ray; "drift" throws. Oracle: closed-form
// geometry, compared as phase ratios between element pairs (no common phase or amplitude involved).
TEST_CASE("gbsm_channel - nf_scale: near-field phases of TR 38.901 clause 7.6.13")
{
    const double fc = 7e9, c0 = 299792458.0, k0 = 2.0 * arma::datum::pi * fc / c0;
    arr_t tx = quadriga_lib::generate_antenna<double>("omni", 10.0), rx = tx;
    quadriga_lib::copy_element(tx, 0, {1, 2, 3});
    tx.element_pos = arma::mat({{0.0, 0.35, 0.3}, {0.0, -0.3, 0.25}, {0.05, 0.2, -0.35}, {-0.05, -0.4, -0.3}}).t();
    quadriga_lib::copy_element(rx, 0, {1});
    rx.element_pos = arma::mat({{0.0, 0.0, -0.011}, {0.0, 0.0, 0.011}}).t();
    const arma::vec T = {0.0, 0.0, 10.0}, R = {40.0, 15.0, 1.5}, Tm = {0.0, 0.0, -10.0}, To = {0.2, 0.1, 0.4};
    const double d3D = arma::norm(R - T), L_gr = arma::norm(R - Tm);
    auto az = [](const arma::vec &v) { return std::atan2(v(1), v(0)); };
    auto el = [](const arma::vec &v) { return std::asin(v(2) / arma::norm(v)); };
    const arma::vec Rm = {R(0), R(1), -R(2)};

    rays_t r;
    r.method = "38.901", r.tx_pos = T, r.rx_pos = R, r.center_freq = {fc};
    r.delay = {0.0, (L_gr - d3D) / c0, 80e-9, 230e-9};
    r.power = arma::mat({0.5, 0.1, 0.25, 0.15}).t();
    r.aod = {az(R - T), az(Rm - T), 0.5, -0.3}, r.eod = {el(R - T), el(Rm - T), -0.1, 0.08};
    r.aoa = {az(T - R), az(Tm - R), 2.0, -2.5}, r.eoa = {el(T - R), el(Tm - R), 0.05, 0.1};
    r.polmat.zeros(8, 4, 1);
    for (arma::uword i = 0; i < 4; ++i)
        r.polmat(0, i, 0) = 1.0, r.polmat(6, i, 0) = -1.0;
    r.path_type = {0, 1, 2, 2}, r.tap = {0, 3, 6, 9};
    r.nf_scale = arma::mat({1.0, 1.0, 1.0, 0.3}).t();
    REQUIRE(r.is_valid() == "");

    // Tx element positions in GCS relative to the array centre
    arma::cube Rot;
    quadriga_lib::calc_rotation_matrix<double>(arma::cube(To.memptr(), 3, 1, 1), Rot);
    const arma::mat Rm3 = arma::reshape(arma::vec(Rot.memptr(), 9), 3, 3), P = Rm3 * tx.element_pos;

    const chan_t c = quadriga_lib::gbsm_channel(tx, rx, r, {"rays", "phase"}, 0, {0.0}, {}, {}, arma::mat(To));
    REQUIRE(c.coeff[0].n_slices == 4);
    auto phase_err = [&](arma::uword i, const std::function<double(arma::uword, arma::uword)> &ph)
    {
        double d = 0.0;
        const std::complex<double> c00 = c.coeff[0](0, 0, i);
        for (arma::uword s = 0; s < 4; ++s)
            for (arma::uword u = 0; u < 2; ++u)
            {
                const std::complex<double> q = c.coeff[0](u, s, i) / c00, e = std::polar(1.0, ph(u, s) - ph(0, 0));
                d = std::max(d, std::abs(q / std::abs(q) - e));
            }
        return d;
    };
    // LOS and GR: exact pair distances (GR through the image of the Tx element)
    auto los = [&](arma::uword u, arma::uword s) { return -k0 * arma::norm(R + rx.element_pos.col(u) - T - P.col(s)); };
    auto gr = [&](arma::uword u, arma::uword s)
    {
        const arma::vec Ts = T + P.col(s);
        return -k0 * arma::norm(R + rx.element_pos.col(u) - arma::vec{Ts(0), Ts(1), -Ts(2)});
    };
    // NLOS: eq. (7.6-47) at the Tx, plane wave at the Rx
    auto nlos = [&](arma::uword i, double s_trp)
    {
        return [&, i, s_trp](arma::uword u, arma::uword s)
        {
            const double d1 = s_trp * (d3D + c0 * r.delay(i));
            const arma::vec rt = {std::cos(r.eod(i)) * std::cos(r.aod(i)), std::cos(r.eod(i)) * std::sin(r.aod(i)), std::sin(r.eod(i))};
            const arma::vec rr = {std::cos(r.eoa(i)) * std::cos(r.aoa(i)), std::cos(r.eoa(i)) * std::sin(r.aoa(i)), std::sin(r.eoa(i))};
            return k0 * (d1 - arma::norm(d1 * rt - P.col(s))) + k0 * arma::dot(rr, rx.element_pos.col(u));
        };
    };
    CHECK(phase_err(0, los) < 2e-5);
    CHECK(phase_err(1, gr) < 2e-5);
    CHECK(phase_err(2, nlos(2, 1.0)) < 2e-5);
    CHECK(phase_err(3, nlos(3, 0.3)) < 2e-5);

    // NaN: the ray keeps its plane wave (equal to rays without nf_scale)
    rays_t rn = r, r0 = r;
    rn.nf_scale(3, 0) = arma::datum::nan;
    r0.nf_scale.reset();
    const chan_t cn = quadriga_lib::gbsm_channel(tx, rx, rn, {"rays", "phase"}, 0, {0.0}, {}, {}, arma::mat(To));
    const chan_t cp = quadriga_lib::gbsm_channel(tx, rx, r0, {"rays", "phase"}, 0, {0.0}, {}, {}, arma::mat(To));
    CHECK(arma::abs(cn.coeff[0].slice(3) - cp.coeff[0].slice(3)).max() < 1e-12 * arma::abs(cp.coeff[0].slice(3)).max());
    CHECK(arma::abs(cn.coeff[0].slice(2) - c.coeff[0].slice(2)).max() < 1e-12 * arma::abs(c.coeff[0].slice(2)).max());
    rn.nf_scale(0, 0) = arma::datum::nan; // LOS: plane wave as well
    const chan_t cl = quadriga_lib::gbsm_channel(tx, rx, rn, {"rays", "phase"}, 0, {0.0}, {}, {}, arma::mat(To));
    CHECK(arma::abs(cl.coeff[0].slice(0) - cp.coeff[0].slice(0)).max() < 1e-12 * arma::abs(cp.coeff[0].slice(0)).max());

    // Element delays ("absolute"): LOS and GR from the pair distances (GR through the image of the Tx element)
    const chan_t ca = quadriga_lib::gbsm_channel(tx, rx, r, {"rays", "phase", "absolute"}, 0, {0.0}, {}, {}, arma::mat(To));
    double d_dl = 0.0;
    for (arma::uword s = 0; s < 4; ++s)
        for (arma::uword u = 0; u < 2; ++u)
            d_dl = std::max({d_dl, std::abs(ca.delay[0](u, s, 0) * c0 + los(u, s) / k0), std::abs(ca.delay[0](u, s, 1) * c0 + gr(u, s) / k0)});
    CHECK(d_dl < 1e-9);

    // Frequency i_freq = 1: the scales of that frequency (ray 3 with 0.6 there), the wave number of 2·fc
    rays_t r2 = r;
    r2.center_freq = {fc, 2.0 * fc};
    r2.power = arma::join_rows(r.power, r.power);
    r2.polmat = arma::join_slices(r.polmat, r.polmat);
    r2.nf_scale = arma::join_rows(r.nf_scale, arma::vec{1.0, 1.0, 1.0, 0.6});
    REQUIRE(r2.is_valid() == "");
    const chan_t c2 = quadriga_lib::gbsm_channel(tx, rx, r2, {"rays", "phase"}, 1, {0.0}, {}, {}, arma::mat(To));
    {
        const double k2 = 2.0 * k0, d1 = 0.6 * (d3D + c0 * r.delay(3));
        const arma::vec rt = {std::cos(r.eod(3)) * std::cos(r.aod(3)), std::cos(r.eod(3)) * std::sin(r.aod(3)), std::sin(r.eod(3))};
        const arma::vec rr = {std::cos(r.eoa(3)) * std::cos(r.aoa(3)), std::cos(r.eoa(3)) * std::sin(r.aoa(3)), std::sin(r.eoa(3))};
        auto ph = [&](arma::uword u, arma::uword s)
        { return k2 * (d1 - arma::norm(d1 * rt - P.col(s))) + k2 * arma::dot(rr, rx.element_pos.col(u)); };
        double d = 0.0;
        for (arma::uword s = 0; s < 4; ++s)
            for (arma::uword u = 0; u < 2; ++u)
            {
                const std::complex<double> q = c2.coeff[0](u, s, 3) / c2.coeff[0](0, 0, 3);
                d = std::max(d, std::abs(q / std::abs(q) - std::polar(1.0, ph(u, s) - ph(0, 0))));
            }
        CHECK(d < 2e-5);
    }

    // With visibility regions: the amplitudes of the regions, the phases of the near field (LOS and NLOS)
    rays_t rs = r, rsn = r;
    rs.nf_scale.reset();
    for (rays_t *x : {&rs, &rsn})
    {
        x->vis_region.ones(4, 4, 1);
        for (arma::uword i : {(arma::uword)0, (arma::uword)3})
            x->vis_region(0, i, 0) = r.aod(i) + 0.5 * arma::datum::pi, x->vis_region(1, i, 0) = 1.0,
            x->vis_region(2, i, 0) = 0.3, x->vis_region(3, i, 0) = 0.5;
        REQUIRE(x->is_valid() == "");
    }
    const chan_t cs = quadriga_lib::gbsm_channel(tx, rx, rs, {"rays", "phase"}, 0, {0.0}, {}, {}, arma::mat(To));
    const chan_t cb = quadriga_lib::gbsm_channel(tx, rx, rsn, {"rays", "phase"}, 0, {0.0}, {}, {}, arma::mat(To));
    double d_amp = 0.0, d_ph = 0.0, sns_effect = 0.0;
    for (arma::uword i : {(arma::uword)0, (arma::uword)3})
        for (arma::uword s = 0; s < 4; ++s)
            for (arma::uword u = 0; u < 2; ++u)
            {
                // amplitude: the near-field amplitude times the factor of the regions (with / without them, plane wave)
                const std::complex<double> b = cb.coeff[0](u, s, i), a = cs.coeff[0](u, s, i), n = c.coeff[0](u, s, i);
                const std::complex<double> p = cp.coeff[0](u, s, i);
                d_amp = std::max(d_amp, std::abs(std::abs(b) - std::abs(n) * std::abs(a) / std::abs(p)) / std::abs(n));
                d_ph = std::max(d_ph, std::abs(std::arg(b / n)));
                sns_effect = std::max(sns_effect, std::abs(std::abs(a) - std::abs(n)) / std::abs(n));
            }
    CHECK(d_amp < 1e-12);
    CHECK(d_ph < 1e-9);
    CHECK(sns_effect > 0.05); // the regions change the amplitudes

    // "drift" (own curvature from the scatterers) throws
    rays_t rd = r;
    quadriga_lib::ssf_scatterers(rd);
    CHECK_THROWS_AS(quadriga_lib::gbsm_channel(tx, rx, rd, {"rays", "drift"}), std::invalid_argument);
}
