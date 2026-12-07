// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Channel coefficients from paths and antenna arrays: get_channels_spherical, get_channels_planar, their "_vec" batch
// forms, get_channels_irs and get_channels_multifreq with generated or fuzzed arrayants, fuzzed positions, orientations and path data
// (consistent or mismatched sizes), optional outputs, options and the available kernels

#include "fuzz_target.hpp"
#include "../../catch2_tests/qd_test_flags.hpp"

// A generated arrayant on a 30 degree grid (with fuzzed positions and coupling), or a fuzzed one
// Tx element gains of a call: none, or a complex matrix of the right or a wrong row count (the size check)
template <typename T, typename I>
static arma::Mat<std::complex<T>> el_gain(I &in, arma::uword n_el, arma::uword n_path)
{
    arma::Mat<std::complex<T>> G;
    if (!in.ConsumeBool())
        return G;
    const arma::uword r = in.ConsumeBool() ? n_el : n_el + 1;
    const arma::Col<T> re = in.template col<T>(r * n_path), im = in.template col<T>(r * n_path);
    G.set_size(r, n_path);
    for (arma::uword i = 0; i < G.n_elem && i < re.n_elem && i < im.n_elem; ++i)
        G(i) = std::complex<T>(re(i), im(i));
    return G;
}

template <typename T>
static quadriga_lib::arrayant<T> antenna(fz::input &in)
{
    quadriga_lib::arrayant<T> a;
    switch (in.ConsumeIntegralInRange<int>(0, 5))
    {
    case 0:
        return quadriga_lib::generate_antenna<T>("omni", T(30));
    case 1:
        return quadriga_lib::generate_antenna<T>("xpol", T(30));
    case 2:
        fz::clean([&] { a = quadriga_lib::generate_antenna<T>("ula", T(30), T(3.5e9), {}, {1, in.size(4)}, {in.value<T>()}); });
        break;
    case 3:
    {
        const arma::uword M = in.size(2), N = in.size(2), M_P = in.ConsumeBool() ? 1 : 0, pol = in.ConsumeIntegralInRange<unsigned>(1, 3);
        fz::clean([&] { a = quadriga_lib::generate_antenna<T>("3GPP", 30.0, 3.5e9, {}, {M, N}, {}, {pol}, {M_P}, {5.0}); });
        break;
    }
    default:
        return fz::arrayant<T>(in);
    }
    if (in.ConsumeBool() && a.n_elements() != 0)
        a.element_pos = in.mat<T>(3, a.n_elements());
    if (in.ConsumeBool() && a.n_elements() != 0)
    {
        arma::uword n_p = in.size(4);
        a.port_weights = in.cx_mat<T>(a.n_elements(), n_p);
    }
    return a;
}

// Path data of n_path paths; each size is wrong in about one input of four
template <typename T>
struct paths
{
    arma::Mat<T> fbs, lbs, M;
    arma::Col<T> gain, length;
    paths(fz::input &in, arma::uword n_path, arma::uword m_rows = 8)
    {
        const bool consistent = in.ConsumeIntegralInRange<int>(0, 3) != 0;
        auto sz = [&](arma::uword n) { return consistent ? n : in.size(n + 1); };
        fbs = in.mat<T>(sz(3), sz(n_path)), lbs = in.mat<T>(sz(3), sz(n_path));
        gain = in.col<T>(sz(n_path)), length = in.col<T>(sz(n_path));
        M = in.mat<T>(sz(m_rows), sz(n_path));
        if (in.ConsumeBool()) // non-negative path lengths
            length = arma::abs(length);
    }
};

template <typename T>
static void run(fz::input &in)
{
    quadriga_lib::arrayant<T> tx = antenna<T>(in), rx = antenna<T>(in);
    T p[12];
    for (auto &v : p)
        v = in.value<T>();
    const T fc = in.ConsumeBool() ? T(3.5e9) : in.value<T>();
    const bool absolute = in.ConsumeBool(), fake_los = in.ConsumeBool();
    const uint8_t outs = in.ConsumeIntegral<uint8_t>();
    arma::Cube<std::complex<T>> cf;
    arma::Cube<T> dl, aod, eod, aoa, eoa;
    auto opt = [&](arma::Cube<T> &x, int bit) { return (outs >> bit) & 1 ? &x : nullptr; };
    // Positions and orientations from p[i], p[i + 1], p[i + 2]; bit 7 of 'outs' selects [1, 3] instead of [3, 1]
    auto pos = [&](int i)
    {
        arma::Mat<T> m = {p[i], p[i + 1], p[i + 2]};
        return (outs & 128) ? m : arma::Mat<T>(m.t());
    };

    switch (in.ConsumeIntegralInRange<int>(0, 4))
    {
    case 0:
    {
        paths<T> q(in, in.size(8));
        const int use_kernel = in.ConsumeIntegralInRange<int>(0, quadriga_lib::quadriga_lib_has_AVX2() ? 2 : 1);
        const arma::Mat<std::complex<T>> G = el_gain<T>(in, tx.e_theta.n_slices, q.gain.n_elem);
        fz::clean([&] { quadriga_lib::get_channels_spherical(tx, rx, pos(0), pos(3), pos(6), pos(9), q.fbs, q.lbs, q.gain, q.length,
                                                             q.M, cf, dl, fc, qdt_flags({{"use_absolute_delays", absolute}, {"add_fake_los_path", fake_los}}), G, opt(aod, 3),
                                                             opt(eod, 4), opt(aoa, 5), opt(eoa, 6), use_kernel); });
        break;
    }
    case 1:
    {
        const arma::uword n_path = in.size(8);
        paths<T> q(in, n_path);
        arma::Col<T> a1 = in.col<T>(n_path), a2 = in.col<T>(n_path), a3 = in.col<T>(in.ConsumeBool() ? n_path : in.size(9)),
                     a4 = in.col<T>(n_path), doppler;
        const int use_kernel = in.ConsumeIntegralInRange<int>(0, quadriga_lib::quadriga_lib_has_AVX2() ? 2 : 1);
        const arma::Mat<std::complex<T>> G = el_gain<T>(in, tx.e_theta.n_slices, n_path);
        fz::clean([&] { quadriga_lib::get_channels_planar(tx, rx, pos(0), pos(3), pos(6), pos(9), a1, a2, a3, a4, q.gain, q.length,
                                                          q.M, cf, dl, fc, qdt_flags({{"use_absolute_delays", absolute}, {"add_fake_los_path", fake_los}}),
                                                          G, (outs & 8) ? &doppler : nullptr, use_kernel); });
        break;
    }
    case 2:
    {
        quadriga_lib::arrayant<T> irs = antenna<T>(in), irs2 = antenna<T>(in);
        T ip[6];
        for (auto &v : ip)
            v = in.value<T>();
        const arma::uword n1 = in.size(6), n2 = in.size(6);
        paths<T> q1(in, n1), q2(in, n2);
        const arma::uword i_irs = in.index(irs.n_ports());
        const T threshold = in.ConsumeBool() ? T(-140) : in.value<T>();
        std::vector<bool> active(in.ConsumeBool() ? n1 * n2 : in.size(n1 * n2 + 1));
        for (size_t i = 0; i < active.size(); ++i)
            active[i] = in.ConsumeBool();
        const bool use_irs2 = in.ConsumeBool(), use_active = in.ConsumeBool();
        const arma::Mat<T> irs_pos = {ip[0], ip[1], ip[2]}, irs_orientation = {ip[3], ip[4], ip[5]};
        const int use_kernel = in.ConsumeIntegralInRange<int>(0, quadriga_lib::quadriga_lib_has_AVX2() ? 2 : 1);
        std::vector<bool> active_out;
        const bool use_active_out = in.ConsumeBool();
        fz::clean([&] { quadriga_lib::get_channels_irs(tx, rx, irs, pos(0), pos(3), pos(6), pos(9), irs_pos, irs_orientation,
                                                       q1.fbs, q1.lbs, q1.gain, q1.length, q1.M, q2.fbs, q2.lbs, q2.gain, q2.length,
                                                       q2.M, cf, dl, i_irs, threshold, fc, qdt_flags({{"use_absolute_delays", absolute}}),
                                                       opt(aod, 3), opt(eod, 4), opt(aoa, 5), opt(eoa, 6),
                                                       fz::opt(use_irs2, irs2), fz::opt(use_active, active),
                                                       use_active_out ? &active_out : nullptr, use_kernel); });
        break;
    }
    case 3:
    {
        // Batch forms: up to 4 snapshots with their own path counts, positions [3, 1] or [3, n_cols] (n_cols fuzzed)
        const arma::uword n_snap = in.size(4);
        std::vector<arma::Mat<T>> fbs, lbs, M;
        std::vector<arma::Col<T>> gain, length, a1, a2, a3, a4;
        for (arma::uword s = 0; s < n_snap; ++s)
        {
            const arma::uword n_path = in.size(6);
            paths<T> q(in, n_path);
            fbs.push_back(q.fbs), lbs.push_back(q.lbs), M.push_back(q.M), gain.push_back(q.gain), length.push_back(q.length);
            a1.push_back(in.col<T>(n_path)), a2.push_back(in.col<T>(n_path)), a3.push_back(in.col<T>(n_path)), a4.push_back(in.col<T>(n_path));
        }
        if (in.ConsumeBool() && n_snap != 0) // one list shorter than the others
            (in.ConsumeBool() ? gain : a3).pop_back();
        auto cols = [&](int i)
        {
            const arma::uword n = in.ConsumeBool() ? 1 : (in.ConsumeBool() ? n_snap : in.size(5));
            arma::Mat<T> m(3, n);
            for (arma::uword c = 0; c < n; ++c)
                m(0, c) = p[i] + T(c), m(1, c) = p[i + 1], m(2, c) = p[i + 2];
            return m;
        };
        const arma::Mat<T> tp = cols(0), to = cols(3), rp = cols(6), ro = cols(9);
        std::vector<arma::Cube<T>> v_dl, v_aod, v_eod, v_aoa, v_eoa;
        std::vector<arma::Col<T>> v_dop;
        std::vector<arma::Cube<std::complex<T>>> v_cf;
        auto vopt = [&](std::vector<arma::Cube<T>> &x, int bit) { return (outs >> bit) & 1 ? &x : nullptr; };
        const int use_kernel = in.ConsumeIntegralInRange<int>(0, quadriga_lib::quadriga_lib_has_AVX2() ? 2 : 1);
        const arma::Mat<std::complex<T>> G = el_gain<T>(in, tx.e_theta.n_slices, gain.empty() ? 0 : gain[0].n_elem);
        if (in.ConsumeBool())
            fz::clean([&] { quadriga_lib::get_channels_spherical<T>(tx, rx, tp, to, rp, ro, fbs, lbs, gain, length, M,
                                                                    v_cf, v_dl, fc, qdt_flags({{"use_absolute_delays", absolute}, {"add_fake_los_path", fake_los}}), G,
                                                                    vopt(v_aod, 3), vopt(v_eod, 4), vopt(v_aoa, 5), vopt(v_eoa, 6),
                                                                    use_kernel); });
        else
            fz::clean([&] { quadriga_lib::get_channels_planar<T>(tx, rx, tp, to, rp, ro, a1, a2, a3, a4, gain, length, M,
                                                                 v_cf, v_dl, fc, qdt_flags({{"use_absolute_delays", absolute}, {"add_fake_los_path", fake_los}}),
                                                                 G, (outs & 8) ? &v_dop : nullptr, use_kernel); });
        break;
    }
    default:
    {
        // Up to 3 frequencies per array, path gain [n_path, n_freq], M [8 or 2, n_path, n_freq]
        std::vector<quadriga_lib::arrayant<T>> tx_vec, rx_vec;
        for (arma::uword f = 0, n = in.size(3); f < n; ++f)
            tx_vec.push_back(in.ConsumeIntegralInRange<int>(0, 5) == 0 ? antenna<T>(in) : tx), tx_vec.back().center_freq = in.value<T>();
        for (arma::uword f = 0, n = in.size(3); f < n; ++f)
            rx_vec.push_back(in.ConsumeIntegralInRange<int>(0, 5) == 0 ? antenna<T>(in) : rx), rx_vec.back().center_freq = in.value<T>();
        const arma::uword n_path = in.size(8), n_fin = in.size(3);
        paths<T> q(in, n_path);
        const bool consistent = in.ConsumeIntegralInRange<int>(0, 3) != 0;
        auto sz = [&](arma::uword n) { return consistent ? n : in.size(n + 1); };
        arma::Mat<T> gain = in.mat<T>(sz(n_path), sz(n_fin));
        arma::Cube<T> M = in.cube<T>(in.ConsumeBool() ? 8 : (consistent ? 2 : in.size(9)), sz(n_path), sz(n_fin));
        arma::Col<T> f_in = in.col<T>(sz(n_fin)), f_out = in.col<T>(in.size(6));
        if (in.ConsumeBool())
            f_in = arma::sort(f_in);
        const T speed = in.ConsumeBool() ? T(299792458.0) : (in.ConsumeBool() ? T(343) : in.value<T>());
        std::vector<arma::Cube<std::complex<T>>> v_cf;
        std::vector<arma::Cube<T>> v_dl;
        const int use_kernel = in.ConsumeIntegralInRange<int>(0, quadriga_lib::quadriga_lib_has_AVX2() ? 2 : 1);
        fz::clean([&] { quadriga_lib::get_channels_multifreq<T>(tx_vec, rx_vec, pos(0), pos(3), pos(6), pos(9), q.fbs, q.lbs, gain,
                                                                q.length, M, f_in, f_out, v_cf, v_dl, qdt_flags({{"use_absolute_delays", absolute}, {"add_fake_los_path", fake_los}}), speed,
                                                                use_kernel); });
    }
    }
}

void fuzz_seeds(const fz::seeds &) {}

void fuzz_one(const uint8_t *data, size_t size)
{
    fz::input in(data, size);
    if (in.ConsumeBool())
        run<float>(in);
    else
        run<double>(in);
}
