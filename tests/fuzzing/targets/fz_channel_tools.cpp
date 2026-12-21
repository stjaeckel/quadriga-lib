// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Channel coefficient tools on fuzzed coefficient and delay cubes (consistent or mismatched sizes): quantize_delays
// (also with outputs that alias inputs), freq_response and freq_response_mf (single and vector forms), with the
// available kernels; calc_eigenvalues on cubes of equal or different sizes, with any group size, on both sides;
// calc_capacity on small frequency responses and on channels of these cubes, with a fuzzed channel index, SNR, Tx
// powers and flags of both directions; channel_reverse on a channel of these cubes with fuzzed interaction counts and per-end par_data entries: a valid
// channel must not throw, and reversing it twice must give it back

#include "fuzz_target.hpp"
#include "../../catch2_tests/qd_test_flags.hpp"

template <typename T>
static void run(fz::input &in)
{
    // Up to 4 snapshots (or frequencies) of up to 4 x 4 antennas and 8 paths
    const arma::uword n_snap = in.size(4), n_rx = in.size(4), n_tx = in.size(4);
    const bool consistent = in.ConsumeIntegralInRange<int>(0, 3) != 0;
    const bool shared = in.ConsumeBool();
    const T delay_scale = in.ConsumeBool() ? T(1.0e-8) : T(1);
    std::vector<arma::Cube<std::complex<T>>> cf;
    std::vector<arma::Cube<T>> dl;
    for (arma::uword s = 0; s < n_snap; ++s)
    {
        arma::uword n_path = in.size(8);
        auto sz = [&](arma::uword n) { return consistent ? n : in.size(n + 1); };
        const arma::Cube<T> re = in.cube<T>(n_rx, n_tx, n_path), im = in.cube<T>(n_rx, n_tx, n_path);
        cf.emplace_back(re, im);
        dl.push_back(shared ? in.cube<T>(sz(1), sz(1), sz(n_path)) : in.cube<T>(sz(n_rx), sz(n_tx), sz(n_path)));
        dl.back() *= delay_scale;
    }
    if (!consistent && in.ConsumeBool())
    {
        if (in.ConsumeBool())
            cf.resize(in.size(5));
        else
            dl.resize(in.size(5));
    }

    // quantize_delays: outputs are fresh vectors or the inputs of the same type
    {
        std::vector<arma::Cube<std::complex<T>>> icf = cf, o1;
        std::vector<arma::Cube<T>> idl = dl, o2;
        std::vector<arma::Cube<std::complex<T>>> *q_cf = in.ConsumeIntegralInRange<int>(0, 7) < 6 ? &o1 : &icf;
        std::vector<arma::Cube<T>> *q_dl = in.ConsumeIntegralInRange<int>(0, 7) < 6 ? &o2 : &idl;
        T tap = in.ConsumeBool() ? T(5.0e-9) : in.value<T>();
        arma::uword max_taps = in.ConsumeIntegralInRange<int>(0, 7) == 0 ? std::numeric_limits<arma::uword>::max() : in.size(64);
        T exponent = in.ConsumeBool() ? T(1) : in.value<T>();
        int fix_taps = in.ConsumeIntegralInRange<int>(-1, 4);
        fz::clean([&] { quadriga_lib::quantize_delays(icf, idl, *q_cf, *q_dl, tap, max_taps, exponent, fix_taps); });
    }

    // channel_reverse: the interaction counts address interact_coord; is_valid must catch every mismatch
    {
        quadriga_lib::channel<T> c;
        c.name = in.ConsumeBool() ? "BS1_UT1" : "a_b_c";
        c.tx_pos = in.mat<T>(in.size(4), in.size(3)), c.rx_pos = in.mat<T>(3, in.size(3));
        c.coeff = cf, c.delay = dl;
        if (in.ConsumeBool())
            for (const auto &x : cf)
            {
                const arma::uword n_path = consistent ? x.n_slices : in.size(9);
                arma::Col<unsigned> n(n_path);
                for (auto &v : n)
                    v = (unsigned)in.size(4);
                c.n_interact.push_back(n);
                c.interact_coord.push_back(in.mat<T>(in.size(4), consistent ? arma::accu(n) : in.size(16)));
                c.polmat.push_back(in.mat<T>(consistent ? 8 : in.size(9), n_path));
                c.path_angles.push_back(in.mat<T>(n_path, consistent ? 4 : in.size(5)));
                c.fbs_pos.push_back(in.mat<T>(3, n_path)), c.lbs_pos.push_back(in.mat<T>(3, n_path));
            }
        if (in.ConsumeBool())
            c.par_names = {"b_med", "fbs_pos", "lbs_pos"},
            c.par_data = {std::any(in.col<double>(in.size(3))), std::any(arma::fmat(3, 2, arma::fill::ones)), std::any(arma::fmat(3, 2, arma::fill::zeros))};
        if (!c.is_valid().empty())
            fz::clean([&] { quadriga_lib::channel_reverse(c); });
        else // An exception here is a finding; the values only move, so twice gives the same bits (also NaN)
        {
            auto r = c;
            quadriga_lib::channel_reverse(r), quadriga_lib::channel_reverse(r);
            auto same_bits = [](const auto &a, const auto &b)
            {
                if (a.size() != b.size())
                    return false;
                for (size_t s = 0; s < a.size(); ++s)
                    if (a[s].n_elem != b[s].n_elem || a[s].n_rows != b[s].n_rows ||
                        (a[s].n_elem != 0 && std::memcmp(a[s].memptr(), b[s].memptr(), a[s].n_elem * sizeof(*a[s].memptr())) != 0))
                        return false;
                return true;
            };
            if (r.name != c.name || !same_bits(r.coeff, c.coeff) || !same_bits(r.delay, c.delay) || !same_bits(r.polmat, c.polmat) ||
                !same_bits(r.path_angles, c.path_angles) || !same_bits(r.interact_coord, c.interact_coord) || !same_bits(r.fbs_pos, c.fbs_pos))
                std::abort();
        }
    }

    // Outputs: nullptr or an object, sometimes with a stale size
    const uint8_t out_mask = in.ConsumeIntegral<uint8_t>();
    const int use_kernel = in.ConsumeIntegralInRange<int>(0, quadriga_lib::quadriga_lib_has_AVX2() ? 2 : 1);
    arma::Col<T> pilot = in.col<T>(in.size(16));
    const double bandwidth = in.value<double>();

    // freq_response on one snapshot
    {
        static const arma::Cube<std::complex<T>> empty_c;
        static const arma::Cube<T> empty;
        const arma::uword s = n_snap == 0 ? 0 : in.ConsumeIntegralInRange<arma::uword>(0, n_snap - 1);
        const arma::Cube<std::complex<T>> &a = s < cf.size() ? cf[s] : empty_c;
        const arma::Cube<T> &d = s < dl.size() ? dl[s] : empty;
        arma::Cube<std::complex<T>> h;
        if (out_mask & 8)
            h.set_size(in.size(3), in.size(3), in.size(3));
        fz::clean([&] { quadriga_lib::freq_response(a, d, pilot, bandwidth, h, use_kernel); });
    }

    // freq_response on all or some snapshots
    {
        arma::uvec i_snap(in.size(5));
        for (auto &i : i_snap)
            i = in.index(n_snap);
        std::vector<arma::Cube<std::complex<T>>> h;
        if (out_mask & 8)
            h.resize(in.size(3));
        fz::clean([&] { quadriga_lib::freq_response(cf, dl, pilot, bandwidth, h,
                                                    fz::opt((out_mask & 32), i_snap), use_kernel); });
    }

    // freq_response_mf with the snapshots as input frequencies
    {
        arma::Col<T> freq = in.col<T>(in.ConsumeBool() ? n_snap : in.size(5)), freq_new = in.col<T>(in.size(16));
        if (in.ConsumeBool())
            freq = arma::sort(freq);
        if (in.ConsumeBool())
            freq *= T(1.0e9), freq_new *= T(1.0e9);
        arma::Cube<std::complex<T>> h;
        const quadriga_lib::flag_list flags = qdt_flags({{"dephased", in.ConsumeBool()}});
        fz::clean([&] { quadriga_lib::freq_response_mf(cf, dl, freq, freq_new, h, flags, use_kernel); });

        // freq_response_mf on copies of this input as snapshots, one of them sometimes truncated
        const arma::uword n_batch = in.size(3);
        std::vector<std::vector<arma::Cube<std::complex<T>>>> b_cf(n_batch, cf);
        std::vector<std::vector<arma::Cube<T>>> b_dl(n_batch, dl);
        if (n_batch != 0 && in.ConsumeBool())
            b_cf[in.ConsumeIntegralInRange<arma::uword>(0, n_batch - 1)].resize(in.size(5));
        arma::uvec i_snap(in.size(5));
        for (auto &i : i_snap)
            i = in.index(n_batch);
        std::vector<arma::Cube<std::complex<T>>> v;
        if (out_mask & 8)
            v.resize(in.size(3));
        fz::clean([&] { quadriga_lib::freq_response_mf(b_cf, b_dl, freq, freq_new, v,
                                                       flags, fz::opt((out_mask & 32), i_snap), use_kernel); });
    }

    // calc_eigenvalues with very small to very large entries; one snapshot sometimes has another size
    {
        const arma::uword n_carrier = in.size(24);
        using lim = std::numeric_limits<T>;
        const T scales[] = {T(1), std::sqrt(lim::min()), std::sqrt(lim::denorm_min()), lim::min(), std::sqrt(lim::max()), lim::max()};
        std::vector<arma::Cube<std::complex<T>>> hmat(in.size(3));
        for (auto &h : hmat)
            h = in.cx_cube<T>(n_rx, n_tx, n_carrier) * in.PickValueInArray(scales);
        if (!hmat.empty() && in.ConsumeIntegralInRange<int>(0, 7) == 0)
            hmat.back() = in.cx_cube<T>(in.size(4), in.size(4), in.size(24));
        const arma::uword any = in.size(25), largest = std::numeric_limits<arma::uword>::max();
        const arma::uword group_size = in.PickValueInArray({arma::uword(0), arma::uword(1), arma::uword(2), arma::uword(12), n_carrier, any, largest});
        for (const bool tx_side : {false, true})
            fz::clean([&] { quadriga_lib::calc_eigenvalues(hmat, group_size, qdt_flags({{"tx", tx_side}})); });
    }

    // calc_capacity on small frequency responses and on channels of the coefficient cubes, with a fuzzed channel index
    // (sizes and entries also out of range), SNR, Tx powers, noise figure and flags
    {
        const arma::uword n_ch = in.size(5), n_carrier = in.size(4), n_s = in.size(3);
        std::vector<std::vector<arma::Cube<std::complex<T>>>> hm(n_ch);
        for (auto &h : hm)
        {
            const arma::uword n_r = in.size(3), n_t = in.size(3), n_ss = consistent ? n_s : in.size(3);
            for (arma::uword s = 0; s < n_ss; ++s)
                h.push_back(in.cx_cube<T>(n_r, n_t, consistent ? n_carrier : in.size(4)));
        }
        std::vector<quadriga_lib::channel<T>> ch(in.size(3));
        for (auto &c : ch)
            c.coeff = cf, c.delay = dl;
        auto make_ind = [&](arma::uword n)
        {
            arma::umat ind;
            const int kind = in.ConsumeIntegralInRange<int>(0, 3);
            if (kind == 1) // Two cells: channel c from Tx node c % 2 to Rx node c / 2, served by Tx node (c / 2) % 2
            {
                ind.zeros(5, n);
                for (arma::uword c = 0; c < n; ++c)
                    ind(0, c) = c % 2, ind(1, c) = c / 2, ind(4, c) = (c / 2) % 2;
            }
            else if (kind >= 2)
            {
                ind.set_size(in.ConsumeIntegralInRange<int>(0, 7) != 0 ? 5 : in.size(6), consistent ? n : in.size(6));
                for (auto &x : ind)
                    x = in.index(4);
            }
            return ind;
        };
        auto make_list = [&](arma::uword n_max)
        {
            arma::vec v(in.size(n_max));
            for (auto &x : v)
                x = in.ConsumeBool() ? double(in.ConsumeIntegralInRange<int>(-30, 60)) : in.value<double>();
            return v;
        };
        // 0-2: equal power, 3-4: DPC, 5: two scheme flags, 6-8: MRT, ZF, RZF, 9-12: MRC, MMSE, SIC, MAC; the power and
        // direction flags independent of the scheme, so that the errors of invalid combinations are reached
        const int mode = in.ConsumeIntegralInRange<int>(0, 12);
        const quadriga_lib::flag_list flags = qdt_flags({{"waterfill", in.ConsumeBool()}, {"sumpower", in.ConsumeBool()},
                                                         {"dpc", mode >= 3 && mode <= 5}, {"mrt", mode == 5 || mode == 6},
                                                         {"zf", mode == 7}, {"rzf", mode == 8}, {"mrc", mode == 9},
                                                         {"mmse", mode == 10}, {"sic", mode == 11}, {"mac", mode == 12},
                                                         {"uplink", in.ConsumeBool()}, {"reverse", in.ConsumeBool()},
                                                         {"blind", in.ConsumeBool()}, {"steered", in.ConsumeBool()},
                                                         {"normalize", in.ConsumeBool()}});
        const arma::vec snr_dB = make_list(1), tx_power_dBm = make_list(3);
        const arma::vec noise_figure_dB = in.ConsumeBool() ? arma::vec() : make_list(2);
        const double bw = in.ConsumeBool() ? 20.0e6 : bandwidth;
        const arma::umat ind_h = make_ind(n_ch), ind_c = make_ind(ch.size());
        arma::Cube<T> pw;
        arma::Cube<T> *p = in.ConsumeBool() ? &pw : nullptr; // The power output
        fz::clean([&] { quadriga_lib::calc_capacity(hm, bw, flags, ind_h, snr_dB, tx_power_dBm, noise_figure_dB, p); });
        fz::clean([&] { quadriga_lib::calc_capacity(ch, pilot, bw, flags, ind_c, snr_dB, tx_power_dBm, noise_figure_dB,
                                                    p); });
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
