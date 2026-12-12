// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_tools.hpp"
#include "quadriga_channel.hpp"
#include "qd_helpers_shared.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace
{
    using qd_cxd = std::complex<double>;
    constexpr double qd_cap_nan = std::numeric_limits<double>::quiet_NaN();

    // Mode flags; a call takes at most one
    const std::vector<std::string> qd_cap_modes = {"waterfill"};

    // Cholesky factor of the Hermitian positive definite matrix A [n, n] in place (lower triangle, A = L L^H; the upper
    // triangle is left as it was). Returns log2 det A, or NaN if A is not positive definite or not finite.
    double qd_cap_chol(arma::cx_mat &A)
    {
        const arma::uword n = A.n_rows;
        double logdet = 0.0;
        for (arma::uword j = 0; j < n; ++j)
        {
            double d = A.at(j, j).real();
            for (arma::uword k = 0; k < j; ++k)
                d -= std::norm(A.at(j, k));
            if (!(d > 0.0) || d == arma::datum::inf) // Also NaN or Inf entries
                return qd_cap_nan;
            const double l = std::sqrt(d);
            A.at(j, j) = l;
            logdet += std::log(d);
            for (arma::uword i = j + 1; i < n; ++i)
            {
                qd_cxd s = A.at(i, j);
                for (arma::uword k = 0; k < j; ++k)
                    s -= A.at(i, k) * std::conj(A.at(j, k));
                A.at(i, j) = s / l;
            }
        }
        return logdet / std::log(2.0);
    }

    // X = L^-1 X with the lower triangular factor L [n, n] of qd_cap_chol, X [n, m]
    void qd_cap_solve(const arma::cx_mat &L, arma::cx_mat &X)
    {
        for (arma::uword c = 0; c < X.n_cols; ++c)
        {
            qd_cxd *x = X.colptr(c);
            for (arma::uword i = 0; i < X.n_rows; ++i)
            {
                qd_cxd s = x[i];
                for (arma::uword k = 0; k < i; ++k)
                    s -= L.at(i, k) * x[k];
                x[i] = s / L.at(i, i);
            }
        }
    }

    // The smaller Gram matrix of X [n_r, n_t]: X X^H if n_r <= n_t, else X^H X; [m, m] with m = min(n_r, n_t), exactly
    // Hermitian. Returns its trace.
    double qd_cap_gram(const arma::cx_mat &X, arma::cx_mat &A)
    {
        const bool rows = X.n_rows <= X.n_cols;
        const arma::uword m = rows ? X.n_rows : X.n_cols, len = rows ? X.n_cols : X.n_rows;
        A.set_size(m, m);
        double trace = 0.0;
        for (arma::uword q = 0; q < m; ++q)
        {
            for (arma::uword p = 0; p <= q; ++p)
            {
                qd_cxd s = 0.0;
                for (arma::uword i = 0; i < len; ++i)
                    s += rows ? X.at(p, i) * std::conj(X.at(q, i)) : std::conj(X.at(i, p)) * X.at(i, q);
                A.at(p, q) = s;
                A.at(q, p) = std::conj(s);
            }
            A.at(q, q) = A.at(q, q).real();
            trace += A.at(q, q).real();
        }
        return trace;
    }

    // Water-filling with the total power 1 over the stream gains lambda >= 0: p_i = (mu - 1 / lambda_i)^+ with
    // sum p_i = 1 (Telatar 1999, Sec. 3.1). Returns the powers [n].
    arma::vec qd_cap_waterfill(const arma::vec &lambda)
    {
        const arma::uvec order = arma::sort_index(lambda, "descend");
        arma::uword k = 0; // Streams with gain
        while (k < lambda.n_elem && lambda[order[k]] > 0.0)
            ++k;
        double mu = 0.0;
        for (; k > 0; --k)
        {
            double s = 1.0;
            for (arma::uword i = 0; i < k; ++i)
                s += 1.0 / lambda[order[i]];
            mu = s / double(k);
            if (mu > 1.0 / lambda[order[k - 1]]) // The weakest stream still gets power
                break;
        }
        arma::vec p(lambda.n_elem, arma::fill::zeros);
        for (arma::uword i = 0; i < k; ++i)
            p[order[i]] = mu - 1.0 / lambda[order[i]];
        return p;
    }

    // Capacity of one served Rx node in [bit/s/Hz] alone with full power (single-link modes): H [n_r, n_t] is the
    // serving channel with the SNR of its Tx node included, R [n_r, n_r] the covariance of the noise and the
    // interference (empty: no interference, R = I). H is changed.
    double qd_cap_single(arma::cx_mat &H, const arma::cx_mat &R, bool waterfill, bool blind)
    {
        const bool whiten = !R.is_empty() && !(waterfill && blind);
        if (whiten) // H = L^-1 H with R = L L^H: then H^H H = H^H R^-1 H
        {
            arma::cx_mat L = R;
            if (std::isnan(qd_cap_chol(L)))
                return qd_cap_nan;
            qd_cap_solve(L, H);
        }
        arma::cx_mat A, V;
        const double trace = qd_cap_gram(H, A);
        if (!waterfill) // Equal power: log2 det(I + H H^H / n_t)
        {
            A /= double(H.n_cols);
            A.diag() += 1.0;
            return qd_cap_chol(A);
        }
        if (!std::isfinite(trace))
            return qd_cap_nan;

        const bool blind_r = !R.is_empty() && blind;
        qd_jacobi_eigenvalues(A, trace, blind_r ? &V : nullptr);
        const arma::vec lambda = arma::real(A.diag()); // Values <= 0 (rounding) get no power
        const arma::vec p = qd_cap_waterfill(lambda);
        if (!blind_r) // sum log2(1 + p_i lambda_i)
            return arma::accu(arma::log2(1.0 + p % lambda));

        // Blind: the covariance Q = V diag(p) V^H of the eigenvectors of H^H H, the rate with R:
        // log2 det(R + H Q H^H) - log2 det R. If n_r <= n_t, H H^H = U diag(lambda) U^H gives
        // H Q H^H = U diag(p lambda) U^H, else H Q H^H = K K^H with K = H V diag(sqrt(p))
        arma::cx_mat K;
        if (H.n_rows <= H.n_cols)
            K = V * arma::diagmat(arma::conv_to<arma::cx_vec>::from(arma::sqrt(p % lambda)));
        else
            K = H * V * arma::diagmat(arma::conv_to<arma::cx_vec>::from(arma::sqrt(p)));
        arma::cx_mat M = R + K * K.t(), L = R;
        return qd_cap_chol(M) - qd_cap_chol(L);
    }

    // Which channels serve and interfere, and the power of each Tx node
    struct qd_cap_plan
    {
        arma::uvec tx, n_rx, n_tx;                         // Per channel: Tx node, number of Rx and Tx antennas
        arma::uvec slice;                                  // Per channel: the slice of its Rx node at its frequency
        arma::uvec serving;                                // Per slice: its serving channel
        std::vector<std::vector<arma::uword>> interferers; // Per slice: the channels of other Tx nodes
        std::vector<std::vector<arma::uword>> groups;      // Per group (serving Tx node, frequency): its slices
        arma::vec rho;                                     // Per channel: SNR of its Tx node, total Tx power over noise
        bool fixed = true, waterfill = false, blind = false;
    };

    // Checks the inputs and builds the plan; n_rx and n_tx per channel
    qd_cap_plan qd_cap_make_plan(const arma::uvec &n_rx, const arma::uvec &n_tx, double bandwidth,
                                 const quadriga_lib::flag_list &flags, const arma::umat &chan_ind,
                                 const quadriga_lib::double_list &snr_dB_in,
                                 const quadriga_lib::double_list &tx_power_dBm_in, double noise_figure_dB)
    {
        flags.check({"waterfill", "blind", "steered"});
        int n_mode = 0;
        for (const auto &m : qd_cap_modes)
            n_mode += flags.has(m) ? 1 : 0;
        if (n_mode > 1)
            throw std::invalid_argument("Input 'flags' can hold only one mode flag.");

        const arma::vec &snr_dB = snr_dB_in.vec(), &tx_power_dBm = tx_power_dBm_in.vec();
        if (!snr_dB.is_empty() && !tx_power_dBm.is_empty())
            throw std::invalid_argument("Inputs 'snr_dB' and 'tx_power_dBm' cannot be given together.");
        if (snr_dB.n_elem > 1)
            throw std::invalid_argument("Input 'snr_dB' must have one value.");
        if (snr_dB.n_elem == 1 && (std::isnan(snr_dB[0]) || snr_dB[0] == arma::datum::inf))
            throw std::invalid_argument("Input 'snr_dB' must not be NaN or +Inf.");
        for (double x : tx_power_dBm)
            if (std::isnan(x) || x == arma::datum::inf)
                throw std::invalid_argument("Input 'tx_power_dBm' must not hold NaN or +Inf.");
        if (!std::isfinite(noise_figure_dB))
            throw std::invalid_argument("Input 'noise_figure_dB' must be finite.");
        const bool fixed = tx_power_dBm.is_empty();
        if (!fixed && !(bandwidth > 0.0 && std::isfinite(bandwidth)))
            throw std::invalid_argument("Input 'bandwidth' must be positive and finite with 'tx_power_dBm'.");

        const arma::uword n_channel = n_rx.n_elem;
        if (!chan_ind.is_empty() && (chan_ind.n_rows != 5 || chan_ind.n_cols != n_channel))
            throw std::invalid_argument("Input 'chan_ind' must have 5 rows and one column per channel.");
        const bool ind = !chan_ind.is_empty();
        auto entry = [](arma::uword c) { return "Entry " + std::to_string(c) + ": "; };

        qd_cap_plan pl;
        pl.fixed = fixed, pl.waterfill = flags.has("waterfill"), pl.blind = flags.has("blind");
        pl.n_rx = n_rx, pl.n_tx = n_tx;
        pl.tx = ind ? arma::uvec(chan_ind.row(0).t()) : arma::uvec(n_channel, arma::fill::zeros);
        auto rx = [&](arma::uword c) { return ind ? chan_ind(1, c) : c; };
        auto freq = [&](arma::uword c) { return ind ? chan_ind(2, c) : arma::uword(0); };
        auto serv = [&](arma::uword c) { return ind ? chan_ind(4, c) : arma::uword(0); };

        // Antenna counts per node, unique channels, one serving node per Rx node and frequency
        using key3 = std::tuple<arma::uword, arma::uword, arma::uword>;
        std::map<arma::uword, arma::uword> rx_ant, tx_ant;
        std::map<key3, arma::uword> channel_of;                                  // (Tx, Rx, frequency) -> channel
        std::map<std::pair<arma::uword, arma::uword>, arma::uword> first_of;     // (Rx, frequency) -> first column
        for (arma::uword c = 0; c < n_channel; ++c)
        {
            if (!rx_ant.emplace(rx(c), n_rx[c]).second && rx_ant[rx(c)] != n_rx[c])
                throw std::invalid_argument(entry(c) + "The channel has another number of Rx antennas than an earlier "
                                                       "channel of its Rx node.");
            if (!tx_ant.emplace(pl.tx[c], n_tx[c]).second && tx_ant[pl.tx[c]] != n_tx[c])
                throw std::invalid_argument(entry(c) + "The channel has another number of Tx antennas than an earlier "
                                                       "channel of its Tx node.");
            if (!channel_of.emplace(key3(pl.tx[c], rx(c), freq(c)), c).second)
                throw std::invalid_argument(entry(c) + "Input 'chan_ind' has another column with the same Tx node, Rx "
                                                       "node and frequency.");
            const auto it = first_of.emplace(std::make_pair(rx(c), freq(c)), c).first;
            if (serv(it->second) != serv(c))
                throw std::invalid_argument(entry(c) + "The serving Tx node of the Rx node of this column differs from "
                                                       "that of an earlier column at this frequency.");
        }
        for (const auto &f : first_of)
            if (channel_of.count(key3(serv(f.second), f.first.first, f.first.second)) == 0)
                throw std::invalid_argument(entry(f.second) + "The serving Tx node of the Rx node of this column has no "
                                                              "channel to it at this frequency.");

        // Slices: the serving channels in their order; groups by serving node and frequency
        std::map<std::pair<arma::uword, arma::uword>, arma::uword> slice_of, group_of;
        std::vector<arma::uword> serving;
        for (arma::uword c = 0; c < n_channel; ++c)
            if (pl.tx[c] == serv(c))
            {
                slice_of[std::make_pair(rx(c), freq(c))] = serving.size();
                const auto g = group_of.emplace(std::make_pair(serv(c), freq(c)), pl.groups.size());
                if (g.second)
                    pl.groups.emplace_back();
                pl.groups[g.first->second].push_back(serving.size());
                serving.push_back(c);
            }
        pl.serving = arma::uvec(serving);
        pl.interferers.resize(serving.size());
        pl.slice.set_size(n_channel);
        for (arma::uword c = 0; c < n_channel; ++c)
        {
            pl.slice[c] = slice_of.at(std::make_pair(rx(c), freq(c)));
            if (pl.tx[c] != serv(c))
                pl.interferers[pl.slice[c]].push_back(c);
        }

        // SNR of the Tx node of each channel: fixed, or the Tx power over the thermal noise in the bandwidth with the
        // noise figure
        if (!fixed && tx_power_dBm.n_elem != 1 && n_channel != 0 && pl.tx.max() >= tx_power_dBm.n_elem)
            throw std::invalid_argument("Input 'tx_power_dBm' must have one value or one per Tx node.");
        pl.rho.set_size(n_channel);
        const double noise_dBm = -174.0 + 10.0 * std::log10(bandwidth) + noise_figure_dB;
        for (arma::uword c = 0; c < n_channel; ++c)
            pl.rho[c] = fixed ? std::pow(10.0, (snr_dB.is_empty() ? 10.0 : snr_dB[0]) / 10.0)
                              : std::pow(10.0, (tx_power_dBm[tx_power_dBm.n_elem == 1 ? 0 : pl.tx[c]] - noise_dBm) / 10.0);
        return pl;
    }

    // Amplitude factor of each channel at one snapshot: sqrt(rho) of its Tx node and, with a fixed SNR, 1 / sqrt(beta)
    // of its Rx node, beta the mean power of the serving channel (per slice: the sum of |h|^2 over n_sum values)
    arma::vec qd_cap_amplitudes(const qd_cap_plan &pl, const arma::vec &power_sum, const arma::vec &n_sum)
    {
        arma::vec amp(pl.tx.n_elem);
        for (arma::uword c = 0; c < amp.n_elem; ++c)
        {
            double a = std::sqrt(pl.rho[c]);
            if (pl.fixed)
            {
                const double beta = power_sum[pl.slice[c]] / n_sum[pl.slice[c]];
                a = (beta == 0.0) ? 0.0 : (std::isfinite(beta) ? a / std::sqrt(beta) : qd_cap_nan);
            }
            amp[c] = a;
        }
        return amp;
    }

    // Rates of all slices at the carriers k = 0 ... n_k - 1 of a block, written to rate(k_out + k, i_snap, slice).
    // h[c] points to the frequency response of channel c at the first carrier of the block, [n_rx, n_tx] per carrier.
    template <typename dtype>
    void qd_cap_block(const qd_cap_plan &pl, const std::vector<const std::complex<dtype> *> &h, arma::uword n_k,
                      const arma::vec &amp, arma::cube &rate, arma::uword k_out, arma::uword i_snap)
    {
        // Matrix [n_rx, n_tx] of channel c at carrier k, scaled by its amplitude
        auto get = [&](arma::uword c, arma::uword k)
        {
            const arma::uword n_r = pl.n_rx[c], n_t = pl.n_tx[c];
            const std::complex<dtype> *p = h[c] + k * n_r * n_t;
            arma::cx_mat H(n_r, n_t, arma::fill::none);
            for (arma::uword i = 0; i < n_r * n_t; ++i)
                H[i] = amp[c] * qd_cxd((double)p[i].real(), (double)p[i].imag());
            return H;
        };

        // Rate of one group at one carrier; each served Rx node alone (single-link modes)
        auto run = [&](arma::uword g, arma::uword k)
        {
            for (const arma::uword s : pl.groups[g])
            {
                const arma::uword c = pl.serving[s];
                if (amp[c] == 0.0) // Tx node off, rho = 0 or a zero serving channel with a fixed SNR
                {
                    rate(k_out + k, i_snap, s) = 0.0;
                    continue;
                }

                // Covariance of the noise and the interference: R = I + sum G G^H / n_t (isotropic interferers)
                arma::cx_mat R;
                for (const arma::uword c_i : pl.interferers[s])
                {
                    if (amp[c_i] == 0.0) // Tx node off
                        continue;
                    const arma::cx_mat G = get(c_i, k);
                    if (R.is_empty())
                        R.eye(G.n_rows, G.n_rows);
                    R += G * G.t() / double(G.n_cols);
                }
                arma::cx_mat H = get(c, k);
                rate(k_out + k, i_snap, s) = qd_cap_single(H, R, pl.waterfill, pl.blind);
            }
        };

        // Parallel over carriers and groups. The size limit is an estimate from the operation count, not measured:
        // about 1e4 complex multiply-adds, i.e. some 20 us of serial work
        double ops = 0.0;
        for (arma::uword c = 0; c < pl.tx.n_elem; ++c)
            ops += double(pl.n_rx[c] * pl.n_tx[c] * (pl.n_rx[c] + pl.n_tx[c]));
        ops *= double(n_k);
        const long long n_task = (long long)(n_k * pl.groups.size());
        bool error = false;
        std::string msg;
#pragma omp parallel for schedule(dynamic) if (ops > 1.0e4 && n_task > 1)
        for (long long t = 0; t < n_task; ++t)
        {
            OMP_SAFE_CALL(error, msg, run((arma::uword)t / n_k, (arma::uword)t % n_k));
        }
        if (error)
            throw std::runtime_error(msg);
    }
} // namespace

/*!SECTION
Channel data and processing
SECTION!*/

/*!MD
# calc_capacity
Calculate the capacity or rate of each served Rx node of a downlink per carrier and snapshot

- For each Rx node (a UT) that a Tx node serves, the function computes how many bit/s/Hz the MIMO downlink can carry at
  each carrier and snapshot, in the chosen mode. The inputs are downlink channels with their index, as the
  channel functions return them, or frequency responses, e.g. measured ones. The index names the serving Tx node of
  each Rx node; the channels of the other Tx nodes to that Rx node at the same frequency are interference. The mean
  over the carriers and snapshots is the ergodic capacity, a percentile of it an outage capacity.

## Declarations:
```
arma::Cube<dtype> quadriga_lib::calc_capacity(
    const std::vector<channel<dtype>> &chan,
    const double_list &pilot_grid,
    double bandwidth,
    const flag_list &flags = {},
    const arma::umat &chan_ind = {},
    const double_list &snr_dB = {},
    const double_list &tx_power_dBm = {},
    double noise_figure_dB = 9.0);

arma::Cube<dtype> quadriga_lib::calc_capacity(
    const std::vector<std::vector<arma::Cube<std::complex<dtype>>>> &hmat,
    double bandwidth,
    const flag_list &flags = {},
    const arma::umat &chan_ind = {},
    const double_list &snr_dB = {},
    const double_list &tx_power_dBm = {},
    double noise_figure_dB = 9.0);
```

## Inputs:
- **`chan`** — Downlink channels (Rx = UT, as all channel functions return them without `"uplink"`); `[n_channel]`;
  the channels of one Tx node have the same number of Tx antennas, those of one Rx node the same number of Rx
  antennas, all the same number of snapshots
- **`hmat`** — Frequency responses instead of `chan`, e.g. from [[freq_response]]; `[n_channel][n_snap]` cubes
  `[n_rx, n_tx, n_carrier]`, sizes as for `chan`, all with the same `n_carrier`
- **`pilot_grid`** — Carrier positions relative to the bandwidth, finite, 0 = center frequency, as in
  [[freq_response]]; `[n_carrier]`
- **`bandwidth`** — Bandwidth in Hz, finite and >= 0; with `tx_power_dBm` also the noise bandwidth, then positive;
  with `hmat`, unused for a fixed SNR
- **`flags`** *(optional)* — Options ([usage notes](cpp_api.html#sec-general-usage-notes)); default: none (equal
  power):
  - `"waterfill"`: water-filling over the eigenmodes of the channel
  - `"blind"`: the Tx node does not know the interference and water-fills as without it; the rate counts the
    interference as noise. No effect with equal power
  - `"steered"`: interfering Tx nodes transmit with the strategy of their own group in the multi-user modes; no effect
    with equal power and `"waterfill"`
- **`chan_ind`** *(optional)* — Index of each channel, 0-based, `[5, n_channel]`, as [[get_channels_tr38901]],
  [[get_channels_from_rays]] and [[get_channels_layout]] return it: Tx node, Rx node, frequency, link (unused), serving
  Tx node of the Rx node. The serving Tx node of an Rx node needs a channel to it at each of its frequencies. Omitted:
  one Tx node serves all channels, each channel to an Rx node of its own, without interference
- **`snr_dB`** *(optional)* — Fixed SNR per Rx antenna in dB, one value, not NaN or +Inf; -Inf gives the rate 0;
  omitted: 10 dB, unless `tx_power_dBm` is given
- **`tx_power_dBm`** *(optional)* — Total Tx power in dBm for the actual SNR, one value for all Tx nodes or one per Tx
  node (at least the largest Tx node in `chan_ind` + 1 values), not NaN or +Inf; -Inf switches a node off; omitted:
  fixed SNR
- **`noise_figure_dB`** *(optional)* — Noise figure of all Rx in dB, finite; used with `tx_power_dBm`

## Returns:
- Rate in bit/s/Hz, `[n_carrier, n_snap, n_serving]`: one slice per serving channel (the columns of `chan_ind` with
  the Tx node equal to the serving Tx node), in the order of the channels

## Notes:
- **SNR:** $\rho$ is the total Tx power over the noise power per Rx antenna.
  - Fixed SNR: $\rho = 10^{S/10}$ with $S$ = `snr_dB` for all Tx nodes. All channels of an Rx node at one frequency
    are divided by $\sqrt{\beta}$, with $\beta$ the mean $\lvert h \rvert^2$ of its serving channel over its antenna
    pairs and carriers, per snapshot, so that only the spatial structure counts; $\beta = 0$ gives the rate 0
  - Actual SNR: $\rho_b = 10^{(P_b - N)/10}$ for Tx node $b$ with the power $P_b$ in dBm and the noise
    $N = -174 + 10 \log_{10} B + \mathrm{NF}$ in dBm, $B$ the bandwidth. The channels keep their link gain, so
    channels generated with `"nolinkgain"` give wrong rates here
- **Interference:** the other Tx nodes $b'$ transmit with equal power on their $n_{t,b'}$ antennas. With their
  channels $G_{b'}$ to the Rx node, the noise and the interference have the covariance

  $$R = I + \sum_{b'} \frac{\rho_{b'}}{n_{t,b'}} G_{b'} G_{b'}^H$$

- **Equal power** (no mode flag), for the serving channel $H$ with $n_t$ Tx antennas and the SNR $\rho$ of the
  serving Tx node:

  $$C = \log_2 \operatorname{det} \left( I + \frac{\rho}{n_t} R^{-1} H H^H \right)$$

- **Water-filling:** $C = \sum_i \log_2 (1 + p_i \lambda_i)$ over the eigenvalues $\lambda_i$ of $H^H R^{-1} H$, with
  the stream powers $p_i = \max(\mu - 1/\lambda_i, 0)$ and $\sum_i p_i = \rho$. With `"blind"`, the powers and the
  eigenvectors $V$ come from $H^H H$, and the rate is

  $$C = \log_2 \operatorname{det}(I + R^{-1} H Q H^H), \quad Q = V \mathrm{diag}(p) V^H$$

- **Non-finite values** in the channels are not checked: NaN or Inf give NaN in the slices of their Rx node and
  frequency
- **Precision:** computed in double precision; [[freq_response]] computes the frequency responses of `chan` in single
  precision

## See also:
- [[freq_response]] (frequency response)
- [[calc_eigenvalues]] (eigenvalues of the channel covariance)
- [[get_channels_tr38901]] (channels of the TR 38.901 scenarios with their index)
MD!*/

template <typename dtype>
arma::Cube<dtype> quadriga_lib::calc_capacity(const std::vector<channel<dtype>> &chan,
                                              const double_list &pilot_grid_in,
                                              double bandwidth,
                                              const flag_list &flags,
                                              const arma::umat &chan_ind,
                                              const double_list &snr_dB,
                                              const double_list &tx_power_dBm,
                                              double noise_figure_dB)
{
    if (chan.empty())
        throw std::invalid_argument("Input 'chan' cannot be empty.");
    const arma::uword n_channel = (arma::uword)chan.size(), n_snap = (arma::uword)chan[0].coeff.size();
    arma::uvec n_rx(n_channel), n_tx(n_channel);
    for (arma::uword c = 0; c < n_channel; ++c)
    {
        const auto &coeff = chan[c].coeff;
        const std::string entry = "Entry " + std::to_string(c) + ": ";
        if (coeff.empty())
            throw std::invalid_argument(entry + "The channel has no snapshots.");
        if (coeff.size() != n_snap)
            throw std::invalid_argument(entry + "The channel has another number of snapshots than the first one.");
        if (chan[c].delay.size() != n_snap)
            throw std::invalid_argument(entry + "The channel must have one delay cube per snapshot.");
        n_rx[c] = coeff[0].n_rows, n_tx[c] = coeff[0].n_cols;
        for (const auto &x : coeff)
            if (x.n_rows != n_rx[c] || x.n_cols != n_tx[c])
                throw std::invalid_argument(entry + "The snapshots of the channel have different sizes.");
    }
    const arma::vec &pilot_grid = pilot_grid_in.vec();
    if (pilot_grid.is_empty())
        throw std::invalid_argument("Input 'pilot_grid' must have at least one element.");
    if (!pilot_grid.is_finite())
        throw std::invalid_argument("Input 'pilot_grid' must contain finite values only.");
    if (!(bandwidth >= 0.0) || !std::isfinite(bandwidth))
        throw std::invalid_argument("Input 'bandwidth' must be finite and non-negative.");
    const qd_cap_plan pl = qd_cap_make_plan(n_rx, n_tx, bandwidth, flags, chan_ind, snr_dB, tx_power_dBm, noise_figure_dB);
    const arma::uword n_slice = pl.serving.n_elem, n_carrier = pilot_grid.n_elem;

    // Carrier blocks: at most 4096 carriers (all OFDM grids of 5G NR in one block) and at most about 256 MiB for the
    // frequency responses of all channels
    const double bytes = std::max(1.0, double(arma::accu(n_rx % n_tx))) * double(sizeof(std::complex<dtype>));
    const arma::uword n_max = std::min(arma::uword(4096), arma::uword(268435456.0 / bytes));
    const arma::uword n_blk = std::max(arma::uword(1), std::min(n_carrier, n_max));
    const arma::uword n_block = (n_carrier + n_blk - 1) / n_blk;

    // Frequency responses of the channels 'list' at the carriers of block b, in parallel over the channels if the work is
    // large (estimated, not measured: about 1e5 multiply-adds over all paths, antenna pairs and carriers)
    std::vector<arma::Cube<std::complex<dtype>>> buf(n_channel);
    std::vector<const std::complex<dtype> *> h(n_channel, nullptr);
    arma::uvec all = arma::regspace<arma::uvec>(0, n_channel - 1);
    auto fill = [&](arma::uword i_snap, arma::uword b, const arma::uvec &list)
    {
        const arma::uword k0 = b * n_blk, n_k = std::min(n_blk, n_carrier - k0);
        const arma::vec grid = pilot_grid.subvec(k0, k0 + n_k - 1);
        double work = 0.0;
        for (const arma::uword c : list)
            work += double(n_rx[c] * n_tx[c] * chan[c].coeff[i_snap].n_slices * n_k);
        qd_batch_loop(list.n_elem, work > 1.0e5 && list.n_elem > 1, "Entry", [&](size_t i)
                      {
                          const arma::uword c = list[i];
                          quadriga_lib::freq_response(chan[c].coeff[i_snap], chan[c].delay[i_snap], grid, bandwidth, buf[c]);
                          h[c] = buf[c].memptr(); }, &list);
        return n_k;
    };
    // Sum of |h|^2 of the serving channels over the first n_k carriers of the buffers
    arma::vec power_sum(n_slice), n_sum(n_slice);
    for (arma::uword s = 0; s < n_slice; ++s)
        n_sum[s] = double(n_rx[pl.serving[s]] * n_tx[pl.serving[s]] * n_carrier);
    auto add_power = [&](arma::uword n_k)
    {
        for (arma::uword s = 0; s < n_slice; ++s)
        {
            const std::complex<dtype> *p = h[pl.serving[s]];
            for (arma::uword i = 0; i < n_rx[pl.serving[s]] * n_tx[pl.serving[s]] * n_k; ++i)
                power_sum[s] += std::norm(std::complex<double>((double)p[i].real(), (double)p[i].imag()));
        }
    };

    arma::cube rate(n_carrier, n_snap, n_slice, arma::fill::zeros);
    for (arma::uword i_snap = 0; i_snap < n_snap; ++i_snap)
    {
        // A fixed SNR needs the power of the serving channels over all carriers first
        power_sum.zeros();
        if (pl.fixed && n_block > 1)
            for (arma::uword b = 0; b < n_block; ++b)
                add_power(fill(i_snap, b, pl.serving));
        arma::vec amp;
        for (arma::uword b = 0; b < n_block; ++b)
        {
            const arma::uword n_k = fill(i_snap, b, all);
            if (pl.fixed && n_block == 1)
                add_power(n_k);
            if (b == 0)
                amp = qd_cap_amplitudes(pl, power_sum, n_sum);
            qd_cap_block(pl, h, n_k, amp, rate, b * n_blk, i_snap);
        }
    }
    return arma::conv_to<arma::Cube<dtype>>::from(rate);
}

template <typename dtype>
arma::Cube<dtype> quadriga_lib::calc_capacity(const std::vector<std::vector<arma::Cube<std::complex<dtype>>>> &hmat,
                                              double bandwidth,
                                              const flag_list &flags,
                                              const arma::umat &chan_ind,
                                              const double_list &snr_dB,
                                              const double_list &tx_power_dBm,
                                              double noise_figure_dB)
{
    if (hmat.empty())
        throw std::invalid_argument("Input 'hmat' cannot be empty.");
    const arma::uword n_channel = (arma::uword)hmat.size(), n_snap = (arma::uword)hmat[0].size();
    const arma::uword n_carrier = n_snap == 0 ? 0 : hmat[0][0].n_slices;
    arma::uvec n_rx(n_channel), n_tx(n_channel);
    for (arma::uword c = 0; c < n_channel; ++c)
    {
        const std::string entry = "Entry " + std::to_string(c) + ": ";
        if (hmat[c].empty())
            throw std::invalid_argument(entry + "The channel has no snapshots.");
        if (hmat[c].size() != n_snap)
            throw std::invalid_argument(entry + "The channel has another number of snapshots than the first one.");
        n_rx[c] = hmat[c][0].n_rows, n_tx[c] = hmat[c][0].n_cols;
        for (const auto &x : hmat[c])
            if (arma::size(x) != arma::size(hmat[c][0]))
                throw std::invalid_argument(entry + "The snapshots of the channel have different sizes.");
        if (hmat[c][0].n_slices != n_carrier)
            throw std::invalid_argument(entry + "The frequency responses have another number of carriers than those of the first channel.");
    }
    const qd_cap_plan pl = qd_cap_make_plan(n_rx, n_tx, bandwidth, flags, chan_ind, snr_dB, tx_power_dBm, noise_figure_dB);
    const arma::uword n_slice = pl.serving.n_elem;

    arma::cube rate(n_carrier, n_snap, n_slice, arma::fill::zeros);
    std::vector<const std::complex<dtype> *> h(n_channel);
    arma::vec power_sum(n_slice), n_sum(n_slice);
    for (arma::uword i_snap = 0; i_snap < n_snap; ++i_snap)
    {
        for (arma::uword c = 0; c < n_channel; ++c)
            h[c] = hmat[c][i_snap].memptr();
        for (arma::uword s = 0; s < n_slice; ++s)
        {
            const arma::Cube<std::complex<dtype>> &x = hmat[pl.serving[s]][i_snap];
            double sum = 0.0;
            for (const auto &v : x)
                sum += std::norm(std::complex<double>((double)v.real(), (double)v.imag()));
            power_sum[s] = sum, n_sum[s] = double(x.n_elem);
        }
        qd_cap_block(pl, h, n_carrier, qd_cap_amplitudes(pl, power_sum, n_sum), rate, 0, i_snap);
    }
    return arma::conv_to<arma::Cube<dtype>>::from(rate);
}

template arma::Cube<float> quadriga_lib::calc_capacity(const std::vector<channel<float>> &chan, const double_list &pilot_grid,
                                                       double bandwidth, const flag_list &flags, const arma::umat &chan_ind,
                                                       const double_list &snr_dB, const double_list &tx_power_dBm,
                                                       double noise_figure_dB);

template arma::Cube<double> quadriga_lib::calc_capacity(const std::vector<channel<double>> &chan, const double_list &pilot_grid,
                                                        double bandwidth, const flag_list &flags, const arma::umat &chan_ind,
                                                        const double_list &snr_dB, const double_list &tx_power_dBm,
                                                        double noise_figure_dB);

template arma::Cube<float> quadriga_lib::calc_capacity(const std::vector<std::vector<arma::Cube<std::complex<float>>>> &hmat,
                                                       double bandwidth, const flag_list &flags, const arma::umat &chan_ind,
                                                       const double_list &snr_dB, const double_list &tx_power_dBm,
                                                       double noise_figure_dB);

template arma::Cube<double> quadriga_lib::calc_capacity(const std::vector<std::vector<arma::Cube<std::complex<double>>>> &hmat,
                                                        double bandwidth, const flag_list &flags, const arma::umat &chan_ind,
                                                        const double_list &snr_dB, const double_list &tx_power_dBm,
                                                        double noise_figure_dB);
