// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex_types.hpp"

/*!SECTION
Channel data and processing
SECTION!*/

/*!MD
# CALC_CAPACITY
Calculate the capacity or rate of each served Rx node of a downlink per carrier and snapshot

- For each Rx node (a UT) that a Tx node serves, the function computes how many bit/s/Hz the MIMO downlink can carry
  at each carrier and snapshot.
- It takes downlink channels with their index, as the channel functions return them, or frequency responses, e.g.
  measured ones.
- The index names the serving Tx node of each Rx node. The channels of the other Tx nodes to that Rx node at the same
  frequency are interference.
- The single-link modes (equal power, water-filling) give each Rx node the capacity of its own link. The multi-user
  modes (DPC, linear precoders) serve the Rx nodes of one Tx node at one frequency together, as a group.
- The mean over the carriers and snapshots is the ergodic capacity; a percentile is an outage capacity.

## Usage:
```
rate = quadriga_lib.calc_capacity( chan, pilot_grid, bandwidth, flags, chan_ind, snr_dB, ...
    tx_power_dBm, noise_figure_dB );

rate = quadriga_lib.calc_capacity( hmat, bandwidth, flags, chan_ind, snr_dB, tx_power_dBm, ...
    noise_figure_dB );
```

## Inputs:
- **`chan`** — Downlink channels (Rx = UT), as all channel functions return them without `'uplink'`, a struct array of
  `n_channel` channels (fields in [[channel]]); the channels of one Tx node have the same number of Tx antennas, those
  of one Rx node the same number of Rx antennas, all the same number of snapshots. Uplink channels give wrong rates;
  reverse them with [[channel_reverse]] first
- **`hmat`** — Frequency responses instead of `chan`, e.g. from [[freq_response]]: a cell array of `n_channel` complex
  arrays `[n_rx, n_tx, n_carrier, n_snap]` or one such array; sizes as for `chan`, all with the same `n_carrier`. The
  form is chosen by the class of the first input
- **`pilot_grid`** — With `chan`: Subcarrier positions relative to the bandwidth, finite: 0 = carrier, 1 = carrier +
  `bandwidth`, as in [[freq_response]]; `[n_carrier]`
- **`bandwidth`** — Bandwidth in [Hz]: the span of `pilot_grid` (as in [[freq_response]]) and, with `tx_power_dBm`,
  the noise bandwidth, which must then be > 0. In the `hmat` form, only the noise bandwidth, so it is used only with
  `tx_power_dBm` and may be `[]` otherwise
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); at most one mode flag; default: none (equal power):
  - `'waterfill'`: water-filling over the eigenmodes of the channel
  - `'dpc'`: dirty-paper coding (DPC), the sum capacity of each group of Rx nodes, shared by them
  - `'mrt'`: linear precoding of each group by maximum ratio transmission; each Rx node gets the rate of its own
    streams
  - `'zf'`: linear precoding of each group by zero forcing; NaN where the group cannot be zero-forced (Notes)
  - `'rzf'`: linear precoding of each group by regularized zero forcing
  - `'blind'`: the Tx node does not know the interference and water-fills or runs DPC as without it; the rate counts
    the interference as noise. No effect with equal power and the linear precoders
  - `'steered'`: in the multi-user modes, interfering Tx nodes transmit with the covariance of their own group (DPC
    computed without interference, or the precoder) instead of equal power on all antennas; no effect in the other
    modes
  - `'normalize'`: fixed SNR per snapshot (Notes), so that only the spatial structure counts, e.g. to compare
    antenna setups (Wallace et al. 2003); not with `tx_power_dBm`
- **`chan_ind`** — Index of each channel, 1-based, `[5, n_channel]`, as [[get_channels_tr38901]],
  [[get_channels_from_rays]] and [[get_channels_layout]] return it: Tx node, Rx node, frequency, link (unused),
  serving Tx node of the Rx node. The serving Tx node of an Rx node needs a channel to it at each of its frequencies.
  Default: one Tx node serves all channels, each channel to an Rx node of its own, without interference; in the
  multi-user modes they form one group
- **`snr_dB`** — Fixed SNR per Rx antenna in dB, one value, not NaN or +Inf, on the channels as given (Notes);
  -Inf gives the rate 0; default: 10 dB, unless `tx_power_dBm` is given
- **`tx_power_dBm`** — Total Tx power in dBm for the actual SNR, one value for all Tx nodes or one per Tx node (at
  least as many values as the largest Tx node in `chan_ind`), not NaN or +Inf; the value -Inf switches a node off;
  default: fixed SNR
- **`noise_figure_dB`** — Noise figure of all Rx in dB, finite; used with `tx_power_dBm`; default: 9

## Output:
- **`rate`** — Rate in bit/s/Hz, `[n_carrier, n_snap, n_serving]`: one slice per serving channel (the columns of
  `chan_ind` with the Tx node equal to the serving Tx node), in the order of the channels; in the multi-user modes the
  rate of the Rx node in its group; with `'dpc'`, without `'blind'`, its share of the group's sum capacity, 0 for an
  Rx node that gets no power at the optimum, often a weak one; MATLAB drops trailing dimensions of 1

## Notes:
- **SNR:** $\rho$ is the total Tx power over the noise power per Rx antenna.
  - Fixed SNR: $\rho = 10^{\mathrm{SNR}/10}$ with $\mathrm{SNR}$ = `snr_dB` for all Tx nodes, on the channels as
    given; it is the SNR per Rx antenna for channels with $\mathrm{E}\{\lvert h \rvert^2\} = 1$, e.g. TDL channels or
    normalized matrices; the antenna gains of CDL and `'nolinkgain'` channels add to it. Channels with link gain give
    rates near 0 here; use `tx_power_dBm` or `'normalize'` for them
  - With `'normalize'`, all channels of an Rx node at one frequency are divided by $\sqrt{\beta}$, with $\beta$ the
    mean $\lvert h \rvert^2$ of its serving channel over its antenna pairs and carriers, per snapshot; $\beta = 0$
    gives the rate 0
  - Actual SNR: $\rho_b = 10^{(P_b - N)/10}$ for Tx node $b$ with the power $P_b$ in dBm and the noise
    $N = -174 + 10 \log_{10} B + \mathrm{NF}$ in dBm, $B$ the bandwidth. The channels keep their link gain, so
    channels generated with `'nolinkgain'` give wrong rates here
- **Interference:** the other Tx nodes $b'$ transmit with equal power on their $n_{t,b'}$ antennas. With their
  channels $G_{b'}$ to Rx node $u$, the noise and the interference there have the covariance

  $$R_u = I + \sum_{b'} \frac{\rho_{b'}}{n_{t,b'}} G_{b'} G_{b'}^H$$

  - With `'steered'`, a Tx node $b'$ that serves Rx nodes at that frequency contributes $G_{b'} P_{b'} G_{b'}^H$
    instead, with the covariance $P_{b'}$ of its group's signal: the sum of the BC covariances $P_u$ of its users
    (DPC, computed without the interference) or $\frac{\rho_{b'}}{S_{b'}} W_{b'} W_{b'}^H$ (linear precoders); with
    equal power where all its Rx nodes have zero channels or its ZF cannot zero-force

- **Equal power** (no mode flag), for the serving channel $H$ with $n_t$ Tx antennas and the SNR $\rho$ of the serving
  Tx node:

  $$C = \log_2 \operatorname{det} \left( I + \frac{\rho}{n_t} R_u^{-1} H H^H \right)$$

- **Water-filling:** $C = \sum_i \log_2 (1 + p_i \lambda_i)$ over the eigenvalues $\lambda_i$ of $H^H R_u^{-1} H$,
  with the stream powers $p_i = \max(\mu - 1/\lambda_i, 0)$ and $\sum_i p_i = \rho$. With `'blind'`, the powers and
  the eigenvectors $V$ come from $H^H H$, and the rate is

  $$C = \log_2 \operatorname{det}(I + R_u^{-1} H Q H^H), \quad Q = V \mathrm{diag}(p) V^H$$

- **DPC:** the users $u = 1 \ldots K$ of a group, numbered in the order of their channels.
  - Sum capacity of the dual uplink (Vishwanath et al. 2003) on the whitened channels $\tilde H_u = L_u^{-1} H_u$,
    $R_u = L_u L_u^H$, over positive semidefinite $Q_u$ with $\sum_u \operatorname{tr} Q_u = \rho$:

    $$C = \max \log_2 \operatorname{det} \left( I + \sum_u \tilde H_u^H Q_u \tilde H_u \right)$$

  - Shares: user $u$ gets its rate when the first user is encoded first; the shares add up to $C$:

    $$C_u = \log_2 \operatorname{det} \left( I + \sum_{l \le u} \tilde H_l^H Q_l \tilde H_l \right) -
    \log_2 \operatorname{det} \left( I + \sum_{l < u} \tilde H_l^H Q_l \tilde H_l \right)$$

  - Iteration: sum-power iterative water-filling (Jindal et al. 2005) until the duality gap, a bound on how far $C$ is
    below the maximum, is at most $10^{-5} C + 10^{-9}$, or 300 iterations, after which the gap can be larger. The gap
    bounds $C$ only: the shares and, with `'blind'` or `'steered'`, the rates can deviate more, most at high SNR and
    in groups with nearly parallel channels
  - With `'blind'`, the iteration runs on $H_u$; the Tx node sends the BC covariances $P_u$ that give these shares
    without interference, and user $u$ gets

    $$C_u = \log_2 \operatorname{det} \left( I + \left( R_u + \sum_{l > u} H_u P_l H_u^H \right)^{-1}
    H_u P_u H_u^H \right)$$

- **Linear precoders:** the $S = \sum_u n_{r,u}$ Rx antennas of a group are its streams. With the channels $H_u$ of
  its users stacked to $H$ `[S, n_t]` and the SNR $\rho$ of its Tx node, the precoders are

  $$W_\mathrm{MRT} = H^H, \quad W_\mathrm{ZF} = H^H \left( H H^H \right)^{-1}, \quad
  W_\mathrm{RZF} = H^H \left( H H^H + \frac{S}{\rho} I \right)^{-1}$$

  - Each column of $W$ is scaled to unit norm and gets the power $\rho/S$ (with MRT and RZF, a zero column from an Rx
    antenna with a zero channel gets none). User $u$ decodes its streams $W_u$ jointly, with the streams $W_{\bar u}$
    of the other users as interference:

    $$C_u = \log_2 \operatorname{det} \left( I + \frac{\rho}{S} \left( R_u + \frac{\rho}{S} H_u W_{\bar u}
    W_{\bar u}^H H_u^H \right)^{-1} H_u W_u W_u^H H_u^H \right)$$

  - ZF needs $S \le n_t$ and linearly independent rows of $H$ (with the rows scaled to unit norm, the smallest
    eigenvalue of $H H^H$ above $10^{-12} S$); otherwise the slices of the group are NaN at that carrier, also where
    an Rx antenna has a zero channel. RZF is NaN where nearly parallel channels at an SNR above about 90 dB, with the
    array gain, make the matrix it inverts too ill-conditioned
  - RZF also suppresses the interference between the streams of one Rx node, which decodes them jointly anyway; with
    several Rx antennas per node, MRT can therefore give more at a low SNR
  - An Rx node whose serving channel is zero at a carrier is left out there and gets the rate 0

- **Non-finite values** in the channels are not checked; they give NaN in every rate that depends on them: in the
  multi-user modes usually in all slices of the group, with `'steered'` also in those of the Rx nodes that its Tx node
  interferes
- **Precision:** computed in double precision; the frequency responses of `chan` in single precision
  ([[freq_response]])

## See also:
- [[freq_response]] (frequency response)
- [[calc_eigenvalues]] (eigenvalues of the channel covariance)
- [[get_channels_tr38901]] (channels of the TR 38.901 scenarios with their index)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    // The form follows the first input: a struct array are channels, a cell array or a numeric array frequency responses
    const bool is_chan = nrhs > 0 && mxIsStruct(prhs[0]);
    if (nrhs > 0 && mxIsCell(prhs[0]) && !mxIsEmpty(prhs[0]) && mxGetCell(prhs[0], 0) != nullptr &&
        mxIsStruct(mxGetCell(prhs[0], 0)))
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Input 'chan' must be a struct array, not a cell array.");
    if (nrhs < (is_chan ? 3 : 1) || nrhs > (is_chan ? 8 : 7))
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 1)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const int o = is_chan ? 1 : 0; // Offset of the optional inputs: pilot_grid comes only with channels
    auto arg = [&](int i) -> const mxArray * { return (nrhs > i + o) ? prhs[i + o] : nullptr; };
    const double bandwidth = (arg(1) == nullptr) ? NAN : qd_mex_get_scalar<double>(arg(1), "bandwidth", NAN);
    const quadriga_lib::flag_list flags = qd_mex_get_flags(arg(2), {}, "flags");
    arma::umat chan_ind;
    if (arg(3) != nullptr && !mxIsEmpty(arg(3)))
    {
        const arma::uvec ind = qd_mex_get_index_Col<arma::uword>(arg(3), "chan_ind"); // 1-based -> 0-based
        chan_ind = arma::reshape(arma::umat(ind), mxGetM(arg(3)), ind.n_elem / mxGetM(arg(3)));
    }
    const arma::vec snr_dB = (arg(4) == nullptr) ? arma::vec() : qd_mex_get_Col<double>(arg(4), true, "snr_dB");
    const arma::vec tx_power_dBm = (arg(5) == nullptr) ? arma::vec() : qd_mex_get_Col<double>(arg(5), true, "tx_power_dBm");
    const double noise_figure_dB = (arg(6) == nullptr) ? 9.0 : qd_mex_get_scalar<double>(arg(6), "noise_figure_dB", 9.0);

    arma::cube rate;
    if (is_chan)
    {
        const std::vector<quadriga_lib::channel<double>> chan = qd_mex_struct2channel(prhs[0], false, false, "chan");
        const arma::vec pilot_grid = qd_mex_get_Col<double>(prhs[1], true, "pilot_grid");
        CALL_QD(rate = quadriga_lib::calc_capacity(chan, pilot_grid, bandwidth, flags, chan_ind, snr_dB, tx_power_dBm, noise_figure_dB));
    }
    else
    {
        std::vector<std::vector<arma::cx_cube>> hmat;
        if (mxIsCell(prhs[0]))
        {
            hmat.resize(mxGetNumberOfElements(prhs[0]));
            for (size_t c = 0; c < hmat.size(); ++c)
            {
                const mxArray *cell = mxGetCell(prhs[0], c);
                if (cell == nullptr)
                    mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Input 'hmat' must not have empty cells.");
                qd_mex_get_complex_CubeVec<double>(cell, "hmat", hmat[c]);
            }
        }
        else
        {
            hmat.resize(1);
            qd_mex_get_complex_CubeVec<double>(prhs[0], "hmat", hmat[0]);
        }
        CALL_QD(rate = quadriga_lib::calc_capacity(hmat, bandwidth, flags, chan_ind, snr_dB, tx_power_dBm, noise_figure_dB));
    }
    plhs[0] = qd_mex_copy2matlab(&rate);
}
