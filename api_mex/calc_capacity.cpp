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
Calculate the capacity or rate of each served UT in the downlink or uplink per carrier and snapshot

- Achievable spectral efficiency in bit/s/Hz of each served link of a multi-cell MIMO system, per carrier and
  snapshot, in the downlink (broadcast channel) or the uplink (multiple-access channel).
- Single-user schemes evaluate each link alone, with equal power on the transmit antennas or water-filling over the
  eigenmodes of the channel (Telatar 1999).
- Multi-user schemes serve the users of a cell jointly: in the downlink by dirty-paper coding (the sum capacity) or by
  linear precoding (MRT, ZF, RZF), in the uplink by linear receivers (MRC, ZF, MMSE), MMSE with successive
  interference cancellation, or at the sum capacity of the multiple-access channel.
- Co-channel interference from the other cells is treated as Gaussian noise; the transmitters and receivers can take
  its spatial structure into account.
- The mean over the carriers and snapshots is the ergodic capacity; a percentile is an outage capacity.

## Usage:
```
[ rate, power ] = quadriga_lib.calc_capacity( chan, pilot_grid, bandwidth, flags, chan_ind, snr_dB, ...
    tx_power_dBm, noise_figure_dB );

[ rate, power ] = quadriga_lib.calc_capacity( hmat, bandwidth, flags, chan_ind, snr_dB, tx_power_dBm, ...
    noise_figure_dB );
```

## Inputs:
- **`chan`** — Channels, a struct array of `n_channel` channels (fields in [[channel]]): downlink channels (Rx = UT)
  as all channel functions return them or, with `'uplink'`, uplink channels (Rx = BS) as they return them with
  `'uplink'`; with `'reverse'`, those of the other direction. The channels of one BS have the same number of BS
  antennas, those of one UT the same number of UT antennas, all the same number of snapshots
- **`hmat`** — Frequency responses instead of `chan`, e.g. from [[freq_response]]: a cell array of `n_channel` complex
  arrays `[n_rx, n_tx, n_carrier, n_snap]` or one such array; sizes as for `chan`, all with the same `n_carrier`. The
  form is chosen by the class of the first input
- **`pilot_grid`** — With `chan`: Subcarrier positions relative to the bandwidth, finite: 0 = carrier, 1 = carrier +
  `bandwidth`, as in [[freq_response]]; `[n_carrier]`
- **`bandwidth`** — Bandwidth in [Hz]: the span of `pilot_grid` (as in [[freq_response]]) and, with `tx_power_dBm`,
  the noise bandwidth, which must then be > 0. In the `hmat` form, only the noise bandwidth, so it is used only with
  `tx_power_dBm` and may be `[]` otherwise
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)), in any combination, except that at most one precoder or
  receiver (`'dpc'` to `'mac'` below) can be given; default: the downlink, each UT served alone with equal power on
  the BS antennas:
  - `'uplink'`: the uplink, the UTs transmit to their BS (Notes); without other flags, each UT alone with equal
    power on its antennas. Not with the downlink-only schemes `'dpc'`, `'mrt'` and `'rzf'`
  - `'reverse'`: transposes each channel before use (reciprocity), so that downlink channels give the uplink and
    uplink channels the downlink; with all flags
  - `'normalize'`: fixed SNR per snapshot (Notes), so that only the spatial structure counts, e.g. to compare antenna
    setups (Wallace et al. 2003); with all flags, not with `tx_power_dBm`
  - `'waterfill'`: both directions; each UT alone, with water-filling over the eigenmodes of its channel or, with
    `'zf'` in the downlink, over the ZF streams; no effect with `'dpc'` and `'mac'`, not with the other precoders and
    receivers; `'blind'` applies, `'steered'` in the uplink and with `'zf'`
  - `'dpc'`: downlink only; dirty-paper coding (DPC), the sum capacity of each group, shared by its UTs; `'blind'` and
    `'steered'` apply
  - `'mrt'`, `'rzf'`: downlink only; linear precoding of each group by maximum ratio transmission or regularized zero
    forcing, each UT gets the rate of its own streams; `'steered'` applies
  - `'zf'`: both directions; zero-forcing precoder (downlink) or receiver (uplink) of each group; NaN where the group
    cannot be zero-forced (Notes); `'steered'` applies in the downlink
  - `'mrc'`, `'mmse'`: uplink only; linear receiver of each group by maximum ratio combining or minimum mean square
    error, equal power on the UT antennas
  - `'sic'`: uplink only; MMSE receiver with successive interference cancellation, equal power on the UT antennas
  - `'mac'`: uplink only; sum capacity of the multiple-access channel (MAC), SIC with the optimal UT covariances;
    `'blind'` and `'steered'` apply
  - `'sumpower'`: with `'mac'`; the UTs of a group share one power budget, the sum of their powers (Notes)
  - `'blind'`: the transmitters do not know the interference; they water-fill or run DPC as without it, and the rate
    counts the interference as noise. Effect with `'waterfill'`, `'dpc'` and `'mac'`, none with the other schemes
  - `'steered'`: interferers transmit with the covariance of their own scheme instead of equal power on all antennas
    (Notes). Effect with `'dpc'`, `'mrt'`, `'zf'` and `'rzf'` in the downlink and with `'waterfill'` and `'mac'` in
    the uplink, none with the others
- **`chan_ind`** — Index of each channel, 1-based, `[5, n_channel]`, as [[get_channels_tr38901]],
  [[get_channels_from_rays]] and [[get_channels_layout]] return it: Tx node, Rx node, frequency, link (unused),
  serving Tx node of the Rx node; the Tx node is the BS and the Rx node the UT, also with `'uplink'`. The serving Tx
  node of an Rx node needs a channel to it at each of its frequencies. Default: one Tx node serves all channels, each
  channel to an Rx node of its own, without interference; in the multi-user schemes they form one group
- **`snr_dB`** — Fixed SNR in dB, one value for all transmitters: the total Tx power over the noise power per Rx
  antenna, before the channel. The channel coefficients scale it, so it is the SNR at the receiver only for channels
  with unit mean power (Notes). Not NaN or +Inf; -Inf gives the rate 0; default: 10 dB, unless `tx_power_dBm` is given
- **`tx_power_dBm`** — Total Tx power in dBm for the actual SNR, of each BS or, with `'uplink'`, of each UT: one value
  for all, or one value per node, indexed by its number in `chan_ind` (row 1 for the BSs, row 2 for the UTs), so at
  least the largest number values; not NaN or +Inf; -Inf switches a node off; default: fixed SNR
- **`noise_figure_dB`** — Noise figure of all Rx in dB, one value, finite; used with `tx_power_dBm`; default: 9 dB
  (UT) or, with `'uplink'`, 5 dB (BS), the FR1 values of TR 38.901 Table 7.9.6.1-1

## Outputs:
- **`rate`** — Rate in bit/s/Hz, `[n_carrier, n_snap, n_serving]`: one slice per serving channel (the columns of
  `chan_ind` with the Tx node equal to the serving Tx node), in the order of the channels; in the multi-user schemes the
  rate of the Rx node in its group; with `'dpc'`, without `'blind'`, its share of the group's sum capacity, 0 for an
  Rx node that gets no power at the optimum, often a weak one; with `'sic'` and `'mac'`, its share of the sum rate of
  its group (Notes); MATLAB drops trailing dimensions of 1
- **`power`** — Tx power spent on each served UT, like `rate`: with `'dpc'` the trace of its BC covariance (another
  split than `'sumpower'` on the dual uplink; only the sums agree), with the linear precoders its streams, in the
  uplink its own; in the single-user schemes the full power of its Tx node; 0 for a UT with a zero channel, NaN where
  the rate is NaN. In W with `tx_power_dBm`, else over the noise power, in the unit of $\rho$ (Notes)

## Notes:
- **SNR:** $\rho$ is the total Tx power over the noise power per Rx antenna; the channel coefficients add the gain of
  the link.
  - Fixed SNR (`snr_dB`): $\rho = 10^{\mathrm{SNR}/10}$ for all transmitters, multiplied with the channel coefficients
    as they are. It is the SNR per Rx antenna for channels with $\mathrm{E}\{\lvert h \rvert^2\} = 1$, e.g. TDL
    channels or normalized matrices; the antenna gains of CDL and `'nolinkgain'` channels add to it. Channels with
    link gain give rates near 0 here; use `tx_power_dBm` or `'normalize'` for them
  - With `'normalize'`, all channels of a UT at one frequency are divided by $\sqrt{\beta}$, with $\beta$ the mean
    $\lvert h \rvert^2$ of its serving channel over its antenna pairs and carriers, per snapshot; $\beta = 0$ gives
    the rate 0. In the uplink, this is power control to a fixed SNR at the BS
  - Actual SNR (`tx_power_dBm`): $\rho_b = 10^{(P_b - N)/10}$ for the transmitter $b$ with the power $P_b$ in dBm and
    the noise $N = -174 + 10 \log_{10} B + \mathrm{NF}$ in dBm, $B$ the bandwidth. The channels keep their link gain,
    so channels generated with `'nolinkgain'` give wrong rates here
- **Downlink interference:** the other BSs $b'$ at the frequency of UT $u$ transmit with equal power on their
  $n_{t,b'}$ antennas. With their channels $\mathbf{G}_{b'}$ to UT $u$, the noise and the interference there have the
  covariance

  $$\mathbf{R}_u = \mathbf{I} + \sum_{b'} \frac{\rho_{b'}}{n_{t,b'}} \mathbf{G}_{b'} \mathbf{G}_{b'}^H$$

  - With `'steered'`, a BS $b'$ that serves UTs at that frequency contributes
    $\mathbf{G}_{b'} \mathbf{P}_{b'} \mathbf{G}_{b'}^H$ instead, with the covariance $\mathbf{P}_{b'}$ of its group's
    signal: the sum of the BC covariances $\mathbf{P}_u$ of its UTs (DPC, computed without the interference) or
    $\frac{\rho_{b'}}{S_{b'}} \mathbf{W}_{b'} \mathbf{W}_{b'}^H$ (linear precoders); with equal power where all its
    UTs have zero channels or its ZF cannot zero-force

- **Equal power** (no precoder, receiver or `'waterfill'`), for the serving channel $\mathbf{H}$ with $n_t$ Tx
  antennas and the SNR $\rho$ of its transmitter:

  $$C = \log_2 \operatorname{det} \left( \mathbf{I} + \frac{\rho}{n_t} \mathbf{R}_u^{-1} \mathbf{H} \mathbf{H}^H
  \right)$$

- **Water-filling:** $C = \sum_i \log_2 (1 + p_i \lambda_i)$ over the eigenvalues $\lambda_i$ of
  $\mathbf{H}^H \mathbf{R}_u^{-1} \mathbf{H}$, with the stream powers $p_i = \max(\mu - 1/\lambda_i, 0)$ and
  $\sum_i p_i = \rho$. With `'blind'`, the powers and the eigenvectors $\mathbf{V}$ come from
  $\mathbf{H}^H \mathbf{H}$, and the rate is

  $$C = \log_2 \operatorname{det} \left( \mathbf{I} + \mathbf{R}_u^{-1} \mathbf{H} \mathbf{Q} \mathbf{H}^H \right),
  \quad \mathbf{Q} = \mathbf{V} \mathrm{diag}(p_i) \mathbf{V}^H$$

- **DPC** (downlink): the UTs $u = 1 \ldots K$ of a group, numbered in the order of their channels.
  - Sum capacity of the dual uplink (Vishwanath et al. 2003) on the whitened channels
    $\tilde{\mathbf{H}}_u = \mathbf{L}_u^{-1} \mathbf{H}_u$, $\mathbf{R}_u = \mathbf{L}_u \mathbf{L}_u^H$, over
    positive semidefinite $\mathbf{Q}_u$ with $\sum_u \operatorname{tr} \mathbf{Q}_u = \rho$:

    $$C = \max \log_2 \operatorname{det} \left( \mathbf{I} + \sum_u \tilde{\mathbf{H}}_u^H \mathbf{Q}_u
    \tilde{\mathbf{H}}_u \right)$$

  - Shares: UT $u$ gets its rate when the first UT is encoded first; the shares add up to $C$:

    $$C_u = \log_2 \operatorname{det} \left( \mathbf{I} + \sum_{l \le u} \tilde{\mathbf{H}}_l^H \mathbf{Q}_l
    \tilde{\mathbf{H}}_l \right) -
    \log_2 \operatorname{det} \left( \mathbf{I} + \sum_{l < u} \tilde{\mathbf{H}}_l^H \mathbf{Q}_l
    \tilde{\mathbf{H}}_l \right)$$

  - Iteration: sum-power iterative water-filling (Jindal et al. 2005) until the duality gap, a bound on how far $C$ is
    below the maximum, is at most $10^{-5} C + 10^{-9}$, or 300 iterations, after which the gap can be larger. The gap
    bounds $C$ only: the shares, the powers and, with `'blind'` or `'steered'`, the rates can deviate more, most at high
    SNR and in groups with nearly parallel channels
  - With `'blind'`, the iteration runs on $\mathbf{H}_u$; the BS sends the BC covariances $\mathbf{P}_u$ that give
    these shares without interference, and UT $u$ gets

    $$C_u = \log_2 \operatorname{det} \left( \mathbf{I} + \left( \mathbf{R}_u + \sum_{l > u} \mathbf{H}_u \mathbf{P}_l
    \mathbf{H}_u^H \right)^{-1}
    \mathbf{H}_u \mathbf{P}_u \mathbf{H}_u^H \right)$$

- **Linear precoders** (downlink): the $S = \sum_u n_{r,u}$ Rx antennas of a group are its streams. With the channels
  $\mathbf{H}_u$ of its UTs stacked to $\mathbf{H}$ `[S, n_t]` and the SNR $\rho$ of its BS, the precoders are

  $$\mathbf{W}_\mathrm{MRT} = \mathbf{H}^H, \quad \mathbf{W}_\mathrm{ZF} = \mathbf{H}^H \left( \mathbf{H} \mathbf{H}^H
  \right)^{-1}, \quad
  \mathbf{W}_\mathrm{RZF} = \mathbf{H}^H \left( \mathbf{H} \mathbf{H}^H + \frac{S}{\rho} \mathbf{I} \right)^{-1}$$

  - Each column of $\mathbf{W}$ is scaled to unit norm and gets the power $\rho/S$ (with MRT and RZF, a zero column
    from an Rx antenna with a zero channel gets none). With ZF and `'waterfill'`, stream $k$ gets
    $p_k = \max(\mu - 1/g_k, 0)$ with $\sum_k p_k = \rho$ over the gains
    $g_k = \lvert \mathbf{h}_k \mathbf{w}_k \rvert^2 / [\mathbf{R}_u]_{kk}$ at its Rx antenna
    ($[\mathbf{R}_u]_{kk} = 1$ with `'blind'`), optimal for UTs with one antenna; $p_k$ then replaces $\rho/S$ below.
    UT $u$ decodes its streams $\mathbf{W}_u$ jointly, with the streams $\mathbf{W}_{\bar u}$ of the other UTs as
    interference:

    $$C_u = \log_2 \operatorname{det} \left( \mathbf{I} + \frac{\rho}{S} \left( \mathbf{R}_u + \frac{\rho}{S}
    \mathbf{H}_u \mathbf{W}_{\bar u}
    \mathbf{W}_{\bar u}^H \mathbf{H}_u^H \right)^{-1} \mathbf{H}_u \mathbf{W}_u \mathbf{W}_u^H \mathbf{H}_u^H
    \right)$$

  - ZF needs $S \le n_t$ and linearly independent rows of $\mathbf{H}$ (with the rows scaled to unit norm, the
    smallest eigenvalue of $\mathbf{H} \mathbf{H}^H$ above $10^{-12} S$); otherwise the slices of the group are NaN at
    that carrier, also where an Rx antenna has a zero channel. RZF is NaN where nearly parallel channels at an SNR
    above about 90 dB, with the array gain, make the matrix it inverts too ill-conditioned
  - RZF also suppresses the interference between the streams of one UT, which decodes them jointly anyway; with
    several Rx antennas per UT, MRT can therefore give more at a low SNR
  - A UT whose serving channel is zero at a carrier is left out there and gets the rate 0

- **Uplink** (`'uplink'`): UT $u$ sends with the SNR $\rho_u$ over its channel $\mathbf{G}_u$ `[n_bs, n_t,u]` to its
  BS.
  - The UTs $u'$ of the other BSs at that frequency interfere at the BS with equal power on their antennas:

    $$\mathbf{R} = \mathbf{I} + \sum_{u'} w_{u'} \frac{\rho_{u'}}{n_{t,u'}} \mathbf{G}_{u'} \mathbf{G}_{u'}^H$$

    with $w_{u'} = 1$ in the multi-user schemes, where all UTs send at once, and $w_{u'} = 1/K$ in the single-user
    schemes, where the $K$ UTs of each BS take turns: the mean interference, which gives slightly lower rates than the
    mean over the turns. With `'steered'`, water-filling UTs send their own covariance instead, computed without
    interference: with `'waterfill'` that of their own link, with `'mac'` that of their group
  - Equal power and water-filling: as in the downlink with $\mathbf{H} = \mathbf{G}_u$ and $\mathbf{R}_u = \mathbf{R}$
  - Multi-user schemes: the UTs of a group send at once with $\mathbf{Q}_u = \frac{\rho_u}{n_{t,u}} \mathbf{I}$ or,
    with `'mac'`, the water-filled $\mathbf{Q}_u$. With
    $\mathbf{Z}_u = \mathbf{R} + \sum_{l \ne u} \mathbf{G}_l \mathbf{Q}_l \mathbf{G}_l^H$, MMSE gives

    $$C_u = \log_2 \operatorname{det} \left( \mathbf{I} + \mathbf{Z}_u^{-1} \mathbf{G}_u \mathbf{Q}_u \mathbf{G}_u^H
    \right)$$

    MRC and ZF filter with the rows $\mathbf{F}_u$ (MRC: a basis of the range of $\mathbf{G}_u$; ZF: the rows of UT
    $u$ in $(\mathbf{G}^H \mathbf{G})^{-1} \mathbf{G}^H$, $\mathbf{G}$ the stacked channels), and the BS decodes the
    streams of UT $u$ jointly:

    $$C_u = \log_2 \operatorname{det} \left( \mathbf{F}_u (\mathbf{Z}_u + \mathbf{G}_u \mathbf{Q}_u \mathbf{G}_u^H)
    \mathbf{F}_u^H \right) -
    \log_2 \operatorname{det} \left( \mathbf{F}_u \mathbf{Z}_u \mathbf{F}_u^H \right)$$

    ZF needs $\sum_u n_{t,u} \le n_{bs}$ and linearly independent columns of $\mathbf{G}$; otherwise NaN, as in the
    downlink
  - SIC and MAC decode the UTs of a group in the reverse order of their columns in `chan_ind`, the last one first.
    With the whitened channels $\tilde{\mathbf{G}}_u = \mathbf{L}^{-1} \mathbf{G}_u$,
    $\mathbf{R} = \mathbf{L} \mathbf{L}^H$, the shares add up to the sum rate, as those of DPC:

    $$C_u = \log_2 \operatorname{det} \left( \mathbf{I} + \sum_{l \le u} \tilde{\mathbf{G}}_l \mathbf{Q}_l
    \tilde{\mathbf{G}}_l^H \right) -
    \log_2 \operatorname{det} \left( \mathbf{I} + \sum_{l < u} \tilde{\mathbf{G}}_l \mathbf{Q}_l
    \tilde{\mathbf{G}}_l^H \right)$$

  - MAC: the sum capacity over positive semidefinite $\mathbf{Q}_u$ with $\operatorname{tr} \mathbf{Q}_u = \rho_u$ by
    iterative water-filling (Yu et al. 2004), each UT in turn, until the duality gap is at most
    $10^{-10} C + 10^{-12}$, or 300 sweeps; with `'blind'`, the UTs water-fill on $\mathbf{G}_u$ without the
    interference
  - `'sumpower'`: one constraint $\sum_u \operatorname{tr} \mathbf{Q}_u = \sum_u \rho_u$ instead, by the iteration of
    DPC. Without interference from other cells, the sum rate equals that of DPC on the reversed channels with the BS
    power $\sum_u \rho_u$ (duality): with a fixed SNR, `snr_dB` $- 10 \log_{10} K$ for the uplink; with
    `tx_power_dBm`, the same `noise_figure_dB` in both directions
- **`'reverse'`:** each channel matrix is transposed before use, the reciprocal channel of [[channel_reverse]]
- **Non-finite values** in the channels are not checked; they give NaN in every rate that depends on them: in the
  multi-user schemes usually in all slices of the group, with `'steered'` also in those of the UTs that its BS
  interferes
- **Precision:** computed in double precision; the frequency responses of `chan` in single precision
  ([[freq_response]])

## See also:
- [[freq_response]] (frequency response)
- [[channel_reverse]] (reciprocal channel)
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
    if (nlhs > 2)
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
    const arma::vec noise_figure_dB = (arg(6) == nullptr) ? arma::vec() : qd_mex_get_Col<double>(arg(6), true, "noise_figure_dB");

    arma::cube rate, pw;
    arma::cube *power = nlhs > 1 ? &pw : nullptr;
    if (is_chan)
    {
        const std::vector<quadriga_lib::channel<double>> chan = qd_mex_struct2channel(prhs[0], false, false, "chan");
        const arma::vec pilot_grid = qd_mex_get_Col<double>(prhs[1], true, "pilot_grid");
        CALL_QD(rate = quadriga_lib::calc_capacity(chan, pilot_grid, bandwidth, flags, chan_ind, snr_dB, tx_power_dBm,
                                                   noise_figure_dB, power));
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
        CALL_QD(rate = quadriga_lib::calc_capacity(hmat, bandwidth, flags, chan_ind, snr_dB, tx_power_dBm,
                                                   noise_figure_dB, power));
    }
    plhs[0] = qd_mex_copy2matlab(&rate);
    if (nlhs > 1)
        plhs[1] = qd_mex_copy2matlab(&pw);
}
