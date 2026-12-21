// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python_types.hpp"

/*!SECTION
Channel data and processing
SECTION!*/

/*!MD
# calc_angular_spread
Calculate the azimuth and elevation angular spreads of the paths of each snapshot

- For one angle $\phi_l$, with the path powers $p_l$ normalized to sum 1 over the paths of a snapshot and all deviations
  wrapped to $\pm\pi$, `definition` selects the spread:

  | `definition` | Spread | Source |
  | ------------ | ------ | ------ |
  | `"rms"` | $\sqrt{\sum_l p_l \, \Delta_l^2}$, the RMS deviation $\Delta_l = \arg e^{j (\phi_l - \bar\phi)}$ from the circular mean $\bar\phi = \arg \sum_l p_l \, e^{j \phi_l}$ | In neither TR |
  | `"25.996"` | The smallest RMS deviation from the linear mean, over all common shifts of the wrapped angles | 3GPP TR 25.996, Annex A; used in Table 7.8-2 of TR 38.901 |
  | `"38.901"` | $\sqrt{-2 \ln R}$ with $R = \lvert \sum_l p_l \, e^{j \phi_l} \rvert$; grows without limit for $R \to 0$ | 3GPP TR 38.901, Annex A.1, eq. A-1; used in Table 7.8-7 |

- Elevation and zenith angles have the same spread; non-finite angles or powers are not checked and may give NaN
- Without the flag `"rotate"`: the spreads of the given azimuth and elevation angles; near the poles, the azimuth
  spread overstates the angular spread
- With `"rotate"`: the paths are first rotated so that their power-weighted mean direction (the mean of the unit
  vectors) lies at azimuth 0 on the equator; `"bank"` then also rotates them about that direction so that
  the azimuth spread is largest (principal axis of the power-weighted covariance of the rotated angles); `orientation`
  is the direction of an antenna that sees the paths at the rotated angles `phi` and `theta`; the rotation does not
  depend on `definition`, which is applied to the rotated angles
- `quantize_deg` > 0: the deviations $\Delta_l$ from the circular mean are rounded to multiples of `quantize_deg` and
  the powers of equal deviations summed, for azimuth and elevation separately; `definition` is applied to the result

## Usage:
```
azimuth_spread, elevation_spread, orientation, phi, theta = quadriga_lib.channel.calc_angular_spread( \
    az, el, powers, *, definition, flags, quantize_deg )
```

## Inputs:
- **`az`** — Path azimuths in rad: list of arrays, one per snapshot, each with one value per path; at least one snapshot
  and one path per snapshot; the number of paths may differ between the snapshots; or `(n_path, n_snap)`, the stacked
  layout of a [[channel]]
- **`el`** — Path elevations in rad; like `az`
- **`powers`** — Path powers, linear, with a positive sum per snapshot; like `az`
- **`definition`** — Definition of the two spreads: `"rms"`, `"25.996"` or `"38.901"`; default: `"rms"` (also for `""`)
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = none
  - `"rotate"`: rotate the paths to the equator before computing the spreads
  - `"bank"`: rotate them also about the mean direction, for the largest azimuth spread; only with `"rotate"`
- **`quantize_deg`** — Quantization step of the angle deviations in deg; 0 = none, else >= 1e-3; default: 0.0

## Outputs:
- **`azimuth_spread`** — Azimuth spread in rad; `(n_snap,)`
- **`elevation_spread`** — Elevation spread in rad; `(n_snap,)`
- **`orientation`** — Orientation (bank, tilt, heading) in rad of an antenna pointing at the mean direction (a positive
  tilt points down), zero without `"rotate"`; `(3, n_snap)`
- **`phi`** — Path azimuths in rad in the frame of that antenna (as [[interpolate_pattern]]
  returns them), the input `az` without `"rotate"`; list of arrays, one per snapshot
- **`theta`** — Path elevations in rad in that frame, the input `el` without `"rotate"`; like `phi`

## See also:
- [[calc_delay_spread]] (delay spread of the same paths)
- [[interpolate_pattern]] (antenna response in the rotated frame)
MD!*/

py::tuple calc_angular_spread(const py::handle &az,
                              const py::handle &el,
                              const py::handle &powers,
                              const std::string &definition,
                              py::handle flags,
                              double quantize_deg)
{
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");

    std::vector<arma::vec> az_a = qd_python_unstack2vector_Col<double>(az, "az");
    std::vector<arma::vec> el_a = qd_python_unstack2vector_Col<double>(el, "el");
    std::vector<arma::vec> powers_a = qd_python_unstack2vector_Col<double>(powers, "powers");

    arma::vec elevation_spread;
    arma::mat orientation;
    std::vector<arma::vec> phi, theta;

    const arma::vec azimuth_spread = quadriga_lib::calc_angular_spread<double>(az_a, el_a, powers_a, definition, flags_l, quantize_deg,
                                                                               &elevation_spread, &orientation, &phi, &theta);

    auto azimuth_spread_py = qd_python_copy2numpy(&azimuth_spread);
    auto elevation_spread_py = qd_python_copy2numpy(&elevation_spread);
    auto orientation_py = qd_python_copy2numpy(&orientation);
    auto phi_py = qd_python_copy2list(&phi);
    auto theta_py = qd_python_copy2list(&theta);

    return py::make_tuple(azimuth_spread_py, elevation_spread_py, orientation_py, phi_py, theta_py);
}

/*!MD
# calc_xpr
Calculate the cross-polarization ratio (XPR) of each snapshot in the linear and the circular polarization basis

- Total-power ratio: the co- and cross-polar powers of the paths of a snapshot, weighted by the path powers $p_l$, are
  summed, and the XPR is their ratio; the paths in the LOS window are left out unless the flag `"los"` is set; with
  `"strongest"` or `"first"`, only the strongest or the first (lowest index) path of the window is left out, as LOS
  path of [[calc_k_factor]]
- Entries of the polarization transfer matrix $M$ of a path, first index receive, second transmit polarization: rows 0-1
  of `polmat` = $M_\mathrm{vv}$, 2-3 = $M_\mathrm{hv}$ (H rx, V tx), 4-5 = $M_\mathrm{vh}$ (V rx, H tx), 6-7 =
  $M_\mathrm{hh}$, each as real and imaginary part
- Circular basis: $M_{rt} = \mathbf{r}^T M \, \mathbf{t}$ (plain transpose), as [[channel.spherical]]
  couples antenna patterns, with the same vectors at both ends, each in the $(e_\theta, e_\phi)$ frame of its antenna:
  $\mathbf{L} = (1, +j) / \sqrt{2}$ (LHCP) and $\mathbf{R} = (1, -j) / \sqrt{2}$ (RHCP) in (V, H), which gives

  $$M_\mathrm{LL}, M_\mathrm{RR} = \frac{1}{2} \left( M_\mathrm{vv} - M_\mathrm{hh} \pm j (M_\mathrm{vh} + M_\mathrm{hv}) \right)$$

  $$M_\mathrm{LR}, M_\mathrm{RL} = \frac{1}{2} \left( M_\mathrm{vv} + M_\mathrm{hh} \pm j (M_\mathrm{hv} - M_\mathrm{vh}) \right)$$

  (upper sign for the first entry)

- The names L and R follow the IEEE definition (rotation seen along the propagation direction) for the time
  convention $e^{+j 2\pi f t}$, which the coefficients $e^{-j 2\pi f \tau}$ of the library imply, with
  $e_\theta \times e_\phi$ the outward direction of the pattern
- Co-polar means the same circular vector at both ends: the LOS matrix $\mathrm{diag}(1, -1)$ of
  [[channel.spherical]] is co-polar (handedness kept), $\mathrm{diag}(1, 1)$ (one mirrored component, as
  by a single reflection) is cross-polar

## Usage:
```
xpr, pg = quadriga_lib.channel.calc_xpr( powers, polmat, path_length, tx_pos, rx_pos, *, flags, \
    window_size )
```

## Inputs:
- **`powers`** — Path powers $p_l$, linear; list of `n_snap` arrays `(n_path,)`, or `(n_path, n_snap)`, the stacked
  layout of a [[channel]]; `n_path` may differ between list items
- **`polmat`** — Polarization transfer matrices, magnitudes below about 1e18; list of `n_snap` arrays `(8, n_path)`,
  or `(8, n_path, n_snap)`
- **`path_length`** — Path lengths in m; like `powers`
- **`tx_pos`**, **`rx_pos`** — Tx and Rx positions in m; `(3, n_snap)`, or `(3,)` or `(1, 3)` for all snapshots
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = none
  - `"los"`: include the LOS paths in the XPR
  - `"strongest"`: only the strongest path in the LOS window is LOS; not with `"first"`
  - `"first"`: only the first path (lowest index) in the LOS window is LOS
- **`window_size`** — LOS window in m, >= 0: paths with `path_length` <= $d_\mathrm{TR}$ +
  `window_size` are LOS, $d_\mathrm{TR}$ the Tx-Rx distance; default: 0.01

## Outputs:
- **`xpr`** — XPR, linear; `(n_snap, 6)`; columns:

  | Column | XPR |
  | ------ | --- |
  | 0 | Linear: $(P_\mathrm{vv} + P_\mathrm{hh}) / (P_\mathrm{vh} + P_\mathrm{hv})$ with $P_{rt} = \sum_l p_l \lvert M_{rt} \rvert^2$ |
  | 1 | V (receive V): $P_\mathrm{vv} / P_\mathrm{vh}$ |
  | 2 | H (receive H): $P_\mathrm{hh} / P_\mathrm{hv}$ |
  | 3 | Circular: $(P_\mathrm{LL} + P_\mathrm{RR}) / (P_\mathrm{LR} + P_\mathrm{RL})$ |
  | 4 | LHCP (receive L): $P_\mathrm{LL} / P_\mathrm{LR}$ |
  | 5 | RHCP (receive R): $P_\mathrm{RR} / P_\mathrm{RL}$ |

- **`pg`** — Path gain of all paths, LOS included,
  $\frac{1}{2} \sum_l p_l \sum_{r,t \in \{v,h\}} \lvert M_{rt} \rvert^2$; `(n_snap,)`

## Notes:
- A ratio with zero cross-polar power is infinite, or 0 if the co-polar power is zero too (also for a snapshot
  without paths, which has `pg` = 0)
- A scaling of `polmat` does not change the XPR, but `pg`

## See also:
- [[calc_k_factor]] (LOS and NLOS power with the same LOS window)
- [[channel.spherical]] (polarization transfer matrices of the paths)
MD!*/

py::tuple calc_xpr(const py::handle &powers,
                   const py::handle &polmat,
                   const py::handle &path_length,
                   const py::array_t<double> &tx_pos,
                   const py::array_t<double> &rx_pos,
                   py::handle flags,
                   double window_size)
{
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");

    std::vector<arma::vec> powers_a = qd_python_unstack2vector_Col<double>(powers, "powers");
    std::vector<arma::mat> polmat_a = qd_python_unstack2vector_Mat<double>(polmat, "polmat");
    std::vector<arma::vec> path_length_a = qd_python_unstack2vector_Col<double>(path_length, "path_length");
    arma::mat tx_pos_a = qd_python_numpy2arma_Mat<double>(tx_pos, true);
    arma::mat rx_pos_a = qd_python_numpy2arma_Mat<double>(rx_pos, true);

    arma::vec pg;
    const arma::mat xpr = quadriga_lib::calc_xpr<double>(powers_a, polmat_a, path_length_a, tx_pos_a, rx_pos_a,
                                                         flags_l, window_size, &pg);

    auto xpr_py = qd_python_copy2numpy(&xpr);
    auto pg_py = qd_python_copy2numpy(&pg);

    return py::make_tuple(xpr_py, pg_py);
}

/*!MD
# calc_delay_spread
Calculate the RMS delay spread of each snapshot from its path delays and powers

- With the path powers $p_l$ normalized to sum 1 over the paths of a snapshot, the mean delay and the RMS delay spread are

  $$\bar\tau = \sum_l p_l \, \tau_l, \qquad \sigma_\tau = \sqrt{\sum_l p_l \, (\tau_l - \bar\tau)^2}$$

- Paths more than `threshold_dB` below the strongest path of their snapshot are left out
- With `granularity` > 0, the delays are first rounded to the nearest multiple of `granularity`, and the powers of
  the paths with the same rounded delay are summed
- A snapshot without power gives a spread and a mean delay of 0

## Usage:
```
ds, mean_delay = quadriga_lib.channel.calc_delay_spread( delays, powers, *, threshold_dB, granularity )
```

## Inputs:
- **`delays`** — Path delays in s; list of `n_snap` arrays `(n_path,)`, at least one snapshot and one path per
  snapshot, or `(n_path, n_snap)`, the stacked layout of a [[channel]]; `n_path` may differ between list items
- **`powers`** — Path powers, linear; like `delays`
- **`threshold_dB`** — Power range in dB below the strongest path that is kept, > 0; Inf: all paths; default: 100.0
- **`granularity`** — Spacing of the delay grid in s, >= 0; 0 = no grid; with a grid, all
  delays must be finite and their span must be below $2^{53}$ grid steps; default: 0.0

## Outputs:
- **`ds`** — RMS delay spread $\sigma_\tau$ in s; `(n_snap,)`
- **`mean_delay`** — Mean delay $\bar\tau$ in s; `(n_snap,)`

## See also:
- [[quantize_delays]] (delays on a tap grid with interpolation)
- [[calc_angular_spread]] (angular spreads)
MD!*/

py::tuple calc_delay_spread(const py::handle &delays,
                            const py::handle &powers,
                            double threshold_dB,
                            double granularity)
{
    std::vector<arma::vec> delays_a = qd_python_unstack2vector_Col<double>(delays, "delays");
    std::vector<arma::vec> powers_a = qd_python_unstack2vector_Col<double>(powers, "powers");

    arma::vec mean_delay;
    const arma::vec ds = quadriga_lib::calc_delay_spread<double>(delays_a, powers_a, threshold_dB, granularity, &mean_delay);

    auto ds_py = qd_python_copy2numpy(&ds);
    auto mean_delay_py = qd_python_copy2numpy(&mean_delay);

    return py::make_tuple(ds_py, mean_delay_py);
}

/*!MD
# calc_k_factor
Calculate the Rician K-factor of each snapshot, the ratio of the LOS to the NLOS power

- $K = P_\mathrm{LOS} / P_\mathrm{NLOS}$ with the sums of the path powers; the LOS window holds the paths with a length
  `path_length` <= $d_\mathrm{TR}$ + `window_size`, $d_\mathrm{TR}$ the Tx-Rx distance
- By default, all paths in the window are LOS and all others NLOS; with `"strongest"` or `"first"`, only one path of
  the window is LOS, the others in it are NLOS. Use one of them for GBSM channels, whose first NLOS cluster can have
  the LOS delay ([[gbsm.channel]] puts the LOS ray first)
- Without NLOS power, $K$ is infinite, or 0 if the LOS power is zero too (also for a snapshot without paths)

## Usage:
```
kf, pg = quadriga_lib.channel.calc_k_factor( powers, path_length, tx_pos, rx_pos, *, flags, window_size )
```

## Inputs:
- **`powers`** — Path powers, linear; list of `n_snap` arrays `(n_path,)`, at least one snapshot, or
  `(n_path, n_snap)`, the stacked layout of a [[channel]]; `n_path` may differ between list items
- **`path_length`** — Path lengths in m; like `powers`
- **`tx_pos`**, **`rx_pos`** — Tx and Rx positions in m; `(3, n_snap)`, or `(3,)` or `(1, 3)` for all snapshots
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)), at most
  one; default: `None` = none
  - `"strongest"`: only the strongest path in the LOS window is LOS
  - `"first"`: only the first path (lowest index) in the LOS window is LOS
- **`window_size`** — LOS window in m, >= 0; default: 0.01

## Outputs:
- **`kf`** — K-factor, linear; `(n_snap,)`
- **`pg`** — Sum of all path powers, linear; `(n_snap,)`

## See also:
- [[calc_xpr]] (XPR with the same LOS window)
- [[calc_delay_spread]] (delay spread of the same paths)
MD!*/

py::tuple calc_k_factor(const py::handle &powers,
                        const py::handle &path_length,
                        const py::array_t<double> &tx_pos,
                        const py::array_t<double> &rx_pos,
                        py::handle flags,
                        double window_size)
{
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");

    std::vector<arma::vec> powers_a = qd_python_unstack2vector_Col<double>(powers, "powers");
    std::vector<arma::vec> path_length_a = qd_python_unstack2vector_Col<double>(path_length, "path_length");
    arma::mat tx_pos_a = qd_python_numpy2arma_Mat<double>(tx_pos, true);
    arma::mat rx_pos_a = qd_python_numpy2arma_Mat<double>(rx_pos, true);

    arma::vec pg;
    const arma::vec kf = quadriga_lib::calc_k_factor<double>(powers_a, path_length_a, tx_pos_a, rx_pos_a, flags_l, window_size, &pg);

    auto kf_py = qd_python_copy2numpy(&kf);
    auto pg_py = qd_python_copy2numpy(&pg);

    return py::make_tuple(kf_py, pg_py);
}

/*!MD
# calc_eigenvalues
Calculate the eigenvalues of the channel covariance for groups of subcarriers

- The eigenvalues show how the power of a MIMO channel is spread over its spatial layers. 3GPP TR 38.901 calls them
  "PRB singular values", but they are powers, not amplitudes
- Each group holds $N_\mathrm{g}$ consecutive subcarriers with the channel matrices $H_k$. Its covariance is a mean over
  the subcarriers; the mean of $H_k$ is not subtracted:

  | `flags` | Covariance | `n_eig` |
  | ------- | ---------- | ------- |
  | none (Rx side) | $\frac{1}{N_\mathrm{g}} \sum_k H_k H_k^H$ | `n_rx` |
  | `"tx"` (Tx side) | $\frac{1}{N_\mathrm{g}} \sum_k H_k^H H_k$ | `n_tx` |

- All `n_eig` eigenvalues are returned, zeros included: linear powers in descending order, not normalized

## Usage:
```
ev = quadriga_lib.channel.calc_eigenvalues( hmat, *, group_size, flags )
```

## Inputs:
- **`hmat`** — Complex frequency response, as [[freq_response]] and [[freq_response_mf]] return it;
  `(n_rx, n_tx, n_carrier)` or `(n_rx, n_tx, n_carrier, n_snap)`, not empty; missing trailing dimensions are 1; real
  input is accepted
- **`group_size`** — Subcarriers per group, a divisor of `n_carrier`: 12 = one PRB, 1 = per subcarrier, 0 = all in one
  group; default: 12
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = none
  - `"tx"`: eigenvalues of the Tx side; without it, of the Rx side

## Output:
- **`ev`** — Eigenvalues; always `(n_eig, n_group, n_snap)` with `n_group = n_carrier / group_size`, or 1 for
  `group_size = 0`

## Notes:
- **Side:** for one subcarrier, both sides have the same non-zero eigenvalues; for the mean over several, they
  generally differ. Transposing the channel swaps the sides: for the uplink of [[channel.tr38901]]
  (flag `"uplink"`), the other side (the flag `"tx"` toggled) gives the downlink values
- **Rank:** a group has up to min(`n_eig`, $N_\mathrm{g}$ · ports of the other side) non-zero eigenvalues, which can be
  more than min(`n_rx`, `n_tx`)
- **TR 38.901 calibration** (v19.5.0, Tables 7.8-2, 7.8-4 and 7.8-6A to C): use channels with `"nolinkgain"` and
  12 contiguous subcarriers per PRB, and plot 10 log10 of the values or of their ratios to the largest one; the TR does
  not name the side. Tables 7.8-6A to C use min(BS ports, UT ports) values: all of the side with fewer ports, or the same
  number of largest values of the other side (generally different values)
- NaN and Inf entries are not checked: all values of a group with such an entry are NaN, other groups are unaffected

## See also:
- [[freq_response]], [[freq_response_mf]] (frequency response)
- [[calc_capacity]] (MIMO capacity from the frequency response)
- [[channel.tr38901]] (channels of the TR 38.901 scenarios)
MD!*/

py::array_t<double> calc_eigenvalues(const py::array_t<std::complex<double>> &hmat,
                                     arma::uword group_size,
                                     py::handle flags)
{
    const auto hmat_a = qd_python_numpy2arma_vecCube(hmat, true);
    const arma::cube ev = quadriga_lib::calc_eigenvalues<double>(hmat_a, group_size, qd_python_flags(flags, {}, "flags"));
    return qd_python_copy2numpy(&ev);
}

/*!MD
# calc_capacity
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
rate = quadriga_lib.channel.calc_capacity( chan, pilot_grid, bandwidth, *, flags, chan_ind, snr_dB, \
    tx_power_dBm, noise_figure_dB, return_power, strict )

rate = quadriga_lib.channel.calc_capacity( hmat, *, bandwidth, flags, chan_ind, snr_dB, tx_power_dBm, \
    noise_figure_dB, return_power )

# With the Tx power of each served UT
rate, power = quadriga_lib.channel.calc_capacity( ..., return_power=True )
```

## Inputs:
- **`chan`** — Channels, a list of `n_channel` dicts (keys in [[channel]]) or one dict: downlink channels (Rx = UT) as
  all channel functions return them or, with `"uplink"`, uplink channels (Rx = BS) as they return them with
  `"uplink"`; with `"reverse"`, those of the other direction. The channels of one BS have the same number of BS
  antennas, those of one UT the same number of UT antennas, all the same number of snapshots
- **`hmat`** — Frequency responses instead of `chan`, e.g. from [[freq_response]]: a list of `n_channel` complex
  arrays `(n_rx, n_tx, n_carrier, n_snap)` or one such array; missing trailing dimensions are 1; sizes as for `chan`,
  all with the same `n_carrier`. The form is chosen by the type of the first input
- **`pilot_grid`** — With `chan`: Subcarrier positions relative to the bandwidth: 0 = carrier, 1 = carrier +
  `bandwidth`, as in [[freq_response]]; `(n_carrier,)`
- **`bandwidth`** — Bandwidth in Hz: the span of `pilot_grid` (as in [[freq_response]]) and, with `tx_power_dBm`,
  the noise bandwidth, which must then be > 0. In the `hmat` form, a keyword argument and only the noise bandwidth, so
  it is used only with `tx_power_dBm`; default with `hmat`: `None`
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)), in any
  combination, except that at most one precoder or receiver (`"dpc"` to `"mac"` below) can be given; default: `None` =
  the downlink, each UT served alone with equal power on the BS antennas:
  - `"uplink"`: the uplink, the UTs transmit to their BS (Notes); without other flags, each UT alone with equal
    power on its antennas. Not with the downlink-only schemes `"dpc"`, `"mrt"` and `"rzf"`
  - `"reverse"`: transposes each channel before use (reciprocity), so that downlink channels give the uplink and
    uplink channels the downlink; with all flags
  - `"normalize"`: fixed SNR per snapshot (Notes), so that only the spatial structure counts, e.g. to compare antenna
    setups (Wallace et al. 2003); with all flags, not with `tx_power_dBm`
  - `"waterfill"`: both directions; each UT alone, with water-filling over the eigenmodes of its channel or, with
    `"zf"` in the downlink, over the ZF streams; no effect with `"dpc"` and `"mac"`, not with the other precoders and
    receivers; `"blind"` applies, `"steered"` in the uplink and with `"zf"`
  - `"dpc"`: downlink only; dirty-paper coding (DPC), the sum capacity of each group, shared by its UTs; `"blind"` and
    `"steered"` apply
  - `"mrt"`, `"rzf"`: downlink only; linear precoding of each group by maximum ratio transmission or regularized zero
    forcing, each UT gets the rate of its own streams; `"steered"` applies
  - `"zf"`: both directions; zero-forcing precoder (downlink) or receiver (uplink) of each group; NaN where the group
    cannot be zero-forced (Notes); `"steered"` applies in the downlink
  - `"mrc"`, `"mmse"`: uplink only; linear receiver of each group by maximum ratio combining or minimum mean square
    error, equal power on the UT antennas
  - `"sic"`: uplink only; MMSE receiver with successive interference cancellation, equal power on the UT antennas
  - `"mac"`: uplink only; sum capacity of the multiple-access channel (MAC), SIC with the optimal UT covariances;
    `"blind"` and `"steered"` apply
  - `"sumpower"`: with `"mac"`; the UTs of a group share one power budget, the sum of their powers (Notes)
  - `"blind"`: the transmitters do not know the interference; they water-fill or run DPC as without it, and the rate
    counts the interference as noise. Effect with `"waterfill"`, `"dpc"` and `"mac"`, none with the other schemes
  - `"steered"`: interferers transmit with the covariance of their own scheme instead of equal power on all antennas
    (Notes). Effect with `"dpc"`, `"mrt"`, `"zf"` and `"rzf"` in the downlink and with `"waterfill"` and `"mac"` in
    the uplink, none with the others
- **`chan_ind`** — Index of each channel, 0-based, `(5, n_channel)`, as [[channel.tr38901]],
  [[get_channels_from_rays]] and [[get_channels_layout]] return it: Tx node, Rx node, frequency, link (unused),
  serving Tx node of the Rx node; the Tx node is the BS and the Rx node the UT, also with `"uplink"`. The serving Tx
  node of an Rx node needs a channel to it at each of its frequencies. Default: `None` = one Tx node serves all
  channels, each channel to an Rx node of its own, without interference; in the multi-user schemes they form one group
- **`snr_dB`** — Fixed SNR in dB, one value for all transmitters: the total Tx power over the noise power per Rx
  antenna, before the channel. The channel coefficients scale it, so it is the SNR at the receiver only for channels
  with unit mean power (Notes). Not NaN or +Inf; -Inf gives the rate 0; default: `None` = 10 dB, unless `tx_power_dBm`
  is given
- **`tx_power_dBm`** — Total Tx power in dBm for the actual SNR, of each BS or, with `"uplink"`, of each UT: one value
  for all, or one value per node, indexed by its number in `chan_ind` (row 0 for the BSs, row 1 for the UTs), so at
  least the largest number + 1 values; not NaN or +Inf; -Inf switches a node off; default: `None` = fixed SNR
- **`noise_figure_dB`** — Noise figure of all Rx in dB, one value; used with `tx_power_dBm`; default: `None` =
  9 dB (UT) or, with `"uplink"`, 5 dB (BS), the FR1 values of TR 38.901 Table 7.9.6.1-1
- **`return_power`** — Also return `power`; default: `False`
- **`strict`** — With `chan`: `True` raises on unknown dict keys, `False` ignores them; default: `None` (as in
  [[channel]])

## Outputs:
- **`rate`** — Rate in bit/s/Hz, `(n_carrier, n_snap, n_serving)`: one slice per serving channel (the columns of
  `chan_ind` with the Tx node equal to the serving Tx node), in the order of the channels; in the multi-user schemes the
  rate of the Rx node in its group; with `"dpc"`, without `"blind"`, its share of the group's sum capacity, 0 for an
  Rx node that gets no power at the optimum, often a weak one; with `"sic"` and `"mac"`, its share of the sum rate of
  its group (Notes)
- **`power`** — With `return_power`: Tx power spent on each served UT, like `rate`: with `"dpc"` the trace of its
  BC covariance (another split than `"sumpower"` on the dual uplink; only the sums agree), with the linear precoders
  its streams, in the uplink its own; in the single-user schemes the full power of its Tx node; 0 for a UT with a zero
  channel, NaN where the rate is NaN. In W with `tx_power_dBm`, else over the noise power, in the unit of $\rho$
  (Notes)

## Notes:
- **SNR:** $\rho$ is the total Tx power over the noise power per Rx antenna; the channel coefficients add the gain of
  the link.
  - Fixed SNR (`snr_dB`): $\rho = 10^{\mathrm{SNR}/10}$ for all transmitters, multiplied with the channel coefficients
    as they are. It is the SNR per Rx antenna for channels with $\mathrm{E}\{\lvert h \rvert^2\} = 1$, e.g. TDL
    channels or normalized matrices; the antenna gains of CDL and `"nolinkgain"` channels add to it. Channels with
    link gain give rates near 0 here; use `tx_power_dBm` or `"normalize"` for them
  - With `"normalize"`, all channels of a UT at one frequency are divided by $\sqrt{\beta}$, with $\beta$ the mean
    $\lvert h \rvert^2$ of its serving channel over its antenna pairs and carriers, per snapshot; $\beta = 0$ gives
    the rate 0. In the uplink, this is power control to a fixed SNR at the BS
  - Actual SNR (`tx_power_dBm`): $\rho_b = 10^{(P_b - N)/10}$ for the transmitter $b$ with the power $P_b$ in dBm and
    the noise $N = -174 + 10 \log_{10} B + \mathrm{NF}$ in dBm, $B$ the bandwidth. The channels keep their link gain,
    so channels generated with `"nolinkgain"` give wrong rates here
- **Downlink interference:** the other BSs $b'$ at the frequency of UT $u$ transmit with equal power on their
  $n_{t,b'}$ antennas. With their channels $\mathbf{G}_{b'}$ to UT $u$, the noise and the interference there have the
  covariance

  $$\mathbf{R}_u = \mathbf{I} + \sum_{b'} \frac{\rho_{b'}}{n_{t,b'}} \mathbf{G}_{b'} \mathbf{G}_{b'}^H$$

  - With `"steered"`, a BS $b'$ that serves UTs at that frequency contributes
    $\mathbf{G}_{b'} \mathbf{P}_{b'} \mathbf{G}_{b'}^H$ instead, with the covariance $\mathbf{P}_{b'}$ of its group's
    signal: the sum of the BC covariances $\mathbf{P}_u$ of its UTs (DPC, computed without the interference) or
    $\frac{\rho_{b'}}{S_{b'}} \mathbf{W}_{b'} \mathbf{W}_{b'}^H$ (linear precoders); with equal power where all its
    UTs have zero channels or its ZF cannot zero-force

- **Equal power** (no precoder, receiver or `"waterfill"`), for the serving channel $\mathbf{H}$ with $n_t$ Tx
  antennas and the SNR $\rho$ of its transmitter:

  $$C = \log_2 \operatorname{det} \left( \mathbf{I} + \frac{\rho}{n_t} \mathbf{R}_u^{-1} \mathbf{H} \mathbf{H}^H
  \right)$$

- **Water-filling:** $C = \sum_i \log_2 (1 + p_i \lambda_i)$ over the eigenvalues $\lambda_i$ of
  $\mathbf{H}^H \mathbf{R}_u^{-1} \mathbf{H}$, with the stream powers $p_i = \max(\mu - 1/\lambda_i, 0)$ and
  $\sum_i p_i = \rho$. With `"blind"`, the powers and the eigenvectors $\mathbf{V}$ come from
  $\mathbf{H}^H \mathbf{H}$, and the rate is

  $$C = \log_2 \operatorname{det} \left( \mathbf{I} + \mathbf{R}_u^{-1} \mathbf{H} \mathbf{Q} \mathbf{H}^H \right),
  \quad \mathbf{Q} = \mathbf{V} \mathrm{diag}(p_i) \mathbf{V}^H$$

- **DPC** (downlink): the UTs $u = 1 \ldots U$ of a group, numbered in the order of their channels.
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
    bounds $C$ only: the shares, the powers and, with `"blind"` or `"steered"`, the rates can deviate more, most at high
    SNR and in groups with nearly parallel channels
  - With `"blind"`, the iteration runs on $\mathbf{H}_u$; the BS sends the BC covariances $\mathbf{P}_u$ that give
    these shares without interference, and UT $u$ gets

    $$C_u = \log_2 \operatorname{det} \left( \mathbf{I} + \left( \mathbf{R}_u + \sum_{l > u} \mathbf{H}_u \mathbf{P}_l
    \mathbf{H}_u^H \right)^{-1}
    \mathbf{H}_u \mathbf{P}_u \mathbf{H}_u^H \right)$$

- **Linear precoders** (downlink): the $S = \sum_u n_{r,u}$ Rx antennas of a group are its streams. With the channels
  $\mathbf{H}_u$ of its UTs stacked to $\mathbf{H}$ `(S, n_t)` and the SNR $\rho$ of its BS, the precoders are

  $$\mathbf{W}_\mathrm{MRT} = \mathbf{H}^H, \quad \mathbf{W}_\mathrm{ZF} = \mathbf{H}^H \left( \mathbf{H} \mathbf{H}^H
  \right)^{-1}, \quad
  \mathbf{W}_\mathrm{RZF} = \mathbf{H}^H \left( \mathbf{H} \mathbf{H}^H + \frac{S}{\rho} \mathbf{I} \right)^{-1}$$

  - Each column of $\mathbf{W}$ is scaled to unit norm and gets the power $\rho/S$ (with MRT and RZF, a zero column
    from an Rx antenna with a zero channel gets none). With ZF and `"waterfill"`, stream $k$ gets
    $p_k = \max(\mu - 1/g_k, 0)$ with $\sum_k p_k = \rho$ over the gains
    $g_k = \lvert \mathbf{h}_k \mathbf{w}_k \rvert^2 / [\mathbf{R}_u]_{kk}$ at its Rx antenna
    ($[\mathbf{R}_u]_{kk} = 1$ with `"blind"`), optimal for UTs with one antenna; $p_k$ then replaces $\rho/S$ below.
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

- **Uplink** (`"uplink"`): UT $u$ sends with the SNR $\rho_u$ over its channel $\mathbf{G}_u$ `(n_bs, n_t,u)` to its
  BS.
  - The UTs $u'$ of the other BSs at that frequency interfere at the BS with equal power on their antennas:

    $$\mathbf{R} = \mathbf{I} + \sum_{u'} w_{u'} \frac{\rho_{u'}}{n_{t,u'}} \mathbf{G}_{u'} \mathbf{G}_{u'}^H$$

    with $w_{u'} = 1$ in the multi-user schemes, where all UTs send at once, and $w_{u'} = 1/U$ in the single-user
    schemes, where the $U$ UTs of each BS take turns: the mean interference, which gives slightly lower rates than the
    mean over the turns. With `"steered"`, water-filling UTs send their own covariance instead, computed without
    interference: with `"waterfill"` that of their own link, with `"mac"` that of their group
  - Equal power and water-filling: as in the downlink with $\mathbf{H} = \mathbf{G}_u$ and $\mathbf{R}_u = \mathbf{R}$
  - Multi-user schemes: the UTs of a group send at once with $\mathbf{Q}_u = \frac{\rho_u}{n_{t,u}} \mathbf{I}$ or,
    with `"mac"`, the water-filled $\mathbf{Q}_u$. With
    $\mathbf{Z}_u = \mathbf{R} + \sum_{l \ne u} \mathbf{G}_l \mathbf{Q}_l \mathbf{G}_l^H$, MMSE gives

    $$C_u = \log_2 \operatorname{det} \left( \mathbf{I} + \mathbf{Z}_u^{-1} \mathbf{G}_u \mathbf{Q}_u \mathbf{G}_u^H
    \right)$$

    MRC and ZF filter with the rows $\mathbf{F}_u$ (MRC: a basis of the range of $\mathbf{G}_u$; ZF: the rows of UT
    $u$ in $(\mathbf{G}^H \mathbf{G})^{-1} \mathbf{G}^H$, $\mathbf{G}$ the stacked channels), and the BS decodes the
    streams of UT $u$ jointly:

    $$C_u = \log_2 \operatorname{det} \left( \mathbf{F}_u (\mathbf{Z}_u + \mathbf{G}_u \mathbf{Q}_u \mathbf{G}_u^H)
    \mathbf{F}_u^H \right) -
    \log_2 \operatorname{det} \left( \mathbf{F}_u \mathbf{Z}_u \mathbf{F}_u^H \right)$$

    ZF needs $\sum_u n_{t,u} \le n_\mathrm{bs}$ and linearly independent columns of $\mathbf{G}$; otherwise NaN, as in the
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
    $10^{-10} C + 10^{-12}$, or 300 sweeps; with `"blind"`, the UTs water-fill on $\mathbf{G}_u$ without the
    interference
  - `"sumpower"`: one constraint $\sum_u \operatorname{tr} \mathbf{Q}_u = \sum_u \rho_u$ instead, by the iteration of
    DPC. Without interference from other cells, the sum rate equals that of DPC on the reversed channels with the BS
    power $\sum_u \rho_u$ (duality): with a fixed SNR, `snr_dB` $- 10 \log_{10} U$ for the uplink; with
    `tx_power_dBm`, the same `noise_figure_dB` in both directions
- **`"reverse"`:** each channel matrix is transposed before use, the reciprocal channel of [[channel.reverse]]
- **Non-finite values** in the channels are not checked; they give NaN in every rate that depends on them: in the
  multi-user schemes usually in all slices of the group, with `"steered"` also in those of the UTs that its BS
  interferes
- **Precision:** computed in double precision; the frequency responses of `chan` in single precision
  ([[freq_response]])

## See also:
- [[freq_response]] (frequency response)
- [[channel.reverse]] (reciprocal channel)
- [[calc_eigenvalues]] (eigenvalues of the channel covariance)
- [[channel.tr38901]] (channels of the TR 38.901 scenarios with their index)
MD!*/

py::object calc_capacity(const py::handle &chan,
                         const py::handle &pilot_grid,
                         const py::handle &bandwidth,
                         const py::handle &flags,
                         const py::handle &chan_ind,
                         const py::handle &snr_dB,
                         const py::handle &tx_power_dBm,
                         const py::handle &noise_figure_dB,
                         const py::handle &return_power,
                         const py::handle &strict)
{
    // The form follows the first input: a dict or a list or tuple of dicts (also an empty one) are channels, else
    // frequency responses
    const bool is_seq = py::isinstance<py::list>(chan) || py::isinstance<py::tuple>(chan);
    const bool is_chan = py::isinstance<py::dict>(chan) ||
                         (is_seq && (py::len(chan) == 0 || py::isinstance<py::dict>(chan[py::int_(0)])));
    const auto flags_l = qd_python_flags(flags, {}, "flags");
    const arma::umat ind = qd_python_numpy2arma_Mat<arma::uword>(chan_ind, true, false, "chan_ind");
    const arma::vec snr = qd_python_numpy2arma_Col<double>(snr_dB, true, false, "snr_dB");
    const arma::vec power = qd_python_numpy2arma_Col<double>(tx_power_dBm, true, false, "tx_power_dBm");
    const arma::vec noise_figure = qd_python_numpy2arma_Col<double>(noise_figure_dB, true, false, "noise_figure_dB");
    const bool return_power_b = qd_python_flag(return_power, false, "return_power");

    arma::cube rate, pw;
    if (is_chan)
    {
        if (pilot_grid.is_none() || bandwidth.is_none())
            throw std::invalid_argument("Inputs 'pilot_grid' and 'bandwidth' are required with channels.");
        const py::object chan_o = py::isinstance<py::tuple>(chan) ? py::object(py::list(py::reinterpret_borrow<py::object>(chan))) : py::reinterpret_borrow<py::object>(chan);
        const auto chan_l = qd_python_list2channel(chan_o, "chan", strict);
        const arma::vec grid = qd_python_numpy2arma_Col<double>(pilot_grid, true, false, "pilot_grid");
        rate = quadriga_lib::calc_capacity<double>(chan_l, grid, py::cast<double>(bandwidth), flags_l, ind, snr, power,
                                                   noise_figure, return_power_b ? &pw : nullptr);
    }
    else
    {
        if (!pilot_grid.is_none())
            throw std::invalid_argument("Input 'pilot_grid' is not used with frequency responses; give the bandwidth as 'bandwidth='.");
        std::vector<std::vector<arma::cx_cube>> hmat;
        if (is_seq)
            for (py::handle h : chan)
                hmat.push_back(qd_python_numpy2arma_vecCube<std::complex<double>>(h, true));
        else
            hmat.push_back(qd_python_numpy2arma_vecCube<std::complex<double>>(chan, true));
        const double bw = bandwidth.is_none() ? std::numeric_limits<double>::quiet_NaN() : py::cast<double>(bandwidth);
        rate = quadriga_lib::calc_capacity<double>(hmat, bw, flags_l, ind, snr, power, noise_figure,
                                                   return_power_b ? &pw : nullptr);
    }
    if (!return_power_b)
        return qd_python_copy2numpy(&rate);
    return py::make_tuple(qd_python_copy2numpy(&rate), qd_python_copy2numpy(&pw));
}
