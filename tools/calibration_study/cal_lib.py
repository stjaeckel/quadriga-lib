# SPDX-License-Identifier: Apache-2.0
# Part of quadriga-lib, see LICENSE for terms.
"""Evaluation prototypes for the TR 38.901 calibration: coupling loss and geometry, spreads, PRB eigenvalues.

Every function takes plain arrays, so each can be moved into the library on its own. The report describes the
intended contract of each one and how it was checked."""
import numpy as np


def geometry(gain_dB, tx_power_dBm, bandwidth, noise_figure_dB=9.0):
    """Coupling loss, SIR and SINR of the serving cell (Table 7.8-1, metrics 1 and 2).

    gain_dB (n_ut, n_cell): coupling gain of every cell. All cells transmit with the same power; every other cell
    interferes. Returns serving, CL, SIR, SINR, each (n_ut,); CL is the gain in dB (a negative number, as in the
    workbooks). Thermal noise is -174 dBm/Hz."""
    serving = np.argmax(gain_dB, axis=1)
    cl = gain_dB[np.arange(gain_dB.shape[0]), serving]
    lin = 10.0 ** (0.1 * (gain_dB - cl[:, None]))            # relative to the serving cell, avoids cancellation
    lin[np.arange(len(cl)), serving] = 0.0
    interference = lin.sum(axis=1)
    noise_dBm = -174.0 + 10.0 * np.log10(bandwidth) + noise_figure_dB
    noise = 10.0 ** (0.1 * (noise_dBm - tx_power_dBm - cl))
    with np.errstate(divide="ignore"):
        sir = -10.0 * np.log10(interference)
    return serving, cl, sir, -10.0 * np.log10(interference + noise)


def delay_spread(delay, power):
    """RMS delay spread of one link, delay (n,) in s, power (n,) linear."""
    p = power / power.sum()
    mean = p @ delay
    return np.sqrt(max(p @ (delay - mean) ** 2, 0.0))


def circular_spread(angle, power):
    """Angular spread of TR 38.901 eq. (A-1) in degrees, angle (n,) in rad, power (n,) linear."""
    r = np.abs(np.sum(power * np.exp(1j * angle))) / power.sum()
    return np.degrees(np.sqrt(-2.0 * np.log(min(max(r, 1e-300), 1.0))))


def second_moment_spread(angle, power):
    """Spread about the circular mean with wrapped deviations in degrees (the definition of calc_angular_spread)."""
    p = power / power.sum()
    d = np.angle(np.exp(1j * (angle - np.angle(np.sum(p * np.exp(1j * angle))))))
    return np.degrees(np.sqrt(p @ d ** 2))


def spread_25996(angle, power):
    """Circular angular spread of TR 25.996 in degrees: the smallest RMS spread over all positions of the +-180 cut.

    For sorted angles the cut lies between two neighbours, so n cuts cover all shifts; cumulative sums make it
    O(n log n). The mean is the linear mean of the unwrapped angles, not the circular mean."""
    p = power / power.sum()
    k = np.argsort(np.mod(angle, 2.0 * np.pi))
    a, p = np.mod(angle, 2.0 * np.pi)[k], p[k]
    # cut before element i: the elements before i move up by 2 pi
    c0 = np.concatenate(([0.0], np.cumsum(p)[:-1]))          # power before the cut
    c1 = np.concatenate(([0.0], np.cumsum(p * a)[:-1]))      # power times angle before the cut
    m1 = p @ a + 2.0 * np.pi * c0
    m2 = p @ a ** 2 + 4.0 * np.pi * c1 + 4.0 * np.pi ** 2 * c0
    return np.degrees(np.sqrt(max(np.min(m2 - m1 ** 2), 0.0)))


SPREAD_KEYS = ["DS"] + [m + s for s in ("", "_T", "_M") for m in ("ASD", "ZSD", "ASA", "ZSA")]


def spreads(rays):
    """Spreads of one link in the order of SPREAD_KEYS, from its rays, without antenna patterns.

    DS in ns; the angular spreads in degrees, with eq. (A-1) (no suffix), TR 25.996 (_T) and the second moment (_M)."""
    p = np.asarray(rays["power"])[:, 0]
    use = p > 0.0
    p = p[use]
    ang = [np.asarray(rays[k])[use] for k in ("aod", "eod", "aoa", "eoa")]
    out = [1e9 * delay_spread(np.asarray(rays["delay"])[use], p)]
    for f in (circular_spread, spread_25996, second_moment_spread):
        out += [f(a, p) for a in ang]
    return out


def prb_carriers(n_prb_total, scs, prbs):
    """Offsets in Hz of the 12 subcarriers of the given PRBs, (len(prbs), 12), relative to the first subcarrier."""
    return (12.0 * np.asarray(prbs)[:, None] + np.arange(12)[None, :]) * scs


def prb_eigenvalues(coeff, delay, carriers):
    """Eigenvalues of the mean Rx covariance matrix in each PRB (the note of Table 7.8-2), in descending order.

    coeff (n_rx, n_tx, n_path) complex, delay the same shape or (n_path,) in s, carriers (n_prb, 12) in Hz.
    Returns (n_prb, n_rx), linear. The Rx side is used because n_rx <= n_tx in every calibration case; the non-zero
    eigenvalues of the Tx side are the same only for a single subcarrier, not for the mean over several."""
    import quadriga_lib as qd
    n_prb, n_sc = carriers.shape
    f = carriers.ravel()
    span = f.max()
    delay = np.broadcast_to(delay, coeff.shape)
    h = qd.channel.freq_response([coeff], [delay], f / span, span)
    h = np.asarray(h[0] if isinstance(h, (list, tuple)) else h)
    h = h.reshape(coeff.shape[0], coeff.shape[1], n_prb, n_sc)
    r = np.einsum("atps,btps->pab", h, h.conj(), optimize=True) / n_sc
    return np.maximum(np.linalg.eigvalsh(r)[:, ::-1], 0.0)


def percentiles(x, pct):
    """Percentiles of the values that are not NaN."""
    x = np.sort(np.asarray(x)[~np.isnan(x)])
    return np.percentile(x, pct) if len(x) else np.full(len(pct), np.nan)


O2_DB_KM = (0.0, 1.0, 2.2, 4.0, 6.6, 9.7, 12.6, 14.6, 15.0, 14.6, 14.3, 10.5, 6.8, 3.9, 1.9, 1.0, 0.0)   # 52 to 68 GHz


def apply_oxygen(rays, fc):
    """Rays with the oxygen loss of eq. (7.6-1) over d3D + c tau (tau_Delta = 0, as get_channels_from_rays with oxygen).

    attach_terminals has no oxygen option; the loss in the ray powers reaches the RSRP and the channels."""
    alpha = np.interp(fc * 1e-9, np.arange(52.0, 69.0), O2_DB_KM)
    d = np.linalg.norm(np.asarray(rays["tx_pos"]) - np.asarray(rays["rx_pos"]))
    loss = 10.0 ** (-1e-4 * alpha * (d + 299792458.0 * np.asarray(rays["delay"])))
    return dict(rays, power=np.asarray(rays["power"]) * loss[:, None])
