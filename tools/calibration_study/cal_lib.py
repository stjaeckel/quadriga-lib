# SPDX-License-Identifier: Apache-2.0
# Part of quadriga-lib, see LICENSE for terms.
"""Evaluation helpers for the TR 38.901 calibration: geometry, spreads and PRB eigenvalues.

The spreads and eigenvalues come from the library (calc_delay_spread, calc_angular_spread, calc_eigenvalues); this file
only collects the values of the serving links. cal_test.py checks the library functions against direct formulas."""
import numpy as np


def geometry(gain_dB, tx_power_dBm, bandwidth, noise_figure_dB=9.0):
    """Coupling loss, SIR and SINR of the serving cell (Table 7.8-1, metrics 1 and 2), as in the notes of attach_terminals.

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


SPREAD_KEYS = ["DS"] + [m + s for s in ("", "_T", "_M") for m in ("ASD", "ZSD", "ASA", "ZSA")]
DEFINITIONS = {"": "38.901", "_T": "25.996", "_M": "rms"}   # eq. (A-1), TR 25.996, second moment about the circular mean


def spreads(delay, power, aod, eod, aoa, eoa):
    """Spreads of a list of links in the order of SPREAD_KEYS, each (n_link,), without antenna patterns.

    Each input is a list with one array of path values per link (angles in rad, power linear). DS in ns, all paths
    (no threshold); the angular spreads in degrees with eq. (A-1) (no suffix), TR 25.996 (_T) and the second moment (_M)."""
    import quadriga_lib as qd
    out = {"DS": 1e9 * qd.channel.calc_delay_spread(delay, power, threshold_dB=np.inf)[0]}
    for s, definition in DEFINITIONS.items():
        asd, zsd = qd.channel.calc_angular_spread(aod, eod, power, definition=definition)[:2]
        asa, zsa = qd.channel.calc_angular_spread(aoa, eoa, power, definition=definition)[:2]
        out.update({"ASD" + s: np.degrees(asd), "ZSD" + s: np.degrees(zsd), "ASA" + s: np.degrees(asa), "ZSA" + s: np.degrees(zsa)})
    return out


def ray_spreads(rays):
    """spreads() of a list of ray dicts (one per link, first frequency)"""
    get = lambda k: [np.asarray(r[k], dtype=float) for r in rays]
    return spreads(get("delay"), [np.asarray(r["power"], dtype=float)[:, 0] for r in rays], get("aod"), get("eod"), get("aoa"), get("eoa"))


def channel_spreads(chans):
    """spreads() of a list of channels made with the flag "rays" (one path per ray): path gains, delays and angles of the
    paths (delays from the path lengths), so that losses applied by the channel functions (oxygen) are included, but no
    antenna patterns"""
    return spreads([np.asarray(c["path_length"][0], dtype=float) / 299792458.0 for c in chans],
                   [np.asarray(c["path_gain"][0], dtype=float).reshape(-1) for c in chans],
                   *[[np.asarray(c["path_angles"][0], dtype=float)[:, j] for c in chans] for j in range(4)])


def prb_carriers(n_prb_total, scs, prbs):
    """Offsets in Hz of the 12 subcarriers of the given PRBs, (len(prbs), 12), relative to the first subcarrier."""
    return (12.0 * np.asarray(prbs)[:, None] + np.arange(12)[None, :]) * scs


def prb_eigenvalues(coeff, delay, carriers):
    """Eigenvalues of the mean Rx covariance matrix in each PRB (the note of Table 7.8-2), in descending order.

    coeff (n_rx, n_tx, n_path) complex, delay the same shape or (n_path,) in s, carriers (n_prb, 12) in Hz.
    Returns (n_prb, n_rx), linear, from calc_eigenvalues (Rx side, mean of H H^H over the 12 subcarriers)."""
    import quadriga_lib as qd
    f = carriers.ravel()
    span = f.max()
    h = qd.channel.freq_response([coeff], [np.broadcast_to(delay, coeff.shape)], f / span, span)
    return qd.channel.calc_eigenvalues(np.asarray(h), group_size=carriers.shape[1])[:, :, 0].T


def percentiles(x, pct):
    """Percentiles of the values that are not NaN."""
    x = np.sort(np.asarray(x)[~np.isnan(x)])
    return np.percentile(x, pct) if len(x) else np.full(len(pct), np.nan)
