# SPDX-License-Identifier: Apache-2.0
# Part of quadriga-lib, see LICENSE for terms.
"""Large-scale calibration of UMa and UMi from the formulas of TR 38.901 v19.5.0 alone, without the library.

A second implementation to separate errors of the library from differences of the assumptions. Only the propagation
model and the drop are independent; the serving cell, SIR and SINR come from cal_lib.geometry as in the other cases:

    python cal_independent.py [UTs, in blocks of 4000] [option ...]

Options change one assumption at a time: old_glass (L_IRR = 23 + 0.3 f, v14.0.0 to v17.0.0), no_sf (no shadow fading),
no_hE (h_E = 1 m), d2d_min (minimum distance applied to d_2D instead of d_2D-out), sf_o2i_nlos (O2I links with the
outdoor NLOS or LOS shadow fading instead of 7 dB). All random values are independent between links and UTs. The SINR
uses 49 dBm (UMa) and 44 dBm (UMi) and 20 MHz at all frequencies; only the coupling gain and the SIR are reported."""
import sys

import numpy as np

import cal_lib
from cal_refs import PCT

C0 = 299792458.0


def element_gain(az, ze):
    """Table 7.3-1 in dBi, az and ze in degrees, az relative to the boresight"""
    av = -np.minimum(12.0 * ((ze - 90.0) / 65.0) ** 2, 30.0)
    ah = -np.minimum(12.0 * (az / 65.0) ** 2, 30.0)
    return 8.0 - np.minimum(-(av + ah), 30.0)


def column_gain(az, ze, tilt=102.0, m=10, d=0.5):
    """Column of m elements steered to the zenith angle tilt with 1/sqrt(m) weights (eq. 7.3-1)"""
    k = np.arange(m)
    phase = 2.0 * np.pi * d * (np.cos(np.radians(ze))[..., None] - np.cos(np.radians(tilt))) * k
    af = np.abs(np.exp(1j * phase).sum(axis=-1)) ** 2 / m
    return element_gain(az, ze) + 10.0 * np.log10(np.maximum(af, 1e-30))


def sites(isd):
    """19 sites and the wrap-around vectors (0, +-a1, +-a2, +-(a1 - a2))"""
    s = [(q, r) for q in range(-2, 3) for r in range(-2, 3) if max(abs(q), abs(r), abs(q + r)) <= 2]
    pos = np.array([(np.sqrt(3.0) / 2.0 * q * isd, (q / 2.0 + r) * isd) for q, r in s])
    a1 = np.array([np.sqrt(3.0) * isd, 4.0 * isd])
    c, sn = 0.5, np.sqrt(3.0) / 2.0
    a2 = np.array([c * a1[0] - sn * a1[1], sn * a1[0] + c * a1[1]])
    return pos, np.array([0 * a1, a1, -a1, a2, -a2, a1 - a2, a2 - a1])


def p_los(scen, d, h):
    with np.errstate(divide="ignore"):
        if scen == "UMi":
            return np.where(d <= 18.0, 1.0, 18.0 / d + np.exp(-d / 36.0) * (1.0 - 18.0 / d))
        c = np.where(h <= 13.0, 0.0, ((np.maximum(h, 13.0) - 13.0) / 10.0) ** 1.5)
        p = (18.0 / d + np.exp(-d / 63.0) * (1.0 - 18.0 / d)) * (1.0 + c * 1.25 * (d / 100.0) ** 3 * np.exp(-d / 150.0))
        return np.where(d <= 18.0, 1.0, np.minimum(p, 1.0))


def path_loss(scen, los, d2, h_ut, h_bs, f, h_e):
    d3 = np.hypot(d2, h_bs - h_ut)
    d_bp = 4.0 * (h_bs - h_e) * (h_ut - h_e) * f * 1e9 / C0
    lg, dz = np.log10, (h_bs - h_ut) ** 2
    if scen == "UMa":
        pl = np.where(d2 <= d_bp, 28.0 + 22.0 * lg(d3) + 20.0 * lg(f), 28.0 + 40.0 * lg(d3) + 20.0 * lg(f) - 9.0 * lg(d_bp ** 2 + dz))
        n = 13.54 + 39.08 * lg(d3) + 20.0 * lg(f) - 0.6 * (h_ut - 1.5)
    else:
        pl = np.where(d2 <= d_bp, 32.4 + 21.0 * lg(d3) + 20.0 * lg(f), 32.4 + 40.0 * lg(d3) + 20.0 * lg(f) - 9.5 * lg(d_bp ** 2 + dz))
        n = 35.3 * lg(d3) + 22.4 + 21.3 * lg(f) - 0.3 * (h_ut - 1.5)
    return np.where(los, pl, np.maximum(pl, n))


def run(scen, f, n_ut, rng, opt=()):
    isd, h_bs, d_min = (500.0, 25.0, 35.0) if scen == "UMa" else (200.0, 10.0, 10.0)
    pos, wrap = sites(isd)
    n_s = len(pos)
    img = pos[:, None, :] + wrap[None, :, :]
    # UTs uniform over the wrapped cluster: hexagon of a random site, rejected by the minimum distance
    xy, indoor, d_in = np.zeros((0, 2)), np.zeros(0, bool), np.zeros(0)
    while len(xy) < n_ut:
        n = 2 * n_ut
        p = rng.uniform(-isd, isd, (n, 2))
        u = np.array([np.sqrt(3.0) / 2.0, 0.5]), np.array([0.0, 1.0]), np.array([-np.sqrt(3.0) / 2.0, 0.5])
        p = p[np.all([np.abs(p @ v) <= isd / 2.0 for v in u], axis=0)]
        ind = rng.random(len(p)) < 0.8
        d_i = np.where(ind, 25.0 * np.minimum(rng.random(len(p)), rng.random(len(p))), 0.0)
        r = np.hypot(p[:, 0], p[:, 1])
        ok = (r if "d2d_min" in opt else r - d_i) >= d_min
        xy = np.vstack((xy, (p + pos[rng.integers(n_s, size=len(p))])[ok]))
        indoor, d_in = np.r_[indoor, ind[ok]].astype(bool), np.r_[d_in, d_i[ok]]
    xy, indoor, d_in = xy[:n_ut], indoor[:n_ut], d_in[:n_ut]
    n_fl = rng.integers(1, rng.integers(4, 9, n_ut) + 1)
    h = np.where(indoor, 3.0 * (n_fl - 1) + 1.5, 1.5)

    v = xy[:, None, None, :] - img[None]
    d = np.hypot(v[..., 0], v[..., 1])
    k = np.argmin(d, axis=2)
    d2 = np.take_along_axis(d, k[..., None], 2)[..., 0]
    v = np.take_along_axis(v, k[..., None, None], 2)[:, :, 0]
    hh = np.broadcast_to(h[:, None], d2.shape)
    d_out = d2 - d_in[:, None]
    los = rng.random(d2.shape) < p_los(scen, d_out, hh)
    h_e = np.ones(d2.shape)
    if scen == "UMa" and "no_hE" not in opt:
        g = np.where(d2 <= 18.0, 0.0, 1.25 * (d2 / 100.0) ** 3 * np.exp(-d2 / 150.0))
        c = np.where(hh < 13.0, 0.0, ((np.maximum(hh, 13.0) - 13.0) / 10.0) ** 1.5 * g)
        n_e = np.floor((hh - 1.5 - 12.0) / 3.0 + 1e-9) + 1.0
        alt = 12.0 + 3.0 * np.floor(rng.random(d2.shape) * np.maximum(n_e, 1.0))
        h_e = np.where((rng.random(d2.shape) > 1.0 / (1.0 + c)) & (n_e >= 1.0), alt, 1.0)
    pl = path_loss(scen, los, d2, hh, h_bs, f, h_e)

    irr = 23.0 + 0.3 * f if "old_glass" in opt else 25.4 + 0.11 * f
    tw = lambda a, la, b, lb: 5.0 - 10.0 * np.log10(a * 10 ** (-la / 10) + b * 10 ** (-lb / 10))
    low, high = tw(0.3, 2.0 + 0.2 * f, 0.7, 5.0 + 4.0 * f), tw(0.7, irr, 0.3, 5.0 + 4.0 * f)
    is_high = rng.random(n_ut) < 0.5
    o2i = np.where(indoor, np.where(is_high, high + 6.5 * rng.normal(size=n_ut), low + 4.4 * rng.normal(size=n_ut)) + 0.5 * d_in, 0.0)
    s_los, s_nlos = (4.0, 6.0) if scen == "UMa" else (4.0, 7.82)
    sig = np.where(los, s_los, s_nlos)
    if "sf_o2i_nlos" not in opt:
        sig = np.where(indoor[:, None], 7.0, sig)
    sf = 0.0 if "no_sf" in opt else sig * rng.normal(size=d2.shape)
    site_gain = -pl + sf - o2i[:, None]

    az = np.degrees(np.arctan2(v[..., 1], v[..., 0]))
    ze = 90.0 + np.degrees(np.arctan2(h_bs - hh, d2))
    g = np.stack([column_gain((az - b + 180.0) % 360.0 - 180.0, ze) for b in (30.0, 150.0, 270.0)], axis=2)
    gain = (site_gain[..., None] + g).reshape(n_ut, -1)
    return cal_lib.geometry(gain, 49.0 if scen == "UMa" else 44.0, 20e6)


def main():
    n_ut = int(sys.argv[1]) if len(sys.argv) > 1 else 40000
    opt = sys.argv[2:]
    unknown = set(opt) - {"old_glass", "no_sf", "no_hE", "d2d_min", "sf_o2i_nlos"}
    if unknown:
        sys.exit("unknown option: " + " ".join(sorted(unknown)))
    for scen, f in (("UMa", 6.0), ("UMa", 7.0), ("UMa", 30.0), ("UMa", 70.0), ("UMi", 6.0), ("UMi", 7.0), ("UMi", 30.0), ("UMi", 70.0)):
        rng = np.random.default_rng(1)
        r = [run(scen, f, 4000, rng, opt)[1:3] for _ in range(max(n_ut // 4000, 1))]
        cl, sir = np.concatenate([x[0] for x in r]), np.concatenate([x[1] for x in r])
        q = [PCT.index(p) for p in (5, 50, 95)]
        print(f"{scen} {f:4.0f} GHz  CL {np.round(cal_lib.percentiles(cl, PCT)[q], 2)}  SIR {np.round(cal_lib.percentiles(sir, PCT)[q], 2)}  {' '.join(opt)}")


if __name__ == "__main__":
    main()
