# SPDX-License-Identifier: Apache-2.0
# Part of quadriga-lib, see LICENSE for terms.
"""Spatial consistency, configuration 1 of TR 38.901 Table 7.8-5:

    python cal_sc.py [drops] [UTs] [first seed] [output file]

Runs three UT settings: "random", the random heading and beta = 90 degrees of the calibration; "fixed", beta = 90 degrees
and the same heading for all UTs; "upright", beta = 0 and a random heading. The last two are not in the TR. The output
file (default: cal_results_sc.csv) is written at the end. Only the channel response depends on the setting.

UMi at 30 GHz, one site with three sectors, all UTs indoor on the first floor. Cross-correlation over the distance of the
two UTs of a pair of the delay (metric 3) and AOA (4) of the third cluster, of the LOS state (5) and of the narrowband
channel between BS port 0 and the first UT antenna (6), as in note 1 of the table: all pairs of a drop, pooled over the
drops in 1 m wide bins.

The third cluster is taken in two ways: the cluster with the third smallest delay (the order of step 5) and the third
cluster slot (its identity under spatial consistency). Metric 6 is computed without link gain in two forms:
"H", the library default, where every path has the phase -2 pi d / lambda of its length d; "H_recipe", the recipe of the
library docs for metric 6 (gbsm_channel, notes on spatial consistency): the NLOS paths multiplied by exp(+j 2 pi d /
lambda), which leaves them their initial phase as in eq. (7.5-22), and the LOS path unchanged (eq. 7.5-29). AOA is in
degrees in (-180, 180], not unwrapped, as note 1 treats it as a real number. AOA_slot_circ, the correlation of exp(j AOA), shows the effect of the jump at 180 degrees."""
import csv
import os
import sys

import numpy as np

import cal_cases
import cal_run
from cal_refs import HERE

NAN, C0 = float("nan"), 299792458.0
BINS = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60]
KEYS = ["delay_sorted", "delay_slot", "AOA_sorted", "AOA_slot", "AOA_slot_circ", "LOS", "H", "H_recipe"]


def third_cluster(rays, n_ray=20):
    """Delay in ns and AOA in degrees of the third cluster, by delay and by slot. Row 0 is the LOS path, followed by
    20 rows per cluster; the delay of a cluster is that of its first sub-cluster (the smallest)."""
    d = np.asarray(rays["delay"])[1:].reshape(-1, n_ray).min(axis=1)
    a = np.exp(1j * np.asarray(rays["aoa"])[1:]).reshape(-1, n_ray).mean(axis=1)
    a = np.degrees(np.angle(a))
    k = np.argsort(d)[2]
    return d[k] * 1e9, d[2] * 1e9, a[k], a[2]


def run(n_drop, n_ut, seed0, setting="random"):
    import quadriga_lib as qd
    c = dict(cal_cases.cases()["full1_UMi_30"])
    S = {k: np.zeros((len(BINS), 6), complex) for k in KEYS}  # n, sum x, sum y, sum x y*, sum |x|^2, sum |y|^2
    for drop in range(n_drop):
        L = qd.layout.generate_layout("UMi", center_freq=[c["fc"]], n_ut=n_ut // 3, grid=[0.0], indoor=[1.0, 1.0, 1.0, NAN],
                                      ut=[NAN, NAN, NAN, 0.0, 0.0 if setting == "upright" else 90.0] + ([0.0] if setting == "fixed" else []),
                                      seed=seed0 + drop)
        L = cal_run.set_antennas(qd, L, c, "config1")
        L = qd.layout.init_link_states(L)
        rays = qd.layout.generate_rays(L)
        links = L["links"]
        order = np.argsort(links["i_rx"])
        x = np.array([third_cluster(rays[k][0]) for k in order])
        node, _, _ = qd.layout.attach_terminals(L, flags="rsrp", rays=rays)
        chan, index = qd.layout.get_channels_from_rays(L, rays, flags=["rays", "nolinkgain"], i_tx_node=node)
        n = len(node)
        h = np.zeros((2, n), complex)
        lam = C0 / c["fc"]
        for q in range(index.shape[1]):
            co, rx = chan[q]["coeff"][0][0, 0], int(index[1, q])
            r = rays[int(index[3, q])][0]                       # the channel keeps the LOS row and the rays with power
            keep = np.asarray(r["power"]).reshape(len(r["path_type"]), -1).sum(axis=1) > 0
            keep[0] = True
            nlos = np.asarray(r["path_type"])[keep] != 0
            assert nlos.size == co.size and not nlos[0]
            h[0, rx] = co.sum()
            h[1, rx] = np.sum(co * np.where(nlos, np.exp(2j * np.pi * np.asarray(chan[q]["path_length"][0]) / lam), 1.0))
        val = dict(delay_sorted=x[:, 0], delay_slot=x[:, 1], AOA_sorted=x[:, 2], AOA_slot=x[:, 3],
                   AOA_slot_circ=np.exp(1j * np.radians(x[:, 3])),
                   LOS=(np.asarray(links["los"])[order] != 0).astype(float), H=h[0], H_recipe=h[1])
        pos = np.asarray(L["rx"]["pos"])[:2]
        i, j = np.triu_indices(n, 1)
        dist = np.hypot(pos[0, i] - pos[0, j], pos[1, i] - pos[1, j])
        for b, d in enumerate(BINS):
            m = (dist < 0.5) if d == 0 else (dist >= d - 0.5) & (dist < d + 0.5)
            if not m.any():
                continue
            for k in KEYS:
                u, v = val[k][i[m]], val[k][j[m]]
                u, v = np.concatenate((u, v)), np.concatenate((v, u))   # both orders of a pair
                S[k][b] += [len(u), u.sum(), v.sum(), np.vdot(v, u), np.sum(np.abs(u) ** 2), np.sum(np.abs(v) ** 2)]
    out = {}
    for k in KEYS:
        n, sx, sy, sxy, sxx, syy = [S[k][:, q] for q in range(6)]
        with np.errstate(invalid="ignore", divide="ignore"):
            r = (sxy / n - sx / n * np.conj(sy / n)) / np.sqrt((sxx / n - np.abs(sx / n) ** 2) * (syy / n - np.abs(sy / n) ** 2))
        out[k] = np.abs(r) if k.startswith("H") else r.real
    out["n_pair"] = S["LOS"][:, 0].real / 2
    return out


if __name__ == "__main__":
    arg = [int(v) for v in sys.argv[1:4]] + [None] * 3
    path = sys.argv[4] if len(sys.argv) > 4 else os.path.join(HERE, "cal_results_sc.csv")
    rows = []
    for setting in ("random", "fixed", "upright"):
        res = run(arg[0] or 100, arg[1] or 600, 1 if arg[2] is None else arg[2], setting)
        for k, v in res.items():
            print(f"{setting:8s} {k:16s}", " ".join(f"{x:8.3f}" if k != "n_pair" else f"{x:8.0f}" for x in v))
            if setting == "random" or k.startswith("H"):
                rows += [[setting, k, d, f"{x:.4g}"] for d, x in zip(BINS, v)]
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["setting", "metric", "distance_m", "value"])
        w.writerows(rows)
