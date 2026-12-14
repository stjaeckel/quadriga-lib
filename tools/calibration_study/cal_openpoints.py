# SPDX-License-Identifier: Apache-2.0
# Part of quadriga-lib, see LICENSE for terms.
"""Runs for the open points of section 7 of report.md (configuration 3B, delay-spread groups, InH eigenvalues).

python cal_openpoints.py <out folder> <case pattern> [drops] [UTs per drop]

Variants of a case of cal_cases.py ("base") use the seeds of that case (1 + 1000 * its index), so that they share its
drops and the per-UT differences show the change alone. New cases ("seed_index") use 1 + 1000 * (5000 + k), a range no
case of cal_cases.py reaches. Only what the open points need is computed: coupling gain, SIR, SINR and the spreads of
the serving links (also the delay spread without the LOS ray, path type 0), the PRB eigenvalues where "eig" is set, and the delay spread
weighted by the antenna patterns (BS port 0, all UT ports) where "ds_pattern" is set.
Each case runs in a process of its own and is written to <out folder>/<case>.npz; existing cases are skipped."""
import fnmatch
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

import cal_cases
import cal_lib
import cal_run
import cal_variants

NAN = float("nan")
ISO = [float("inf"), float("inf"), NAN, NAN, 0.0]           # isotropic element (generate_antenna "3GPP-UT" element)


def cases():
    base = cal_cases.cases()
    out = {}

    def var(name, of, **kw):
        out[name] = dict(base[of], base=of, **kw)

    var("op_3B_UMi_base", "full3B_UMi_7")                    # rerun without eigenvalues: pairing check, DS without LOS
    var("op_3B_UMi_isoUT", "full3B_UMi_7", ut_iso=True)      # isotropic elements at the handheld locations 1, 7, 3, 5
    var("op_3B_UMi_mt12", "full3B_UMi_7", bs=[NAN, 12.0])    # 12 degrees mechanical downtilt of all BSs
    var("op_3B_UMa_base", "full3B_UMa_7")
    var("op_3B_SMa1299_base", "full3B_SMa1299_7")
    var("op_3B_SMa1299_flip", "full3B_SMa1299_7", params="flip_sf")
    var("op_3B_SMa1299_zero", "full3B_SMa1299_7", params="zero_sf")
    # delay spread weighted by the antenna patterns (BS port 0, all UT ports) beside the one without patterns; compared
    # within the case only
    var("op_3B_UMi_dspat", "full3B_UMi_7", ds_pattern=True)
    var("op_3B_UMa_dspat", "full3B_UMa_7", ds_pattern=True)
    # configuration 2, InH 6 GHz: half of the UTs with beta = 0 (upright), half with beta = 90 degrees (every other UT)
    for k, (name, of) in enumerate((("op_r14_full2_InH_6_mix", "r14_full2_InH_6"), ("op_full2_InH_6_mix", "full2_InH_6"))):
        out[name] = dict(base[of], beta_mix=True, eig=True, seed_index=k)
    return out


def seed_of(name, c):
    if "seed_index" in c:
        return 1 + 1000 * (5000 + c["seed_index"])
    return 1 + 1000 * list(cal_cases.cases()).index(c["base"])


def run_case(name, c, n_drop, n_total, seed0):
    import quadriga_lib as qd
    res, t = {}, {}
    confs = tempfile.TemporaryDirectory()
    kind = c["kind"]

    def put(key, v):
        res.setdefault(key, []).append(np.asarray(v))

    def lap(key, t0):
        t[key] = t.get(key, 0.0) + time.perf_counter() - t0

    for drop in range(n_drop):
        t0 = time.perf_counter()
        L = cal_run.make_layout(qd, c, n_total, seed0 + drop)
        L = cal_run.set_antennas(qd, L, c, kind, fast=True)
        if c.get("ut_iso"):
            L = qd.layout.set_antenna(L, "3GPP-UT", dict(locations=[1, 7, 3, 5], element=ISO), flags="rx")
        n_ut = L["rx"]["pos"].shape[1]
        beta = np.full(n_ut, cal_cases.TILT_UT[c["ut"]])
        if c.get("beta_mix"):
            beta[1::2] = 0.0
            ori = np.array(L["rx"]["orientation"], dtype=float)
            ori[1] = np.radians(beta)
            L["rx"]["orientation"] = ori
        lap("layout", t0)
        t0 = time.perf_counter()
        if "params" in c:
            L = qd.layout.init_link_states(L, config_dirs=cal_variants.write_confs(qd, confs.name, c["params"], c["fc"] * 1e-9))
        else:
            L = qd.layout.init_link_states(L)
        links = L["links"]
        rays = qd.layout.generate_rays(L)
        lap("rays", t0)
        t0 = time.perf_counter()
        node, site, gain = qd.layout.attach_terminals(L, flags=["rsrp"], rays=rays)
        lap("attach", t0)
        t0 = time.perf_counter()
        _, cl, sir, sinr = cal_lib.geometry(gain, c["tx"], c["bw"])
        link_of = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(links["i_tx"], links["i_rx"]))}
        lk = np.array([link_of[(int(s), u)] for u, s in enumerate(site)])
        put("CL", cl); put("SIR", sir); put("SINR", sinr); put("node", node); put("beta", beta)
        put("los", links["los"][lk]); put("indoor", links["indoor"][lk]); put("drop", np.full(n_ut, drop))
        put("h_ut", L["rx"]["pos"][2])
        srv = [rays[k][0] for k in lk]
        s = cal_lib.ray_spreads(srv)
        for key in cal_lib.SPREAD_KEYS:
            put(key, s[key])
        keep = [np.asarray(r["path_type"]) != 0 for r in srv]
        d = [np.asarray(r["delay"], dtype=float)[m] for r, m in zip(srv, keep)]
        p = [np.asarray(r["power"], dtype=float)[:, 0][m] for r, m in zip(srv, keep)]
        put("DS_noLOS", 1e9 * qd.channel.calc_delay_spread(d, p, threshold_dB=np.inf)[0])
        p_los = np.array([np.sum(np.asarray(r["power"], dtype=float)[:, 0][~m]) / np.sum(np.asarray(r["power"], dtype=float)[:, 0])
                          for r, m in zip(srv, keep)])
        put("P_LOS", p_los)
        lap("metrics", t0)
        if c.get("eig"):
            t0 = time.perf_counter()
            Ls = cal_run.set_antennas(qd, L, c, kind)
            Ls["rx"]["orientation"] = L["rx"]["orientation"]
            Ls["links"] = links
            chan, index = qd.layout.get_channels_from_rays(Ls, [rays[k] for k in lk], i_link=lk, i_tx_node=node,
                                                           flags=["nolinkgain"])
            assert np.array_equal(index[1], np.arange(n_ut)) and np.array_equal(index[0], node)
            n_prb = int(round(0.9 * c["bw"] / (12 * c["scs"])))
            prbs = np.unique(np.linspace(0, n_prb - 1, 8).round().astype(int))
            car = cal_lib.prb_carriers(n_prb, c["scs"], prbs)
            sv = np.full((n_ut, len(prbs), chan[0]["coeff"][0].shape[0]), np.nan)
            for q in range(index.shape[1]):
                sv[index[1, q]] = cal_lib.prb_eigenvalues(chan[q]["coeff"][0], chan[q]["delay"][0], car)
            assert np.all(np.isfinite(sv))
            with np.errstate(divide="ignore"):
                e = 10.0 * np.log10(sv)
            put("SV1", e[:, :, 0].ravel()); put("SV2", e[:, :, -1].ravel()); put("SVR", (e[:, :, 0] - e[:, :, -1]).ravel())
            put("sv_drop", np.full(e[:, :, 0].size, drop)); put("sv_beta", np.repeat(beta, len(prbs)))
            lap("eigenvalues", t0)
            del chan
        if c.get("ds_pattern"):
            t0 = time.perf_counter()
            Ls = cal_run.set_antennas(qd, L, c, kind)
            Ls["rx"]["orientation"] = L["rx"]["orientation"]
            Ls["links"] = links
            chan, index = qd.layout.get_channels_from_rays(Ls, [rays[k] for k in lk], i_link=lk, i_tx_node=node,
                                                           flags=["rays", "nolinkgain"])
            d, p = [None] * n_ut, [None] * n_ut
            for q in range(index.shape[1]):
                co = np.asarray(chan[q]["coeff"][0])         # (n_rx, n_tx, n_path): power of BS port 0, summed over UT ports
                p[index[1, q]] = np.sum(np.abs(co[:, 0, :]) ** 2, axis=0)
                d[index[1, q]] = np.asarray(chan[q]["path_length"][0], dtype=float).ravel() / 299792458.0
            put("DS_pat", 1e9 * qd.channel.calc_delay_spread(d, p, threshold_dB=np.inf)[0])
            lap("ds_pattern", t0)
            del chan
        del rays
    out = {k: np.concatenate(v) for k, v in res.items()}
    info = cal_run.case_info(qd, name, c, n_drop, len(out["CL"]), len(links["i_tx"]), gain.shape[1], t)
    return out, info


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    folder, pattern = sys.argv[1:3]
    opt = [int(v) for v in sys.argv[3:]] + [None] * 2
    n_drop, n_total = opt[0] or 40, opt[1] or 285
    all_cases = cases()
    names = [n for n in all_cases if fnmatch.fnmatch(n, pattern)]
    if not names:
        sys.exit("no case matches; cases: " + " ".join(all_cases))
    os.makedirs(folder, exist_ok=True)
    if len(names) > 1:
        bad = [n for n in names if subprocess.run([sys.executable, __file__, folder, n, str(n_drop), str(n_total)]).returncode]
        sys.exit("failed: " + " ".join(bad) if bad else 0)
    name = names[0]
    if os.path.exists(os.path.join(folder, name + ".npz")):
        return print(name, "exists, skipped", flush=True)
    c = all_cases[name]
    seed0 = seed_of(name, c)
    out, info = run_case(name, c, n_drop, n_total, seed0)
    info.update(seed0=seed0)
    np.savez_compressed(os.path.join(folder, name + ".npz"), info=json.dumps(info), **out)
    q = lambda k: np.round(cal_lib.percentiles(out[k], [5, 50, 95]), 2).tolist()
    print(name, "UTs", info["n_ut"], "seed0", seed0, {k: q(k) for k in ("CL", "SIR", "DS", "DS_noLOS", "ASD", "SV1", "SV2", "SVR") if k in out},
          "t", {k: round(v, 1) for k, v in info["time"].items()}, f"peak {info['peak_GB']:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
