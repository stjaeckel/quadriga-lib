# SPDX-License-Identifier: Apache-2.0
# Part of quadriga-lib, see LICENSE for terms.
"""Run calibration cases: python cal_run.py <out folder> <case pattern> [drops] [UTs per drop] [first seed]

The pattern "*" also selects the cases r14_*, which need a library with the old glass loss (report, section 5.2): run
them separately and into a folder of their own. Every case has its own seeds (1 + 1000 * its number in the case list), so that the sampling errors of two cases are
independent. The fields are spatially correlated: more drops reduce the error more than more UTs per drop.
The module quadriga_lib must be importable (PYTHONPATH=<repository>/lib). Each case runs in a process of its own, so
that the peak memory is that of the case, and is written to <out folder>/<case>.npz. Run it with
OMP_WAIT_POLICY=passive and OPENBLAS_NUM_THREADS=1; for timings, see the report."""
import fnmatch
import json
import os
import resource
import subprocess
import sys
import tempfile
import time

import numpy as np

import cal_cases
import cal_lib
import cal_variants

NAN = float("nan")


def set_antennas(qd, L, c, kind, fast=False):
    """Antennas of a case. fast: one port at the BS, enough for the attachment with port 0"""
    if kind in ("large", "inf"):
        if kind == "large":
            L = qd.layout.set_antenna(L, "3GPP", dict(panel=[10, 1, 1, 1], spacing=[0.5], pol=[1, 1], ports=[1, 1],
                                                      steer=[c["tilt"], 0.0], apply_weights=True))
        else:
            L = qd.layout.set_antenna(L, "iso", {})
        return qd.layout.set_antenna(L, "iso", {}, flags=["rx", "evaluate"])
    if kind == "config1":
        bs = dict(panel=[4, 4, 1, 2], spacing=[0.5, 0.5, 2.5, 2.5], pol=[3, 2], ports=[1, 1], steer=[c["tilt"], 0.0],
                  apply_weights=True)
    elif kind == "config2":
        bs = dict(panel=[1, 1], pol=[1, 2]) if fast else dict(panel=[2, 2], pol=[1, 2])
    else:
        bs = dict(panel=[1, 1], pol=[3, 2]) if fast else dict(panel=[8, 16], spacing=[0.5, 0.5], pol=[3, 2])
    L = qd.layout.set_antenna(L, "3GPP", bs)
    if c["ut"] == "B":
        return qd.layout.set_antenna(L, "3GPP-UT", dict(locations=[1, 7, 3, 5]), flags=["rx", "evaluate"])
    return qd.layout.set_antenna(L, "xpol", {}, flags=["rx", "evaluate"])


def make_layout(qd, c, n_total, seed):
    kw = {k: c[k] for k in ("spacing", "grid", "bs", "area") if k in c}
    if "ut" in c:
        kw["ut"] = [NAN, NAN, NAN, 0.0, cal_cases.TILT_UT[c["ut"]]]
    L0 = qd.layout.generate_layout("38.901_" + c["scen"], 0, [c["fc"]], seed=seed, **kw)
    n_cell = len(L0["tx"]["name"])
    n_ut = max(1, round(n_total / n_cell))
    return qd.layout.generate_layout("38.901_" + c["scen"], n_ut, [c["fc"]], seed=seed, **kw)


def run_case(name, c, n_drop, n_total, seed0):
    import quadriga_lib as qd
    kind = c["kind"]
    res, t = {}, {}
    confs = tempfile.TemporaryDirectory()                    # changed scenario files of earlier parameters

    def lap(key, t0):
        t[key] = t.get(key, 0.0) + time.perf_counter() - t0

    def put(key, v):
        res.setdefault(key, []).append(np.asarray(v))

    for drop in range(n_drop):
        t0 = time.perf_counter()
        L = make_layout(qd, c, n_total, seed0 + drop)
        L = set_antennas(qd, L, c, kind, fast=True)
        lap("layout", t0)

        t0 = time.perf_counter()
        if "params" in c:
            L = qd.layout.init_link_states(L, config_dirs=cal_variants.write_confs(qd, confs.name, c["params"], c["fc"] * 1e-9))
            if c["params"] == "2019" and c["scen"] == "InF_DH":
                L = cal_variants.thin_los_dh(L, np.random.default_rng(seed0 + drop))
        else:
            L = qd.layout.init_link_states(L)
        lap("link_states", t0)
        links = L["links"]

        rays = None
        if kind != "large":
            t0 = time.perf_counter()
            rays = qd.layout.generate_rays(L)
            lap("rays", t0)
            if c.get("oxygen"):
                rays = [[cal_lib.apply_oxygen(r, c["fc"]) for r in x] for x in rays]

        t0 = time.perf_counter()
        if kind in ("large", "inf"):
            node, site, gain = qd.layout.attach_terminals(L, rule="large_scale")
        else:
            node, site, gain = qd.layout.attach_terminals(L, rule="rsrp", rays=rays, i_tx_port=0)
        lap("attach", t0)

        t0 = time.perf_counter()
        serving, cl, sir, sinr = cal_lib.geometry(gain, c["tx"], c["bw"])
        if np.any(serving != node):                          # ties only
            assert np.allclose(gain[np.arange(len(node)), node], cl)
        n_ut = len(node)
        link_of = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(links["i_tx"], links["i_rx"]))}
        lk = np.array([link_of[(int(s), u)] for u, s in enumerate(site)])
        put("CL", cl); put("SIR", sir); put("SINR", sinr)
        put("los", links["los"][lk]); put("indoor", links["indoor"][lk])
        put("drop", np.full(n_ut, drop))
        if rays is not None:
            s = np.array([cal_lib.spreads(rays[k][0]) for k in lk])
            for j, key in enumerate(cal_lib.SPREAD_KEYS):
                put(key, s[:, j])
        lap("metrics", t0)

        if kind in ("config2", "config3"):
            t0 = time.perf_counter()
            Ls = set_antennas(qd, L, c, kind)
            Ls["links"] = links
            Ls["pairing"] = np.vstack((site, np.arange(n_ut)))
            chan, index = qd.layout.get_channels_from_rays(Ls, [rays[k] for k in lk], i_link=lk, output="taps",
                                                           flags="nolinkgain")
            lap("channels", t0)
            t0 = time.perf_counter()
            n_prb = int(round(0.9 * c["bw"] / (12 * c["scs"])))
            prbs = np.unique(np.linspace(0, n_prb - 1, 8).round().astype(int))
            car = cal_lib.prb_carriers(n_prb, c["scs"], prbs)
            sv = np.full((n_ut, len(prbs), chan[0]["coeff"][0].shape[0]), np.nan)
            for q in range(index.shape[1]):
                tx, rx = index[0, q], index[1, q]
                if tx == node[rx]:
                    sv[rx] = cal_lib.prb_eigenvalues(chan[q]["coeff"][0], chan[q]["delay"][0], car)
            assert np.all(np.isfinite(sv))
            with np.errstate(divide="ignore"):
                e = 10.0 * np.log10(sv)
            put("SV1", e[:, :, 0].ravel()); put("SV2", e[:, :, -1].ravel()); put("SVR", (e[:, :, 0] - e[:, :, -1]).ravel())
            put("sv_drop", np.full(e[:, :, 0].size, drop))
            lap("eigenvalues", t0)
            del chan
        del rays
    out = {k: np.concatenate(v) for k, v in res.items()}
    info = dict(case=name, n_drop=n_drop, n_ut=int(len(out["CL"])), n_link=int(len(links["i_tx"])), n_cell=int(gain.shape[1]),
                time=t, peak_GB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, version=qd.version(),
                load=open("/proc/loadavg").read().split()[0] if os.path.exists("/proc/loadavg") else "")
    return out, info


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    folder, pattern = sys.argv[1:3]
    opt = [int(v) for v in sys.argv[3:]] + [None] * 3
    n_drop, n_total, seed0 = opt[0] or 40, opt[1] or 570, opt[2]
    all_cases = cal_cases.cases()
    names = [n for n in all_cases if fnmatch.fnmatch(n, pattern)]
    if not names:
        sys.exit("no case matches; cases: " + " ".join(all_cases))
    os.makedirs(folder, exist_ok=True)
    if len(names) > 1:
        seed = [] if seed0 is None else [str(seed0)]
        bad = [n for n in names if subprocess.run([sys.executable, __file__, folder, n, str(n_drop), str(n_total)] + seed).returncode]
        sys.exit("failed: " + " ".join(bad) if bad else 0)
    if seed0 is None:
        seed0 = 1 + 1000 * list(all_cases).index(names[0])
    out, info = run_case(names[0], all_cases[names[0]], n_drop, n_total, seed0)
    np.savez_compressed(os.path.join(folder, names[0] + ".npz"), info=json.dumps(info), **out)
    q = lambda k: np.round(cal_lib.percentiles(out[k], [5, 50, 95]), 2).tolist()
    print(names[0], "UTs", info["n_ut"], {k: q(k) for k in ("CL", "SIR", "SINR", "DS", "ASD", "ZSD", "ASA", "ZSA", "SV1", "SV2", "SVR") if k in out},
          "t", {k: round(v, 1) for k, v in info["time"].items()}, f"peak {info['peak_GB']:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
