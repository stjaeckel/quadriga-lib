# SPDX-License-Identifier: Apache-2.0
# Part of quadriga-lib, see LICENSE for terms.
"""Compare the results with the reference: python cal_report.py <results folder> [<folder> ...] [-o <output folder>]

Reads the .npz files that cal_run.py and cal_openpoints.py write; results of the same case in a later folder replace
earlier ones. Writes
  cal_results.csv  percentiles of every reported metric of every case and, at p5, p50 and p95, their standard error
                   from the scatter between the drops (near field: one metric per distance, e.g. R3_Z10)
  comparison.md    (1) every comparison of a median with the reference; (2) every feature pair (off / on) and every
                   variant of an open point as a paired difference of the medians
and prints the summary. The files in this folder are replaced: use -o for trial runs, and at least two drops.
cal_figures.py draws the figures from the CSV files."""
import csv
import fnmatch
import json
import os
import sys

import numpy as np

import cal_cases
import cal_lib
from cal_refs import HERE, PCT, load

METRICS = ["CL", "SIR", "SINR", "DS", "ASD", "ZSD", "ASA", "ZSA", "SV1", "SV2", "SVR"]
DB = {"CL", "SIR", "SINR", "SV1", "SV2", "SVR", "SV1_60k"}
BAND = [i for i, p in enumerate(PCT) if 5 <= p <= 95]
I50 = PCT.index(50)
TOL_DB, TOL_REL = 1.0, 0.10
NF_LABEL = ["10m", "30m", "50m", "100m"]                     # near-field sheets of the workbook, in the order of "dist"


def is_db(metric):
    return metric in DB or metric.startswith(("CL_port", "R"))


def reported_metrics(kind, c=None):
    """Metrics that the TR asks for (features: those of their table)"""
    full = ["CL", "SIR", "SINR", "DS", "ASD", "ZSD", "ASA", "ZSA"]
    out = {"large": ["CL", "SIR", "SINR"], "config1": full, "inf": full, "config2": ["CL", "SIR", "SV1", "SV2", "SVR"],
           "config3": full[:2] + full[3:] + ["SV1", "SV2", "SVR"], "config4": full + ["SV1", "SV2", "SVR"]}.get(kind)
    if out is not None or c is None:
        return out or []
    if kind == "call":
        return ["CL", "SIR", "SINR", "DS", "ASA"] + (["SV1", "SV1_60k"] if c["bw"] > 1e9 else [])
    if kind == "pipe":
        n = len(c["locations"])
        return ["CL", "SIR", "SINR"] + [f"CL_port{k}" for k in c["locations"]] + [f"R{k}" for k in range(2, n + 1)]
    if kind == "nf":
        return [f"R{k}_Z{z:g}" for z in c["dist"] for k in (2, 3, 4)]
    return []


def stored_key(kind, metric):
    """Clause 7.8.2 asks for the TR 25.996 angular spread (also used for the features), clause 7.8.4 for eq. (A-1)"""
    return metric + "_T" if kind.startswith(("config", "call")) and metric in ("ASD", "ZSD", "ASA", "ZSA") else metric


def values(d, kind, metric, c):
    """Values and drop numbers of a metric"""
    if metric.startswith("CL_port"):
        return d["CL_port"][:, c["locations"].index(int(metric[7:]))], d["drop"]
    if "_Z" in metric and kind == "nf":
        m, z = metric.split("_Z")
        sel = d["Z"] == float(z)
        return d[m][sel], d["sv_drop"][sel]
    key = stored_key(kind, metric)
    if key.startswith(("SV", "R")) and key[1:].isdigit() or key.startswith("SV"):
        return d[key], d["sv_drop"]
    return d[key], d["drop"]


def curve(x, drop):
    """Percentiles over all samples (infinite values, e.g. the SIR without interference, are left out) and their
    standard error from the scatter between the drops, NaN with one drop"""
    x = np.where(np.isfinite(x), x, np.nan)
    per = np.array([cal_lib.percentiles(x[drop == k], PCT) for k in np.unique(drop)])
    err = per.std(axis=0, ddof=1) / np.sqrt(len(per)) if len(per) > 1 else np.full(len(PCT), np.nan)
    return cal_lib.percentiles(x, PCT), err


def ref_of(ref, c, metric):
    """(campaign, case) of the reference curves of a metric"""
    out = []
    for campaign, case in c["refs"]:
        m = metric
        if c["kind"] == "nf":
            m, z = metric.split("_Z")
            case = f"{case}-Z{NF_LABEL[c['dist'].index(float(z))]}"
        m = "SV1" if m == "SV1_60k" else m
        if (campaign, case, m) in ref:
            out.append((campaign, case, m))
    return out


def all_cases():
    out = dict(cal_cases.cases())
    try:
        import cal_openpoints
        out.update(cal_openpoints.cases())
    except ImportError:
        pass
    return out


def open_metrics(c):
    m = ["CL", "SIR", "SINR", "DS", "DS_noLOS", "ASD", "ASA"] + (["DS_pat"] if c.get("ds_pattern") else [])
    return m + (["SV1", "SV2", "SVR", "SV2_beta0", "SV2_beta90"] if c.get("eig") else [])


def load_case(folders, name):
    f = [p for p in (os.path.join(d, name + ".npz") for d in folders) if os.path.exists(p)]
    if not f:
        return None, None
    d = dict(np.load(f[-1]))
    return d, json.loads(str(d.pop("info")))


def compare(folders):
    ref, cases = load(), all_cases()
    res, rows, infos, data = {}, [], {}, {}
    for name, c in cases.items():
        d, info = load_case(folders, name)
        if d is None:
            continue
        infos[name], data[name] = info, d
        is_op = name.startswith("op_")
        for m in (open_metrics(c) if is_op else reported_metrics(c["kind"], c)):
            if is_op:
                if m.startswith("SV2_beta"):
                    sel = d["sv_beta"] == float(m[8:])
                    x, drop = d["SV2"][sel], d["sv_drop"][sel]
                else:
                    x, drop = d[stored_key("config", m) if m in ("ASD", "ASA") else m], d["sv_drop" if m.startswith("SV") else "drop"]
            else:
                x, drop = values(d, c["kind"], m, c)
            x, err = curve(x, drop)
            res[name, m] = (x, err)
            if is_op or (c.get("feature") is None and c.get("seed_from") is None and name.endswith("_off")):
                continue                                     # only the "on" case of a pair is compared with the source
            for campaign, case, rm in ref_of(ref, c, m):
                r = ref[campaign, case, rm]
                inside = (x >= r["min"]) & (x <= r["max"])
                delta = x[I50] - r["median"][I50]
                rel = delta if is_db(m) else delta / r["median"][I50]
                ok50 = abs(rel) <= (TOL_DB if is_db(m) else TOL_REL)
                rows.append(dict(case=name, campaign=campaign, ref_case=case, metric=m, n=r["n"], lib=x, err=err, ref=r,
                                 delta=delta, rel=rel, ok50=bool(ok50), inside=int(inside[BAND].sum()), in50=bool(inside[I50])))
    return res, rows, infos, data


def median_se(x, drop):
    x, drop = np.asarray(x), np.asarray(drop)
    ok = np.isfinite(x)
    x, drop = x[ok], drop[ok]
    per = np.array([np.median(x[drop == k]) for k in np.unique(drop)])
    return np.median(x), (per.std(ddof=1) / np.sqrt(len(per)) if len(per) > 1 else np.nan), dict(zip(np.unique(drop), per))


def paired(a, b):
    """Median of b minus median of a, and the standard error of the per-drop differences of the medians"""
    ma, _, pa = median_se(*a)
    mb, _, pb = median_se(*b)
    d = np.array([pb[k] - pa[k] for k in pa if k in pb])
    return mb - ma, (d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan)


def pairs(cases):
    """(label, base case, other case): feature pairs (off, on) and open-point variants (base, variant)"""
    out = []
    for name, c in cases.items():
        if c.get("seed_from"):
            out.append((name[:-3], c["seed_from"], name))
        elif name.startswith("op_") and "base" in c and not name.endswith("_base") and not c.get("ds_pattern"):
            base = [n for n, b in cases.items() if n.startswith("op_") and n.endswith("_base") and b.get("base") == c["base"]]
            out += [(name, base[0], name)] if base else []
    return out


def pair_rows(data, cases, ref):
    rows = []
    for label, a, b in pairs(cases):
        if a not in data or b not in data:
            continue
        c = cases[b]
        metrics = open_metrics(c) if b.startswith("op_") else reported_metrics(c["kind"], c)
        for m in metrics:
            if b.startswith("op_"):
                key = stored_key("config", m) if m in ("ASD", "ASA") else m
                if key not in data[b]:
                    continue
                va, vb = (data[a][key], data[a]["drop"]), (data[b][key], data[b]["drop"])
            else:
                va, vb = values(data[a], c["kind"], m, c), values(data[b], c["kind"], m, c)
            (ma, sa, _), (mb, sb, _) = median_se(*va), median_se(*vb)
            dm, ds = paired(va, vb)
            rd = None                                        # shift of the same sources between two campaigns
            for campaign, case in c["refs"]:
                for (rc, rcase, rm), r in ref.items():
                    if rc.startswith(campaign + "-") and rcase.startswith(case + " minus ") and rm == m:
                        rd = r
            rows.append(dict(label=label, metric=m, off=(ma, sa), on=(mb, sb), diff=(dm, ds), ref_diff=rd))
    for name, d in data.items():                             # delay spread without the LOS ray / with the patterns, same rays
        for key, what in (("DS_noLOS", "LOS ray removed"), ("DS_pat", "antenna patterns")):
            if name.startswith("op_") and key in d and not (key == "DS_noLOS" and "DS_pat" in d):
                va, vb = (d["DS"], d["drop"]), (d[key], d["drop"])
                (ma, sa, _), (mb, sb, _) = median_se(*va), median_se(*vb)
                rows.append(dict(label=f"{name} ({what})", metric="DS", off=(ma, sa), on=(mb, sb), diff=paired(va, vb), ref_diff=None))
    return rows


def write_tables(res, rows, folder=HERE, prow=()):
    with open(os.path.join(folder, "cal_results.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["case", "metric", "statistic"] + [f"p{p}" for p in PCT])
        for (name, m), (x, err) in res.items():
            w.writerow([name, m, "value"] + [f"{v:.4g}" for v in x])
            w.writerow([name, m, "std_error"] + [f"{v:.2g}" if p in (5, 50, 95) else "" for p, v in zip(PCT, err)])
    lines = ["# All comparisons with the reference", "",
             "Generated by `cal_report.py`; the metrics, the tolerance and the cases are explained in [report.md](report.md).", "",
             "CL: coupling gain in dB (the negative coupling loss; CL_port: per UT port). SIR, SINR in dB. DS: delay spread in ns. "
             "ASD, ASA, ZSD, ZSA: azimuth and zenith angular spreads of departure and arrival in degrees. SV1, SV2, SVR: largest "
             "and smallest eigenvalue of the PRB covariance matrix and their ratio in dB; Rk: eigenvalue k over the largest in "
             "dB (_Z: distance in m). Reference: median, minimum and maximum over the sources at each percentile.", "",
             "## 1. Medians against the sources", "",
             "| Case | Reference (sources) | Metric | Library p50 | Reference p50: median [min .. max] | Difference (std. error) "
             "| Within tolerance | Percentiles 5 to 95 in the range |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        q = r["ref"]
        db = is_db(r["metric"])
        unit = f"{r['delta']:+.2f}" if db else f"{100 * r['rel']:+.1f} %"
        e = r["err"][I50] if db else 100 * r["err"][I50] / q["median"][I50]
        lines.append(f"| {r['case']} | {r['campaign']} ({r['n']}) | {r['metric']} | {r['lib'][I50]:.4g} | "
                     f"{q['median'][I50]:.4g} [{q['min'][I50]:.4g} .. {q['max'][I50]:.4g}] | {unit} ({e:.2f}) | "
                     f"{'yes' if r['ok50'] else 'no'} | {r['inside']}/{len(BAND)} |")
    lines += ["", "## 2. Paired differences", "",
              "Feature pairs (off, on) and open-point variants (base, variant) share their seeds, so their drops, link states and "
              "rays are the same and only the change differs (the serving sector can change). Medians with the standard error "
              "from the scatter of the per-drop medians; the difference with the standard error of the per-drop differences. "
              "Reference shift: the same metric in two campaigns, per source that took part in both, as median [minimum .. "
              "maximum] (number of sources).", "",
              "| Pair | Metric | Off / base (std. error) | On / variant (std. error) | Difference (std. error) | Reference shift |",
              "|---|---|---|---|---|---|"]
    for r in prow:
        q = r["ref_diff"]
        rs = f"{q['median'][I50]:.4g} [{q['min'][I50]:.4g} .. {q['max'][I50]:.4g}] ({q['n']})" if q else "–"
        lines.append(f"| {r['label']} | {r['metric']} | {r['off'][0]:.4g} ({r['off'][1]:.2g}) | {r['on'][0]:.4g} ({r['on'][1]:.2g}) | "
                     f"{r['diff'][0]:+.3g} ({r['diff'][1]:.2g}) | {rs} |")
    with open(os.path.join(folder, "comparison.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return lines


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    arg, out = sys.argv[1:], HERE
    if "-o" in arg:
        k = arg.index("-o")
        out, arg = arg[k + 1], arg[:k] + arg[k + 2:]
    res, rows, infos, data = compare(arg)
    prow = pair_rows(data, all_cases(), load())
    write_tables(res, rows, out, prow)
    commits = sorted({i.get("commit", "?") for i in infos.values()})
    print(f"{len(infos)} cases, library commit(s): {' '.join(commits)}")
    for r in rows:
        d = f"{r['delta']:+7.2f} dB" if is_db(r["metric"]) else f"{100 * r['rel']:+7.1f} % "
        print(f"{r['case']:20s} {r['campaign']:10s} {r['metric']:8s} lib {r['lib'][I50]:8.2f} ref {r['ref']['median'][I50]:8.2f} "
              f"[{r['ref']['min'][I50]:8.2f} {r['ref']['max'][I50]:8.2f}] {d} se {r['err'][I50]:.2f} {'ok ' if r['ok50'] else '-- '} "
              f"{'in ' if r['in50'] else 'OUT'} {r['inside']:2d}/{len(BAND)}")


if __name__ == "__main__":
    main()
