# SPDX-License-Identifier: Apache-2.0
# Part of quadriga-lib, see LICENSE for terms.
"""Reference curves of the 3GPP calibration campaigns: reading the workbooks and the published summary.

The package holds only a summary of the results, cal_reference.csv: the minimum, the median and the maximum over the
companies and their number, per metric and percentile, for the curves that a case of cal_cases.py compares with.
Curves with fewer than MIN_SOURCES sources are left out. To
rebuild the file, unpack the documents of SOURCES from https://www.3gpp.org/ftp/tsg_ran/WG1_RL1/ into one folder and run

    python cal_refs.py <folder>          (needs openpyxl)

A company curve is dropped if it has fewer than 95 of the 101 percentiles, is not ascending, or has an impossible sign;
the script prints how many were dropped per metric.
"""
import csv
import glob
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CSV_FILE = os.path.join(HERE, "cal_reference.csv")
PCT = [1] + list(range(5, 100, 5)) + [99]
MIN_SOURCES = 4                                              # with 3, minimum, median and maximum would be all curves

# campaign, file name pattern, kind
SOURCES = [
    ("R1-165974", "Phase1Calibration_*.xlsx", "large"),
    ("R1-2506406", "Calibration_LS_*.xlsx", "large"),
    ("R1-165975", "Phase2Config1*.xlsx", "config1"),
    ("R1-165975", "Phase2Config2*.xlsx", "config2"),
    ("R1-2506406", "Calibration_Full_*.xlsx", "full"),
    ("R1-1909704", "R1-1909704*.xlsx", "inf"),
    ("R1-1700990", "Phase3Oxygen*.xlsx", "oxygen"),
    ("R1-1700990", "Phase3Blockage*.xlsx", "blockage"),            # model A only (the model B sheet has one source)
    ("R1-1700990", "Phase3LargeBwAntenna*.xlsx", "largebw"),
    ("R1-1700990", "Phase3SpatialConsistency*.xlsx", "sc"),        # configuration 2, metrics 1 and 2
    ("R1-2506406", "Calibration_NF_*.xlsx", "nf"),
    ("R1-2506406", "Calibration_SNS_BS_*.xlsx", "sns"),
    ("R1-2506406", "Calibration_SNS_UE_*.xlsx", "sns"),
]
SUFFIX = {"config1": "-Config1", "config2": "-Config2", "oxygen": "-Oxygen", "largebw": "-LargeBW"}
# Feature shifts as differences of two campaigns, per source that is in both (matched by the column name), then the
# minimum, median and maximum over these sources: (campaign, case of the feature, campaign, case without it, metrics).
# The difference also holds every other change of a source's set-up between the two campaigns.
DIFFS = [("R1-1700990", "UMi-60GHz-Oxygen", "R1-165975", "UMi-60GHz-Config1", ("CL", "DS")),
         ("R1-1700990", "Model A UMi-30GHz", "R1-165975", "UMi-30GHz-Config1", ("CL", "ASA")),
         ("R1-2506406", "UMi-7GHz-Config4B-200MHz", "R1-2506406", "UMi-7GHz-Config3B-20MHz", ("CL",)),
         ("R1-2506406", "UMa-7GHz-Config4B-200MHz", "R1-2506406", "UMa-7GHz-Config3B-20MHz", ("CL",)),
         ("R1-2506406", "SMa-7GHz-1299m-Config4B-200MHz", "R1-2506406", "SMa-7GHz-1299m-Config3B-20MHz", ("CL",))]
SC_CSV = os.path.join(HERE, "cal_reference_sc.csv")          # spatial consistency: correlation over distance
SC_METRICS = (("delay", 1, 31), ("AOA", 32, 62), ("LOS", 63, 93), ("H", 94, 123))
SC_DIST = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60]


def metric_name(title):
    t = title.lower()
    m = re.search(r"coupling loss of\s+port\s*(\d+)", t)
    if m:
        return "CL_port" + m.group(1)                     # per UT port (Table 7.8-6C)
    m = re.search(r"ratio of (\d+)(st|nd|rd|th) singular", t)
    if m:
        return "R" + m.group(1)                           # k-th over the largest PRB eigenvalue (Tables 7.8-6A to C)
    if "coupling" in t:
        return "CL"
    if "geometry" in t:
        # "with white noise" and "with noise" are SINR, "without ..." is SIR
        return "SIR" if "without" in t else "SINR"
    if "wideband sir" in t:
        return "SIR"
    if "wideband sinr" in t:
        return "SINR"
    if "delay spread" in t:
        return "DS"
    for m in ("ASD", "ZSD", "ASA", "ZSA"):
        if m.lower() in t:
            return m
    if "ratio" in t:
        return "SVR"
    if "largest" in t or "1st singular" in t:
        return "SV1"
    if "smallest" in t or "2nd singular" in t:
        return "SV2"
    return None


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def clean(metric, cols):
    """Company curves (101, n) -> accepted curves, the number of dropped ones (empty columns are not counted) and the
    column numbers of the accepted ones"""
    out, dropped, kept = [], 0, []
    for k, c in enumerate(cols.T):
        ok = np.isfinite(c)
        if not ok.any() or np.all(c[ok] == 0.0):
            continue                                          # no results
        good = ok.sum() >= 95
        if good:
            c = np.interp(np.arange(101), np.flatnonzero(ok), c[ok])
            tol = 1e-6 * max(1.0, np.abs(c).max())
            good = np.all(np.diff(c) >= -tol) and c[95] > c[5]
            good &= not (metric == "CL" and c[50] > -20.0)
            good &= not (metric == "SIR" and c[50] < -30.0)   # coupling loss in the wrong column (one case)
            good &= not (metric in ("DS", "ASD", "ASA", "ZSD", "ZSA") and c[5] < 0.0)
        if good:
            out.append(c)
            kept.append(k)
        else:
            dropped += 1
    return np.array(out).reshape(-1, 101), dropped, kept


def read_workbook(path, kind):
    """Yields (sheet, metric, title, curves (101, n_column), column names); near-field sheets: sheet with "-Z<distance>"
    appended"""
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    for ws in wb.worksheets:
        if "comment" in ws.title.lower() or (kind == "sc" and ws.title != "Config2-ProcA"):
            continue
        rows = [list(r) for r in ws.iter_rows(min_row=1, max_row=129, values_only=True)]
        n_col = max(len(r) for r in rows)
        rows = [r + [None] * (n_col - len(r)) for r in rows]
        head, title, first = (rows[1], rows[0], 2) if kind == "inf" else (rows[24], rows[27], 28)
        data = np.array([[_num(v) for v in r] for r in rows[first:first + 101]])
        if data.shape[0] < 101:
            continue
        start, dist = 0, ""
        for j, h in enumerate(head):
            if str(h).strip().lower() != "mean":
                continue
            t = " ".join(str(v).strip() for v in title[start:j + 1] if v is not None and str(v).strip())
            for v in rows[25][start:j + 1]:                   # near field: the distance Z of the group, e.g. "Z=10m"
                if kind == "nf" and str(v or "").strip().lower().startswith("z="):
                    dist = "-Z" + str(v).strip()[2:]
            names = [(k, str(head[k] or "").strip().lower()) for k in range(start, j)]
            cols = [k for k, n in names if n and n not in ("percentile", "source")]
            m = metric_name(t)
            if m and cols:
                yield ws.title.strip() + dist, m, t, data[:, cols], [str(head[k]).strip().lower() for k in cols]
            start = j + 1


def wanted():
    """(campaign, case) pairs that a case compares with; near-field cases add "-Z<distance>" to the sheet name"""
    import cal_cases
    return {r for c in cal_cases.cases().values() for r in c["refs"]}


def build(folder):
    rows, want, named = [], wanted(), {}
    pair_keys = {(a, b) for d in DIFFS for a, b in (d[:2], d[2:4])}
    for campaign, pattern, kind in SOURCES:
        files = glob.glob(os.path.join(folder, "**", pattern), recursive=True)
        files = sorted(f for f in files if not os.path.basename(f).startswith("~"))
        if len(files) != 1:
            sys.exit(f"{campaign}: expected one file {pattern}, found {len(files)}")
        for sheet, metric, title, cols, names in read_workbook(files[0], kind):
            curves, dropped, kept = clean(metric, cols)
            case = sheet.strip() + SUFFIX.get(kind, "")
            if (campaign, case) in pair_keys:
                named[campaign, case, metric] = {names[k]: c for k, c in zip(kept, curves)}
            n = len(curves)
            print(f"{campaign:11s} {case:34s} {metric:5s} n={n:2d} dropped={dropped}"
                  + ("" if n < 1 else f"  p50 {np.median(curves[:, 50]):9.3f}  [{curves[:, 50].min():.2f} .. {curves[:, 50].max():.2f}]")
                  + f"  '{title[:44]}'")
            if n < MIN_SOURCES or (campaign, case.split("-Z")[0]) not in want:
                continue
            for stat, f in (("min", np.min), ("median", np.median), ("max", np.max)):
                rows.append([campaign, case, metric, n, stat] + [f"{v:.4g}" for v in f(curves[:, PCT], axis=0)])
    for ca, a, cb, b, metrics in DIFFS:
        for metric in metrics:
            x, y = named.get((ca, a, metric), {}), named.get((cb, b, metric), {})
            d = np.array([x[s] - y[s] for s in sorted(set(x) & set(y))]).reshape(-1, 101)
            print(f"{ca} {a} minus {cb} {b} {metric}: n={len(d)}")
            if len(d) >= MIN_SOURCES:
                for stat, f in (("min", np.min), ("median", np.median), ("max", np.max)):
                    rows.append([f"{ca}-{cb}", f"{a} minus {b}", metric, len(d), stat] + [f"{v:.4g}" for v in f(d[:, PCT], axis=0)])
    with open(CSV_FILE, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["campaign", "case", "metric", "n_sources", "statistic"] + [f"p{p}" for p in PCT])
        w.writerows(rows)
    print(len(rows), "rows,", os.path.getsize(CSV_FILE) // 1024, "KB")
    build_sc(folder)


def build_sc(folder):
    """Cross-correlation coefficients over the distance of the UT pair (Table 7.8-5, configuration 1, metrics 3 to 6)"""
    import openpyxl
    path = glob.glob(os.path.join(folder, "**", "Phase3SpatialConsistency*.xlsx"), recursive=True)
    if len(path) != 1:
        sys.exit("expected one file Phase3SpatialConsistency*.xlsx")
    ws = openpyxl.load_workbook(path[0], read_only=True, data_only=True)["Config1 (metric 3-6)"]
    data = [list(r) + [None] * 130 for r in ws.iter_rows(min_row=29, max_row=100, values_only=True)]
    data = {int(_num(r[0])): r for r in data if np.isfinite(_num(r[0]))}
    with open(SC_CSV, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["campaign", "metric", "distance_m", "min", "median", "max", "n_sources"])
        for m, a, b in SC_METRICS:
            for d in SC_DIST:
                v = np.array([_num(x) for x in data[d][a:b]])
                v = v[np.isfinite(v) & (v != 0.0)] / 100.0
                if len(v) >= MIN_SOURCES:
                    w.writerow(["R1-1700990", m, d] + [f"{x:.3g}" for x in (v.min(), np.median(v), v.max())] + [len(v)])


def load_sc():
    """Metric -> array (n, 4): distance, minimum, median, maximum"""
    out = {}
    with open(SC_CSV, newline="") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["metric"], []).append([float(r[k]) for k in ("distance_m", "min", "median", "max")])
    return {k: np.array(v) for k, v in out.items()}


def load():
    """Summary as a dict (campaign, case, metric) -> {n, min, median, max}, curves at the percentiles PCT"""
    out = {}
    with open(CSV_FILE, newline="") as f:
        for r in csv.DictReader(f):
            e = out.setdefault((r["campaign"], r["case"], r["metric"]), dict(n=int(r["n_sources"])))
            e[r["statistic"]] = np.array([float(r[f"p{p}"]) for p in PCT])
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    build(sys.argv[1])
