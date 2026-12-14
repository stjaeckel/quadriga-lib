# SPDX-License-Identifier: Apache-2.0
# Part of quadriga-lib, see LICENSE for terms.
"""Draw the figures of the report from cal_results.csv, cal_results_sc.csv and the reference files:

    python cal_figures.py [folder]          (default: this folder; the folder holds the two result files)"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, NullLocator
from PIL import Image

import cal_cases
from cal_refs import HERE, PCT, load, load_sc

OUT = sys.argv[1] if len(sys.argv) > 1 else HERE
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
LIB, NEW, OLD, VAR = "#257de0", "#f47230", "#666666", "#00b894"
LABEL = dict(CL_port="Coupling gain of a UT port [dB]", R="Eigenvalue ratio [dB]", CL="Coupling gain [dB]", SIR="SIR [dB]", SINR="SINR [dB]", DS="Delay spread [ns]", ASD="ASD [deg]", ZSD="ZSD [deg]",
             ASA="ASA [deg]", ZSA="ZSA [deg]", SV1="Largest eigenvalue [dB]", SV2="Smallest eigenvalue [dB]", SVR="Eigenvalue ratio [dB]")
LOG = {"DS", "ASD", "ZSD", "ASA", "ZSA"}
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6})


def results(path=os.path.join(OUT, "cal_results.csv")):
    out = {}
    if os.path.exists(path):
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                out.setdefault((r["case"], r["metric"]), {})[r["statistic"]] = np.array([float(r[f"p{p}"] or "nan") for p in PCT])
    return out


def panel(ax, res, ref, case, metric, cases, title=None, variants=(), label="quadriga-lib"):
    """CDF of one metric: range and median of the sources, the library and optional variants [(case, label)]"""
    c = cases[case]
    for campaign, key in c["refs"]:
        r = ref.get((campaign, key, "SV1" if metric == "SV1_60k" else metric))
        if r is None:
            continue
        col, ls = (OLD, (0, (4, 2))) if campaign != "R1-2506406" else (NEW, (0, (1, 1.2)))
        ax.fill_betweenx(PCT, r["min"], r["max"], color=col, alpha=0.16, linewidth=0)
        ax.plot(r["median"], PCT, color=col, ls=ls, lw=1.6, label=f"{campaign}, median and range ({r['n']} sources)")
    for v, vlabel in variants:
        if (v, metric) in res:
            ax.plot(res[v, metric]["value"], PCT, color=VAR, ls="-.", lw=1.6, label=vlabel)
    if (case, metric) in res:
        ax.plot(res[case, metric]["value"], PCT, color=LIB, lw=1.8, label=label)
    ax.set_xscale("log" if metric in LOG else "linear")
    # Limits from the medians and the library: the range of the sources can have very long tails
    x = np.concatenate([ln.get_xdata() for ln in ax.get_lines()])
    if metric in LOG:
        lo, hi = x.min() / 1.15, x.max() * 1.15
        ax.xaxis.set_major_locator(LogLocator(subs=(1.0,) if hi / lo > 60 else (1.0, 3.0) if hi / lo > 12 else (1.0, 2.0, 5.0)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_minor_formatter(NullFormatter())
    else:
        pad = 0.04 * (x.max() - x.min())
        lo, hi = x.min() - pad, x.max() + pad
    ax.set_xlim(lo, hi)
    ax.set_xlabel(LABEL.get(metric) or (LABEL["CL_port"] if metric.startswith("CL_port") else f"{metric}: eigenvalue ratio [dB]"))
    ax.set_ylim(0, 100)
    ax.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, fontsize=8.5, loc="left")


def grid_figure(name, rows, metrics, res, ref, cases, variants=None, size=(2.1, 1.75), label="quadriga-lib"):
    """rows: list of (case, row title); one column per metric"""
    if not all(any((c, m) in res for m in metrics) for c, _ in rows):
        print("skipped", name)
        return
    fig, ax = plt.subplots(len(rows), len(metrics), figsize=(size[0] * len(metrics), size[1] * len(rows) + 0.4), squeeze=False)
    for i, (case, title) in enumerate(rows):
        for j, m in enumerate(metrics):
            panel(ax[i][j], res, ref, case, m, cases, title if j == 0 else None, (variants or {}).get(case, ()), label)
            if j == 0:
                ax[i][j].set_ylabel("CDF [%]")
            else:
                ax[i][j].set_yticklabels([])
    handles = {}
    for a in fig.axes:
        for h, l in zip(*a.get_legend_handles_labels()):
            handles.setdefault(l.split(" (")[0], h)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.28 / fig.get_figheight()))
    fig.legend(handles.values(), handles.keys(), loc="upper center", ncol=4, frameon=False, fontsize=8)
    save(fig, name)


def save(fig, name):
    """Write a figure with a palette of 16 colors, about a third of the size"""
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=85)
    plt.close(fig)
    with Image.open(path) as im:
        im = im.convert("RGB").quantize(16, dither=Image.Dither.NONE)
    im.save(path, optimize=True)
    print(name, os.path.getsize(path) // 1024, "KB")


def sc_figure(name="fig_spatial_consistency.png", path=os.path.join(OUT, "cal_results_sc.csv")):
    """Cross-correlation over the distance: ranges and medians of the sources and the variants of the library"""
    if not os.path.exists(path):
        return print("skipped", name)
    res, ref = {}, load_sc()
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            res.setdefault((r["setting"], r["metric"]), []).append((float(r["distance_m"]), float(r["value"])))
    panels = [("delay", "Delay of cluster 3", [("random", "delay_slot", LIB, "-", "library, cluster slot"),
                                                 ("random", "delay_sorted", VAR, "-.", "library, sorted by delay")]),
              ("AOA", "AOA of cluster 3", [("random", "AOA_slot", LIB, "-", "library, cluster slot"),
                                             ("random", "AOA_sorted", VAR, "-.", "library, sorted by delay"),
                                             ("random", "AOA_slot_circ", NEW, "--", "library, slot, circular")]),
              ("LOS", "LOS state", [("random", "LOS", LIB, "-", "library")]),
              ("H", "Channel response", [("random", "H", LIB, "-", "library"), ("random", "H_recipe", VAR, "-.", "recipe for metric 6"),
                                         ("fixed", "H_recipe", NEW, "--", "same heading, recipe"),
                                         ("upright", "H_recipe", "#6a4ce2", ":", "upright, random heading, recipe")])]
    fig, ax = plt.subplots(1, 4, figsize=(11.5, 3.9))
    for a, (m, title, curves) in zip(ax, panels):
        d, lo, med, hi = ref[m].T
        a.fill_between(d, lo, hi, color=OLD, alpha=0.16, linewidth=0)
        a.plot(d, med, color=OLD, ls=(0, (4, 2)), lw=1.6, label="R1-1700990, median and range")
        for heading, key, col, ls, label in curves:
            v = np.array(res[heading, key])
            a.plot(v[:, 0], v[:, 1], color=col, ls=ls, lw=1.7, label=label)
        a.set(xlim=(0, 40), ylim=(-0.1, 1.02), xlabel="Distance of the UTs [m]")
        a.set_title(title, fontsize=8.5, loc="left")
        a.grid(True, color=GRID, lw=0.5)
        a.legend(frameon=False, fontsize=6.8, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    ax[0].set_ylabel("Cross-correlation")
    fig.tight_layout()
    save(fig, name)


def feature_figure(name, res, ref, cases):
    """Feature pairs: CDF of the case with the feature (on) and without it (off, same drops) against the sources"""
    rows = [[("feat_o2_UMi_60", "CL", "Oxygen, UMi 60 GHz"), ("feat_o2_UMi_60", "DS", ""), ("feat_blockA_UMi_30", "CL", "Blockage A, UMi 30 GHz"),
             ("feat_blockA_UMi_30", "ASA", "")],
            [("feat_grip_UMi_7", "CL_port1", "Grip, config A, port 1"), ("feat_grip_UMi_7", "CL_port5", "Grip, config A, port 5"),
             ("feat_grip_UMi_7", "R4", "Grip, config A"), ("feat_lb_UMi_30", "SV1", "Large bandwidth, UMi 30 GHz")],
            [("feat_sns_UMi_7", "CL", "Visibility regions, 7 GHz"), ("feat_sns_UMi_7", "R4", ""), ("feat_grip_UMi_15", "CL_port3", "Grip, config B, port 3"),
             ("feat_grip_UMi_15", "R4", "Grip, config B")]]
    if not any((p + "_on", m) in res for row in rows for p, m, _ in row):
        return print("skipped", name)
    fig, ax = plt.subplots(len(rows), 4, figsize=(9.6, 1.95 * len(rows) + 0.4), squeeze=False)
    for i, row in enumerate(rows):
        for j, (p, m, title) in enumerate(row):
            panel(ax[i][j], res, ref, p + "_on", m, cases, title or None, [(p + "_off", "quadriga-lib, feature off")],
                  "quadriga-lib, feature on")
            ax[i][j].set_ylabel("CDF [%]" if j == 0 else "")
    handles = {}
    for a in fig.axes:
        for h, l in zip(*a.get_legend_handles_labels()):
            handles.setdefault(l.split(" (")[0].split(",")[0] if l.startswith("R1-") else l, h)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / fig.get_figheight()))
    fig.legend(handles.values(), handles.keys(), loc="upper center", ncol=5, frameon=False, fontsize=8)
    save(fig, name)


def near_field_figure(name, res, ref, cases):
    """Median eigenvalue ratios over the distance: sources (median, minimum to maximum) and the library on / off"""
    cfg = [("feat_nf_1A_7", "UMi, config 1A"), ("feat_nf_1Aopt_7", "UMi, config 1A optional"), ("feat_nf_1B_7", "UMi, config 1B"),
           ("feat_nf_2B_15", "UMi, config 2B, 15 GHz"), ("feat_nf_InHA_7", "InH, config A")]
    cfg = [(p, t) for p, t in cfg if (p + "_on", "R3_Z" + f"{cases[p + '_on']['dist'][0]:g}") in res]
    if not cfg:
        return print("skipped", name)
    k50 = PCT.index(50)
    fig, ax = plt.subplots(2, len(cfg), figsize=(2.05 * len(cfg), 4.3), squeeze=False)
    for j, (p, title) in enumerate(cfg):
        c = cases[p + "_on"]
        for i, k in enumerate((3, 4)):
            a, x = ax[i][j], np.arange(len(c["dist"]))
            for q, z in enumerate(c["dist"]):
                campaign, case = c["refs"][0]
                r = ref.get((campaign, f"{case}-Z{['10m', '30m', '50m', '100m'][q]}", f"R{k}"))
                if r is not None:
                    a.plot([q, q], [r["min"][k50], r["max"][k50]], color=OLD, lw=5, alpha=0.25, solid_capstyle="butt")
                    a.plot(q, r["median"][k50], "_", color=OLD, ms=12, mew=1.8, label=f"{campaign}, median and range")
            for case, mk, col, lab in ((p + "_off", "o", VAR, "quadriga-lib, feature off"), (p + "_on", "s", LIB, "quadriga-lib, feature on")):
                y = [res.get((case, f"R{k}_Z{z:g}"), {}).get("value", np.full(len(PCT), np.nan))[k50] for z in c["dist"]]
                a.plot(x + (0.12 if mk == "s" else -0.12), y, mk, color=col, ms=4.5, mfc="none" if mk == "o" else col, label=lab)
            a.set_xticks(x, [f"{z:g}" for z in c["dist"]])
            a.set_xlabel("Distance Z [m]" if i == 1 else "")
            a.set_ylabel(f"Median R{k} [dB]" if j == 0 else "")
            a.grid(True, color=GRID, lw=0.5)
            a.set_axisbelow(True)
            if i == 0:
                a.set_title(title, fontsize=8.5, loc="left")
    handles = {}
    for a in fig.axes:
        for h, l in zip(*a.get_legend_handles_labels()):
            handles.setdefault(l, h)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / fig.get_figheight()))
    fig.legend(handles.values(), handles.keys(), loc="upper center", ncol=3, frameon=False, fontsize=8)
    save(fig, name)


def main():
    res, ref, cases = results(), load(), cal_cases.cases()
    args = (res, ref, cases)
    grid_figure("fig_large_scale.png", [("ls_UMi_6", "UMi, 6 GHz"), ("ls_UMa_6", "UMa, 6 GHz"), ("ls_SMa1299_7", "SMa, 7 GHz, 1299 m"),
                                        ("ls_InH_6", "InH, 6 GHz")], ["CL", "SIR", "SINR"], *args, size=(2.9, 1.75))
    spread = ["DS", "ASD", "ZSD", "ASA", "ZSA"]

    def old(*names):
        return {c: [("r14_" + c, "quadriga-lib, 2016 parameters")] for c in names}
    grid_figure("fig_config1.png", [("full1_UMi_6", "UMi, 6 GHz"), ("full1_UMa_6", "UMa, 6 GHz"), ("full1_InH_6", "InH, 6 GHz"),
                                    ("full1_InH_30", "InH, 30 GHz")], spread, *args, variants=old("full1_UMi_6", "full1_UMa_6", "full1_InH_6", "full1_InH_30"))
    grid_figure("fig_config2.png", [("full2_UMi_6", "UMi, 6 GHz"), ("full2_UMa_6", "UMa, 6 GHz"), ("full2_InH_6", "InH, 6 GHz")],
                ["CL", "SIR", "SV1", "SV2", "SVR"], *args, variants=old("full2_UMi_6", "full2_UMa_6", "full2_InH_6"))
    grid_figure("fig_config3.png", [("full3B_UMi_7", "UMi, 7 GHz"), ("full3B_UMa_7", "UMa, 7 GHz"), ("full3B_SMa1299_7", "SMa, 1299 m")],
                ["CL", "SIR", "DS", "ASA", "SV1", "SVR"], *args)
    inf = [(f"inf_{s}_3.5", f"InF-{s}, 3.5 GHz") for s in ("SL", "DL", "SH", "DH")]
    var = {c: [(c + "_2019", "quadriga-lib, 2019 parameters")] for c, _ in inf}
    grid_figure("fig_inf.png", inf, ["CL"] + spread, *args, variants=var, size=(1.85, 1.75))
    hf = [(f"ls_{s}_{f}", f"{s}, {f} GHz") for s in ("UMi", "UMa") for f in (30, 70)]
    grid_figure("fig_high_frequency.png", hf, ["CL", "SIR"], *args, size=(3.4, 1.6))
    feature_figure("fig_features.png", *args)
    near_field_figure("fig_near_field.png", *args)
    sc_figure()


if __name__ == "__main__":
    main()
