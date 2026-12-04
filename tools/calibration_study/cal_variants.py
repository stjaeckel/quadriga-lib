# SPDX-License-Identifier: Apache-2.0
# Part of quadriga-lib, see LICENSE for terms.
"""Scenario files with the parameters that earlier calibrations used, to separate changes of the TR from the library.

"2019": InF of R1-1907968. "2016": UMi, UMa and InH of TR 38.900 v14.0.0. "flip_sf": the shipped files with the
opposite sign of all correlations with the shadow fading, as if a positive SF meant less received power; "zero_sf": all
of them zero (with the DS-SF correlation alone set to zero, the matrix of UMi LOS is not positive definite).

2019: The calibration R1-1909704 was run before the InF model was final. The documents give the hall heights 25 m (SL, SH) and
15 m (DL, DH), other delay-spread and NLOS path-loss formulas and, for DH, a factor 0.6 on the LOS probability beyond
1 m. The formula with the two LOS parameters d_subsce and p_subsce is not written out; the form used here is
p(d) = 1 for d <= d_subsce, else p_subsce exp(-(d - d_subsce) / k).

2016: spreads, K-factor, correlations, delay scaling, XPR, cluster numbers and spreads and per-cluster shadowing of Tables
7.5-6, 7.5-7, 7.5-8 and 7.5-10, the UMa LOS path loss of Table 7.4.1-1. Not changed: the ZOD offset, the correlation
distances, the fc floors (all frequencies are at or above 6 GHz) and the UMi and InH path loss (equal in both versions).
The infrared reflecting glass of 2016 (23 + 0.3 f) is compiled into o2i_loss and needs a changed library."""
import os
import re

import numpy as np

SIGMA = 0.18
MU_NLOS = -9.0 - 2.33 * SIGMA                                # plus log10(70 V/S + 10)
DS = dict(DS_sigma=SIGMA, DS_VS_a=70.0, DS_VS_b=10.0)
EDITS = {
    "InF_LOS": dict(DS, DS_mu=MU_NLOS + np.log10(0.76), SF_sigma=4.32),
    "InF_NLOS_SL": dict(DS, DS_mu=MU_NLOS, SF_sigma=5.7, PL_An=25.5, PL_Bn=33.0),
    "InF_NLOS_DL": dict(DS, DS_mu=MU_NLOS, SF_sigma=7.3, PL_An=35.7, PL_Bn=18.6, PL_Ax=None, PL_Bx=None, PL_Cx=None),
    "InF_NLOS_SH": dict(DS, DS_mu=MU_NLOS, SF_sigma=5.4, PL_An=12.8, PL_Bn=50.5),
    "InF_NLOS_DH": dict(DS, DS_mu=MU_NLOS, SF_sigma=3.6, PL_An=25.5, PL_Bn=28.6),
}
PREFIX = "3GPP_38.901_v19_"

# Order of the cross-correlations in Table 7.5-6 of TR 38.900
CORR = ("asD_ds asA_ds asA_sf asD_sf ds_sf asD_asA asD_kf asA_kf ds_kf sf_kf "
        "esD_sf esA_sf esD_kf esA_kf esD_ds esA_ds esD_asD esA_asD esD_asA esA_asA esD_esA").split()


def lsp(ds, asd, asa, zsa, omega, zsd=None):
    """Each LSP: (mean, slope of the mean, STD, slope of the STD) over lg(omega + fc)"""
    out = {}
    for k, v in (("DS", ds), ("AS_D", asd), ("AS_A", asa), ("ES_A", zsa), ("ES_D", zsd)):
        if v is not None:
            out.update({k + "_mu": v[0], k + "_gamma": v[1], k + "_sigma": v[2], k + "_delta": v[3], k + "_omega": omega})
    return out


def small(corr, r, xpr, n, c_asd, c_asa, c_zsa, zeta, kf=None):
    """Correlations, delay scaling, XPR, NLOS clusters, cluster spreads, per-cluster shadowing, K-factor as in lsp"""
    out = dict(zip(CORR, corr))
    out.update(r_DS=r, XPR_mu=xpr[0], XPR_sigma=xpr[1], NumClusters=n + 1, NumClusters_min=n + 1, PerClusterAS_D=c_asd,
               PerClusterAS_A=c_asa, PerClusterES_A=c_zsa, LNS_ksi=zeta)
    if kf is not None:
        out.update(KF_mu=kf[0], KF_gamma=kf[1], KF_sigma=kf[2], KF_delta=kf[3], KF_omega=1.0)
    return out


def edits_2016(fc):
    """Values of TR 38.900 v14.0.0 at fc in GHz"""
    g = np.log10(1.0 + fc)
    o2i = small([0.4, 0, 0.53, 0, -0.5, 0, 0, 0, 0, 0, 0, 0.4, 0, 0, 0, -0.53, 0, 0.42, 0, 0, 0], 2.2, (9, 5), 12, 5, 20, 6, 4)
    umi_o2i = dict(o2i, **lsp((-6.62, 0, 0.32, 0), (1.25, 0, 0.42, 0), (1.76, 0, 0.16, 0), (1.01, 0, 0.43, 0), 1.0))
    uma_o2i = dict(o2i, **lsp((-6.63, 0, 0.32, 0), (1.25, 0, 0.42, 0), (1.76, 0, 0.16, 0), (1.01, 0, 0.43, 0), 0.0))
    pl = dict(PL_A1=20.0, PL_B=32.4)
    return {
        "UMi_LOS": dict(lsp((-7.14, -0.24, 0.38, 0), (1.21, -0.05, 0.41, 0), (1.73, -0.08, 0.28, 0.014), (0.73, -0.1, 0.34, -0.04), 1.0),
                        **small([0.5, 0.8, -0.4, -0.5, -0.4, 0.4, -0.2, -0.3, -0.7, 0.5, 0, 0, 0, 0, 0, 0.2, 0.5, 0.3, 0, 0, 0],
                                3, (9, 3), 12, 3, 17, 7, 3, (9, 0, 5, 0))),
        "UMi_NLOS": dict(lsp((-6.83, -0.24, 0.28, 0.16), (1.53, -0.23, 0.33, 0.11), (1.81, -0.08, 0.3, 0.05), (0.92, -0.04, 0.41, -0.07), 1.0),
                         **small([0, 0.4, -0.4, 0, -0.7, 0, 0, 0, 0, 0, 0, 0, 0, 0, -0.5, 0, 0.5, 0.5, 0, 0.2, 0],
                                 2.1, (8, 3), 19, 10, 22, 7, 3)),
        "UMi_LOS_O2I": umi_o2i, "UMi_NLOS_O2I": umi_o2i,
        "UMa_LOS": dict(lsp((-6.955, -0.0963, 0.66, 0), (1.06, 0.1114, 0.28, 0), (1.81, 0, 0.20, 0), (0.95, 0, 0.16, 0), 0.0), **pl,
                        **small([0.4, 0.8, -0.5, -0.5, -0.4, 0, 0, -0.2, -0.4, 0, 0, -0.8, 0, 0, -0.2, 0, 0.5, 0, -0.3, 0.4, 0],
                                2.5, (8, 4), 12, 5, 11, 7, 3, (9, 0, 3.5, 0))),
        "UMa_NLOS": dict(lsp((-6.28, -0.204, 0.39, 0), (1.5, -0.1144, 0.28, 0), (2.08, -0.27, 0.11, 0), (1.512, -0.3236, 0.16, 0), 0.0), **pl,
                         **small([0.4, 0.6, 0, -0.6, -0.4, 0.4, 0, 0, 0, 0, 0, -0.4, 0, 0, -0.5, 0, 0.5, -0.1, 0, 0, 0],
                                 2.3, (7, 3), 20, 2, 15, 7, 3)),
        "UMa_LOS_O2I": dict(uma_o2i, **pl), "UMa_NLOS_O2I": dict(uma_o2i, **pl),
        "Indoor_LOS": dict(lsp((-7.79, -0.01, 0.50, -0.16), (1.60, 0, 0.18, 0), (1.86, -0.19, 0, 0.12), (1.21, -0.26, 0.17, -0.04), 1.0,
                               (2.25, -1.43, 0.15, 0.13)),
                           **small([0.6, 0.8, -0.5, -0.4, -0.8, 0.4, 0, 0, -0.5, 0.5, 0.2, -0.1, 0, 0.1, 0.1, 0.2, 0.2, 0.2, 0.1, 0.3, 0.2],
                                   2.15, (15, 3), 8, 7, 16.72 - 6.2 * g, 10.28 - 3.85 * g, 6, (2.12, 0.84, 6.19, -0.58))),
        "Indoor_NLOS": dict(lsp((-7.29, -0.28, 0.11, 0.10), (1.49, 0, 0.17, 0), (1.80, -0.11, 0, 0.12), (1.04, -0.15, 0.24, -0.09), 1.0,
                                (1.37, 0, 0.38, 0)),
                            **small([0.4, 0, -0.4, 0, -0.5, 0, 0, 0, 0, 0, 0, -0.1, 0, 0, -0.1, -0.1, 0.3, 0.2, 0.1, 0, 0.4],
                                    1.84, (12, 7), 10, 3, 30.53 - 13.0 * g, 10.25 - 3.72 * g, 3)),
    }


def write_confs(qd, folder, params="2019", fc=None):
    """Write the changed files of a parameter set to the folder, to be passed as config_dirs"""
    os.makedirs(folder, exist_ok=True)
    _, files, dirs = qd.gbsm.conf_file_list([], parse_shortnames=False)
    if params in ("flip_sf", "zero_sf"):
        factor = -1.0 if params == "flip_sf" else 0.0
        for f, d in zip(files, dirs):
            with open(os.path.join(d, f)) as src, open(os.path.join(folder, f), "w") as dst:
                dst.write(re.sub(r"^((?:ds|asD|asA|esD|esA|xpr)_sf|sf_kf)\s*=\s*(-?[0-9.]+)",
                                 lambda m: f"{m.group(1)} = {factor * float(m.group(2)):g}", src.read(), flags=re.M))
        return folder
    for name, edits in (EDITS if params == "2019" else edits_2016(fc)).items():
        k = files.index(PREFIX + name + ".conf")
        with open(os.path.join(dirs[k], files[k])) as f:
            text = f.read()
        for key, v in edits.items():
            text = re.sub(rf"^{key}\s*=.*\n", "", text, flags=re.M)
            if v is not None:
                text += f"{key} = {v:.6g}\n"
        with open(os.path.join(folder, files[k]), "w") as f:
            f.write(text)
    return folder


def thin_los_dh(L, rng, r=0.6, d_clutter=2.0, h_c=6.0):
    """Reduce the LOS probability of DH to the 2019 form: a LOS link stays LOS with the ratio of the two probabilities"""
    links = dict(L["links"])
    tx, rx = np.asarray(L["tx"]["pos"]), np.asarray(L["rx"]["pos"])
    a, b = tx[:, links["i_tx"]], rx[:, links["i_rx"]]
    d = np.hypot(a[0] - b[0], a[1] - b[1])
    k = -d_clutter / np.log(1.0 - r) * (a[2] - b[2]) / (h_c - b[2])
    ratio = np.where(d <= 1.0, np.exp(d / k), 0.6 * np.exp(1.0 / k))
    los = np.array(links["los"])
    los[(los != 0) & (rng.random(len(los)) >= np.minimum(ratio, 1.0))] = 0
    links["los"] = los
    return dict(L, links=links)
