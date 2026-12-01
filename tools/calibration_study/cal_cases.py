# SPDX-License-Identifier: Apache-2.0
# Part of quadriga-lib, see LICENSE for terms.
"""The calibration cases of TR 38.901 clause 7.8 and how each one is set up with the library."""

NAN = float("nan")
TILT_UT = {"A": 90.0, "B": 45.0, "A0": 0.0}              # A0: config A with upright UTs, not in the TR


def _hex(fc, scen):
    """Tx power in dBm and bandwidth in Hz of Table 7.8-1 for the hexagonal scenarios"""
    low = fc < 10e9
    if scen == "SMa":
        return 49.0, 20e6
    return ((49.0 if scen == "UMa" else 44.0), 20e6) if low else (35.0, 100e6)


def cases():
    """Case name -> settings. 'refs' lists the (campaign, case) pairs of cal_reference.csv to compare with."""
    out = {}

    def add(name, **kw):
        out[name] = dict(kw)

    # 7.8.1 large scale: Rel-14 frequencies, Rel-19 rerun at 6 GHz and the 7 GHz cases
    for scen in ("UMi", "UMa"):
        for f in (6, 30, 70, 7):
            refs = [("R1-165974", f"{scen}-{f}GHz")] if f != 7 else []
            if f in (6, 7):
                refs.append(("R1-2506406", f"{scen}-{f}GHz"))
            p, bw = _hex(f * 1e9, scen)
            add(f"ls_{scen}_{f}", kind="large", scen=scen, fc=f * 1e9, tx=p, bw=bw, tilt=12.0, refs=refs)
    for isd in (1299, 1732):
        add(f"ls_SMa{isd}_7", kind="large", scen="SMa", fc=7e9, tx=49.0, bw=20e6, tilt=0.0, spacing=[float(isd)],
            refs=[("R1-2506406", f"SMa-7GHz-{isd}m")])
    for f in (6, 30, 70):
        add(f"ls_InH_{f}", kind="large", scen="InH_Open", fc=f * 1e9, tx=24.0, bw=20e6 if f == 6 else 100e6, tilt=20.0,
            grid=[NAN, NAN, 3.0], bs=[NAN, NAN, 30.0], refs=[("R1-165974", f"Indoor-{f}GHz")])

    # 7.8.2 full, configurations 1 and 2 (Rel-14; Rel-19 rerun at 6 GHz). Table 7.8-2 gives no subcarrier spacing; 15 kHz
    # (PRBs of 180 kHz) at all frequencies, since the 2016 eigenvalues do not depend on the frequency
    for scen in ("UMi", "UMa", "InH_Open"):
        short = scen.split("_")[0]
        for f in (6, 30, 60, 70):
            if scen == "InH_Open":
                p, bw, extra = 24.0, 20e6 if f == 6 else 100e6, dict(grid=[NAN, NAN, 3.0], bs=[NAN, NAN, 30.0])
                tilt = 20.0
            else:
                (p, bw), extra, tilt = _hex(f * 1e9, scen), {}, 12.0
            for cfg in (1, 2):
                refs = [("R1-165975", f"{short}-{f}GHz-Config{cfg}")]
                if f == 6 and short != "InH":
                    refs.append(("R1-2506406", f"{short}-{f}GHz-Config{cfg}"))
                add(f"full{cfg}_{short}_{f}", kind=f"config{cfg}", scen=scen, fc=f * 1e9, tx=p, bw=bw, tilt=tilt, ut="A",
                    scs=15e3, refs=refs, **extra)

    # 7.8.2 full, configuration 3B (Rel-19, 7 GHz)
    for scen, isd in (("UMi", None), ("UMa", None), ("SMa", 1299), ("SMa", 1732)):
        tag = scen if isd is None else f"{scen}{isd}"
        ref = f"{scen}-7GHz-Config3B-20MHz" if isd is None else f"{scen}-7GHz-{isd}m-Config3B-20MHz"
        p, bw = _hex(7e9, scen)
        add(f"full3B_{tag}_7", kind="config3", scen=scen, fc=7e9, tx=p, bw=bw, tilt=0.0, ut="B", scs=30e3,
            refs=[("R1-2506406", ref)], **({} if isd is None else dict(spacing=[float(isd)])))

    # 7.8.4 indoor factory; the TR gives no Tx power, 30 dBm is from R1-1907968 (it changes the SINR only)
    for k, sub in enumerate(("SL", "DL", "SH", "DH"), 1):
        for f, tag in ((3.5e9, "3.5"), (28e9, "28")):
            add(f"inf_{sub}_{tag}", kind="inf", scen=f"InF_{sub}", fc=f, tx=30.0, bw=100e6, tilt=0.0,
                refs=[("R1-1909704", f"Sub-scenario {k} - {tag} GHz")])

    # The same with the hall heights and the parameters of the 2019 calibration; appended, so that the seeds stay
    for k, (sub, hall) in enumerate((("SL", [120.0, 60.0, 25.0]), ("DL", [300.0, 150.0, 15.0]),
                                     ("SH", [300.0, 150.0, 25.0]), ("DH", [120.0, 60.0, 15.0])), 1):
        for f, tag in ((3.5e9, "3.5"), (28e9, "28")):
            add(f"inf_{sub}_{tag}_2019", kind="inf", scen=f"InF_{sub}", fc=f, tx=30.0, bw=100e6, tilt=0.0, area=hall,
                params="2019", refs=[("R1-1909704", f"Sub-scenario {k} - {tag} GHz")])

    # UMi, UMa and InH with the parameters of TR 38.900 v14.0.0, the basis of the 2016 calibrations; appended as well
    for name in [f"ls_{s}_{f}" for s in ("UMi", "UMa", "InH") for f in (6, 30, 70)] + \
                [f"full{k}_{s}_{f}" for k in (1, 2) for s in ("UMi", "UMa", "InH") for f in (6, 30)]:
        c = out[name]
        add("r14_" + name, **dict(c, params="2016", refs=[r for r in c["refs"] if r[0] != "R1-2506406"]))

    # 7.8.3, oxygen absorption (Table 7.8-3), with the present and with the 2016 parameters
    c = dict(out["full1_UMi_60"], oxygen=True, refs=[("R1-1700990", "UMi-60GHz-Oxygen")])
    add("o2_UMi_60", **c)
    add("r14_o2_UMi_60", **dict(c, params="2016"))

    # Sensitivity: opposite sign of the shadow-fading correlations (zero_*, below: all zero), and upright UTs (beta = 0
    # instead of 90 degrees)
    for s in ("UMi", "UMa"):
        add(f"flip_full1_{s}_6", **dict(out[f"full1_{s}_6"], params="flip_sf"))
        add(f"upright_full2_{s}_6", **dict(out[f"full2_{s}_6"], ut="A0"))
    for s in ("UMi", "UMa", "InH"):
        add(f"upright_r14_full2_{s}_6", **dict(out[f"r14_full2_{s}_6"], ut="A0"))
    for s in ("UMi", "UMa"):
        add(f"zero_full1_{s}_6", **dict(out[f"full1_{s}_6"], params="zero_sf"))
    return out
