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

    # Sensitivity cases, not the TR set-up: flip_*, the opposite sign of all correlations with the shadow fading; zero_*
    # (further below), all of them zero; upright_*, beta = 0 instead of 90 degrees
    for s in ("UMi", "UMa"):
        add(f"flip_full1_{s}_6", **dict(out[f"full1_{s}_6"], params="flip_sf"))
        add(f"upright_full2_{s}_6", **dict(out[f"full2_{s}_6"], ut="A0"))
    for s in ("UMi", "UMa", "InH"):
        add(f"upright_r14_full2_{s}_6", **dict(out[f"r14_full2_{s}_6"], ut="A0"))
    for s in ("UMi", "UMa"):
        add(f"zero_full1_{s}_6", **dict(out[f"full1_{s}_6"], params="zero_sf"))

    # New cases go below, so that the seeds of the cases above stay

    # TR 38.901 features of clause 7.8.3 and Tables 7.8-2A, 7.8-5 and 7.8-6 to 7.8-6C. A feature runs as a pair
    # <case>_off / <case>_on; both use the seed of the "_off" case (seed_from), so that they share the drops and the
    # difference shows the feature. BS arrays: panel [M, N, Mg, Ng], spacing [dV, dH, dgV, dgH] in wavelengths, ports
    # [Mp, Np], pol [3, 2] (+-45 degrees, model 2)
    def pair(name, on, **kw):
        add(name + "_off", **kw)
        add(name + "_on", **dict(kw, feature=on, seed_from=name + "_off"))

    cfg1 = dict(panel=[4, 4, 1, 2], spacing=[0.5, 0.5, 2.5, 2.5], ports=[1, 1])          # Table 7.8-2, configuration 1
    # Table 7.8-3, oxygen absorption with the one-call function, delay spread from the rays
    pair("feat_o2_UMi_60", ["oxygen"], kind="call", scen="UMi", fc=60e9, tx=35.0, bw=100e6, tilt=12.0, ut="A", array=cfg1,
         refs=[("R1-1700990", "UMi-60GHz-Oxygen")])
    # Table 7.8-6, blockage model A with self-blocking (landscape: UTs without grip)
    pair("feat_blockA_UMi_30", ["blockage", "selfblock"], kind="call", scen="UMi", fc=30e9, tx=35.0, bw=100e6, tilt=12.0,
         ut="A", array=cfg1, refs=[("R1-1700990", "Model A UMi-30GHz")])
    # Table 7.8-4, large bandwidth and large array: 2 GHz, N_MPC = 40 rays per cluster, eq. (7.6-8) with M_max = M_min = 40
    pair("feat_lb_UMi_30", ["38.901_LB"], kind="call", scen="UMi", fc=30e9, tx=35.0, bw=2e9, tilt=12.0, ut="A", scs=120e3,
         array=dict(panel=[8, 8, 1, 4], spacing=[0.5, 0.5, 4.0, 4.0], ports=[1, 1]), refs=[("R1-1700990", "UMi-30GHz-LargeBW")])
    # Table 7.8-6C, UT grips (set_grip: grip shares and orientations of clause 7.6.14.2; off: no grip, beta = 45 degrees)
    cfg6c = dict(panel=[8, 16, 1, 1], spacing=[0.5, 0.5], ports=[8, 16])
    pair("feat_grip_UMi_7", ["grip"], kind="pipe", scen="UMi", fc=7e9, tx=44.0, bw=20e6, tilt=0.0, ut="B", scs=30e3,
         array=cfg6c, locations=[1, 7, 3, 5], refs=[("R1-2506406", "AntConfigA-7GHz")])
    pair("feat_grip_UMi_15", ["grip"], kind="pipe", scen="UMi", fc=15e9, tx=44.0, bw=20e6, tilt=0.0, ut="B", scs=30e3,
         array=cfg6c, locations=list(range(1, 9)), refs=[("R1-2506406", "AntConfigB-15GHz-Metric1"),
                                                      ("R1-2506406", "AntConfigB-15GHz-Metric2")])
    # Table 7.8-6B, case 2: visibility regions at the BS; UT with isotropic elements at the handheld locations
    iso = [float("inf"), float("inf"), NAN, NAN, 0.0]
    pair("feat_sns_UMi_7", ["sns"], kind="pipe", scen="UMi", fc=7e9, tx=44.0, bw=20e6, tilt=12.0, ut="B", scs=30e3,
         array=dict(panel=[24, 32, 1, 1], spacing=[0.7, 0.5], ports=[8, 32]), locations=[1, 7, 3, 5], element=iso,
         refs=[("R1-2506406", "Case2-Config1-7GHz")])
    pair("feat_sns_UMi_15", ["sns"], kind="pipe", scen="UMi", fc=15e9, tx=44.0, bw=20e6, tilt=12.0, ut="B", scs=30e3,
         array=dict(panel=[64, 16, 1, 1], spacing=[0.5, 0.5], ports=[8, 16]), locations=[1, 7, 3, 5], element=iso,
         refs=[("R1-2506406", "Case2-Config2-15GHz")])
    # Table 7.8-6A, near field: 100 % LOS, UTs at the horizontal distances Z from their serving BS (UMi: within +-60
    # degrees of the sector boresight; InH: any azimuth); UT config A: 2 x 1 x 2 isotropic, beta = 90 degrees; config B:
    # isotropic elements at the handheld locations (1, 7, 3, 5), beta = 45 degrees. The InH sheets of the workbook are
    # labeled 10, 30, 50, 100 m; the TR distances 0, 2, 6, 10 m are used in that order
    nf_umi = dict(kind="nf", scen="UMi", tx=44.0, bw=20e6, tilt=12.0, scs=30e3, dist=[10.0, 30.0, 50.0, 100.0])
    ut_a = dict(ut="A", ut_panel=[2, 1], element=iso)
    ut_b = dict(ut="B", locations=[1, 7, 3, 5], element=iso)
    nf_cfg1 = dict(panel=[24, 32, 1, 1], spacing=[0.7, 0.5], ports=[8, 32])
    nf_ref = lambda sheet: [("R1-2506406", f"{sheet}-LoSNLOS")]           # the library applies the LOS and NLOS terms together
    pair("feat_nf_1A_7", ["nearfield"], fc=7e9, array=nf_cfg1, refs=nf_ref("UMi-Config1A"), **nf_umi, **ut_a)
    pair("feat_nf_1Aopt_7", ["nearfield"], fc=7e9, array=dict(panel=[64, 16, 1, 1], spacing=[0.5, 0.5], ports=[16, 16]),
         refs=nf_ref("UMi-Config1A-Optional"), **nf_umi, **ut_a)
    pair("feat_nf_1B_7", ["nearfield"], fc=7e9, array=nf_cfg1, refs=nf_ref("UMi-Config1B"), **nf_umi, **ut_b)
    pair("feat_nf_2B_15", ["nearfield"], fc=15e9, array=dict(panel=[64, 16, 1, 1], spacing=[0.5, 0.5], ports=[8, 16]),
         refs=nf_ref("UMi-Config2B"), **nf_umi, **ut_b)
    pair("feat_nf_InHA_7", ["nearfield"], kind="nf", scen="InH_Open", fc=7e9, tx=24.0, bw=20e6, tilt=0.0, scs=30e3,
         dist=[0.0, 2.0, 6.0, 10.0], bs_tilt=90.0, array=dict(panel=[8, 24, 1, 1], spacing=[0.5, 0.5], ports=[8, 8]),
         refs=nf_ref("InH-ConfigA"), **ut_a)

    # Table 7.8-2A, configuration 4B (BS 64 x 16 x 2 with 16 x 16 ports, electrical tilt on the 4-element ports; UT
    # config B), 200 MHz
    for scen, isd in (("UMi", None), ("UMa", None), ("SMa", 1299)):
        tag = scen if isd is None else f"{scen}{isd}"
        ref = f"{scen}-7GHz-Config4B-200MHz" if isd is None else f"{scen}-7GHz-{isd}m-Config4B-200MHz"
        add(f"full4B_{tag}_7", kind="config4", scen=scen, fc=7e9, tx=_hex(7e9, scen)[0], bw=200e6,
            tilt=0.0 if scen == "SMa" else 12.0, ut="B", scs=30e3, refs=[("R1-2506406", ref)],
            **({} if isd is None else dict(spacing=[float(isd)])))

    # Table 7.8-5, configuration 2, metrics 1 and 2 at t = 0 (a static drop): UMi 30 GHz, all UTs outdoors
    add("sc2_UMi_30", **dict(out["full1_UMi_30"], indoor=[0.0], refs=[("R1-1700990", "Config2-ProcA")]))

    # The same with one site of three sectors and no other sites (one reading of "single cell", as in cal_sc.py)
    add("sc2_UMi_30_1site", **dict(out["sc2_UMi_30"], grid=[0.0]))
    return out
