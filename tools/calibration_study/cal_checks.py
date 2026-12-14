# SPDX-License-Identifier: Apache-2.0
# Part of quadriga-lib, see LICENSE for terms.
"""Formula checks of the features that the 3GPP references cannot confirm: python cal_checks.py [lb] [nf] [blockB]

lb      large bandwidth (Table 7.8-4, clause 7.6.2.2): rays per cluster from eq. (7.6-8) by hand against the library, and
        the ray delays, angle offsets and powers of "38.901_LB" (cluster centers from a "38.901" run with the same seed)
nf      near field (clause 7.6.13): phase of every +45 degree element of a 24 x 32 panel (one port per element) against
        eq. (7.6-50) with the flag "nearfield" and against the planar eq. (7.5-29) without it, UMi at 7 GHz, forced LOS;
        then the amplitudes across the array against the element pattern read at the angle of each element pair
blockB  blockage model B (clause 7.6.4.2): screen_loss with the CDL-E path angles against eqs. (7.6-29) and (7.6-30)
        written out in numpy; BS at (0, 0, 30), UT from (100, 0, 1.5) to (100, 20, 1.5), screen 2 m x 10 m at
        (80, 10, 1.5), 30 GHz; the CDL-E azimuths (variant: also the elevations) turned so that the LOS path points along
        the direct path
Without an argument, all three run."""
import sys

import numpy as np
import quadriga_lib as qd

nan = np.nan


def lb():
    fc = 30e9; lam = 299792458.0 / fc; B = 2e9; k = 0.5
    import numpy as np, quadriga_lib as qd
    bs = qd.arrayant.generate_antenna("3GPP", 5.0, center_freq=fc, panel=[8, 8, 1, 4], spacing=[0.5, 0.5, 4.0, 4.0], pol=[3, 2],
                                      ports=[1, 1], steer=[12.0, 0])
    Dh, Dv = qd.arrayant.calc_aperture(bs)[:2]
    conf = {s: qd.gbsm.conf_file_read("UMi_" + s) for s in ("LOS", "NLOS")}
    conf = {s: (v if isinstance(v, dict) else v[0]) for s, v in conf.items()}
    print(f"array D_h = {Dh:.4f} m ({Dh / lam:.2f} lambda), D_v = {Dv:.4f} m")

    def M_tr(s, M_min, M_max, c_zsd_deg=None):
        c = conf[s]
        ceil = lambda x: int(np.ceil(x - 1e-9))                  # 2 * 11 ns * 2 GHz = 44 exactly, 44.000000000000004 in floats
        Mt = int(ceil(4 * k * c["PerClusterDS"] * 1e-9 * B))
        Ma = int(ceil(4 * k * c["PerClusterAS_D"] * np.pi * Dh / (180 * lam)))
        Mz = 1 if c_zsd_deg is None else int(ceil(4 * k * c_zsd_deg * np.pi * Dv / (180 * lam)))
        return min(max(Mt * Ma * Mz, M_min), M_max), (Mt, Ma, Mz)

    def layout(scenpar=None, seed=11):
        L = qd.layout.generate_layout("UMi", center_freq=[fc], n_ut=0, grid=[0], indoor=[0.0], ut_pos=np.array([[60.0, 40.0, 1.5]]).T, seed=seed,
                                      scenpar=scenpar)
        return qd.layout.set_antenna_array(L, bs)

    def rays_of(method, los, anchor=None, scenpar=None, seed=11):
        L = qd.layout.init_link_states(layout(scenpar, seed), method=method, anchor=anchor)
        L["links"]["los"] = np.full_like(L["links"]["los"], los)
        return qd.layout.generate_rays(L, i_link=[0])[0][0]

    wrap = lambda x: (x + np.pi) % (2 * np.pi) - np.pi
    for s, los in (("LOS", 1), ("NLOS", 0)):
        c = conf[s]
        n_cl = int(c["NumClusters"]) - 1
        for anchor, sp, label in (([nan, B, 40], {"NumSubPaths": 40}, "M_max 40, M_min 40 (campaign)"), ([nan, B, 40], None, "M_max 40, M_min 20"),
                                  ([nan, B, 1000], None, "M_max 1000, M_min 20")):
            r = rays_of("38.901_LB", los, anchor, sp)
            m_lib = (len(np.asarray(r["delay"])) - 1) / n_cl
            m_tr, f = M_tr(s, 40 if sp else 20, anchor[2])
            print(f"{s:4s} {label:32s} rays per cluster: library {m_lib:g}, eq. (7.6-8) by hand {m_tr} (M_t, M_AOD, M_ZOD = {f})")
        # statistics of the campaign setting over several seeds
        stats = dict(dmax=[], dmin=[], aoa=[], aod=[], zoa=[], zod=[], pw=[]); skipped = 0; used = 0
        for seed in range(11, 31):
            r = rays_of("38.901_LB", los, [nan, B, 40], {"NumSubPaths": 40}, seed)
            r0 = rays_of("38.901", los, None, None, seed)
            M = 40
            d, d0 = np.asarray(r["delay"]), np.asarray(r0["delay"])
            p = np.asarray(r["power"])[:, 0]
            for n in range(n_cl):
                sl = slice(1 + n * M, 1 + (n + 1) * M); sl0 = slice(1 + n * 20, 1 + (n + 1) * 20)
                tau = d[sl] - d[sl].min()
                stats["dmax"].append(tau.max() / (2 * c["PerClusterDS"] * 1e-9)); stats["dmin"].append(d[sl].min() - d0[sl0].min())
                a = {}
                folded = False
                for key, cs in (("aoa", c["PerClusterAS_A"]), ("aod", c["PerClusterAS_D"]), ("zoa", c["PerClusterES_A"]), ("zod", None)):
                    k0 = {"aoa": "aoa", "aod": "aod", "zoa": "eoa", "zod": "eod"}[key]
                    x0 = np.asarray(r0[k0])[sl0]
                    center = np.angle(np.mean(np.exp(1j * x0)))
                    off0 = wrap(x0 - center)
                    c_est = np.abs(off0).max() / 2.1551                  # Table 7.5-3: largest ray offset 2.1551
                    # elevations folded at the poles (eq. 7.5-19) break the center estimate: skip such clusters
                    if cs is not None and abs(np.degrees(c_est) - cs) > 1e-6 * cs or np.abs(np.sort(np.abs(off0)) / c_est
                            - np.repeat([0.0447, 0.1413, 0.2492, 0.3715, 0.5129, 0.6797, 0.8844, 1.1481, 1.5195, 2.1551], 2)).max() > 1e-3:
                        folded = True
                    alpha = wrap(np.asarray(r[k0])[sl] - center) / c_est
                    a[key] = alpha
                    a[key + "_max"] = np.abs(alpha).max()
                if folded or p[sl].sum() <= 0:
                    skipped += 1
                    for key in ("aoa", "aod", "zoa", "zod"):
                        if a.get(key) is not None and len(stats[key]) and folded:
                            pass
                    continue
                used += 1
                for key in ("aoa", "aod", "zoa", "zod"):
                    stats[key].append(a.pop(key + "_max"))
                pp = np.exp(-tau / (c["PerClusterDS"] * 1e-9) - np.sqrt(2) * sum(np.abs(a[q]) for q in ("aoa", "aod", "zoa", "zod")))
                stats["pw"].append(np.abs(p[sl] / p[sl].sum() - pp / pp.sum()).max() / (p[sl] / p[sl].sum()).max())
        print(f"{s:4s} 20 seeds x {n_cl} clusters ({used} used, {skipped} skipped: elevation folded at a pole or no power): max tau'/(2 c_DS) = {max(stats['dmax']):.4f} (TR: <= 1), cluster delay vs '38.901': "
              f"max |diff| {np.abs(stats['dmin']).max():.2e} s; max |alpha| AOA {max(stats['aoa']):.4f}, AOD {max(stats['aod']):.4f}, "
              f"ZOA {max(stats['zoa']):.4f}, ZOD {max(stats['zod']):.4f} (TR: <= 2); ray power vs eq. (7.6-6): max rel. error {max(stats['pw']):.2e}")



def nf():
    fc = 7e9; lam = 299792458.0 / fc
    wrap = lambda x: (x + np.pi) % (2 * np.pi) - np.pi
    fc = 7e9; lam = 299792458.0 / fc
    res = {}
    for Z in (10.0, 30.0):
        # one site, UT at distance Z in sector 0 (boresight 30 deg), 20 deg off boresight
        az = np.radians(30.0 + 20.0)
        p = np.array([[Z * np.cos(az)], [Z * np.sin(az)], [1.5]])
        L0 = qd.layout.generate_layout("UMi", center_freq=[fc], n_ut=0, grid=[0], indoor=[0.0], ut_pos=p, ut=[1.5, nan, nan, 0.0, 0.0, 0.0], seed=3)
        bs = qd.arrayant.generate_antenna("3GPP", 5.0, center_freq=fc, panel=[24, 32, 1, 1], spacing=[0.7, 0.5], pol=[3, 2])  # one port per element
        ut = qd.arrayant.generate_antenna("iso", center_freq=fc)
        for nf in (False, True):
            L = qd.layout.set_antenna_array(qd.layout.set_antenna_array(L0, ut, flags="rx"), bs)
            L = qd.layout.init_link_states(L, flags=["nearfield"] if nf else None)
            L["links"]["los"] = np.ones_like(L["links"]["los"])
            lk = np.array([0])
            rays = qd.layout.generate_rays(L, i_link=lk)
            chan, index = qd.layout.get_channels_from_rays(L, rays, i_link=lk, i_tx_node=[0], flags=["rays", "nolinkgain"])
            c = chan[0]
            H = np.asarray(c["coeff"][0])[0, :, 0]                 # Rx element 0, all Tx elements, path 0
            plen = np.asarray(c["path_length"][0]).ravel()[0]
            txp = np.asarray(c["tx_pos"]).ravel(); rxp = np.asarray(c["rx_pos"]).ravel()
            ori = np.asarray(c["tx_orientation"]).ravel()           # bank, tilt, heading
            # element positions in the GCS: heading rotation about z (bank and tilt are 0 for the UMi sectors)
            assert abs(ori[0]) < 1e-12 and abs(ori[1]) < 1e-12, ori
            h = ori[2]; R = np.array([[np.cos(h), -np.sin(h), 0], [np.sin(h), np.cos(h), 0], [0, 0, 1]])
            ep = R @ np.asarray(bs["element_pos"])
            pos = txp[:, None] + ep
            d3 = np.linalg.norm(rxp - txp)
            r_us = np.linalg.norm(rxp[:, None] - pos, axis=0)
            rhat = (rxp - txp) / d3
            phi_sph = -2 * np.pi * (r_us - d3) / lam                 # eq. (7.6-50), relative to the reference point
            phi_pla = 2 * np.pi * (rhat @ ep) / lam                  # eq. (7.5-29), planar
            sel = np.arange(0, bs["element_pos"].shape[1], 2)        # +45 degree elements (same pattern)
            ratio = H[sel] / H[sel[0]]
            e_sph = wrap(np.angle(ratio) - (phi_sph[sel] - phi_sph[sel[0]]))
            e_pla = wrap(np.angle(ratio) - (phi_pla[sel] - phi_pla[sel[0]]))
            amp = np.abs(ratio)
            diff_sp = wrap((phi_sph - phi_pla)[sel] - (phi_sph - phi_pla)[sel[0]])
            print(f"Z = {Z:4.1f} m, flag nearfield {'on ' if nf else 'off'}: d3D {d3:.3f} m, LOS path length {plen:.3f} m; "
                  f"element phases (relative to the first) against eq. (7.6-50): max error {np.abs(e_sph).max():.2e} rad, against "
                  f"eq. (7.5-29): {np.abs(e_pla).max():.2e} rad; amplitude relative to the first element "
                  f"{amp.min():.4f} to {amp.max():.4f}; eq. (7.6-50) minus eq. (7.5-29) up to {np.abs(diff_sp).max():.2f} rad", flush=True)

    Z = 10.0; az = np.radians(50.0)                          # amplitudes at Z = 10 m
    p=np.array([[Z*np.cos(az)],[Z*np.sin(az)],[1.5]])
    L0 = qd.layout.generate_layout("UMi", center_freq=[fc], n_ut=0, grid=[0], indoor=[0.0], ut_pos=p, ut=[1.5, nan, nan, 0.0, 0.0, 0.0], seed=3)
    bs = qd.arrayant.generate_antenna("3GPP", 5.0, center_freq=fc, panel=[24, 32, 1, 1], spacing=[0.7, 0.5], pol=[3, 2])
    ut = qd.arrayant.generate_antenna("iso", center_freq=fc)
    L = qd.layout.set_antenna_array(qd.layout.set_antenna_array(L0, ut, flags="rx"), bs)
    L = qd.layout.init_link_states(L, flags=["nearfield"]); L["links"]["los"]=np.ones_like(L["links"]["los"])
    rays = qd.layout.generate_rays(L, i_link=[0])
    chan, index = qd.layout.get_channels_from_rays(L, rays, i_link=[0], i_tx_node=[0], flags=["rays","nolinkgain"])
    c=chan[0]; H=np.asarray(c["coeff"][0])[0,:,0]
    txp=np.asarray(c["tx_pos"]).ravel(); rxp=np.asarray(c["rx_pos"]).ravel(); h=np.asarray(c["tx_orientation"]).ravel()[2]
    R=np.array([[np.cos(h),-np.sin(h),0],[np.sin(h),np.cos(h),0],[0,0,1]])
    ep=np.asarray(bs["element_pos"]); pos=txp[:,None]+R@ep
    v=rxp[:,None]-pos; r=np.linalg.norm(v,axis=0); d3=np.linalg.norm(rxp-txp)
    vl=R.T@v   # local
    phi=np.degrees(np.arctan2(vl[1],vl[0])); th=np.degrees(np.arccos(vl[2]/r))
    Adb=-np.minimum(np.minimum(12*((th-90)/65)**2,30)+np.minimum(12*(phi/65)**2,30),30)
    sel=np.arange(0,ep.shape[1],2)
    a_lib=np.abs(H[sel]/H[sel[0]])
    a_pat=10**((Adb[sel]-Adb[sel[0]])/20)
    a_r=r[sel[0]]/r[sel]
    print("lib amp range", a_lib.min(), a_lib.max())
    print("element-wise pattern hypothesis: max |lib/pred-1|", np.abs(a_lib/a_pat-1).max())
    print("1/r hypothesis: max |lib/pred-1|", np.abs(a_lib/a_r-1).max())
    print("pattern*1/r: max |lib/pred-1|", np.abs(a_lib/(a_pat*a_r)-1).max())



def blockB():
    fc = 30e9; lam = 299792458.0 / fc
    tx = np.array([0.0, 0.0, 30.0]); scr = np.array([80.0, 10.0, 1.5]); w, hgt = 2.0, 10.0
    iso = qd.arrayant.generate_antenna("iso", center_freq=fc)
    ch = qd.channel.cdl(iso, iso, "CDL-E", fc, seed=1)[0]
    pa = np.asarray(ch["path_angles"][0] if isinstance(ch["path_angles"], list) else ch["path_angles"])
    pa = pa[..., 0] if pa.ndim == 3 else pa                       # (n_path, 4): AOD, EOD, AOA, EOA in rad
    pg = np.asarray(ch["path_gain"][0] if isinstance(ch["path_gain"], list) else ch["path_gain"]).ravel()
    P = pg / pg.sum()
    print("CDL-E paths", len(P), "LOS power share %.3f" % P[0], "LOS AOA/EOA deg", np.degrees(pa[0, 2:4]).round(2))
    ptype = np.r_[0, np.full(len(P) - 1, 2)]

    def tr_loss(rx, aoa, eoa, los):
        """TR eqs. (7.6-29), (7.6-30): the screen turned to face the path, horizontal top/bottom edges"""
        if los:
            u = (tx - rx) / np.linalg.norm(tx - rx)
        else:
            u = np.array([np.cos(eoa) * np.cos(aoa), np.cos(eoa) * np.sin(aoa), np.sin(eoa)])
        hz = np.array([-np.sin(np.arctan2(u[1], u[0])), np.cos(np.arctan2(u[1], u[0])), 0.0])
        vt = np.cross(u, hz)
        d = scr - rx
        rp = d @ u                                                # distance along the path to the screen plane
        if rp <= 0:
            return 0.0
        a, b = d @ hz, d @ vt                                     # screen center offsets from the path in the screen plane
        r = np.linalg.norm(tx - rx)
        def F(e_lo, e_hi):
            out = []
            for e in (e_lo, e_hi):
                D1 = np.hypot(rp, e)
                D = D1 + np.hypot(r - rp, e) - r if los else D1 - rp
                out.append((e, D))
            inter = e_lo <= 0.0 <= e_hi                           # the path crosses the screen in this view
            near = min(range(2), key=lambda k: out[k][1])
            f = 0.0
            for k, (e, D) in enumerate(out):
                s = 1.0 if inter or k != near else -1.0
                f += np.arctan(s * np.pi / 2 * np.sqrt(np.pi / lam * D)) / np.pi
            return f
        Fh = F(b - hgt / 2, b + hgt / 2)
        Fw = F(a - w / 2, a + w / 2)
        return -20 * np.log10(1 - Fh * Fw)

    for variant in ("azimuth", "azimuth+elevation"):
        ys = np.arange(0.0, 20.0001, 0.05)
        Llib = np.zeros((len(ys), len(P))); Lnp = np.zeros_like(Llib)
        for i, y in enumerate(ys):
            rx = np.array([100.0, y, 1.5])
            v = tx - rx
            aoa_d, eoa_d = np.arctan2(v[1], v[0]), np.arctan2(v[2], np.hypot(v[0], v[1]))
            aoa = pa[:, 2] - pa[0, 2] + aoa_d
            eoa = pa[:, 3] - pa[0, 3] + eoa_d if variant != "azimuth" else pa[:, 3].copy()
            Llib[i] = qd.gbsm.screen_loss([fc], tx, rx, aoa, eoa, scr, [w, hgt], path_type=ptype)[:, 0]
            Lnp[i] = [tr_loss(rx, aoa[n], eoa[n], n == 0) for n in range(len(P))]
        rsrp_lib = 10 * np.log10((P * 10 ** (-Llib / 10)).sum(1))
        rsrp_np = 10 * np.log10((P * 10 ** (-Lnp / 10)).sum(1))
        d = np.abs(Llib - Lnp)
        print(f"[{variant}] per-cluster loss |lib - numpy| max {d.max():.2e} dB (at y={ys[np.unravel_index(d.argmax(), d.shape)[0]]:.2f}, "
              f"cluster {np.unravel_index(d.argmax(), d.shape)[1]}); RSRP |lib - numpy| max {np.abs(rsrp_lib - rsrp_np).max():.2e} dB")
        print(f"   RSRP relative to unblocked: min {rsrp_lib.min():.2f} dB at y={ys[rsrp_lib.argmin()]:.2f}; LOS loss max {Llib[:, 0].max():.2f} dB "
              f"at y={ys[Llib[:, 0].argmax()]:.2f}; clusters with loss > 3 dB anywhere: {int((Llib[:, 1:] > 3).any(0).sum())} of {len(P) - 1}")
        print("   y:", " ".join(f"{y:.0f}" for y in ys[::40]))
        print("   RSRP dB:", " ".join(f"{v:.2f}" for v in rsrp_lib[::40]))



if __name__ == "__main__":
    for name in sys.argv[1:] or ["lb", "nf", "blockB"]:
        print(f"--- {name}", flush=True)
        {"lb": lb, "nf": nf, "blockB": blockB}[name]()
