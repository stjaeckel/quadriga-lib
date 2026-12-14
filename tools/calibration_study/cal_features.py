# SPDX-License-Identifier: Apache-2.0
# Part of quadriga-lib, see LICENSE for terms.
"""Calibration cases of the TR 38.901 features (cases of kind "call", "pipe" and "nf" in cal_cases.py).

Each feature runs as a pair of cases with the same seeds, the feature off and on (cal_cases.py). The cases use only library
functions:
  - "call": the one-call function channel.tr38901 (oxygen, blockage model A, large bandwidth); serving sector by RSRP of BS
    port 0, coupling loss, SINR; the delay and angular spreads from the rays of the channels, so that the losses of the
    feature are included; the largest PRB eigenvalue
  - "pipe": the layout pipeline (UT grips of Table 7.8-6C, visibility regions of Table 7.8-6B): the attachment uses an
    array that keeps all elements but only the weights of BS port 0 (the RSRP rule evaluates every element, so the full
    port set would multiply its cost), the channels of the serving sectors use the full array
  - "nf": near field of Table 7.8-6A: UTs at fixed horizontal distances from their BS, 100 % LOS, served by that BS sector
    (no attachment); only the serving links are generated
The PRB eigenvalue ratios are those of Table 7.8-6A to C: eigenvalue k over the largest one, k = 2 ... x, x = min(BS
ports, UT ports), each of 8 PRBs spread over the band one sample."""
import numpy as np

import cal_lib

NAN = float("nan")


def bs_array(qd, c, port0=False):
    """BS array of a case (TR panel array, +-45 degree polarization, model 2), steered down by the electrical tilt.
    port0: only the weights of port 0 (all elements kept, so that element-wise features see the whole array)."""
    a = c["array"]
    steer = [c["tilt"], 0.0] if c["tilt"] else None
    res = 1.0 if 2 * np.prod(a["panel"]) <= 512 else 2.0     # pattern grid in degrees; 2 degrees keeps 2048 elements at 1 GB
    ant = qd.arrayant.generate_antenna("3GPP", res, center_freq=c["fc"], panel=a["panel"], spacing=a["spacing"], pol=[3, 2],
                                       ports=a["ports"], steer=steer)
    if port0:
        ant = dict(ant)
        ant["port_weights"] = np.asfortranarray(ant["port_weights"][:, :1])
    return ant


def ut_args(c):
    """UT antenna of a case as the type and arguments of generate_antenna"""
    if "locations" in c:                                     # handheld UT of clause 7.3, optionally isotropic elements
        return "3GPP-UT", dict(locations=c["locations"], **({"element": c["element"]} if "element" in c else {}))
    if "ut_panel" in c:                                      # Table 7.8-6A config A: M x N x 2, 0/90 degrees, model 2
        return "3GPP", dict(panel=c["ut_panel"], spacing=[0.5, 0.5], pol=[2, 2], element=c["element"])
    return "xpol", {}                                        # Table 7.8-2: two isotropic elements, 0/90 degrees


def prb_ratios(coeff, delay, car, n_ratio):
    """Eigenvalue ratios in dB, (n_prb, n_ratio): eigenvalue k + 1 over the largest, k = 1 ... n_ratio, and the largest
    eigenvalue in dB, (n_prb,)"""
    ev = cal_lib.prb_eigenvalues(coeff, delay, car)          # (n_prb, n_rx), descending
    with np.errstate(divide="ignore"):
        e = 10.0 * np.log10(ev)
    return e[:, 1:n_ratio + 1] - e[:, :1], e[:, 0]


def carriers(c, scs=None):
    scs = scs or c["scs"]
    n_prb = int(round(0.9 * c["bw"] / (12 * scs)))
    prbs = np.unique(np.linspace(0, n_prb - 1, 8).round().astype(int))
    return cal_lib.prb_carriers(n_prb, scs, prbs)


def first(v):
    return np.asarray(v[0] if isinstance(v, (list, tuple)) else v)


def run_call(qd, c, n_drop, n_total, seed0, put, lap, time):
    """One-call cases: oxygen (Table 7.8-3), blockage model A (Table 7.8-6), large bandwidth (Table 7.8-4)"""
    feat = c.get("feature", [])
    flags = ["wrap", "rsrp", "rays", "nolinkgain"] + [f for f in feat if not f.startswith("38.901")]
    kw = {}
    if "38.901_LB" in feat:                                  # N_MPC = 40: M_max = 40 and M_min = NumSubPaths = 40
        kw = dict(method="38.901_LB", anchor=[NAN, c["bw"], 40], scenpar={"NumSubPaths": 40})
    bs = bs_array(qd, c)
    ut = qd.arrayant.generate_antenna(*ut_args(c)[:1], center_freq=c["fc"], **ut_args(c)[1])
    n_cell = 57
    info = {}
    for drop in range(n_drop):
        t0 = time.perf_counter()
        chan, gain, L, ind = qd.channel.tr38901(bs, ut, c["scen"], c["fc"], n_ut=max(1, round(n_total / n_cell)),
                                                seed=seed0 + drop, ut=[NAN, NAN, NAN, 0.0, 90.0], flags=flags, **kw)
        lap("call", t0)
        t0 = time.perf_counter()
        node, cl, sir, sinr = cal_lib.geometry(gain, c["tx"], c["bw"])
        assert np.array_equal(ind[0], node) and np.array_equal(ind[1], np.arange(len(node)))
        lk = ind[3]
        n_ut = len(node)
        put("CL", cl); put("SIR", sir); put("SINR", sinr)
        put("los", L["links"]["los"][lk]); put("indoor", L["links"]["indoor"][lk]); put("drop", np.full(n_ut, drop))
        s = cal_lib.channel_spreads(chan)
        for key in cal_lib.SPREAD_KEYS:
            put(key, s[key])
        n_ray = np.array([first(ch["coeff"]).shape[-1] for ch in chan])
        put("n_path", n_ray)
        if c["bw"] > 1e9:                                    # Table 7.8-4 metric 3; also at 60 kHz as a check
            for tag, scs in (("", c["scs"]), ("_60k", 60e3)):
                car = carriers(c, scs)
                sv = np.array([prb_ratios(first(ch["coeff"]), first(ch["delay"]), car, 0)[1] for ch in chan])
                put("SV1" + tag, sv.ravel())
            put("sv_drop", np.full(sv.size, drop))
        lap("metrics", t0)
        info["n_cell"] = gain.shape[1]
        del chan
    return info


def link_index(links, site, ut):
    link_of = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(links["i_tx"], links["i_rx"]))}
    return np.array([link_of[(int(s), int(u))] for s, u in zip(site, ut)])


def eval_channels(c, chan, index, put, drop, n_ratio, port_cl=False):
    car = carriers(c)
    n_ut = index.shape[1]
    r = np.full((n_ut, car.shape[0], n_ratio), np.nan)
    for q in range(n_ut):
        coeff, delay = first(chan[q]["coeff"]), first(chan[q]["delay"])
        r[index[1, q] if index.shape[0] > 1 else q] = prb_ratios(coeff, delay, car, n_ratio)[0]
        if port_cl:                                          # power of BS port 0 at each UT port, link gain included
            put("CL_port", (10.0 * np.log10(np.sum(np.abs(coeff[:, 0, :]) ** 2, axis=-1)))[None, :])
    assert np.all(np.isfinite(r))
    for k in range(n_ratio):
        put(f"R{k + 2}", r[:, :, k].ravel())
    put("sv_drop", np.full(r[:, :, 0].size, drop))


def run_pipe(qd, c, n_drop, n_total, seed0, put, lap, time, make_layout):
    """Layout pipeline: UT grips (Table 7.8-6C) and visibility regions at the BS (Table 7.8-6B, case 2)"""
    feat = c.get("feature", [])
    bs, bs0 = bs_array(qd, c), bs_array(qd, c, port0=True)
    n_ratio = min(len(c["locations"]), bs["port_weights"].shape[1]) - 1
    typ, args = ut_args(c)
    info = {}
    for drop in range(n_drop):
        t0 = time.perf_counter()
        L = make_layout(qd, c, n_total, seed0 + drop)        # UT tilt 45 degrees (ut "B")
        if "grip" in feat:
            L, grip = qd.layout.set_grip(L, {"locations": c["locations"]}, seed=seed0 + drop)
            put("grip", grip)
        else:
            L = qd.layout.set_antenna(L, typ, args, flags="rx")
        L = qd.layout.set_antenna_array(L, bs0)
        lap("layout", t0)
        t0 = time.perf_counter()
        L = qd.layout.init_link_states(L, flags=[f for f in feat if f in ("sns", "nearfield")] or None)
        links = L["links"]
        rays = qd.layout.generate_rays(L)
        lap("rays", t0)
        t0 = time.perf_counter()
        node, site, gain = qd.layout.attach_terminals(L, flags="rsrp", rays=rays)
        lap("attach", t0)
        _, cl, sir, sinr = cal_lib.geometry(gain, c["tx"], c["bw"])
        n_ut = len(node)
        lk = link_index(links, site, np.arange(n_ut))
        put("CL", cl); put("SIR", sir); put("SINR", sinr)
        put("los", links["los"][lk]); put("indoor", links["indoor"][lk]); put("drop", np.full(n_ut, drop))
        t0 = time.perf_counter()
        Ls = qd.layout.set_antenna_array(L, bs)
        Ls["links"] = links
        chan, index = qd.layout.get_channels_from_rays(Ls, [rays[k] for k in lk], i_link=lk, i_tx_node=node)
        assert np.array_equal(index[1], np.arange(n_ut)) and np.array_equal(index[0], node)
        lap("channels", t0)
        t0 = time.perf_counter()
        eval_channels(c, chan, index, put, drop, n_ratio, port_cl=True)
        lap("eigenvalues", t0)
        info["n_cell"] = gain.shape[1]
        del chan, rays
    return info


def run_nf(qd, c, n_drop, n_total, seed0, put, lap, time):
    """Near field (Table 7.8-6A): per drop and distance Z, n UTs per BS sector at Z from the site, 100 % LOS"""
    feat = c.get("feature", [])
    bs = bs_array(qd, c)
    typ, args = ut_args(c)
    ut = qd.arrayant.generate_antenna(typ, center_freq=c["fc"], **args)
    n_ratio = min(ut["port_weights"].shape[1], bs["port_weights"].shape[1]) - 1
    indoor = c["scen"] == "InH_Open"
    h_ut, tilt_ut = (1.0 if indoor else 1.5), (90.0 if c["ut"] == "A" else 45.0)
    kw = dict(bs=[NAN, c["bs_tilt"]]) if "bs_tilt" in c else dict(indoor=[0.0])
    L0 = qd.layout.generate_layout(c["scen"], center_freq=[c["fc"]], n_ut=0, seed=seed0, **kw)
    pos, head = L0["tx"]["pos"], L0["tx"]["orientation"][2]
    n_node = pos.shape[1]
    n_per = max(1, round(n_total / n_node))
    info = dict(n_cell=n_node)
    n_z = len(c["dist"])
    for drop in range(n_drop):                               # all distances in one layout per drop
        rng = np.random.default_rng(seed0 + drop)
        t0 = time.perf_counter()
        node = np.tile(np.repeat(np.arange(n_node), n_per), n_z)
        z = np.repeat(np.asarray(c["dist"], dtype=float), n_node * n_per)
        if indoor:                                           # any azimuth around the BS (one sector, facing down)
            az = rng.uniform(0.0, 2.0 * np.pi, node.size)
        else:                                                # within +-60 degrees of the sector boresight
            az = head[node] + np.radians(rng.uniform(-60.0, 60.0, node.size))
        p = pos[:, node] + np.vstack((z * np.cos(az), z * np.sin(az), np.zeros(node.size)))
        p[2] = h_ut
        L = qd.layout.generate_layout(c["scen"], center_freq=[c["fc"]], n_ut=0, seed=seed0 + drop, ut_pos=p,
                                      ut=[h_ut, NAN, NAN, 0.0, tilt_ut], **kw)
        assert np.allclose(L["tx"]["pos"], pos)
        L = qd.layout.set_antenna_array(qd.layout.set_antenna_array(L, ut, flags="rx"), bs)
        L = qd.layout.init_link_states(L, flags=[f for f in feat if f == "nearfield"] or None)
        L["links"]["los"] = np.ones_like(L["links"]["los"])  # forced LOS (Notes of init_link_states)
        site = node // 3 if not indoor else node
        lk = link_index(L["links"], site, np.arange(node.size))
        rays = qd.layout.generate_rays(L, i_link=lk)
        lap("rays", t0)
        t0 = time.perf_counter()
        chan, index = qd.layout.get_channels_from_rays(L, rays, i_link=lk, i_tx_node=node, flags="nolinkgain")
        assert np.array_equal(index[1], np.arange(node.size)) and np.array_equal(index[0], node)
        lap("channels", t0)
        t0 = time.perf_counter()
        eval_channels(c, chan, index, put, drop, n_ratio)
        put("Z", np.repeat(z, carriers(c).shape[0]))
        put("drop", np.full(node.size, drop))
        put("d2d", np.hypot(*(L["rx"]["pos"][:2] - pos[:2, node])))
        lap("eigenvalues", t0)
        del chan, rays
    return info
