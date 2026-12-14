# SPDX-License-Identifier: Apache-2.0
# Part of quadriga-lib, see LICENSE for terms.
"""Single measurements quoted in the report: python cal_probes.py <out.json>

memory: resident memory around generate_rays for 10,830 links and several thread counts (Linux with glibc only)
sector: time of get_channels_tr38901 with the serving sector and with all sectors of the serving site, configuration 3B;
        idle machine, every call waits for a load average below 2
oxygen: oxygen loss of the links of one drop (UMi, 60 GHz, 570 UTs) and the share of UTs that change the serving cell"""
import ctypes
import gc
import json
import os
import subprocess
import sys
import time

import numpy as np
import quadriga_lib as qd

import cal_cases
import cal_lib
import cal_run
from cal_timing import MAX_LOAD, load


def rss_gb():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGESIZE") / 1e9


def peak_gb():
    with open("/proc/self/status") as f:
        return next(int(s.split()[1]) * 1024 / 1e9 for s in f if s.startswith("VmHWM"))


def memory():
    """One measurement in this process; the thread count is set by OMP_NUM_THREADS"""
    layout = qd.layout.init_link_states(qd.layout.generate_layout("UMa", [6e9], n_ut=10, seed=1))
    out = dict(start=rss_gb(), links=len(layout["links"]["i_tx"]))
    rays = qd.layout.generate_rays(layout)
    out.update(with_rays=rss_gb(), peak=peak_gb())
    out["arrays_kB_per_link"] = np.mean([sum(v.nbytes for v in r[0].values() if hasattr(v, "nbytes")) for r in rays]) / 1e3
    del rays
    gc.collect()
    out["after_delete"] = rss_gb()
    ctypes.CDLL("libc.so.6").malloc_trim(0)
    out["after_malloc_trim"] = rss_gb()
    return out


def sector():
    bs = qd.arrayant.generate_antenna("3GPP", center_freq=7e9, panel=[8, 16], spacing=[0.5, 0.5], pol=[3, 2])
    ut = qd.arrayant.generate_antenna("3GPP-UT", center_freq=7e9, locations=[1, 7, 3, 5])
    out = []
    for links in ("serving", "site") * 2:
        while load() >= MAX_LOAD:
            time.sleep(5.0)
        l0, t0 = load(), time.perf_counter()
        chan, _, _, _ = qd.channel.tr38901(bs, ut, "UMi", 7e9, n_ut=4, seed=5, ut=[float("nan")] * 4 + [45.0],
                                           flags=["wrap", "nolinkgain"] + ([links] if links != "serving" else []))
        out.append(dict(links=links, channels=len(chan), time=time.perf_counter() - t0, load_before=l0))
    return out


def oxygen():
    c = cal_cases.cases()["o2_UMi_60"]
    layout = cal_run.make_layout(qd, c, 570, 1)
    layout = qd.layout.init_link_states(cal_run.set_antennas(qd, layout, c, "config1"))
    rays = qd.layout.generate_rays(layout)
    lossy = [[cal_lib.apply_oxygen(r[0], c["fc"])] for r in rays]
    loss = np.array([10.0 * np.log10(a[0]["power"].sum() / b[0]["power"].sum()) for a, b in zip(rays, lossy)])
    node0, _, _ = qd.layout.attach_terminals(layout, flags="rsrp", rays=rays)
    node1, site, _ = qd.layout.attach_terminals(layout, flags="rsrp", rays=lossy)
    serving = np.asarray(layout["links"]["i_tx"]) == site[layout["links"]["i_rx"]]
    q = lambda x: np.percentile(x, [5, 50, 95]).round(2).tolist()
    return dict(serving_loss_dB_p5_p50_p95=q(loss[serving]), all_loss_dB_p5_p50_p95=q(loss),
                changed_serving_share=float(np.mean(node0 != node1)))


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    if sys.argv[1] == "--memory":
        return print(json.dumps(memory()))
    res = dict(memory={})
    for n in (1, 8, 16, 32):
        r = subprocess.run([sys.executable, __file__, "--memory"], check=True, capture_output=True, text=True,
                           env=dict(os.environ, OMP_NUM_THREADS=str(n)))
        res["memory"][n] = json.loads(r.stdout)
    res["oxygen"] = oxygen()
    res["sector"] = sector()
    with open(sys.argv[1], "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
