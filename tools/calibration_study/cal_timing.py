# SPDX-License-Identifier: Apache-2.0
# Part of quadriga-lib, see LICENSE for terms.
"""Run time and memory of the calibration steps: python cal_timing.py <out.json>

Run it on an idle machine with the default OpenMP wait policy. Every entry waits until the load average (1 min) is below
MAX_LOAD, also for its own predecessor to decay, and stores the load before and after it. Every entry runs in a process
of its own, so that the peak memory is that of the entry."""
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = [("ls_UMi_6", 10, 570), ("ls_InH_6", 10, 576), ("inf_SH_3.5", 4, 540), ("full1_UMi_6", 4, 570), ("full1_InH_6", 4, 576),
         ("full2_UMi_6", 4, 570), ("full3B_UMi_7", 2, 285)]
THREADS = [1, 2, 4, 8, 16, 32]
MAX_LOAD = 2.0


def load():
    with open("/proc/loadavg") as f:
        return float(f.read().split()[0])


def one(case, drops, uts, env=None):
    while load() >= MAX_LOAD:
        time.sleep(5.0)
    with tempfile.TemporaryDirectory() as d:
        e = dict(os.environ, OPENBLAS_NUM_THREADS="1", **(env or {}))
        t0, l0 = time.perf_counter(), load()
        subprocess.run([sys.executable, os.path.join(HERE, "cal_run.py"), d, case, str(drops), str(uts)], check=True, env=e,
                       stdout=subprocess.DEVNULL)
        wall = time.perf_counter() - t0
        info = json.loads(str(np.load(os.path.join(d, case + ".npz"))["info"]))
    info.update(wall=wall, load_before=l0, load_after=load(), env=env or {})
    print(case, env or "", f"wall {wall:.1f} s, peak {info['peak_GB']:.2f} GB, load {l0:.1f}",
          {k: round(v, 2) for k, v in info["time"].items()}, flush=True)
    return info


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    res = dict(cases=[one(*c) for c in CASES],
               threads=[one("full1_UMi_6", 2, 570, dict(OMP_NUM_THREADS=str(n))) for n in THREADS],
               channels=[one("full3B_UMi_7", 1, 171, dict(OMP_NUM_THREADS=str(n))) for n in (1, 8, 32)],
               passive=[one("full1_UMi_6", 4, 570, dict(OMP_WAIT_POLICY="passive")),
                        one("ls_UMi_6", 10, 570, dict(OMP_WAIT_POLICY="passive"))])
    with open(sys.argv[1], "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
