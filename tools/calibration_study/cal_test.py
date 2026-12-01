# SPDX-License-Identifier: Apache-2.0
# Part of quadriga-lib, see LICENSE for terms.
"""Checks of the prototypes in cal_lib.py against independent calculations: python cal_test.py"""
import numpy as np

import cal_lib as cl

rng = np.random.default_rng(1)


def check(name, a, b, tol):
    err = float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
    print(f"{'ok  ' if err <= tol else 'FAIL'} {name}: max. deviation {err:.2e} (bound {tol:.0e})")
    return err <= tol


ok = []

# Geometry: three cells at 0, -3 and -10 dB relative, and the noise floor of 20 MHz with NF 9 dB
g = np.array([[-100.0, -103.0, -110.0], [-90.0, -80.0, -95.0]])
s, c, sir, sinr = cl.geometry(g, 49.0, 20e6)
i0 = 10 ** -10.3 + 10 ** -11.0
n_mw = 10 ** (0.1 * (-174 + 10 * np.log10(20e6) + 9))
ok.append(check("geometry serving, CL", np.r_[s, c], [0, 1, -100, -80], 0))
ok.append(check("geometry SIR", sir[0], 10 * np.log10(10 ** -10.0 / i0), 1e-9))
ok.append(check("geometry SINR", sinr[0], 10 * np.log10(10 ** 4.9 * 10 ** -10.0 / (10 ** 4.9 * i0 + n_mw)), 1e-9))

# Delay spread: two equal paths 100 ns apart have 50 ns
ok.append(check("delay spread", cl.delay_spread(np.array([0, 1e-7]), np.array([2.0, 2.0])), 5e-8, 1e-18))

# Two equal paths at +-d: A-1 gives sqrt(-2 ln cos d), the other two definitions give d (for d < 90 deg)
d = np.radians(30.0)
a, p = np.array([d, -d]) + np.pi, np.ones(2)                # across the +-180 deg cut
ok.append(check("A-1, two paths", cl.circular_spread(a, p), np.degrees(np.sqrt(-2 * np.log(np.cos(d)))), 1e-9))
ok.append(check("TR 25.996, two paths", cl.spread_25996(a, p), 30.0, 1e-6))
ok.append(check("second moment, two paths", cl.second_moment_spread(a, p), 30.0, 1e-9))


def brute_25996(a, p, n=7200):
    p = p / p.sum()
    best = np.inf
    for s in np.arange(n) * 2 * np.pi / n:
        x = np.mod(a + s + np.pi, 2 * np.pi) - np.pi
        best = min(best, np.sqrt(p @ (x - p @ x) ** 2))
    return np.degrees(best)


dev = []
for _ in range(40):
    a, p = rng.uniform(-np.pi, np.pi, 25), rng.exponential(size=25)
    dev.append(cl.spread_25996(a, p) - brute_25996(a, p))
ok.append(check("TR 25.996, 40 random links against a search over 7200 shifts", dev, np.zeros(40), 1e-6))

# PRB eigenvalues against a direct DFT at each subcarrier and the loop over the subcarriers
coeff = rng.normal(size=(2, 4, 9)) + 1j * rng.normal(size=(2, 4, 9))
delay = rng.uniform(0, 1e-6, size=(2, 4, 9))
car = cl.prb_carriers(100, 15e3, [0, 37, 99])
ref = np.zeros((3, 2))
for k in range(3):
    R = np.zeros((2, 2), complex)
    for f in car[k]:
        H = np.sum(coeff * np.exp(-2j * np.pi * f * delay), axis=2)
        R += H @ H.conj().T / 12
    ref[k] = np.sort(np.linalg.eigvalsh(R))[::-1]
ok.append(check("PRB eigenvalues", cl.prb_eigenvalues(coeff, delay, car) / ref, np.ones((3, 2)), 2e-4))

# calc_angular_spread uses the second moment about the circular mean (needs quadriga_lib)
try:
    import quadriga_lib as qd
except ImportError:
    print("     quadriga_lib not found: calc_angular_spread not compared")
else:
    a, e, p = rng.uniform(-3, 3, 40), rng.uniform(-0.5, 0.5, 40), rng.exponential(size=40)
    r = qd.channel.calc_angular_spread([a], [e], [p], wrapping=False)
    lib = np.degrees([np.asarray(r[0]).ravel()[0], np.asarray(r[1]).ravel()[0]])
    ok.append(check("second moment against calc_angular_spread", lib, [cl.second_moment_spread(a, p), cl.second_moment_spread(e, p)], 1e-4))
    print("     same paths, azimuth: A-1 %.1f, TR 25.996 %.1f, calc_angular_spread %.1f deg"
          % (cl.circular_spread(a, p), cl.spread_25996(a, p), lib[0]))

raise SystemExit(0 if all(ok) else 1)
