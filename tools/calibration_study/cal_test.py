# SPDX-License-Identifier: Apache-2.0
# Part of quadriga-lib, see LICENSE for terms.
"""Checks of the evaluation in cal_lib.py and of the library functions it uses against direct formulas: python cal_test.py"""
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


# Direct formulas of the three angular spread definitions and the delay spread
def a1(a, p):                                                # TR 38.901 eq. (A-1)
    r = np.abs(np.sum(p * np.exp(1j * a))) / p.sum()
    return np.degrees(np.sqrt(-2.0 * np.log(r)))


def rms(a, p):                                               # second moment about the circular mean, wrapped deviations
    p = p / p.sum()
    d = np.angle(np.exp(1j * (a - np.angle(np.sum(p * np.exp(1j * a))))))
    return np.degrees(np.sqrt(p @ d ** 2))


def tr25996(a, p, n=7200):                                   # TR 25.996: smallest RMS spread over all shifts (search)
    p = p / p.sum()
    best = np.inf
    for s in np.arange(n) * 2 * np.pi / n:
        x = np.mod(a + s + np.pi, 2 * np.pi) - np.pi
        best = min(best, np.sqrt(p @ (x - p @ x) ** 2))
    return np.degrees(best)


def ds(t, p):
    p = p / p.sum()
    return np.sqrt(p @ (t - p @ t) ** 2)


# Two equal paths at +-d across the +-180 deg cut: A-1 gives sqrt(-2 ln cos d), the other two definitions give d
d = np.radians(30.0)
two = [np.array([d, -d]) + np.pi]
z = [np.zeros(2)]
r = cl.spreads([np.array([0.0, 1e-7])], [np.ones(2)], two, z, two, z)
ok.append(check("delay spread, two paths", r["DS"], 50.0, 1e-9))
ok.append(check("A-1, two paths", r["ASD"], np.degrees(np.sqrt(-2 * np.log(np.cos(d)))), 1e-9))
ok.append(check("TR 25.996, two paths", r["ASD_T"], 30.0, 1e-9))
ok.append(check("second moment, two paths", r["ASD_M"], 30.0, 1e-9))

# 40 random links with 25 paths: library against the formulas above (search over 7200 shifts for TR 25.996)
n = 40
t = [rng.uniform(0, 1e-6, 25) for _ in range(n)]
p = [rng.exponential(size=25) for _ in range(n)]
az = [rng.uniform(-np.pi, np.pi, 25) for _ in range(n)]
el = [rng.uniform(-0.5, 0.5, 25) for _ in range(n)]
r = cl.spreads(t, p, az, el, az, el)
ok.append(check("delay spread, 40 links (ns)", r["DS"], [1e9 * ds(*x) for x in zip(t, p)], 1e-9))
ok.append(check("A-1, 40 links", r["ASA"], [a1(a, q) for a, q in zip(az, p)], 1e-9))
ok.append(check("TR 25.996, 40 links", r["ASA_T"], [tr25996(a, q) for a, q in zip(az, p)], 1e-6))
ok.append(check("second moment, 40 links", r["ASA_M"], [rms(a, q) for a, q in zip(az, p)], 1e-9))
ok.append(check("second moment of the elevation, 40 links", r["ZSA_M"], [rms(e, q) for e, q in zip(el, p)], 1e-9))

# PRB eigenvalues against a direct DFT at each subcarrier and the mean covariance over the 12 subcarriers of a PRB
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
ok.append(check("PRB eigenvalues, relative", cl.prb_eigenvalues(coeff, delay, car) / ref, np.ones((3, 2)), 2e-4))

raise SystemExit(0 if all(ok) else 1)
