# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.

# Python interface test for quadriga_lib.channel.tdl.
# Scope: argument and output handling, defaults, keywords, stack, uplink, seeds, the corr forms (2D and 3D, real and
# complex), error paths, and closed-form LOS and Doppler-shift checks. The fading statistics are tested in the Catch2 suite (test_get_channels_tdl.cpp).

import sys
import os
import unittest
import numpy as np
import numpy.testing as npt

# Append the directory containing the package to sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
package_path = os.path.join(current_dir, "../../lib")
if package_path not in sys.path:
    sys.path.append(package_path)

import quadriga_lib


class test_case(unittest.TestCase):

    def test_basic(self):
        # Default call: one realisation, one snapshot, one path per table row, delays (1, 1, n_path)
        for model, n_path in (("TDL-A", 23), ("TDL-B", 23), ("TDL-C", 24), ("TDL-D", 14), ("TDL-E", 15), ("NTN-TDL-A", 3),
                              ("NTN-TDL-B", 4), ("NTN-TDL-C", 3), ("NTN-TDL-D", 4)):
            chan = quadriga_lib.channel.tdl(model, 4, 2, seed=1)
            self.assertEqual(len(chan), 1)
            c = chan[0]
            self.assertEqual(c["name"], model + "_0")
            self.assertEqual(len(c["coeff"]), 1)
            self.assertEqual(c["coeff"][0].shape, (2, 4, n_path))
            self.assertTrue(np.iscomplexobj(c["coeff"][0]))
            self.assertEqual(c["delay"][0].shape, (1, 1, n_path))
            self.assertEqual(c["path_gain"][0].shape, (n_path,))
            self.assertAlmostEqual(np.sum(c["path_gain"][0]), 1.0, places=12)
            npt.assert_allclose(c["center_freq"], 3.5e9)
            npt.assert_array_equal(c["tx_pos"], np.zeros((3, 1)))
            npt.assert_array_equal(c["rx_pos"], np.zeros((3, 1)))
        c = quadriga_lib.channel.tdl("TDL-A")[0]
        self.assertEqual(c["coeff"][0].shape, (1, 1, 23))

    def test_fixed_profiles(self):
        # Fixed profiles of TS 38.101-4, TS 36.101 and TS 38.101-5: one path per printed row (LOS rows included), delays
        # in ns as printed
        n_paths = {"TDLA30": 12, "TDLB100": 12, "TDLC300": 12, "TDLC60": 12, "TDLD30": 11, "TDLA10": 16, "TDLD10": 11,
                   "EPA": 7, "EVA": 9, "ETU": 9, "NTN-TDLA100": 3, "NTN-TDLC5": 3}
        for model, n_path in n_paths.items():
            c = quadriga_lib.channel.tdl(model, 2, 2, seed=1, ds_kf=[np.nan])[0]
            self.assertEqual(c["name"], model + "_0")
            self.assertEqual(c["coeff"][0].shape, (2, 2, n_path))
            self.assertAlmostEqual(np.sum(c["path_gain"][0]), 1.0, places=12)
        c = quadriga_lib.channel.tdl("EVA", flags="raw")[0]
        npt.assert_allclose(c["delay"][0].ravel(), np.array([0, 30, 150, 310, 370, 710, 1090, 1730, 2510]) / 1e9, rtol=1e-15)
        npt.assert_allclose(10 * np.log10(c["path_gain"][0]), [0, -1.5, -1.4, -3.6, -0.6, -9.1, -7.0, -12.0, -16.9], atol=1e-12)
        self.assertEqual(quadriga_lib.channel.tdl("EPA", window=[0, 30e-9])[0]["coeff"][0].shape[2], 2)  # Limits included

        # TDLD30 with the 2 x 2 LOS matrix [1 j; 1 -j] of TS 38.101-4, as in the docs: one common phase for all pairs
        H = np.array([[1, 1j], [1, -1j]])
        c = quadriga_lib.channel.tdl("TDLD30", 2, 2, seed=3, los_matrix=H)[0]
        los = c["coeff"][0][:, :, 0] / np.sqrt(c["path_gain"][0][0])
        npt.assert_allclose(los, H * los[0, 0], atol=1e-12)
        self.assertAlmostEqual(abs(los[0, 0]), 1.0, places=12)

    def test_realisations_and_time(self):
        # 3 realisations over 2 ms (3 snapshots); seeds repeat and do not depend on n_drop
        chan = quadriga_lib.channel.tdl("TDL-C", 2, 2, n_drop=3, seed=5, ds_kf=300e-9, time_grid=[2e-3], doppler=50)
        self.assertEqual([c["name"] for c in chan], ["TDL-C_0", "TDL-C_1", "TDL-C_2"])
        self.assertEqual(len(chan[0]["coeff"]), 3)
        self.assertGreater(np.max(np.abs(chan[0]["delay"][0])), 1e-6)
        again = quadriga_lib.channel.tdl("TDL-C", 2, 2, n_drop=1, seed=5, ds_kf=[300e-9], time_grid=[2e-3, 1e-3],
                                         doppler=50.0)
        npt.assert_allclose(again[0]["coeff"][2], chan[0]["coeff"][2], atol=1e-12)
        self.assertGreater(np.abs(chan[1]["coeff"][0] - chan[0]["coeff"][0]).max(), 1e-3)
        self.assertGreater(np.abs(chan[0]["coeff"][2] - chan[0]["coeff"][0]).max(), 1e-3)
        stacked = quadriga_lib.channel.tdl("TDL-C", 2, 2, seed=5, ds_kf=300e-9, time_grid=[2e-3], doppler=50,
                                           stack=True)
        self.assertEqual(stacked[0]["coeff"].shape, (2, 2, 24, 3))
        npt.assert_allclose(stacked[0]["coeff"][:, :, :, 1], chan[0]["coeff"][1], atol=1e-12)
        a = quadriga_lib.channel.tdl("TDL-A")[0]["coeff"][0]
        b = quadriga_lib.channel.tdl("TDL-A")[0]["coeff"][0]
        self.assertGreater(np.abs(a - b).max(), 1e-3)                            # seed -1

    def test_los_closed_form(self):
        # kf_dB = inf: one LOS path sqrt(P) L exp(j (2 pi 0.7 f_D t + phi)), the same phi for all port pairs; L real or
        # complex, [n_rx, n_tx]
        t = np.array([0, 1e-3, 2e-3])
        for L in (np.array([[1.0, 0.5j, -0.8 + 0.3j], [0.2 - 0.1j, 1.5, -1j]]), np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])):
            c = quadriga_lib.channel.tdl("TDL-D", 3, 2, seed=3, ds_kf=[np.nan, np.inf], time_grid=[2e-3, 1e-3],
                                         doppler=40, los_matrix=L, flags="raw")[0]
            P = 10 ** -0.02
            npt.assert_allclose(c["path_gain"][0], [P], rtol=1e-12)
            h = np.stack(c["coeff"], axis=3)[:, :, 0, :]                         # (2, 3, 3)
            phi = h[0, 0, 0] / (np.sqrt(P) * L[0, 0])
            self.assertAlmostEqual(abs(phi), 1.0, places=12)
            ref = np.sqrt(P) * L[:, :, None] * phi * np.exp(2j * np.pi * 0.7 * 40 * t)[None, None, :]
            npt.assert_allclose(h, ref, atol=1e-12)

    def test_doppler_shift(self):
        # With the same seed: the ratio to the call without the shift is exp(j 2 pi f_s t), LOS included
        kw = dict(n_drop=2, seed=9, ds_kf=[np.nan, 3.0], time_grid=[1e-3, 2.5e-4], doppler=30)
        a = quadriga_lib.channel.tdl("TDL-E", 3, 2, **kw)
        b = quadriga_lib.channel.tdl("TDL-E", 3, 2, **{**kw, "doppler": [30, -800.0]})
        for x, y in zip(a, b):
            for s in range(5):
                npt.assert_allclose(y["coeff"][s], x["coeff"][s] * np.exp(-2j * np.pi * 800.0 * 2.5e-4 * s), atol=1e-12)

    def test_inputs_reach_the_table(self):
        g = quadriga_lib.channel.tdl("TDL-D", ds_kf=[np.nan, 20.0])[0]["path_gain"][0]
        self.assertAlmostEqual(10 * np.log10(g[0] / np.sum(g[1:])), 20.0, places=9)
        n_path = lambda **kw: quadriga_lib.channel.tdl("TDL-C", **kw)[0]["coeff"][0].shape[2]
        self.assertEqual(n_path(tx_beam_deg=[60]), 6)                           # Tx and Rx beams differ in TDL-C
        self.assertEqual(n_path(rx_beam_deg=60), 3)
        self.assertEqual(n_path(tx_beam_deg=[60], beam_dir_deg=[-100, np.nan, 0]), 4)
        c = quadriga_lib.channel.tdl("TDL-A", window=[0, 200e-9], flags="raw")[0]
        self.assertEqual(c["coeff"][0].shape[2], 11)
        self.assertTrue(np.all(c["delay"][0] <= 200e-9))
        self.assertAlmostEqual(np.sum(c["path_gain"][0]), 3.0627, places=4)    # Table powers in the window
        self.assertEqual(quadriga_lib.channel.tdl("TDL-A", center_freq=28e9)[0]["center_freq"], 28e9)
        c = quadriga_lib.channel.tdl("TDL-A", 2, 2, seed=1, time_grid=[1e-3], doppler=100, n_sin=1)[0]
        npt.assert_allclose(np.abs(c["coeff"][1]), np.abs(c["coeff"][0]), atol=1e-12)    # One wave: constant magnitude
        a = quadriga_lib.channel.tdl("TDL-A", 2, 2, seed=1, time_grid=[1e-3], doppler=100)[0]
        b = quadriga_lib.channel.tdl("TDL-A", 2, 2, seed=1, time_grid=[1e-3], doppler=100, n_sin=32)[0]
        npt.assert_allclose(a["coeff"][1], b["coeff"][1], atol=1e-14)                  # Default: 32 waves
        quadriga_lib.channel.tdl("TDL-A", corr=None)
        quadriga_lib.channel.tdl("TDL-A", corr=np.zeros((0, 0)))

    def test_corr(self):
        # 2D and 3D, real and complex: the identity gives the channel without corr; a real matrix and the same as a
        # complex 3D array give the same channel; one slice per path; corr changes the fading paths, not the LOS path
        kw = dict(n_drop=2, seed=3, time_grid=[1e-3], doppler=20)
        ref = quadriga_lib.channel.tdl("TDL-D", 2, 2, **kw)
        R = np.array([[1.0, 0.5, 0.2, 0.1], [0.5, 1.0, 0.3, 0.2], [0.2, 0.3, 1.0, 0.4], [0.1, 0.2, 0.4, 1.0]])
        R_in = R.copy()
        for corr in (np.eye(4), np.eye(4, dtype=complex)[:, :, None]):
            c = quadriga_lib.channel.tdl("TDL-D", 2, 2, corr=corr, **kw)
            npt.assert_allclose(c[1]["coeff"][1], ref[1]["coeff"][1], atol=1e-12, rtol=0)
        a = quadriga_lib.channel.tdl("TDL-D", 2, 2, corr=R, **kw)
        b = quadriga_lib.channel.tdl("TDL-D", 2, 2, corr=R.astype(complex)[:, :, None], **kw)
        npt.assert_array_equal(R, R_in)                                                  # Input not modified
        npt.assert_allclose(a[1]["coeff"][1], b[1]["coeff"][1], atol=1e-12, rtol=0)
        npt.assert_allclose(a[1]["coeff"][1][:, :, 0], ref[1]["coeff"][1][:, :, 0], atol=1e-12, rtol=0)
        self.assertGreater(np.max(np.abs(a[1]["coeff"][1][:, :, 1:] - ref[1]["coeff"][1][:, :, 1:])), 1e-3)
        Rp = np.repeat(R[:, :, None], 14, axis=2) * (1 + 0j)
        Rp[:, :, 0] = 0                                                                  # LOS slice: not used
        c = quadriga_lib.channel.tdl("TDL-D", 2, 2, corr=Rp, **kw)
        npt.assert_allclose(c[1]["coeff"][1], a[1]["coeff"][1], atol=1e-12, rtol=0)

    def test_corr_closed_form(self):
        # R = [1, r; conj(r), 1] has the root L = [a, b r / |r|; b conj(r) / |r|, a], a, b = (sqrt(1 + |r|) +- sqrt(1 - |r|)) / 2;
        # each path with corr is L times the same path without it (a transposed or conjugated corr fails)
        r = 0.3 + 0.4j
        m = abs(r)
        a, b = (np.sqrt(1 + m) + np.sqrt(1 - m)) / 2, (np.sqrt(1 + m) - np.sqrt(1 - m)) / 2
        L = np.array([[a, b * r / m], [b * np.conj(r) / m, a]])
        kw = dict(seed=14, time_grid=[2e-3], doppler=40)
        x = quadriga_lib.channel.tdl("TDL-A", 1, 2, **kw)[0]["coeff"]
        y = quadriga_lib.channel.tdl("TDL-A", 1, 2, corr=np.array([[1, r], [np.conj(r), 1]]), **kw)[0]["coeff"]
        for s in range(3):
            npt.assert_allclose(y[s][:, 0, :], L @ x[s][:, 0, :], atol=1e-12, rtol=0)

    def test_uplink(self):
        # Same seed: the transposed downlink, the same name; n_tx, n_rx and los_matrix describe the downlink
        L = np.array([[1.0, 0.5j, -0.8 + 0.3j], [0.2 - 0.1j, 1.5, -1j]])
        kw = dict(n_drop=2, seed=9, time_grid=[1e-3], doppler=[20, 50], los_matrix=L)
        dl = quadriga_lib.channel.tdl("TDL-E", 3, 2, **kw)
        ul = quadriga_lib.channel.tdl("TDL-E", 3, 2, flags="uplink", **kw)
        for d, u in zip(dl, ul):
            self.assertEqual(u["name"], d["name"])
            for s in range(2):
                self.assertEqual(u["coeff"][s].shape, (3, 2, 15))
                npt.assert_allclose(u["coeff"][s], np.transpose(d["coeff"][s], (1, 0, 2)), atol=1e-14)
                npt.assert_array_equal(u["delay"][s], d["delay"][s])

    def test_keywords(self):
        # n_tx and n_rx are positional, the rest keyword-only
        quadriga_lib.channel.tdl("TDL-A", 2, 2)
        with self.assertRaises(TypeError):
            quadriga_lib.channel.tdl("TDL-A", 2, 2, 3.5e9)

    def test_errors(self):
        L = np.ones((2, 3))
        cases = [
            (dict(model="CDL-A"), "Input 'model' must be one of 'TDL-A', 'TDL-B', 'TDL-C', 'TDL-D', 'TDL-E', 'NTN-TDL-A', 'NTN-TDL-B', 'NTN-TDL-C', 'NTN-TDL-D', 'TDLA30', 'TDLB100', 'TDLC300', 'TDLC60', 'TDLD30', 'TDLA10', 'TDLD10', 'EPA', 'EVA', 'ETU', 'NTN-TDLA100', 'NTN-TDLC5'."),
            (dict(model="TDL-A", n_tx=0), "Input 'n_tx' must be at least 1."),
            (dict(model="TDL-A", center_freq=0.0), "Input 'center_freq' must be finite and > 0."),
            (dict(model="TDL-A", n_drop=0), "Input 'n_drop' must be at least 1."),
            (dict(model="TDL-A", seed=-2), "Input 'seed' must be >= 0, or -1 for the system random device."),
            (dict(model="TDL-A", doppler=-1.0), "Input 'doppler' must hold a finite max_doppler >= 0 and a finite doppler_shift."),
            (dict(model="TDL-A", doppler=[0.0, 0.0, 0.0]), "Input 'doppler' must have at most 2 entries: [max_doppler, doppler_shift]."),
            (dict(model="TDL-A", corr=np.eye(2, dtype=complex)),
             "Input 'corr' must be empty or of size [1, 1, 1] or [1, 1, 23] (port pairs, paths)."),
            (dict(model="TDL-A", n_rx=2, corr=np.array([[1.0, 0.5j], [0.5j, 1.0]])),
             "Input 'corr' must be Hermitian within 1e-6 times its largest diagonal value."),
            (dict(model="TDL-A", n_tx=3, n_rx=2, los_matrix=L),
             "Input 'los_matrix' must be empty for 'TDL-A', which has no LOS path."),
            (dict(model="TDL-D", n_tx=2, n_rx=3, los_matrix=L), "Input 'los_matrix' must be empty or of size [n_rx, n_tx]."),
            (dict(model="TDL-A", n_sin=0), "Input 'n_sin' must be at least 1."),
            (dict(model="TDL-A", flags="yes"), "Input 'flags' has the unknown flag 'yes'; allowed: 'uplink', 'raw'."),
            (dict(model="TDL-A", ds_kf=[np.nan, 3.0]), "Input 'ds_kf' must not set 'kf_dB' for 'TDL-A', which has no LOS path."),
            (dict(model="TDL-A", beam_dir_deg=[10.0, np.nan, 0.0]),
             "Input 'beam_dir_deg' gives a Tx direction, but 'tx_beam_deg' is empty."),
            (dict(model="TDL-A", window=[1e-6]),
             "Input 'window' must be empty or hold 2 finite values {start, end} in [s] with 0 <= start <= end."),
            (dict(model="TDLA30", ds_kf=30e-9), "Input 'ds_kf' must not set 'ds' for 'TDLA30', which keeps its printed delays."),
            (dict(model="TDLD30", ds_kf=[np.nan, 12.0]),
             "Input 'ds_kf' must not set 'kf_dB' for 'TDLD30', which keeps its printed powers."),
            (dict(model="EPA", tx_beam_deg=[60.0]), "Input 'tx_beam_deg' must be empty for 'EPA', which has no angles."),
            (dict(model="ETU", n_tx=3, n_rx=2, los_matrix=L), "Input 'los_matrix' must be empty for 'ETU', which has no LOS path."),
        ]
        for kw, msg in cases:
            with self.assertRaises(ValueError) as cm:
                quadriga_lib.channel.tdl(**kw)
            self.assertEqual(str(cm.exception), msg)


if __name__ == "__main__":
    unittest.main()
