# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.

# Python interface test for quadriga_lib.channel.cdl.
# Scope: argument and output handling, defaults, keywords, stack, uplink, seeds, error paths, and one closed-form LOS
# check. The channels are tested in the Catch2 suite (test_get_channels_cdl.cpp).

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

    def setUp(self):
        self.bs = quadriga_lib.arrayant.generate_antenna("3gpp", 10.0, center_freq=3.5e9, panel=[2, 1, 1, 1], pol=[3, 1])
        self.ut = quadriga_lib.arrayant.generate_antenna("xpol", 10.0)
        self.iso = quadriga_lib.arrayant.generate_antenna("iso", 10.0)

    def test_basic(self):
        # Default call: one realisation, one snapshot, 4 BS ports, 2 UT ports, one path per table row
        for model, n_path in (("CDL-A", 23), ("CDL-B", 23), ("CDL-C", 24), ("CDL-D", 14), ("CDL-E", 15), ("NTN-CDL-A", 3),
                              ("NTN-CDL-B", 4), ("NTN-CDL-C", 3), ("NTN-CDL-D", 4)):
            chan = quadriga_lib.channel.cdl(self.bs, self.ut, model, seed=1)
            self.assertEqual(len(chan), 1)
            c = chan[0]
            self.assertEqual(c["name"], model + "_0")
            self.assertEqual(len(c["coeff"]), 1)
            self.assertEqual(c["coeff"][0].shape, (2, 4, n_path))
            self.assertEqual(c["delay"][0].shape, (2, 4, n_path))
            self.assertTrue(np.iscomplexobj(c["coeff"][0]))
            self.assertEqual(c["path_gain"][0].shape, (n_path,))
            self.assertAlmostEqual(np.sum(c["path_gain"][0]), 1.0, places=12)
            self.assertEqual(c["path_angles"][0].shape, (n_path, 4))
            npt.assert_allclose(c["center_freq"], 3.5e9)
            npt.assert_array_equal(c["tx_pos"], np.zeros((3, 1)))

    def test_ntn_elevation(self):
        # NTN-CDL-C at a satellite elevation of 70 deg: all EOD -70 deg, all EOA 20 deg higher than in the table (50 deg)
        a0 = quadriga_lib.channel.cdl(self.iso, self.iso, "NTN-CDL-C", seed=1)[0]["path_angles"][0]
        a = quadriga_lib.channel.cdl(self.iso, self.iso, "NTN-CDL-C", seed=1, mean_deg=[np.nan, np.nan, -70])[0]["path_angles"][0]
        npt.assert_allclose(a[:, 1], np.full(3, np.deg2rad(-70)), atol=1e-14)
        npt.assert_allclose(a[:, 3], a0[:, 3] + np.deg2rad(20), atol=1e-14)
        npt.assert_allclose(a[0, 3], np.deg2rad(70), atol=1e-14)
        # 30 deg: the EOA 20 deg lower; with "keeplos" and a ZSA request, the LOS arrives at 30 deg; a given EOA mean
        # is the final mean, without the shift
        b = quadriga_lib.channel.cdl(self.iso, self.iso, "NTN-CDL-C", seed=1, mean_deg=[np.nan, np.nan, -30])[0]["path_angles"][0]
        npt.assert_allclose(b[:, 3], a0[:, 3] - np.deg2rad(20), atol=1e-14)
        k = quadriga_lib.channel.cdl(self.iso, self.iso, "NTN-CDL-C", seed=1, spread_deg=[np.nan, np.nan, np.nan, 2],
                                     mean_deg=[np.nan, np.nan, -30], flags=["normalize", "keeplos"])[0]["path_angles"][0]
        npt.assert_allclose(k[0, 3], np.deg2rad(30), atol=1e-12)
        m1 = quadriga_lib.channel.cdl(self.iso, self.iso, "NTN-CDL-C", seed=1, mean_deg=[np.nan, np.nan, -70, 35])[0]
        m2 = quadriga_lib.channel.cdl(self.iso, self.iso, "NTN-CDL-C", seed=1, mean_deg=[np.nan, np.nan, np.nan, 35])[0]
        npt.assert_allclose(m1["path_angles"][0][:, 3], m2["path_angles"][0][:, 3], atol=1e-14)
        with self.assertRaises(ValueError) as e:
            quadriga_lib.channel.cdl(self.iso, self.iso, "NTN-CDL-C", mean_deg=[np.nan, np.nan, 10])
        self.assertEqual(str(e.exception), "Input 'mean_deg' must hold an EOD in [-90, 0) deg for 'NTN-CDL-C': minus the "
                                           "satellite elevation, which must be in (0, 90] deg.")

    def test_realisations_and_time(self):
        # 3 realisations over 2 ms (3 snapshots); the UT moves along x; seeds repeat and do not depend on n_drop
        chan = quadriga_lib.channel.cdl(self.bs, self.ut, "CDL-C", 3.5e9, n_drop=3, seed=5, ds_kf=300e-9,
                                        time_grid=[2e-3], rx_velocity=[10, 0, 0])
        self.assertEqual([c["name"] for c in chan], ["CDL-C_0", "CDL-C_1", "CDL-C_2"])
        self.assertEqual(len(chan[0]["coeff"]), 3)
        npt.assert_allclose(chan[0]["rx_pos"], [[0, 0.01, 0.02], [0, 0, 0], [0, 0, 0]], atol=1e-15)
        again = quadriga_lib.channel.cdl(self.bs, self.ut, "CDL-C", 3.5e9, n_drop=1, seed=5, ds_kf=[300e-9],
                                         time_grid=[2e-3, 1e-3], rx_velocity=np.array([[10.0], [0.0], [0.0]]))
        npt.assert_allclose(again[0]["coeff"][2], chan[0]["coeff"][2], atol=1e-12)
        self.assertGreater(np.abs(chan[1]["coeff"][0] - chan[0]["coeff"][0]).max(), 1e-3)
        stacked = quadriga_lib.channel.cdl(self.bs, self.ut, "CDL-C", n_drop=1, seed=5, ds_kf=300e-9,
                                           time_grid=[2e-3], rx_velocity=[10, 0, 0], stack=True)
        self.assertEqual(stacked[0]["coeff"].shape, (2, 4, 24, 3))
        npt.assert_allclose(stacked[0]["coeff"][:, :, :, 1], chan[0]["coeff"][1], atol=1e-12)

    def test_los_closed_form(self):
        # CDL-D LOS with co-located isotropic elements: amplitude sqrt(P_LOS); the moving UT gives the Doppler phase
        # k0 (u_rx . v) t with the arrival direction AOA -180 deg, EOA 8.5 deg (ZOA 81.5 deg)
        pdB = np.array([-0.2, -13.5, -18.8, -21, -22.8, -17.9, -20.1, -21.9, -22.9, -27.8, -23.6, -24.8, -30, -27.7])
        P = 10 ** (0.1 * pdB[0]) / np.sum(10 ** (0.1 * pdB))
        v = np.array([3.0, -4.0, 2.0])
        chan = quadriga_lib.channel.cdl(self.iso, self.iso, "CDL-D", 2e9, seed=3, time_grid=[2e-3, 1e-3], rx_velocity=v)
        h = np.array([c[0, 0, 0] for c in chan[0]["coeff"]])
        npt.assert_allclose(np.abs(h), np.sqrt(P), rtol=1e-9)
        el = np.deg2rad(8.5)
        u = np.array([-np.cos(el), 0.0, np.sin(el)])
        k0 = 2 * np.pi * 2e9 / 299792458.0
        npt.assert_allclose(h / h[0], np.exp(1j * k0 * (u @ v) * np.array([0, 1e-3, 2e-3])), atol=1e-9)
        npt.assert_allclose(chan[0]["path_gain"][0][0], P, rtol=1e-12)

    def test_angle_inputs(self):
        # K-factor, spread, mean and window reach the table; path_angles in the channel order [AOD, EOD, AOA, EOA]
        ref = quadriga_lib.channel.cdl(self.iso, self.iso, "CDL-D", seed=1)[0]
        c = quadriga_lib.channel.cdl(self.iso, self.iso, "CDL-D", seed=1, ds_kf=[np.nan, 20.0])[0]
        g = c["path_gain"][0]
        self.assertAlmostEqual(10 * np.log10(g[0] / np.sum(g[1:])), 20.0, places=9)
        c = quadriga_lib.channel.cdl(self.iso, self.iso, "CDL-D", seed=1, mean_deg=[np.nan, np.nan, np.nan, 20.0])[0]
        a, a0 = c["path_angles"][0], ref["path_angles"][0]
        npt.assert_allclose(a[:, :3], a0[:, :3], atol=1e-12)
        self.assertGreater(np.abs(a[:, 3] - a0[:, 3]).max(), 0.01)
        c = quadriga_lib.channel.cdl(self.iso, self.iso, "CDL-D", seed=1, spread_deg=[5], flags=["normalize", "keeplos"])[0]
        npt.assert_allclose(c["path_angles"][0][0, :], a0[0, :], atol=1e-12)    # LOS direction kept
        c0 = quadriga_lib.channel.cdl(self.bs, self.ut, "CDL-B", seed=1, spread_deg=[5])[0]
        c = quadriga_lib.channel.cdl(self.bs, self.ut, "CDL-B", seed=1, spread_deg=[5], flags=["normalize", "scale"])[0]
        self.assertGreater(np.abs(c["coeff"][0] - c0["coeff"][0]).max(), 1e-3)    # Other ray offsets
        c = quadriga_lib.channel.cdl(self.iso, self.iso, "CDL-B", seed=1, flags=[])[0]
        self.assertGreater(np.sum(c["path_gain"][0]), 2.0)                        # Table powers
        c = quadriga_lib.channel.cdl(self.iso, self.iso, "CDL-A", seed=1, window=[0, 200e-9], flags=[])[0]
        self.assertLess(c["coeff"][0].shape[2], 23)
        self.assertTrue(np.all(c["delay"][0] <= 200e-9))

    def test_uplink(self):
        # Same seed: the transposed downlink, ends swapped, same name
        kw = dict(n_drop=2, seed=9, time_grid=[1e-3], tx_velocity=[1, 2, 0], rx_velocity=[0, -3, 1],
                  tx_orientation=[0.1, -0.2, 0.3], rx_orientation=[0, 0, 1.2])
        dl = quadriga_lib.channel.cdl(self.bs, self.ut, "CDL-B", **kw)
        ul = quadriga_lib.channel.cdl(self.bs, self.ut, "CDL-B", flags=["uplink", "normalize"], **kw)
        npt.assert_allclose(dl[0]["tx_pos"][:, 1], [1e-3, 2e-3, 0], atol=1e-15)
        npt.assert_allclose(dl[0]["tx_orientation"][:, 0], [0.1, -0.2, 0.3], atol=0)
        npt.assert_allclose(dl[0]["rx_orientation"][:, 0], [0, 0, 1.2], atol=0)
        for d, u in zip(dl, ul):
            self.assertEqual(u["name"], d["name"])
            npt.assert_array_equal(u["tx_pos"], d["rx_pos"])
            npt.assert_array_equal(u["rx_orientation"], d["tx_orientation"])
            for s in range(2):
                self.assertEqual(u["coeff"][s].shape, (4, 2, 23))
                npt.assert_allclose(u["coeff"][s], np.transpose(d["coeff"][s], (1, 0, 2)), atol=1e-14)
                npt.assert_allclose(u["path_angles"][s][:, [2, 3, 0, 1]], d["path_angles"][s], atol=0)

    def test_corr(self):
        # return_corr: (chan, corr) with corr complex (n_pair, n_pair, n_path); without it, chan alone; the same channels
        chan = quadriga_lib.channel.cdl(self.bs, self.ut, "CDL-D", seed=4, time_grid=[2e-3], rx_velocity=[3, 0, 0])
        self.assertIsInstance(chan, list)
        out = quadriga_lib.channel.cdl(self.bs, self.ut, "CDL-D", seed=4, time_grid=[2e-3], rx_velocity=[3, 0, 0],
                                       return_corr=True)
        self.assertIsInstance(out, tuple)
        self.assertEqual(len(out), 2)
        c, corr = out
        self.assertEqual(corr.shape, (8, 8, 14))
        self.assertEqual(corr.dtype, np.complex128)
        npt.assert_allclose(c[0]["coeff"][1], chan[0]["coeff"][1], atol=1e-14)
        npt.assert_allclose(corr, np.conj(np.transpose(corr, (1, 0, 2))), atol=1e-14)
        self.assertIsInstance(quadriga_lib.channel.cdl(self.bs, self.ut, "CDL-D", return_corr=None), list)
        # LOS slice: vec(l) vec(l)^H with l from the line of the docs (column-major vec, pair i_rx + n_rx i_tx)
        l = c[0]["coeff"][0][:, :, 0] / np.sqrt(c[0]["path_gain"][0][0])
        v = l.flatten(order="F")
        npt.assert_allclose(corr[:, :, 0], np.outer(v, np.conj(v)), atol=1e-12)
        # Uplink and another seed: the same corr (it describes the downlink)
        _, corr_ul = quadriga_lib.channel.cdl(self.bs, self.ut, "CDL-D", seed=5, flags=["uplink", "normalize"], return_corr=True)
        npt.assert_allclose(corr_ul, corr, atol=1e-12)
        # The TDL of the same letter takes corr and l
        t = quadriga_lib.channel.tdl("TDL-D", 4, 2, n_drop=2, seed=1, corr=corr, los_matrix=l)
        self.assertEqual(t[0]["coeff"][0].shape, (2, 4, 14))

    def test_defaults(self):
        # Without a seed, two calls differ (seed -1); unknown dict keys are rejected unless strict=False
        a = quadriga_lib.channel.cdl(self.bs, self.ut, "CDL-A")[0]["coeff"][0]
        b = quadriga_lib.channel.cdl(self.bs, self.ut, "CDL-A")[0]["coeff"][0]
        self.assertGreater(np.abs(a - b).max(), 1e-3)
        tx = dict(self.iso)
        tx["unknown_key"] = 1
        with self.assertRaises(ValueError):
            quadriga_lib.channel.cdl(tx, self.iso, "CDL-A")
        quadriga_lib.channel.cdl(tx, self.iso, "CDL-A", strict=False)

    def test_keywords(self):
        # center_freq is positional, the rest keyword-only
        quadriga_lib.channel.cdl(self.iso, self.iso, "CDL-A", 3.5e9)
        with self.assertRaises(TypeError):
            quadriga_lib.channel.cdl(self.iso, self.iso, "CDL-A", 3.5e9, 2)

    def test_errors(self):
        cases = [
            (dict(model="TDL-A"), "Input 'model' must be one of 'CDL-A', 'CDL-B', 'CDL-C', 'CDL-D', 'CDL-E', 'NTN-CDL-A', "
                                   "'NTN-CDL-B', 'NTN-CDL-C', 'NTN-CDL-D'."),
            (dict(model="CDL-A", center_freq=0.0), "Input 'center_freq' must be finite and > 0."),
            (dict(model="CDL-A", n_drop=0), "Input 'n_drop' must be at least 1."),
            (dict(model="CDL-A", seed=-2), "Input 'seed' must be >= 0, or -1 for the system random device."),
            (dict(model="CDL-A", ds_kf=[np.nan, 3.0]), "Input 'ds_kf' must not set 'kf_dB' for 'CDL-A', which has no LOS path."),
            (dict(model="CDL-A", rx_velocity=[1, 2]), "Input 'rx_velocity' must be empty or hold 3 finite values, [3, 1] or [1, 3]."),
            (dict(model="CDL-A", flags="keeplos"), "Flag 'keeplos' cannot be set for 'CDL-A', which has no LOS path."),
            (dict(model="CDL-A", flags="yes"), "Input 'flags' has the unknown flag 'yes'; allowed: 'uplink', 'normalize', 'keeplos', 'scale'."),
            (dict(model="CDL-A", window=[1e-6]),
             "Input 'window' must be empty or hold 2 finite values {start, end} in [s] with 0 <= start <= end."),
        ]
        for kw, msg in cases:
            with self.assertRaises(ValueError) as cm:
                quadriga_lib.channel.cdl(self.iso, self.iso, **kw)
            self.assertEqual(str(cm.exception), msg)


if __name__ == "__main__":
    unittest.main()
