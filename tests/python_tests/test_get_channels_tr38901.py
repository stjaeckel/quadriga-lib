# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.

# Python interface test for quadriga_lib.channel.tr38901.
# Scope: argument and output handling, index base, defaults, keywords, stack, error paths.
# The channels are tested in the Catch2 suite (test_get_channels_tr38901.cpp).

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
        self.bs = quadriga_lib.arrayant.generate_antenna("3gpp", 10.0, center_freq=3.5e9, panel=[2, 1, 1, 1])
        self.ut = quadriga_lib.arrayant.generate_antenna("xpol", 10.0)

    def test_basic(self):
        # One site with 3 sectors, 2 UTs per cell: 6 channels, UT fastest; 0-based chan_ind
        chan, gain_dB, layout, chan_ind = quadriga_lib.channel.tr38901(self.bs, self.ut, "UMa", 3.5e9, n_ut=2, seed=7, grid=[0])
        self.assertEqual(len(chan), 6)
        self.assertEqual(gain_dB.shape, (6, 3))
        self.assertEqual(chan_ind.shape, (5, 6))
        self.assertEqual(chan_ind.dtype, np.int64)
        npt.assert_array_equal(chan_ind[1, :], np.arange(6))
        npt.assert_array_equal(chan_ind[2, :], np.zeros(6))
        npt.assert_array_equal(chan_ind[0, :], np.argmax(gain_dB, axis=1))
        npt.assert_array_equal(layout["links"]["i_rx"][chan_ind[3]], chan_ind[1])  # row 3: the link of each channel, 0-based
        npt.assert_array_equal(layout["links"]["i_tx"][chan_ind[3]], np.zeros(6))
        npt.assert_array_equal(chan_ind[4], chan_ind[0])  # row 4: the serving sector, the channel's own by default
        _, gain_all, _, ind_all = quadriga_lib.channel.tr38901(self.bs, self.ut, "UMa", 3.5e9, n_ut=2, seed=7, grid=[0], flags="all")
        self.assertEqual(ind_all.shape, (5, 18))
        npt.assert_array_equal(ind_all[4], np.argmax(gain_all, axis=1)[ind_all[1]])
        self.assertEqual(chan[0]["coeff"][0].shape[:2], (2, 2))    # 2 UT ports (xpol), 2 BS ports
        self.assertTrue(np.iscomplexobj(chan[0]["coeff"][0]))
        self.assertEqual(layout["links"]["method"], "38.901")
        self.assertEqual(layout["pairing"].shape, (2, 6))

    def test_method(self):
        # The method reaches the links; "38.901_MF" also for one frequency; the _LB methods with a bandwidth
        for method in ["38.901_MF", "38.901_LB", "quadriga"]:
            kw = dict(anchor=[np.nan, 4e8, 40]) if method == "38.901_LB" else {}
            chan, _, layout, _ = quadriga_lib.channel.tr38901(self.bs, self.ut, "UMi", 3.5e9, seed=3, grid=[0], method=method, **kw)
            self.assertEqual(len(chan), 3)
            self.assertEqual(layout["links"]["method"], method)
            self.assertEqual(layout["links"]["bandwidth"], 4e8 if kw else 0.0)
            self.assertEqual(layout["links"]["n_ray_max"], 40 if kw else 100)
        with self.assertRaisesRegex(ValueError, "Input 'method' must be"):
            quadriga_lib.channel.tr38901(self.bs, self.ut, "UMi", 3.5e9, seed=3, grid=[0], method="38.901-LB")
        with self.assertRaisesRegex(ValueError, "Input 'scenario' must be 'UMa', "):  # short names only
            quadriga_lib.channel.tr38901(self.bs, self.ut, "38.901_UMi", 3.5e9, seed=3, grid=[0])
        layout = quadriga_lib.channel.tr38901(self.bs, self.ut, "UMi", [3.5e9, 28e9], seed=3, grid=[0])[2]
        self.assertEqual(layout["links"]["method"], "38.901_MF")  # default for several frequencies

    def test_same_as_layout_pipeline(self):
        # The returned layout gives the same channels through get_channels_layout (serving sectors selected)
        chan, gain_dB, layout, chan_ind = quadriga_lib.channel.tr38901(self.bs, self.ut, "UMi", 3.5e9, seed=3, grid=[0])
        ch2, idx2 = quadriga_lib.layout.get_channels_layout(layout)
        keep = [c for c in range(idx2.shape[1]) if idx2[0, c] == chan_ind[0, idx2[1, c]]]
        self.assertEqual(len(keep), len(chan))
        for a, c in zip(chan, keep):
            npt.assert_array_equal(a["coeff"][0], ch2[c]["coeff"][0])

    def test_tuples(self):
        # The layout tuples reach generate_layout
        chan, gain_dB, layout, chan_ind = quadriga_lib.channel.tr38901(self.bs, self.ut, "UMa", n_ut=3, seed=5, spacing=[200],
                                                                    grid=[0, np.nan, 1], bs=[30], ut=[1.8], indoor=[0.0])
        L = quadriga_lib.layout.generate_layout("UMa", [3.5e9], n_ut=3, spacing=[200], grid=[0, np.nan, 1], bs=[30], ut=[1.8],
                                                indoor=[0.0], seed=5)
        self.assertEqual(gain_dB.shape, (3, 1))
        npt.assert_array_equal(layout["tx"]["pos"], L["tx"]["pos"])
        npt.assert_array_equal(layout["rx"]["pos"], L["rx"]["pos"])
        self.assertTrue(np.all(layout["rx"]["indoor"] == 0))
        with self.assertRaisesRegex(ValueError, "'indoor'"):
            quadriga_lib.channel.tr38901(self.bs, self.ut, "InH_Open", indoor=[0.5])

    def test_optional_inputs(self):
        kw = dict(n_ut=1, seed=5, grid=[0])
        a = quadriga_lib.channel.tr38901(self.bs, self.ut, "UMi", [3.5e9, 28e9], **kw)[0]
        self.assertEqual(len(a), 6)
        self.assertEqual(a[3]["center_freq"], 28e9)
        b = quadriga_lib.channel.tr38901(self.bs, self.ut, "UMi", 3.5e9, time_grid=[0.01, 5e-3], ut=[np.nan, np.nan, 10.0], **kw)[0]
        self.assertEqual(len(b[0]["coeff"]), 3)
        npt.assert_allclose(np.linalg.norm(b[0]["rx_pos"][:, 2] - b[0]["rx_pos"][:, 0]), 0.1, atol=1e-9)
        self.assertEqual(len(quadriga_lib.channel.tr38901(self.bs, self.ut, "UMi", time_grid=[0.002], **kw)[0][0]["coeff"]), 3)
        c = quadriga_lib.channel.tr38901(self.bs, self.ut, "UMi", 3.5e9, flags=["nlos", "rays", "wrap", "nolinkgain"], **kw)
        self.assertTrue(np.all(c[2]["links"]["los"] == 0))
        self.assertIn("path_gain", c[0][0])
        c_on = quadriga_lib.channel.tr38901(self.bs, self.ut, "UMi", 3.5e9, flags=["nlos", "rays"], **kw)[0]
        self.assertGreater(np.sum(np.abs(c[0][0]["coeff"][0]) ** 2), 1e4 * np.sum(np.abs(c_on[0]["coeff"][0]) ** 2))  # no path loss
        d = quadriga_lib.channel.tr38901(self.bs, self.ut, "UMi", 3.5e9, indoor=[0.0], flags="rsrp", **kw)
        d_ls = quadriga_lib.channel.tr38901(self.bs, self.ut, "UMi", 3.5e9, indoor=[0.0], **kw)
        self.assertFalse(np.allclose(d[1], d_ls[1]))  # RSRP and coupling gain differ
        o0 = quadriga_lib.channel.tr38901(self.bs, self.ut, "UMa", 3.5e9, indoor=[1.0], o2i_low=0.0, **kw)[1]
        o1 = quadriga_lib.channel.tr38901(self.bs, self.ut, "UMa", 3.5e9, indoor=[1.0], o2i_low=1.0, **kw)[1]
        self.assertTrue(np.all(o1 > o0))  # the low-loss building model at all UTs
        f = quadriga_lib.channel.tr38901(self.bs, self.ut, "UMi", 3.5e9, flags=["uplink", "wrap"], config_dirs=None, **kw)[0]
        self.assertEqual(f[0]["coeff"][0].shape[:2], (2, 2))
        npt.assert_array_equal(f[0]["tx_pos"], quadriga_lib.channel.tr38901(self.bs, self.ut, "UMi", 3.5e9, **kw)[0][0]["rx_pos"])
        g = quadriga_lib.channel.tr38901(self.bs, self.ut, "UMi", 3.5e9, stack=True, **kw)[0]
        self.assertEqual(g[0]["coeff"].ndim, 4)
        s, _, _, i_s = quadriga_lib.channel.tr38901(self.bs, self.ut, "UMi", 3.5e9, flags="site", **kw)
        self.assertEqual(len(s), 9)  # the 3 sectors of the serving site per UT
        npt.assert_array_equal(i_s[1, :], [0, 0, 0, 1, 1, 1, 2, 2, 2])
        a7, g7, L7, i7 = quadriga_lib.channel.tr38901(self.bs, self.ut, "UMi", 3.5e9, n_ut=1, seed=5, grid=[1], flags="all")
        self.assertEqual(len(a7), 21 * 21)  # 7 sites x 3 sectors to 21 UTs
        self.assertEqual(L7["pairing"].shape[1], 0)
        # Speed, heading and direction of placed UTs from ut
        P = np.array([[50.0, 100.0], [0.0, 0.0], [1.5, 1.5]])
        _, _, Ld, _ = quadriga_lib.channel.tr38901(self.bs, self.ut, "UMa", n_ut=0, seed=1, grid=[0], indoor=[0.0], ut_pos=P,
                                                    ut=[np.nan, np.nan, 2.0, np.nan, np.nan, 180.0, 90.0])
        npt.assert_allclose(Ld["rx"]["direction"][0], np.pi / 2, atol=1e-12)
        npt.assert_allclose(Ld["rx"]["orientation"][2], np.pi, atol=1e-12)
        npt.assert_allclose(Ld["rx"]["speed"], 2.0, atol=0)
        # Without "los" and "nlos", the states are drawn: UTs from 30 m to 1 km see both
        Q = np.array([np.linspace(30.0, 1000.0, 20), np.zeros(20), np.full(20, 1.5)])
        Lq = quadriga_lib.channel.tr38901(self.bs, self.ut, "UMa", n_ut=0, seed=1, grid=[0], indoor=[0.0], ut_pos=Q)[2]
        self.assertTrue(0 < np.mean(Lq["links"]["los"]) < 1)

    def test_oxygen(self):
        # 60 GHz: gain_dB and the channels as attach_terminals and get_channels_layout with the same flag; off by default
        kw = dict(n_ut=1, seed=5, grid=[0])
        gains = []
        for flag, args in ((False, {}), (False, {"flags": None}), (True, {"flags": ["oxygen", "wrap"]})):
            chan, gain_dB, layout, chan_ind = quadriga_lib.channel.tr38901(self.bs, self.ut, "UMa", 60e9, **kw, **args)
            node, _, g = quadriga_lib.layout.attach_terminals(layout, flags=["oxygen"] if flag else [])
            npt.assert_allclose(gain_dB, g, rtol=0, atol=1e-10)
            npt.assert_array_equal(chan_ind[0], node)
            ref = quadriga_lib.layout.get_channels_layout(layout, i_tx_node=node, flags=["oxygen"] if flag else [])[0]
            self.assertEqual([c["name"] for c in chan], [c["name"] for c in ref])  # still the downlink
            for a, b in zip(chan, ref):
                npt.assert_allclose(a["coeff"][0], b["coeff"][0], rtol=0, atol=1e-12 * np.max(np.abs(b["coeff"][0])))
            gains.append(gain_dB)
        self.assertTrue(np.all(gains[2] < gains[0]))
        with self.assertRaisesRegex(TypeError, "Input 'flags' must be a str, a list of str or None."):
            quadriga_lib.channel.tr38901(self.bs, self.ut, "UMa", flags=1)

    def test_arrays_per_frequency(self):
        # A list with one array per frequency: per-band grip losses of TR 38.901 Table 7.6.14.2-2 (grip 3, location 4:
        # 7.8 dB at 7 GHz, 3.3 dB at 15 GHz) against the UT without grip; a dict, a list of one dict and the same dict per
        # frequency give the same channels
        kw = dict(n_ut=1, seed=17, grid=[0])
        fc = [7e9, 15e9]
        ut = lambda f, g: quadriga_lib.arrayant.generate_antenna("3GPP-UT", 30.0, center_freq=f, locations=[4], grip=g)
        c0, g0, _, _ = quadriga_lib.channel.tr38901(self.bs, ut(7e9, 0), "UMi", fc, **kw)
        c1, g1, _, _ = quadriga_lib.channel.tr38901([self.bs], [ut(7e9, 3), ut(15e9, 3)], "UMi", fc, **kw)
        c2 = quadriga_lib.channel.tr38901(self.bs, ut(7e9, 3), "UMi", fc, **kw)[0]  # one grip array: its own band at both
        self.assertEqual(len(c1), 6)
        self.assertEqual(len(c2), 6)
        for c in range(6):
            p = [np.sum(np.abs(x[c]["coeff"][0]) ** 2) for x in (c0, c1, c2)]
            npt.assert_allclose(10 * np.log10(p[1] / p[0]), -(7.8 if c < 3 else 3.3), rtol=0, atol=2e-5)
            npt.assert_allclose(10 * np.log10(p[2] / p[0]), -7.8, rtol=0, atol=2e-5)
        npt.assert_allclose(g1, g0 - 7.8, rtol=0, atol=2e-5)
        ref = quadriga_lib.channel.tr38901(self.bs, self.ut, "UMa", fc, **kw)[0]
        for bs, ut_a in (([self.bs], (self.ut,)), ([self.bs, self.bs], [self.ut, self.ut])):
            ch = quadriga_lib.channel.tr38901(bs, ut_a, "UMa", fc, **kw)[0]
            self.assertEqual(len(ch), len(ref))
            for a, b in zip(ch, ref):
                npt.assert_allclose(a["coeff"][0], b["coeff"][0], rtol=0, atol=1e-12 * np.max(np.abs(b["coeff"][0])))
        with self.assertRaisesRegex(ValueError, r"Input 'bs_array' must hold one array or one per frequency \(2\), but holds 3."):
            quadriga_lib.channel.tr38901([self.bs] * 3, self.ut, "UMa", fc, **kw)
        with self.assertRaisesRegex(ValueError, r"Input 'ut_array' must hold one array or one per frequency \(2\), but holds 0."):
            quadriga_lib.channel.tr38901(self.bs, [], "UMa", fc, **kw)
        with self.assertRaisesRegex(ValueError, "Input 'ut_array' must be an arrayant dict or a list of arrayant dicts, one per frequency."):
            quadriga_lib.channel.tr38901(self.bs, [self.ut, 5], "UMa", fc, **kw)
        with self.assertRaisesRegex(ValueError, "Input 'bs_array' must be an arrayant dict or a list of arrayant dicts, one per frequency."):
            quadriga_lib.channel.tr38901("3gpp", self.ut, "UMa", fc, **kw)

    def test_ut_pos_and_wrap(self):
        # UTs at given positions as (3, n) and as a 3-vector; n_ut=0: only these; by default the real site at 1000 m, with "wrap"
        # the nearest wrap image at 133.97 m
        P = np.array([[1000.0, 100.0], [0.0, 50.0], [1.5, np.nan]])
        chan, gain_dB, layout, chan_ind = quadriga_lib.channel.tr38901(self.bs, self.ut, "UMa", 3.5e9, n_ut=0, seed=5, grid=[0, np.nan, 1],
                                                                    ut_pos=P)
        self.assertEqual(len(chan), 2)
        self.assertEqual(gain_dB.shape, (2, 1))
        npt.assert_array_equal(layout["rx"]["pos"][:2], P[:2])
        self.assertEqual(layout["rx"]["pos"][2, 0], 1.5)
        self.assertEqual(layout["rx"]["name"], ["UT1", "UT2"])
        npt.assert_array_equal(chan_ind[1], [0, 1])
        self.assertAlmostEqual(np.hypot(*(chan[0]["rx_pos"][:2, 0] - chan[0]["tx_pos"][:2, 0])), 1000.0, delta=1e-6)
        c1 = quadriga_lib.channel.tr38901(self.bs, self.ut, "UMa", 3.5e9, n_ut=0, seed=5, grid=[0, np.nan, 1], ut_pos=[1000.0, 0.0, 1.5],
                                          flags="wrap")[0]
        self.assertEqual(len(c1), 1)
        self.assertAlmostEqual(np.hypot(*(c1[0]["rx_pos"][:2, 0] - c1[0]["tx_pos"][:2, 0])), 133.97, delta=0.01)
        with self.assertRaisesRegex(ValueError, "Input 'n_ut' must be at least 1 when 'ut_pos' is empty."):
            quadriga_lib.channel.tr38901(self.bs, self.ut, "UMa", n_ut=0, grid=[0])
        with self.assertRaisesRegex(ValueError, r"Input 'ut_pos' must have 3 rows \(x, y, z\), but has 2."):
            quadriga_lib.channel.tr38901(self.bs, self.ut, "UMa", n_ut=0, grid=[0], ut_pos=np.zeros((2, 1)))
        with self.assertRaisesRegex(TypeError, "Input 'flags' must be a str or a list of str."):
            quadriga_lib.channel.tr38901(self.bs, self.ut, "UMa", grid=[0], flags=["wrap", 0])
        with self.assertRaisesRegex(ValueError, "Input 'ut_pos': the UT of column 0 is at the position of site 'BS1'"):  # no link
            quadriga_lib.channel.tr38901(self.bs, self.ut, "UMa", n_ut=0, grid=[0], ut_pos=[0.0, 0.0, 25.0])

    def test_bs_pos(self):
        # Two given sites: 6 BS sectors, channels to all of them; "wrap" raises an error
        S = np.array([[0.0, 400.0], [0.0, 100.0], [np.nan, 30.0]])
        chan, gain_dB, layout, chan_ind = quadriga_lib.channel.tr38901(self.bs, self.ut, "UMa", 3.5e9, n_ut=1, seed=3, bs_pos=S, flags="all")
        self.assertEqual(gain_dB.shape, (6, 6))
        self.assertEqual(len(chan), 36)
        self.assertEqual(layout["tx"]["pos"][2, 3], 30.0)
        with self.assertRaisesRegex(ValueError, "Flag 'wrap' cannot be used with 'bs_pos'"):
            quadriga_lib.channel.tr38901(self.bs, self.ut, "UMa", n_ut=1, bs_pos=S, flags="wrap")

    def test_scenpar(self):
        # Overrides at all BS nodes: one cluster (the LOS path) and the ground reflection give 2 paths per channel; the
        # layout keeps them
        P = np.array([[100.0, 300.0, 1751.0], [0.0, 0.0, 0.0], [1.5, 1.5, 1.5]])
        sp = {"GR_enabled": 1, "NumClusters": 1, "SF_sigma": 0}
        chan, _, layout, _ = quadriga_lib.channel.tr38901(self.bs, self.ut, "UMa", n_ut=0, seed=1, grid=[0], indoor=[0.0], ut_pos=P, flags=["los", "rays"], scenpar=sp)
        self.assertEqual([np.asarray(c["coeff"][0]).shape[2] for c in chan], [2, 2, 2])
        n = layout["tx"]["pos"].shape[1]
        self.assertEqual(sorted(layout["tx"]["scenpar_override"]), sorted(sp))
        for k, v in sp.items():
            npt.assert_array_equal(layout["tx"]["scenpar_override"][k], np.full(n, float(v)))
        one = quadriga_lib.channel.tr38901(self.bs, self.ut, "UMa", n_ut=0, seed=1, grid=[0], indoor=[0.0], ut_pos=P, flags=["los", "rays"], scenpar={"NumClusters": 1})[0]
        self.assertEqual([np.asarray(c["coeff"][0]).shape[2] for c in one], [1, 1, 1])  # without the ground reflection
        with self.assertRaisesRegex(ValueError, "Input 'scenpar': 'Foo' is not a scenario parameter."):
            quadriga_lib.channel.tr38901(self.bs, self.ut, "UMa", grid=[0], scenpar={"Foo": 1})
        with self.assertRaisesRegex(ValueError, "Input 'scenpar' must be a dict or None."):
            quadriga_lib.channel.tr38901(self.bs, self.ut, "UMa", grid=[0], scenpar=[1])

    def test_defaults_and_keywords(self):
        # Positional center_freq; the default is 3.5 GHz; other optional arguments are keyword-only; None = default
        chan = quadriga_lib.channel.tr38901(self.bs, self.ut, "InH_Open", None, seed=1, spacing=None, grid=None, area=None, bs=None, ut=None,
                                            indoor=None, time_grid=None, config_dirs=None)[0]
        self.assertEqual(len(chan), 12)
        self.assertEqual(chan[0]["center_freq"], 3.5e9)
        with self.assertRaises(TypeError):
            quadriga_lib.channel.tr38901(self.bs, self.ut, "UMa", 3.5e9, 2)

    def test_errors(self):
        with self.assertRaisesRegex(ValueError, "Input 'time_grid' must have at most 2 entries"):
            quadriga_lib.channel.tr38901(self.bs, self.ut, "UMa", grid=[0], time_grid=[1, 2, 3])
        with self.assertRaisesRegex(ValueError, "Input 'flags' cannot have both 'los' and 'nlos'."):
            quadriga_lib.channel.tr38901(self.bs, self.ut, "UMa", flags=["los", "nlos"])
        with self.assertRaisesRegex(ValueError, "Input 'flags' has the unknown flag 'yes'; allowed: 'site', 'all', 'los', 'nlos', 'rays', 'rsrp',"):
            quadriga_lib.channel.tr38901(self.bs, self.ut, "UMa", flags="yes")


if __name__ == "__main__":
    unittest.main()
