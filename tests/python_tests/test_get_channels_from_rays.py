# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.

# Python interface test for quadriga_lib.layout.get_channels_from_rays.
# Scope: argument and output handling, index base, defaults, stack, rays of several forms, error paths.
# The channels are tested in the Catch2 suite (test_get_channels_layout.cpp).
# Physics validation lives in the Catch2 suite.

import sys
import os
import copy
import pathlib
import tempfile
import unittest
import numpy as np
import numpy.testing as npt

# Append the directory containing the package to sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
package_path = os.path.join(current_dir, "../../lib")
if package_path not in sys.path:
    sys.path.append(package_path)

import quadriga_lib


def write_text(fn, text):
    with open(fn, "w") as f:
        f.write(text)


def same(a, b):
    # Deep equality of dicts, lists and arrays; NaN equals NaN, dtypes and shapes must match
    if isinstance(a, dict):
        return isinstance(b, dict) and list(a.keys()) == list(b.keys()) and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray):
        return (isinstance(b, np.ndarray) and a.shape == b.shape and a.dtype == b.dtype and
                np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"))
    if isinstance(a, float) and np.isnan(a):
        return isinstance(b, float) and np.isnan(b)
    return a == b


class test_case(unittest.TestCase):

    def setUp(self):
        # 2 Tx sites and 2 Rx terminals (U1 moves north at 2 m/s), two bands
        self.tmp = tempfile.TemporaryDirectory()
        self.fn_tx, self.fn_rx = os.path.join(self.tmp.name, "tx.csv"), os.path.join(self.tmp.name, "rx.csv")
        write_text(self.fn_tx, "name,x,y,z,scenario\nA,0,0,25,UMa\nB,1000,0,25,UMa\n")
        write_text(self.fn_rx, "name,x,y,z,indoor,speed,direction_az\nU1,100,0,1.5,0,2,90\nU2,900,0,1.5,0,,\n")
        self.L = quadriga_lib.layout.csv_read(self.fn_tx, self.fn_rx, center_freq=[2e9, 3.5e9])[0]
        self.L2 = quadriga_lib.layout.init_link_states(self.L, seed=5)
        self.rays = quadriga_lib.layout.generate_rays(self.L2)

    def tearDown(self):
        self.tmp.cleanup()

    def make_sectors(self):
        # Sites A and B with two sectors each (headings 20, 200, 100 and 220 deg) and directional antennas; terminals U1 (two
        # nodes) and U2; 5 clusters of 4 rays; two bands. Tx nodes: A:0, A:1, B:0, B:1; Rx nodes: U1:0, U1:1, U2:0
        fn_tx, fn_rx = os.path.join(self.tmp.name, "tx_sectors.csv"), os.path.join(self.tmp.name, "rx_sectors.csv")
        write_text(fn_tx, "name,sector,x,y,z,heading,scenario\nA,0,0,0,25,20,UMa\nA,1,,,,200,\nB,0,1000,0,25,100,UMa\nB,1,,,,220,\n")
        write_text(fn_rx, "name,sector,x,y,z,indoor\nU1,0,100,30,1.5,0\nU1,1,,,,\nU2,0,900,-40,1.5,0\n")
        L = quadriga_lib.layout.csv_read(fn_tx, fn_rx, center_freq=[2e9, 3.5e9])[0]
        L["tx"]["scenpar_override"] = {"NumClusters": np.full(4, 5.0), "NumSubPaths": np.full(4, 4.0), "NumClusters_min": np.zeros(4)}
        return quadriga_lib.layout.set_antenna(L, "3GPP", {"panel": [2, 1, 1, 1]})

    def check_channels(self, ch, ref):
        # Coefficients within 1e-12 of the largest magnitude of the channel, delays within 1e-12 relative plus 1e-18 s
        self.assertEqual([c["name"] for c in ch], [c["name"] for c in ref])
        for a, b in zip(ch, ref):
            self.assertEqual((len(a["coeff"]), len(a["delay"])), (len(b["coeff"]), len(b["delay"])))
            largest = max(np.max(np.abs(h)) for h in b["coeff"])
            for ha, hb, da, db in zip(a["coeff"], b["coeff"], a["delay"], b["delay"]):
                npt.assert_allclose(ha, hb, rtol=0, atol=1e-12 * largest)
                npt.assert_allclose(da, db, rtol=1e-12, atol=1e-18)

    def test_basic_call(self):
        L2, rays = self.L2, self.rays
        out = quadriga_lib.layout.get_channels_from_rays(L2, rays)
        self.assertIsInstance(out, tuple)
        ch, chan_ind = out
        self.assertEqual(len(ch), 8)  # Tx node fastest, then Rx node, then frequency
        self.assertEqual([c["name"] for c in ch], ["A_U1", "B_U1", "A_U2", "B_U2"] * 2)
        npt.assert_array_equal(chan_ind, [[0, 1, 0, 1, 0, 1, 0, 1], [0, 0, 1, 1, 0, 0, 1, 1], [0, 0, 0, 0, 1, 1, 1, 1],  # 0-based
                                          [0, 1, 2, 3, 0, 1, 2, 3], [2] * 8])  # link; no serving node: the number of Tx nodes
        self.assertEqual((chan_ind.shape, chan_ind.dtype), ((5, 8), np.int64))
        npt.assert_array_equal(ch[0]["center_freq"], [2e9])
        npt.assert_array_equal(ch[4]["center_freq"], [3.5e9])
        npt.assert_array_equal(ch[1]["tx_pos"][:, 0], [1000, 0, 25])
        npt.assert_array_equal(ch[2]["rx_pos"][:, 0], [900, 0, 1.5])
        self.assertEqual(len(ch[0]["coeff"]), 1)  # one snapshot
        n_path = ch[0]["coeff"][0].shape[2]
        self.assertEqual(ch[0]["coeff"][0].shape, (2, 2, n_path))  # the generic antenna has two ports
        self.assertEqual(ch[0]["coeff"][0].dtype, np.complex128)
        self.assertNotIn("path_gain", ch[0])  # taps
        self.assertEqual(ch[0]["delay"][0][0, 0, 0], 0)  # the LOS tap is the delay reference
        self.assertTrue(np.all(np.isfinite(ch[0]["coeff"][0])))
        ch2, chan_ind2 = quadriga_lib.layout.get_channels_layout(L2)  # the stages in one call
        self.assertTrue(same(ch2, ch))
        npt.assert_array_equal(chan_ind2, chan_ind)

    def test_optional_inputs(self):
        L2, rays = self.L2, self.rays
        on = quadriga_lib.layout.get_channels_from_rays(L2, rays)[0]
        off = quadriga_lib.layout.get_channels_from_rays(L2, rays, flags="nolinkgain")[0]  # without path loss: far more power
        self.assertGreater(np.sum(np.abs(off[0]["coeff"][0]) ** 2), 1e4 * np.sum(np.abs(on[0]["coeff"][0]) ** 2))
        self.assertTrue(same(quadriga_lib.layout.get_channels_layout(L2, flags="nolinkgain")[0], off))
        ch, chan_ind = quadriga_lib.layout.get_channels_from_rays(L2, rays[:2], i_link=[0, 1])  # terminal U1 with both sites
        self.assertEqual(len(ch), 4)
        npt.assert_array_equal(chan_ind, [[0, 1, 0, 1], [0, 0, 0, 0], [0, 0, 1, 1], [0, 1, 0, 1], [2, 2, 2, 2]])
        ch, _ = quadriga_lib.layout.get_channels_from_rays(L2, [rays[2], rays[0]], i_link=[2, 0])  # another order: the channels follow the nodes
        self.assertEqual([c["name"] for c in ch], ["A_U1", "A_U2", "A_U1", "A_U2"])
        ch, _ = quadriga_lib.layout.get_channels_from_rays(L2, rays, times=[0, 1, 2])  # U1 moves 2 m/s north
        self.assertEqual(len(ch[0]["coeff"]), 3)
        npt.assert_allclose(ch[0]["rx_pos"], [[100] * 3, [0, 2, 4], [1.5] * 3], atol=1e-12, rtol=0)
        npt.assert_array_equal(ch[2]["rx_pos"], np.tile([[900], [0], [1.5]], (1, 3)))  # a static terminal is repeated
        chs, _ = quadriga_lib.layout.get_channels_from_rays(L2, rays, times=[0, 1, 2], stack=True)  # one array with the snapshot last
        self.assertEqual(chs[0]["coeff"].shape, ch[0]["coeff"][0].shape + (3,))
        npt.assert_array_equal(chs[0]["coeff"][..., 1], ch[0]["coeff"][1])
        ch, _ = quadriga_lib.layout.get_channels_from_rays(L2, rays, flags="rays")
        self.assertIn("path_gain", ch[0])
        self.assertEqual(ch[0]["path_gain"][0].shape[0], ch[0]["coeff"][0].shape[2])
        rs = quadriga_lib.layout.generate_rays(L2, flags=["scatterers"])
        chd, _ = quadriga_lib.layout.get_channels_from_rays(L2, rs, times=[0, 1, 2], flags="drift")  # needs the scatterers
        chp, _ = quadriga_lib.layout.get_channels_from_rays(L2, rs, times=[0, 1, 2], flags="phase")
        self.assertEqual(chp[0]["coeff"][0].shape, chd[0]["coeff"][0].shape)
        cho, _ = quadriga_lib.layout.get_channels_from_rays(L2, rays, flags=["oxygen"])
        self.assertEqual(len(cho), 8)
        cha, _ = quadriga_lib.layout.get_channels_from_rays(L2, rays, flags=["absolute"])  # the LOS delay in all delays
        npt.assert_allclose(cha[0]["delay"][0][0, 0, 0], np.hypot(100, 23.5) / 299792458, atol=1e-15, rtol=0)
        chv, _ = quadriga_lib.layout.get_channels_from_rays(L2, rays, overlap=0.2)
        self.assertEqual(len(chv), 8)
        Lp = dict(L2, pairing=np.array([[1], [0]]))  # only the pair (site B, terminal U1), 0-based
        ch, chan_ind = quadriga_lib.layout.get_channels_from_rays(Lp, rays)
        self.assertEqual([c["name"] for c in ch], ["B_U1", "B_U1"])
        npt.assert_array_equal(chan_ind, [[1, 1], [0, 0], [0, 1], [1, 1], [2, 2]])
        ch, _ = quadriga_lib.layout.get_channels_from_rays(L2, rays, i_link=None, times=None, flags=None, overlap=0.5, stack=None)  # the defaults
        self.assertEqual(len(ch), 8)

    def test_i_tx_node(self):
        Ls = quadriga_lib.layout.init_link_states(self.make_sectors(), seed=5)
        rays = quadriga_lib.layout.generate_rays(Ls)
        full, chan_ind_full = quadriga_lib.layout.get_channels_from_rays(Ls, rays)
        self.assertEqual(len(full), 24)  # 4 Tx nodes, 3 Rx nodes, 2 bands
        self.assertFalse(np.allclose(np.abs(full[0]["coeff"][0]), np.abs(full[1]["coeff"][0]), rtol=1e-2, atol=0))  # the sectors differ
        ch, chan_ind = quadriga_lib.layout.get_channels_from_rays(Ls, rays, i_tx_node=np.array([3, 0]))  # U1: B:1, U2: A:0 (0-based)
        npt.assert_array_equal(chan_ind, [[3, 3, 0, 3, 3, 0], [0, 1, 2, 0, 1, 2], [0, 0, 0, 1, 1, 1], [1, 1, 2, 1, 1, 2], [3, 3, 0, 3, 3, 0]])
        self.assertEqual(chan_ind.dtype, np.int64)
        sel = np.array([3, 0])[[0, 0, 1]][chan_ind_full[1]] == chan_ind_full[0]  # terminal of each Rx node: 0, 0, 1
        self.check_channels(ch, [full[c] for c in np.flatnonzero(sel)])
        for node in ([3, 0], np.array([[3, 0]], dtype=np.uint8), np.array([[3], [0]], dtype=np.int32)):  # other forms
            self.check_channels(quadriga_lib.layout.get_channels_from_rays(Ls, rays, i_tx_node=node)[0], ch)
        for node in (None, [], np.array([], dtype=np.int64)):  # all Tx nodes
            ch_all, chan_ind_all = quadriga_lib.layout.get_channels_from_rays(Ls, rays, i_tx_node=node)
            npt.assert_array_equal(chan_ind_all, chan_ind_full)
            self.check_channels(ch_all, full)
        npt.assert_array_equal(chan_ind_full[4], np.full(24, 4))  # no serving node: the number of Tx nodes
        ch_all, chan_ind_all = quadriga_lib.layout.get_channels_from_rays(Ls, rays, flags="all", i_tx_node=[3, 0])  # all channels, i_tx_node in row 4
        self.check_channels(ch_all, full)
        npt.assert_array_equal(chan_ind_all[:4], chan_ind_full[:4])
        npt.assert_array_equal(chan_ind_all[4], np.array([3, 0])[[0, 0, 1]][chan_ind_full[1]])
        node, _, _ = quadriga_lib.layout.attach_terminals(Ls)  # the output of attach_terminals as it is
        _, chan_ind = quadriga_lib.layout.get_channels_from_rays(Ls, rays, i_tx_node=node)
        npt.assert_array_equal(chan_ind[0], np.tile(node[[0, 0, 1]], 2))
        i_link = np.flatnonzero(Ls["links"]["i_rx"] == 1)[::-1]  # only the links of U2
        _, chan_ind = quadriga_lib.layout.get_channels_from_rays(Ls, [rays[i] for i in i_link], i_link=i_link, i_tx_node=[3, 0])
        npt.assert_array_equal(chan_ind, [[0, 0], [2, 2], [0, 1], [2, 2], [0, 0]])
        with self.assertRaisesRegex(ValueError, "Input 'i_tx_node' must be empty or have one entry per Rx terminal."):
            quadriga_lib.layout.get_channels_from_rays(Ls, rays, i_tx_node=[3, 3, 0])
        with self.assertRaisesRegex(ValueError, "Entry 1: Input 'i_tx_node' must be the index of a Tx node."):  # 0-based
            quadriga_lib.layout.get_channels_from_rays(Ls, rays, i_tx_node=[3, 4])
        with self.assertRaisesRegex(ValueError, "Input 'i_tx_node'"):  # negative index
            quadriga_lib.layout.get_channels_from_rays(Ls, rays, i_tx_node=[3, -1])
        with self.assertRaisesRegex(ValueError, "Terminal 'U1': .* the site 'B'"):  # U1 is linked to A only
            quadriga_lib.layout.get_channels_from_rays(dict(Ls, pairing=np.array([[0], [0]])), rays, i_tx_node=[3, 0])
        _, chan_ind = quadriga_lib.layout.get_channels_from_rays(dict(Ls, pairing=np.array([[1], [0]])), rays, i_tx_node=[3, 0])
        npt.assert_array_equal(chan_ind, [[3, 3, 3, 3], [0, 1, 0, 1], [0, 0, 1, 1], [1, 1, 1, 1], [3, 3, 3, 3]])  # U2 has no pairs

    def test_rays_forms_and_edits(self):
        L2, rays = self.L2, self.rays
        rays_before, L2_before = copy.deepcopy(rays), copy.deepcopy(L2)
        re = [[dict(r) for r in link] for link in rays]
        re[0][0]["power"] = np.zeros_like(re[0][0]["power"])  # an edited ray set: no power in band 0 of link 0
        ch, _ = quadriga_lib.layout.get_channels_from_rays(L2, re, flags="rays")
        npt.assert_array_equal(ch[0]["path_gain"][0], 0)
        self.assertTrue(np.any(ch[2]["path_gain"][0] > 0))
        self.assertTrue(same(rays, rays_before))  # the rays and the layout of the caller stay unchanged
        self.assertTrue(same(L2, L2_before))
        # Ray dicts with other dtypes and tuples of rays; one ray dict alone for a link with one object ('quadriga')
        rs = [tuple(dict(r, power=r["power"].astype(np.float32)) for r in link) for link in rays]
        ch, _ = quadriga_lib.layout.get_channels_from_rays(L2, tuple(rs))
        self.assertEqual(len(ch), 8)
        Lq = quadriga_lib.layout.init_link_states(self.L, method="quadriga", seed=5)
        rq = quadriga_lib.layout.generate_rays(Lq)
        chq, _ = quadriga_lib.layout.get_channels_from_rays(Lq, rq)
        chd, _ = quadriga_lib.layout.get_channels_from_rays(Lq, [link[0] for link in rq])
        self.assertTrue(same(chd, chq))

    def test_errors(self):
        L2, rays = self.L2, self.rays
        with self.assertRaisesRegex(TypeError, "incompatible function arguments"):  # i_link is keyword-only
            quadriga_lib.layout.get_channels_from_rays(L2, rays, [0])
        with self.assertRaises(TypeError):
            quadriga_lib.layout.get_channels_from_rays(L2)
        with self.assertRaises(TypeError):
            quadriga_lib.layout.get_channels_from_rays(L2, None)
        with self.assertRaises(TypeError):
            quadriga_lib.layout.get_channels_from_rays(1, rays)
        with self.assertRaisesRegex(ValueError, "Input 'rays' must be a list"):
            quadriga_lib.layout.get_channels_from_rays(L2, 5)
        with self.assertRaisesRegex(ValueError, r"Input 'rays\[0\]' must be a ray dict or a list of ray dicts"):
            quadriga_lib.layout.get_channels_from_rays(L2, [1])
        bad = [[{k: v for k, v in r.items() if k != "delay"} for r in link] for link in rays]
        with self.assertRaisesRegex(ValueError, r"Entry 'delay' of 'rays\[0\]\[0\]' is missing"):
            quadriga_lib.layout.get_channels_from_rays(L2, bad)
        with self.assertRaisesRegex(ValueError, "Input 'i_link'"):  # negative index
            quadriga_lib.layout.get_channels_from_rays(L2, rays, i_link=-1)
        with self.assertRaisesRegex(TypeError, "Input 'flags' must be a str, a list of str or None"):
            quadriga_lib.layout.get_channels_from_rays(L2, rays, flags=1)
        with self.assertRaisesRegex(ValueError, "rays"):  # C++: one entry per link of i_link
            quadriga_lib.layout.get_channels_from_rays(L2, rays, i_link=[1])
        with self.assertRaisesRegex(ValueError, "Flags 'phase' and 'drift' cannot be combined."):  # C++
            quadriga_lib.layout.get_channels_from_rays(L2, rays, flags=["phase", "drift"])
        with self.assertRaisesRegex(ValueError, "drift"):  # C++: no scatterers
            quadriga_lib.layout.get_channels_from_rays(L2, rays, flags="drift")
        with self.assertRaisesRegex(ValueError, "init_link_states"):  # C++: no links
            quadriga_lib.layout.get_channels_from_rays(self.L, rays)


if __name__ == "__main__":
    unittest.main()
