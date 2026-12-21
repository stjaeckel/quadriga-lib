# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.

# Python interface test for quadriga_lib.layout.get_channels_layout.
# Scope: argument and output handling, index base, defaults, stack, seed, config_dirs, error paths.
# The channels are tested in the Catch2 suite (test_get_channels_layout.cpp).
# Physics validation lives in the Catch2 suite.

import sys
import os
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
        L = self.L
        ch, chan_ind = quadriga_lib.layout.get_channels_layout(L, seed=5)  # the link states are drawn for this call only
        self.assertEqual([c["name"] for c in ch], ["A_U1", "B_U1", "A_U2", "B_U2"] * 2)  # Tx node fastest, then Rx node, then frequency
        npt.assert_array_equal(chan_ind, [[0, 1, 0, 1, 0, 1, 0, 1], [0, 0, 1, 1, 0, 0, 1, 1], [0, 0, 0, 0, 1, 1, 1, 1],  # 0-based
                                          [0, 1, 2, 3, 0, 1, 2, 3], [2] * 8])  # link; no serving node: the number of Tx nodes
        self.assertEqual((chan_ind.shape, chan_ind.dtype), ((5, 8), np.int64))
        npt.assert_array_equal(ch[0]["center_freq"], [2e9])
        npt.assert_array_equal(ch[4]["center_freq"], [3.5e9])
        npt.assert_array_equal(ch[1]["tx_pos"][:, 0], [1000, 0, 25])
        self.assertEqual(ch[0]["coeff"][0].shape[:2], (2, 2))  # generic antennas: two ports each
        self.assertNotIn("path_gain", ch[0])
        self.assertEqual(L["links"]["i_tx"].size, 0)  # the layout is unchanged
        ch2, _ = quadriga_lib.layout.get_channels_layout(self.L2)  # the same with filled links
        self.assertTrue(same(ch2, ch))

    def test_screens(self):
        # A screen 2 m in front of the UT on the LOS ray of a LOS link lowers the power
        fn_tx, fn_rx = os.path.join(self.tmp.name, "tx_los.csv"), os.path.join(self.tmp.name, "rx_los.csv")
        write_text(fn_tx, "name,x,y,z,scenario\nA,0,0,25,UMa_LOS\n")
        write_text(fn_rx, "name,x,y,z,indoor\nU1,100,0,1.5,0\n")
        L = quadriga_lib.layout.csv_read(fn_tx, fn_rx, center_freq=[3.5e9])[0]
        S = {"pos": np.array([[98.0], [0.0], [1.5]]), "size": np.array([[1.0], [4.0]])}
        p0 = np.sum(np.abs(quadriga_lib.layout.get_channels_layout(L, seed=5)[0][0]["coeff"][0]) ** 2)
        p1 = np.sum(np.abs(quadriga_lib.layout.get_channels_layout(dict(L, screens=S), seed=5)[0][0]["coeff"][0]) ** 2)
        self.assertLess(p1, 0.5 * p0)

    def test_optional_inputs(self):
        L, L2 = self.L, self.L2
        ch, _ = quadriga_lib.layout.get_channels_layout(L2, times=[0, 1, 2])
        self.assertEqual(len(ch[0]["coeff"]), 3)
        npt.assert_allclose(ch[0]["rx_pos"], [[100] * 3, [0, 2, 4], [1.5] * 3], atol=1e-12, rtol=0)  # U1 moves 2 m/s north
        chs, _ = quadriga_lib.layout.get_channels_layout(L2, times=np.array([0, 1, 2], dtype=np.float32), stack=True)
        self.assertEqual(chs[0]["coeff"].shape[3], 3)
        ch, _ = quadriga_lib.layout.get_channels_layout(L2, flags="rays")
        self.assertIn("path_gain", ch[0])
        chp, _ = quadriga_lib.layout.get_channels_layout(L2, times=[0, 1], method="38.901", flags="phase", overlap=0.2)
        self.assertEqual(len(chp[0]["coeff"]), 2)
        chq, _ = quadriga_lib.layout.get_channels_layout(L, method="quadriga", seed=5)  # another method needs empty links
        self.assertEqual(len(chq), 8)
        ch5, _ = quadriga_lib.layout.get_channels_layout(L, seed=5)
        ch6, _ = quadriga_lib.layout.get_channels_layout(L, seed=6)
        self.assertFalse(np.array_equal(ch5[0]["coeff"][0], ch6[0]["coeff"][0]))  # another seed, other channels
        chd, _ = quadriga_lib.layout.get_channels_layout(L, seed=5, config_dirs=[])
        self.assertTrue(same(chd, ch5))
        chn, _ = quadriga_lib.layout.get_channels_layout(L, times=None, method="", overlap=0.5, seed=np.int8(5), config_dirs=None, stack=None)  # the defaults
        self.assertTrue(same(chn, ch5))
        Lo = quadriga_lib.layout.set_antenna(L, "omni")  # an omni-directional Tx antenna has one port
        cho, _ = quadriga_lib.layout.get_channels_layout(Lo, seed=5)
        self.assertEqual(cho[0]["coeff"][0].shape[:2], (2, 1))
        Lp = dict(L2, pairing=np.array([[1, 0], [0, 1]]))  # pairs (B, U1) and (A, U2), 0-based
        ch, chan_ind = quadriga_lib.layout.get_channels_layout(Lp)
        self.assertEqual([c["name"] for c in ch], ["B_U1", "A_U2", "B_U1", "A_U2"])
        npt.assert_array_equal(chan_ind, [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 1], [1, 2, 1, 2], [2, 2, 2, 2]])

    def test_i_tx_node(self):
        Ls = self.make_sectors()
        full, chan_ind_full = quadriga_lib.layout.get_channels_layout(Ls, seed=5)
        self.assertEqual(len(full), 24)  # 4 Tx nodes, 3 Rx nodes, 2 bands
        self.assertFalse(np.allclose(np.abs(full[0]["coeff"][0]), np.abs(full[1]["coeff"][0]), rtol=1e-2, atol=0))  # the sectors differ
        ch, chan_ind = quadriga_lib.layout.get_channels_layout(Ls, seed=5, i_tx_node=np.array([3, 0]))  # U1: B:1, U2: A:0 (0-based)
        npt.assert_array_equal(chan_ind, [[3, 3, 0, 3, 3, 0], [0, 1, 2, 0, 1, 2], [0, 0, 0, 1, 1, 1], [1, 1, 2, 1, 1, 2], [3, 3, 0, 3, 3, 0]])
        self.assertEqual(chan_ind.dtype, np.int64)
        sel = np.array([3, 0])[[0, 0, 1]][chan_ind_full[1]] == chan_ind_full[0]  # terminal of each Rx node: 0, 0, 1
        self.check_channels(ch, [full[c] for c in np.flatnonzero(sel)])
        for node in ([3, 0], np.array([[3, 0]], dtype=np.uint8), np.array([[3], [0]], dtype=np.int32)):  # other forms
            self.check_channels(quadriga_lib.layout.get_channels_layout(Ls, seed=5, i_tx_node=node)[0], ch)
        for node in (None, [], np.array([], dtype=np.int64)):  # all Tx nodes
            ch_all, chan_ind_all = quadriga_lib.layout.get_channels_layout(Ls, seed=5, i_tx_node=node)
            npt.assert_array_equal(chan_ind_all, chan_ind_full)
            self.check_channels(ch_all, full)
        npt.assert_array_equal(chan_ind_full[4], np.full(24, 4))  # no serving node: the number of Tx nodes
        ch_all, chan_ind_all = quadriga_lib.layout.get_channels_layout(Ls, seed=5, flags="all", i_tx_node=[3, 0])  # all channels, i_tx_node in row 4
        self.check_channels(ch_all, full)
        npt.assert_array_equal(chan_ind_all[:4], chan_ind_full[:4])
        npt.assert_array_equal(chan_ind_all[4], np.array([3, 0])[[0, 0, 1]][chan_ind_full[1]])
        Lf = quadriga_lib.layout.init_link_states(Ls, seed=5)
        node, _, _ = quadriga_lib.layout.attach_terminals(Lf)  # the output of attach_terminals as it is
        _, chan_ind = quadriga_lib.layout.get_channels_layout(Lf, i_tx_node=node)
        npt.assert_array_equal(chan_ind[0], np.tile(node[[0, 0, 1]], 2))
        with self.assertRaisesRegex(ValueError, "Input 'i_tx_node' must be empty or have one entry per Rx terminal."):
            quadriga_lib.layout.get_channels_layout(Ls, seed=5, i_tx_node=[3, 3, 0])
        with self.assertRaisesRegex(ValueError, "Entry 1: Input 'i_tx_node' must be the index of a Tx node."):  # 0-based
            quadriga_lib.layout.get_channels_layout(Ls, seed=5, i_tx_node=[3, 4])
        with self.assertRaisesRegex(ValueError, "Input 'i_tx_node'"):  # negative index
            quadriga_lib.layout.get_channels_layout(Ls, seed=5, i_tx_node=[3, -1])
        with self.assertRaisesRegex(ValueError, "Terminal 'U1': .* the site 'B'"):  # U1 is linked to A only
            quadriga_lib.layout.get_channels_layout(dict(Ls, pairing=np.array([[0], [0]])), seed=5, i_tx_node=[3, 0])
        _, chan_ind = quadriga_lib.layout.get_channels_layout(dict(Ls, pairing=np.array([[1], [0]])), seed=5, i_tx_node=[3, 0])
        npt.assert_array_equal(chan_ind, [[3, 3, 3, 3], [0, 1, 0, 1], [0, 0, 1, 1], [1, 1, 1, 1], [3, 3, 3, 3]])  # U2 has no pairs

    def test_oxygen(self):
        # 3.5 GHz (no loss) and 60 GHz: as get_channels_from_rays with the same flag; off by default; with i_tx_node
        f = quadriga_lib.layout.get_channels_layout
        Ls = quadriga_lib.layout.init_link_states(dict(self.make_sectors(), center_freq=np.array([3.5e9, 60e9])), seed=5)
        rays = quadriga_lib.layout.generate_rays(Ls)
        off, on = (quadriga_lib.layout.get_channels_from_rays(Ls, rays, flags=(["oxygen"] if v else []), i_tx_node=[3, 0])[0] for v in (False, True))
        self.assertEqual(len(on), 6)
        self.check_channels(f(Ls, i_tx_node=[3, 0], flags=["oxygen"])[0], on)
        for kw in ({}, {"flags": None}, {"flags": []}):
            self.check_channels(f(Ls, i_tx_node=[3, 0], **kw)[0], off)
        for c in range(6):
            p_on, p_off = (np.sum(np.abs(x[c]["coeff"][0]) ** 2) for x in (on, off))
            self.assertEqual(p_on < 0.99 * p_off, c >= 3)
        with self.assertRaisesRegex(TypeError, "Input 'flags' must be a str, a list of str or None"):
            f(Ls, flags=1)

    def test_memory_order(self):
        # Arrays in Fortran order and strided views give the same channels as contiguous ones
        L2 = self.L2
        ch, _ = quadriga_lib.layout.get_channels_layout(L2)
        wide = np.zeros((3, 2 * L2["rx"]["pos"].shape[1]))
        wide[:, ::2] = L2["rx"]["pos"]
        Lf = dict(L2, tx=dict(L2["tx"], pos=np.asfortranarray(L2["tx"]["pos"])), rx=dict(L2["rx"], pos=wide[:, ::2]))
        self.assertFalse(Lf["rx"]["pos"].flags.f_contiguous or Lf["rx"]["pos"].flags.c_contiguous)
        chf, _ = quadriga_lib.layout.get_channels_layout(Lf)
        self.assertTrue(same(chf, ch))

    def test_config_dirs(self):
        # A user conf file is found in config_dirs; the wrapper adds the shipped folder
        L, L2 = self.L, self.L2
        folder = os.path.join(self.tmp.name, "conf")
        os.mkdir(folder)
        with open(L2["links"]["conf_files"][1]) as f:
            write_text(os.path.join(folder, "MyUMa.conf"), f.read())
        Lc = dict(L, tx=dict(L["tx"], scenario=["MyUMa", "MyUMa"]))
        chc, _ = quadriga_lib.layout.get_channels_layout(Lc, seed=5, config_dirs=folder)
        self.assertEqual(len(chc), 8)
        with self.assertRaisesRegex(ValueError, "scenario 'MyUMa' is neither a scenario family nor a conf file"):
            quadriga_lib.layout.get_channels_layout(Lc, seed=5)

    def test_errors(self):
        L, L2 = self.L, self.L2
        with self.assertRaisesRegex(TypeError, "incompatible function arguments"):  # times is keyword-only
            quadriga_lib.layout.get_channels_layout(L, [0, 1])
        with self.assertRaises(TypeError):
            quadriga_lib.layout.get_channels_layout(1)
        with self.assertRaisesRegex(TypeError, "Input 'stack' must be a bool or None"):
            quadriga_lib.layout.get_channels_layout(L, stack=1)
        with self.assertRaises(ValueError):  # config_dirs must be str or a list of str
            quadriga_lib.layout.get_channels_layout(L, config_dirs=5)
        with self.assertRaisesRegex(ValueError, "Flags 'phase' and 'drift' cannot be combined."):  # C++
            quadriga_lib.layout.get_channels_layout(L2, flags=["phase", "drift"])
        with self.assertRaisesRegex(ValueError, "38.901"):  # C++: another method than that of the links
            quadriga_lib.layout.get_channels_layout(L2, method="quadriga")
        with self.assertRaisesRegex(ValueError, "Unknown key 'foo' in 'layout.links'"):
            quadriga_lib.layout.get_channels_layout(dict(L2, links=dict(L2["links"], foo=1)))


if __name__ == "__main__":
    unittest.main()
