# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.

# Python interface test for quadriga_lib.layout.attach_terminals.
# Scope: argument and output handling, index base, defaults, error paths.
# The rules are tested in the Catch2 suite (test_attach_terminals.cpp).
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
        # Site A (100 m from U1) with two sectors, site B (100 m from U2); UMa
        self.tmp = tempfile.TemporaryDirectory()
        fn_tx, fn_rx = os.path.join(self.tmp.name, "tx.csv"), os.path.join(self.tmp.name, "rx.csv")
        write_text(fn_tx, "name,sector,x,y,z,scenario,heading\nA,0,0,0,25,UMa,0\nA,1,,,,,180\nB,0,1000,0,25,UMa,0\n")
        write_text(fn_rx, "name,x,y,z,indoor\nU1,100,0,1.5,0\nU2,900,0,1.5,0\n")
        self.L = quadriga_lib.layout.csv_read(fn_tx, fn_rx, center_freq=[2e9, 3.5e9])[0]
        self.L2 = quadriga_lib.layout.init_link_states(self.L, seed=5)

    def tearDown(self):
        self.tmp.cleanup()

    def test_basic_call(self):
        out = quadriga_lib.layout.attach_terminals(self.L2)
        self.assertIsInstance(out, tuple)
        node, site, gain_dB = out
        npt.assert_array_equal(node, [0, 2])  # 0-based; a tie of the sectors of A goes to the lowest node
        npt.assert_array_equal(site, [0, 1])
        self.assertEqual((node.dtype, site.dtype, node.shape), (np.int64, np.int64, (2,)))
        self.assertEqual(gain_dB.shape, (2, 3))  # (n_rx_terminal, n_tx_node)
        npt.assert_array_equal(gain_dB[:, 0], gain_dB[:, 1])  # same antenna at the same position
        self.assertTrue(gain_dB[0, 0] > gain_dB[0, 2] and gain_dB[1, 2] > gain_dB[1, 0])  # the nearer site has the higher gain

    def test_unknown_keys_in_rays(self):
        f, rays = quadriga_lib.layout.attach_terminals, quadriga_lib.layout.generate_rays(self.L2)
        ref = f(self.L2, flags="rsrp", rays=rays)
        bad = [[dict(r, foo=1) for r in (e if isinstance(e, list) else [e])] for e in rays]
        with self.assertRaisesRegex(ValueError, r"Unknown key 'foo' in 'rays\[0\]\[0\]'."):
            f(self.L2, flags="rsrp", rays=bad)
        npt.assert_allclose(f(self.L2, flags="rsrp", rays=bad, strict=False)[2], ref[2])

    def test_optional_inputs(self):
        L2 = self.L2
        node, site, gain_dB = quadriga_lib.layout.attach_terminals(L2)
        rays = quadriga_lib.layout.generate_rays(L2)
        node2, site2, rsrp = quadriga_lib.layout.attach_terminals(L2, flags="rsrp", rays=rays)
        npt.assert_array_equal(node2, node)
        npt.assert_array_equal(site2, site)
        self.assertEqual(rsrp.shape, (2, 3))
        self.assertFalse(np.array_equal(rsrp, gain_dB))
        node3, _, gain3 = quadriga_lib.layout.attach_terminals(L2, i_port_freq=[1, 1])  # another port and band, 0-based
        npt.assert_array_equal(node3, node)
        self.assertFalse(np.array_equal(gain3, gain_dB))
        _, _, gain4 = quadriga_lib.layout.attach_terminals(L2, flags=None, i_port_freq=None, rays=None)  # the defaults
        npt.assert_array_equal(gain4, gain_dB)
        _, _, gain5 = quadriga_lib.layout.attach_terminals(L2, flags="rsrp", i_port_freq=[0, 1], rays=rays)
        self.assertFalse(np.array_equal(gain5, rsrp))
        node6, _, _ = quadriga_lib.layout.attach_terminals(L2, i_port_freq=np.array([1, 1], dtype=np.uint8))
        npt.assert_array_equal(node6, node)
        Lp = dict(L2, pairing=np.array([[1], [0]]))  # the pairing is ignored
        npt.assert_array_equal(quadriga_lib.layout.attach_terminals(Lp)[0], node)

    def test_oxygen(self):
        # 3.5 GHz (no loss) and 60 GHz (15 dB/km over the LOS distance, large scale); off by default
        f = quadriga_lib.layout.attach_terminals
        L = quadriga_lib.layout.init_link_states(dict(self.L, center_freq=np.array([3.5e9, 60e9])), seed=5)
        d = np.linalg.norm(L["rx"]["pos"][:, :, None] - L["tx"]["pos"][:, None, :], axis=0)  # (2, 3): one row per node
        rays = quadriga_lib.layout.generate_rays(L)
        for i_freq, alpha in ((0, 0.0), (1, 15.0)):
            off, on = f(L, i_port_freq=[0, i_freq])[2], f(L, i_port_freq=[0, i_freq], flags=["oxygen"])[2]
            npt.assert_allclose(on - off, -alpha * d / 1000, rtol=0, atol=1e-10)
            for value in ([], None, ()):
                npt.assert_allclose(f(L, i_port_freq=[0, i_freq], flags=value)[2], off, rtol=0, atol=1e-10)
            off, on = (f(L, flags=fl, rays=rays, i_port_freq=[0, i_freq])[2] for fl in ("rsrp", ["rsrp", "oxygen"]))
            if i_freq == 0:
                npt.assert_allclose(on, off, rtol=0, atol=1e-10)
            else:
                self.assertTrue(np.all(off - on > alpha * d / 1000 - 1e-10))  # no path is shorter than the LOS distance
        with self.assertRaisesRegex(TypeError, "Input 'flags' must be a str, a list of str or None"):
            f(L, flags=1)

    def test_rsrp_without_rays(self):
        # Omitted rays (None, [], or not given) are generated: the values of the call with the rays of generate_rays, also
        # with i_port_freq and oxygen (3.5 and 60 GHz)
        f = quadriga_lib.layout.attach_terminals
        L = quadriga_lib.layout.init_link_states(dict(self.L, center_freq=np.array([3.5e9, 60e9])), seed=5)
        rays = quadriga_lib.layout.generate_rays(L)
        for i_freq, oxygen, empties in ((0, False, (None, [], "omitted")), (1, True, (None,))):
            fl = ["rsrp", "oxygen"] if oxygen else "rsrp"
            ref = f(L, flags=fl, rays=rays, i_port_freq=[0, i_freq])
            for empty in empties:
                kw = {} if empty == "omitted" else {"rays": empty}
                node, site, gain_dB = f(L, flags=fl, i_port_freq=[0, i_freq], **kw)
                npt.assert_array_equal(node, ref[0])
                npt.assert_array_equal(site, ref[1])
                npt.assert_allclose(gain_dB, ref[2], rtol=0, atol=1e-10)
        # A terminal at the position of the only site has no link: node 0, gain -Inf
        fn_tx, fn_rx = os.path.join(self.tmp.name, "tx1.csv"), os.path.join(self.tmp.name, "rx1.csv")
        write_text(fn_tx, "name,x,y,z,scenario\nA,0,0,25,UMa\n")
        write_text(fn_rx, "name,x,y,z,indoor\nU1,0,0,25,0\n")
        Le = quadriga_lib.layout.init_link_states(quadriga_lib.layout.csv_read(fn_tx, fn_rx, center_freq=[3.5e9])[0], seed=5)
        node, site, gain_dB = f(Le, flags="rsrp")
        npt.assert_array_equal(node, [0])
        npt.assert_array_equal(site, [0])
        self.assertTrue(np.isneginf(gain_dB[0, 0]))

    def test_input_is_not_modified(self):
        L2 = self.L2
        rays = quadriga_lib.layout.generate_rays(L2)
        before_layout, before_rays = copy.deepcopy(L2), copy.deepcopy(rays)
        quadriga_lib.layout.attach_terminals(L2, flags="rsrp", rays=rays)
        quadriga_lib.layout.attach_terminals(L2)
        self.assertTrue(same(L2, before_layout))
        self.assertTrue(same(rays, before_rays))

    def test_errors(self):
        L2 = self.L2
        with self.assertRaisesRegex(TypeError, "incompatible function arguments"):  # flags is keyword-only
            quadriga_lib.layout.attach_terminals(L2, "rsrp")
        with self.assertRaises(TypeError):
            quadriga_lib.layout.attach_terminals(1)
        with self.assertRaises((TypeError, ValueError)):  # an index is an unsigned integer
            quadriga_lib.layout.attach_terminals(L2, i_port_freq=[0, -1])
        with self.assertRaisesRegex(ValueError, r"Input 'i_port_freq' must be empty or hold 2 values"):  # C++
            quadriga_lib.layout.attach_terminals(L2, i_port_freq=[1])
        with self.assertRaisesRegex(ValueError, "Input 'rays' must be a list"):
            quadriga_lib.layout.attach_terminals(L2, rays=5)
        with self.assertRaisesRegex(ValueError, "frequency index"):  # C++: out of range
            quadriga_lib.layout.attach_terminals(L2, i_port_freq=[0, 2])
        with self.assertRaisesRegex(ValueError, "Tx port"):  # C++
            quadriga_lib.layout.attach_terminals(L2, i_port_freq=[3, 0])
        with self.assertRaisesRegex(ValueError, "unknown flag 'foo'"):  # C++
            quadriga_lib.layout.attach_terminals(L2, flags="foo")
        with self.assertRaisesRegex(ValueError, r"Input 'rays' must be empty or hold the rays of all links"):  # C++
            quadriga_lib.layout.attach_terminals(L2, flags="rsrp", rays=quadriga_lib.layout.generate_rays(L2)[:-1])


if __name__ == "__main__":
    unittest.main()
