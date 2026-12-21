# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.

# Python interface test for quadriga_lib.layout.get_link_lsp.
# Scope: argument and output handling, index base, defaults, the per-channel lookup with channel.tr38901, error paths.
# The values are tested in the Catch2 suite (test_get_link_lsp.cpp).

import sys
import os
import copy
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


class test_case(unittest.TestCase):

    def setUp(self):
        # 2 Tx sites and 2 Rx terminals (4 propagation links), two bands, link states with seed 5
        self.tmp = tempfile.TemporaryDirectory()
        fn_tx, fn_rx = os.path.join(self.tmp.name, "tx.csv"), os.path.join(self.tmp.name, "rx.csv")
        write_text(fn_tx, "name,x,y,z,scenario\nA,0,0,25,UMa\nB,1000,0,25,UMa\n")
        write_text(fn_rx, "name,x,y,z,indoor\nU1,100,0,1.5,0\nU2,900,0,1.5,0\n")
        self.L = quadriga_lib.layout.csv_read(fn_tx, fn_rx, center_freq=[2e9, 3.5e9])[0]
        self.L2 = quadriga_lib.layout.init_link_states(self.L, seed=5)

    def tearDown(self):
        self.tmp.cleanup()

    def test_basic_call(self):
        L2c = copy.deepcopy(self.L2)
        lsp = quadriga_lib.layout.get_link_lsp(self.L2)
        self.assertIsInstance(lsp, np.ndarray)
        self.assertEqual((lsp.shape, lsp.dtype), ((4, 2, 8), np.float64))  # links, bands, DS KF SF ASD ASA ESD ESA XPR
        self.assertTrue(np.all(np.isfinite(lsp)) and np.all(lsp > 0))
        self.assertTrue(np.all(lsp[:, :, 0] < 1e-5))  # DS in s
        self.assertTrue(np.all(lsp[:, :, 3:7] > 0.1))  # angular spreads in degrees
        npt.assert_array_equal(self.L2["links"]["i_tx"], L2c["links"]["i_tx"])  # input not modified

    def test_i_link(self):
        lsp = quadriga_lib.layout.get_link_lsp(self.L2)
        npt.assert_array_equal(quadriga_lib.layout.get_link_lsp(self.L2, i_link=None), lsp)
        for i_link in ([2, 0], np.array([2, 0], dtype=np.uint8), (2.0, 0.0)):
            npt.assert_allclose(quadriga_lib.layout.get_link_lsp(self.L2, i_link=i_link), lsp[[2, 0]], rtol=1e-13, atol=0)
        self.assertEqual(quadriga_lib.layout.get_link_lsp(self.L2, i_link=3).shape, (1, 2, 8))

    def test_channels_of_tr38901(self):
        # 7 sites, one UT per cell: row 3 of chan_ind is the link of the site of the BS sector (row 0) and the UT (row 1)
        bs = quadriga_lib.arrayant.generate_antenna("xpol", 10.0)
        chan, gain_dB, lay, ci = quadriga_lib.channel.tr38901(bs, bs, "UMa", [3.5e9, 6e9], n_ut=1, seed=1, grid=[1])
        sites = list(dict.fromkeys(lay["tx"]["name"]))
        site_of_node = np.array([sites.index(n) for n in lay["tx"]["name"]])
        npt.assert_array_equal(lay["links"]["i_tx"][ci[3]], site_of_node[ci[0]])
        npt.assert_array_equal(lay["links"]["i_rx"][ci[3]], ci[1])
        lsp = quadriga_lib.layout.get_link_lsp(lay)[ci[3], ci[2]]  # one row of 8 per channel
        self.assertEqual(lsp.shape, (len(chan), 8))
        npt.assert_allclose(lsp[3], quadriga_lib.layout.get_link_lsp(lay, i_link=ci[3, 3])[0, ci[2, 3]], rtol=1e-13, atol=0)
        self.assertEqual(lay["links"]["los"][ci[3]].shape, (len(chan),))

    def test_errors(self):
        with self.assertRaisesRegex(TypeError, "incompatible function arguments"):  # i_link is keyword-only
            quadriga_lib.layout.get_link_lsp(self.L2, [0])
        with self.assertRaises(TypeError):
            quadriga_lib.layout.get_link_lsp(1)
        with self.assertRaisesRegex(ValueError, "Input 'i_link'"):  # negative index
            quadriga_lib.layout.get_link_lsp(self.L2, i_link=-1)
        with self.assertRaisesRegex(ValueError, "Input 'i_link' has an index outside the links."):  # C++
            quadriga_lib.layout.get_link_lsp(self.L2, i_link=4)
        with self.assertRaisesRegex(ValueError, "Input 'i_link' must not repeat a link."):  # C++
            quadriga_lib.layout.get_link_lsp(self.L2, i_link=[1, 1])
        with self.assertRaisesRegex(ValueError, "Call 'init_link_states' first."):  # C++
            quadriga_lib.layout.get_link_lsp(self.L)
        Lm = dict(self.L2, tx=dict(self.L2["tx"], pos=self.L2["tx"]["pos"] + 5))
        with self.assertRaisesRegex(ValueError, "The layout has changed since 'init_link_states'"):  # C++
            quadriga_lib.layout.get_link_lsp(Lm)
        with self.assertRaisesRegex(ValueError, "Unknown key 'foo' in 'layout'"):  # strict: unknown keys
            quadriga_lib.layout.get_link_lsp(dict(self.L2, foo=1), strict=True)
        self.assertEqual(quadriga_lib.layout.get_link_lsp(dict(self.L2, foo=1), strict=False).shape, (4, 2, 8))


if __name__ == "__main__":
    unittest.main()
