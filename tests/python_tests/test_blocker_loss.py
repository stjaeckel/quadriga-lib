# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.

# Python interface test for quadriga_lib.gbsm.blocker_loss and the blockage inputs of the layout functions.
# Scope: argument and output handling, the links keys, the flags of channel.tr38901, error paths.
# Physics validation lives in the Catch2 suite (test_blocker_loss.cpp, test_init_link_states.cpp).

import sys
import os
import unittest
import numpy as np
import numpy.testing as npt

current_dir = os.path.dirname(os.path.abspath(__file__))
package_path = os.path.join(current_dir, "../../lib")
if package_path not in sys.path:
    sys.path.append(package_path)

import quadriga_lib

gbsm = quadriga_lib.gbsm
D = np.pi / 180
BLK = np.array([30 * D, 0.0, 10 * D, 5 * D, 10.0])  # azimuth, elevation, width, height, distance


def center_loss(fc, x, y, r):
    # TR 38.901 eq. (7.6-22) at the center of a region (all signs +)
    lam = 299792458.0 / fc
    F = lambda a: np.arctan(np.pi / 2 * np.sqrt(np.pi / lam * r * (1 / np.cos(a) - 1))) / np.pi
    return -20 * np.log10(1 - 4 * F(x / 2) * F(y / 2))


class test_case(unittest.TestCase):

    def test_values_and_shapes(self):
        L = gbsm.blocker_loss([3.5e9, 28e9], [30 * D, 200 * D], [0.0, 0.0], BLK[:, None])
        self.assertEqual(L.shape, (2, 2))
        npt.assert_allclose(L[0], [center_loss(f, 10 * D, 5 * D, 10.0) for f in (3.5e9, 28e9)], rtol=1e-10)
        npt.assert_array_equal(L[1], [0.0, 0.0])
        npt.assert_array_equal(gbsm.blocker_loss(28e9, [30 * D], [0.0], BLK), L[:1, 1:])   # one blocker as (5,)
        npt.assert_array_equal(gbsm.blocker_loss(28e9, [30 * D], [0.0], np.zeros((5, 0))), [[0.0]])
        # Self-blocking: landscape, turned by the heading; the plane wave equals src_dist = inf
        land = np.array([40, -20, 160, 75]) * D
        npt.assert_array_equal(gbsm.blocker_loss(28e9, [1.0 + 40 * D], [-20 * D], np.zeros((5, 0)), self_region=land, heading=1.0), [[30.0]])
        npt.assert_array_equal(gbsm.blocker_loss(28e9, [1.0 + 40 * D], [-20 * D], np.zeros((5, 0)), self_region=land, heading=1.0 + np.pi), [[0.0]])
        npt.assert_array_equal(gbsm.blocker_loss(28e9, [30 * D], [0.0], BLK, src_dist=[np.inf]), L[:1, 1:])
        npt.assert_array_equal(gbsm.blocker_loss(28e9, [30 * D], [0.0], BLK, src_dist=[5.0]), [[0.0]])

    def test_errors(self):
        with self.assertRaisesRegex(ValueError, "Input 'blockers' must have 5 rows."):
            gbsm.blocker_loss(28e9, [0.0], [0.0], np.ones((4, 1)))
        with self.assertRaisesRegex(ValueError, "Input 'self_region' must be empty or have 4 finite entries."):
            gbsm.blocker_loss(28e9, [0.0], [0.0], BLK, self_region=[1.0, 2.0])
        with self.assertRaisesRegex(ValueError, "Input 'src_dist' must be > 0"):
            gbsm.blocker_loss(28e9, [0.0], [0.0], BLK, src_dist=[0.0])
        with self.assertRaises(TypeError):
            gbsm.blocker_loss(28e9, [0.0], [0.0], BLK, [1, 2, 3, 4])   # keyword only

    def test_layout_and_tr38901(self):
        bs = quadriga_lib.arrayant.generate_antenna("3gpp", 10, center_freq=7e9, panel=[2, 1, 1, 1])
        hh = quadriga_lib.arrayant.generate_antenna("3GPP-UT", 10, center_freq=7e9, locations=[1, 7, 3, 5])
        c0, g0, L0, _ = quadriga_lib.channel.tr38901(bs, hh, "UMi", 7e9, n_ut=3, seed=4, grid=[0], flags=["grip", "rsrp"])
        c1, g1, L1, _ = quadriga_lib.channel.tr38901(bs, hh, "UMi", 7e9, n_ut=3, seed=4, grid=[0],
                                                     flags=["grip", "blockage", "selfblock", "rsrp"], anchor=[np.nan])
        self.assertEqual(L1["links"]["blockage"].shape, (8,))
        self.assertTrue(np.all(np.isnan(L1["links"]["blockage"])))
        self.assertIs(L1["links"]["selfblock"], True)
        self.assertEqual(L0["links"]["blockage"].size, 0)
        self.assertTrue(np.all(g1 <= g0 + 1e-9))
        self.assertTrue(np.any(g1 < g0 - 1.0))
        # init_link_states with the tuple; the links dict goes back into the pipeline
        L = quadriga_lib.layout.init_link_states(L0, flags="blockage", blockage=[2, np.nan, 20], seed=4)
        npt.assert_array_equal(L["links"]["blockage"][[0, 2]], [2, 20])
        self.assertIs(L["links"]["selfblock"], False)
        chan, _ = quadriga_lib.layout.get_channels_layout(L)
        self.assertEqual(len(chan), 27)   # 9 UTs, each to the 3 sectors of its serving site (pairing)
        # selfblock reaches the channels through the links dict (paths: taps could gain from a partly blocked sum)
        Ls = quadriga_lib.layout.init_link_states(L0, flags="selfblock", seed=4)
        Lo = dict(Ls, links=dict(Ls["links"], selfblock=False))
        p_on = [np.sum(np.abs(c["coeff"]) ** 2) for c in quadriga_lib.layout.get_channels_layout(Ls, flags="rays")[0]]
        p_off = [np.sum(np.abs(c["coeff"]) ** 2) for c in quadriga_lib.layout.get_channels_layout(Lo, flags="rays")[0]]
        self.assertTrue(np.all(np.array(p_on) <= np.array(p_off) * (1 + 1e-9)))
        self.assertTrue(np.any(np.array(p_on) < 0.8 * np.array(p_off)))
        with self.assertRaisesRegex(ValueError, "Input 'blockage' needs the flag 'blockage'."):
            quadriga_lib.layout.init_link_states(L0, blockage=[2])
        with self.assertRaisesRegex(ValueError, "Flag 'grip': the UT array must be a handheld UT"):
            quadriga_lib.channel.tr38901(bs, bs, "UMi", 7e9, n_ut=1, seed=4, grid=[0], flags="grip")


if __name__ == '__main__':
    unittest.main()
