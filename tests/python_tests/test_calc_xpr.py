# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.

# Python interface test for quadriga_lib.channel.calc_xpr.

import sys
import os
import unittest
import numpy as np
import numpy.testing as npt

current_dir = os.path.dirname(os.path.abspath(__file__))
package_path = os.path.join(current_dir, '../../lib')
if package_path not in sys.path:
    sys.path.append(package_path)

import quadriga_lib


def _pad(x, n):
    """Stacked form of a list of per-snapshot arrays: zero-padded on the path axis, snapshots on a new last axis"""
    out = np.zeros(x[0].shape[:-1] + (n, len(x)))
    for s, v in enumerate(x):
        out[..., :v.shape[-1], s] = v
    return out


class test_case(unittest.TestCase):

    def test_basic_nlos_xpr(self):
        """Basic NLOS XPR with 1 LOS + 2 NLOS paths"""
        tx = np.array([[0.0], [0.0], [0.0]])
        rx = np.array([[10.0], [0.0], [0.0]])

        pw = [np.array([1.0, 0.5, 0.5])]
        M_los = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0]).reshape(8, 1)
        M_nlos1 = np.array([0.9, 0.0, 0.1, 0.0, 0.1, 0.0, 0.8, 0.0]).reshape(8, 1)
        M_nlos2 = np.array([0.7, 0.0, 0.2, 0.0, 0.3, 0.0, 0.6, 0.0]).reshape(8, 1)
        M = [np.hstack([M_los, M_nlos1, M_nlos2])]
        pl = [np.array([10.0, 12.0, 15.0])]

        xpr, pg = quadriga_lib.channel.calc_xpr(pw, M, pl, tx, rx)

        self.assertEqual(xpr.shape, (1, 6))
        self.assertEqual(pg.shape, (1,))

        # pg includes all paths
        npt.assert_allclose(pg[0], 0.5*3.225, atol=1e-10, rtol=0)

        # V-XPR = 0.65 / 0.05 = 13.0
        npt.assert_allclose(xpr[0, 1], 13.0, atol=1e-10, rtol=0)

        # H-XPR = 0.50 / 0.025 = 20.0
        npt.assert_allclose(xpr[0, 2], 20.0, atol=1e-10, rtol=0)

        # Aggregate linear = 1.15 / 0.075
        npt.assert_allclose(xpr[0, 0], 1.15 / 0.075, atol=1e-10, rtol=0)

    def test_include_los(self):
        """Including LOS path changes XPR"""
        tx = np.array([[0.0], [0.0], [0.0]])
        rx = np.array([[10.0], [0.0], [0.0]])

        pw = [np.array([1.0, 0.5])]
        M_los = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0]).reshape(8, 1)
        M_nlos = np.array([0.8, 0.0, 0.2, 0.0, 0.2, 0.0, 0.7, 0.0]).reshape(8, 1)
        M = [np.hstack([M_los, M_nlos])]
        pl = [np.array([10.0, 15.0])]

        # Without LOS
        xpr_no, _ = quadriga_lib.channel.calc_xpr(pw, M, pl, tx, rx, flags=[])

        # With LOS
        xpr_yes, _ = quadriga_lib.channel.calc_xpr(pw, M, pl, tx, rx, flags="los")

        # V-XPR without LOS: 0.5*0.64 / (0.5*0.04) = 16
        npt.assert_allclose(xpr_no[0, 1], 16.0, atol=1e-10, rtol=0)

        # V-XPR with LOS: (1.0 + 0.32) / 0.02 = 66
        npt.assert_allclose(xpr_yes[0, 1], 66.0, atol=1e-10, rtol=0)

    def test_complex_m_elements(self):
        """Complex-valued polarization matrix"""
        tx = np.array([[0.0], [0.0], [0.0]])
        rx = np.array([[10.0], [0.0], [0.0]])

        pw = [np.array([1.0])]
        M = [np.array([0.8, 0.2, 0.05, 0.05, 0.1, -0.1, 0.7, -0.3]).reshape(8, 1)]
        pl = [np.array([20.0])]

        xpr, pg = quadriga_lib.channel.calc_xpr(pw, M, pl, tx, rx)

        abs2_vv = 0.8**2 + 0.2**2   # 0.68
        abs2_vh = 0.1**2 + 0.1**2   # 0.02
        abs2_hv = 0.05**2 + 0.05**2  # 0.005
        abs2_hh = 0.7**2 + 0.3**2   # 0.58

        npt.assert_allclose(pg[0], 0.5*(abs2_vv + abs2_hv + abs2_vh + abs2_hh), atol=1e-14, rtol=0)
        npt.assert_allclose(xpr[0, 1], abs2_vv / abs2_vh, atol=1e-10, rtol=0)
        npt.assert_allclose(xpr[0, 2], abs2_hh / abs2_hv, atol=1e-10, rtol=0)
        npt.assert_allclose(xpr[0, 0], (abs2_vv + abs2_hh) / (abs2_hv + abs2_vh), atol=1e-10, rtol=0)

    def test_multiple_cirs(self):
        """Multiple CIRs with mobile TX/RX"""
        tx = np.array([[0.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
        rx = np.array([[10.0, 11.0], [0.0, 0.0], [0.0, 0.0]])

        pw0 = np.array([1.0, 0.5])
        pw1 = np.array([0.8, 0.4])

        M0_c0 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0]).reshape(8, 1)
        M0_c1 = np.array([0.8, 0.0, 0.15, 0.0, 0.2,  0.0, 0.7, 0.0]).reshape(8, 1)
        M1_c0 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0]).reshape(8, 1)
        M1_c1 = np.array([0.6, 0.0, 0.25, 0.0, 0.3,  0.0, 0.5, 0.0]).reshape(8, 1)

        M = [np.hstack([M0_c0, M0_c1]), np.hstack([M1_c0, M1_c1])]
        pl = [np.array([10.0, 14.0]), np.array([10.0, 13.0])]

        xpr, pg = quadriga_lib.channel.calc_xpr([pw0, pw1], M, pl, tx, rx)

        self.assertEqual(xpr.shape, (2, 6))
        self.assertEqual(pg.shape, (2,))

        # CIR 0 V-XPR: 0.5*0.64 / (0.5*0.04) = 16
        npt.assert_allclose(xpr[0, 1], 0.32 / 0.02, atol=1e-10, rtol=0)

        # CIR 1 V-XPR: 0.4*0.36 / (0.4*0.09) = 4.0
        npt.assert_allclose(xpr[1, 1], 0.144 / 0.036, atol=1e-10, rtol=0)

    def test_circular_xpr_diagonal_m(self):
        """Diagonal M with M_hh=-1 (LOS matrix of get_channels_*): perfect linear and circular isolation"""
        tx = np.array([[0.0], [0.0], [0.0]])
        rx = np.array([[5.0], [0.0], [0.0]])

        pw = [np.array([1.0])]
        M = [np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0]).reshape(8, 1)]
        pl = [np.array([20.0])]

        xpr, _ = quadriga_lib.channel.calc_xpr(pw, M, pl, tx, rx)

        # Linear XPR: perfect isolation (co-pol > 0, cross-pol = 0) => Inf
        # Circular XPR: the LOS keeps the handedness, co-pol > 0, cross-pol = 0 => Inf
        npt.assert_equal(xpr[0, 0], np.inf)
        npt.assert_equal(xpr[0, 1], np.inf)
        npt.assert_equal(xpr[0, 2], np.inf)
        npt.assert_equal(xpr[0, 3:], np.inf)

        # M = identity mirrors the H component relative to the LOS (as one reflection): circular co-pol = 0
        M = [np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]).reshape(8, 1)]
        xpr, _ = quadriga_lib.channel.calc_xpr(pw, M, pl, tx, rx)
        npt.assert_equal(xpr[0, 0], np.inf)
        npt.assert_allclose(xpr[0, 3:], 0.0, atol=1e-14, rtol=0)

    def test_window_size_effect(self):
        """Window size controls which near-LOS paths are excluded"""
        tx = np.array([[0.0], [0.0], [0.0]])
        rx = np.array([[10.0], [0.0], [0.0]])

        pw = [np.array([1.0, 0.8, 0.5])]
        M_los = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0]).reshape(8, 1)
        M_near = np.array([0.9, 0.0, 0.1,  0.0, 0.15, 0.0, 0.85, 0.0]).reshape(8, 1)
        M_far  = np.array([0.7, 0.0, 0.2,  0.0, 0.3,  0.0, 0.6,  0.0]).reshape(8, 1)
        M = [np.hstack([M_los, M_near, M_far])]
        pl = [np.array([10.0, 10.005, 12.0])]

        # Large window: excludes paths 0 and 1
        xpr_large, _ = quadriga_lib.channel.calc_xpr(
            pw, M, pl, tx, rx, flags=[], window_size=0.01)

        # Only path 2: V-XPR = 0.49/0.09
        npt.assert_allclose(xpr_large[0, 1], 0.49 / 0.09, atol=1e-10, rtol=0)

    def test_error_empty_powers(self):
        """Empty powers list should raise error"""
        tx = np.array([[0.0], [0.0], [0.0]])
        rx = np.array([[10.0], [0.0], [0.0]])
        with self.assertRaises(Exception):
            quadriga_lib.channel.calc_xpr([], [], [], tx, rx)

    def test_equal_linear_xpr(self):
        """Equal M elements give XPR = 1 in linear basis"""
        tx = np.array([[0.0], [0.0], [0.0]])
        rx = np.array([[10.0], [0.0], [0.0]])

        pw = [np.array([1.0])]
        M = [np.array([0.5, 0.0, 0.5, 0.0, 0.5, 0.0, 0.5, 0.0]).reshape(8, 1)]
        pl = [np.array([20.0])]

        xpr, _ = quadriga_lib.channel.calc_xpr(pw, M, pl, tx, rx)

        npt.assert_allclose(xpr[0, 0], 1.0, atol=1e-10, rtol=0)
        npt.assert_allclose(xpr[0, 1], 1.0, atol=1e-10, rtol=0)
        npt.assert_allclose(xpr[0, 2], 1.0, atol=1e-10, rtol=0)


    def test_none_and_flag_types(self):
        """flags: None selects the default (none); None for tx_pos / rx_pos and flags that are no str raise TypeError"""
        tx = np.array([[0.0], [0.0], [0.0]])
        rx = np.array([[10.0], [0.0], [0.0]])
        pw = [np.array([1.0, 0.5])]
        M_los = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0]).reshape(8, 1)
        M_nlos = np.array([0.8, 0.0, 0.2, 0.0, 0.2, 0.0, 0.7, 0.0]).reshape(8, 1)
        M = [np.hstack([M_los, M_nlos])]
        pl = [np.array([10.0, 15.0])]
        xpr, _ = quadriga_lib.channel.calc_xpr(pw, M, pl, tx, rx, flags=None)
        npt.assert_allclose(xpr[0, 1], 16.0, atol=1e-10, rtol=0)  # LOS excluded
        with self.assertRaises(TypeError) as ctx:
            quadriga_lib.channel.calc_xpr(pw, M, pl, tx, rx, flags=2.5)
        self.assertIn("'flags'", str(ctx.exception))
        with self.assertRaises(TypeError):
            quadriga_lib.channel.calc_xpr(pw, M, pl, None, rx)
        with self.assertRaises(TypeError):
            quadriga_lib.channel.calc_xpr(pw, M, pl, tx, None)
    def test_flags_strongest_first(self):
        """With "strongest", only the LOS ray is left out; the weak cross-polar ray with the LOS length stays"""
        pw = [np.array([0.1, 1.0, 0.5])]
        pl = [np.array([10.0, 10.0, 15.0])]
        M = np.zeros((8, 3))
        M[2, 0] = M[4, 0] = 1.0
        M[0, 1], M[6, 1] = 1.0, -1.0
        M[0, 2] = M[6, 2] = 1.0
        tx, rx = np.zeros(3), np.array([10.0, 0.0, 0.0])
        xpr, _ = quadriga_lib.channel.calc_xpr(pw, [M], pl, tx, rx)
        self.assertTrue(np.isinf(xpr[0, 0]))
        xpr, _ = quadriga_lib.channel.calc_xpr(pw, [M], pl, tx, rx, flags="strongest")
        npt.assert_allclose(xpr[0, 0], 5.0, rtol=1e-12)
        xpr, _ = quadriga_lib.channel.calc_xpr(pw, [M], pl, tx, rx, flags="first")
        self.assertTrue(np.isinf(xpr[0, 0]))

    def test_stacked_input(self):
        """Stacked arrays, (n_path, n_snap) and polmat (8, n_path, n_snap), zero-padded paths, give the list form"""
        rng = np.random.default_rng(12)
        tx = np.array([[0.0], [0.0], [0.0]])
        rx = np.array([[10.0, 12.0], [0.0, 0.0], [0.0, 0.0]])
        n_p = (2, 4)
        pw = [rng.uniform(0.1, 1, n) for n in n_p]
        M = [rng.standard_normal((8, n)) for n in n_p]
        pl = [np.r_[10.0, rng.uniform(12, 30, n_p[0] - 1)], np.r_[12.0, rng.uniform(14, 30, n_p[1] - 1)]]
        ref = quadriga_lib.channel.calc_xpr(pw, M, pl, tx, rx)
        out = quadriga_lib.channel.calc_xpr(_pad(pw, 4), _pad(M, 4), _pad(pl, 4), tx, rx)
        npt.assert_allclose(out[0], ref[0], rtol=1e-12, atol=0)
        npt.assert_allclose(out[1], ref[1], rtol=1e-12, atol=0)
        with self.assertRaisesRegex(ValueError, "Input 'polmat' must have at most 3 dimensions, got 4"):
            quadriga_lib.channel.calc_xpr(_pad(pw, 4), _pad(M, 4)[..., None], _pad(pl, 4), tx, rx)

if __name__ == '__main__':
    unittest.main()
