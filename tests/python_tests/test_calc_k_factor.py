# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.

# Python interface test for quadriga_lib.channel.calc_k_factor.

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

    def test_basic_functionality(self):
        """Single snapshot: 3 paths, TX at origin, RX at (10, 0, 0)"""
        powers = [np.array([1.0, 0.5, 0.25])]
        path_length = [np.array([10.0, 11.0, 12.0])]
        tx_pos = np.array([[0.0], [0.0], [0.0]])
        rx_pos = np.array([[10.0], [0.0], [0.0]])

        kf, pg = quadriga_lib.channel.calc_k_factor(powers, path_length, tx_pos, rx_pos, window_size=0.01)

        self.assertEqual(kf.shape, (1,))
        self.assertEqual(pg.shape, (1,))
        npt.assert_allclose(kf[0], 1.0 / 0.75, atol=1e-10, rtol=0)
        npt.assert_allclose(pg[0], 1.75, atol=1e-10, rtol=0)

    def test_position_as_row(self):
        """Positions of shape (1, 3) and (3,) are one position"""
        powers = [np.array([1.0, 0.5, 0.25])]
        path_length = [np.array([10.0, 11.0, 12.0])]
        for rx_pos in (np.array([10.0, 0.0, 0.0]), np.array([[10.0, 0.0, 0.0]])):
            kf, _ = quadriga_lib.channel.calc_k_factor(powers, path_length, np.zeros((1, 3)), rx_pos)
            npt.assert_allclose(kf[0], 1.0 / 0.75, atol=1e-10, rtol=0)

    def test_multiple_los_paths(self):
        """Two paths within LOS window"""
        powers = [np.array([2.0, 1.0, 0.5])]
        path_length = [np.array([10.0, 10.005, 15.0])]
        tx_pos = np.array([[0.0], [0.0], [0.0]])
        rx_pos = np.array([[10.0], [0.0], [0.0]])

        kf, pg = quadriga_lib.channel.calc_k_factor(powers, path_length, tx_pos, rx_pos, window_size=0.01)

        npt.assert_allclose(kf[0], 3.0 / 0.5, atol=1e-10, rtol=0)
        npt.assert_allclose(pg[0], 3.5, atol=1e-10, rtol=0)

    def test_no_nlos_paths(self):
        """All paths within LOS window => infinite K-Factor"""
        powers = [np.array([1.0, 0.5])]
        path_length = [np.array([10.0, 10.005])]
        tx_pos = np.array([[0.0], [0.0], [0.0]])
        rx_pos = np.array([[10.0], [0.0], [0.0]])

        kf, pg = quadriga_lib.channel.calc_k_factor(powers, path_length, tx_pos, rx_pos, window_size=0.01)

        self.assertTrue(np.isinf(kf[0]))
        self.assertGreater(kf[0], 0.0)

    def test_no_los_paths(self):
        """All paths beyond LOS window => zero K-Factor"""
        powers = [np.array([1.0, 0.5])]
        path_length = [np.array([11.0, 12.0])]
        tx_pos = np.array([[0.0], [0.0], [0.0]])
        rx_pos = np.array([[10.0], [0.0], [0.0]])

        kf, pg = quadriga_lib.channel.calc_k_factor(powers, path_length, tx_pos, rx_pos, window_size=0.01)

        self.assertEqual(kf[0], 0.0)
        npt.assert_allclose(pg[0], 1.5, atol=1e-10, rtol=0)

    def test_multiple_snapshots_mobile_rx(self):
        """2 snapshots, fixed TX, mobile RX"""
        powers = [np.array([1.0, 0.5]), np.array([2.0, 1.0])]
        path_length = [np.array([10.0, 12.0]), np.array([20.0, 25.0])]
        tx_pos = np.array([[0.0], [0.0], [0.0]])
        rx_pos = np.array([[10.0, 20.0], [0.0, 0.0], [0.0, 0.0]])

        kf, pg = quadriga_lib.channel.calc_k_factor(powers, path_length, tx_pos, rx_pos, window_size=0.01)

        self.assertEqual(kf.shape, (2,))
        self.assertEqual(pg.shape, (2,))
        npt.assert_allclose(kf[0], 1.0 / 0.5, atol=1e-10, rtol=0)
        npt.assert_allclose(kf[1], 2.0 / 1.0, atol=1e-10, rtol=0)
        npt.assert_allclose(pg[0], 1.5, atol=1e-10, rtol=0)
        npt.assert_allclose(pg[1], 3.0, atol=1e-10, rtol=0)

    def test_3d_positions(self):
        """TX and RX in 3D space"""
        powers = [np.array([1.0, 0.5])]
        path_length = [np.array([5.0, 8.0])]
        tx_pos = np.array([[0.0], [0.0], [0.0]])
        rx_pos = np.array([[3.0], [4.0], [0.0]])  # dTR = 5.0

        kf, pg = quadriga_lib.channel.calc_k_factor(powers, path_length, tx_pos, rx_pos, window_size=0.01)

        npt.assert_allclose(kf[0], 1.0 / 0.5, atol=1e-10, rtol=0)

    def test_custom_window_size(self):
        """Different window sizes change LOS classification"""
        powers = [np.array([1.0, 0.5, 0.25])]
        path_length = [np.array([10.0, 10.5, 12.0])]
        tx_pos = np.array([[0.0], [0.0], [0.0]])
        rx_pos = np.array([[10.0], [0.0], [0.0]])

        # Small window: only first path is LOS
        kf, _ = quadriga_lib.channel.calc_k_factor(powers, path_length, tx_pos, rx_pos, window_size=0.01)
        npt.assert_allclose(kf[0], 1.0 / 0.75, atol=1e-10, rtol=0)

        # Large window: first two paths are LOS
        kf, _ = quadriga_lib.channel.calc_k_factor(powers, path_length, tx_pos, rx_pos, window_size=1.0)
        npt.assert_allclose(kf[0], 1.5 / 0.25, atol=1e-10, rtol=0)

    def test_empty_snapshot(self):
        """Snapshot with no paths"""
        powers = [np.array([])]
        path_length = [np.array([])]
        tx_pos = np.array([[0.0], [0.0], [0.0]])
        rx_pos = np.array([[10.0], [0.0], [0.0]])

        kf, pg = quadriga_lib.channel.calc_k_factor(powers, path_length, tx_pos, rx_pos, window_size=0.01)

        self.assertEqual(kf[0], 0.0)
        self.assertEqual(pg[0], 0.0)

    def test_error_empty_powers(self):
        """Empty powers list should raise error"""
        with self.assertRaises(Exception):
            quadriga_lib.channel.calc_k_factor([], [], np.zeros((3, 1)), np.zeros((3, 1)), window_size=0.01)

    def test_error_mismatched_sizes(self):
        """Mismatched powers and path_length list sizes"""
        powers = [np.array([1.0]), np.array([2.0])]
        path_length = [np.array([10.0])]
        tx_pos = np.array([[0.0], [0.0], [0.0]])
        rx_pos = np.array([[10.0], [0.0], [0.0]])

        with self.assertRaises(Exception):
            quadriga_lib.channel.calc_k_factor(powers, path_length, tx_pos, rx_pos, window_size=0.01)

    def test_error_wrong_tx_pos_shape(self):
        """Wrong tx_pos shape should raise error"""
        powers = [np.array([1.0])]
        path_length = [np.array([10.0])]
        tx_pos = np.array([[0.0], [0.0]])  # 2 rows instead of 3
        rx_pos = np.array([[10.0], [0.0], [0.0]])

        with self.assertRaises(Exception):
            quadriga_lib.channel.calc_k_factor(powers, path_length, tx_pos, rx_pos, window_size=0.01)


    def test_none_for_mandatory_arrays(self):
        """None for tx_pos / rx_pos is rejected by pybind11"""
        powers = [np.array([1.0])]
        path_length = [np.array([10.0])]
        pos = np.zeros((3, 1))
        with self.assertRaises(TypeError):
            quadriga_lib.channel.calc_k_factor(powers, path_length, None, pos)
        with self.assertRaises(TypeError):
            quadriga_lib.channel.calc_k_factor(powers, path_length, pos, None)
    def test_flags(self):
        """Flags reach C++: one LOS path of the window; both flags or an unknown flag raise"""
        powers = [np.array([0.5] + [0.03] * 10 + [0.15, 0.05])]
        path_length = [np.array([10.0] * 11 + [20.0, 30.0])]
        tx_pos, rx_pos = np.zeros(3), np.array([10.0, 0.0, 0.0])
        kf, _ = quadriga_lib.channel.calc_k_factor(powers, path_length, tx_pos, rx_pos)
        npt.assert_allclose(kf, [4.0], rtol=1e-12)
        for flags in ("strongest", ["first"]):
            kf, pg = quadriga_lib.channel.calc_k_factor(powers, path_length, tx_pos, rx_pos, flags=flags)
            npt.assert_allclose(kf, [1.0], rtol=1e-12)
            npt.assert_allclose(pg, [1.0], rtol=1e-12)
        kf, _ = quadriga_lib.channel.calc_k_factor(powers, path_length, tx_pos, rx_pos, flags=None, window_size=0.01)
        npt.assert_allclose(kf, [4.0], rtol=1e-12)
        with self.assertRaisesRegex(ValueError, "cannot be combined"):
            quadriga_lib.channel.calc_k_factor(powers, path_length, tx_pos, rx_pos, flags=["strongest", "first"])
        with self.assertRaisesRegex(ValueError, "unknown flag 'los'"):
            quadriga_lib.channel.calc_k_factor(powers, path_length, tx_pos, rx_pos, flags="los")

    def test_stacked_input(self):
        """(n_path, n_snap) arrays of a stacked channel, zero-padded paths, give the values of the list form"""
        tx_pos = np.array([[0.0], [0.0], [10.0]])
        rx_pos = np.array([[30.0, 40.0], [0.0, 0.0], [1.5, 1.5]])
        d = np.linalg.norm(rx_pos - tx_pos, axis=0)
        powers = [np.array([1.0, 0.3, 0.2]), np.array([0.5, 0.4, 0.1, 0.1, 0.05])]
        path_length = [np.array([d[0], d[0] + 20, d[0] + 35]), np.array([d[1], d[1] + 5, d[1] + 9, d[1] + 40, d[1] + 60])]
        for flags in (None, "strongest"):
            ref = quadriga_lib.channel.calc_k_factor(powers, path_length, tx_pos, rx_pos, flags=flags)
            out = quadriga_lib.channel.calc_k_factor(_pad(powers, 5), _pad(path_length, 5), tx_pos, rx_pos, flags=flags)
            npt.assert_allclose(out[0], ref[0], rtol=1e-12, atol=0)
            npt.assert_allclose(out[1], ref[1], rtol=1e-12, atol=0)

if __name__ == '__main__':
    unittest.main()
