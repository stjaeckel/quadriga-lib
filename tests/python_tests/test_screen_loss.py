# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.

# Python interface test for quadriga_lib.gbsm.screen_loss.
# Scope: argument and output handling, optional path type, error paths.
# Physics validation lives in the Catch2 suite (test_screen_loss.cpp).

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
RX = np.array([10.0, -3.0, 1.5])
TX = np.array([0.0, 0.0, 25.0])
AZ, EL = 0.7, 0.25
U = np.array([np.cos(EL) * np.cos(AZ), np.cos(EL) * np.sin(AZ), np.sin(EL)])
FC = np.array([3.5e9, 28e9])


class test_case(unittest.TestCase):

    def test_values_and_shapes(self):
        # A human 2 m from the UT, centred on the ray: 3.5 and 9.5 dB (NumPy evaluation)
        L = gbsm.screen_loss(FC, TX, RX, [AZ], [EL], (RX + 2 * U)[:, None], [[0.3], [1.7]])
        self.assertEqual(L.shape, (1, 2))
        npt.assert_allclose(L[0], [3.5, 9.5], atol=0.05)
        L1 = gbsm.screen_loss(FC.astype(np.float32), TX, RX, np.array([AZ]), np.array([EL]),
                              (RX + 2 * U)[:, None], np.array([[0.3], [1.7]]), path_type=[2])
        npt.assert_allclose(L1, L, rtol=1e-6)
        # Rays along the direction of the Tx, a screen beyond it: LOS ends at the Tx, NLOS not limited; no screens
        D = np.asarray(TX, float) - np.asarray(RX, float)
        azl, ell = np.arctan2(D[1], D[0]), np.arcsin(D[2] / np.linalg.norm(D))
        P = (RX + 40 / np.linalg.norm(D) * D)[:, None]
        L2 = gbsm.screen_loss(FC, TX, RX, [azl, azl], [ell, ell], P, [[0.3], [1.7]], path_type=[0, 2])
        npt.assert_array_equal(L2[0], [0.0, 0.0])
        self.assertTrue(np.all(L2[1] > 0.0))
        npt.assert_array_equal(gbsm.screen_loss(FC, TX, RX, [AZ], [EL], np.zeros((3, 0)), np.zeros((2, 0))), [[0.0, 0.0]])

    def test_lbs_pos(self):
        # A scatterer 1.5 m from the UT: a screen at 2 m lies beyond it, no loss; LOS columns are not used
        lbs = (RX + 1.5 * U)[:, None]
        L = gbsm.screen_loss(FC, TX, RX, [AZ], [EL], (RX + 2 * U)[:, None], [0.3, 1.7], lbs_pos=lbs)
        npt.assert_array_equal(L, [[0.0, 0.0]])
        L0 = gbsm.screen_loss(FC, TX, RX, [AZ], [EL], (RX + 2 * U)[:, None], [0.3, 1.7], path_type=[0], lbs_pos=lbs)
        npt.assert_array_equal(L0, gbsm.screen_loss(FC, TX, RX, [AZ], [EL], (RX + 2 * U)[:, None], [0.3, 1.7], path_type=[0]))
        with self.assertRaises(ValueError):
            gbsm.screen_loss(FC, TX, RX, [AZ], [EL], (RX + 2 * U)[:, None], [0.3, 1.7], lbs_pos=np.zeros((3, 2)))

    def test_errors(self):
        with self.assertRaises(ValueError) as ctx:
            gbsm.screen_loss(FC, TX, RX, [AZ], [EL], RX[:, None], [[1.0], [0.0]])
        self.assertIn("Input 'screen_size' must be finite and > 0.", str(ctx.exception))
        with self.assertRaises(ValueError):
            gbsm.screen_loss(FC, TX, RX, [AZ], [EL], RX[:, None], [[1.0], [1.0]], path_type=[3])
        with self.assertRaises(TypeError):
            gbsm.screen_loss(FC, TX, RX, [AZ], [EL], RX[:, None])


if __name__ == '__main__':
    unittest.main()
