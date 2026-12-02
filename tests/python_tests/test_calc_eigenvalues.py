# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.

# Python interface test for quadriga_lib.channel.calc_eigenvalues.
# Scope: argument and output handling, shapes, memory layouts, defaults, error paths.
# The eigenvalues themselves are tested in the Catch2 suite (test_calc_eigenvalues.cpp).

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
        # 2 Rx, 3 Tx, 24 subcarriers, 2 snapshots: row 0 uses only column 0, row 1 only column 2, so the mean powers of
        # the two entries are the eigenvalues of both sides (and 0 for the third Tx value)
        k = np.arange(24.0)
        self.power = np.stack((np.stack((1 + k, 50 + 2 * k)), np.stack((100 + k, 3 * k))), axis=-1)  # (entry, k, snap)
        self.hmat = np.zeros((2, 3, 24, 2), dtype=complex)
        self.hmat[0, 0] = np.sqrt(self.power[0]) * np.exp(1j * k)[:, None]
        self.hmat[1, 2] = -1j * np.sqrt(self.power[1])

    def ref(self, group_size, n_eig=2):
        # Sorted mean powers (n_eig, n_group, n_snap)
        p = self.power.reshape(2, -1, group_size, 2).mean(axis=2)
        return np.concatenate((np.sort(p, axis=0)[::-1], np.zeros((n_eig - 2,) + p.shape[1:])))

    def check(self, ev, ref):
        self.assertEqual(ev.shape, ref.shape)
        self.assertEqual(ev.dtype, np.float64)
        npt.assert_allclose(ev, ref, rtol=0, atol=1e-12 * ref.max())

    def test_defaults_and_options(self):
        f = quadriga_lib.channel.calc_eigenvalues
        self.check(f(self.hmat), self.ref(12))
        self.check(f(hmat=self.hmat, group_size=12, tx_side=None), self.ref(12))
        self.check(f(self.hmat, group_size=0), self.ref(24))
        self.check(f(self.hmat, group_size=1), self.ref(1))
        self.check(f(self.hmat, group_size=np.int64(4), tx_side=np.bool_(True)), self.ref(4, 3))
        self.check(f(self.hmat, tx_side=True), self.ref(12, 3))

    def test_shapes(self):
        # The output always has 3 dimensions; missing trailing input dimensions are 1
        f = quadriga_lib.channel.calc_eigenvalues
        self.check(f(self.hmat[..., 1]), self.ref(12)[..., 1:])
        h = np.array([[3.0, 4.0j], [0.0, 0.0]])
        self.check(f(h, group_size=1), np.array([25.0, 0.0]).reshape(2, 1, 1))
        self.check(f(h[0], group_size=1), np.array([25.0, 0.0]).reshape(2, 1, 1))  # (2,): 2 Rx, 1 Tx
        self.check(f(h[0], group_size=1, tx_side=True), np.full((1, 1, 1), 25.0))
        self.check(f(2j, group_size=0), np.full((1, 1, 1), 4.0))

    def test_memory_layouts(self):
        # C and Fortran order, strided, reversed and read-only arrays, lists and other types; the input is not modified
        f = quadriga_lib.channel.calc_eigenvalues
        big = np.full((4, 3, 24, 4), 9.0 + 9.0j)
        big[::2, :, :, 1::2] = self.hmat
        read_only = np.asfortranarray(self.hmat)
        read_only.flags.writeable = False
        for h in (self.hmat, np.asfortranarray(self.hmat), big[::2, :, :, 1::2], self.hmat[::-1], read_only,
                  self.hmat.tolist()):
            before = np.array(h)
            self.check(f(h), self.ref(12))
            npt.assert_array_equal(h, before)
        npt.assert_allclose(f(self.hmat.astype(np.complex64)), self.ref(12), rtol=1e-6)
        self.check(f(np.abs(self.hmat)), self.ref(12))  # Real input

    def test_frequency_response_input(self):
        # Two paths of equal power with a quarter period of phase between the subcarriers
        coeff = np.ones((2, 1, 2), dtype=complex)
        coeff[1, 0, 1] = -1.0
        delay = np.array([0.0, 1e-6]).reshape(1, 1, 2)
        hmat = quadriga_lib.channel.freq_response([coeff], [delay], np.arange(4) / 4, 1e6)
        self.assertEqual(hmat.shape, (2, 1, 4, 1))
        ev = quadriga_lib.channel.calc_eigenvalues(hmat, group_size=4)
        self.assertEqual(ev.shape, (2, 1, 1))
        npt.assert_allclose(ev[:, 0, 0], [2.0, 2.0], rtol=1e-6)

    def test_errors(self):
        f = quadriga_lib.channel.calc_eigenvalues
        for group_size in (5, 48):
            with self.assertRaisesRegex(ValueError, "Input 'group_size' must divide the number of subcarriers"):
                f(self.hmat, group_size=group_size)
        for shape in ((0,), (2, 0, 12), (2, 3, 12, 0)):
            with self.assertRaisesRegex(ValueError, "Input 'hmat' cannot be empty."):
                f(np.zeros(shape))
        with self.assertRaisesRegex(ValueError, "Expected 1D, 2D, 3D or 4D array, got 5D"):
            f(np.ones((1, 1, 12, 1, 1)))
        for group_size in (-1, 1.5, None):
            with self.assertRaisesRegex(TypeError, "incompatible function arguments"):
                f(self.hmat, group_size=group_size)
        with self.assertRaisesRegex(TypeError, "Input 'tx_side' must be a bool or None."):
            f(self.hmat, tx_side=1)
        for args in ((), (None,), (self.hmat, 12)):
            with self.assertRaisesRegex(TypeError, "incompatible function arguments"):
                f(*args)


if __name__ == '__main__':
    unittest.main()
