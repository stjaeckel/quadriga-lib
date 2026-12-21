# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.

# Python interface test for quadriga_lib.channel.spatial_correlation.
# Scope: argument passing by position and keyword, the output shape and dtype, defaults, integer and float port
# inputs, the use as corr of channel.tdl, and error paths. The values are tested in the Catch2 suite
# (test_spatial_correlation.cpp).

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


def block(c):
    return np.array([[1.0, c], [c, 1.0]])


class test_case(unittest.TestCase):

    def test_values(self):
        # 2 BS ports and 2 UT ports: R_BS (x) R_UT, pair index i_ut + 2 i_bs
        R = quadriga_lib.channel.spatial_correlation([2], [2], alpha=0.6, beta=0.3)
        self.assertEqual(R.shape, (4, 4))
        self.assertEqual(R.dtype, np.complex128)
        npt.assert_allclose(R, np.kron(block(0.6), block(0.3)), atol=1e-14, rtol=0)

        # {vertical, horizontal} reach the right dimension; keywords for the mandatory inputs; int32 and float ports
        R = quadriga_lib.channel.spatial_correlation(bs_ports=np.array([1, 2], dtype=np.int32), ut_ports=[2.0, 1.0],
                                                     alpha=[0.0, 0.5], beta=np.array([0.7, 0.0]))
        npt.assert_allclose(R, np.kron(block(0.5), block(0.7)), atol=1e-14, rtol=0)

        # gamma with 2 BS polarisations and 1 UT polarisation; defaults: one port at each end
        R = quadriga_lib.channel.spatial_correlation([1, 1, 2], [1], gamma=0.4)
        npt.assert_allclose(R, block(-0.4), atol=1e-14, rtol=0)
        npt.assert_allclose(quadriga_lib.channel.spatial_correlation([], []), [[1.0]], atol=0, rtol=0)
        npt.assert_allclose(quadriga_lib.channel.spatial_correlation([3], [2], alpha=None, beta=None, gamma=0.0), np.eye(6),
                            atol=0, rtol=0)

    def test_use_as_corr(self):
        # The matrix is the corr input of channel.tdl for 8 BS ports and 2 UT ports
        R = quadriga_lib.channel.spatial_correlation([4, 1, 2], [1, 1, 2], alpha=0.9, beta=0.9, gamma=0.3)
        self.assertEqual(R.shape, (16, 16))
        c = quadriga_lib.channel.tdl("TDL-A", 8, 2, seed=1, corr=R)[0]
        self.assertEqual(c["coeff"][0].shape, (2, 8, 23))

    def test_keywords(self):
        with self.assertRaises(TypeError):
            quadriga_lib.channel.spatial_correlation([2], [2], 0.5)
        with self.assertRaises(TypeError):
            quadriga_lib.channel.spatial_correlation(None, [2])

    def test_errors(self):
        cases = [
            (dict(bs_ports=[1, 1, 3], ut_ports=[1]), "Input 'bs_ports' must hold at most 3 entries {M_P, N_P, P}, with P = 1 or 2."),
            (dict(bs_ports=[1], ut_ports=[1, 1, 1, 1]), "Input 'ut_ports' must hold at most 3 entries {M_P, N_P, P}, with P = 1 or 2."),
            (dict(bs_ports=[2], ut_ports=[1], alpha=[1.5]), "Input 'alpha' must be empty or hold 1 or 2 values in [0, 1]."),
            (dict(bs_ports=[2], ut_ports=[1], beta=[0.1, 0.2, 0.3]), "Input 'beta' must be empty or hold 1 or 2 values in [0, 1]."),
            (dict(bs_ports=[1, 1, 2], ut_ports=[1], gamma=2.0), "Input 'gamma' must be finite and in [-1, 1]."),
        ]
        for kw, msg in cases:
            with self.assertRaises(ValueError) as cm:
                quadriga_lib.channel.spatial_correlation(**kw)
            self.assertEqual(str(cm.exception), msg)
        with self.assertRaises(ValueError):
            quadriga_lib.channel.spatial_correlation([-1], [1])


if __name__ == "__main__":
    unittest.main()
