# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.

# Tests of quadriga_lib.RTtools.icosphere: arguments, defaults, outputs, radius check, flag, output size limit.

import sys
import os
import unittest
import numpy as np

# Append the directory containing your package to sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
package_path = os.path.join(current_dir, '../../lib')
if package_path not in sys.path:
    sys.path.append(package_path)

from quadriga_lib import RTtools

class test_case(unittest.TestCase):

    def test(self):

        mesh, center, length, trivec, tridir = RTtools.icosphere(1, 1.0)
        self.assertEqual(mesh.shape, (20,9))
        self.assertEqual(center.shape, (20,3))
        self.assertEqual(length.shape, (20,))
        self.assertEqual(trivec.shape, (20,9))
        self.assertEqual(tridir.shape, (20,6))

        # The mesh holds the vertices center + trivec, at the radius
        np.testing.assert_allclose(mesh, np.tile(center, (1, 3)) + trivec, atol=1e-14, rtol=0)
        np.testing.assert_allclose(np.linalg.norm(mesh[:, 3:6], axis=1), 1.0, atol=1e-14, rtol=0)

        # Defaults: n_div = 1, radius = 1; by position and by keyword
        for out in (RTtools.icosphere(), RTtools.icosphere(1), RTtools.icosphere(n_div=1, radius=1.0)):
            for a, b in zip(out, (mesh, center, length, trivec, tridir)):
                np.testing.assert_array_equal(a, b)
        mesh2 = RTtools.icosphere(radius=2.0)[0]
        np.testing.assert_allclose(mesh2, 2.0 * mesh, atol=1e-14, rtol=0)

        # Cartesian vertex directions with the flag "xyz"
        tridir_xyz = RTtools.icosphere(2, 1.0, flags="xyz")[4]
        self.assertEqual(tridir_xyz.shape, (80,9))

    def test_invalid_radius(self):
        # The radius must be finite and positive
        for r in (0.0, -1.0, float('nan'), float('inf')):
            with self.subTest(radius=r):
                with self.assertRaises(ValueError):
                    RTtools.icosphere(1, r)

    def test_none_and_flag_types(self):
        # flags: None selects the default (none), other types than str or a list of str raise TypeError
        ref = RTtools.icosphere(2, 1.0)
        out = RTtools.icosphere(2, 1.0, flags=None)
        for a, b in zip(ref, out):
            np.testing.assert_array_equal(a, b)
        with self.assertRaises(TypeError) as ctx:
            RTtools.icosphere(2, 1.0, flags=2.5)
        self.assertIn("'flags'", str(ctx.exception))


class test_n_div_too_large(unittest.TestCase):

    # Checked before the outputs are allocated: 20 * n_div^2 wraps to a huge but representable count for 2^31 + 1
    def test(self):
        for n_div in (2**31 + 1, 2**30, 2**32):
            with self.assertRaisesRegex(ValueError, "Input 'n_div' is too large."):
                RTtools.icosphere(n_div, 1.0)


if __name__ == '__main__':
    unittest.main()
