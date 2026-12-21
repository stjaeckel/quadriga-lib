# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.

# Python interface test for quadriga_lib.version.

import sys
import os
import unittest
import numpy as np

# Append the directory containing your package to sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
package_path = os.path.join(current_dir, '../../lib')
if package_path not in sys.path:
    sys.path.append(package_path)

import quadriga_lib

class test_case(unittest.TestCase):

    def test(self):
        # Version number plus one suffix per kernel (2 = AVX2, 3 = CUDA) that a function accepts here
        def usable(kernel):
            try:
                quadriga_lib.RTtools.ray_triangle_intersect(np.zeros((1, 3)), np.ones((1, 3)), np.eye(3).reshape(1, 9),
                                                            use_kernel=kernel)
                return True
            except (ValueError, RuntimeError):
                return False

        number = quadriga_lib.components().split("\n")[0].split("=")[1].strip()
        expected = number + ("_AVX2" if usable(2) else "") + ("_CUDA" if usable(3) else "")
        self.assertEqual(quadriga_lib.version(), expected)


if __name__ == '__main__':
    unittest.main()
