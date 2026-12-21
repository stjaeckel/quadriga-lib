# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.

# Python interface test for quadriga_lib.tools.thread_count.
# Scope: reading, setting, the automatic mode, argument forms, error paths.
# The rule of the automatic mode is tested in the Catch2 suite (test_thread_count.cpp).

import sys
import os
import unittest
import numpy as np

# Append the directory containing the package to sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
package_path = os.path.join(current_dir, "../../lib")
if package_path not in sys.path:
    sys.path.append(package_path)

import quadriga_lib


class test_case(unittest.TestCase):

    def tearDown(self):
        quadriga_lib.tools.thread_count(0)

    def test_read_set_auto(self):
        n_auto = quadriga_lib.tools.thread_count(0)
        self.assertIsInstance(n_auto, int)
        self.assertGreaterEqual(n_auto, 1)
        self.assertEqual(quadriga_lib.tools.thread_count(), n_auto)

        self.assertEqual(quadriga_lib.tools.thread_count(3), 3)
        self.assertEqual(quadriga_lib.tools.thread_count(), 3)
        self.assertEqual(quadriga_lib.tools.thread_count(None), 3)
        self.assertEqual(quadriga_lib.tools.thread_count([2]), 2)
        self.assertEqual(quadriga_lib.tools.thread_count(np.array([4.0])), 4)
        self.assertEqual(quadriga_lib.tools.thread_count(n_threads=1), 1)
        self.assertEqual(quadriga_lib.tools.thread_count(1024), 1024)

        self.assertEqual(quadriga_lib.tools.thread_count(0), n_auto)

    def test_errors(self):
        n_auto = quadriga_lib.tools.thread_count(0)
        with self.assertRaisesRegex(ValueError, "'n_threads' must be a single value."):
            quadriga_lib.tools.thread_count([1, 2])
        with self.assertRaisesRegex(ValueError, "'n_threads' must be at most 1024."):
            quadriga_lib.tools.thread_count(1025)
        with self.assertRaises((ValueError, TypeError)):
            quadriga_lib.tools.thread_count(-1)
        with self.assertRaises((ValueError, TypeError)):
            quadriga_lib.tools.thread_count(1.5)
        self.assertEqual(quadriga_lib.tools.thread_count(), n_auto)


if __name__ == '__main__':
    unittest.main()
