# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.

# Python interface test for quadriga_lib.sos.init.
# Scope: argument and output handling, defaults, array handling, error paths.
# Physics validation lives in the Catch2 suite (test_sos_init.cpp).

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

    def test_basic_call(self):
        phase = quadriga_lib.sos.init(7, 3, seed=42)
        self.assertIsInstance(phase, np.ndarray)
        self.assertEqual(phase.shape, (7, 3))  # (n_coeff, n_gen)
        self.assertEqual(phase.dtype, np.float64)
        self.assertTrue(np.all(phase >= -np.pi) and np.all(phase < np.pi))
        self.assertGreater(np.max(np.abs(phase)), 1.0)
        self.assertEqual(np.unique(phase).size, 21)  # every element is written

    def test_keyword_arguments(self):
        ref = quadriga_lib.sos.init(7, 3, seed=42)
        phase = quadriga_lib.sos.init(n_coeff=7, n_gen=3, seed=42)
        npt.assert_array_equal(phase, ref)

    def test_seed_and_fill_order(self):
        ref = quadriga_lib.sos.init(7, 3, seed=42)

        # A seed is reproducible; the array is filled column by column from one stream
        npt.assert_array_equal(quadriga_lib.sos.init(7, 3, seed=42), ref)
        npt.assert_array_equal(quadriga_lib.sos.init(7, 5, seed=42)[:, :3], ref)

        # n_coeff and n_gen are not swapped
        phase = quadriga_lib.sos.init(3, 7, seed=42)
        self.assertEqual(phase.shape, (3, 7))
        npt.assert_array_equal(phase.flatten(order="F"), ref.flatten(order="F"))

        phase = quadriga_lib.sos.init(7, 3, seed=43)
        self.assertGreater(np.max(np.abs(phase - ref)), 0.1)

        # The random state of numpy has no effect
        np.random.seed(1)
        a = quadriga_lib.sos.init(7, 3, seed=42)
        np.random.seed(2)
        npt.assert_array_equal(quadriga_lib.sos.init(7, 3, seed=42), a)

    def test_optional_inputs(self):
        ref = quadriga_lib.sos.init(7, 3, seed=42)

        # seed = -1 (system random device: new values on each call)
        p1 = quadriga_lib.sos.init(9, 1)
        p2 = quadriga_lib.sos.init(9, 1)
        self.assertEqual(p1.shape, (9, 1))
        self.assertGreater(np.max(np.abs(p1 - p2)), 1e-6)

        npt.assert_array_equal(quadriga_lib.sos.init(7, 1, seed=42), ref[:, :1])

        p3 = quadriga_lib.sos.init(7, 3, seed=-1)
        self.assertGreater(np.max(np.abs(p3 - ref)), 1e-6)

        # numpy integers
        npt.assert_array_equal(quadriga_lib.sos.init(np.uint32(7), np.int64(3), seed=np.int32(42)), ref)

    def test_rotate(self):
        ref = quadriga_lib.sos.init(7, 3, seed=42)
        phase, rot = quadriga_lib.sos.init(7, 3, seed=42, rotate=True)
        npt.assert_array_equal(phase, ref)  # own stream: the phases do not depend on the rotation
        self.assertEqual(rot.shape, (3, 3))
        npt.assert_allclose(rot.T @ rot, np.eye(3), atol=1e-12, rtol=0)
        self.assertGreater(np.linalg.det(rot), 0.0)
        npt.assert_array_equal(quadriga_lib.sos.init(7, 3, seed=42, rotate=True)[1], rot)
        self.assertGreater(np.max(np.abs(quadriga_lib.sos.init(7, 3, seed=43, rotate=True)[1] - rot)), 1e-3)
        npt.assert_array_equal(quadriga_lib.sos.init(7, 3, seed=42, rotate=False), ref)
        with self.assertRaises(TypeError):
            quadriga_lib.sos.init(7, 3, seed=42, rotate="yes")

    def test_errors(self):
        # Thrown by C++: std::invalid_argument -> ValueError
        with self.assertRaises(ValueError) as ctx:
            quadriga_lib.sos.init(0, 1)
        self.assertIn("n_coeff", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            quadriga_lib.sos.init(7, 0)
        self.assertIn("n_gen", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            quadriga_lib.sos.init(7, 3, seed=-2)
        self.assertIn("seed", str(ctx.exception))

        # Rejected by pybind11
        with self.assertRaises(TypeError):
            quadriga_lib.sos.init()
        with self.assertRaises(TypeError):  # n_gen is mandatory, as in C++
            quadriga_lib.sos.init(7)
        with self.assertRaises(TypeError):
            quadriga_lib.sos.init(7, no_such_argument=1)
        with self.assertRaises(TypeError):
            quadriga_lib.sos.init(-7, 1)   # unsigned
        with self.assertRaises(TypeError):
            quadriga_lib.sos.init(7.0, 1)  # no implicit conversion from float

    def test_output_size_overflow(self):
        # The byte size of the output exceeds the address range; rejected before numpy sees the strides
        for n_coeff, n_gen in ((2**63 - 1, 1), (2**62, 4), (2**33, 2**33)):
            with self.assertRaises(ValueError) as ctx:
                quadriga_lib.sos.init(n_coeff, n_gen)
            self.assertIn("too large", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
