# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.

# Python interface test for quadriga_lib.sos.val.
# Scope: argument and output handling, defaults, array handling, error paths.
# Physics validation lives in the Catch2 suite (test_sos_val.cpp).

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


def rotation(a, b, c):
    # Rotation matrix Rz(a) @ Ry(b) @ Rx(c)
    rz = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[np.cos(b), 0.0, np.sin(b)], [0.0, 1.0, 0.0], [-np.sin(b), 0.0, np.cos(b)]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(c), -np.sin(c)], [0.0, np.sin(c), np.cos(c)]])
    return rz @ ry @ rx


class test_case(unittest.TestCase):

    def setUp(self):
        # Two sinusoids along x and y with 4 m wavelength, amplitude sqrt(2/2) = 1
        # Generator 0: cos( pi/2 x ) + cos( pi/2 y );  generator 1: -sin( pi/2 x ) + cos( pi/2 y )
        self.spatial_freq = np.array([[0.25, 0.0, 0.0], [0.0, 0.25, 0.0]])
        self.phase = np.array([[0.0, np.pi / 2], [0.0, 0.0]])
        self.pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
        self.ref = np.array([[2.0, 1.0], [1.0, 0.0], [0.0, -1.0]])

        # Second device; with two sinusoids the permutation of the two-device generator swaps them, so for
        # flags=[] s(a, b) = cos( pi/2 (a_x + b_y) + phi_0 ) + cos( pi/2 (a_y + b_x) + phi_1 )
        self.pos_b = np.array([[0.5, 1.0, 0.0], [2.0, 0.0, 0.0], [1.0, 3.0, 0.0]])

    def test_basic_call(self):
        val = quadriga_lib.sos.val(self.spatial_freq, self.phase, self.pos)
        self.assertIsInstance(val, np.ndarray)
        self.assertEqual(val.shape, (3, 2))  # (n_pos, n_gen)
        self.assertEqual(val.dtype, np.float64)
        npt.assert_allclose(val, self.ref, atol=1e-6, rtol=0)  # default kernel may be AVX2 (single precision)

        val = quadriga_lib.sos.val(self.spatial_freq, self.phase, self.pos, use_kernel=1)
        npt.assert_allclose(val, self.ref, atol=1e-14, rtol=0)

    def test_keyword_arguments(self):
        ref = quadriga_lib.sos.val(self.spatial_freq, self.phase, self.pos, pos_b=self.pos_b, decorr_ratio=2.0,
                                   flags="uniform", use_kernel=1)
        val = quadriga_lib.sos.val(spatial_freq=self.spatial_freq, sos_phase=self.phase, pos=self.pos, pos_b=self.pos_b,
                                   decorr_ratio=2.0, flags="uniform", use_kernel=1)
        npt.assert_array_equal(val, ref)

    def test_optional_inputs(self):
        ref = quadriga_lib.sos.val(self.spatial_freq, self.phase, self.pos, use_kernel=1)

        # None and empty arrays are the same as omitted; "directed" has no effect for one device
        val = quadriga_lib.sos.val(self.spatial_freq, self.phase, self.pos, pos_b=None, decorr_ratio=1.0,
                                   flags="directed", use_kernel=1)
        npt.assert_array_equal(val, ref)
        val = quadriga_lib.sos.val(self.spatial_freq, self.phase, self.pos, pos_b=np.zeros((0, 3)), use_kernel=1)
        npt.assert_array_equal(val, ref)
        val = quadriga_lib.sos.val(self.spatial_freq, self.phase, self.pos, flags=[], use_kernel=1)
        npt.assert_array_equal(val, ref)

        # uniform
        val = quadriga_lib.sos.val(self.spatial_freq, self.phase, self.pos, flags="uniform", use_kernel=1)
        npt.assert_allclose(val, [[0.9772498680518208, 0.8413447460685429], [0.8413447460685429, 0.5],
                                  [0.5, 0.15865525393145707]], atol=1e-14, rtol=0)

        # Two devices, reciprocal (default): the value does not change when the devices swap positions
        val = quadriga_lib.sos.val(self.spatial_freq, self.phase, self.pos, pos_b=self.pos_b, use_kernel=1)
        self.assertEqual(val.shape, (3, 2))
        npt.assert_array_equal(val, quadriga_lib.sos.val(self.spatial_freq, self.phase, self.pos_b, pos_b=self.pos,
                                                         use_kernel=1))

        # Two devices, "directed": the formula of setUp, other values than the reciprocal ones
        p, q, phi = self.pos, self.pos_b, self.phase
        ref2 = np.column_stack([np.cos(np.pi / 2 * (p[:, 0] + q[:, 1]) + phi[0, g]) +
                                np.cos(np.pi / 2 * (p[:, 1] + q[:, 0]) + phi[1, g]) for g in range(2)])
        val2 = quadriga_lib.sos.val(self.spatial_freq, self.phase, self.pos, pos_b=self.pos_b, flags="directed",
                                    use_kernel=1)
        npt.assert_allclose(val2, ref2, atol=1e-14, rtol=0)
        self.assertGreater(np.max(np.abs(val2 - val)), 0.1)

        # Second device at the origin, "directed": the value of one device, with any decorr_ratio
        origin = np.zeros((3, 3))
        for scale in (1.0, 2.0):
            val = quadriga_lib.sos.val(self.spatial_freq, self.phase, self.pos, pos_b=origin, decorr_ratio=scale,
                                       flags="directed", use_kernel=1)
            npt.assert_allclose(val, ref, atol=1e-14, rtol=0)

        # decorr_ratio of the second device: a scale of 2 equals doubled positions of the second device
        val = quadriga_lib.sos.val(self.spatial_freq, self.phase, origin, pos_b=self.pos_b, decorr_ratio=2.0,
                                   flags=[], use_kernel=1)
        val2 = quadriga_lib.sos.val(self.spatial_freq, self.phase, origin, pos_b=2.0 * self.pos_b, flags="directed",
                                    use_kernel=1)
        npt.assert_allclose(val, val2, atol=1e-14, rtol=0)

    def test_directed(self):
        # Two devices: no flag is reciprocal (also with "uniform" alone), "directed" gives s(pos, pos_b)
        rng = np.random.default_rng(7)
        f = rng.uniform(-0.2, 0.2, (20, 3))
        ph = rng.uniform(-np.pi, np.pi, (20, 2))
        pa = rng.uniform(-30, 30, (6, 3))
        pb = rng.uniform(-30, 30, (6, 3))
        u_ab = quadriga_lib.sos.val(f, ph, pa, pos_b=pb, flags="uniform", use_kernel=1)
        u_ba = quadriga_lib.sos.val(f, ph, pb, pos_b=pa, flags="uniform", use_kernel=1)
        npt.assert_array_equal(u_ab, u_ba)
        d_ab = quadriga_lib.sos.val(f, ph, pa, pos_b=pb, flags="directed", use_kernel=1)
        d_ba = quadriga_lib.sos.val(f, ph, pb, pos_b=pa, flags="directed", use_kernel=1)
        self.assertGreater(np.max(np.abs(d_ab - d_ba)), 0.3)
        s2 = quadriga_lib.sos.val(f, ph, pa, pos_b=pb, decorr_ratio=2.0, use_kernel=1)
        npt.assert_array_equal(s2, quadriga_lib.sos.val(f, ph, pa, pos_b=pb, decorr_ratio=2.0, flags="directed", use_kernel=1))
        with self.assertRaisesRegex(ValueError, "unknown flag 'reciprocal'"):
            quadriga_lib.sos.val(f, ph, pa, flags="reciprocal")

    def test_kernels(self):
        val = quadriga_lib.sos.val(self.spatial_freq, self.phase, self.pos, use_kernel=0)
        npt.assert_allclose(val, self.ref, atol=1e-6, rtol=0)

        # AVX2 is a build option: the kernel either works (single precision) or the library reports it missing
        try:
            val = quadriga_lib.sos.val(self.spatial_freq, self.phase, self.pos, use_kernel=2)
        except ValueError as err:
            self.assertIn("AVX2", str(err))
        else:
            npt.assert_allclose(val, self.ref, atol=1e-6, rtol=0)

    def test_shapes(self):
        # Positions with fewer columns than spatial_freq; missing coordinates are 0
        val = quadriga_lib.sos.val(self.spatial_freq, self.phase, self.pos[:, :2], use_kernel=1)
        npt.assert_allclose(val, self.ref, atol=1e-14, rtol=0)

        # 1-D: sqrt(2) cos( pi/2 x ); a 1-D position array is one coordinate per position
        val = quadriga_lib.sos.val([[0.25]], [[0.0]], [0.0, 1.0, 2.0], use_kernel=1)
        self.assertEqual(val.shape, (3, 1))
        npt.assert_allclose(val[:, 0], np.sqrt(2.0) * np.array([1.0, 0.0, -1.0]), atol=1e-14, rtol=0)

    def test_array_layout_and_dtype(self):
        args = [self.spatial_freq, self.phase, self.pos, self.pos_b]
        ref = quadriga_lib.sos.val(*args[:3], pos_b=args[3], use_kernel=1)

        variants = [
            lambda a: np.ascontiguousarray(a),            # C order
            lambda a: np.asfortranarray(a),               # Fortran order
            lambda a: np.repeat(a, 2, axis=0)[::2, :],    # non-contiguous view
            lambda a: a.astype(np.float32),               # other dtype
            lambda a: a.tolist(),                         # plain lists
        ]
        for fn in variants:
            val = quadriga_lib.sos.val(*[fn(a) for a in args[:3]], pos_b=fn(args[3]), use_kernel=1)
            self.assertEqual(val.dtype, np.float64)
            npt.assert_allclose(val, ref, atol=1e-6, rtol=0)  # float32 input

        # Integer scalars, numpy strings and a tuple of flags
        val = quadriga_lib.sos.val(*args[:3], pos_b=args[3], decorr_ratio=1, flags=[np.str_("directed")], use_kernel=np.int32(1))
        npt.assert_array_equal(val, quadriga_lib.sos.val(*args[:3], pos_b=args[3], flags="directed", use_kernel=1))
        val = quadriga_lib.sos.val(*args[:3], pos_b=args[3], flags=("directed", "uniform"), use_kernel=1)
        npt.assert_array_equal(val, quadriga_lib.sos.val(*args[:3], pos_b=args[3], flags=["directed", "uniform"], use_kernel=1))
        val = quadriga_lib.sos.val(*args[:3], pos_b=args[3], decorr_ratio=np.int32(2), flags=[], use_kernel=1)
        npt.assert_array_equal(val, quadriga_lib.sos.val(*args[:3], pos_b=args[3], decorr_ratio=2.0, flags=[],
                                                         use_kernel=1))

    def test_inputs_not_modified(self):
        args = [self.spatial_freq, self.phase, self.pos, self.pos_b]
        copies = [a.copy() for a in args]
        quadriga_lib.sos.val(*args[:3], pos_b=args[3])
        quadriga_lib.sos.val(*args[:3], pos_b=args[3], decorr_ratio=2.0, flags=[])
        for a, c in zip(args, copies):
            npt.assert_array_equal(a, c)

    def test_errors(self):
        # Thrown by C++: std::invalid_argument -> ValueError
        with self.assertRaises(ValueError) as ctx:
            quadriga_lib.sos.val(self.spatial_freq, self.phase[:1, :], self.pos)
        self.assertIn("phase", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            quadriga_lib.sos.val(self.spatial_freq, self.phase, self.pos, pos_b=self.pos_b[:2, :])
        self.assertIn("pos_b", str(ctx.exception))

        # A decorr_ratio other than 1 needs a second device; it is directed with or without the flag
        with self.assertRaises(ValueError) as ctx:
            quadriga_lib.sos.val(self.spatial_freq, self.phase, self.pos, decorr_ratio=2.0, flags=[])
        self.assertEqual(str(ctx.exception), "Input 'decorr_ratio' other than 1 requires 'pos_b'.")

        # The flag of earlier versions is unknown
        with self.assertRaises(ValueError) as ctx:
            quadriga_lib.sos.val(self.spatial_freq, self.phase, self.pos, pos_b=self.pos_b, flags="reciprocal")
        self.assertEqual(str(ctx.exception), "Input 'flags' has the unknown flag 'reciprocal'; allowed: 'directed', 'uniform'.")

        with self.assertRaises(ValueError) as ctx:
            quadriga_lib.sos.val(self.spatial_freq, self.phase, self.pos, use_kernel=3)
        self.assertIn("use_kernel", str(ctx.exception))

        # Rejected by pybind11
        with self.assertRaises(TypeError):
            quadriga_lib.sos.val(self.spatial_freq, self.phase)
        with self.assertRaises(TypeError):
            quadriga_lib.sos.val(self.spatial_freq, self.phase, self.pos, no_such_argument=1)
        with self.assertRaises(TypeError):
            quadriga_lib.sos.val(self.spatial_freq, self.phase, self.pos, flags=True)
        with self.assertRaises(TypeError):
            quadriga_lib.sos.val(self.spatial_freq, self.phase, self.pos, use_kernel=1.0)
        for removed in ("phase_b", "acf", "dist"):  # inputs of the former two-map model
            with self.assertRaises(TypeError):
                quadriga_lib.sos.val(self.spatial_freq, self.phase, self.pos, pos_b=self.pos_b, **{removed: [0.0]})

    def test_none_for_mandatory_arrays(self):
        # None for a mandatory array is rejected by pybind11; it must not be read as one value of NaN
        args = [self.spatial_freq, self.phase, self.pos]
        quadriga_lib.sos.val(*args)
        for i in range(3):
            bad = list(args)
            bad[i] = None
            with self.assertRaises(TypeError):
                quadriga_lib.sos.val(*bad)


    def test_none_and_flag_types(self):
        # flags: None is no flag, other types than str or a list of str raise TypeError
        ref = quadriga_lib.sos.val(self.spatial_freq, self.phase, self.pos, pos_b=self.pos_b, use_kernel=1)
        val = quadriga_lib.sos.val(self.spatial_freq, self.phase, self.pos, pos_b=self.pos_b, flags=None, use_kernel=1)
        npt.assert_array_equal(val, ref)
        for bad in (2.5, 1, True):
            with self.assertRaises(TypeError) as ctx:
                quadriga_lib.sos.val(self.spatial_freq, self.phase, self.pos, pos_b=self.pos_b, flags=bad)
            self.assertIn("'flags'", str(ctx.exception))
        with self.assertRaisesRegex(ValueError, "Input 'flags' has the unknown flag 'yes'; allowed: 'directed', 'uniform'."):
            quadriga_lib.sos.val(self.spatial_freq, self.phase, self.pos, flags="yes")

    def test_sos_rotation(self):
        # sos_rotation R gives the values of spatial_freq @ R.T; GENERIC kernel, one rounding of the rotated
        # frequencies changes a value by less than sqrt(2 N) 1e-13
        rng = np.random.default_rng(11)
        f = rng.uniform(-0.3, 0.3, (16, 3))
        ph = rng.uniform(-np.pi, np.pi, (16, 2))
        pa = rng.uniform(-20.0, 20.0, (5, 3))
        pb = rng.uniform(-20.0, 20.0, (5, 3))
        R = rotation(0.7, -0.4, 1.9)
        for kw in ({}, {"pos_b": pb}, {"pos_b": pb, "flags": "directed"}, {"pos_b": pb, "decorr_ratio": 2.0}):
            val = quadriga_lib.sos.val(f, ph, pa, sos_rotation=R, use_kernel=1, **kw)
            ref = quadriga_lib.sos.val(f @ R.T, ph, pa, use_kernel=1, **kw)
            npt.assert_allclose(val, ref, atol=1e-11, rtol=0)
            plain = quadriga_lib.sos.val(f, ph, pa, use_kernel=1, **kw)
            self.assertGreater(np.max(np.abs(val - plain)), 0.1)

        # None and an empty array are no rotation
        ref = quadriga_lib.sos.val(f, ph, pa, use_kernel=1)
        npt.assert_array_equal(quadriga_lib.sos.val(f, ph, pa, sos_rotation=None, use_kernel=1), ref)
        npt.assert_array_equal(quadriga_lib.sos.val(f, ph, pa, sos_rotation=np.zeros((0, 3)), use_kernel=1), ref)

        # Errors, thrown by C++
        for bad in (np.eye(2), np.ones((3, 2)), np.full((3, 3), np.nan)):
            with self.assertRaises(ValueError) as ctx:
                quadriga_lib.sos.val(f, ph, pa, sos_rotation=bad)
            self.assertEqual(str(ctx.exception), "Input 'sos_rotation' must be a finite 3x3 matrix or empty.")
        with self.assertRaises(ValueError) as ctx:
            quadriga_lib.sos.val(f[:, :2], ph, pa[:, :2], sos_rotation=R)
        self.assertEqual(str(ctx.exception), "Input 'sos_rotation' requires 'spatial_freq' with 3 columns.")


if __name__ == "__main__":
    unittest.main()
