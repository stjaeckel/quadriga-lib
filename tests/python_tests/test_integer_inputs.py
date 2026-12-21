# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.

# Python interface test for the integer array inputs of all wrappers (indices, counts, labels).
# Scope: values of another dtype are checked, not wrapped or truncated; the shared input helper is exercised through
# a few wrappers with uint64 and uint32 inputs.

import sys
import os
import tempfile
import unittest
from decimal import Decimal
from fractions import Fraction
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
        ant = quadriga_lib.arrayant.generate_antenna("omni")
        self.ant = quadriga_lib.arrayant.copy_element(ant, 0, [1, 2])
        self.tri = np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]])

    def test_integer_values_of_any_dtype(self):
        ref = quadriga_lib.arrayant.copy_element(self.ant, np.array([1], dtype=np.uint64), [0])["e_theta"]
        for i_source in ([1], 1, np.array([1], dtype=np.int32), np.array([1.0]), np.array([1.0], dtype=np.float32)):
            out = quadriga_lib.arrayant.copy_element(self.ant, i_source, [0])["e_theta"]
            npt.assert_array_equal(out, ref)
        _, mtl = quadriga_lib.RTtools.subdivide_triangles(self.tri, 1, mtl_ind=np.array([2**40], dtype=np.int64))
        npt.assert_array_equal(mtl, [2**40])

    def test_large_integers_are_exact(self):
        # Python integers above 2^53 reach a 64-bit target unchanged (no conversion through double)
        big = [2**53 + 1, 2**60 + 3, 2**62 - 1, 0]
        for source in (big, tuple(big), np.array(big, dtype=np.int64), np.array(big, dtype=np.uint64)):
            _, mtl = quadriga_lib.RTtools.subdivide_triangles(np.tile(self.tri, (4, 1)), 1, mtl_ind=source)
            npt.assert_array_equal(mtl, big)
        for source in ([0, 2**63], [2**63, 2**64 - 1], np.array([2**63, 2**64 - 1], dtype=object)):
            _, mtl = quadriga_lib.RTtools.subdivide_triangles(np.tile(self.tri, (2, 1)), 1, mtl_ind=source)
            npt.assert_array_equal(mtl.view(np.uint64), np.array(source, dtype=np.uint64))  # int64 output
        for bad, value in (([2**64], "18446744073709551615"), ([-1], "from 0"), ([2**63, 2**64 + 1], "18446744073709551615"),
                           ([np.int64(-1), 2**63], "from 0"), ([-1, 2**63], "from 0")):
            with self.assertRaises(ValueError) as ctx:
                quadriga_lib.RTtools.subdivide_triangles(self.tri, 1, mtl_ind=bad)
            self.assertIn("mtl_ind", str(ctx.exception))
            self.assertIn(value, str(ctx.exception))  # the range of the target in the message

    def test_invalid_values(self):
        # uint64 input (copy_element) and uint32 input (sub_mesh_ind of triangle_mesh_aabb)
        for bad in (np.array([-1]), np.array([1.9]), [1.9], [-1], np.array([np.nan]), np.array([np.inf]), "abc", [[0], [0, 1]]):
            with self.assertRaises(ValueError) as ctx:
                quadriga_lib.arrayant.copy_element(self.ant, bad, [0])
            self.assertIn("i_source", str(ctx.exception))
        mesh = quadriga_lib.RTtools.cube()[0]
        with self.assertRaises(ValueError) as ctx:
            quadriga_lib.RTtools.triangle_mesh_aabb(mesh, np.array([0, 2**32]))  # above the uint32 range
        self.assertIn("sub_mesh_ind", str(ctx.exception))

    def test_rejected_kinds(self):
        # Bool, complex, string, date and time values and fractional entries of lists and object arrays raise ValueError
        for bad in (np.array([1.9], dtype=object), [Decimal("1.9")], [Fraction(3, 2)], np.array([True, False]), [True],
                    [1, True], [[1, 2], [True, 0]], np.array([1 + 0j]), np.array(["1"]), ["1"],
                    np.array([1], dtype="m8[s]"), np.array(["1970-01-02"], dtype="M8[D]"), [np.timedelta64(1, "ns")],
                    (1, True), [np.complex128(1)], [np.datetime64(1, "D")], [Decimal(2**60) + Decimal("0.5")],
                    [np.zeros((2, 2)), np.zeros((2, 3))]):
            with self.subTest(i_source=bad):
                with self.assertRaises(ValueError) as ctx:
                    quadriga_lib.arrayant.copy_element(self.ant, bad, [0])
                self.assertIn("Input 'i_source' must contain integers", str(ctx.exception))

        # Matrix input; each value would be a valid (1, 3) or (2, 3) face list if it were read as integers
        vert = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        with tempfile.TemporaryDirectory() as folder:
            fn = os.path.join(folder, "t.obj")
            for bad in (np.array([[0, 1, 1.9]], dtype=object), [[0, 1, Decimal("1.9")]], [[0, 1, Fraction(3, 2)]],
                        np.array([[True, False, True]]), [[0, 1, True]], [[0, 1, 2], [True, 0, 1]],
                        np.array([[0, 1, 2 + 0j]]), np.array([["0", "1", "2"]]), [["0", "1", "2"]],
                        np.array([[0, 1, 2]], dtype="m8[s]"),
                        np.array([["1970-01-01", "1970-01-02", "1970-01-03"]], dtype="M8[D]")):
                with self.subTest(face_ind=bad):
                    with self.assertRaises(ValueError) as ctx:
                        quadriga_lib.RTtools.obj_write(fn, vert_list=vert, face_ind=bad)
                    self.assertIn("Input 'face_ind' must contain integers", str(ctx.exception))
            for good in (np.array([[0, 1, 2.0], [2, 1, 0]], dtype=object), [[0, 1, Decimal(2)], [2, 1, 0]]):
                _, face_ind_out = quadriga_lib.RTtools.obj_write(fn, vert_list=vert, face_ind=good)
                npt.assert_array_equal(face_ind_out, [[0, 1, 2], [2, 1, 0]])

    def test_whole_real_entries(self):
        # Lists and object arrays of whole real numbers are read with their value
        ref = quadriga_lib.arrayant.copy_element(self.ant, np.array([1, 2], dtype=np.uint64), [0, 1])["e_theta"]
        for i_source in (np.array([1.0, 2.0], dtype=object), [Decimal(1), Decimal(2)], [Fraction(2, 2), Fraction(4, 2)],
                         [np.float32(1), np.float16(2)], [np.int8(1), np.uint16(2)], (1, 2.0)):
            with self.subTest(i_source=i_source):
                out = quadriga_lib.arrayant.copy_element(self.ant, i_source, [0, 1])["e_theta"]
                npt.assert_array_equal(out, ref)
        for source in ([2**60 + 1], np.array([2**60 + 1], dtype=object), [Decimal(2**60 + 1)]):
            _, mtl = quadriga_lib.RTtools.subdivide_triangles(self.tri, 1, mtl_ind=source)
            npt.assert_array_equal(mtl, np.array([2**60 + 1], dtype=np.uint64))

    def test_channel_dict_n_interact(self):
        # n_interact of a channel dict, as a list per snapshot or as one array, is read as an integer input
        rng = np.random.default_rng(1)
        chan = {"rx_pos": rng.random((3, 1)), "tx_pos": rng.random((3, 1)), "center_freq": 3e9,
                "coeff": [rng.random((1, 1, 2)) + 0j], "delay": [np.zeros((1, 1, 2))], "interact_coord": [rng.random((3, 2))]}
        with tempfile.TemporaryDirectory() as folder:
            fn = os.path.join(folder, "c.obj")
            for bad in ([np.array([1.9, 1.0])], [np.array([True, True])], [[1, True]], np.array([[1.9], [1.0]])):
                with self.subTest(n_interact=bad):
                    with self.assertRaises(ValueError) as ctx:
                        quadriga_lib.channel.export_channel_obj(fn, dict(chan, n_interact=bad))
                    self.assertIn("Input 'chan.n_interact' must contain integers", str(ctx.exception))
            for good in ([np.array([1, 1])], [[1.0, 1]], np.array([[1], [1]], dtype=np.uint32)):
                quadriga_lib.channel.export_channel_obj(fn, dict(chan, n_interact=good))

    def test_integer_scalars(self):
        # Native integer scalars take Python and NumPy integers; bool and float-like values raise TypeError
        for good in (2, np.int64(2), np.uint8(2), np.array(2)):
            self.assertEqual(quadriga_lib.RTtools.subdivide_triangles(self.tri, good)[0].shape[0], 4)
        for bad in (2.9, 2.0, Decimal("2.9"), Decimal(2), Fraction(5, 2), np.float32(2.9), np.float64(2.0), True, np.True_,
                    -1, 2**64, "2"):
            with self.subTest(n_div=bad):
                with self.assertRaises(TypeError):
                    quadriga_lib.RTtools.subdivide_triangles(self.tri, bad)

if __name__ == "__main__":
    unittest.main()
