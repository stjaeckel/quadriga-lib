# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.

# Python interface test for quadriga_lib.arrayant.interpolate_pattern.
# Scope: argument and output handling, defaults, single- and multi-frequency mode, kernels, flags, error paths.
# Physics validation lives in the Catch2 suites (test_interpolate_pattern.cpp).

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


def re_im(out, at=0, n=2):
    """Output tuple with the complex outputs (array or list of arrays) from index 'at' replaced by real and imaginary parts"""
    def split(c):
        return ([x.real for x in c], [x.imag for x in c]) if isinstance(c, list) else (c.real, c.imag)
    return tuple(out[:at]) + sum((split(c) for c in out[at:at + n]), ()) + tuple(out[at + n:])


def two_element_ant():
    """Two elements with two azimuth samples (0 and pi): element 0 has e-theta in opposite phase (linear) and e-phi
    in phase, element 1 has e-theta with a 90 degree phase step. Only the mandatory keys."""
    return {
        "e_theta": np.stack([[[-2.0, 2.0]], [[1.0, 0.0]]], axis=2) + 1j * np.stack([[[-1.0, 1.0]], [[0.0, 1.0]]], axis=2),
        "e_phi": np.stack([[[3.0, 1.0]], [[0.0, 0.0]]], axis=2) + 1j * np.stack([[[6.0, 2.0]], [[0.0, 0.0]]], axis=2),
        "azimuth_grid": np.array([0.0, np.pi]),
        "elevation_grid": np.array([0.0]),
    }


class test_case(unittest.TestCase):

    def setUp(self):
        self.ant = two_element_ant()
        self.az = np.array([[0.0, 1.0, 2.0]]) * np.pi / 4
        self.el = np.array([[-0.5, 0.0, 0.5]])
        c, s = np.cos(np.arange(3) * np.pi / 8), np.sin(np.arange(3) * np.pi / 8)
        self.V_re = np.array([[-2.0, -1.0, 0.0], c])
        self.V_im = np.array([[-1.0, -0.5, 0.0], s])
        self.H_re = np.array([[3.0, 2.5, 2.0], [0.0, 0.0, 0.0]])
        self.H_im = np.array([[6.0, 5.0, 4.0], [0.0, 0.0, 0.0]])
        # Multi-frequency dict: entry 1 is twice entry 0
        a = self.ant
        self.ant_m = {k: np.stack([a[k], 2.0 * a[k]], axis=3) for k in ("e_theta", "e_phi")}
        self.ant_m.update({"azimuth_grid": a["azimuth_grid"], "elevation_grid": a["elevation_grid"],
                           "center_freq": np.array([1e9, 2e9])})

    def test_basic_call(self):
        res = re_im(quadriga_lib.arrayant.interpolate_pattern(self.ant, self.az, self.el))
        self.assertIsInstance(res, tuple)
        self.assertEqual(len(res), 4)
        for x in res:
            self.assertIsInstance(x, np.ndarray)
            self.assertEqual(x.shape, (2, 3))
            self.assertEqual(x.dtype, np.float64)
        for x, ref in zip(res, (self.V_re, self.V_im, self.H_re, self.H_im)):
            npt.assert_allclose(x, ref, atol=1e-14, rtol=0)

    def test_keyword_arguments(self):
        ori = np.array([[0.1], [0.2], [0.3]])
        pos = np.array([[1.0, 0.0], [0.0, 2.0], [0.0, 0.5]])
        pos_res = re_im(quadriga_lib.arrayant.interpolate_pattern(self.ant, self.az, self.el, i_element=[1, 0], orientation=ori,
                                                          element_pos=pos, freq_new=None, dist=True, local_angles=True,
                                                          fast_access=False, use_kernel=1))
        with self.assertRaises(TypeError):  # optional arguments are keyword-only
            quadriga_lib.arrayant.interpolate_pattern(self.ant, self.az, self.el, [1, 0])
        kw_res = re_im(quadriga_lib.arrayant.interpolate_pattern(arrayant=self.ant, azimuth=self.az, elevation=self.el, i_element=[1, 0],
                                                   orientation=ori, element_pos=pos, freq_new=None, dist=True,
                                                   local_angles=True, fast_access=False, use_kernel=1))
        self.assertEqual(len(kw_res), 8)
        for a, b in zip(pos_res, kw_res):
            npt.assert_array_equal(a, b)

    def test_element(self):
        V_re = re_im(quadriga_lib.arrayant.interpolate_pattern(self.ant, self.az, self.el))[0]
        for e in (None, [], np.zeros(0)):
            npt.assert_array_equal(re_im(quadriga_lib.arrayant.interpolate_pattern(self.ant, self.az, self.el, i_element=e))[0], V_re)
        # 0-based, permuted, repeated; integer and list input
        ref = V_re[[1, 0, 1], :]
        for e in ([1, 0, 1], np.array([1, 0, 1], dtype=np.uint32), np.array([1.0, 0.0, 1.0])):
            npt.assert_array_equal(re_im(quadriga_lib.arrayant.interpolate_pattern(self.ant, self.az, self.el, i_element=e))[0], ref)
        npt.assert_array_equal(re_im(quadriga_lib.arrayant.interpolate_pattern(self.ant, self.az, self.el, i_element=[1]))[0], V_re[[1], :])

    def test_orientation(self):
        V_re = re_im(quadriga_lib.arrayant.interpolate_pattern(self.ant, self.az, self.el))[0]
        npt.assert_array_equal(re_im(quadriga_lib.arrayant.interpolate_pattern(self.ant, self.az, self.el, orientation=None))[0], V_re)
        # Heading -pi/8 adds pi/8 to the local azimuth
        res = re_im(quadriga_lib.arrayant.interpolate_pattern(self.ant, self.az, self.el, orientation=[[0.0], [0.0], [-np.pi / 8]],
                                                local_angles=True))
        npt.assert_allclose(res[4], np.vstack([self.az, self.az]) + np.pi / 8, atol=1e-14, rtol=0)
        npt.assert_allclose(res[0][1], np.cos(np.arange(3) * np.pi / 8 + np.pi / 16), atol=1e-14, rtol=0)
        # Per output and angle
        ori = np.zeros((3, 2, 3))
        ori[2, 1, :] = -np.pi / 8
        res = re_im(quadriga_lib.arrayant.interpolate_pattern(self.ant, self.az, self.el, orientation=ori, local_angles=True))
        npt.assert_allclose(res[4], np.vstack([self.az, self.az + np.pi / 8]), atol=1e-14, rtol=0)

    def test_element_pos_and_dist(self):
        pos = np.array([[1.0, 0.0], [0.0, 2.0], [0.0, 0.0]])
        az, el = np.array([[0.0, np.pi / 2]]), np.zeros((1, 2))
        res = re_im(quadriga_lib.arrayant.interpolate_pattern(self.ant, az, el, element_pos=pos, dist=True))
        self.assertEqual(len(res), 5)
        npt.assert_allclose(res[4], [[-1.0, 0.0], [0.0, -2.0]], atol=1e-14, rtol=0)
        # Default: the positions of the arrayant, zeros if it has none
        ant_p = dict(self.ant, element_pos=pos)
        npt.assert_array_equal(re_im(quadriga_lib.arrayant.interpolate_pattern(ant_p, az, el, dist=True))[4], res[4])
        npt.assert_array_equal(re_im(quadriga_lib.arrayant.interpolate_pattern(self.ant, az, el, dist=True))[4], np.zeros((2, 2)))

    def test_local_angles(self):
        res = re_im(quadriga_lib.arrayant.interpolate_pattern(self.ant, self.az, self.el, local_angles=True))
        self.assertEqual(len(res), 7)
        npt.assert_allclose(res[4], np.vstack([self.az, self.az]), atol=1e-14, rtol=0)
        npt.assert_allclose(res[5], np.vstack([self.el, self.el]), atol=1e-14, rtol=0)
        npt.assert_allclose(res[6], np.zeros((2, 3)), atol=1e-14, rtol=0)
        res8 = re_im(quadriga_lib.arrayant.interpolate_pattern(self.ant, self.az, self.el, dist=True, local_angles=True))
        self.assertEqual(len(res8), 8)
        for k in range(4):
            npt.assert_array_equal(res8[k], res[k])
        npt.assert_array_equal(res8[5], res[4])

    def test_multi_frequency(self):
        V_re, V_im, H_re, H_im = re_im(quadriga_lib.arrayant.interpolate_pattern(self.ant, self.az, self.el))
        res = re_im(quadriga_lib.arrayant.interpolate_pattern(self.ant_m, self.az, self.el, freq_new=[1e9, 1.5e9, 2e9]))
        self.assertEqual(len(res), 4)
        self.assertEqual(res[0].shape, (2, 3, 3))
        for x, ref in zip(res, (V_re, V_im, H_re, H_im)):
            npt.assert_allclose(x, np.stack([ref, 1.5 * ref, 2.0 * ref], axis=2), atol=1e-12, rtol=0)  # In phase: linear
        # Default: the center frequencies of the entries
        res_d = re_im(quadriga_lib.arrayant.interpolate_pattern(self.ant_m, self.az, self.el))
        npt.assert_array_equal(res_d[0], res[0][:, :, [0, 2]])
        npt.assert_array_equal(re_im(quadriga_lib.arrayant.interpolate_pattern(self.ant_m, self.az, self.el, freq_new=None))[0], res_d[0])
        # A 3D pattern with target frequencies is the same at every frequency
        r3 = re_im(quadriga_lib.arrayant.interpolate_pattern(self.ant, self.az, self.el, freq_new=1e9))
        self.assertEqual(r3[0].shape, (2, 3, 1))
        npt.assert_array_equal(r3[0][:, :, 0], V_re)
        # Element indices in the multi-frequency mode
        r_e = re_im(quadriga_lib.arrayant.interpolate_pattern(self.ant_m, self.az, self.el, i_element=[1, 0, 1], freq_new=[1.5e9]))
        npt.assert_array_equal(r_e[0][:, :, 0], res[0][[1, 0, 1], :, 1])
        # Complex output
        V, H = quadriga_lib.arrayant.interpolate_pattern(self.ant_m, self.az, self.el, freq_new=[1e9, 1.5e9, 2e9])
        self.assertEqual(V.dtype, np.complex128)
        npt.assert_array_equal(V.real, res[0])
        npt.assert_array_equal(H.imag, res[3])

    def test_use_kernel(self):
        ref = re_im(quadriga_lib.arrayant.interpolate_pattern(self.ant, self.az, self.el))
        for a, b in zip(re_im(quadriga_lib.arrayant.interpolate_pattern(self.ant, self.az, self.el, use_kernel=0)), ref):
            npt.assert_array_equal(a, b)  # 0 is the default
        res = re_im(quadriga_lib.arrayant.interpolate_pattern(self.ant, self.az, self.el, use_kernel=1))
        for a, b in zip(res, ref):
            npt.assert_allclose(a, b, atol=1e-5, rtol=0)  # GENERIC: within single precision, values up to 6
        try:
            res = re_im(quadriga_lib.arrayant.interpolate_pattern(self.ant, self.az, self.el, use_kernel=2))
            for a, b in zip(res, ref):
                npt.assert_allclose(a, b, atol=1e-5, rtol=0)  # Single precision, values up to 6
        except ValueError as e:
            self.assertIn("'use_kernel' cannot be 2", str(e))
        with self.assertRaises(ValueError) as ctx:
            quadriga_lib.arrayant.interpolate_pattern(self.ant, self.az, self.el, use_kernel=3)
        self.assertIn("'use_kernel' must be 0, 1 or 2", str(ctx.exception))

    def test_flags(self):
        ref = quadriga_lib.arrayant.interpolate_pattern(self.ant, self.az, self.el)
        res = quadriga_lib.arrayant.interpolate_pattern(self.ant, self.az, self.el, dist=None, local_angles=None,
                                                fast_access=None)
        self.assertEqual(len(res), 2)
        self.assertEqual(res[0].dtype, np.complex128)
        for a, b in zip(res, ref):
            npt.assert_array_equal(a, b)
        self.assertEqual(len(quadriga_lib.arrayant.interpolate_pattern(self.ant, self.az, self.el, dist=np.bool_(True))), 3)
        for flag in ("dist", "local_angles", "fast_access"):
            for bad in (1, 2.5, "yes"):
                with self.assertRaises(TypeError) as ctx:
                    quadriga_lib.arrayant.interpolate_pattern(self.ant, self.az, self.el, **{flag: bad})
                self.assertIn("'%s'" % flag, str(ctx.exception))

    def test_memory_layout_and_dtype(self):
        ant = quadriga_lib.arrayant.generate_antenna("3gpp", 10.0, panel=[2, 2], pol=2)
        n_out = ant["e_theta"].shape[2]
        rng = np.random.default_rng(0)
        az = rng.uniform(-3.0, 3.0, (n_out, 20)).astype(np.float32).astype(np.float64)
        el = rng.uniform(-1.5, 1.5, (n_out, 20)).astype(np.float32).astype(np.float64)
        ref = re_im(quadriga_lib.arrayant.interpolate_pattern(ant, np.asfortranarray(az), np.asfortranarray(el), dist=True,
                                                fast_access=True))
        big_az, big_el = np.zeros((n_out, 40)), np.zeros((n_out, 40))
        big_az[:, ::2], big_el[:, ::2] = az, el
        variants = {"C-order": (np.ascontiguousarray(az), np.ascontiguousarray(el)),
                    "float32": (az.astype(np.float32), el.astype(np.float32)),
                    "sliced": (big_az[:, ::2], big_el[:, ::2]),
                    "list": (az.tolist(), el.tolist())}
        ant_c = {k: (np.ascontiguousarray(v) if isinstance(v, np.ndarray) else v) for k, v in ant.items()}
        for name, (a, e) in variants.items():
            for pattern in (ant, ant_c):
                res = re_im(quadriga_lib.arrayant.interpolate_pattern(pattern, a, e, dist=True))
                for k in range(5):
                    npt.assert_array_equal(res[k], ref[k], err_msg=name)
        # fast_access requires Fortran-ordered float64 pattern arrays
        with self.assertRaises(ValueError):
            quadriga_lib.arrayant.interpolate_pattern(ant_c, az, el, fast_access=True)

    def test_inputs_not_modified(self):
        ant_copy = {k: np.copy(v) for k, v in self.ant.items()}
        element = np.array([1, 0, 1], dtype=np.uint64)
        ori = np.array([[0.1], [0.2], [0.3]])
        pos = np.array([[1.0, 0.0, 1.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.0]])
        inputs = (np.asfortranarray(self.az), np.asfortranarray(self.el), element, ori, pos)
        copies = [np.copy(x) for x in inputs]
        quadriga_lib.arrayant.interpolate_pattern(self.ant, *inputs[:2], i_element=element, orientation=ori, element_pos=pos,
                                          dist=True,
                                          local_angles=True)
        for x, y in zip(inputs, copies):
            npt.assert_array_equal(x, y)
        for k in self.ant:
            npt.assert_array_equal(self.ant[k], ant_copy[k])

    def test_empty_and_nonfinite_angles(self):
        res = re_im(quadriga_lib.arrayant.interpolate_pattern(self.ant, np.zeros((1, 0)), np.zeros((1, 0)), dist=True))
        for x in res:
            self.assertEqual(x.shape, (2, 0))
        res = re_im(quadriga_lib.arrayant.interpolate_pattern(self.ant_m, np.zeros((2, 0)), np.zeros((2, 0))))
        self.assertEqual(res[0].shape, (2, 0, 2))
        with self.assertRaises(ValueError) as ctx:
            quadriga_lib.arrayant.interpolate_pattern(self.ant, np.array([]), np.array([]))
        self.assertIn("'azimuth' must have 1 or n_out rows", str(ctx.exception))
        res = re_im(quadriga_lib.arrayant.interpolate_pattern(self.ant, [[0.1, np.nan]], [[0.0, 0.0]]))
        self.assertTrue(np.all(np.isnan(res[0][:, 1])))
        self.assertTrue(np.all(np.isfinite(res[0][:, 0])))

    def test_errors(self):
        # From C++
        with self.assertRaises(ValueError) as ctx:
            quadriga_lib.arrayant.interpolate_pattern(self.ant, self.az, self.el[:, :2])
        self.assertIn("'elevation' must have the same size as 'azimuth'", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:
            quadriga_lib.arrayant.interpolate_pattern(self.ant, self.az, self.el, i_element=[2])
        self.assertIn("'i_element' contains an index that is out of range", str(ctx.exception))
        bad = dict(self.ant, azimuth_grid=np.array([0.0, np.nan]))
        with self.assertRaises(ValueError) as ctx:
            quadriga_lib.arrayant.interpolate_pattern(bad, self.az, self.el)
        self.assertIn("'azimuth_grid' must be between -pi and pi", str(ctx.exception))
        for bad in (np.inf, 0.0, -1e9):
            with self.assertRaises(ValueError) as ctx:
                quadriga_lib.arrayant.interpolate_pattern(self.ant_m, self.az, self.el, freq_new=[1e9, bad])
            self.assertIn("'freq_new' must be positive and finite", str(ctx.exception))
        # From the wrapper
        for flag in ("dist", "local_angles"):
            with self.assertRaises(ValueError) as ctx:
                quadriga_lib.arrayant.interpolate_pattern(self.ant_m, self.az, self.el, **{flag: True})
            self.assertIn("not available in the multi-frequency mode", str(ctx.exception))
        # From pybind11
        with self.assertRaises(TypeError):
            quadriga_lib.arrayant.interpolate_pattern(self.ant, self.az)
        with self.assertRaises(TypeError):
            quadriga_lib.arrayant.interpolate_pattern(self.ant, None, self.el)
        with self.assertRaises(TypeError):
            quadriga_lib.arrayant.interpolate_pattern(None, self.az, self.el)
        with self.assertRaises(TypeError):
            quadriga_lib.arrayant.interpolate_pattern(self.ant, self.az, self.el, freq=[1e9])

    def test_unknown_keys(self):
        f, az, el = quadriga_lib.arrayant.interpolate_pattern, self.az, self.el
        ant = dict(self.ant, element_pos=np.array([[0.1, -0.2], [0.0, 0.0], [0.0, 0.0]]))
        dist = f(ant, az, el, dist=True)[2]
        self.assertGreater(np.abs(dist).max(), 0.05)
        # An unknown key is an error that names the key and the input, also for a misspelled mandatory key
        typo = {("element_position" if k == "element_pos" else k): v for k, v in ant.items()}
        theta = {("e_thta" if k == "e_theta" else k): v for k, v in ant.items()}
        for bad, key in ((typo, "element_position"), (theta, "e_thta"), (dict(ant, port_weights_re=np.eye(2)), "port_weights_re"),
                         (dict(self.ant_m, foo=1), "foo"), (dict(ant, Strict=False), "Strict")):
            with self.assertRaises(ValueError) as ctx:
                f(bad, az, el)
            self.assertIn("Unknown key '%s' in 'arrayant'." % key, str(ctx.exception))
        with self.assertRaisesRegex(ValueError, "Unknown key 'foo' in 'arrayant2'."):
            quadriga_lib.arrayant.join_arrays(ant, dict(ant, foo=1))
        # The key 'strict' decides, the argument 'strict' wins over it; the known keys are still read
        note = dict(ant, note="x")
        for a, kwargs in ((dict(note, strict=False), {}), (dict(note, strict=np.bool_(False)), {"strict": None}),
                          (note, {"strict": False}), (dict(note, strict=True), {"strict": False}),
                          (dict(ant, strict=True), {}), (dict(ant, strict=None), {"strict": True})):
            npt.assert_allclose(f(a, az, el, dist=True, **kwargs)[2], dist, atol=1e-14)
        for a, kwargs in ((dict(note, strict=None), {}), (dict(note, strict=True), {}), (dict(note, strict=False), {"strict": True})):
            with self.assertRaisesRegex(ValueError, "Unknown key 'note' in 'arrayant'."):
                f(a, az, el, **kwargs)
        with self.assertRaises(KeyError):  # mandatory keys stay mandatory
            f(theta, az, el, strict=False)
        # Outputs hold neither the extra keys nor 'strict'
        out = quadriga_lib.arrayant.copy_element(dict(note, strict=False), 0, 1)
        self.assertEqual(set(out), {"e_theta", "e_phi", "azimuth_grid", "elevation_grid", "element_pos", "port_weights",
                                    "center_freq", "name"})
        with self.assertRaisesRegex(TypeError, "Input 'arrayant.strict' must be a bool or None."):
            f(dict(ant, strict="no"), az, el)
        npt.assert_allclose(f(dict(ant, strict="no"), az, el, dist=True, strict=False)[2], dist, atol=1e-14)  # key not read
        with self.assertRaisesRegex(TypeError, "Input 'strict' must be a bool or None."):
            f(ant, az, el, strict=0)


if __name__ == "__main__":
    unittest.main()
