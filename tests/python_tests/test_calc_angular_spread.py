# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.

# Python interface test for quadriga_lib.channel.calc_angular_spread.

import sys
import os
import unittest
import numpy as np
import numpy.testing as npt

current_dir = os.path.dirname(os.path.abspath(__file__))
package_path = os.path.join(current_dir, '../../lib')
if package_path not in sys.path:
    sys.path.append(package_path)

import quadriga_lib


def _pad(x, n):
    """Stacked form of a list of per-snapshot arrays: zero-padded on the path axis, snapshots on a new last axis"""
    out = np.zeros(x[0].shape[:-1] + (n, len(x)))
    for s, v in enumerate(x):
        out[..., :v.shape[-1], s] = v
    return out


class test_case(unittest.TestCase):

    def test_single_path_zero_spread(self):
        az = [np.array([0.5])]
        el = [np.array([0.3])]
        powers = [np.array([1.0])]

        a_s, e_s, orient, phi, theta = quadriga_lib.channel.calc_angular_spread(az, el, powers,
                                                                                flags=["rotate", "bank"])

        self.assertEqual(a_s.shape, (1,))
        npt.assert_allclose(a_s[0], 0.0, atol=1e-10, rtol=0)
        npt.assert_allclose(e_s[0], 0.0, atol=1e-10, rtol=0)
        npt.assert_allclose(orient[2, 0], 0.5, atol=1e-10, rtol=0)
        npt.assert_allclose(orient[1, 0], -0.3, atol=1e-10, rtol=0)  # tilt = -elevation (a positive tilt points down)

    def test_symmetric_azimuth_paths(self):
        az = [np.array([0.1, -0.1])]
        el = [np.array([0.0, 0.0])]
        powers = [np.array([1.0, 1.0])]

        a_s, e_s, orient, phi, theta = quadriga_lib.channel.calc_angular_spread(az, el, powers,
                                                                                flags=["rotate", "bank"])

        npt.assert_allclose(a_s[0], 0.1, atol=1e-6, rtol=0)
        npt.assert_allclose(e_s[0], 0.0, atol=1e-6, rtol=0)
        npt.assert_allclose(orient[2, 0], 0.0, atol=1e-6, rtol=0)

    def test_symmetric_elevation_paths(self):
        az = [np.array([0.0, 0.0])]
        el = [np.array([0.2, -0.2])]
        powers = [np.array([1.0, 1.0])]

        a_s, e_s, orient, phi, theta = quadriga_lib.channel.calc_angular_spread(az, el, powers,
                                                                                flags=["rotate", "bank"])

        self.assertGreaterEqual(a_s[0] + 1e-6, e_s[0])
        total = np.sqrt(a_s[0]**2 + e_s[0]**2)
        npt.assert_allclose(total, 0.2, atol=1e-4, rtol=0)

    def test_pole_paths(self):
        az = [np.array([0.0, np.pi / 2, np.pi, -np.pi / 2])]
        el = [np.array([1.4, 1.4, 1.4, 1.4])]
        powers = [np.array([1.0, 1.0, 1.0, 1.0])]

        a_s, e_s, orient, phi, theta = quadriga_lib.channel.calc_angular_spread(az, el, powers,
                                                                                flags=["rotate", "bank"])

        self.assertLess(a_s[0], 0.5)
        self.assertLess(e_s[0], 0.5)

    def test_variable_path_counts(self):
        az = [np.array([0.1, -0.1]),
              np.array([0.2, -0.2, 0.0]),
              np.array([1.0, -1.0, 0.5, -0.5, 0.0])]
        el = [np.array([0.0, 0.0]),
              np.array([0.0, 0.0, 0.0]),
              np.array([0.0, 0.0, 0.0, 0.0, 0.0])]
        powers = [np.array([1.0, 1.0]),
                  np.array([1.0, 1.0, 1.0]),
                  np.array([1.0, 1.0, 1.0, 1.0, 1.0])]

        a_s, e_s, orient, phi, theta = quadriga_lib.channel.calc_angular_spread(az, el, powers,
                                                                                flags=["rotate", "bank"])

        self.assertEqual(a_s.shape, (3,))
        self.assertEqual(len(phi), 3)
        self.assertEqual(phi[0].shape, (2,))
        self.assertEqual(phi[1].shape, (3,))
        self.assertEqual(phi[2].shape, (5,))
        self.assertLess(a_s[0], a_s[1])
        self.assertLess(a_s[1], a_s[2])

    def test_no_bank_angle(self):
        az = [np.array([0.0, 0.0])]
        el = [np.array([0.2, -0.2])]
        powers = [np.array([1.0, 1.0])]

        a_bank, e_bank, o_bank, _, _ = quadriga_lib.channel.calc_angular_spread(
            az, el, powers, flags=["rotate", "bank"])
        a_nobank, e_nobank, o_nobank, _, _ = quadriga_lib.channel.calc_angular_spread(
            az, el, powers, flags="rotate")

        npt.assert_allclose(o_nobank[0, 0], 0.0, atol=1e-10, rtol=0)
        self.assertGreaterEqual(a_bank[0] + 1e-6, a_nobank[0])

    def test_without_wrapping(self):
        az = [np.array([0.1, -0.1, 0.05])]
        el = [np.array([0.2, -0.2, 0.0])]
        powers = [np.array([1.0, 1.0, 1.0])]

        a_s, e_s, orient, phi, theta = quadriga_lib.channel.calc_angular_spread(az, el, powers)

        # Orientation should be zero
        npt.assert_allclose(orient[:, 0], [0.0, 0.0, 0.0], atol=1e-10, rtol=0)
        # phi/theta should equal input
        npt.assert_allclose(np.asarray(phi[0]), az[0], atol=1e-14, rtol=0)
        npt.assert_allclose(np.asarray(theta[0]), el[0], atol=1e-14, rtol=0)

    def test_quantization(self):
        az = [np.array([0.0, 0.01])]
        el = [np.array([0.0, 0.0])]
        powers = [np.array([1.0, 1.0])]

        a_raw, _, _, _, _ = quadriga_lib.channel.calc_angular_spread(az, el, powers, flags=["rotate", "bank"],
                                                                     quantize_deg=0.0)
        a_quant, _, _, _, _ = quadriga_lib.channel.calc_angular_spread(az, el, powers, flags=["rotate", "bank"],
                                                                       quantize_deg=3.0)

        self.assertLessEqual(a_quant[0], a_raw[0] + 1e-8)

    def test_wrap_around_pi(self):
        az = [np.array([3.0, -3.0])]
        el = [np.array([0.0, 0.0])]
        powers = [np.array([1.0, 1.0])]

        a_s, e_s, orient, _, _ = quadriga_lib.channel.calc_angular_spread(az, el, powers,
                                                                          flags=["rotate", "bank"])

        gap = 2.0 * (np.pi - 3.0)
        self.assertLess(a_s[0], gap)
        self.assertGreater(a_s[0], 0.0)

    def test_output_shapes(self):
        az = [np.array([0.3, -0.2, 0.1, -0.4, 0.0])]
        el = [np.array([0.1, -0.1, 0.05, -0.05, 0.0])]
        powers = [np.array([1.0, 1.0, 1.0, 1.0, 1.0])]

        a_s, e_s, orient, phi, theta = quadriga_lib.channel.calc_angular_spread(az, el, powers,
                                                                                flags=["rotate", "bank"])

        self.assertEqual(a_s.shape, (1,))
        self.assertEqual(e_s.shape, (1,))
        self.assertEqual(orient.shape, (3, 1))
        self.assertEqual(len(phi), 1)
        self.assertEqual(phi[0].shape, (5,))
        self.assertEqual(len(theta), 1)
        self.assertEqual(theta[0].shape, (5,))

    def test_rotated_angles_valid_range(self):
        az = [np.array([0.3, -0.2, 0.1, -0.4, 0.0])]
        el = [np.array([0.1, -0.1, 0.05, -0.05, 0.0])]
        powers = [np.array([1.0, 1.0, 1.0, 1.0, 1.0])]

        _, _, _, phi, theta = quadriga_lib.channel.calc_angular_spread(az, el, powers,
                                                                       flags=["rotate", "bank"])

        phi_arr = np.asarray(phi[0])
        theta_arr = np.asarray(theta[0])
        self.assertTrue(np.all(phi_arr >= -np.pi - 0.01))
        self.assertTrue(np.all(phi_arr <= np.pi + 0.01))
        self.assertTrue(np.all(theta_arr >= -np.pi / 2 - 0.01))
        self.assertTrue(np.all(theta_arr <= np.pi / 2 + 0.01))

    def test_quantize_bound(self):
        az = [np.array([0.1, 0.2])]
        el = [np.array([0.0, 0.05])]
        powers = [np.array([1.0, 1.0])]
        for q in [1e-8, -1.0, np.nan, np.inf]:
            with self.assertRaises(ValueError):
                quadriga_lib.channel.calc_angular_spread(az, el, powers, flags=["rotate", "bank"],
                                                         quantize_deg=q)
        a_s, _, _, _, _ = quadriga_lib.channel.calc_angular_spread(az, el, powers, flags=["rotate", "bank"],
                                                                   quantize_deg=1e-3)
        self.assertTrue(np.isfinite(a_s[0]))


    def test_none_and_flag_types(self):
        # flags: None selects the default (none), other types than str or a list of str raise TypeError
        az, el, pw = [np.array([0.1, 2.9, -3.0])], [np.array([0.1, -0.2, 0.3])], [np.array([1, 0.8, 0.5])]
        ref = quadriga_lib.channel.calc_angular_spread(az, el, pw, flags=[])
        # "bank" acts only with "rotate"
        for flags in (None, "bank"):
            out = quadriga_lib.channel.calc_angular_spread(az, el, pw, flags=flags)
            for a, b in zip(out[:3], ref[:3]):
                npt.assert_array_equal(a, b)
        for bad in (2.5, True):
            with self.assertRaises(TypeError) as ctx:
                quadriga_lib.channel.calc_angular_spread(az, el, pw, flags=bad)
            self.assertIn("'flags'", str(ctx.exception))

    def test_definition(self):
        # Equal paths at 0 and +/-170 deg tell the three definitions apart
        az, el, pw = [np.radians([0.0, 170.0, -170.0])], [np.zeros(3)], [np.ones(3)]
        expected = {
            "rms": np.radians(np.sqrt((180.0**2 + 2 * 10.0**2) / 3)),
            "25.996": np.radians(np.sqrt((70.0**2 + 50.0**2 + 120.0**2) / 3)),
            "38.901": np.sqrt(-2.0 * np.log((2.0 * np.cos(np.radians(10.0)) - 1.0) / 3)),
        }
        for definition, spread in expected.items():
            a_s, e_s, _, _, _ = quadriga_lib.channel.calc_angular_spread(az, el, pw, definition=definition)
            npt.assert_allclose(a_s, [spread], atol=1e-10, rtol=0)
            npt.assert_allclose(e_s, [0.0], atol=1e-7, rtol=0)  # A-1 rounding floor of about 1e-8 rad
        a_s, _, _, _, _ = quadriga_lib.channel.calc_angular_spread(az, el, pw)
        npt.assert_allclose(a_s, [expected["rms"]], atol=1e-10, rtol=0)

        a_s, _, _, _, _ = quadriga_lib.channel.calc_angular_spread(az, el, pw, definition="")  # Empty: the default
        npt.assert_allclose(a_s, [expected["rms"]], atol=1e-10, rtol=0)

        for definition in ["circular", "RMS"]:
            with self.assertRaises(ValueError) as ctx:
                quadriga_lib.channel.calc_angular_spread(az, el, pw, definition=definition)
            self.assertIn("'definition'", str(ctx.exception))


    def test_stacked_input(self):
        # (n_path, n_snap) arrays of a stacked channel, zero-padded paths, give the spreads of the list form
        rng = np.random.default_rng(13)
        n_p = (2, 5, 3)
        az = [rng.uniform(-np.pi, np.pi, n) for n in n_p]
        el = [rng.uniform(-1, 1, n) for n in n_p]
        pw = [rng.uniform(0.1, 1, n) for n in n_p]
        for flags in (None, ["rotate", "bank"]):
            ref = quadriga_lib.channel.calc_angular_spread(az, el, pw, flags=flags)
            out = quadriga_lib.channel.calc_angular_spread(_pad(az, 5), _pad(el, 5), _pad(pw, 5), flags=flags)
            for k in range(3):
                npt.assert_allclose(out[k], ref[k], rtol=0, atol=1e-10)
            self.assertEqual(len(out[3]), 3)  # rotated angles: list of n_snap arrays (n_path,)

class test_defaults(unittest.TestCase):

    # Defaults: no flags, i.e. no rotation and no bank angle (the C++ defaults; same values in C++ and MATLAB)
    def test(self):
        az, el, pw = [np.array([0.1, 2.9, -3.0])], [np.array([0.1, -0.2, 0.3])], [np.array([1, 0.8, 0.5])]
        r = quadriga_lib.channel.calc_angular_spread(az, el, pw)
        r0 = quadriga_lib.channel.calc_angular_spread(az, el, pw, flags=[])
        npt.assert_array_equal(np.ravel(r[0]), np.ravel(r0[0]))
        npt.assert_array_equal(np.ravel(r[1]), np.ravel(r0[1]))
        npt.assert_allclose([np.ravel(r[0])[0], np.ravel(r[1])[0]], [1.627282, 0.190512], atol=1e-6)


if __name__ == '__main__':
    unittest.main()
