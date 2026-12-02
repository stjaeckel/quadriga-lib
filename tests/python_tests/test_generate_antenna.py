# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.

# Python interface test for quadriga_lib.arrayant.generate_antenna.
# Scope: each argument once on one type, omitted and None arguments, output dict, layouts and dtypes of 'pattern',
# error paths; generate_irs. Physics validation lives in the Catch2 suite (test_generate_antenna.cpp).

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

OPTIONAL = ("center_freq", "element", "panel", "spacing", "pol", "ports", "steer", "device_size",
            "locations", "pattern", "apply_weights")


class test_case(unittest.TestCase):

    def test_basic_call(self):
        ant = quadriga_lib.arrayant.generate_antenna("omni", 30)
        self.assertIsInstance(ant, dict)
        self.assertEqual(ant["e_theta"].shape, (7, 13, 1))
        self.assertEqual(ant["e_theta"].dtype, np.complex128)
        self.assertTrue(ant["e_theta"].flags.f_contiguous)
        npt.assert_array_equal(ant["e_theta"].real, np.ones((7, 13, 1)))
        npt.assert_array_equal(ant["e_phi"].real, np.zeros((7, 13, 1)))
        npt.assert_allclose(ant["azimuth_grid"], np.linspace(-np.pi, np.pi, 13), atol=1e-14, rtol=0)
        npt.assert_allclose(ant["elevation_grid"], np.linspace(-np.pi / 2, np.pi / 2, 7), atol=1e-14, rtol=0)
        npt.assert_array_equal(ant["element_pos"], np.zeros((3, 1)))
        npt.assert_array_equal(ant["port_weights"], [[1.0 + 0.0j]])
        self.assertEqual(ant["center_freq"], 299792458.0)
        self.assertEqual(ant["name"], "iso")  # "omni" is an alias of "iso"
        iso = quadriga_lib.arrayant.generate_antenna("iso", 30)
        for key in ant:
            npt.assert_array_equal(ant[key], iso[key])
        ref = quadriga_lib.arrayant.generate_antenna(type="omni", res=30)  # by keyword
        for key in ant:
            npt.assert_array_equal(ant[key], ref[key])

    def test_omitted_and_none(self):
        ref = quadriga_lib.arrayant.generate_antenna("omni")
        self.assertEqual(ref["e_theta"].shape, (19, 37, 1))  # res default 10 for omni
        for res in (np.nan, 0.0, -1.0):
            npt.assert_array_equal(quadriga_lib.arrayant.generate_antenna("omni", res)["e_theta"].real, ref["e_theta"].real)
        for name in OPTIONAL[1:]:
            out = quadriga_lib.arrayant.generate_antenna("omni", **{name: None})
            for key in ref:
                npt.assert_array_equal(out[key], ref[key])
        out = quadriga_lib.arrayant.generate_antenna("omni", pattern={})  # an empty dict is no pattern
        npt.assert_array_equal(out["e_theta"].real, ref["e_theta"].real)

    def test_arguments(self):
        f = quadriga_lib.arrayant.generate_antenna
        a = f("xpol", 30, center_freq=3e9)
        self.assertEqual(a["e_theta"].shape, (7, 13, 2))
        self.assertEqual(a["center_freq"], 3e9)
        self.assertEqual(f("omni", 30, center_freq=float("nan"))["center_freq"], 299792458.0)  # NaN: default

        a = f("3gpp", 30, panel=[2, 3])
        self.assertEqual(a["e_theta"].shape[2], 6)
        npt.assert_allclose(a["element_pos"][:, :2], [[0, 0], [-0.5, -0.5], [-0.25, 0.25]], atol=1e-12, rtol=0)
        npt.assert_array_equal(f("3gpp", 30, panel=2)["element_pos"], f("3gpp", 30, panel=[2])["element_pos"])

        a = f("ula", 30, panel=[1, 2], spacing=0.7)
        npt.assert_allclose(a["element_pos"], [[0, 0], [-0.35, 0.35], [0, 0]], atol=1e-12, rtol=0)

        self.assertEqual(f("3gpp", 30, panel=4, ports=1)["port_weights"].shape, (4, 1))

        a = f("3gpp", 30, pol=[2, 2])  # Model-2, zeta = 90 deg
        self.assertEqual(a["e_theta"].shape[2], 2)
        npt.assert_allclose(a["e_theta"].real[:, :, 1], 0.0, atol=1e-12, rtol=0)

        # steer: eq. 7.3-1 with d_V = 0.5; a 1D input is one row [tilt, pan], as the 2D (1, 2) input
        for steer in ([30.0, 0.0], np.array([[30.0, 0.0]])):
            a = f("3gpp", 30, panel=2, ports=1, steer=steer)
            npt.assert_allclose(a["port_weights"], [[0.5 - 0.5j], [0.5 + 0.5j]], atol=1e-12, rtol=0)
        a = f("3gpp", 30, panel=[1, 2], ports=[1, 1], steer=[0.0, 30.0])  # pan: d_H = 0.5, the beam towards +y
        npt.assert_allclose(a["port_weights"], [[0.5 + 0.5j], [0.5 - 0.5j]], atol=1e-12, rtol=0)
        a = f("3gpp", 30, panel=[2, 1, 2], ports=1, steer=[[[30.0, -30.0]]])  # (1, 1, 2): one slice per panel, pan 0
        self.assertEqual(a["port_weights"].shape, (4, 2))
        npt.assert_allclose(a["port_weights"].imag[:2, 0], [-0.5, 0.5], atol=1e-12, rtol=0)
        npt.assert_allclose(a["port_weights"].imag[2:, 1], [0.5, -0.5], atol=1e-12, rtol=0)

        # Two beams (rows) for both panels; with a slice per panel, NaN disables a beam of one panel; gain in column 3
        two = np.array([[30.0, 0.0, 0.0], [-30.0, 0.0, -20.0]])
        a = f("3gpp", 30, panel=[2, 1, 2], ports=1, steer=two)
        self.assertEqual(a["port_weights"].shape, (4, 4))
        npt.assert_allclose(a["port_weights"][:2, 1], [0.05 + 0.05j, 0.05 - 0.05j], atol=1e-12, rtol=0)
        npt.assert_allclose(a["port_weights"][2:, 2:], a["port_weights"][:2, :2], atol=1e-12, rtol=0)
        own = np.stack([two, two], axis=2)
        own[0, 1, 1] = np.nan
        for order in "CF":
            steer = np.array(own, order=order)
            a = f("3gpp", 30, panel=[2, 1, 2], ports=1, steer=steer)
            self.assertEqual(a["port_weights"].shape, (4, 4))
            npt.assert_array_equal(a["port_weights"][:, 2], 0.0)
            npt.assert_allclose(a["port_weights"][2:, 3], [0.05 + 0.05j, 0.05 - 0.05j], atol=1e-12, rtol=0)
            self.assertEqual(f("3gpp", 30, panel=[2, 1, 2], ports=1, steer=steer, apply_weights=True)["e_theta"].shape[2], 3)

        a = f("custom", 30, element=[60.0, 90.0, 10.0])  # floor 10 dB below the peak
        p = a["e_theta"].real ** 2
        npt.assert_allclose(p.min() / p.max(), 0.1, atol=1e-12, rtol=0)
        self.assertGreater(np.abs(a["e_theta"].real - f("custom", 30, element=60.0)["e_theta"].real).max(), 0.01)

        pat = f("custom", 30, element=[60.0, 40.0])
        a = f("3gpp", panel=2, pattern=pat)
        self.assertEqual(a["e_theta"].shape, (7, 13, 2))
        npt.assert_allclose(a["e_theta"].real[:, :, 1], pat["e_theta"].real[:, :, 0], atol=1e-12, rtol=0)

        a = f("3gpp", 30, panel=2, ports=1, apply_weights=np.bool_(True))
        self.assertEqual(a["e_theta"].shape, (7, 13, 1))
        npt.assert_allclose(a["element_pos"], np.zeros((3, 1)), atol=1e-12, rtol=0)

    def test_generate_irs(self):
        f = quadriga_lib.arrayant.generate_irs
        a = f(center_freq=3e9, panel=[2, 2], steer_tx=[0, 0], steer_rx=[0, 0], gain=-20)
        self.assertEqual(a["e_theta"].shape, (37, 73, 4))  # res = 5
        self.assertEqual(a["name"], "irs")
        npt.assert_allclose(a["port_weights"], np.full((4, 1), 0.1), atol=1e-12, rtol=0)

        # Pan 30 degree, d_H = 0.5: phase step -pi/2 toward +y; a 1D direction is one row; the Tx row serves both entries
        rx = np.array([[0.0, 0.0], [0.0, 30.0]])
        for order in "CF":
            a = f(res=30, panel=[1, 2], steer_tx=[0.0, 30.0], steer_rx=np.array(rx, order=order))
            s = np.sqrt(0.5)
            npt.assert_allclose(a["port_weights"], [[s + s * 1j, 1j], [s - s * 1j, -1j]], atol=1e-12, rtol=0)

        # Positions far away equal directions, also mixed, for a moved and turned IRS; a 1D position is one column
        ip, io, pan = np.array([1.0, 2.0, 3.0]), np.array([0.0, 0.0, 0.5]), np.deg2rad(30.0)
        pos = lambda p: ip + 1e8 * np.array([np.cos(p + 0.5), np.sin(p + 0.5), 0.0])
        scene = dict(res=30, panel=[1, 2], irs_pos=ip, irs_orientation=io)
        b = f(tx_pos=pos(pan), rx_pos=np.stack([pos(0.0), pos(pan)], axis=1), **scene)
        npt.assert_allclose(b["port_weights"], a["port_weights"], atol=1e-6, rtol=0)
        b = f(tx_pos=pos(pan).tolist(), steer_rx=rx.tolist(), **scene)
        npt.assert_allclose(b["port_weights"], a["port_weights"], atol=1e-6, rtol=0)
        self.assertEqual(f(res=30, element=[60, 60], spacing=[0.4], pol=[3, 2], steer_tx=[0], steer_rx=[0])["port_weights"].shape, (2, 1))

        with self.assertRaises(ValueError) as ctx:
            f(steer_tx=[0, 0])
        self.assertIn("Exactly one of the inputs 'rx_pos' and 'steer_rx' must be given.", str(ctx.exception))
        with self.assertRaises(TypeError):
            f(5.0, steer_tx=[0, 0], steer_rx=[0, 0])  # Keyword-only

    def test_pattern_layout_and_dtype(self):
        f = quadriga_lib.arrayant.generate_antenna
        pat = f("custom", 30, element=[60.0, 40.0])
        ref = f("3gpp", panel=2, pattern=pat)
        variants = [{k: (v.astype(np.complex64) if isinstance(v, np.ndarray) and k.startswith("e_") else v) for k, v in pat.items()},
                    {k: (np.ascontiguousarray(v) if isinstance(v, np.ndarray) else v) for k, v in pat.items()},
                    {k: pat[k] for k in ("e_theta", "e_phi", "azimuth_grid", "elevation_grid")}]
        for p in variants:
            out = f("3gpp", panel=2, pattern=p)
            npt.assert_allclose(out["e_theta"].real, ref["e_theta"].real, atol=1e-6, rtol=0)
            npt.assert_allclose(out["element_pos"], ref["element_pos"], atol=1e-12, rtol=0)

    def test_complex_fields(self):
        # Field patterns and port weights are complex arrays; the split keys are gone
        ant = quadriga_lib.arrayant.generate_antenna("3gpp", 30, panel=2, ports=1, steer=[30.0, 0.0])
        for key in ("e_theta", "e_phi", "port_weights"):
            self.assertEqual(ant[key].dtype, np.complex128)
        for key in ("e_theta_re", "e_theta_im", "e_phi_re", "e_phi_im", "port_weights_re", "port_weights_im"):
            self.assertNotIn(key, ant)
        npt.assert_allclose(ant["port_weights"], [[0.5 - 0.5j], [0.5 + 0.5j]], atol=1e-12, rtol=0)
        # Real and single-precision input is read as complex with imaginary part 0 (or converted)
        ref = quadriga_lib.arrayant.calc_directivity(ant)
        for conv in (np.real, lambda x: x.astype(np.complex64), lambda x: np.ascontiguousarray(x)):
            other = dict(ant, e_theta=conv(ant["e_theta"]), e_phi=conv(ant["e_phi"]))
            npt.assert_allclose(quadriga_lib.arrayant.calc_directivity(other), ref, atol=1e-5, rtol=0)

    def test_inputs_not_modified(self):
        pat = quadriga_lib.arrayant.generate_antenna("custom", 30, element=[60.0, 40.0])
        keep = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in pat.items()}
        steer = np.array([30.0, 5.0])
        s0 = steer.copy()
        quadriga_lib.arrayant.generate_antenna("3gpp", panel=[2, 2], ports=[1, 1], pol=[3, 2], steer=steer, pattern=pat)
        quadriga_lib.arrayant.generate_irs(steer_tx=steer, steer_rx=steer)
        npt.assert_array_equal(steer, s0)
        for k in keep:
            npt.assert_array_equal(pat[k], keep[k])

    def test_errors(self):
        f = quadriga_lib.arrayant.generate_antenna
        with self.assertRaises(ValueError) as ctx:  # C++
            f("omni", 30, element=[90.0])
        self.assertIn("Input 'element' is not used by type 'omni'.", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:  # C++
            f("bla")
        self.assertIn("Input 'type' has an unsupported value 'bla'.", str(ctx.exception))
        for name, value in (("panel", -1), ("ports", 1.5), ("pol", np.nan)):  # integer tuples
            with self.assertRaises(ValueError) as ctx:
                f("3gpp", 30, **{name: value})
            self.assertIn("Input '" + name + "' must contain integers from 0 to", str(ctx.exception))
        with self.assertRaises(TypeError) as ctx:
            f("3gpp", 30, apply_weights=1)
        self.assertIn("Input 'apply_weights' must be a bool or None.", str(ctx.exception))
        with self.assertRaises(TypeError) as ctx:
            f("3gpp", 30, pattern=[1.0])
        self.assertIn("Input 'pattern' must be a dict or None.", str(ctx.exception))
        with self.assertRaises(KeyError):
            f("3gpp", 30, pattern={"e_theta": np.ones((7, 13, 1))})
        with self.assertRaises(TypeError) as ctx:  # pybind11: center_freq is keyword-only
            f("omni", 30, 3e9)
        self.assertIn("incompatible function arguments", str(ctx.exception))
        with self.assertRaises(TypeError):
            f("omni", 30, freq=3e9)  # the old name
        with self.assertRaises(TypeError):
            f()
        with self.assertRaises(TypeError):
            f("omni", None)

    def test_device_size_and_locations(self):
        f = quadriga_lib.arrayant.generate_antenna
        a = f("3GPP-UT", 30, device_size=[0.2, 0.1], locations=[5, 1])  # labels stay 1-based
        self.assertEqual(a["e_theta"].shape, (7, 13, 2))
        npt.assert_allclose(a["element_pos"], [[0.1, -0.1], [0.05, -0.05], [0, 0]], atol=1e-12, rtol=0)
        a = f("3GPP-CPE", 30, locations=np.array([7], dtype=np.int32))
        npt.assert_allclose(a["element_pos"], [[0], [0.1], [0.1]], atol=1e-12, rtol=0)
        with self.assertRaises(ValueError) as ctx:
            f("3GPP-UT", 30, locations=1.5)
        self.assertIn("Input 'locations' must contain integers from 0 to", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:  # C++
            f("3GPP-UT", 30, locations=[9])
        self.assertIn("Input 'locations' must have labels from 1 to 8.", str(ctx.exception))

    def test_unknown_keys(self):
        f, pat = quadriga_lib.arrayant.generate_antenna, quadriga_lib.arrayant.generate_antenna("omni", 30)
        with self.assertRaisesRegex(ValueError, "Unknown key 'foo' in 'pattern'."):
            f("3gpp", panel=2, pattern=dict(pat, foo=1))
        out = f("3gpp", panel=2, pattern=dict(pat, foo=1), strict=False)
        self.assertEqual(out["e_theta"].shape, f("3gpp", panel=2, pattern=pat)["e_theta"].shape)

    def test_grip(self):
        f = quadriga_lib.arrayant.generate_antenna
        loc = [1, 7, 3, 5]
        ref = f("3GPP-UT", 30, center_freq=7e9, locations=loc)
        a = f("3GPP-UT", 30, center_freq=7e9, locations=loc, grip=1)  # one hand, 1 to 8.4 GHz: TR 38.901 Table 7.6.14.2-2
        s = 10 ** (-np.array([0.7, 0.7, 3.3, 10.8]) / 20)
        tol = 1e-12 * np.abs(ref["e_theta"]).max()
        npt.assert_allclose(a["e_theta"], ref["e_theta"] * s, atol=tol, rtol=0)
        npt.assert_allclose(a["e_phi"], ref["e_phi"] * s, atol=tol, rtol=0)
        npt.assert_allclose(a["element_pos"], ref["element_pos"], atol=1e-12, rtol=0)
        for g in (0, np.int64(0), np.uint8(0)):  # the default
            b = f("3GPP-UT", 30, center_freq=7e9, locations=loc, grip=g)
            for key in ("e_theta", "e_phi", "element_pos", "port_weights"):
                npt.assert_allclose(b[key], ref[key], atol=1e-12, rtol=0)
        npt.assert_allclose(f("3GPP-UT", 30, center_freq=7e9, locations=loc, grip=np.int32(1))["e_theta"], a["e_theta"], atol=tol, rtol=0)
        for bad in (-1, 1.5, "1", None, [1]):  # a native integer scalar
            with self.assertRaises(TypeError):
                f("3GPP-UT", 30, center_freq=7e9, grip=bad)
        with self.assertRaises(ValueError) as ctx:  # C++
            f("3GPP-UT", 30, grip=1)
        self.assertIn("'center_freq' is 299792458 Hz", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:
            f("3GPP", 30, center_freq=7e9, grip=1)
        self.assertIn("Input 'grip' is not used by type '3GPP'.", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
