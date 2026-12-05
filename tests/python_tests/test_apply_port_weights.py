# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.

# Python interface test for quadriga_lib.arrayant.apply_port_weights.

import sys
import os
import unittest
import numpy as np
import numpy.testing as npt

# Append the directory containing the package to sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
package_path = os.path.join(current_dir, '../../lib')
if package_path not in sys.path:
    sys.path.append(package_path)

from quadriga_lib import arrayant

# pybind11 maps std::invalid_argument -> ValueError and std::runtime_error -> RuntimeError;
# the numpy<->C++ boundary may also surface TypeError. Accept any of them for error cases.
ANY_ERR = (ValueError, TypeError, RuntimeError)


def _grids():
    """Small azimuth/elevation grids reused across the tests."""
    az = np.array([-1.5, 0.0, 1.5, 2.0]) * np.pi / 2.0     # 4 points, within [-pi, pi]
    el = np.array([-0.9, 0.0, 0.9]) * np.pi / 2.0          # 3 points, within [-pi/2, pi/2]
    return az, el


def _ant_sf(n_elem=2, et_re=1.0, et_im=2.0, ep_re=3.0, ep_im=4.0,
            center_freq=2.0e9, name="bla"):
    """Build a single-frequency arrayant dict with constant pattern fields."""
    az, el = _grids()
    shape = (el.size, az.size, n_elem)
    return {
        "e_theta": np.full(shape, complex(et_re, et_im)),
        "e_phi": np.full(shape, complex(ep_re, ep_im)),
        "azimuth_grid": az,
        "elevation_grid": el,
        "element_pos": np.zeros((3, n_elem)),
        "port_weights": np.ones((n_elem, 1)),                  # sum all elements into one port
        "center_freq": float(center_freq),
        "name": name,
    }


def _stack_mf(ants):
    """Stack a list of single-freq dicts into one multi-freq dict (4D pattern fields)."""
    mf = {}
    for key in ("e_theta", "e_phi"):
        mf[key] = np.stack([np.asarray(a[key], dtype=complex) for a in ants], axis=3)
    mf["azimuth_grid"] = np.asarray(ants[0]["azimuth_grid"], dtype=float)
    mf["elevation_grid"] = np.asarray(ants[0]["elevation_grid"], dtype=float)
    mf["element_pos"] = np.asarray(ants[0]["element_pos"], dtype=float)
    mf["center_freq"] = np.array([a["center_freq"] for a in ants], dtype=float)
    if "port_weights" in ants[0]:
        mf["port_weights"] = np.asarray(ants[0]["port_weights"])
    return mf


def _slice_freq(mf, f):
    """Extract frequency index f of a multi-freq output dict as a single-freq dict."""
    sf = {key: mf[key][:, :, :, f] for key in
          ("e_theta", "e_phi")}
    sf["azimuth_grid"] = mf["azimuth_grid"]
    sf["elevation_grid"] = mf["elevation_grid"]
    sf["element_pos"] = mf["element_pos"]
    sf["port_weights"] = mf["port_weights"]
    sf["center_freq"] = float(mf["center_freq"][f])
    return sf


class test_case(unittest.TestCase):

    # ---- Single-frequency tests ----

    def test_single_frequency(self):
        # Two elements, each pattern field constant -> coupling [1;1] sums them into one port.
        ant = _ant_sf(n_elem=2)
        out = arrayant.apply_port_weights(ant)

        npt.assert_allclose(out["e_theta"].real[:, :, 0], np.full((3, 4), 2.0), atol=1e-14, rtol=0)
        npt.assert_allclose(out["e_theta"].imag[:, :, 0], np.full((3, 4), 4.0), atol=1e-14, rtol=0)
        npt.assert_allclose(out["e_phi"].real[:, :, 0], np.full((3, 4), 6.0), atol=1e-14, rtol=0)
        npt.assert_allclose(out["e_phi"].imag[:, :, 0], np.full((3, 4), 8.0), atol=1e-14, rtol=0)

        # Output coupling is identity, element positions are zeroed.
        npt.assert_allclose(out["port_weights"], np.eye(1), atol=1e-14, rtol=0)
        npt.assert_allclose(out["element_pos"][:, 0], [0.0, 0.0, 0.0], atol=1e-14, rtol=0)

        # With no `freq_new` argument the input center_freq is kept.
        self.assertEqual(float(out["center_freq"]), 2.0e9)
        self.assertEqual(out["name"], "bla")

    def test_grid_interpolation_and_directivity(self):
        ant = arrayant.generate_antenna("3gpp", 10, panel=[1, 2], spacing=0.0)
        ant["e_theta"][:, :, 1] = 2.0 * ant["e_theta"][:, :, 1]
        ant["port_weights"] = [1, 1]
        ant["name"] = "buy_bitcoin"

        # Element 0 + 2*element 0 -> 3x the base pattern.
        out = arrayant.apply_port_weights(ant)
        npt.assert_allclose(out["e_theta"].real[:, :, 0], 3.0 * ant["e_theta"].real[:, :, 0],
                            atol=1e-14, rtol=0)
        npt.assert_allclose(out["port_weights"], np.eye(1), atol=1e-14, rtol=0)
        npt.assert_allclose(out["element_pos"][:, 0], [0.0, 0.0, 0.0], atol=1e-14, rtol=0)

        # Denser azimuth grid -> every 2nd sample reproduces the original grid.
        az_grid = np.linspace(-np.pi, np.pi, 73)
        out = arrayant.apply_port_weights(ant, freq_new=3.0e9, azimuth_grid_new=az_grid)
        npt.assert_allclose(out["e_theta"].real[:, ::2, 0], 3.0 * ant["e_theta"].real[:, :, 0],
                            atol=1e-14, rtol=0)
        self.assertEqual(float(out["center_freq"]), 3.0e9)

        # Denser elevation grid via keyword argument; name is propagated.
        el_grid = np.linspace(-np.pi / 2, np.pi / 2, 37)
        out = arrayant.apply_port_weights(ant, elevation_grid_new=el_grid)
        npt.assert_allclose(out["e_theta"].real[::2, :, 0], 3.0 * ant["e_theta"].real[:, :, 0],
                            atol=1e-14, rtol=0)
        self.assertEqual(out["name"], "buy_bitcoin")

        # Directivity is preserved when combining co-located elements ...
        directivity_ant = arrayant.calc_directivity(ant, i_element=0)
        directivity_out = arrayant.calc_directivity(out)
        npt.assert_almost_equal(directivity_ant, directivity_out, decimal=1)

        # ... and increases once the elements are physically separated.
        ant["element_pos"][1, :] = [-0.25, 0.25]
        out = arrayant.apply_port_weights(ant)
        directivity_out = arrayant.calc_directivity(out)
        self.assertGreater(directivity_out, directivity_ant + 1.2)

    # ---- Multi-frequency tests ----

    def test_multifreq_default(self):
        # Three single-freq antennas, pattern scaled by 1/2/3 at 1/2/3 GHz.
        ants = [_ant_sf(n_elem=1, et_re=k, et_im=0.0, ep_re=0.0, ep_im=0.0, center_freq=k * 1e9)
                for k in (1, 2, 3)]
        out = arrayant.apply_port_weights(_stack_mf(ants))

        # Multi-freq input -> 4D output, one slice per frequency, input order preserved.
        self.assertEqual(out["e_theta"].ndim, 4)
        self.assertEqual(out["e_theta"].shape[3], 3)
        for k in range(3):
            npt.assert_allclose(out["e_theta"].real[:, :, 0, k], np.full((3, 4), k + 1.0),
                                atol=1e-12, rtol=0)
        npt.assert_allclose(out["center_freq"], [1e9, 2e9, 3e9], rtol=1e-12)

    def test_multifreq_freq_argument(self):
        ants = [_ant_sf(n_elem=1, et_re=k, et_im=0.0, ep_re=0.0, ep_im=0.0, center_freq=k * 1e9)
                for k in (1, 2, 3)]
        mf = _stack_mf(ants)

        # Scalar freq_new selects a single frequency -> single (3D) dict, scalar center_freq.
        out = arrayant.apply_port_weights(mf, freq_new=2e9)
        self.assertEqual(out["e_theta"].ndim, 3)
        self.assertEqual(np.ndim(out["center_freq"]), 0)
        npt.assert_allclose(out["e_theta"].real[:, :, 0], np.full((3, 4), 2.0), atol=1e-12, rtol=0)
        self.assertEqual(float(out["center_freq"]), 2e9)

        # Vector freq_new interpolates -> 4D output (linear blend of the in-phase reals).
        out = arrayant.apply_port_weights(mf, freq_new=[1.5e9, 2.5e9])
        self.assertEqual(out["e_theta"].shape[3], 2)
        npt.assert_allclose(out["e_theta"].real[:, :, 0, 0], np.full((3, 4), 1.5), atol=1e-10, rtol=0)
        npt.assert_allclose(out["e_theta"].real[:, :, 0, 1], np.full((3, 4), 2.5), atol=1e-10, rtol=0)
        npt.assert_allclose(out["center_freq"], [1.5e9, 2.5e9], rtol=1e-12)

        # Out-of-range frequencies clamp to the nearest entry.
        out = arrayant.apply_port_weights(mf, freq_new=[0.5e9, 10e9])
        npt.assert_allclose(out["e_theta"].real[:, :, 0, 0], np.full((3, 4), 1.0), atol=1e-12, rtol=0)
        npt.assert_allclose(out["e_theta"].real[:, :, 0, 1], np.full((3, 4), 3.0), atol=1e-12, rtol=0)

        # Single-freq input + vector freq_new -> 4D output, all clamped to that one entry.
        single = _ant_sf(n_elem=1, et_re=2.0, et_im=0.0, ep_re=0.0, ep_im=0.0, center_freq=2e9)
        out = arrayant.apply_port_weights(single, freq_new=[1e9, 2e9, 3e9])
        self.assertEqual(out["e_theta"].shape[3], 3)
        for k in range(3):
            npt.assert_allclose(out["e_theta"].real[:, :, 0, k], np.full((3, 4), 2.0),
                                atol=1e-12, rtol=0)
        npt.assert_allclose(out["center_freq"], [1e9, 2e9, 3e9], rtol=1e-12)

    def test_multifreq_custom_grids(self):
        ants = [_ant_sf(n_elem=1, et_re=k, et_im=0.0, ep_re=0.0, ep_im=0.0, center_freq=k * 1e9)
                for k in (1, 2, 3)]
        az_new = np.linspace(-np.pi, np.pi, 9)
        el_new = np.linspace(-np.pi / 2, np.pi / 2, 5)
        out = arrayant.apply_port_weights(_stack_mf(ants), azimuth_grid_new=az_new, elevation_grid_new=el_new)

        self.assertEqual(out["e_theta"].shape, (5, 9, 1, 3))
        self.assertEqual(out["azimuth_grid"].size, 9)
        self.assertEqual(out["elevation_grid"].size, 5)

    def test_multifreq_port_weights_and_polarization(self):
        az, el = _grids()

        # Per-frequency coupling supplied as a 3D array (n_elem, n_ports, n_freq).
        port_weights = np.zeros((1, 1, 2))
        port_weights[:, :, 0] = 1.0
        port_weights[:, :, 1] = 3.0
        mf = {
            "e_theta": np.ones((3, 4, 1, 2), dtype=complex),
            "e_phi": np.zeros((3, 4, 1, 2), dtype=complex),
            "azimuth_grid": az,
            "elevation_grid": el,
            "element_pos": np.zeros((3, 1)),
            "port_weights": port_weights,
            "center_freq": np.array([1e9, 2e9]),
        }
        # Midpoint frequency -> coupling interpolated between 1 and 3 -> 2; pattern stays 1.
        out = arrayant.apply_port_weights(mf, freq_new=1.5e9)
        npt.assert_allclose(out["e_theta"].real[:, :, 0], np.full((3, 4), 2.0), atol=1e-10, rtol=0)

        # Both polarisations carried through a multi-freq combine.
        ants = [_ant_sf(n_elem=1, et_re=k, et_im=0.0, ep_re=-k, ep_im=0.0, center_freq=k * 1e9)
                for k in (1, 2)]
        out = arrayant.apply_port_weights(_stack_mf(ants))
        npt.assert_allclose(out["e_theta"].real[:, :, 0, 0], np.full((3, 4), 1.0), atol=1e-12, rtol=0)
        npt.assert_allclose(out["e_phi"].real[:, :, 0, 0], np.full((3, 4), -1.0), atol=1e-12, rtol=0)
        npt.assert_allclose(out["e_theta"].real[:, :, 0, 1], np.full((3, 4), 2.0), atol=1e-12, rtol=0)
        npt.assert_allclose(out["e_phi"].real[:, :, 0, 1], np.full((3, 4), -2.0), atol=1e-12, rtol=0)

        # Two physical elements summed by coupling [1;1] at each frequency.
        ants2 = [_ant_sf(n_elem=2, et_re=k, et_im=0.0, ep_re=0.0, ep_im=0.0, center_freq=k * 1e9)
                 for k in (1, 2)]
        out = arrayant.apply_port_weights(_stack_mf(ants2))
        self.assertEqual(out["e_theta"].shape, (3, 4, 1, 2))
        npt.assert_allclose(out["e_theta"].real[:, :, 0, 0], np.full((3, 4), 2.0), atol=1e-12, rtol=0)
        npt.assert_allclose(out["e_theta"].real[:, :, 0, 1], np.full((3, 4), 4.0), atol=1e-12, rtol=0)

    def test_multifreq_directivity(self):
        ant = arrayant.generate_antenna("3gpp", 10, panel=[1, 2], spacing=0.0)
        ant["port_weights"] = np.ones((2, 1))
        ant["element_pos"][1, :] = [-0.25, 0.25]

        d_single = arrayant.calc_directivity(ant, i_element=0)

        # Replicate the same (element-separated) antenna at two frequencies.
        mf = {key: np.stack([ant[key], ant[key]], axis=3)
              for key in ("e_theta", "e_phi")}
        mf["azimuth_grid"] = ant["azimuth_grid"]
        mf["elevation_grid"] = ant["elevation_grid"]
        mf["element_pos"] = ant["element_pos"]
        mf["port_weights"] = ant["port_weights"]
        mf["center_freq"] = np.array([2e9, 3e9])

        out = arrayant.apply_port_weights(mf)
        self.assertEqual(out["e_theta"].shape[3], 2)
        for k in range(2):
            d_combined = arrayant.calc_directivity(_slice_freq(out, k), i_element=0)
            self.assertGreater(d_combined, d_single + 1.2)

    # ---- freq_new input conversion ----

    def test_freq_input_conversion(self):
        ant = _ant_sf(n_elem=1, et_re=1.0, et_im=0.0, ep_re=0.0, ep_im=0.0, center_freq=2e9)

        # Python int and float scalars both override the center frequency.
        self.assertEqual(float(arrayant.apply_port_weights(ant, freq_new=int(3e9))["center_freq"]), 3e9)
        self.assertEqual(float(arrayant.apply_port_weights(ant, freq_new=3.0e9)["center_freq"]), 3e9)

        # 0-D numpy array and numpy scalar are promoted to a 1-element vector.
        self.assertEqual(float(arrayant.apply_port_weights(ant, freq_new=np.array(2.5e9))["center_freq"]), 2.5e9)
        self.assertEqual(float(arrayant.apply_port_weights(ant, freq_new=np.float64(2.5e9))["center_freq"]), 2.5e9)

        # Only None means "not given": the input center_freq is kept.
        self.assertEqual(float(arrayant.apply_port_weights(ant, freq_new=None)["center_freq"]), 2e9)

        # A Python list / numpy array of length > 1 triggers the multi-frequency path.
        out = arrayant.apply_port_weights(ant, freq_new=[1.5e9, 2.5e9])
        self.assertEqual(out["e_theta"].ndim, 4)
        self.assertEqual(out["e_theta"].shape[3], 2)
        npt.assert_allclose(out["center_freq"], [1.5e9, 2.5e9], rtol=1e-12)

        out = arrayant.apply_port_weights(ant, freq_new=np.array([1e9, 2e9, 3e9]))
        self.assertEqual(out["e_theta"].shape[3], 3)

    def test_freq_input_invalid(self):
        ant = _ant_sf(n_elem=1, et_re=1.0, et_im=0.0, ep_re=0.0, ep_im=0.0, center_freq=2e9)

        # Non-numeric `freq_new` values must raise a clear error, not crash or pass silently.
        for bad_freq in ("not_a_number",
                         ["a", "b"],
                         np.array(["p", "q"]),
                         {"freq": 1e9},
                         object()):
            with self.assertRaises(ANY_ERR):
                arrayant.apply_port_weights(ant, freq_new=bad_freq)

    # ---- Error tests ----

    def test_input_errors(self):
        # Mismatched pattern field shapes.
        ant = _ant_sf(n_elem=2)
        ant["e_theta"] = np.ones((3, 3, 2))                   # wrong azimuth count
        with self.assertRaises(ANY_ERR):
            arrayant.apply_port_weights(ant)

        # azimuth_grid length inconsistent with the pattern.
        ant = _ant_sf(n_elem=2)
        ant["azimuth_grid"] = np.array([-1.0, 0.0, 1.0])      # 3 != 4
        with self.assertRaises(ANY_ERR):
            arrayant.apply_port_weights(ant)

        # element_pos must be (3, n_elements).
        ant = _ant_sf(n_elem=2)
        ant["element_pos"] = np.zeros((3, 5))
        with self.assertRaises(ANY_ERR):
            arrayant.apply_port_weights(ant)

        # coupling rows must match the number of elements.
        ant = _ant_sf(n_elem=2)
        ant["port_weights"] = np.ones((5, 1))
        with self.assertRaises(ANY_ERR):
            arrayant.apply_port_weights(ant)


    def test_multifreq_input_errors(self):
        ants = [_ant_sf(n_elem=1, et_re=k, et_im=0.0, ep_re=0.0, ep_im=0.0, center_freq=k * 1e9)
                for k in (1, 2, 3)]

        # Pattern fields disagree on the number of frequency slices.
        mf = _stack_mf(ants)
        mf["e_theta"] = mf["e_theta"][:, :, :, :2]            # 2 freqs vs 3
        with self.assertRaises(ANY_ERR):
            arrayant.apply_port_weights(mf)

        # center_freq length does not match the 4D pattern.
        mf = _stack_mf(ants)
        mf["center_freq"] = np.array([1e9, 2e9])              # 2 vs 3
        with self.assertRaises(ANY_ERR):
            arrayant.apply_port_weights(mf)

        # Pattern field with an unsupported number of dimensions.
        mf = _stack_mf(ants)
        mf["e_theta"] = np.ones((3, 4))                       # 2D, neither 3D nor 4D
        with self.assertRaises(ANY_ERR):
            arrayant.apply_port_weights(mf)


    def test_center_ports(self):
        ant = arrayant.generate_antenna("3GPP", res=30, panel=[1, 4], ports=[1, 2])
        out = arrayant.apply_port_weights(ant, center_ports=True)
        np.testing.assert_allclose(out["element_pos"][1], [-0.5, 0.5], atol=1e-6)
        np.testing.assert_allclose(arrayant.apply_port_weights(ant)["element_pos"], 0.0, atol=1e-12)

        # center_ports is a flag: bool, numpy.bool_ or None (default), not a number
        arrayant.apply_port_weights(ant, center_ports=np.bool_(True))
        for bad in (1, np.int64(1), 0.0, "yes"):
            with self.assertRaises(TypeError):
                arrayant.apply_port_weights(ant, center_ports=bad)

    def test_center_ports_multifreq(self):
        # Two elements at z = +-0.0245 m, port weights that change with frequency: one position for both
        # frequencies, at the weight power averaged over the entries
        a = arrayant.generate_antenna("3GPP", 10.0, center_freq=3e9, panel=[2, 1, 1, 1],
                                      spacing=[0.5, 0.5, 1, 1], pol=1)
        pw = np.zeros((2, 1, 2), complex)
        pw[:, 0, 0] = [1, 0.1]
        pw[:, 0, 1] = [0.5, 1]
        m = {"e_theta": np.stack([a["e_theta"]] * 2, axis=3), "e_phi": np.stack([a["e_phi"]] * 2, axis=3),
             "azimuth_grid": a["azimuth_grid"], "elevation_grid": a["elevation_grid"],
             "element_pos": a["element_pos"], "port_weights": pw, "center_freq": np.array([3e9, 3.1e9])}
        out = arrayant.apply_port_weights(m, center_ports=True)
        w = np.mean(np.abs(pw[:, 0, :]) ** 2, axis=1)
        expected = a["element_pos"] @ w / np.sum(w)
        npt.assert_allclose(out["element_pos"][:, 0], expected, atol=1e-12)
        self.assertEqual(arrayant.calc_directivity(out).shape, (1, 2))

    def test_keywords_renamed(self):
        # The output grids are azimuth_grid_new and elevation_grid_new, as in C++ and MATLAB
        ant = _ant_sf(n_elem=1)
        for kw in ("azimuth_grid", "elevation_grid"):
            with self.assertRaises(TypeError):
                arrayant.apply_port_weights(ant, **{kw: np.array([0.0, 1.0])})

    def test_freq_new_rules(self):
        # Single-frequency input: a scalar freq_new is stored as center_freq; 0 or NaN set no phase, negative and
        # infinite values raise. Multi-frequency input: freq_new picks the entries and must be positive and finite.
        ant = _ant_sf(n_elem=1, et_re=1.0, et_im=0.0, ep_re=0.0, ep_im=0.0, center_freq=2e9)
        self.assertEqual(float(arrayant.apply_port_weights(ant, freq_new=0)["center_freq"]), 0.0)
        self.assertTrue(np.isnan(float(arrayant.apply_port_weights(ant, freq_new=np.nan)["center_freq"])))
        for bad in (-1.0, np.inf):
            with self.assertRaisesRegex(ValueError, "freq_new"):
                arrayant.apply_port_weights(ant, freq_new=bad)
        mf = _stack_mf([_ant_sf(n_elem=1, center_freq=f) for f in (1e9, 2e9)])
        for bad in (0.0, -1.0, np.nan, [0.0, 1e9]):
            with self.assertRaisesRegex(ValueError, "freq_new"):
                arrayant.apply_port_weights(mf, freq_new=bad)

        # With more than one entry, a stored center_freq of 0 or NaN cannot be bracketed
        for bad in (0.0, np.nan):
            mf_bad = dict(mf, center_freq=np.array([1e9, bad]))
            with self.assertRaisesRegex(ValueError, "center_freq"):
                arrayant.apply_port_weights(mf_bad)

    def test_propagation_speed(self):
        # Two omni elements 0.2 m apart on the y-axis at 1 kHz, summed into one port
        omni = arrayant.generate_antenna("omni", res=10)
        ant = {}
        for key in ("e_theta", "e_phi"):
            ant[key] = np.concatenate([omni[key], omni[key]], axis=2)
        ant["azimuth_grid"] = omni["azimuth_grid"]
        ant["elevation_grid"] = omni["elevation_grid"]
        ant["element_pos"] = np.array([[0.0, 0.0], [-0.1, 0.1], [0.0, 0.0]])
        ant["port_weights"] = np.ones((2, 1))
        ant["center_freq"] = 1000.0

        ie, ia0, ia90 = 9, 18, 27  # el = 0; az = 0 and 90 deg on the 10 deg grid

        def amp(out, i, j):
            return np.hypot(out["e_theta"].real[i, j, 0], out["e_theta"].imag[i, j, 0])

        # Default: speed of light, the spacing has no effect at 1 kHz
        out = arrayant.apply_port_weights(ant)
        self.assertAlmostEqual(amp(out, ie, ia0), 2.0, places=6)
        self.assertAlmostEqual(amp(out, ie, ia90), 2.0, places=6)
        out2 = arrayant.apply_port_weights(ant, propagation_speed=299792458.0)
        npt.assert_array_equal(out["e_theta"].real, out2["e_theta"].real)
        npt.assert_array_equal(out["e_theta"].imag, out2["e_theta"].imag)

        # Speed of sound
        expected = 2.0 * abs(np.cos(np.pi * 1000.0 * 0.2 / 344.0))
        out = arrayant.apply_port_weights(ant, propagation_speed=344.0)
        self.assertAlmostEqual(amp(out, ie, ia0), 2.0, places=6)
        self.assertAlmostEqual(amp(out, ie, ia90), expected, places=6)
        self.assertAlmostEqual(expected, 0.506, places=3)

        # Positional argument, and the multi-frequency branch (vector freq)
        out = arrayant.apply_port_weights(ant, freq_new=None, azimuth_grid_new=None,
                                          elevation_grid_new=None, propagation_speed=344.0)
        self.assertAlmostEqual(amp(out, ie, ia90), expected, places=6)
        out = arrayant.apply_port_weights(ant, freq_new=np.array([500.0, 1000.0]), propagation_speed=344.0)
        self.assertEqual(out["e_theta"].shape[3], 2)
        a500 = np.hypot(out["e_theta"].real[ie, ia90, 0, 0], out["e_theta"].imag[ie, ia90, 0, 0])
        a1k = np.hypot(out["e_theta"].real[ie, ia90, 0, 1], out["e_theta"].imag[ie, ia90, 0, 1])
        self.assertAlmostEqual(a500, 2.0 * abs(np.cos(np.pi * 500.0 * 0.2 / 344.0)), places=6)
        self.assertAlmostEqual(a1k, expected, places=6)

        # Invalid speeds
        for v in (0.0, -344.0, np.nan, np.inf):
            with self.assertRaises(ANY_ERR):
                arrayant.apply_port_weights(ant, propagation_speed=v)
            with self.assertRaises(ANY_ERR):
                arrayant.apply_port_weights(ant, freq_new=np.array([500.0, 1000.0]), propagation_speed=v)


if __name__ == '__main__':
    unittest.main()
