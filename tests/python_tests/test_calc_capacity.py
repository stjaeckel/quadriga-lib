# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.

# Python interface test for quadriga_lib.channel.calc_capacity.
# Scope: the two input forms, argument passing by position and keyword, the 0-based index, flags, output shape and
# dtype, unchanged inputs, error paths. The rates themselves are tested in the Catch2 suite (test_calc_capacity.cpp).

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


def flat(H, n_snap=1):
    # Channel dict with one path of delay 0 and the matrix H (n_rx, n_tx) in each snapshot
    H = np.asarray(H, dtype=complex)
    return {"coeff": [H[:, :, None].copy() for _ in range(n_snap)], "delay": [np.zeros((1, 1, 1)) for _ in range(n_snap)]}


def rho(P_dBm, B, NF):
    return 10.0 ** ((P_dBm - (-174.0 + 10.0 * np.log10(B) + NF)) / 10.0)


class test_case(unittest.TestCase):

    def setUp(self):
        self.h = 3e-6 - 4e-6j  # |h|^2 = 2.5e-11
        self.u = 0.6 - 0.8j  # |h|^2 = 1
        self.g = 1e-6 + 0.5e-6j
        self.grid = np.array([-0.4, 0.0, 0.3])
        self.B = 1e6
        # Rx node 0 served by Tx node 0, interfered by Tx node 1
        self.ind = np.array([[0, 1], [0, 0], [0, 0], [0, 0], [0, 0]])
        self.f = quadriga_lib.channel.calc_capacity

    def check(self, rate, ref, shape, rtol=1e-6):
        # 1e-6 through freq_response (channel form, single precision), 1e-12 for the frequency-response form
        self.assertEqual(rate.shape, shape)
        self.assertEqual(rate.dtype, np.float64)
        npt.assert_allclose(rate, np.broadcast_to(ref, shape), rtol=rtol, atol=0)

    def test_channel_form(self):
        c, cu = flat([[self.h]]), flat([[self.u]])
        self.check(self.f(cu, self.grid, self.B), np.log2(11.0), (3, 1, 1))
        self.check(self.f(c, self.grid, self.B), np.log2(1 + 10 * abs(self.h) ** 2), (3, 1, 1))  # As given: link gain
        self.check(self.f([cu], self.grid, self.B, snr_dB=7.0), np.log2(1 + 10 ** 0.7), (3, 1, 1))
        self.check(self.f(chan=[c, c], pilot_grid=[0.0], bandwidth=self.B, flags=["waterfill", "normalize"], snr_dB=[3]),
                   np.log2(1 + 10 ** 0.3), (1, 1, 2))
        self.check(self.f((cu, cu), [0.0], self.B), np.log2(11.0), (1, 1, 2))  # A tuple of dicts
        self.check(self.f(dict(cu, foo=1), [0.0], self.B, strict=False), np.log2(11.0), (1, 1, 1))
        ref = np.log2(1 + rho(20.0, self.B, 7.0) * abs(self.h) ** 2)
        self.check(self.f(c, self.grid, self.B, tx_power_dBm=20, noise_figure_dB=7), ref, (3, 1, 1))
        self.check(self.f(flat([[self.h]], 2), [0.0], self.B, tx_power_dBm=[20.0], noise_figure_dB=7.0), ref, (1, 2, 1))

    def test_hmat_form(self):
        # One array (n_rx, n_tx, n_carrier, n_snap), a list of them, a 3D array (one snapshot), real input
        hm = np.full((1, 1, 4, 2), self.h)
        ref = np.log2(1 + rho(20.0, self.B, 9.0) * abs(self.h) ** 2)
        self.check(self.f(hm, bandwidth=self.B, tx_power_dBm=20), ref, (4, 2, 1), 1e-12)
        self.check(self.f([hm, hm], bandwidth=self.B, tx_power_dBm=20), ref, (4, 2, 2), 1e-12)
        self.check(self.f((hm,), bandwidth=self.B, tx_power_dBm=20, noise_figure_dB=7),
                   np.log2(1 + rho(20.0, self.B, 7.0) * abs(self.h) ** 2), (4, 2, 1), 1e-12)
        self.check(self.f(hm[..., 0] / abs(self.h)), np.log2(11.0), (4, 1, 1), 1e-12)
        self.check(self.f(hm, flags="normalize"), np.log2(11.0), (4, 2, 1), 1e-12)
        self.check(self.f(np.ones((2, 2, 3)), snr_dB=0.0), np.log2(1 + 2.0), (3, 1, 1), 1e-12)  # rank one, 2 Rx
        self.check(self.f(np.eye(2), snr_dB=10), 2 * np.log2(6.0), (1, 1, 1), 1e-12)  # As given: rho = 10
        self.check(self.f(np.eye(2), snr_dB=10, flags="normalize"), 2 * np.log2(11.0), (1, 1, 1), 1e-12)
        self.check(self.f(hm, bandwidth=None, flags=["waterfill"], snr_dB=-np.inf), 0.0, (4, 2, 1))
        with self.assertRaisesRegex(ValueError, "bandwidth="):
            self.f(hm, self.B, tx_power_dBm=20)

    def test_chan_ind(self):
        # 0-based index; the interferer of Tx node 1 adds to the noise
        c = [flat([[self.h]]), flat([[self.g]])]
        r0, r1 = rho(20.0, self.B, 9.0), rho(15.0, self.B, 9.0)
        ref = np.log2(1 + r0 * abs(self.h) ** 2 / (1 + r1 * abs(self.g) ** 2))
        self.check(self.f(c, [0.0], self.B, chan_ind=self.ind, tx_power_dBm=[20, 15]), ref, (1, 1, 1))
        self.check(self.f(c, [0.0], self.B, chan_ind=self.ind.tolist(), tx_power_dBm=np.array([20.0, 15.0])), ref, (1, 1, 1))
        hm = [np.full((1, 1, 1, 1), self.h), np.full((1, 1, 1, 1), self.g)]
        self.check(self.f(hm, bandwidth=self.B, chan_ind=self.ind.astype(np.uint64), tx_power_dBm=[20, 15]), ref, (1, 1, 1))
        ind = self.ind.copy()
        ind[4, 1] = 1  # The serving node of the second column differs
        with self.assertRaisesRegex(ValueError, "^Entry 1: The serving Tx node"):
            self.f(c, [0.0], self.B, chan_ind=ind)
        ind[1, 1], ind[4, 1] = 1, 2  # Another Rx node, served by "none" (the number of Tx nodes)
        with self.assertRaisesRegex(ValueError, "^Entry 1: The serving Tx node of the Rx node of this column is unknown"):
            self.f(c, [0.0], self.B, chan_ind=ind)
        with self.assertRaises(ValueError):
            self.f(c, [0.0], self.B, chan_ind=-self.ind)
        ind = self.ind.copy()
        ind[0, 1] = 2  # The interferer is Tx node 2, so two powers are too few
        with self.assertRaisesRegex(ValueError, "^Input 'tx_power_dBm' must have one value or at least one per Tx node"):
            self.f(c, [0.0], self.B, chan_ind=ind, tx_power_dBm=[20, 15])

    def test_dpc(self):
        # Two single-antenna users h1 = [1, a], h2 = [a, 1] at the SNR r: the first channel is encoded first and gets
        # log2(1 + r/2 (1 + a^2))
        a, r = 0.7, 10.0
        s = np.sqrt(r / rho(20.0, self.B, 9.0))
        hm = [np.array([[1.0, a]]) * s, np.array([[a, 1.0]]) * s]
        C = np.log2(1 + r / 2 * (1 + a) ** 2) + np.log2(1 + r / 2 * (1 - a) ** 2)
        r1 = np.log2(1 + r / 2 * (1 + a * a))
        self.check(self.f(hm, bandwidth=self.B, flags="dpc", tx_power_dBm=20), [r1, C - r1], (1, 1, 2), 1e-10)
        # Users on orthogonal Tx antennas with the gains 40 and 10: their shares follow the order of the channels
        g = np.sqrt(10.0 / rho(20.0, self.B, 9.0))
        ho = [np.array([[2.0 * g, 0.0]]), np.array([[0.0, g]])]
        mu = (1 + 1 / 40 + 1 / 10) / 2
        c = [np.log2(mu * 40), np.log2(mu * 10)]
        self.check(self.f(ho, bandwidth=self.B, flags="dpc", tx_power_dBm=20), c, (1, 1, 2), 1e-10)
        self.check(self.f(ho[::-1], bandwidth=self.B, flags="dpc", tx_power_dBm=20), c[::-1], (1, 1, 2), 1e-10)
        with self.assertRaisesRegex(ValueError, "^Flags 'dpc' and 'mrt' cannot be combined"):
            self.f(hm, flags=["dpc", "mrt"])

    def test_dpc_blind_steered(self):
        # Rx node 0 (2 antennas) is served by Tx node 0 and receives Tx node 1 (2 antennas), which serves Rx node 1 on
        # its first antenna only; Tx node 1 reaches Rx node 0 on its second antenna
        s = 1e-6
        H0 = np.array([[1.0, 0.3j], [0.2, -0.8]]) * s
        G = np.array([[0.0, 1.0], [0.0, 0.6j]]) * s
        h1 = np.array([[1.0, 0.0]]) * s
        ind = np.array([[0, 1, 1], [0, 0, 1], [0, 0, 0], [0, 0, 0], [0, 0, 1]])
        hm = [H0, G, h1]
        P = [30.0, 33.0]
        aware = self.f(hm, bandwidth=self.B, flags="dpc", chan_ind=ind, tx_power_dBm=P)
        blind = self.f(hm, bandwidth=self.B, flags=["dpc", "blind"], chan_ind=ind, tx_power_dBm=P)
        steered = self.f(hm, bandwidth=self.B, flags=["dpc", "steered"], chan_ind=ind, tx_power_dBm=P)
        alone = self.f([H0], bandwidth=self.B, flags="dpc", tx_power_dBm=P[0])
        self.assertGreater(aware[0, 0, 0], blind[0, 0, 0] + 1e-3)  # The Tx node uses the interference structure
        self.assertLess(aware[0, 0, 0], alone[0, 0, 0] - 1e-3)
        npt.assert_allclose(steered[0, 0, 0], alone[0, 0, 0], rtol=1e-10)  # The steered interferer misses Rx node 0

    def test_linear(self):
        # A user with two antennas and one with one antenna on a scaled identity: each stream gets rho / 3
        a = 0.7e-6
        hm = [np.array([[a, 0, 0], [0, a, 0]], dtype=complex), np.array([[0, 0, a]], dtype=complex)]
        c1 = np.log2(1 + rho(30.0, self.B, 9.0) * a * a / 3)
        for m in ("mrt", "zf", "rzf"):
            self.check(self.f(hm, bandwidth=self.B, flags=m, tx_power_dBm=30), [2 * c1, c1], (1, 1, 2), 1e-10)
        # Three single-antenna users at two Tx antennas: ZF cannot zero-force (NaN), MRT can be computed
        ho = [np.array([[1.0, 0.2j]]), np.array([[0.3, 1.0]]), np.array([[1.0, -1.0]])]
        self.assertTrue(np.all(np.isnan(self.f(ho, flags="zf"))))
        self.assertTrue(np.all(np.isfinite(self.f(ho, flags="mrt"))))
        with self.assertRaisesRegex(ValueError, "^Flags 'zf' and 'rzf' cannot be combined"):
            self.f(hm, flags=["zf", "rzf"])

    def test_uplink(self):
        # Two single-antenna UTs at one BS antenna with their own powers; the BS noise figure is 5 dB unless given
        r0, r1 = rho(20.0, self.B, 5.0), rho(17.0, self.B, 5.0)
        a0, a1 = abs(self.h) ** 2, abs(self.g) ** 2
        hm = [np.full((1, 1, 2, 1), self.h), np.full((1, 1, 2, 1), self.g)]
        alone = [np.log2(1 + r0 * a0), np.log2(1 + r1 * a1)]
        self.check(self.f(hm, bandwidth=self.B, flags="uplink", tx_power_dBm=[20, 17]), alone, (2, 1, 2), 1e-12)
        sic = [alone[0], np.log2(1 + r0 * a0 + r1 * a1) - alone[0]]  # The last UT is decoded first
        for m in ("sic", "mac"):
            self.check(self.f(hm, bandwidth=self.B, flags=["uplink", m], tx_power_dBm=[20, 17]), sic, (2, 1, 2), 1e-12)
        r7 = rho(20.0, self.B, 7.0)
        for nf in (7, [7.0], np.array([7.0])):
            self.check(self.f(hm[:1], bandwidth=self.B, flags="uplink", tx_power_dBm=20, noise_figure_dB=nf),
                       np.log2(1 + r7 * a0), (2, 1, 1), 1e-12)
        # "reverse": the downlink channels give the same uplink; channel form
        hu = [np.array([[1.0], [0.5j]]), np.array([[0.3], [1.0]])]
        hd = [x.T for x in hu]
        for m in ("mrc", "zf", "mmse"):
            npt.assert_allclose(self.f(hd, flags=["uplink", "reverse", m]), self.f(hu, flags=["uplink", m]), rtol=1e-12)
        self.check(self.f([flat(x) for x in hu], [0.0], self.B, flags=["uplink", "mmse"]),
                   self.f(hu, flags=["uplink", "mmse"])[0, 0], (1, 1, 2))
        with self.assertRaisesRegex(ValueError, "^Flag 'mac' needs 'uplink'"):
            self.f(hu, flags="mac")
        with self.assertRaisesRegex(ValueError, "^Flag 'dpc' cannot be used with 'uplink'"):
            self.f(hu, flags=["uplink", "dpc"])
        with self.assertRaisesRegex(ValueError, "^Input 'noise_figure_dB' must have one value"):
            self.f(hu, bandwidth=self.B, flags="uplink", tx_power_dBm=20, noise_figure_dB=[5, 7])

    def test_power(self):
        # return_power adds the Tx power of each served UT, like the rate; the shared uplink budget gives the DPC sum
        hu = [np.array([[1.0], [0.2j]]), np.array([[0.5j], [1.0]])]  # Uplink channels (n_bs, n_ut)
        self.assertIsInstance(self.f(hu, flags=["uplink", "mac", "sumpower"]), np.ndarray)
        rate, power = self.f(hu, flags=["uplink", "mac", "sumpower"], snr_dB=10, return_power=True)
        self.assertEqual(power.shape, rate.shape)
        self.assertEqual(power.dtype, np.float64)
        npt.assert_allclose(power.sum(), 20.0, rtol=1e-9)  # Two UTs with rho = 10 each
        dl = self.f(hu, flags=["dpc", "reverse"], snr_dB=10 + 10 * np.log10(2))
        npt.assert_allclose(rate.sum(), dl.sum(), rtol=2e-5)
        self.assertIsInstance(self.f(hu, flags="uplink", return_power=None), np.ndarray)
        hd = [np.array([[self.h, self.g]]), np.array([[self.g, -self.h]])]  # ZF with water-filling, 30 dBm = 1 W
        c = [flat(x) for x in hd]
        _, power = self.f(c, [0.0], self.B, flags=["zf", "waterfill"], tx_power_dBm=30, return_power=True)
        npt.assert_allclose(power.sum(), 1.0, rtol=1e-6)
        with self.assertRaisesRegex(ValueError, "^Flag 'sumpower' needs 'uplink' and 'mac'"):
            self.f(hu, flags=["uplink", "sumpower"])

    def test_inputs_not_modified(self):
        c = [flat([[self.h, self.g]]), flat([[self.g, self.h]])]
        coeff = [x["coeff"][0].copy() for x in c]
        ind = np.array([[0, 1], [0, 0], [0, 0], [0, 0], [0, 0]], dtype=np.uint64)
        ind0 = ind.copy()
        hm = np.full((1, 2, 3, 1), self.h)
        hm0 = hm.copy()
        self.f(c, self.grid, self.B, flags="waterfill", chan_ind=ind)
        self.f(hm, flags="waterfill", snr_dB=5.0)
        for x, x0 in zip(c, coeff):
            npt.assert_array_equal(x["coeff"][0], x0)
        npt.assert_array_equal(ind, ind0)
        npt.assert_array_equal(hm, hm0)

    def test_errors(self):
        c = flat([[self.h]])
        with self.assertRaisesRegex(ValueError, "'pilot_grid' and 'bandwidth' are required"):
            self.f(c)
        with self.assertRaisesRegex(ValueError, "cannot be given together"):
            self.f(c, [0.0], self.B, snr_dB=10, tx_power_dBm=20)
        with self.assertRaisesRegex(ValueError, "^Flag 'normalize' needs a fixed SNR"):
            self.f(c, [0.0], self.B, flags="normalize", tx_power_dBm=20)
        with self.assertRaisesRegex(ValueError, "unknown flag 'dirty'"):
            self.f(c, [0.0], self.B, flags="dirty")
        with self.assertRaisesRegex(ValueError, "cannot be empty"):
            self.f([], [0.0], self.B)
        with self.assertRaises(ValueError):
            self.f(dict(c, foo=1), [0.0], self.B, strict=True)
        with self.assertRaises(TypeError):
            self.f(c, [0.0], self.B, "waterfill")  # Optional inputs are keyword-only
        with self.assertRaises(TypeError):
            self.f(None)


if __name__ == "__main__":
    unittest.main()
