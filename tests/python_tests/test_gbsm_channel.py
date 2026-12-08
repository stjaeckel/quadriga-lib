# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.

# Python interface test for quadriga_lib.gbsm.channel.
# Scope: argument and output handling, defaults, flags, error paths.
# Physics validation lives in the Catch2 suite (test_gbsm_channel.cpp).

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

gbsm = quadriga_lib.gbsm
CONF_DIR = os.path.join(current_dir, "../../data/config")
TX = np.array([[0.0, 0.0, 10.0]]).T
RX = np.array([[60.0, 10.0, 1.5]]).T
FC = np.array([3.5e9, 28e9])
PAR = ["tap", "path_type", "cluster", "n_ray_tap", "fbs_pos", "lbs_pos", "gr_pos", "link_gain_dB", "b_med", "b_eff", "limit", "ratio",
       "ratio_total"]


def make_rays():
    # "quadriga" rays of one link in UMi LOS with ground reflection at two frequencies, solved
    sp = gbsm.conf_file_read(os.path.join(CONF_DIR, "3GPP_38.901_v19_UMi_LOS.conf"))[0]
    sp["GR_enabled"] = 1.0
    phase = gbsm.init(sp, "lsf", seed=9)
    lsp, _, gr_eps, _, mu, sig = gbsm.lsp_generate(sp, FC, TX, RX, gbsm.draw(sp, "lsf", phase, TX, RX))
    rnd = gbsm.draw(sp, "cluster", gbsm.init(sp, "cluster", seed=9), TX, RX)
    cl = gbsm.ssf_clusters(sp, TX, RX, lsp, rnd, method="quadriga", gr_eps=gr_eps)
    rr = gbsm.draw(sp, "ray", gbsm.init(sp, "ray", seed=9), TX, RX, center_freq=FC)
    rays = gbsm.ssf_rays(sp, TX, RX, FC, lsp, mu, sig, *cl[:6], rr, method="quadriga", gr_eps=gr_eps)
    return gbsm.ssf_scatterers(rays[0])[0]


class test_case(unittest.TestCase):

    def setUp(self):
        self.rays = make_rays()
        self.tx = quadriga_lib.arrayant.generate_antenna("omni")
        self.rx = quadriga_lib.arrayant.generate_antenna("xpol")
        self.taps = np.unique(self.rays["tap"])
        self.n_path = int(np.sum(np.any(self.rays["power"] > 0, 1) | (self.rays["path_type"] < 2)))
        self.out = gbsm.channel(self.tx, self.rx, self.rays, link_gain_dB=np.array([-90.0]))

    def call(self, *args, **kw):
        return gbsm.channel(self.tx, self.rx, self.rays, *args, link_gain_dB=np.array([-90.0]), **kw)

    def test_link_gain_default(self):
        chan, par = gbsm.channel(self.tx, self.rx, self.rays)  # omitted: 0 dB
        npt.assert_array_equal(par["link_gain_dB"], [0.0])
        ref = self.out[0]["coeff"][0]
        npt.assert_allclose(chan["coeff"][0] * 10 ** (-90 / 20), ref, rtol=0, atol=1e-12 * np.max(np.abs(ref)))

    def test_basic_call(self):
        self.assertIsInstance(self.out, tuple)
        self.assertEqual(len(self.out), 2)
        chan, par = self.out
        n_tap = self.taps.size
        self.assertIsInstance(chan, dict)  # one dict, not a list
        self.assertIsInstance(chan["coeff"], list)  # stack=False: one array per snapshot
        self.assertEqual(chan["coeff"][0].shape, (2, 1, n_tap))
        self.assertEqual(chan["coeff"][0].dtype, np.complex128)
        self.assertEqual(chan["delay"][0].shape, (2, 1, n_tap))
        npt.assert_array_equal(chan["center_freq"], FC[0])
        npt.assert_array_equal(chan["rx_pos"], RX)
        self.assertIsInstance(par, dict)
        self.assertEqual(list(par.keys()), PAR)
        self.assertEqual(par["tap"].dtype, np.uint32)
        npt.assert_array_equal(par["tap"], self.taps)  # codes
        npt.assert_array_equal(par["tap"][:2], [0, 3])
        self.assertEqual(par["path_type"].dtype, np.uint32)
        npt.assert_array_equal(par["path_type"], [0, 1] + [2] * (len(self.taps) - 2))  # LOS, GR, NLOS per tap
        npt.assert_array_equal(par["ratio"], [0.0, 0.0])
        self.assertEqual(par["fbs_pos"].shape, (3, self.n_path))
        kept = np.any(self.rays["power"] > 0, 1) | (self.rays["path_type"] < 2)
        for k in ["fbs_pos", "lbs_pos"]:  # float32 copies
            self.assertEqual(par[k].dtype, np.float32)
            npt.assert_array_equal(par[k], self.rays[k][:, kept].astype(np.float32))
        self.assertEqual(par["gr_pos"].dtype, np.float32)
        self.assertEqual(par["gr_pos"].shape, (3, 1))

    def test_keywords(self):
        chan, par = gbsm.channel(tx_array=self.tx, rx_array=self.rx, rays=self.rays, link_gain_dB=np.array([-90.0]),
                                 i_freq=0, tx_pos=None, rx_pos=None, tx_orientation=None, rx_orientation=None,
                                 kf_ratio=None, flags=None, stack=None)
        npt.assert_array_equal(chan["coeff"][0], self.out[0]["coeff"][0])
        npt.assert_array_equal(par["b_eff"], self.out[1]["b_eff"])

    def test_optional_inputs(self):
        c0 = self.out[0]["coeff"][0]
        chan, par = self.call(flags="phase")
        self.assertNotIn("fbs_pos", par)
        chan, par = self.call(flags=["rays", "drift"])
        self.assertEqual(chan["coeff"][0].shape, (2, 1, self.n_path))
        self.assertEqual(chan["path_gain"][0].shape, (self.n_path,))
        self.assertEqual(chan["fbs_pos"][0].shape, (3, self.n_path))
        self.assertEqual(par["tap"].size, self.n_path)
        self.assertNotIn("n_ray_tap", par)
        chan = self.call(i_freq=1)[0]
        npt.assert_array_equal(chan["center_freq"], FC[1])
        self.assertGreater(np.max(np.abs(chan["coeff"][0] - c0)), 1e-9)
        rx2 = np.hstack([RX, RX + [[1.0], [0.0], [0.0]]])
        chan = self.call(tx_pos=TX, rx_pos=rx2)[0]
        self.assertEqual(len(chan["coeff"]), 2)
        npt.assert_allclose(chan["coeff"][0], c0, atol=1e-12, rtol=0)
        par = gbsm.channel(self.tx, self.rx, self.rays, rx_pos=rx2, link_gain_dB=[-90.0, -80.0])[1]
        npt.assert_array_equal(par["link_gain_dB"], [-90.0, -80.0])
        self.assertTrue(par["ratio"][1] > 0 and par["ratio"][0] == 0)
        chan = self.call(tx_orientation=np.array([[0.0], [0.0], [1.0]]), rx_orientation=[[0.0], [0.5], [0.0]])[0]
        npt.assert_array_equal(chan["tx_orientation"], [[0.0], [0.0], [1.0]])
        self.assertGreater(np.max(np.abs(chan["coeff"][0] - c0)), 1e-9)
        chan = self.call(kf_ratio=[0.0])[0]
        self.assertGreater(np.max(np.abs(chan["coeff"][0] - c0)), 1e-9)
        chan = self.call(flags=["absolute"])[0]
        npt.assert_allclose(chan["delay"][0] - self.out[0]["delay"][0], np.linalg.norm(RX - TX) / 299792458,
                            atol=1e-15, rtol=0)
        r60 = dict(self.rays, center_freq=np.array([3.5e9, 60e9]))  # oxygen absorption needs > 52 GHz
        g0 = gbsm.channel(self.tx, self.rx, r60, flags="rays", i_freq=1, link_gain_dB=[-90.0])[0]["path_gain"][0]
        g1 = gbsm.channel(self.tx, self.rx, r60, i_freq=1, flags=["rays", "oxygen"], link_gain_dB=[-90.0])[0]
        self.assertTrue(np.all(g1["path_gain"][0] < g0))

    def test_ray_loss(self):
        n_ray = self.rays["path_type"].size
        c0 = self.call(flags="rays")[0]
        L = np.zeros((n_ray, 1))
        L[0] = 20.0                                                              # the LOS ray
        c1 = self.call(flags="rays", ray_loss_dB=L)[0]
        npt.assert_allclose(c1["coeff"][0][:, :, 0], 0.1 * c0["coeff"][0][:, :, 0], rtol=0, atol=1e-12 * np.abs(c0["coeff"][0]).max())
        npt.assert_array_equal(c1["coeff"][0][:, :, 1:], c0["coeff"][0][:, :, 1:])
        npt.assert_array_equal(self.call(ray_loss_dB=None)[0]["coeff"][0], self.out[0]["coeff"][0])
        with self.assertRaises(ValueError) as ctx:
            self.call(ray_loss_dB=np.zeros((n_ray + 1, 1)))
        self.assertIn("Input 'ray_loss_dB' must have", str(ctx.exception))
        # Per snapshot in "drift": Inf on the LOS ray in snapshot 1 only
        rx2 = np.column_stack([RX[:, 0], RX[:, 0] + [0.5, 0.0, 0.0]])
        L2 = np.zeros((n_ray, 2))
        L2[0, 1] = np.inf
        d0 = self.call(flags=["rays", "drift"], rx_pos=rx2)[0]
        d1 = self.call(flags=["rays", "drift"], rx_pos=rx2, ray_loss_dB=L2)[0]
        npt.assert_allclose(d1["coeff"][0], d0["coeff"][0], rtol=1e-14, atol=0)
        npt.assert_array_equal(d1["coeff"][1][:, :, 0], 0.0)
        L2[1, 0] = np.nan
        with self.assertRaises(ValueError):
            self.call(rx_pos=rx2, ray_loss_dB=L2)

    def test_stack(self):
        rx2 = np.hstack([RX, RX + [[1.0], [0.0], [0.0]]])
        c0 = self.call(rx_pos=rx2)[0]
        c1 = self.call(rx_pos=rx2, stack=True)[0]
        with self.assertRaises(TypeError):  # optional arguments are keyword-only
            gbsm.channel(self.tx, self.rx, self.rays, "auto", link_gain_dB=[-90.0])
        self.assertIsInstance(c1["coeff"], np.ndarray)
        self.assertEqual(c1["coeff"].shape, (2, 1, self.taps.size, 2))
        npt.assert_array_equal(c1["coeff"][..., 1], c0["coeff"][1])
        npt.assert_array_equal(c1["delay"][..., 0], c0["delay"][0])

    def test_array_handling(self):
        d = dict(self.rays, polmat=np.ascontiguousarray(self.rays["polmat"]), tap=self.rays["tap"].astype(np.int32))
        chan = gbsm.channel(self.tx, self.rx, d, tx_pos=np.asfortranarray(TX), rx_pos=RX.astype(np.float32),
                            link_gain_dB=np.array([-90], dtype=np.float32))[0]
        npt.assert_array_equal(chan["coeff"][0], self.out[0]["coeff"][0])

    def test_inputs_not_modified(self):
        rays = {k: np.copy(v) for k, v in self.rays.items()}
        tx = {k: np.copy(v) for k, v in self.tx.items()}
        gain = np.array([-90.0])
        gbsm.channel(self.tx, self.rx, self.rays, rx_pos=RX, link_gain_dB=gain)
        for k, v in rays.items():
            npt.assert_array_equal(self.rays[k], v)
        for k, v in tx.items():
            npt.assert_array_equal(self.tx[k], v)
        npt.assert_array_equal(gain, [-90.0])

    def test_errors(self):
        with self.assertRaises(ValueError) as ctx:
            self.call(i_freq=2)
        self.assertIn("Input 'i_freq' is out of range for 2 frequencies.", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:
            self.call(rx_pos=RX[:2])
        self.assertIn("Input 'rx_pos' must have 3 rows.", str(ctx.exception))
        npt.assert_array_equal(self.call(rx_pos=np.empty(0))[0]["coeff"][0], self.out[0]["coeff"][0])  # empty: omitted
        with self.assertRaises(ValueError) as ctx:
            self.call(flags=["phase", "drift"])
        self.assertIn("Flags 'phase' and 'drift' cannot be combined.", str(ctx.exception))
        bad = dict(self.tx, e_theta=self.tx["e_theta"][:, :2])
        with self.assertRaises(ValueError) as ctx:
            gbsm.channel(bad, self.rx, self.rays)
        self.assertIn("Input 'tx_array' is not valid: ", str(ctx.exception))
        with self.assertRaises(TypeError):
            self.call(stack=2.5)
        with self.assertRaises(TypeError):
            gbsm.channel(self.tx, self.rx)
        with self.assertRaises(TypeError):
            self.call(foo=1)



    def test_vis_region(self):
        # Ray dict with visibility regions (TR 38.901 clause 7.6.14.1.3) at a Tx panel of 4 x 4 elements: a region that
        # covers the array changes nothing, a corner region changes the coefficients
        panel = quadriga_lib.arrayant.generate_antenna("3gpp", 10.0, center_freq=3.5e9, panel=(4, 4))
        n_ray = self.rays["delay"].size
        full = dict(self.rays, vis_region=np.ones((4, n_ray, 2)))
        corner = dict(self.rays, vis_region=np.tile(np.array([[1.5], [1.0], [0.3], [0.3]]), (1, n_ray))[:, :, None].repeat(2, 2))
        c0 = gbsm.channel(panel, self.rx, self.rays, link_gain_dB=np.array([-90.0]))[0]["coeff"][0]
        c1 = gbsm.channel(panel, self.rx, full, link_gain_dB=np.array([-90.0]))[0]["coeff"][0]
        c2 = gbsm.channel(panel, self.rx, corner, link_gain_dB=np.array([-90.0]))[0]["coeff"][0]
        npt.assert_allclose(c1, c0, atol=1e-14)
        self.assertGreater(np.max(np.abs(c2 - c0)), 1e-3 * np.max(np.abs(c0)))
        with self.assertRaises(ValueError):  # wrong size
            gbsm.channel(panel, self.rx, dict(self.rays, vis_region=np.ones((4, n_ray, 1))),
                         link_gain_dB=np.array([-90.0]))


if __name__ == "__main__":
    unittest.main()
