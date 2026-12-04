# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.

# Python interface test for quadriga_lib.gbsm.draw.
# Scope: argument and output handling, set types and set index, floor IDs, defaults, error paths.
# Physics validation lives in the Catch2 suite (test_gbsm_phases_lsf.cpp, _cluster.cpp, _ray.cpp).

import sys
import os
import unittest
from math import erfc, sqrt
import numpy as np
import numpy.testing as npt

# Append the directory containing the package to sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
package_path = os.path.join(current_dir, "../../lib")
if package_path not in sys.path:
    sys.path.append(package_path)

import quadriga_lib

CONF_DIR = os.path.join(current_dir, "../../data/config")
SWAP = [0, 1, 2, 4, 3, 6, 5, 7, 8, 9, 10]  # "lsf": ASD <-> ASA, ESD <-> ESA

class test_lsf(unittest.TestCase):

    def setUp(self):
        # Phases of a scenario with distinct decorrelation distances, 5 links
        self.scenpar = {"DS_lambda": 10.0, "AS_D_lambda": 18.0, "AS_A_lambda": 15.0,
                        "ES_D_lambda": 12.0, "ES_A_lambda": 8.0}
        self.phase = quadriga_lib.gbsm.init(self.scenpar, "lsf", seed=7)
        self.rx_pos = np.array([[0.0, 0.0, 1.5], [20.0, 5.0, 1.5], [45.0, -10.0, 3.0], [80.0, 30.0, 1.5],
                                [3.0, 4.0, 10.0]]).T
        self.tx_pos = np.array([[10.0, 10.0, 25.0]]).T
        self.rnd = quadriga_lib.gbsm.draw(self.scenpar, "lsf", self.tx_pos, self.rx_pos, self.phase)
        self.fl = np.array([0, 1, 0, 2, 1])
        self.rf = quadriga_lib.gbsm.draw(self.scenpar, "lsf", self.tx_pos, self.rx_pos, self.phase, floor_id=self.fl)

    def test_basic_call(self):
        rnd = self.rnd
        self.assertIsInstance(rnd, np.ndarray)
        self.assertEqual(rnd.shape, (5, 11))
        self.assertEqual(rnd.dtype, np.float64)
        self.assertTrue(np.all((rnd[:, 9:] > 0) & (rnd[:, 9:] < 1)))  # Uniform columns
        self.assertTrue(np.max(np.abs(rnd[:, :9])) < 6 and np.std(rnd) > 0.1)

        # Column 0 is the DS field (10 m) of slice 0 at the Rx positions projected on the x-y plane;
        # gbsm.draw may evaluate sin/cos in single precision (AVX2 kernel)
        freq = quadriga_lib.sos.preset("Comb256", 10.0)[0]
        pos_xy = np.column_stack([self.rx_pos[:2, :].T, np.zeros(5)])
        ref = quadriga_lib.sos.val(freq, self.phase[:, 0, 0], pos_xy)
        npt.assert_allclose(rnd[:, 0], ref.ravel(), atol=1e-5, rtol=0)

        # Single mobility: the values do not depend on tx_pos; one link alone gives its row
        npt.assert_array_equal(quadriga_lib.gbsm.draw(self.scenpar, "lsf", np.zeros((3, 1)), self.rx_pos, self.phase),
                               rnd)
        npt.assert_array_equal(quadriga_lib.gbsm.draw(self.scenpar, "lsf", self.tx_pos.ravel(), self.rx_pos, self.phase),
                               rnd)  # (3,) Tx equals (3, 1)
        r3 = quadriga_lib.gbsm.draw(self.scenpar, "lsf", self.tx_pos, self.rx_pos[:, 2:3], self.phase)
        npt.assert_allclose(r3, rnd[2:3], atol=1e-12, rtol=0)

    def test_keyword_arguments(self):
        rk = quadriga_lib.gbsm.draw(scenpar=self.scenpar, set_type="lsf", phase=self.phase, tx_pos=self.tx_pos,
                                    rx_pos=self.rx_pos, preset="Comb256", floor_id=self.fl, dual_mobility=False,
                                    horizontal=True)
        npt.assert_array_equal(rk, self.rf)
        rp = quadriga_lib.gbsm.draw(self.scenpar, "lsf", self.tx_pos, self.rx_pos, self.phase, preset="Comb256",
                                    floor_id=self.fl, dual_mobility=False, horizontal=True)
        npt.assert_array_equal(rp, self.rf)

    def test_floor_id(self):
        f = quadriga_lib.gbsm.draw
        args = (self.scenpar, "lsf", self.tx_pos, self.rx_pos, self.phase)
        npt.assert_array_equal(f(*args, floor_id=None), self.rnd)
        npt.assert_array_equal(f(*args, floor_id=np.zeros(5)), self.rnd)
        npt.assert_array_equal(f(*args, floor_id=[]), self.rnd)  # empty = all on floor 0
        rf = self.rf
        npt.assert_array_equal(rf[[0, 2]], self.rnd[[0, 2]])  # floor 0 unchanged
        self.assertTrue(np.all(np.max(np.abs(rf[[1, 3, 4]] - self.rnd[[1, 3, 4]]), axis=1) > 1e-3))

        # Floor IDs start at 0 (no index shift): floor 1 adds the offsets 2·pi·n/256 to the phases
        phase_1 = self.phase + (2 * np.pi * np.arange(256) / 256)[:, None, None]
        r1 = f(self.scenpar, "lsf", self.tx_pos, self.rx_pos[:, [1, 4]], phase_1)
        npt.assert_allclose(r1, rf[[1, 4]], atol=1e-10, rtol=0)

        # Integer and float types of floor_id
        npt.assert_array_equal(f(*args, floor_id=self.fl.astype(np.float64)), rf)
        npt.assert_array_equal(f(*args, floor_id=self.fl.astype(np.uint8)), rf)
        npt.assert_array_equal(f(*args, floor_id=self.fl.astype(np.uint64)), rf)
        npt.assert_array_equal(f(*args, floor_id=self.fl.astype(np.float32)), rf)
        npt.assert_array_equal(f(*args, floor_id=self.fl.tolist()), rf)
        npt.assert_array_equal(f(*args, floor_id=self.fl.reshape(1, 5)), rf)

        # The largest ID is 2^32 - 1 (32-bit labels)
        big = np.array([2**32 - 1, 1, 0, 2, 1], dtype=np.int64)
        self.assertEqual(f(*args, floor_id=big).shape, (5, 11))

    def test_dual_mobility(self):
        f = quadriga_lib.gbsm.draw
        tx_d = np.array([[5.0, 5.0, 1.5], [30.0, 0.0, 1.5], [40.0, -20.0, 1.5], [60.0, 10.0, 1.5], [0.0, 9.0, 1.5]]).T
        rd = f(self.scenpar, "lsf", tx_d, self.rx_pos, self.phase, floor_id=None, dual_mobility=True)
        self.assertGreater(np.max(np.abs(rd - self.rnd)), 1e-3)
        rs = f(self.scenpar, "lsf", self.rx_pos, tx_d, self.phase, floor_id=None, dual_mobility=True)
        npt.assert_array_equal(rs, rd[:, SWAP])  # columns 3/4 and 5/6 swapped
        npt.assert_array_equal(f(self.scenpar, "lsf", tx_d, self.rx_pos, self.phase, dual_mobility=False), self.rnd)

    def test_flags(self):
        f = quadriga_lib.gbsm.draw
        args = (self.scenpar, "lsf", self.tx_pos, self.rx_pos, self.phase)
        npt.assert_array_equal(f(*args, floor_id=None, dual_mobility=None, preset="Comb256", horizontal=None),
                               self.rnd)  # None selects the default
        npt.assert_array_equal(f(*args, dual_mobility=np.bool_(False), horizontal=np.bool_(True)), self.rnd)
        for name in ("dual_mobility", "horizontal"):
            for bad in (2.5, 0, "no"):
                with self.assertRaises(TypeError) as ctx:
                    f(*args, **{name: bad})
                self.assertIn(f"'{name}'", str(ctx.exception))

    def test_horizontal_and_preset(self):
        f = quadriga_lib.gbsm.draw
        rx_z = self.rx_pos.copy()
        rx_z[2, :] += [0.0, 5.0, 10.0, 2.0, 7.0]
        npt.assert_array_equal(f(self.scenpar, "lsf", self.tx_pos, rx_z, self.phase), self.rnd)  # 2D: z not used
        r3 = f(self.scenpar, "lsf", self.tx_pos, self.rx_pos, self.phase, horizontal=False)
        r3z = f(self.scenpar, "lsf", self.tx_pos, rx_z, self.phase, horizontal=False)
        self.assertGreater(np.max(np.abs(r3z - r3)), 1e-3)  # 3D: z is used
        phase_c = quadriga_lib.gbsm.init(self.scenpar, "lsf", seed=7, preset="Comb1024")
        rc = f(self.scenpar, "lsf", self.tx_pos, self.rx_pos, phase_c, preset="Comb1024")
        self.assertEqual(rc.shape, (5, 11))
        self.assertGreater(np.max(np.abs(rc - self.rnd)), 1e-3)

    def test_scenpar(self):
        f = quadriga_lib.gbsm.draw
        sp2 = dict(self.scenpar)
        sp2["DS_lambda"] = 50.0
        r2 = f(sp2, "lsf", self.tx_pos, self.rx_pos, self.phase)
        self.assertGreater(np.max(np.abs(r2[:, 0] - self.rnd[:, 0])), 1e-3)
        npt.assert_array_equal(r2[:, 1:], self.rnd[:, 1:])
        sv = quadriga_lib.gbsm.scenpar_validate(self.scenpar)[0]  # complete dict
        npt.assert_array_equal(f(sv, "lsf", self.tx_pos, self.rx_pos, self.phase), self.rnd)
        rn = f(None, "lsf", self.tx_pos, self.rx_pos, self.phase)  # all defaults
        self.assertGreater(np.max(np.abs(rn[:, 0] - self.rnd[:, 0])), 1e-3)

    def test_array_layout_and_dtype(self):
        f = quadriga_lib.gbsm.draw
        npt.assert_array_equal(f(self.scenpar, "lsf", self.tx_pos, np.asfortranarray(self.rx_pos), self.phase),
                               self.rnd)
        npt.assert_array_equal(f(self.scenpar, "lsf", self.tx_pos, np.ascontiguousarray(self.rx_pos), self.phase),
                               self.rnd)
        big = np.zeros((6, 10))
        big[::2, ::2] = self.rx_pos
        npt.assert_array_equal(f(self.scenpar, "lsf", self.tx_pos, big[::2, ::2], self.phase), self.rnd)
        npt.assert_array_equal(f(self.scenpar, "lsf", self.tx_pos, self.rx_pos, np.ascontiguousarray(self.phase)),
                               self.rnd)
        rt = f(self.scenpar, "lsf", self.tx_pos.astype(np.float32), self.rx_pos.astype(np.float32), self.phase)
        npt.assert_allclose(rt, self.rnd, rtol=0, atol=1e-6)  # float32 positions
        rp = f(self.scenpar, "lsf", self.tx_pos, self.rx_pos, self.phase.astype(np.float32))
        npt.assert_allclose(rp, self.rnd, atol=1e-4, rtol=0)  # phases rounded to float32

    def test_rotation(self):
        f = quadriga_lib.gbsm.draw
        rot = quadriga_lib.gbsm.init(self.scenpar, "lsf", seed=7, rotate=True)[1]
        args = (self.scenpar, "lsf", self.tx_pos, self.rx_pos, self.phase)
        # 3D mode: the rotation turns the frequencies, the same as turning the positions by rotation.T
        ra = f(*args, rotation=rot, horizontal=False)
        rb = f(self.scenpar, "lsf", rot.T @ self.tx_pos, rot.T @ self.rx_pos, self.phase, horizontal=False)
        npt.assert_allclose(ra, rb, atol=2e-5, rtol=0)
        npt.assert_array_equal(f(*args, rotation=None), self.rnd)
        npt.assert_array_equal(f(*args, rotation=np.zeros((0, 0))), self.rnd)
        self.assertGreater(np.max(np.abs(f(*args, rotation=rot) - self.rnd)), 1e-3)
        npt.assert_array_equal(f(*args, rotation=rot.astype(np.float32)).shape, (5, 11))
        with self.assertRaises(ValueError) as ctx:  # C++
            f(*args, rotation=2.0 * np.eye(3))
        self.assertIn("Input 'rotation' must be orthogonal", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:  # C++
            f(*args, rotation=np.eye(2))
        self.assertIn("Input 'rotation' must be a finite 3x3 matrix or empty.", str(ctx.exception))

    def test_zero_links(self):
        r0 = quadriga_lib.gbsm.draw(self.scenpar, "lsf", self.tx_pos, np.zeros((3, 0)), self.phase)
        self.assertEqual(r0.shape, (0, 11))
        npt.assert_array_equal(quadriga_lib.gbsm.draw(self.scenpar, "lsf", self.tx_pos, np.empty(0), self.phase), r0)
        self.assertEqual(r0.dtype, np.float64)

    def test_inputs_not_modified(self):
        rx, ph, fl = self.rx_pos.copy(), self.phase.copy(), self.fl.copy()
        quadriga_lib.gbsm.draw(self.scenpar, "lsf", self.tx_pos, self.rx_pos, self.phase, floor_id=self.fl,
                               dual_mobility=True)
        npt.assert_array_equal(self.rx_pos, rx)
        npt.assert_array_equal(self.phase, ph)
        npt.assert_array_equal(self.fl, fl)

    def test_errors(self):
        f = quadriga_lib.gbsm.draw
        args = (self.scenpar, "lsf", self.tx_pos, self.rx_pos, self.phase)
        for bad in ([0, -1, 0, 0, 0], [0, 1.5, 0, 0, 0], [0, np.nan, 0, 0, 0], [0, 2.0**32, 0, 0, 0],
                    np.array([0, 2**32, 0, 0, 0], dtype=np.int64)):  # wrapper
            with self.assertRaises(ValueError) as ctx:
                f(*args, floor_id=bad)
            self.assertIn("Input 'floor_id' must contain integers from 0 to 4294967295.", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:  # C++
            f(self.scenpar, "lsf", self.tx_pos, self.rx_pos, self.phase[:, :10, :])
        self.assertIn("Input 'phase' must have size [256, 11, 2] for preset 'Comb256'.", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:  # C++
            f(*args, preset="Comb1024")
        self.assertIn("Input 'phase' must have size [1024, 11, 2] for preset 'Comb1024'.", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:  # C++
            f(*args, floor_id=[0, 1])
        self.assertIn("Number of elements in 'floor_id' does not match", str(ctx.exception))
        msg3d = "Input 'floor_id' cannot be used with 'horizontal = false': in 3D mode the height separates the floors."
        for fl in (self.fl, np.zeros(5)):  # C++: 3D mode, also with all IDs 0
            with self.assertRaises(ValueError) as ctx:
                f(*args, floor_id=fl, horizontal=False)
            self.assertIn(msg3d, str(ctx.exception))
        self.assertEqual(f(*args, floor_id=None, horizontal=False).shape, (5, 11))
        with self.assertRaises(ValueError) as ctx:  # C++
            f(self.scenpar, "lsf", self.tx_pos[:2, :], self.rx_pos, self.phase)
        self.assertIn("Input 'tx_pos' must have 3 rows.", str(ctx.exception))
        with self.assertRaises(TypeError):
            f(self.scenpar, "lsf", self.phase, self.tx_pos)
        with self.assertRaises(TypeError):
            f(*args, foo=1)
        with self.assertRaises(TypeError):
            f(self.scenpar, "lsf", self.tx_pos, self.rx_pos, None)  # mandatory array as None


class test_cluster(unittest.TestCase):

    def setUp(self):
        # UMi LOS file (N = 12, SC_lambda = 12 m), shared and per-frequency phases, 5 links
        self.sp = quadriga_lib.gbsm.conf_file_read(os.path.join(CONF_DIR, "3GPP_38.901_v19_UMi_LOS.conf"))[0]
        self.N = int(self.sp["NumClusters"]) - 1
        self.phase = quadriga_lib.gbsm.init(self.sp, "cluster", seed=7)
        self.phase_f = quadriga_lib.gbsm.init(self.sp, "cluster", seed=7, set_id=0)
        self.rx_pos = np.array([[0.0, 0.0, 1.5], [20.0, 5.0, 1.5], [45.0, -10.0, 3.0], [80.0, 30.0, 1.5],
                                [3.0, 4.0, 10.0]]).T
        self.tx_pos = np.array([[10.0, 10.0, 25.0]]).T
        self.rnd = quadriga_lib.gbsm.draw(self.sp, "cluster", self.tx_pos, self.rx_pos, self.phase)
        self.fl = np.array([0, 1, 0, 2, 1])

    def test_basic_call(self):
        rnd, N = self.rnd, self.N
        self.assertIsInstance(rnd, np.ndarray)
        self.assertEqual(rnd.shape, (5, 9 * N))
        self.assertEqual(rnd.dtype, np.float64)
        self.assertTrue(np.all((rnd[:, :N] > 0) & (rnd[:, :N] < 1)))  # Uniform delay block
        self.assertTrue(np.max(np.abs(rnd[:, N:])) < 6 and np.std(rnd) > 0.1)

        # Column N (sign of AOD, cluster 0) is the field of slice 0 at the Rx positions projected on the x-y plane,
        # column 0 its uniform map; gbsm.draw may evaluate sin/cos in single precision (AVX2 kernel)
        freq = quadriga_lib.sos.preset("Comb256", self.sp["SC_lambda"])[0]
        pos_xy = np.column_stack([self.rx_pos[:2, :].T, np.zeros(5)])
        ref = quadriga_lib.sos.val(freq, self.phase[:, N, 0], pos_xy).ravel()
        npt.assert_allclose(rnd[:, N], ref, atol=1e-5, rtol=0)
        ref = quadriga_lib.sos.val(freq, self.phase[:, 0, 0], pos_xy).ravel()
        npt.assert_allclose(rnd[:, 0], [0.5 * erfc(-x / sqrt(2)) for x in ref], atol=1e-5, rtol=0)

        # Single mobility: the values do not depend on tx_pos
        npt.assert_array_equal(quadriga_lib.gbsm.draw(self.sp, "cluster", np.zeros((3, 1)), self.rx_pos, self.phase),
                               rnd)

    def test_keyword_arguments(self):
        rk = quadriga_lib.gbsm.draw(scenpar=self.sp, set_type="cluster", phase=self.phase_f, tx_pos=self.tx_pos,
                                    rx_pos=self.rx_pos, set_id=0, preset="Comb256", floor_id=self.fl,
                                    dual_mobility=False, horizontal=True)
        rp = quadriga_lib.gbsm.draw(self.sp, "cluster", self.tx_pos, self.rx_pos, self.phase_f, set_id=0,
                                    preset="Comb256", floor_id=self.fl,
                                    dual_mobility=False, horizontal=True)
        npt.assert_array_equal(rk, rp)
        self.assertEqual(rk.shape, (5, self.N))

    def test_set_id(self):
        f = quadriga_lib.gbsm.draw
        args = (self.sp, "cluster", self.tx_pos, self.rx_pos, self.phase_f)
        rf = f(*args, set_id=0)
        self.assertEqual(rf.shape, (5, self.N))
        self.assertTrue(np.any(rf < 0))  # Normal shadowing values
        npt.assert_array_equal(f(*args, set_id=3), rf)  # same set type
        npt.assert_array_equal(f(self.sp, "cluster", self.tx_pos, self.rx_pos, self.phase, set_id=-1), self.rnd)

    def test_floor_id(self):
        f = quadriga_lib.gbsm.draw
        args = (self.sp, "cluster", self.tx_pos, self.rx_pos, self.phase)
        npt.assert_array_equal(f(*args, floor_id=None), self.rnd)
        npt.assert_array_equal(f(*args, floor_id=np.zeros(5)), self.rnd)
        rl = f(*args, floor_id=self.fl)
        npt.assert_array_equal(rl[[0, 2]], self.rnd[[0, 2]])  # floor 0 unchanged
        self.assertTrue(np.all(np.max(np.abs(rl[[1, 3, 4]] - self.rnd[[1, 3, 4]]), axis=1) > 1e-3))
        npt.assert_array_equal(f(*args, floor_id=self.fl.astype(np.float32)), rl)
        npt.assert_array_equal(f(*args, floor_id=list(self.fl)), rl)

    def test_flags(self):
        f = quadriga_lib.gbsm.draw
        tx_d = np.array([[5.0, 5.0, 1.5], [30.0, 0.0, 1.5], [40.0, -20.0, 1.5], [60.0, 10.0, 1.5], [0.0, 9.0, 1.5]]).T
        rd = f(self.sp, "cluster", tx_d, self.rx_pos, self.phase, set_id=-1, floor_id=None, dual_mobility=True)
        self.assertTrue(np.max(np.abs(rd - self.rnd)) > 1e-3)
        blk = np.array([0, 2, 1, 4, 3, 6, 5, 8, 7])
        swap = (blk[:, None] * self.N + np.arange(self.N)[None, :]).ravel()
        npt.assert_array_equal(f(self.sp, "cluster", self.rx_pos, tx_d, self.phase, set_id=-1, floor_id=None,
                                 dual_mobility=True), rd[:, swap])
        npt.assert_array_equal(f(self.sp, "cluster", tx_d, self.rx_pos, self.phase, set_id=-1, floor_id=None,
                                 dual_mobility=None), self.rnd)
        rx_z = self.rx_pos.copy()
        rx_z[2, :] += np.array([0.0, 5.0, 10.0, 2.0, 7.0])
        npt.assert_array_equal(f(self.sp, "cluster", self.tx_pos, rx_z, self.phase), self.rnd)  # 2D: z not used
        r3 = f(self.sp, "cluster", self.tx_pos, self.rx_pos, self.phase, horizontal=False)
        r3z = f(self.sp, "cluster", self.tx_pos, rx_z, self.phase, horizontal=False)
        self.assertTrue(np.max(np.abs(r3z - r3)) > 1e-3)
        npt.assert_array_equal(f(self.sp, "cluster", self.tx_pos, self.rx_pos, self.phase, horizontal=None), self.rnd)
        with self.assertRaises(TypeError) as ctx:
            f(self.sp, "cluster", self.tx_pos, self.rx_pos, self.phase, dual_mobility=2.5)
        self.assertIn("dual_mobility", str(ctx.exception))
        with self.assertRaises(TypeError):
            f(self.sp, "cluster", self.tx_pos, self.rx_pos, self.phase, horizontal=1)

    def test_preset_and_scenpar(self):
        f = quadriga_lib.gbsm.draw
        pc = quadriga_lib.gbsm.init(self.sp, "cluster", seed=7, set_id=-1, preset="Comb1024")
        rc = f(self.sp, "cluster", self.tx_pos, self.rx_pos, pc, preset="Comb1024")
        self.assertEqual(rc.shape, (5, 9 * self.N))
        self.assertTrue(np.max(np.abs(rc - self.rnd)) > 1e-3)
        sp0 = {"NumClusters": 1, "NumClusters_min": 1}  # N = 0: empty set, any empty phase
        self.assertEqual(f(sp0, "cluster", self.tx_pos, self.rx_pos, np.zeros((0, 0, 0))).shape, (5, 0))

    def test_zero_links(self):
        r0 = quadriga_lib.gbsm.draw(self.sp, "cluster", self.tx_pos, np.zeros((3, 0)), self.phase)
        self.assertEqual(r0.shape, (0, 9 * self.N))

    def test_memory_layout_and_dtype(self):
        f = quadriga_lib.gbsm.draw
        npt.assert_array_equal(f(self.sp, "cluster", np.asfortranarray(self.tx_pos), np.asfortranarray(self.rx_pos),
                                 np.asfortranarray(self.phase)), self.rnd)
        big = np.zeros((6, 10))
        big[::2, ::2] = self.rx_pos
        npt.assert_array_equal(f(self.sp, "cluster", self.tx_pos, big[::2, ::2], self.phase), self.rnd)  # strided view
        npt.assert_allclose(f(self.sp, "cluster", self.tx_pos.astype(np.float32), self.rx_pos.astype(np.float32),
                              self.phase), self.rnd, rtol=0, atol=1e-6)  # float32 positions
        rx0, ph0 = self.rx_pos.copy(), self.phase.copy()
        f(self.sp, "cluster", self.tx_pos, self.rx_pos, self.phase, set_id=-1, floor_id=self.fl)
        npt.assert_array_equal(self.rx_pos, rx0)
        npt.assert_array_equal(self.phase, ph0)

    def test_errors(self):
        f = quadriga_lib.gbsm.draw
        args = (self.sp, "cluster", self.tx_pos, self.rx_pos, self.phase)
        with self.assertRaises(ValueError) as ctx:
            f(*args, set_id=-1, floor_id=np.array([0, -1, 0, 0, 0]))
        self.assertIn("Input 'floor_id' must contain integers from 0 to 4294967295.", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:
            f(*args, set_id=-2)
        self.assertIn("Input 'set_id' must be >= -1.", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:
            f(self.sp, "cluster", self.tx_pos, self.rx_pos, self.phase_f)
        self.assertIn("Input 'phase' must have size [256, 108, 2] for preset 'Comb256' and this set.",
                      str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:
            f(self.sp, "cluster", self.tx_pos[:2, :], self.rx_pos, self.phase)
        self.assertIn("Input 'tx_pos' must have 3 rows.", str(ctx.exception))
        with self.assertRaises(TypeError):
            f(self.sp, "cluster", self.phase, self.tx_pos)
        with self.assertRaises(TypeError):
            f(*args, unknown=1)
        with self.assertRaises(TypeError):
            f(self.sp, "cluster", self.tx_pos, self.rx_pos, None)


class test_set_types(unittest.TestCase):

    def setUp(self):
        self.sp = {"DS_lambda": 10.0}
        self.rx_pos = np.array([[0.0, 0.0, 1.5], [20.0, 5.0, 1.5], [45.0, -10.0, 3.0]]).T
        self.tx_pos = np.array([[10.0, 10.0, 25.0]]).T

    def test_set_type_set_id_and_center_freq(self):
        f = quadriga_lib.gbsm.draw
        ph = quadriga_lib.gbsm.init(self.sp, "lsf", seed=7)
        r = f(self.sp, "lsf", self.tx_pos, self.rx_pos, ph)
        npt.assert_array_equal(f(self.sp, "lsf", self.tx_pos, self.rx_pos, ph, set_id=5),
                               r)  # set_id is ignored for "lsf"
        npt.assert_array_equal(f(self.sp, "lsf", self.tx_pos, self.rx_pos, ph, center_freq=[-1.0, np.nan]), r)
        pc = quadriga_lib.gbsm.init(self.sp, "cluster", seed=7)
        rc = f(self.sp, "cluster", self.tx_pos, self.rx_pos, pc)
        npt.assert_array_equal(f(self.sp, "cluster", self.tx_pos, self.rx_pos, pc, center_freq=np.array([3.5e9])), rc)
        with self.assertRaises(ValueError) as ctx:
            f(self.sp, "rays", self.tx_pos, self.rx_pos, ph)
        self.assertIn("Input 'set_type' must be 'lsf', 'cluster' or 'ray'.", str(ctx.exception))

    def test_rotation_cluster_and_ray(self):
        # 3D mode: the rotation of each set turns its frequencies, the same as turning the positions by rotation.T
        f = quadriga_lib.gbsm.draw
        sr = {"NumClusters": 3, "NumClusters_min": 1, "NumSubPaths": 4, "SC_lambda": 15.0}
        sc = {"NumClusters": 5, "NumClusters_min": 1, "SC_lambda": 12.0}
        for st, sp, kw in (("cluster", sc, {}), ("ray", sr, {"center_freq": [3.5e9]})):
            ph, rot = quadriga_lib.gbsm.init(sp, st, seed=7, rotate=True)
            ra = f(sp, st, self.tx_pos, self.rx_pos, ph, rotation=rot, horizontal=False, **kw)
            rb = f(sp, st, rot.T @ self.tx_pos, rot.T @ self.rx_pos, ph, horizontal=False, **kw)
            npt.assert_allclose(ra, rb, atol=2e-5, rtol=0)
            r0 = f(sp, st, self.tx_pos, self.rx_pos, ph, horizontal=False, **kw)
            self.assertGreater(np.max(np.abs(ra - r0)), 1e-3)

    def test_ray(self):
        # (n_link, 14·N·M + N); center_freq is required by the ray sets; set k reads frequency k
        f = quadriga_lib.gbsm.draw
        sr = {"NumClusters": 3, "NumClusters_min": 1, "NumSubPaths": 4, "SC_lambda": 15.0, "PerClusterDS": 11.0,
              "PerClusterDS_gamma": -2.0, "PerClusterAS_A": 22.0}  # N = 2, M = 4
        n_link = self.rx_pos.shape[1]
        pr = quadriga_lib.gbsm.init(sr, "ray", seed=7)
        rr = f(sr, "ray", self.tx_pos, self.rx_pos, pr, center_freq=[3.5e9])
        self.assertEqual(rr.shape, (n_link, 114))
        self.assertTrue(np.all((rr[:, 106:] > 0) & (rr[:, 106:] < 1)))  # block 14, Uniform
        self.assertFalse(np.array_equal(f(sr, "ray", self.tx_pos, self.rx_pos, pr, center_freq=[28e9]), rr))
        with self.assertRaises(ValueError) as ctx:
            f(sr, "ray", self.tx_pos, self.rx_pos, pr)
        self.assertIn("Input 'center_freq' is required for the 'ray' sets.", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:
            f(sr, "ray", self.tx_pos, self.rx_pos, pr, center_freq=[np.nan])
        self.assertIn("Input 'center_freq' must be finite and > 0.", str(ctx.exception))
        pk = quadriga_lib.gbsm.init(sr, "ray", seed=7, set_id=1)
        rk = f(sr, "ray", self.tx_pos, self.rx_pos, pk, set_id=1, center_freq=[3.5e9, 6e9])  # k >= 0
        self.assertEqual(rk.shape, (n_link, 114))
        r2 = f(sr, "ray", self.tx_pos, self.rx_pos, pk, set_id=1, center_freq=[28e9, 6e9])  # frequency 1 only
        npt.assert_array_equal(r2, rk)
        with self.assertRaises(ValueError) as ctx:
            f(sr, "ray", self.tx_pos, self.rx_pos, pk, set_id=1, center_freq=[3.5e9])
        self.assertIn("Input 'set_id' must be below the number of frequencies in 'center_freq' for the 'ray' sets.",
                      str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
