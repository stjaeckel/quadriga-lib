# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.

# Python interface test for quadriga_lib.channel.reverse.
# Scope: dict and list inputs, one member of each kind, the round trip, stack, error paths.
# The reversal of every member is tested in the Catch2 suite (test_channel_reverse.cpp).

import sys
import os
import unittest
import numpy as np
import numpy.testing as npt

current_dir = os.path.dirname(os.path.abspath(__file__))
package_path = os.path.join(current_dir, "../../lib")
if package_path not in sys.path:
    sys.path.append(package_path)

import quadriga_lib


def channel():
    # 2 snapshots, 2 Rx and 3 Tx ports, 3 and 2 paths with 0, 2, 1 and 1, 3 interaction points
    rng = np.random.default_rng(3)
    n_path, n_int = [3, 2], [[0, 2, 1], [1, 3]]
    return {"name": "BS1_UT2",
            "tx_pos": rng.standard_normal((3, 2)), "rx_pos": rng.standard_normal((3, 1)),
            "tx_orientation": rng.standard_normal((3, 1)), "rx_orientation": rng.standard_normal((3, 2)),
            "coeff": [rng.standard_normal((2, 3, n)) + 1j * rng.standard_normal((2, 3, n)) for n in n_path],
            "delay": [rng.random((2, 3, n)) for n in n_path],
            "path_gain": [rng.random(n) for n in n_path],
            "polmat": [rng.standard_normal((8, n)) for n in n_path],
            "path_angles": [rng.standard_normal((n, 4)) for n in n_path],
            "fbs_pos": [rng.standard_normal((3, n)) for n in n_path],
            "lbs_pos": [rng.standard_normal((3, n)) for n in n_path],
            "n_interact": [np.array(m) for m in n_int],
            "interact_coord": [rng.standard_normal((3, sum(m))) for m in n_int],
            "center_freq": np.array([3.5e9])}


class test_case(unittest.TestCase):

    def test_members(self):
        c = channel()
        r = quadriga_lib.channel.reverse(c)
        self.assertIsInstance(r, dict)
        self.assertEqual(r["name"], "UT2_BS1")
        npt.assert_array_equal(r["tx_pos"], c["rx_pos"])
        npt.assert_array_equal(r["rx_orientation"], c["tx_orientation"])
        for s in range(2):
            npt.assert_array_equal(r["coeff"][s], c["coeff"][s].transpose(1, 0, 2))   # no conjugation
            npt.assert_array_equal(r["delay"][s], c["delay"][s].transpose(1, 0, 2))
            npt.assert_array_equal(r["path_gain"][s], c["path_gain"][s])
            npt.assert_array_equal(r["polmat"][s], c["polmat"][s][[0, 1, 4, 5, 2, 3, 6, 7], :])
            npt.assert_array_equal(r["path_angles"][s], c["path_angles"][s][:, [2, 3, 0, 1]])
            npt.assert_array_equal(r["fbs_pos"][s], c["lbs_pos"][s])
        npt.assert_array_equal(r["interact_coord"][1][:, 1:], c["interact_coord"][1][:, :0:-1])  # path 1: 3 points reversed
        npt.assert_array_equal(r["interact_coord"][1][:, 0], c["interact_coord"][1][:, 0])      # path 0: one point

        b = quadriga_lib.channel.reverse(r)                                          # twice gives the original
        self.assertEqual(b["name"], c["name"])
        for k in ("tx_pos", "rx_pos", "rx_orientation"):
            npt.assert_array_equal(b[k], c[k])
        for k in ("coeff", "polmat", "path_angles", "interact_coord"):
            for s in range(2):
                npt.assert_array_equal(b[k][s], c[k][s])

    def test_list_and_stack(self):
        c = channel()
        r = quadriga_lib.channel.reverse([c, c])
        self.assertIsInstance(r, list)
        self.assertEqual(len(r), 2)
        npt.assert_array_equal(r[1]["coeff"][0], c["coeff"][0].transpose(1, 0, 2))
        self.assertEqual(quadriga_lib.channel.reverse([]), [])
        s = quadriga_lib.channel.reverse(c, stack=True)
        self.assertEqual(s["coeff"].shape, (3, 2, 3, 2))                             # zero-padded to 3 paths
        npt.assert_array_equal(s["coeff"][:, :, :2, 1], c["coeff"][1].transpose(1, 0, 2))
        r = quadriga_lib.channel.reverse([c], stack=True)
        self.assertEqual(r[0]["delay"].shape, (3, 2, 3, 2))

        # The input is not changed, also stacked arrays that the reader uses without a copy
        kept = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in s.items()}
        b = quadriga_lib.channel.reverse(s, stack=True)
        for k, v in kept.items():
            if isinstance(v, np.ndarray):
                npt.assert_array_equal(s[k], v)
        npt.assert_array_equal(b["delay"][:, :, :, 0], c["delay"][0])

    def test_errors(self):
        c = channel()
        c["coeff"][1] = np.zeros((2, 2, 2), dtype=complex)                          # n_tx differs between snapshots
        with self.assertRaises(ValueError):
            quadriga_lib.channel.reverse(c)
        with self.assertRaisesRegex(ValueError, "^Entry 1: "):                       # the entry of a list
            quadriga_lib.channel.reverse([channel(), c])
        u = channel()
        u["foo"] = 1                                                                 # unknown key
        with self.assertRaises(ValueError):
            quadriga_lib.channel.reverse(u)
        with self.assertRaises(ValueError):
            quadriga_lib.channel.reverse(u, strict=True)
        self.assertNotIn("foo", quadriga_lib.channel.reverse(u, strict=False))
        with self.assertRaises(TypeError):
            quadriga_lib.channel.reverse(None)


if __name__ == "__main__":
    unittest.main()
