# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.

# Python interface test for quadriga_lib.layout.set_grip.
# Scope: argument and output handling, index base, defaults, in/out split, error paths.
# The shares, the antennas and the orientations are tested in the Catch2 suite (test_set_grip.cpp).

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

import quadriga_lib as qd


def layout():
    return qd.layout.generate_layout("38.901_UMi", 1, [7e9], seed=1)  # 57 cells, one UT each


class test_set_grip(unittest.TestCase):

    def test_basic_call(self):
        L = layout()
        n = len(L["rx"]["name"])
        ori = L["rx"]["orientation"].copy()
        L2, grip = qd.layout.set_grip(L, {"res": 45, "locations": [1, 7, 3, 5]}, seed=3)
        self.assertEqual(grip.shape, (n,))
        self.assertTrue(np.all(grip <= 3))
        npt.assert_array_equal(L["rx"]["orientation"], ori)                  # the input stays unchanged
        npt.assert_array_equal(L2["rx"]["orientation"][2], ori[2])           # heading kept
        npt.assert_allclose(L2["rx"]["orientation"][1], np.radians([45, 45, 0, 90])[grip], atol=1e-14)
        npt.assert_allclose(L2["rx"]["orientation"][0], np.radians([0, 0, 45, 0])[grip], atol=1e-14)
        self.assertTrue(np.all(L2["rx"]["i_antenna"] > 0))
        _, again = qd.layout.set_grip(L, {"res": 45, "locations": [1, 7, 3, 5]}, seed=3)
        npt.assert_array_equal(again, grip)
        _, other = qd.layout.set_grip(L, {"res": 45, "locations": [1, 7, 3, 5]}, seed=4)
        self.assertTrue(np.any(other != grip))                               # the seed is used

    def test_optional_inputs(self):
        L = layout()
        L2, grip = qd.layout.set_grip(L, {"res": 45}, i_node=[0, 2], share=[0, 0, 1, 0], orientation=False, seed=1)
        npt.assert_array_equal(np.flatnonzero(grip), [0, 2])                 # 0-based nodes
        npt.assert_array_equal(grip[[0, 2]], [2, 2])
        npt.assert_array_equal(L2["rx"]["orientation"], L["rx"]["orientation"])
        L3, g3 = qd.layout.set_grip(L, {"res": 45}, i_node=1, share=np.array([0.0, 0.0, 0.0, 5.0]), seed=1)
        self.assertEqual(g3[1], 3)
        L4, g4 = qd.layout.set_grip(L)                                       # defaults: TR shares, layout seed
        L5, g5 = qd.layout.set_grip(L, None, share=[0.1, 0.522, 0.261, 0.117], orientation=True, seed=L["seed"])
        npt.assert_array_equal(g4, g5)
        npt.assert_array_equal(L4["rx"]["orientation"], L5["rx"]["orientation"])
        self.assertTrue(np.any(L4["rx"]["orientation"] != L["rx"]["orientation"]))

    def test_errors(self):
        L = layout()
        with self.assertRaisesRegex(ValueError, "must not hold 'grip'"):
            qd.layout.set_grip(L, {"grip": 1})
        with self.assertRaisesRegex(ValueError, "Input 'share' must have 4 entries"):
            qd.layout.set_grip(L, {"res": 45}, share=[1, 2])
        with self.assertRaisesRegex(ValueError, "Input 'i_node' has an index outside the nodes of the Rx side"):
            qd.layout.set_grip(L, {"res": 45}, i_node=1000)
        with self.assertRaises(TypeError):
            qd.layout.set_grip(L, {"res": 45}, seed=0.5)
        with self.assertRaisesRegex(ValueError, "must not hold 'center_freq'"):
            qd.layout.set_grip(L, {"center_freq": 7e9})
        L["unknown_key"] = 1
        with self.assertRaises(ValueError):
            qd.layout.set_grip(L, {"res": 45})
        qd.layout.set_grip(L, {"res": 45}, strict=False)


if __name__ == "__main__":
    unittest.main()
