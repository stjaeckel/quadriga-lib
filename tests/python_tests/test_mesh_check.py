# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.

# Python interface test for quadriga_lib.RTtools.mesh_check.

import json
import os
import sys
import unittest
import numpy as np

# Append the directory containing your package to sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
package_path = os.path.join(current_dir, '../../lib')
if package_path not in sys.path:
    sys.path.append(package_path)

import quadriga_lib as qd


class test_case(unittest.TestCase):

    def setUp(self):
        # Two unit cubes that share a layer of 0.1 m, with the IDs 3 and 8
        a = qd.RTtools.cube([0.5, 0.5, 0.5])
        b = qd.RTtools.cube([0.5, 0.5, 0.5], None, [0.9, 0.25, 0.25])
        self.mesh = np.vstack([a, b])
        self.obj_ind = np.repeat([3, 8], 12)
        self.mtl_ind = np.repeat([1, 2], 12)

    def test_findings(self):
        f = qd.RTtools.mesh_check(self.mesh, self.obj_ind)
        self.assertIsInstance(f, list)
        self.assertEqual(len(f), 1)
        self.assertEqual(list(f[0]), ['type', 'obj', 'pos', 'size'])
        self.assertEqual(f[0]['type'], 'overlap')
        self.assertEqual(f[0]['obj'], [3, 8])
        self.assertTrue(all(type(x) is int for x in f[0]['obj']))
        self.assertTrue(all(type(x) is float for x in f[0]['pos']))
        self.assertAlmostEqual(f[0]['pos'][0], 0.45, delta=0.005)
        self.assertGreater(f[0]['size'], 0.095)
        self.assertLess(f[0]['size'], 0.1 + 1e-12)
        self.assertEqual(json.loads(json.dumps(f)), f)

        # Open and inside-out objects
        flipped = self.mesh[12:][:, [0, 1, 2, 6, 7, 8, 3, 4, 5]] + 5.0
        f = qd.RTtools.mesh_check(np.vstack([flipped, self.mesh[:10]]), np.repeat([0, 1], [12, 10]))
        self.assertEqual([(x['type'], x['obj'], x['size']) for x in f], [('open', [1], 0.0), ('inside_out', [0], 0.0)])

        # Three sheets at one place
        sheet = qd.RTtools.plane()
        n = sheet.shape[0]
        f = qd.RTtools.mesh_check(np.vstack([sheet] * 3), np.repeat([2, 5, 9], n), np.ones(3 * n, dtype=int), {'thk': [0.01]})
        self.assertEqual([(x['type'], x['obj'], x['size']) for x in f], [('sheets', [2, 5, 9], 0.0)])

    def test_inputs(self):
        check = qd.RTtools.mesh_check
        self.assertEqual(check(self.mesh[:12], self.obj_ind[:12]), [])
        self.assertEqual(check(self.mesh, self.obj_ind, tolerance=0.2), [])
        self.assertEqual(len(check(self.mesh, self.obj_ind, None, None)), 1)
        self.assertEqual(check(self.mesh, self.obj_ind, self.mtl_ind, {'thk': [0.0, 0.01]}), [])
        self.assertEqual(check(mesh=self.mesh, obj_ind=self.obj_ind.tolist(), mtl_ind=self.mtl_ind.tolist(),
                               mtl_prop={'thk': np.array([0.01, 0.0])}), [])
        self.assertEqual(len(check(self.mesh, self.obj_ind, self.mtl_ind, {'thk': [0.0, 0.0]})), 1)

        # Other types and memory orders; the inputs are not modified
        mesh, obj_ind = np.asfortranarray(self.mesh), self.obj_ind.astype(np.int32)
        for m in (mesh, mesh.astype(np.float32), self.mesh.tolist()):
            m0 = np.array(m)
            self.assertEqual([x['obj'] for x in check(m, obj_ind)], [[3, 8]])
            np.testing.assert_array_equal(np.array(m), m0)
        np.testing.assert_array_equal(obj_ind, self.obj_ind)

        with self.assertRaisesRegex(ValueError, "'obj_ind' must match"):
            check(self.mesh, self.obj_ind[:-1])
        with self.assertRaisesRegex(ValueError, "must be given together"):
            check(self.mesh, self.obj_ind, self.mtl_ind)
        with self.assertRaisesRegex(ValueError, "'thk'"):
            check(self.mesh, self.obj_ind, self.mtl_ind, {'thk': [0.0, np.nan]})
        with self.assertRaisesRegex(ValueError, "'tolerance'"):
            check(self.mesh, self.obj_ind, tolerance=0.0)
        with self.assertRaises(TypeError):
            check(self.mesh, self.obj_ind, None, None, 0.001)  # Keyword only


if __name__ == '__main__':
    unittest.main()
