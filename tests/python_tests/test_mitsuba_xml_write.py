# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.

# Tests of quadriga_lib.RTtools.mitsuba_xml_write: export of an OBJ scene, keyword names, flags, error paths.

import sys
import os
import unittest
import numpy as np
import numpy.testing as npt

# Append the directory containing your package to sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
package_path = os.path.join(current_dir, '../../lib')
if package_path not in sys.path:
    sys.path.append(package_path)

import quadriga_lib

class test_case(unittest.TestCase):

    def test(self):
        # ---- 1. Read reference OBJ ----
        obj_file = os.path.join(current_dir, '../data/test_scene_pbr.obj')

        mesh, vert_list, face_ind, obj_ind, obj_names, mtl_ind, mtl_names, bsdf, *_, = quadriga_lib.RTtools.obj_read(obj_file)

        # Minimal sanity check
        self.assertTrue(vert_list.size, "No vertices loaded from OBJ")

        # ---- 2. Write the Mitsuba XML scene ----
        xml_file = os.path.join(current_dir, 'test_scene_x.xml')

        quadriga_lib.RTtools.mitsuba_xml_write(
            xml_file,
            vert_list,
            face_ind,
            obj_ind,
            mtl_ind,
            obj_names,
            mtl_names,
            flags="itu",
            bsdf=bsdf
        )

        xml_stem = os.path.splitext(os.path.basename(xml_file))[0]
        mesh_folder = os.path.join(current_dir, f'{xml_stem}_meshes')

        # ---- 3. Assertions ----
        self.assertTrue(os.path.exists(xml_file),       "XML file was not created")
        self.assertTrue(os.path.isdir(mesh_folder),     "Mesh folder does not exist")
        self.assertTrue(os.listdir(mesh_folder),        "Mesh folder is empty")

        # One mesh file per object
        self.assertEqual(
            16, 
            len([f for f in os.listdir(mesh_folder) if os.path.isfile(os.path.join(mesh_folder, f))]),
            "Unexpected number of mesh files",
        )

        # ---- 4. Clean-up (delete XML + folder) ----
        # Recursively remove everything in mesh_folder without shutil
        if os.path.isdir(mesh_folder):
            for root, dirs, files in os.walk(mesh_folder, topdown=False):
                for name in files:
                    try:
                        os.remove(os.path.join(root, name))
                    except OSError:
                        pass
                for name in dirs:
                    try:
                        os.rmdir(os.path.join(root, name))
                    except OSError:
                        pass
            try:
                os.rmdir(mesh_folder)
            except OSError:
                pass

        try:
            os.remove(xml_file)
        except OSError:
            pass
        

    def test_bsdf_is_written(self):
        """The BSDF values reach the XML file as the base color of the material."""
        import tempfile, shutil
        d = tempfile.mkdtemp()
        try:
            cube = quadriga_lib.RTtools.cube()
            n = cube.shape[0]
            fn = os.path.join(d, 's.xml')
            bsdf = np.array([[0.25, 0.5, 0.75, 1.0, 0.5, 0.0, 1.45, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.03, 0.0, 0.0, 0.0]])
            quadriga_lib.RTtools.mitsuba_xml_write(fn, cube.reshape(-1, 3), np.arange(3 * n, dtype=np.uint64).reshape(n, 3),
                                                   np.zeros(n, np.uint64), np.ones(n, np.uint64), ['box'], ['paint'],
                                                   bsdf=bsdf)
            with open(fn) as f:
                xml = f.read()
            self.assertIn('0.25,0.5,0.75', xml)
        finally:
            shutil.rmtree(d)

    def test_documented_kwargs(self):
        """The kwarg names of the documentation are accepted."""
        import tempfile, shutil
        d = tempfile.mkdtemp()
        try:
            cube = quadriga_lib.RTtools.cube()
            n = cube.shape[0]
            fn = os.path.join(d, 's.xml')
            quadriga_lib.RTtools.mitsuba_xml_write(fn, vert_list=cube.reshape(-1, 3),
                                                   face_ind=np.arange(3 * n, dtype=np.uint64).reshape(n, 3),
                                                   obj_ind=np.zeros(n, np.uint64), mtl_ind=np.ones(n, np.uint64),
                                                   obj_names=['o'], mtl_names=['concrete'],
                                                   flags="itu")
            self.assertIn('itu', open(fn).read())
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_path_none_and_flag_types(self):
        """fn takes a pathlib.Path, bsdf=None equals omitted, flag types, mandatory inputs."""
        import tempfile, shutil, pathlib
        d = tempfile.mkdtemp()
        try:
            fn = os.path.join(d, 's.xml')
            vert = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0]])
            face = np.array([[0, 1, 2]], dtype=np.uint64)
            one = np.array([0], dtype=np.uint64)
            args = (vert, face, one, one + 1, ['a'], ['concrete'])
            write = quadriga_lib.RTtools.mitsuba_xml_write

            write(fn, *args)
            ref = open(fn).read()
            write(pathlib.Path(fn), *args)
            self.assertEqual(open(fn).read(), ref)
            write(fn, *args, flags=None, bsdf=None)
            self.assertEqual(open(fn).read(), ref)
            with self.assertRaises(TypeError):  # bsdf is keyword-only
                write(fn, *args, None)

            with self.assertRaises(TypeError) as ctx:
                write(fn, *args, flags=2.5)
            self.assertIn("'flags'", str(ctx.exception))

            with self.assertRaises(TypeError):
                write(fn, *args[:-1])  # mtl_names omitted
            names = ['vert_list', 'face_ind', 'obj_ind', 'mtl_ind', 'obj_names', 'mtl_names']
            for i, name in enumerate(names):
                with self.subTest(input=name):
                    with self.assertRaises(TypeError):
                        write(fn, *args[:i], None, *args[i + 1:])
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_index_lengths_must_match_faces(self):
        """obj_ind and mtl_ind with more or fewer entries than face_ind has rows are rejected."""
        import tempfile, shutil
        d = tempfile.mkdtemp()
        try:
            fn = os.path.join(d, 's.xml')
            vert = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0]])
            face = np.array([[0, 1, 2]], dtype=np.uint64)
            one = np.array([0], dtype=np.uint64)
            four = np.array([0, 0, 0, 0], dtype=np.uint64)
            write = quadriga_lib.RTtools.mitsuba_xml_write
            write(fn, vert, face, one, one + 1, ['a'], ['concrete'])
            with self.assertRaisesRegex(ValueError, "'obj_ind'"):
                write(fn, vert, face, four, one + 1, ['a'], ['concrete'])
            with self.assertRaisesRegex(ValueError, "'mtl_ind'"):
                write(fn, vert, face, one, four + 1, ['a'], ['concrete'])
        finally:
            shutil.rmtree(d, ignore_errors=True)
