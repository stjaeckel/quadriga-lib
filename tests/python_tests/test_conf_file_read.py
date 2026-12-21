# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.

# Python interface test for quadriga_lib.gbsm.conf_file_read.
# Scope: argument and output handling, defaults, dict order, error paths.
# Physics validation lives in the Catch2 suite (test_conf_file_read.cpp).

import sys
import os
import glob
import pathlib
import tempfile
import unittest
import numpy as np
import numpy.testing as npt

# Append the directory containing the package to sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
package_path = os.path.join(current_dir, "../../lib")
if package_path not in sys.path:
    sys.path.append(package_path)

import quadriga_lib

config_dir = os.path.join(current_dir, "../../data/config")

# A file with every kind of key: PL_ keys not in sorted order, one with three values, two short names,
# an unknown key and the unsupported key GR_epsilon
test_conf = """% Test file
DS_mu = -7.5
NumClusters = 12
asD_ds = 0.25
SubpathMethod = legacy
PL_model = logdist
PL_B = 1 2.5 -3
PL_A = 4
ShortName = Ta
ShortName = Tb
FooKey = 3
GR_epsilon = 5
"""


class test_case(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.fn = os.path.join(self.tmp.name, "conf_file_read_test.conf")
        with open(self.fn, "w") as f:
            f.write(test_conf)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, text):
        fn = os.path.join(self.tmp.name, name)
        with open(fn, "w") as f:
            f.write(text)
        return fn

    def test_basic_call(self):
        out = quadriga_lib.gbsm.conf_file_read(self.fn)
        self.assertIsInstance(out, tuple)
        self.assertEqual(len(out), 6)
        scenpar, plpar, lsp_xcorr, lsp_xcorr_chk, short_names, ignored_keys = out

        # scenpar: 171 float entries in the canonical order, the newest keys at the end; SubpathMethod = legacy ignored
        self.assertIsInstance(scenpar, dict)
        self.assertEqual(len(scenpar), 171)
        keys = list(scenpar)
        self.assertEqual(keys[105:107], ["absTOA_lambda", "LOS_scatter_radius"])
        self.assertNotIn("SubpathMethod", scenpar)
        self.assertEqual(keys[-6:], ["LOS_state_lambda", "IO_state_lambda", "O2I_d2D_in_max", "DS_VS", "DS_VS_a", "DS_VS_b"])
        self.assertEqual(keys[0], "NumClusters")
        for key, value in scenpar.items():
            self.assertIsInstance(value, float, key)
        self.assertEqual(scenpar["DS_mu"], -7.5)
        self.assertEqual(scenpar["NumClusters"], 12.0)

        # The order is the canonical one, the same as for the default set
        default_set, _, _ = quadriga_lib.gbsm.scenpar_validate()
        self.assertEqual(keys, list(default_set))

        # plpar: 'model' first, then the PL_ keys in file order (B before A), 1D float64 arrays
        self.assertIsInstance(plpar, dict)
        self.assertEqual(list(plpar), ["model", "B", "A"])
        self.assertEqual(plpar["model"], "logdist")
        for key in ["B", "A"]:
            self.assertIsInstance(plpar[key], np.ndarray)
            self.assertEqual(plpar[key].dtype, np.float64)
            self.assertEqual(plpar[key].ndim, 1)
        npt.assert_array_equal(plpar["B"], [1.0, 2.5, -3.0])
        npt.assert_array_equal(plpar["A"], [4.0])

        # lsp_xcorr: symmetric, unit diagonal; asD_ds is the (DS, ASD) entry
        self.assertIsInstance(lsp_xcorr, np.ndarray)
        self.assertEqual(lsp_xcorr.shape, (8, 8))
        self.assertEqual(lsp_xcorr.dtype, np.float64)
        npt.assert_array_equal(np.diag(lsp_xcorr), np.ones(8))
        npt.assert_array_equal(lsp_xcorr, lsp_xcorr.T)
        self.assertEqual(lsp_xcorr[0, 3], 0.25)
        self.assertEqual(np.count_nonzero(lsp_xcorr - np.eye(8)), 2)

        self.assertIsInstance(lsp_xcorr_chk, bool)
        self.assertTrue(lsp_xcorr_chk)

        self.assertEqual(short_names, ["Ta", "Tb"])
        self.assertEqual(ignored_keys, ["FooKey", "GR_epsilon"])

    def test_data_config_files(self):
        files = sorted(glob.glob(os.path.join(config_dir, "*.conf")))
        self.assertEqual(len(files), 23)
        for fn in files:
            scenpar, plpar, lsp_xcorr, lsp_xcorr_chk, short_names, ignored_keys = \
                quadriga_lib.gbsm.conf_file_read(fn)
            self.assertEqual(len(scenpar), 171, fn)
            self.assertEqual(list(scenpar)[106], "LOS_scatter_radius", fn)
            self.assertEqual(list(plpar)[0], "model", fn)
            self.assertEqual(lsp_xcorr.shape, (8, 8), fn)
            self.assertTrue(lsp_xcorr_chk, fn)
            self.assertEqual(ignored_keys, [], fn)

    def test_keyword_arguments(self):
        ref = quadriga_lib.gbsm.conf_file_read(self.fn, flags=[])
        out = quadriga_lib.gbsm.conf_file_read(fn=self.fn, flags=[])
        self.assertEqual(out[0], ref[0])
        self.assertEqual(list(out[1]), list(ref[1]))
        npt.assert_array_equal(out[2], ref[2])
        self.assertEqual(out[3:], ref[3:])

    def test_validate(self):
        fn = self.write("conf_file_read_invalid.conf", "r_DS = -1\n")

        # Default: the value checks
        with self.assertRaises(RuntimeError) as ctx:
            quadriga_lib.gbsm.conf_file_read(fn)
        self.assertIn("r_DS", str(ctx.exception))
        with self.assertRaises(RuntimeError):
            quadriga_lib.gbsm.conf_file_read(fn, flags=[])

        # With "nocheck" only the grammar is checked
        scenpar = quadriga_lib.gbsm.conf_file_read(fn, flags="nocheck")[0]
        self.assertEqual(scenpar["r_DS"], -1.0)

    def test_flag_types(self):
        # None selects the default list; a str, a list or a tuple of str is accepted; anything else is a TypeError
        fn = self.write("conf_file_read_invalid.conf", "r_DS = -1\n")
        for args, kwargs in [((fn,), {"flags": None}), ((fn,), {"flags": []})]:
            with self.assertRaises(RuntimeError) as ctx:
                quadriga_lib.gbsm.conf_file_read(*args, **kwargs)
            self.assertIn("r_DS", str(ctx.exception))
        self.assertEqual(quadriga_lib.gbsm.conf_file_read(fn, flags="nocheck")[0]["r_DS"], -1.0)

        ref = quadriga_lib.gbsm.conf_file_read(self.fn)
        out = quadriga_lib.gbsm.conf_file_read(self.fn, flags=None)
        self.assertEqual(out[0], ref[0])
        npt.assert_array_equal(out[2], ref[2])
        self.assertEqual(out[3:], ref[3:])

        for value in [True, 1, 0, 1.0]:
            with self.assertRaises(TypeError) as ctx:
                quadriga_lib.gbsm.conf_file_read(fn, flags=value)
            self.assertIn("'flags'", str(ctx.exception))
        with self.assertRaisesRegex(ValueError, "Input 'flags' has the unknown flag 'yes'; allowed: 'nocheck'."):
            quadriga_lib.gbsm.conf_file_read(fn, flags="yes")

    def test_dirs(self):
        # A name is looked up in dirs first: a file name there wins over the short name of a shipped file
        d = os.path.join(self.tmp.name, "conf_file_read_dirs")
        os.makedirs(d)
        with open(os.path.join(d, "UMa_LOS.conf"), "w") as f:
            f.write("DS_mu = -6.75\n")
        shipped = quadriga_lib.gbsm.conf_file_read("UMa_LOS")[0]
        self.assertNotEqual(shipped["DS_mu"], -6.75)
        for dirs in [d, [d], (d,), pathlib.Path(d), [pathlib.Path(d)]]:
            self.assertEqual(quadriga_lib.gbsm.conf_file_read("UMa_LOS", dirs=dirs)[0]["DS_mu"], -6.75)
        for dirs in [None, [], ()]:
            self.assertEqual(quadriga_lib.gbsm.conf_file_read("UMa_LOS", dirs=dirs)[0], shipped)
        with self.assertRaisesRegex(ValueError, "Input 'dirs' must be a path"):
            quadriga_lib.gbsm.conf_file_read("UMa_LOS", dirs=5)

        # Several folders: the first that has the file wins
        d2 = os.path.join(self.tmp.name, "conf_file_read_dirs_2")
        os.makedirs(d2)
        with open(os.path.join(d2, "UMa_LOS.conf"), "w") as f:
            f.write("DS_mu = -6.5\n")
        self.assertEqual(quadriga_lib.gbsm.conf_file_read("UMa_LOS", dirs=[d2, d])[0]["DS_mu"], -6.5)
        self.assertEqual(quadriga_lib.gbsm.conf_file_read("UMa_LOS", dirs=(d, d2))[0]["DS_mu"], -6.75)

    def test_path_like(self):
        # str, bytes and os.PathLike give the same result
        class fspath_only:
            def __init__(self, path):
                self.path = path

            def __fspath__(self):
                return self.path

        ref = quadriga_lib.gbsm.conf_file_read(self.fn)
        for fn in [pathlib.Path(self.fn), os.fsencode(self.fn), fspath_only(self.fn), fspath_only(os.fsencode(self.fn))]:
            out = quadriga_lib.gbsm.conf_file_read(fn)
            self.assertEqual(out[0], ref[0])
            self.assertEqual(list(out[1]), list(ref[1]))
            npt.assert_array_equal(out[2], ref[2])
            self.assertEqual(out[3:], ref[3:])
        self.assertEqual(quadriga_lib.gbsm.conf_file_read(fn=pathlib.Path(self.fn))[0], ref[0])

        for fn in [5, None, [self.fn]]:
            with self.assertRaises(TypeError) as ctx:
                quadriga_lib.gbsm.conf_file_read(fn)
            self.assertIn("Input 'fn' must be a str or path-like object.", str(ctx.exception))

    def test_byte_order_mark_and_range(self):
        # A UTF-8 byte order mark at the start of the file is skipped
        fn = os.path.join(self.tmp.name, "conf_file_read_bom.conf")
        with open(fn, "wb") as f:
            f.write(b"\xef\xbb\xbfDS_mu = -7.25\nShortName = Bm\n")
        scenpar, _, _, _, short_names, ignored_keys = quadriga_lib.gbsm.conf_file_read(fn)
        self.assertEqual(scenpar["DS_mu"], -7.25)
        self.assertEqual(short_names, ["Bm"])
        self.assertEqual(ignored_keys, [])

        # A number beyond the range of a float is an error, above and below (the files hold single precision)
        for text in ("1e400", "1e39", "-1e-400", "1e-46"):
            fn = self.write("conf_file_read_range.conf", "DS_sigma = 0.3\nDS_mu = " + text + "\n")
            with self.assertRaises(RuntimeError) as ctx:
                quadriga_lib.gbsm.conf_file_read(fn)
            self.assertIn("line 2: Value of 'DS_mu' is out of range.", str(ctx.exception))
        fn = self.write("conf_file_read_zero.conf", "DS_mu = -0.0\n")
        value = quadriga_lib.gbsm.conf_file_read(fn)[0]["DS_mu"]
        self.assertEqual(value, 0.0)
        self.assertTrue(np.signbit(value))

    def test_empty_outputs(self):
        # No PL_ key, no short name, no unknown key: empty dict and empty lists
        fn = self.write("conf_file_read_empty.conf", "% only a comment\n")
        scenpar, plpar, _, lsp_xcorr_chk, short_names, ignored_keys = quadriga_lib.gbsm.conf_file_read(fn)
        self.assertEqual(plpar, {})
        self.assertIsInstance(plpar, dict)
        self.assertEqual(short_names, [])
        self.assertEqual(ignored_keys, [])
        self.assertNotIn("SubpathMethod", scenpar)
        self.assertTrue(lsp_xcorr_chk)

        # PL_ keys without PL_model: no 'model' entry
        fn = self.write("conf_file_read_nomodel.conf", "PL_A = 1\n")
        plpar = quadriga_lib.gbsm.conf_file_read(fn)[1]
        self.assertEqual(list(plpar), ["A"])

    def test_errors(self):
        # Thrown by C++: std::runtime_error -> RuntimeError
        with self.assertRaises(RuntimeError) as ctx:
            quadriga_lib.gbsm.conf_file_read(os.path.join(self.tmp.name, "no_such_file.conf"))
        self.assertIn("Cannot open file", str(ctx.exception))

        # Thrown by C++: std::runtime_error -> RuntimeError, with file name and line number
        fn = self.write("conf_file_read_grammar.conf", "% comment\nDS_mu = abc\n")
        with self.assertRaises(RuntimeError) as ctx:
            quadriga_lib.gbsm.conf_file_read(fn, flags="nocheck")
        self.assertIn("line 2", str(ctx.exception))
        self.assertIn("DS_mu", str(ctx.exception))

        # Cross-key check: DS_VS > 0 needs DS_VS_a or DS_VS_b > 0; the message names the line of DS_VS
        fn = self.write("conf_file_read_ds_vs.conf", "DS_mu = -9.44\nDS_VS = 4\n")
        with self.assertRaises(RuntimeError) as ctx:
            quadriga_lib.gbsm.conf_file_read(fn)
        self.assertIn("line 2", str(ctx.exception))
        self.assertIn("Values of 'DS_VS_a' and 'DS_VS_b' must not both be 0 if 'DS_VS' is > 0.", str(ctx.exception))
        self.assertEqual(quadriga_lib.gbsm.conf_file_read(fn, flags="nocheck")[0]["DS_VS"], 4.0)

        # SubpathMethod: only 'legacy' is accepted, also without validation
        fn = self.write("conf_file_read_subpath.conf", "DS_mu = -7\nSubpathMethod = mmMAGIC\n")
        for flags in ([], "nocheck"):
            with self.assertRaises(RuntimeError) as ctx:
                quadriga_lib.gbsm.conf_file_read(fn, flags=flags)
            self.assertIn("line 2: Value 'mmMAGIC' of 'SubpathMethod' is not supported; only 'legacy' is accepted.",
                          str(ctx.exception))

        # Rejected by pybind11
        with self.assertRaises(TypeError):
            quadriga_lib.gbsm.conf_file_read()
        with self.assertRaises(TypeError):
            quadriga_lib.gbsm.conf_file_read(self.fn, no_such_argument=1)

    def test_scenario_name(self):
        # A name without ".conf" and path separator is a shipped scenario; oracle: the path from conf_file_list
        scen, files, dirs = quadriga_lib.gbsm.conf_file_list([])
        i = scen.index("3GPP_38.901_v19_UMa_LOS")
        ref = quadriga_lib.gbsm.conf_file_read(os.path.join(dirs[i], files[i]))
        for fn in ["3GPP_38.901_v19_UMa_LOS", pathlib.Path("3GPP_38.901_v19_UMa_LOS")]:
            out = quadriga_lib.gbsm.conf_file_read(fn)
            self.assertEqual(out[0], ref[0])
            self.assertEqual(list(out[1]), list(ref[1]))
            npt.assert_array_equal(out[2], ref[2])
            self.assertEqual(out[3:], ref[3:])

        # The short name of a shipped file reads that file
        out = quadriga_lib.gbsm.conf_file_read("UMa_LOS")
        self.assertEqual(out[0], ref[0])
        self.assertEqual(list(out[1]), list(ref[1]))
        self.assertEqual(out[4], ["UMa_LOS"])

        # An unknown name: std::invalid_argument -> ValueError
        with self.assertRaises(ValueError) as ctx:
            quadriga_lib.gbsm.conf_file_read("conf_file_read_no_such_scenario")
        self.assertIn("'conf_file_read_no_such_scenario'", str(ctx.exception))

    def test_submodule(self):
        # The conf functions are in quadriga_lib.gbsm, not in quadriga_lib.tools
        for name in ["conf_file_read", "conf_file_write", "conf_file_list", "scenpar_validate"]:
            self.assertTrue(hasattr(quadriga_lib.gbsm, name), name)
            self.assertFalse(hasattr(quadriga_lib.tools, name), name)


if __name__ == "__main__":
    unittest.main()
