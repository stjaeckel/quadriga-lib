# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.

# Python interface test for the docstrings: help() and Jupyter show the doc block of each function.
# Scope: every registered function's __doc__ is the pybind11 signature line, a blank line and the text that
# docs_builder/extract_python_docs.py renders from its doc block in api_python/.

import sys
import os
import re
import unittest
import importlib.util

# Append the directory containing the package to sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
package_path = os.path.join(current_dir, "../../lib")
if package_path not in sys.path:
    sys.path.append(package_path)

import quadriga_lib

REPO = os.path.abspath(os.path.join(current_dir, "../.."))
_spec = importlib.util.spec_from_file_location("extract_python_docs",
                                               os.path.join(REPO, "docs_builder", "extract_python_docs.py"))
epd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(epd)

SUBMODULES = sorted(n for n in dir(quadriga_lib) if type(getattr(quadriga_lib, n)) is type(quadriga_lib))


def all_functions():
    for sub in SUBMODULES:
        mod = getattr(quadriga_lib, sub)
        for name in sorted(dir(mod)):
            func = getattr(mod, name)
            if callable(func) and not name.startswith("_"):
                yield f"{sub}.{name}", func
    for name in ("version", "components"):
        yield name, getattr(quadriga_lib, name)


class test_case(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.docs = epd.read_docs(os.path.join(REPO, "api_python"))
        cls.funcs = dict(all_functions())

    def test_blocks_match_functions(self):
        self.assertEqual(set(self.docs), set(self.funcs))

    def test_docstring_is_signature_and_block(self):
        for key, func in self.funcs.items():
            with self.subTest(function=key):
                parts = func.__doc__.split("\n\n", 1)
                self.assertEqual(len(parts), 2, "no help text after the signature line")
                self.assertEqual(parts[1], self.docs.get(key, "") + "\n")  # pybind11 appends a newline

    def test_signature_line_kept(self):
        for key, func in self.funcs.items():
            with self.subTest(function=key):
                name = key.split(".")[-1]
                self.assertRegex(func.__doc__.split("\n")[0], r"^" + re.escape(name) + r"\(.*\) -> .+$")

    def test_content(self):
        tdl = quadriga_lib.channel.tdl.__doc__
        self.assertIn("n_drop", tdl)
        self.assertIn("\nInputs:\n", tdl)
        self.assertIn("channel.freq_response_mf", quadriga_lib.channel.freq_response.__doc__)


if __name__ == "__main__":
    unittest.main()
