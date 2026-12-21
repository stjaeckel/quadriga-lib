# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.
"""Python docstrings: the doc blocks of api_python/ rendered as help text and written as C++ string literals."""

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

from qdocs import config

SCRIPT = Path(__file__).resolve().parents[3] / "docs_builder" / "extract_python_docs.py"
_spec = importlib.util.spec_from_file_location("extract_python_docs", SCRIPT)
epd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(epd)


def block(name, usage, body=""):
    return "/*!MD\n# %s\nSummary of %s\n\n%s## Usage:\n```\n%s\n```\nMD!*/\n" % (name, name, body, usage)


def run(api_dir, out):
    return subprocess.run([sys.executable, str(SCRIPT), str(api_dir), str(out)], stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, universal_newlines=True)


def literals(cpp, key):
    """The text of the table entry of key, decoded from its C++ literal pieces."""
    entry = re.search(r'\{"%s",\n((?:\s*"(?:[^"\\]|\\.)*"\n)+)\s*\}' % re.escape(key), cpp).group(1)
    pieces = re.findall(r'"((?:[^"\\]|\\.)*)"', entry)
    return "".join(pieces).encode("ascii").decode("unicode_escape").encode("latin-1").decode("utf-8")


def test_links_and_layout(tmp_path):
    (tmp_path / "qpy_a.cpp").write_text(
        block("channel.f", "x = quadriga_lib.channel.f( a, *, b )",
              "- See [[g]], [[sos.h]], keys in [[channel]] and [doc](formats.html#qdant)\n\n## Inputs:\n"
              "- a — Value, `x[[g]]`, 10<sup>7</sup>\n\n") +
        block("g", "y = quadriga_lib.tools.g()") + block("sos.h", "z = quadriga_lib.sos.h()") +
        block("version", "v = quadriga_lib.version()"), encoding="utf-8")
    docs = epd.read_docs(str(tmp_path))
    assert sorted(docs) == ["channel.f", "sos.h", "tools.g", "version"]
    base = config.SITE_BASE_URL
    assert docs["channel.f"].split("\n") == [
        "Summary of channel.f",
        "",
        "  - See tools.g, sos.h, keys in channel (%s/python_api.html#channel) and doc (%s/formats.html#qdant)"
        % (base, base),
        "",
        "Inputs:",
        "  - a — Value, x[[g]], 10^7",
        "",
        "Usage:",
        "  x = quadriga_lib.channel.f( a, *, b )"]


def test_literals_escaped_and_decoded(tmp_path):
    text = 'a · b — µ, "q" \\ end\t1'
    (tmp_path / "qpy_a.cpp").write_text(block("f", "quadriga_lib.tools.f()", text + "\n\n"), encoding="utf-8")
    out = tmp_path / "docs.cpp"
    assert run(tmp_path, out).returncode == 0
    cpp = out.read_text(encoding="ascii")
    assert r'"  a \302\267 b \342\200\224 \302\265, \"q\" \\ end\0111\n"' in cpp
    assert "R\"" not in cpp
    assert literals(cpp, "tools.f") == epd.read_docs(str(tmp_path))["tools.f"]
    assert "No doc block for Python function '" in cpp
    assert re.findall(r"#include <(\w+)>", cpp) == ["cstring", "stdexcept", "string"]


def test_errors_exit_with_1(tmp_path):
    cases = {"long": block("f", "quadriga_lib.tools.f()", "x" * 20000 + "\n\n"),
             "nokey": block("f", "f()"),
             "entry": block("f", "quadriga_lib.tools.f()", ("x" * 9000 + "\n\n") * 8),
             "empty": "// no doc blocks\n",
             "dup": block("f", "quadriga_lib.tools.f()") + block("g", "quadriga_lib.tools.f()")}
    for name, src in cases.items():
        folder = tmp_path / name
        folder.mkdir()
        (folder / "qpy_a.cpp").write_text(src, encoding="utf-8")
        p = run(folder, folder / "docs.cpp")
        assert p.returncode == 1, name
        assert ("tools.f" if name in ("long", "entry") else name if name == "empty" else "qpy_a.cpp") in p.stdout, name
        assert not (folder / "docs.cpp").exists(), name


def test_api_python_renders():
    docs = epd.read_docs(str(SCRIPT.parents[1] / "api_python"))
    assert "version" in docs and "channel.tdl" in docs
    assert epd.cpp_source(docs).isascii()
