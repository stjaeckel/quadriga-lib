# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.
"""MATLAB help text: links to MEX functions stay names, links to named section descriptions become URLs."""

import importlib.util
from pathlib import Path

from qdocs import config

SCRIPT = Path(__file__).resolve().parents[3] / "docs_builder" / "extract_matlab_comments.py"
_spec = importlib.util.spec_from_file_location("extract_matlab_comments", SCRIPT)
emc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(emc)


def test_plain_links(tmp_path):
    (tmp_path / "hdf5_read_channel.cpp").write_text("", encoding="utf-8")
    mex_dir = str(tmp_path)
    assert emc.plain_links("see [[hdf5_read_channel]], [[HDF5_Read_Channel]]", mex_dir) == \
        "see hdf5_read_channel, HDF5_Read_Channel"
    assert emc.plain_links("fields in [[Channel]]", mex_dir) == \
        "fields in Channel (http://quadriga-lib.org/mex_api.html#channel)"
    assert emc.plain_links("a [text](formats.html#qdant)", mex_dir) == "a text (formats.html#qdant)"


def test_link_in_heading_keeps_the_anchor(tmp_path):
    text = emc.markdown_converter("# F\nBrief\n\n## Output (fields in [[channel]]):", str(tmp_path))
    assert "Output (fields in channel (http://quadriga-lib.org/mex_api.html#channel)):" in text


def test_base_url_matches_the_builder():
    assert emc.SITE_BASE_URL == config.SITE_BASE_URL


def test_help_file(tmp_path):
    src = tmp_path / "get_thing.cpp"
    src.write_text("/*!MD\n# GET_THING\nGet a thing\n\n## Outputs:\n- **`c`** — Channels, fields in [[channel]]; "
                   "see [[get_thing]]\nMD!*/\n", encoding="utf-8")
    out = tmp_path / "get_thing.m"
    emc.extract_matlab_comments(str(src), str(out))
    text = out.read_text(encoding="utf-8")
    assert "fields in channel (http://quadriga-lib.org/mex_api.html#channel); see get_thing" in text
