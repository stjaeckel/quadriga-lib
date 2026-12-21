# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.
"""Ids, old hash ids, [[name]] resolution, cross-language matching and URLs per output location."""

import re

import pytest

from qdocs import cli, links

BASE = "https://quadriga-lib.org"


def build(root):
    diag = cli.Diagnostics()
    model, mapping = cli.build_docs(root, diag)
    return model, mapping, diag


def fn(model, lang, name):
    return next(f for s in model["api"][lang].sections for f in s.functions if f.name == name)


def test_slug():
    assert links.slug("Miscellaneous / Tools") == "miscellaneous-tools"
    assert links.slug("  How do I cite Quadriga-Lib? ") == "how-do-i-cite-quadriga-lib"
    assert links.slug("C++") == "c"



def test_wikilinks_resolve(mini_repo):
    model, mapping, diag = build(mini_repo)
    assert diag.errors == 0
    assert links.resolve("cpp", "interpolate", True) == ".interpolate"
    assert links.resolve("cpp", "interpolate", False) is None
    assert links.resolve("mex", "VERSION", False) == "version"  # MATLAB compares in lower case
    assert links.resolve("python", "version", False) is None
    assert b"[.interpolate](#.interpolate)" in mapping["quadriga_lib_api_cpp.md"]


def test_e_link(mini_repo, run_docs):
    f = mini_repo / "src" / "qd_tools.cpp"
    f.write_text(f.read_text(encoding="utf-8").replace("Second line of", "See [[nowhere]] and .[[quadriga_lib_version]]. Second line of"),
                 encoding="utf-8")
    code, out = run_docs(mini_repo)
    assert code == 1
    assert out.count("src/qd_tools.cpp:9: error: E-link:") == 2  # [[nowhere]] and the member form
    assert not (mini_repo / "docs").exists()


def test_e_anchor(mini_repo, run_docs):
    f = mini_repo / "src" / "qd_tools.cpp"
    f.write_text(f.read_text(encoding="utf-8").replace("# arrayant_interpolate_multi", "# quadriga_lib_version"),
                 encoding="utf-8")
    code, out = run_docs(mini_repo)
    assert code == 1 and re.search(r"src/qd_tools.cpp:\d+: error: E-anchor:", out)


def named(model, lang, name):
    return next(n for s in model["api"][lang].sections for n in s.named if n.name == name)


def test_named_blocks_resolve(named_repo):
    model, mapping, diag = build(named_repo)
    assert diag.errors == 0, diag.lines
    assert links.resolve("mex", "arrayant", False) == "arrayant"
    assert links.resolve("mex", "ARRAYANT", False) == "arrayant"
    assert links.resolve("python", "arrayant", False) == "arrayant"
    assert links.resolve("cpp", "arrayant", False) == "arrayant"  # the class
    assert b"fields in [Arrayant struct](#arrayant)" in mapping["api/mex/array-antenna-functions.md"]
    assert b"fields in [Arrayant struct](#arrayant)" in mapping["quadriga_lib_api_mex.md"]


def test_named_block_link_text(named_repo):
    """[[name]] of a MATLAB or Python data block shows its title there; C++ pages and blocks with the same title in C++
    keep the name."""
    f = named_repo / "api_python" / "qpy_arrayant_types.cpp"
    f.write_text(f.read_text(encoding="utf-8") + "\n/*!SECTION_DESC\n# random_sets\nRandom sets\n\n- See [[arrayant]] "
                 "and [[random_sets]]\nSECTION_DESC!*/\n", encoding="utf-8")
    f = named_repo / "src" / "qd_tools.cpp"
    f.write_text(f.read_text(encoding="utf-8") + "\n/*!SECTION_DESC\n# random_sets\nRandom sets\n\n- See [[arrayant]] "
                 "and [[random_sets]]\nSECTION_DESC!*/\n", encoding="utf-8")
    model, mapping, diag = build(named_repo)
    assert diag.errors == 0, diag.lines
    assert links.link_text("mex", "arrayant", "arrayant") == "Arrayant struct"
    assert links.link_text("python", "arrayant", "arrayant") == "Arrayant dict"
    assert links.link_text("cpp", "arrayant", "arrayant") == "arrayant"
    assert links.link_text("python", "random_sets", "random_sets") == "random_sets"  # same title in C++
    assert links.link_text("mex", "arrayant_interpolate", "ARRAYANT_INTERPOLATE") == "ARRAYANT_INTERPOLATE"
    py = mapping["quadriga_lib_api_python.md"]
    assert b"See [Arrayant dict](#arrayant) and [random_sets](#random_sets)" in py
    cpp = mapping["quadriga_lib_api_cpp.md"]
    assert b"See [arrayant](#arrayant) and [random_sets](#random_sets)" in cpp


def test_named_block_e_link(named_repo, run_docs):
    """A wrong link in a named body is E-link; a block id does not resolve on another language's page."""
    f = named_repo / "api_python" / "qpy_arrayant_types.cpp"
    f.write_text(f.read_text(encoding="utf-8").replace("[[interpolate]]", "[[arrayant_interpolate]]"), encoding="utf-8")
    f = named_repo / "api_python" / "qpy_components.cpp"
    f.write_text(f.read_text(encoding="utf-8").replace("Returns the compiled components",
                                                       "Returns the compiled components\n\n- See [[nowhere]]"),
                 encoding="utf-8")
    code, out = run_docs(named_repo)
    assert code == 1
    assert "api_python/qpy_arrayant_types.cpp:11: error: E-link: [[arrayant_interpolate]]" in out
    assert out.count("E-link") == 2, out


@pytest.mark.parametrize("change, where", [
    (("api_mex/arrayant_types.cpp", "# arrayant", "# version"), "api_mex/arrayant_types.cpp:8"),  # a function
    (("api_mex/arrayant_types.cpp", "# arrayant", "# open"), "api_mex/arrayant_types.cpp:8"),     # a reserved id
    (("api_mex/zz.cpp", None, "/*!SECTION\nMiscellaneous / Tools\nSECTION!*/\n\n/*!SECTION_DESC\n"
                              "# arrayant\nOther\nSECTION_DESC!*/\n"), "api_mex/zz.cpp:6"),       # another block
])
def test_named_block_e_anchor(named_repo, run_docs, change, where):
    path, old, new = change
    f = named_repo / path
    f.write_text(f.read_text(encoding="utf-8").replace(old, new) if old else new, encoding="utf-8")
    code, out = run_docs(named_repo)
    assert code == 1 and where + ": error: E-anchor:" in out, out


def test_named_block_counterparts(named_repo):
    model, _, diag = build(named_repo)
    assert diag.errors == 0, diag.lines
    assert named(model, "mex", "arrayant").counterparts == {"python": "arrayant", "cpp": "arrayant"}
    assert named(model, "python", "arrayant").counterparts == {"mex": "arrayant", "cpp": "arrayant"}
    assert fn(model, "cpp", "arrayant").counterparts == {"mex": "arrayant", "python": "arrayant"}
    # A family that maps a wrapper function to the class: the function keeps its link, the class links the blocks
    (named_repo / "docs_builder/content/api_matching.toml").write_text(
        '[families]\narrayant_interpolate = ["arrayant"]\n\n[python_names]\ninterpolate = "arrayant_interpolate"\n',
        encoding="utf-8")
    model, _, diag = build(named_repo)
    assert diag.errors == 0, diag.lines
    assert fn(model, "mex", "arrayant_interpolate").counterparts == {"python": "interpolate", "cpp": "arrayant"}
    assert fn(model, "cpp", "arrayant").counterparts == {"mex": "arrayant", "python": "arrayant"}
    # Without the Python block: the class keeps the family's Python link
    (named_repo / "api_python" / "qpy_arrayant_types.cpp").unlink()
    model, _, _ = build(named_repo)
    assert named(model, "mex", "arrayant").counterparts == {"cpp": "arrayant"}
    assert fn(model, "cpp", "arrayant").counterparts == {"mex": "arrayant", "python": "interpolate"}


def test_named_block_counterparts_cpp_block(named_repo):
    """A C++ named block of the same id is the C++ counterpart too."""
    (named_repo / "src" / "qd_coords.cpp").write_text(
        "/*!SECTION\nArray antenna class\nSECTION!*/\n\n/*!SECTION_DESC\n# coords\nCoordinates\n\nText\nSECTION_DESC!*/\n",
        encoding="utf-8")
    f = named_repo / "api_mex" / "arrayant_types.cpp"
    f.write_text(f.read_text(encoding="utf-8") + "\n/*!SECTION_DESC\n# coords\nCoordinates\n\nText\nSECTION_DESC!*/\n",
                 encoding="utf-8")
    model, _, diag = build(named_repo)
    assert diag.errors == 0, diag.lines
    assert named(model, "mex", "coords").counterparts == {"cpp": "coords"}
    assert named(model, "cpp", "coords").counterparts == {"mex": "coords"}


def test_families_and_mapping_order(mini_repo):
    model, _, diag = build(mini_repo)
    assert diag.errors == 0
    assert fn(model, "mex", "arrayant_interpolate").counterparts == {"python": "interpolate", "cpp": ".interpolate"}
    assert fn(model, "python", "interpolate").counterparts == {"mex": "arrayant_interpolate", "cpp": ".interpolate"}
    assert fn(model, "cpp", "arrayant_interpolate_multi").counterparts == {"mex": "arrayant_interpolate",
                                                                            "python": "interpolate"}
    assert fn(model, "cpp", "quadriga_lib_version").counterparts == {}
    assert fn(model, "python", "components").counterparts == {}
    # the first listed C++ function is the pill target
    (mini_repo / "docs_builder/content/api_matching.toml").write_text(
        '[families]\narrayant_interpolate = ["arrayant_interpolate_multi", ".interpolate"]\n', encoding="utf-8")
    model, _, _ = build(mini_repo)
    assert fn(model, "mex", "arrayant_interpolate").counterparts["cpp"] == "arrayant_interpolate_multi"


def test_family_by_name(mini_repo):
    (mini_repo / "docs_builder/content/api_matching.toml").write_text("[families]\n", encoding="utf-8")
    f = mini_repo / "src" / "qd_tools.cpp"
    f.write_text(f.read_text(encoding="utf-8").replace("# quadriga_lib_version", "# Version"), encoding="utf-8")
    model, _, diag = build(mini_repo)
    assert fn(model, "mex", "version").counterparts == {"cpp": "Version"}  # lower case, '.' as '_'
    assert fn(model, "cpp", ".interpolate").counterparts == {}


@pytest.mark.parametrize("toml, message", [
    ('nosuch = ["quadriga_lib_version"]', "unknown family 'nosuch'"),
    ('version = ["nosuch"]', "unknown C++ function 'nosuch' in family 'version'"),
    ('version = ["quadriga_lib_version"]\ncomponents = ["quadriga_lib_version"]',
     "C++ function 'quadriga_lib_version' is in two families"),
])
def test_mapping_errors(mini_repo, run_docs, toml, message):
    (mini_repo / "docs_builder/content/api_matching.toml").write_text("[families]\n" + toml + "\n", encoding="utf-8")
    code, out = run_docs(mini_repo)
    assert code == 1 and "docs_builder/content/api_matching.toml:2: error: " + message in out


def test_mapping_error_unknown_python_name(mini_repo, run_docs):
    (mini_repo / "docs_builder/content/api_matching.toml").write_text('[python_names]\nnosuch = "version"\n', encoding="utf-8")
    code, out = run_docs(mini_repo)
    assert code == 1 and ("docs_builder/content/api_matching.toml:2: error: unknown Python function 'nosuch' in "
                          "[python_names]") in out


@pytest.mark.parametrize("target, location, expected", [
    # HTML pages: same page, other page, folder depth, the 404 page (root-absolute)
    ("cpp_api.html#.interpolate", "cpp_api.html", "#.interpolate"),
    ("cpp_api.html#.interpolate", "mex_api.html", "cpp_api.html#.interpolate"),
    ("cpp_api.html#.interpolate", "tutorials/x.html", "../cpp_api.html#.interpolate"),
    ("faq.html#cite", "404.html", "/faq.html#cite"),
    # API targets in twins: full file, section file, prose twin
    ("cpp_api.html#.interpolate", "quadriga_lib_api_cpp.md", "#.interpolate"),
    ("cpp_api.html#.interpolate", "quadriga_lib_api_mex.md", "quadriga_lib_api_cpp.md#.interpolate"),
    ("cpp_api.html#.interpolate", "api/cpp/miscellaneous-tools.md", "array-antenna-class.md#.interpolate"),
    ("cpp_api.html#.interpolate", "api/mex/miscellaneous-tools.md", "../cpp/array-antenna-class.md#.interpolate"),
    ("cpp_api.html#.interpolate", "faq.md", "api/cpp/array-antenna-class.md#.interpolate"),
    ("cpp_api.html#sec-miscellaneous-tools", "faq.md", "api/cpp/miscellaneous-tools.md"),
    ("cpp_api.html", "faq.md", "quadriga_lib_api_cpp.md"),
    # page with twin, page without twin
    ("faq.html#cite", "api/cpp/x.md", "../../faq.md#cite"),
    ("index.html#quickstart", "faq.md", BASE + "/index.html#quickstart"),
    # the formats page: one file per format
    ("formats.html#qdant", "faq.md", "formats/qdant.md"),
    ("formats.html#notes-2", "faq.md", "formats/materials.md#notes-2"),
    ("formats.html#notes", "formats/qdant.md", "#notes"),
    # llms.txt: everything absolute
    ("faq.html#cite", "llms.txt", BASE + "/faq.md#cite"),
    # absolute site URLs become site-relative; download/ and releases/ stay absolute
    ("http://quadriga-lib.org/formats.html#qdant", "cpp_api.html", "formats.html#qdant"),
    ("https://www.quadriga-lib.org/formats.html", "faq.md", "formats.md"),
    ("https://quadriga-lib.org/download/x.zip", "faq.md", BASE + "/download/x.zip"),
    ("https://quadriga-lib.org/releases/", "faq.html", BASE + "/releases/"),
    # website-only twins: absolute from docs/, relative among themselves
    ("tutorials.html", "faq.md", BASE + "/tutorials.md"),
    ("tutorials.html", "tutorials/x.md", "../tutorials.md"),
    # hand-made site files: absolute from docs/, relative from a website-only twin; external unchanged
    ("publications/x.pdf", "faq.md", BASE + "/publications/x.pdf"),
    ("quadriga_lib_material_model.md", "tutorials/x.md", "../quadriga_lib_material_model.md"),
    ("https://example.org/a#b", "faq.md", "https://example.org/a#b"),
])
def test_url(mini_repo, target, location, expected):
    _, _, diag = build(mini_repo)
    assert diag.errors == 0
    assert links.url(target, location) == expected
