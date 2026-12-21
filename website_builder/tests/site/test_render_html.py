# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.
"""Rendered pages of the fixture repository, checked by substrings."""

import re
import shutil

import pytest


@pytest.fixture
def site(mini_repo, run_site):
    """Build the fixture site; site(path) -> text of a file in website/."""
    code, out = run_site(mini_repo)
    assert code == 0, out
    return lambda rel: (mini_repo / "website" / rel).read_text(encoding="utf-8")


@pytest.fixture
def static_copy(tmp_path, monkeypatch):
    """A copy of static/ that the build reads instead of the code folder."""
    from qsite import assets
    copy = tmp_path / "static"
    shutil.copytree(str(assets.STATIC_DIR), str(copy))
    monkeypatch.setattr(assets, "STATIC_DIR", copy)
    return copy


def test_head_tags(site):
    faq, index = site("faq.html"), site("index.html")
    assert '<link rel="alternate" type="text/markdown" href="faq.md">' in faq
    assert 'type="text/markdown"' not in index


def test_og_image_only_with_the_image(mini_repo, run_site, static_copy):
    (static_copy / "img/og-card.png").unlink(missing_ok=True)
    run_site(mini_repo)
    assert "og:image" not in (mini_repo / "website/faq.html").read_text(encoding="utf-8")
    (static_copy / "img/og-card.png").write_bytes(b"\x89PNG")
    code, out = run_site(mini_repo)
    assert code == 0 and "og-card.png" not in out
    faq = (mini_repo / "website/faq.html").read_text(encoding="utf-8")
    assert '<meta property="og:image" content="https://quadriga-lib.org/img/og-card.png">' in faq
    assert '<meta name="twitter:card" content="summary_large_image">' in faq


def test_tabs_and_menu(site):
    assert site("faq.html").count('aria-current="page"') == 2  # tab row and menu
    tut = site("tutorials/mini_demo.html")
    assert tut.count('<a href="../tutorials.html" aria-current="page">') == 2


def test_header_and_external_links(site, mini_repo):
    faq = site("faq.html")
    assert 'id="ai-agents"' in faq and not (mini_repo / "website/ai_agents.html").exists()
    assert ">Home</a></li>" not in faq and 'class="version"' not in faq  # the logo leads home
    assert '<a class="hdr-icon hdr-gh" href="https://github.com/stjaeckel/quadriga-lib" target="_blank" rel="noopener"' in faq
    for p in (mini_repo / "website").rglob("*.html"):  # every link that leaves the site opens a new tab
        for a in re.findall(r'<a [^>]*href="https?://[^"]*"[^>]*>', p.read_text(encoding="utf-8")):
            assert 'target="_blank" rel="noopener"' in a, (p.name, a)


def test_colour_scheme_switch(site):
    faq = site("faq.html")
    # the dark rules live in their own stylesheet; the switch only rewrites media attributes
    assert '<link rel="stylesheet" href="css/site-dark.css" media="(prefers-color-scheme: dark)">' in faq
    assert '<button class="hdr-icon theme-btn" type="button"' in faq and 'localStorage.getItem("theme")' in faq
    assert '? "screen" : "not all"' in faq  # a chosen dark scheme must not reach print
    assert "prefers-color-scheme" not in site("css/site.css") and "@media" not in site("css/site-dark.css")


def test_api_page(site):
    cpp = site("cpp_api.html")
    assert 'id="sec-array-antenna-class"' in cpp and 'id="sec-general-usage-notes"' in cpp
    assert 'id=".interpolate"' in cpp
    assert 'href="mex_api.html#arrayant_interpolate">MATLAB</a>' in cpp
    assert 'href="python_api.html#interpolate">Python</a>' in cpp
    assert 'title="No MATLAB counterpart">MATLAB –</span>' in cpp
    assert '<dt>elevation<span class="opt">optional</span></dt>' in cpp
    mex = site("mex_api.html")
    assert "<dt>V_re, V_im</dt>" in mex and 'id="arrayant_interpolate"' in mex


def test_named_block_entry_and_navigation(named_repo, run_site):
    code, out = run_site(named_repo)
    assert code == 0, out
    mex = (named_repo / "website/mex_api.html").read_text(encoding="utf-8")
    assert '<article class="fn-entry named" id="arrayant">' in mex and '<article class="fn-entry" id="arrayant_interpolate">' in mex
    assert '<h3>Arrayant struct</h3><a class="anchor" href="#arrayant"' in mex
    assert 'href="cpp_api.html#arrayant">C++</a>' in mex and 'href="python_api.html#arrayant">Python</a>' in mex
    assert ('<li><a href="#sec-array-antenna-functions">Section overview</a></li><li class="fn named"><a href="#arrayant">'
            'Arrayant struct</a></li><li class="fn"><a href="#arrayant_interpolate">') in mex
    assert '<span class="count">1</span>' in mex  # the count is the number of functions
    assert mex.index("Overview of the array") < mex.index('id="arrayant"') < mex.index('id="arrayant_interpolate"')
    entry = mex[mex.index('<article class="fn-entry named" id="arrayant">'):]
    assert "fn-brief" not in entry[:entry.index("</article>")]  # a named block has no summary line
    assert 'fields in <a href="#arrayant">Arrayant struct</a>' in mex  # the title of the MATLAB block
    cpp = (named_repo / "website/cpp_api.html").read_text(encoding="utf-8")
    assert 'href="mex_api.html#arrayant">MATLAB</a>' in cpp and 'href="python_api.html#arrayant">Python</a>' in cpp


def test_sub_block_label_as_inline_markdown(mini_repo, run_site):
    src = mini_repo / "src/qd_tools.cpp"
    src.write_text(src.read_text(encoding="utf-8").replace("## Inputs:", "## Inputs (required when `ant` is `[]`):"),
                   encoding="utf-8")
    code, out = run_site(mini_repo)
    assert code == 0, out
    cpp = (mini_repo / "website/cpp_api.html").read_text(encoding="utf-8")
    assert "<h4>Inputs (required when <code>ant</code> is <code>[]</code>)</h4>" in cpp
    assert '<dl class="params"><div><dt>ant</dt>' in cpp  # still a parameter list


def test_text_page_index_and_note_boxes(site):
    assert "doc-side" in site("faq.html") and "doc-side" not in site("impressum.html")
    assert '<div class="note-box"><b>Note</b>' in site("privacy.html")
    assert '<div class="note-box warn"><b>Placeholder</b>' in site("impressum.html")


def test_formats_page(site):
    formats = site("formats.html")
    assert 'id="qdant"' in formats and 'id="materials"' in formats
    assert '<h3 id="entry-arrayant">' in formats and '<h3 id="notes-2">' in formats  # ## moves down to h3
    assert formats.count('href="formats/qdant.md"') == 1 and formats.count('href="formats/materials.md"') == 1


def test_publications_index(site):
    pubs = site("publications.html")
    side = re.search(r'<nav class="doc-side idx" aria-label="Publications">(.*?)</nav>', pubs, re.S).group(1).strip()
    assert side == ('<ul><li><a href="#quadriga-lib">Quadriga-Lib</a></li>'
                    '<li><a href="#quadriga-background">QuaDRiGa background</a></li></ul>')  # groups only
    assert '<details class="doc-index"><summary>On this page</summary>' in pubs


def test_code_colouring(site):
    cpp = site("cpp_api.html")
    assert '<span class="kt">void</span>' in cpp
    assert '<span class="cp">' not in cpp and '<span class="w">' not in cpp
    assert "// see [[not_a_link]]</span>" in cpp  # no link inside a code comment


def test_404_root_absolute_and_tutorial_relative(site):
    nf = site("404.html")
    assert 'href="/css/site.css"' in nf and 'href="/cpp_api.html">C++ API</a>' in nf and 'href="/mex_api.html"' in nf
    tut = site("tutorials/mini_demo.html")
    assert 'href="../css/site.css"' in tut and '<a href="../tutorials.html">Tutorials</a>' in tut
    assert '<link rel="alternate" type="text/markdown" href="../tutorials/mini_demo.md">' in tut


def test_gap_markers_kept_as_placeholders(site):
    assert '<span class="ph">an introduction to the formats</span>' in site("formats.html")
    assert '<p class="lead">Worked examples. <span class="ph">lead text</span></p>' in site("tutorials.html")
    assert '<meta name="description" content="page description">' in site("publications.html")
    for page in ("index.html", "formats.html", "publications.html", "tutorials.html"):
        assert "%%GAP" not in site(page)
    # The Markdown leaves the markers out
    assert "GAP" not in site("formats.md") and "lead text" not in site("tutorials.md")


def test_title_and_attribute_gaps(mini_repo, run_site):
    page = mini_repo / "website_builder/content/privacy.md"
    page.write_text(page.read_text(encoding="utf-8").replace('title = "Privacy"', 'title = "%%GAP: Privacy%%"'),
                    encoding="utf-8")
    assert run_site(mini_repo)[0] == 0
    html = (mini_repo / "website/privacy.html").read_text(encoding="utf-8")
    assert "<title>Privacy · Quadriga-Lib</title>" in html and '<meta property="og:title" content="Privacy">' in html
    assert '<h1><span class="ph">Privacy</span></h1>' in html


def test_release_fails_on_gaps(mini_repo, run_site):
    code, out = run_site(mini_repo, "--release")
    assert code == 1 and "website --release: error:" in out
    assert not (mini_repo / "website").exists()


def test_release_fails_on_replaced_markers(mini_repo, run_site, monkeypatch):
    from qsite import cli
    monkeypatch.setattr(cli.docs_cli.Diagnostics, "gap", lambda self, *a: None)  # an empty gap list
    monkeypatch.setattr(cli.prose, "gap_scan", lambda *a: [])
    code, out = run_site(mini_repo, "--release")
    assert code == 1 and "0 gaps on the list and " in out and "gap markers in the HTML" in out


def test_landing_figures_and_size_warning(mini_repo, run_site, static_copy):
    from qsite import assets
    base = assets.figure(assets.LANDING_FIGURES[0])
    (static_copy / base).parent.mkdir(parents=True, exist_ok=True)
    for v in ("light", "dark"):
        (static_copy / ("%s-%s.webp" % (base, v))).write_bytes(b"\0" * 400_000)
    code, out = run_site(mini_repo)
    assert code == 0, out
    assert "website/%s-light.webp: warning: " % base in out and "[size]" in out
    index = (mini_repo / "website/index.html").read_text(encoding="utf-8")
    assert '<source media="(prefers-color-scheme: dark)" srcset="%s-dark.webp"><img src="%s-light.webp"' % (base, base) in index


def test_external_links_open_in_a_new_tab_and_overview_only_with_intro(mini_repo, run_site):
    faq = mini_repo / "docs_builder/content/faq.md"
    faq.write_text(faq.read_text(encoding="utf-8") + "\n## Platforms\n\n### Windows\n\nSee [Miniforge](https://conda-forge.org/download/).\n\n"
                   "### Linux\n\nText.\n\n## Notes\n\nIntro text.\n\n### First\n\nText.\n", encoding="utf-8")
    code, out = run_site(mini_repo)
    assert code == 0, out
    page = (mini_repo / "website/faq.html").read_text(encoding="utf-8")
    assert '<a href="https://conda-forge.org/download/" target="_blank" rel="noopener">Miniforge</a>' in page
    assert '<summary><span>Platforms</span></summary><ul><li class="sub"><a href="#windows">' in page  # no intro
    assert '<summary><span>Notes</span></summary><ul><li><a href="#notes">Overview</a></li>' in page
    twin = (mini_repo / "website/faq.md").read_text(encoding="utf-8")
    assert "[Miniforge](https://conda-forge.org/download/)" in twin and "_blank" not in twin
