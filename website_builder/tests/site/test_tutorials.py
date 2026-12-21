# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.
"""Tutorial notebooks: executed copies, metadata checks, outputs, headings, pages and twins."""

import base64
import json
import re
import shutil

import pytest

NB = "tutorials/mini_demo.ipynb"            # the notebook (cleared); messages name it
RUN = "tutorials/executed/mini_demo.ipynb"  # its executed copy, which the builder reads


def edit(root, change, name=NB):
    """Change the executed copy; with another name, rename the notebook and its copy."""
    path = root / RUN
    nb = json.loads(path.read_text(encoding="utf-8"))
    change(nb)
    path.unlink()
    (root / "tutorials/executed" / name.split("/")[-1]).write_text(json.dumps(nb), encoding="utf-8")
    if name != NB:
        (root / NB).rename(root / name)


def site(root, rel):
    return (root / "website" / rel).read_text(encoding="utf-8")


def both(root, change, stem="mini_demo"):
    """Change the tutorial metadata of a notebook and of its executed copy alike (a re-run notebook)."""
    for path in (root / "tutorials" / (stem + ".ipynb"), root / "tutorials/executed" / (stem + ".ipynb")):
        nb = json.loads(path.read_text(encoding="utf-8"))
        change(nb["metadata"]["quadriga_tutorial"])
        path.write_text(json.dumps(nb), encoding="utf-8")


def second(root, **meta):
    """A second tutorial mini_zero, a copy of mini_demo with other metadata."""
    for folder in ("tutorials", "tutorials/executed"):
        shutil.copy(root / folder / "mini_demo.ipynb", root / folder / "mini_zero.ipynb")
    both(root, lambda m: m.update(meta), "mini_zero")


def test_metadata_errors(mini_repo, run_site):
    def bad(nb):
        meta = nb["metadata"]["quadriga_tutorial"]
        del meta["title"]
        meta["level"] = "intermediate"
        meta["date"] = "2026-02-30"
        meta["min_version"] = "v9.8"
        del meta["author"]
        meta["order"] = "1"
        meta["dummy"] = True
        del nb["metadata"]["kernelspec"]["language"]
    edit(mini_repo, bad, "tutorials/Bad Name.ipynb")
    code, out = run_site(mini_repo)
    assert code == 1
    for msg in ("notebook file name must match", "metadata.quadriga_tutorial.title: missing",
                "metadata.quadriga_tutorial.order: not an integer", "metadata.quadriga_tutorial.level: one of",
                "metadata.quadriga_tutorial.dummy: unknown key", "metadata.quadriga_tutorial.author: missing",
                "metadata.quadriga_tutorial.date: not a date YYYY-MM-DD",
                "metadata.quadriga_tutorial.min_version: not a release number",
                "metadata.kernelspec.language: missing"):
        assert "tutorials/Bad Name.ipynb: error: " + msg in out


def test_updated_before_date(mini_repo, run_site):
    both(mini_repo, lambda m: m.update(updated="2026-01-30"))
    code, out = run_site(mini_repo)
    assert code == 1 and "%s: error: metadata.quadriga_tutorial.updated: before date" % NB in out


def test_author_dates_and_min_version_values(mini_repo, run_site):
    both(mini_repo, lambda m: m.update(updated=m["date"]))  # a revision on the day of the publication
    assert run_site(mini_repo)[0] == 0
    both(mini_repo, lambda m: m.update(author=" ", updated="2026-2-1", min_version="1.0\n"))
    code, out = run_site(mini_repo)
    assert code == 1
    for msg in ("author: empty", "updated: not a date YYYY-MM-DD", "min_version: not a release number"):
        assert "%s: error: metadata.quadriga_tutorial.%s" % (NB, msg) in out


def test_author_dates_and_min_version(mini_repo, run_site):
    assert run_site(mini_repo)[0] == 0
    line = "A. Author, B. Author · 2026-01-31 · Quadriga-Lib 9.8 or newer"
    assert '<p class="tut-by">%s</p>' % line in site(mini_repo, "tutorials/mini_demo.html")
    assert "\n\n%s\n" % line in site(mini_repo, "tutorials/mini_demo.md")
    index = site(mini_repo, "tutorials.html")
    assert '<span class="tag">Quadriga-Lib 9.8+</span>' in index and "A. Author" not in index
    matlab(mini_repo, author="C. Author", date="2026-03-01", updated="2026-04-01", min_version="9.9")  # may differ
    code, out = run_site(mini_repo)
    assert code == 0, out
    line = "C. Author · 2026-03-01 · updated 2026-04-01 · Quadriga-Lib 9.9 or newer"
    assert '<p class="tut-by">%s</p>' % line in site(mini_repo, "tutorials/matlab/mini_demo.html")
    assert "\n\n%s\n" % line in site(mini_repo, "tutorials/matlab/mini_demo.md")
    index = site(mini_repo, "tutorials.html")
    assert "Quadriga-Lib 9.8+" in index and "Quadriga-Lib 9.9+" not in index  # the index shows the Python variant's


def test_outputs(mini_repo, run_site):
    code, out = run_site(mini_repo)
    assert code == 0, out
    page = site(mini_repo, "tutorials/mini_demo.html")
    assert '<div class="out"><pre>9.9.9</pre></div>' in page  # ANSI codes removed
    assert '<img src="mini_demo/fig-4-1.svg" alt="A black square" loading="lazy">' in page  # SVG before PNG
    assert '<img src="mini_demo/fig-5-1.png" alt="A pixel" loading="lazy"></div><div class="out"><pre>1</pre>' in page
    assert (mini_repo / "website/tutorials/mini_demo/fig-5-1.png").read_bytes().startswith(b"\x89PNG")
    assert site(mini_repo, "tutorials/mini_demo/fig-4-1.svg").startswith("<svg")
    assert "cell-label" not in page and "In [" not in page
    assert "tutorials/mini_demo.ipynb: warning" not in out


def test_output_warnings_and_error(mini_repo, run_site):
    def change(nb):
        cells = nb["cells"]
        cells[1]["execution_count"] = None
        cells[3]["metadata"] = {}
        cells[4]["outputs"].append({"output_type": "display_data", "metadata": {}, "data": {"application/json": {}}})
    edit(mini_repo, change)
    code, out = run_site(mini_repo)
    assert code == 0, out
    assert "tutorials/mini_demo.ipynb: warning: cell 2: code cell without an execution count (not run) [not-run]" in out
    assert "tutorials/mini_demo.ipynb: warning: cell 4: image without metadata.quadriga_tutorial.alt [figure-alt]" in out
    assert "tutorials/mini_demo.ipynb: warning: cell 5: output 3 has no SVG, PNG or plain text; left out [output-type]" in out
    page = site(mini_repo, "tutorials/mini_demo.html")
    assert 'alt="Figure output of cell 4"' in page

    edit(mini_repo, lambda nb: nb["cells"][1]["outputs"].append(
        {"output_type": "error", "ename": "ValueError", "evalue": "x", "traceback": []}))
    code, out = run_site(mini_repo)
    assert code == 1 and "cell 2: the executed copy has a failing cell (ValueError)" in out


def test_headings(mini_repo, run_site):
    def deep(nb):
        nb["cells"][2]["source"].append("\n##### Deep\n")
    edit(mini_repo, deep)
    assert run_site(mini_repo)[0] == 0
    page = site(mini_repo, "tutorials/mini_demo.html")
    assert '<h1>Mini demo</h1>' in page and '<h2 id="set-up">Set-up</h2>' in page
    assert '<h3 id="a-figure">A figure</h3>' in page and "<h4>Deep</h4>" in page
    twin = site(mini_repo, "tutorials/mini_demo.md")
    assert '<a id="set-up"></a>\n## Set-up' in twin and '<a id="a-figure"></a>\n### A figure' in twin
    assert "\n##### Deep\n" in twin  # the twin keeps the source level
    assert "| [Set-up](#set-up) |" in twin  # index of the two h2 headings


def test_heading_errors_name_the_cell(mini_repo, run_site):
    def twice(nb):
        nb["cells"][0]["source"][0] = "## Set-up {#setup}\n"
        nb["cells"][5]["source"].insert(0, "## Again {#setup}\n\n")
    edit(mini_repo, twice)
    code, out = run_site(mini_repo)
    assert code == 1
    assert "tutorials/mini_demo.ipynb: error: cell 6: E-anchor: id 'setup' appears twice on the page" in out


def test_level_one_heading_is_an_error(mini_repo, run_site):
    edit(mini_repo, lambda nb: nb["cells"][0]["source"].__setitem__(0, "# Set-up\n"))
    code, out = run_site(mini_repo)
    assert code == 1
    assert ("tutorials/mini_demo.ipynb: error: cell 1: a notebook starts its sections with ##; the page title "
            "comes from the notebook metadata") in out


def test_pages_twins_and_index(mini_repo, run_site):
    assert run_site(mini_repo)[0] == 0
    twin = site(mini_repo, "tutorials/mini_demo.md")
    assert twin.startswith("# Mini demo\n\nQuadriga-Lib 9.9.9 · Web page: https://quadriga-lib.org/tutorials/mini_demo.html")
    assert "[Download notebook .ipynb](mini_demo.ipynb) · [Markdown .md](mini_demo.md)" in twin
    assert "```python\nimport quadriga_lib\nprint(quadriga_lib.version())\n```\n\n```text\n9.9.9\n```" in twin
    assert "![A black square](mini_demo/fig-4-1.svg)" in twin
    assert "the [FAQ](../faq.md#cite)" in twin
    assert (mini_repo / "website" / NB).read_bytes() == (mini_repo / RUN).read_bytes()  # the executed copy
    page = site(mini_repo, "tutorials/mini_demo.html")
    assert '<a class="dl" href="mini_demo.ipynb">Download notebook <small>.ipynb</small></a>' in page
    index = site(mini_repo, "tutorials.html")
    assert 'href="tutorials/mini_demo.html"' in index and ">Beginner</span>" in index
    assert ">Mini demo</a></h3>" in index and ">about 5 min</span>" in index
    md = site(mini_repo, "tutorials.md")
    assert ("1. [Mini demo](tutorials/mini_demo.md) · Python · beginner · about 5 min · Quadriga-Lib 9.8+ · "
            "A *small* notebook for the "
            "tests.") in md


SERIES = "website_builder/content/tutorials/demo.md"


def test_series(mini_repo, run_site):
    code, out = run_site(mini_repo)
    assert code == 0, out
    assert "series-empty" not in out
    index = site(mini_repo, "tutorials.html")
    assert '<section class="tut-series" id="demo"><h2>Demo series</h2>' in index
    assert "What the <em>demo</em> series covers." in index
    assert '<h3 id="before-you-start">Before you start</h3>' in index  # series headings one level down
    assert ('<span class="tut-part">Part 1</span><h3><a class="tut-link" href="tutorials/mini_demo.html">Mini demo'
            '</a></h3>') in index
    assert '<summary><span>Demo series</span><span class="count">1</span></summary>' in index  # sidebar, closed
    assert '<li class="sub"><a href="tutorials/mini_demo.html">Mini demo</a></li>' in index
    md = site(mini_repo, "tutorials.md")
    assert '<a id="demo"></a>\n## Demo series\n\nWhat the *demo* series covers.' in md
    assert '<a id="before-you-start"></a>\n### Before you start' in md
    page = site(mini_repo, "tutorials/mini_demo.html")
    assert '<a href="../tutorials.html#demo">Demo series</a></p>' in page  # breadcrumb
    assert '<span class="tut-part">Part 1 of 1</span>' in page
    assert '<a class="current" href="mini_demo.html" aria-current="page">Mini demo</a>' in page
    assert "tut-pager" not in page  # a series of one has no previous or next
    assert "\n\nPart 1 of 1 of [Demo series](../tutorials.md#demo)\n" in site(mini_repo, "tutorials/mini_demo.md")


def test_series_order_and_pager(mini_repo, run_site):
    second(mini_repo, order=0, title="Zero")
    code, out = run_site(mini_repo)
    assert code == 0, out
    index = site(mini_repo, "tutorials.html")
    assert index.index(">Zero</a></h3>") < index.index(">Mini demo</a></h3>")
    page = site(mini_repo, "tutorials/mini_demo.html")
    assert '<span class="tut-part">Part 2 of 2</span>' in page
    assert '<a class="prev" href="mini_zero.html"><small>← Previous</small><span>Zero</span></a>' in page
    assert 'class="next"' not in page
    zero = site(mini_repo, "tutorials/mini_zero.html")
    assert '<a class="next" href="mini_demo.html"><small>Next →</small><span>Mini demo</span></a>' in zero
    assert 'class="prev"' not in zero and '<ol class="tut-parts numbered">' in zero
    assert ("Part 2 of 2 of [Demo series](../tutorials.md#demo) · Previous: [Zero](mini_zero.md)\n"
            in site(mini_repo, "tutorials/mini_demo.md"))
    assert ("Part 1 of 2 of [Demo series](../tutorials.md#demo) · Next: [Mini demo](mini_demo.md)\n"
            in site(mini_repo, "tutorials/mini_zero.md"))


def test_series_order_and_repeated_headings(mini_repo, run_site):
    content = mini_repo / "website_builder/content/tutorials"
    (content / "early.md").write_text('+++\ntitle = "Early"\norder = 0\n+++\n\n## Before you start\n\nText.\n',
                                      encoding="utf-8")
    second(mini_repo, series="early")
    code, out = run_site(mini_repo)
    assert code == 0, out
    index = site(mini_repo, "tutorials.html")
    assert index.index('id="early"') < index.index('id="demo"')  # series by order
    assert '<h3 id="before-you-start">' in index and '<h3 id="before-you-start-2">' in index  # one set of ids


def test_unknown_series(mini_repo, run_site):
    both(mini_repo, lambda m: m.update(series="nope"))
    code, out = run_site(mini_repo)
    assert code == 1
    assert ("tutorials/mini_demo.ipynb: error: metadata.quadriga_tutorial.series: no series file "
            "website_builder/content/tutorials/nope.md") in out
    shutil.rmtree(mini_repo / "tutorials/executed")  # checked in the committed notebook, run or not
    code, out = run_site(mini_repo)
    assert code == 1 and "tutorials/mini_demo.ipynb: error: metadata.quadriga_tutorial.series: no series" in out


def test_executed_copy_with_other_metadata(mini_repo, run_site):
    edit(mini_repo, lambda nb: nb["metadata"]["quadriga_tutorial"].pop("series"))  # run before the key was set
    code, out = run_site(mini_repo)
    assert code == 0, out
    assert ("tutorials/mini_demo.ipynb: warning: the executed copy tutorials/executed/mini_demo.ipynb has other "
            "tutorial metadata than the notebook (make tutorials) [not-executed]") in out
    assert "series-empty" not in out  # the notebook names the series
    code, out = run_site(mini_repo, "--release")
    assert code == 1 and "tutorials/mini_demo.ipynb: error: the executed copy" in out


def test_tutorials_without_series(mini_repo, run_site):
    both(mini_repo, lambda m: m.pop("series"))
    second(mini_repo, title="Two", order=2)
    code, out = run_site(mini_repo)
    assert code == 0, out
    assert ("%s: warning: no notebook names this series (metadata.quadriga_tutorial.series) [series-empty]"
            % SERIES) in out
    index = site(mini_repo, "tutorials.html")
    assert '<section class="tut-series" id="demo"><h2>Demo series</h2>' in index  # kept, without tutorials
    assert '<section class="tut-series" id="other"><h2>Other tutorials</h2>' in index
    assert ">Mini demo</a></h3>" in index and 'class="tut-part"' not in index
    page = site(mini_repo, "tutorials/mini_demo.html")
    assert 'class="tut-part"' not in page and "tut-pager" not in page  # no parts, no previous and next
    assert '<ol class="tut-parts">' in page and 'href="mini_zero.html">Two</a>' in page
    md = site(mini_repo, "tutorials.md")
    assert "## Other tutorials\n\n- [Mini demo](tutorials/mini_demo.md) · " in md
    assert "\n- [Two](tutorials/mini_zero.md) · " in md
    assert "Part " not in site(mini_repo, "tutorials/mini_demo.md")


def test_links_in_titles_and_headings(mini_repo, run_site):
    path = mini_repo / SERIES
    path.write_text(path.read_text(encoding="utf-8").replace('"Demo series"', '"Demo [FAQ](faq.html)"'),
                    encoding="utf-8")
    edit(mini_repo, lambda nb: nb["cells"].append(
        {"cell_type": "markdown", "metadata": {}, "source": ["## About [the FAQ](faq.html)"]}))
    code, out = run_site(mini_repo)
    assert code == 0, out
    page = site(mini_repo, "tutorials/mini_demo.html")
    assert '<a href="../tutorials.html#demo">Demo FAQ</a></p>' in page  # inside links as plain text
    assert "Part 1 of 1 of [Demo FAQ](../tutorials.md#demo)" in site(mini_repo, "tutorials/mini_demo.md")
    assert '<li class="sub"><a href="#about-the-faq">About the FAQ</a></li>' in page


def test_series_id_clash(mini_repo, run_site):
    (mini_repo / SERIES).rename(mini_repo / "website_builder/content/tutorials/content.md")
    both(mini_repo, lambda m: m.update(series="content"))
    code, out = run_site(mini_repo)
    assert code == 1
    assert ("website_builder/content/tutorials/content.md: error: E-anchor: the series id 'content' is already "
            "an id on tutorials.html") in out


def test_series_id_clash_with_index_heading(mini_repo, run_site):
    with open(mini_repo / "website_builder/content/tutorials.md", "a", encoding="utf-8") as f:
        f.write("\n## Demo\n\nText.\n\n## Other\n\nText.\n")
    code, out = run_site(mini_repo)
    assert code == 1
    assert ("%s: error: E-anchor: the series id 'demo' is already an id on tutorials.html" % SERIES) in out
    assert re.search(r"website_builder/content/tutorials\.md:11: error: E-anchor: the id 'other' is the section "
                     r"of the tutorials without a series", out), out


def test_no_tutorials(mini_repo, run_site):
    (mini_repo / NB).unlink()
    code, out = run_site(mini_repo)
    assert code == 0 and "not-executed" not in out
    assert "tut-row" not in site(mini_repo, "tutorials.html")
    assert "tutorials/mini_demo" not in site(mini_repo, "tutorials.md")
    assert not (mini_repo / "website/tutorials/mini_demo.html").exists()


def test_not_executed(mini_repo, run_site):
    shutil.rmtree(mini_repo / "tutorials/executed")
    code, out = run_site(mini_repo)
    assert code == 0, out
    assert ("tutorials/executed: warning: missing: the tutorials have not been run (make tutorials); the tutorials "
            "page lists none [not-executed]") in out
    index = site(mini_repo, "tutorials.html")
    assert "<h1>Tutorials</h1>" in index and "tut-row" not in index
    assert '<section class="tut-series" id="demo"><h2>Demo series</h2>' in index  # the series stays
    assert "series-empty" not in out
    assert not (mini_repo / "website/tutorials/mini_demo.html").exists()
    code, out = run_site(mini_repo, "--release")
    assert code == 1 and "tutorials/executed: error: missing: the tutorials have not been run" in out


def test_executed_copy_missing(mini_repo, run_site):
    (mini_repo / RUN).unlink()
    code, out = run_site(mini_repo)
    assert code == 0, out
    assert ("tutorials/mini_demo.ipynb: warning: no executed copy tutorials/executed/mini_demo.ipynb "
            "(make tutorials); left out [not-executed]") in out
    assert "tut-row" not in site(mini_repo, "tutorials.html")
    code, out = run_site(mini_repo, "--release")
    assert code == 1 and "tutorials/mini_demo.ipynb: error: no executed copy" in out


def test_executed_copy_without_notebook_is_ignored(mini_repo, run_site):
    (mini_repo / NB).unlink()  # a deleted tutorial whose executed copy is still there
    code, out = run_site(mini_repo)
    assert code == 0 and "mini_demo" not in out
    assert not (mini_repo / "website/tutorials/mini_demo.html").exists()


def link_to_tutorials(root, *stems):
    """Append a link to each tutorials/<stem>.html to a content page that becomes faq.html and faq.md."""
    with open(root / "docs_builder/content/faq.md", "a", encoding="utf-8") as f:
        f.write("\n" + " ".join("[%s](tutorials/%s.html)" % (s, s) for s in stems) + "\n")


def test_link_to_unrun_tutorial(mini_repo, run_site):
    link_to_tutorials(mini_repo, "mini_demo")
    code, out = run_site(mini_repo)
    assert code == 0 and "link target" not in out, out  # with its executed copy the link resolves
    for remove in (lambda: (mini_repo / RUN).unlink(), lambda: shutil.rmtree(mini_repo / "tutorials/executed")):
        remove()
        code, out = run_site(mini_repo)
        assert code == 0, out
        assert re.search(r"website/faq\.html:\d+: warning: link target left out: tutorials/mini_demo\.html "
                         r"\(tutorial not run, make tutorials\) \[not-executed\]", out)
        assert re.search(r"website/faq\.md:\d+: warning: link target left out: "
                         r"https://quadriga-lib\.org/tutorials/mini_demo\.md \(tutorial not run", out)
        assert "link target missing" not in out
        code, out = run_site(mini_repo, "--release")
        assert code == 1 and re.search(r"tutorials/(mini_demo\.ipynb|executed): error: ", out), out


def test_link_to_missing_tutorial(mini_repo, run_site):
    link_to_tutorials(mini_repo, "mini_dmeo")  # no notebook of that name: an error with or without executed copies
    for remove in (lambda: None, lambda: shutil.rmtree(mini_repo / "tutorials/executed")):
        remove()
        code, out = run_site(mini_repo)
        assert code == 1
        assert re.search(r"website/faq\.html:\d+: error: link target missing: tutorials/mini_dmeo\.html", out)
        assert re.search(r"website/faq\.md:\d+: error: link target missing: "
                         r"https://quadriga-lib\.org/tutorials/mini_dmeo\.md", out)


# MATLAB variants: tutorials/matlab/<stem>.ipynb, executed into tutorials/executed/matlab/, pages in tutorials/matlab/

MNB = "tutorials/matlab/mini_demo.ipynb"
MRUN = "tutorials/executed/matlab/mini_demo.ipynb"


def matlab(root, stem="mini_demo", kernel="octave", **meta):
    """A MATLAB variant of a Python tutorial: a copy of its notebook and executed copy with an Octave kernel, the
    code cells fenced as MATLAB and the first stream output ending in CRLF, as Octave writes it."""
    for src, dst in (("tutorials", "tutorials/matlab"), ("tutorials/executed", "tutorials/executed/matlab")):
        path = root / src / (stem + ".ipynb")
        nb = json.loads(path.read_text(encoding="utf-8"))
        nb["metadata"]["kernelspec"] = {"name": kernel, "display_name": kernel.capitalize(), "language": kernel}
        nb["metadata"]["quadriga_tutorial"].update(meta)
        for c in nb["cells"]:
            for o in c.get("outputs", []):
                if o.get("output_type") == "stream":
                    o["text"] = "".join(o["text"]).rstrip("\n") + "\r\n"
        (root / dst).mkdir(parents=True, exist_ok=True)
        (root / dst / (stem + ".ipynb")).write_text(json.dumps(nb), encoding="utf-8")


def test_variants_python_only(mini_repo, run_site):
    assert run_site(mini_repo)[0] == 0
    page = site(mini_repo, "tutorials/mini_demo.html")
    assert ('<div class="tut-meta"><span class="tut-part">Part 1 of 1</span><a class="pill" aria-current="page" '
            'href="mini_demo.html">Python</a><span class="pill none" title="No MATLAB variant">MATLAB –</span>'
            '<span class="tag">Beginner</span>') in page
    index = site(mini_repo, "tutorials.html")
    assert ('<a class="pill" href="tutorials/mini_demo.html">Python</a><span class="pill none" '
            'title="No MATLAB variant">MATLAB –</span>') in index
    assert "\n\nNot in: MATLAB\n" in site(mini_repo, "tutorials/mini_demo.md")
    assert "· Python · beginner · about 5 min · Quadriga-Lib 9.8+ · A *small* notebook for the tests. · Not in: MATLAB\n" in \
        site(mini_repo, "tutorials.md")


def test_variants_both(mini_repo, run_site):
    matlab(mini_repo, summary="The MATLAB *variant*.", duration_min=7)  # may differ; the index shows Python's
    code, out = run_site(mini_repo)
    assert code == 0, out
    assert "mini_demo.ipynb: " not in out
    py = site(mini_repo, "tutorials/mini_demo.html")
    assert ('<a class="pill" aria-current="page" href="mini_demo.html">Python</a>'
            '<a class="pill" href="matlab/mini_demo.html">MATLAB</a>') in py
    m = site(mini_repo, "tutorials/matlab/mini_demo.html")
    assert ('<a class="pill" href="../mini_demo.html">Python</a>'
            '<a class="pill" aria-current="page" href="mini_demo.html">MATLAB</a><span class="tag">Beginner</span>'
            '<span class="tag">about 7 min</span>') in m
    assert '<a href="../../tutorials.html#demo">Demo series</a></p>' in m  # breadcrumb from one folder deeper
    assert 'class="language-matlab"' in m and '<div class="out"><pre>9.9.9</pre></div>' in m  # CRLF removed
    assert '<img src="mini_demo/fig-4-1.svg"' in m
    assert site(mini_repo, "tutorials/matlab/mini_demo/fig-4-1.svg").startswith("<svg")
    assert '<a class="current" href="mini_demo.html" aria-current="page">Mini demo</a>' in m
    assert (mini_repo / "website" / MNB).read_bytes() == (mini_repo / MRUN).read_bytes()
    index = site(mini_repo, "tutorials.html")
    assert index.count('class="tut-row"') == 1  # one entry for both variants
    assert '<a class="tut-link" href="tutorials/mini_demo.html">Mini demo</a>' in index
    assert ('<a class="pill" href="tutorials/mini_demo.html">Python</a>'
            '<a class="pill" href="tutorials/matlab/mini_demo.html">MATLAB</a>') in index
    assert "A <em>small</em> notebook for the tests." in index and "variant" not in index
    twin = site(mini_repo, "tutorials/matlab/mini_demo.md")
    assert "Web page: https://quadriga-lib.org/tutorials/matlab/mini_demo.html" in twin
    assert "\n\nAlso in: [Python](../mini_demo.md)\n" in twin
    assert "Part 1 of 1 of [Demo series](../../tutorials.md#demo)" in twin
    assert "```matlab\nimport quadriga_lib" in twin
    assert "the [FAQ](../../faq.md#cite)" in twin
    assert "\n\nAlso in: [MATLAB](matlab/mini_demo.md)\n" in site(mini_repo, "tutorials/mini_demo.md")
    assert ("1. [Mini demo](tutorials/mini_demo.md) · Python · beginner · about 5 min · Quadriga-Lib 9.8+ · "
            "A *small* notebook for the "
            "tests. · Also in: [MATLAB](tutorials/matlab/mini_demo.md)\n") in site(mini_repo, "tutorials.md")


def test_variants_matlab_only(mini_repo, run_site):
    matlab(mini_repo)
    (mini_repo / NB).unlink()
    code, out = run_site(mini_repo)
    assert code == 0, out
    assert not (mini_repo / "website/tutorials/mini_demo.html").exists()
    index = site(mini_repo, "tutorials.html")
    assert '<a class="tut-link" href="tutorials/matlab/mini_demo.html">Mini demo</a>' in index
    assert ('<span class="pill none" title="No Python variant">Python –</span>'
            '<a class="pill" href="tutorials/matlab/mini_demo.html">MATLAB</a>') in index
    assert '<li class="sub"><a href="tutorials/matlab/mini_demo.html">Mini demo</a></li>' in index  # sidebar
    m = site(mini_repo, "tutorials/matlab/mini_demo.html")
    assert '<span class="pill none" title="No Python variant">Python –</span>' in m
    assert "1. [Mini demo](tutorials/matlab/mini_demo.md) · MATLAB · " in site(mini_repo, "tutorials.md")


def test_variant_metadata_must_match(mini_repo, run_site):
    matlab(mini_repo, title="Other", level="advanced", order=3, series="")
    code, out = run_site(mini_repo)
    assert code == 1
    for key in ("title", "level", "order", "series"):
        assert ("%s: error: metadata.quadriga_tutorial.%s: differs from the Python variant %s" % (MNB, key, NB)) in out


def test_variant_folder_and_kernel(mini_repo, run_site):
    matlab(mini_repo, kernel="python")
    code, out = run_site(mini_repo)
    assert code == 1
    assert ("%s: error: metadata.kernelspec.language: a notebook in tutorials/matlab needs the Octave or MATLAB "
            "kernel" % MNB) in out
    shutil.rmtree(mini_repo / "tutorials/matlab")
    edit(mini_repo, lambda nb: nb["metadata"]["kernelspec"].update(language="octave"))
    code, out = run_site(mini_repo)
    assert code == 1
    assert ("%s: error: metadata.kernelspec.language: a MATLAB or Octave notebook belongs in tutorials/matlab"
            % NB) in out


def test_variant_sidebar_and_pager_fall_back(mini_repo, run_site):
    second(mini_repo, order=2, title="Two")  # Python only
    matlab(mini_repo)
    code, out = run_site(mini_repo)
    assert code == 0, out
    m = site(mini_repo, "tutorials/matlab/mini_demo.html")
    assert '<li><a href="../mini_zero.html">Two <span class="tag">Python</span></a></li>' in m
    assert ('<a class="next" href="../mini_zero.html"><small>Next → (Python)</small><span>Two</span></a>') in m
    zero = site(mini_repo, "tutorials/mini_zero.html")
    assert '<li><a href="mini_demo.html">Mini demo</a></li>' in zero  # its own language exists
    assert "Next: [Two](../mini_zero.md) (Python)" in site(mini_repo, "tutorials/matlab/mini_demo.md")


def test_variant_not_executed(mini_repo, run_site):
    matlab(mini_repo)
    (mini_repo / MRUN).unlink()
    link_to_tutorials(mini_repo, "matlab/mini_demo")
    code, out = run_site(mini_repo)
    assert code == 0, out
    assert ("%s: warning: no executed copy %s (make tutorials); left out [not-executed]" % (MNB, MRUN)) in out
    assert re.search(r"website/faq\.html:\d+: warning: link target left out: tutorials/matlab/mini_demo\.html", out)
    assert not (mini_repo / "website/tutorials/matlab/mini_demo.html").exists()
    page = site(mini_repo, "tutorials/mini_demo.html")
    assert '<span class="pill none" title="No MATLAB variant">MATLAB –</span>' in page
    code, out = run_site(mini_repo, "--release")
    assert code == 1 and "%s: error: no executed copy" % MNB in out


def test_consecutive_printed_outputs_share_one_box(mini_repo, run_site):
    edit(mini_repo, lambda nb: nb["cells"][1]["outputs"].append({"output_type": "stream", "name": "stdout",
                                                                 "text": "second\r\n"}))
    assert run_site(mini_repo)[0] == 0
    assert '<div class="out"><pre>9.9.9\nsecond</pre></div>' in site(mini_repo, "tutorials/mini_demo.html")
    edit(mini_repo, lambda nb: nb["cells"][1]["outputs"].append({"output_type": "stream", "name": "stderr",
                                                                 "text": "warning: w\n"}))
    assert run_site(mini_repo)[0] == 0
    page = site(mini_repo, "tutorials/mini_demo.html")  # another stream starts a new box
    assert '<pre>9.9.9\nsecond</pre></div><div class="out"><pre>warning: w</pre>' in page

    def parts(nb):  # as the MATLAB kernel prints fprintf('x = %d m\n', 5): in pieces, joined without breaks
        nb["cells"][1]["outputs"] = [{"output_type": "stream", "name": "stdout", "text": t} for t in ("x =", " 5", " m", "\n")]
    edit(mini_repo, parts)
    assert run_site(mini_repo)[0] == 0
    assert '<div class="out"><pre>x = 5 m</pre></div>' in site(mini_repo, "tutorials/mini_demo.html")


def test_variant_fallback_to_matlab(mini_repo, run_site):
    second(mini_repo, order=0, title="Zero")
    matlab(mini_repo, stem="mini_zero")
    (mini_repo / "tutorials/mini_zero.ipynb").unlink()  # part 1 exists in MATLAB only
    code, out = run_site(mini_repo)
    assert code == 0, out
    page = site(mini_repo, "tutorials/mini_demo.html")
    assert '<li><a href="matlab/mini_zero.html">Zero <span class="tag">MATLAB</span></a></li>' in page
    assert '<a class="prev" href="matlab/mini_zero.html"><small>← Previous (MATLAB)</small>' in page
    assert "Previous: [Zero](matlab/mini_zero.md) (MATLAB)" in site(mini_repo, "tutorials/mini_demo.md")


SVG = '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="10"><rect width="20" height="10"/></svg>'


def drawing(root, name="mini_demo/box.svg", text=SVG):
    path = root / "tutorials/drawings" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def markdown_cell(root, source, run=RUN, **cell):
    """Add a Markdown cell at the end of an executed copy, in the format of Jupyter."""
    path = root / run
    nb = json.loads(path.read_text(encoding="utf-8"))
    nb["cells"].append({"cell_type": "markdown", "id": "new", "metadata": {}, "source": source, **cell})
    path.write_text(json.dumps(nb), encoding="utf-8")


def download(root, rel="tutorials/mini_demo.ipynb"):
    return json.loads(site(root, rel))


def test_drawing(mini_repo, run_site):
    drawing(mini_repo)
    markdown_cell(mini_repo, "Before\n\n![A box](drawings/mini_demo/box.svg)\n\nAfter")
    run = (mini_repo / RUN).read_bytes()
    code, out = run_site(mini_repo)
    assert code == 0, out
    assert "mini_demo.ipynb: " not in out
    assert '<img src="mini_demo/drawings/mini_demo/box.svg" alt="A box"' in site(mini_repo, "tutorials/mini_demo.html")
    assert "![A box](mini_demo/drawings/mini_demo/box.svg)" in site(mini_repo, "tutorials/mini_demo.md")
    assert site(mini_repo, "tutorials/mini_demo/drawings/mini_demo/box.svg") == SVG
    # Only the cell with the drawing differs from the executed copy, which itself does not change
    nb, ran = download(mini_repo), json.loads(run)
    cell = nb["cells"].pop()
    ran["cells"].pop()
    assert nb == ran and (mini_repo / RUN).read_bytes() == run
    assert "".join(cell["source"]) == "Before\n\n![A box](attachment:drawing-1.png)\n\nAfter"
    png = base64.b64decode(cell["attachments"]["drawing-1.png"]["image/png"])
    assert png.startswith(b"\x89PNG\r\n\x1a\n") and png[16:24] == b"\0\0\0\x14\0\0\0\x0a"  # 20 x 10 pixels


def test_drawing_in_both_variants(mini_repo, run_site):
    matlab(mini_repo)
    drawing(mini_repo)
    markdown_cell(mini_repo, "![A box](drawings/mini_demo/box.svg)")
    markdown_cell(mini_repo, "![A box](../drawings/mini_demo/box.svg)", MRUN)  # relative to the notebook, not its copy
    code, out = run_site(mini_repo)
    assert code == 0, out
    for rel in ("tutorials/mini_demo", "tutorials/matlab/mini_demo"):
        assert '<img src="mini_demo/drawings/mini_demo/box.svg" alt="A box"' in site(mini_repo, rel + ".html")
        assert "![A box](mini_demo/drawings/mini_demo/box.svg)" in site(mini_repo, rel + ".md")
        assert site(mini_repo, rel + "/drawings/mini_demo/box.svg") == SVG
        assert "drawing-1.png" in download(mini_repo, rel + ".ipynb")["cells"][-1]["attachments"]


def test_drawings_with_the_same_file_name(mini_repo, run_site):
    other = SVG.replace('<svg xmlns="http://www.w3.org/2000/svg" width="20"', '<svg xmlns="http://www.w3.org/2000/svg" width="30"')
    drawing(mini_repo, "a/box.svg")
    drawing(mini_repo, "b/box.svg", other)
    markdown_cell(mini_repo, "![A](drawings/a/box.svg) ![B](drawings/b/box.svg)")
    code, out = run_site(mini_repo)
    assert code == 0, out
    assert site(mini_repo, "tutorials/mini_demo/drawings/a/box.svg") == SVG
    assert site(mini_repo, "tutorials/mini_demo/drawings/b/box.svg") == other
    cell = download(mini_repo)["cells"][-1]
    assert "".join(cell["source"]) == "![A](attachment:drawing-1.png) ![B](attachment:drawing-2.png)"
    png = [base64.b64decode(cell["attachments"]["drawing-%d.png" % k]["image/png"]) for k in (1, 2)]
    assert [p[19] for p in png] == [20, 30]  # widths


def test_drawing_links_in_code_stay(mini_repo, run_site):
    drawing(mini_repo)
    tick = chr(96)
    example = "![A box](drawings/mini_demo/box.svg)"
    code_text = "%s%s%s and\n\n%s\n%s\n![x](attachment:y.png)\n%s\n" % (tick, example, tick, tick * 3, example, tick * 3)
    markdown_cell(mini_repo, code_text)
    run = (mini_repo / RUN).read_bytes()
    code, out = run_site(mini_repo)
    assert code == 0, out
    assert (mini_repo / "website" / NB).read_bytes() == run  # nothing to embed: an exact copy
    assert not (mini_repo / "website/tutorials/mini_demo/drawings").exists()
    markdown_cell(mini_repo, code_text + "\n" + example)  # one real link next to the examples
    assert run_site(mini_repo)[0] == 0
    assert "".join(download(mini_repo)["cells"][-1]["source"]) == code_text + "\n![A box](attachment:drawing-1.png)"


def test_notebook_without_drawings_is_an_exact_copy(mini_repo, run_site):
    drawing(mini_repo)
    assert run_site(mini_repo)[0] == 0
    assert (mini_repo / "website" / NB).read_bytes() == (mini_repo / RUN).read_bytes()


@pytest.mark.parametrize("source, message", [
    ("![A](drawings/mini_demo/none.svg)", "drawing 'drawings/mini_demo/none.svg' does not exist"),
    ("![](drawings/mini_demo/box.svg)", "drawing 'drawings/mini_demo/box.svg' has no alt text"),
    ("![A](drawings/mini_demo/bad.svg)", "drawing 'drawings/mini_demo/bad.svg' is not an SVG file"),
    ("![A](drawings/mini_demo/html.svg)", "drawing 'drawings/mini_demo/html.svg' is not an SVG file"),
    ("![A](../drawings/mini_demo/box.svg)", "drawing '../drawings/mini_demo/box.svg' is not in tutorials/drawings"),
    ("![A](drawings/../../box.svg)", "drawing 'drawings/../../box.svg' is not in tutorials/drawings"),
    ("![A](drawings/mini_demo/box.png)", "drawing 'drawings/mini_demo/box.png' is not an SVG file"),
    ("![A](drawings/mini_demo/no_ns.svg)", "drawing 'drawings/mini_demo/no_ns.svg' is not an SVG file"),
    ("![A](attachment:box.png)", "attached image 'box.png'"),
])
def test_drawing_errors_name_the_cell(mini_repo, run_site, source, message):
    drawing(mini_repo)
    drawing(mini_repo, "mini_demo/bad.svg", "<svg")
    drawing(mini_repo, "mini_demo/html.svg", "<html/>")
    drawing(mini_repo, "mini_demo/no_ns.svg", '<svg width="20" height="10"/>')  # resvg takes it, browsers do not
    drawing(mini_repo, "mini_demo/box.png", "x")
    (mini_repo / "box.svg").write_text(SVG, encoding="utf-8")
    markdown_cell(mini_repo, source)
    code, out = run_site(mini_repo)
    assert code == 1 and "%s: error: cell 7: %s" % (NB, message) in out


def test_drawing_converter_errors(mini_repo, run_site, monkeypatch):
    from qsite import tutorials
    drawing(mini_repo)
    markdown_cell(mini_repo, "![A box](drawings/mini_demo/box.svg)")
    monkeypatch.setattr(tutorials, "SVG_TO_PNG", "no-such-converter")
    code, out = run_site(mini_repo)
    assert code == 1 and "cell 7: no-such-converter not found on PATH" in out
    monkeypatch.undo()
    drawing(mini_repo, text='<svg xmlns="http://www.w3.org/2000/svg" width="0" height="0"/>')  # resvg rejects this size
    code, out = run_site(mini_repo)
    assert code == 1 and "cell 7: drawing 'drawings/mini_demo/box.svg': resvg: " in out


@pytest.mark.parametrize("part", [
    '<text x="1" y="9" font-family="No Such Font 123">A</text>',   # the text would be missing
    '<image href="no_such_file.png" width="5" height="5"/>',
])
def test_drawing_converter_warning_is_an_error(mini_repo, run_site, part):
    drawing(mini_repo, text=SVG.replace("</svg>", part + "</svg>"))  # resvg warns, but exits with code 0
    markdown_cell(mini_repo, "![A box](drawings/mini_demo/box.svg)")
    code, out = run_site(mini_repo)
    assert code == 1 and "cell 7: drawing 'drawings/mini_demo/box.svg': resvg: " in out


@pytest.mark.parametrize("source", [
    "Text without a link", "![A][a]\n\n[a]: attachment:a.png", '![A](attachment:a.png "Title")',
    "![A](attachment:a.png)", "![A box](drawings/mini_demo/box.svg)",
])
def test_attachments_are_errors(mini_repo, run_site, source):
    drawing(mini_repo)
    markdown_cell(mini_repo, source, attachments={"a.png": {"image/png": "iVBORw0KGgo="}})
    code, out = run_site(mini_repo)
    assert code == 1 and out.count("%s: error: cell 7: attached image 'a.png'" % NB) == 1


def test_drawing_with_title_and_crlf(mini_repo, run_site):
    drawing(mini_repo)
    markdown_cell(mini_repo, ["One\r\n", "\r\n", '![A box](drawings/mini_demo/box.svg "A title")'])
    code, out = run_site(mini_repo)
    assert code == 0, out
    assert 'src="mini_demo/drawings/mini_demo/box.svg"' in site(mini_repo, "tutorials/mini_demo.html")
    assert "".join(download(mini_repo)["cells"][-1]["source"]).endswith('![A box](attachment:drawing-1.png "A title")')
