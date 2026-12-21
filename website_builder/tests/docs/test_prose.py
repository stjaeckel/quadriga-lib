# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.
"""Prose pages: front matter, publications data, build variables, heading ids, gap markers."""

import re

import pytest

from qdocs import cli, config, prose, render_md

CONTENT = "docs_builder/content"


def page(tmp_path, text, name="page.md"):
    (tmp_path / name).write_text(text, encoding="utf-8")
    diag = cli.Diagnostics()
    return prose.read_page(tmp_path / name, diag, tmp_path), diag


def error_ids(diag):
    """[(line, error id)] of the errors, without the message text."""
    out = []
    for ln in diag.lines:
        m = re.match(r"^[^:]+:(\d+): error: (E-[a-z-]+):", ln)
        if m:
            out.append((int(m.group(1)), m.group(2)))
    return out


def errors(diag):
    return [ln for ln in diag.lines if ": error: " in ln]


FRONT = '+++\ntitle = "T"\ndescription = "D"\n+++\n'


def test_front_matter(tmp_path):
    p, diag = page(tmp_path, '+++\ntitle = "T"\ndescription = "D"\nlead = "L"\n+++\n\nBody\n')
    assert errors(diag) == [] and (p.title, p.description, p.lead, p.body, p.body_line) == ("T", "D", "L", ["", "Body"], 6)
    assert p.page_id == "page"


@pytest.mark.parametrize("text, message", [
    ("title = 1\n", "page.md: error: front matter: title: not a string"),
    ('title = "T"\n', "page.md: error: front matter: description: missing"),
    ('title = "T"\ndescription = "D"\nllms_summary = "x"\n', "page.md: error: front matter: llms_summary: unknown key"),
    ('title = = "T"\n', "page.md:2: error: TOML: "),
])
def test_front_matter_errors(tmp_path, text, message):
    _, diag = page(tmp_path, "+++\n" + text + "+++\nBody\n")
    assert any(e.startswith(message) for e in errors(diag)), diag.lines


def test_front_matter_extra_keys_and_missing_delimiters(tmp_path):
    p, diag = page(tmp_path, '+++\ntitle = "T"\ndescription = "D"\nllms_summary = "S"\n+++\n', "faq.md")
    assert errors(diag) == [] and p.extra == {"llms_summary": "S"}
    _, diag = page(tmp_path, "# No front matter\n")
    assert len(errors(diag)) == 1 and errors(diag)[0].startswith("page.md:1: error: ")


def test_block_errors_on_a_prose_page(tmp_path):
    _, diag = page(tmp_path, FRONT + "\n# Title\n\n| a |\n| - |\nText\n")
    assert sorted(error_ids(diag)) == [(6, "E-heading"), (10, "E-table")]  # lines counted from the top of the file


def test_build_variables(tmp_path):
    config.VARIABLES["version"] = "9.9.9"
    p, diag = page(tmp_path, FRONT.replace('"T"', '"T {{ version }}"') +
                   "Version {{version}}, {{ github_url }}.\n```\nv{{ version }}\n```\n{{ nosuch }}\n")
    assert p.title == "T 9.9.9"
    assert p.body[:3] == ["Version 9.9.9, https://github.com/stjaeckel/quadriga-lib.", "```", "v9.9.9"]
    assert len(errors(diag)) == 1 and errors(diag)[0].startswith("page.md:9: error: ") and "nosuch" in errors(diag)[0]


def test_publications_key_check(tmp_path):
    good = ('[page]\ntitle = "P"\ndescription = "D"\nlead = "L"\n[[group]]\nid = "g"\ntitle = "G"\n'
            '[[group.entry]]\nyear = 2020\ntitle = "T"\nauthors = "A"\nvenue = "V"\nlink = [{label = "PDF", url = "x.pdf"}]\n')
    (tmp_path / "p.toml").write_text(good, encoding="utf-8")
    diag = cli.Diagnostics()
    assert prose.read_publications(tmp_path / "p.toml", diag, tmp_path)["group"][0]["id"] == "g"
    bad = (good.replace("year = 2020\n", "").replace('venue = "V"', 'venue = "V"\npages = "1-2"')
           .replace('[{label = "PDF", url = "x.pdf"}]', "[]") + '[[group]]\nid = "h"\ntitle = 3\n[[group.entry]]\n'
           'year = "2021"\ntitle = "T"\nauthors = "A"\nvenue = "V"\nlink = [{label = "L"}]\n')
    (tmp_path / "p.toml").write_text(bad, encoding="utf-8")
    diag = cli.Diagnostics()
    assert prose.read_publications(tmp_path / "p.toml", diag, tmp_path) is None
    assert [e.split("error: ")[1] for e in errors(diag)] == [
        "group[1].entry[1].pages: unknown key", "group[1].entry[1].year: missing", "group[1].entry[1].link: empty list",
        "group[2].title: not a string", "group[2].entry[1].year: not an integer", "group[2].entry[1].link[1].url: missing"]
    # An entry id is an anchor of the page: it must differ from the group ids and the other entry ids
    dup = good.replace("[[group.entry]]\n", '[[group.entry]]\nid = "g"\n', 1)
    (tmp_path / "p.toml").write_text(dup, encoding="utf-8")
    diag = cli.Diagnostics()
    prose.read_publications(tmp_path / "p.toml", diag, tmp_path)
    assert [e.split("error: ")[1] for e in errors(diag)] == ["E-anchor: id 'g' appears twice on the page"]


def test_heading_ids_plain_text():
    lines = ["## Using `arrayant_generate`", "### A [link](faq.html#cite) and [[name]] and .[[member]]",
             "## Escaped \\*stars\\* and *emphasis*", "## Entities &amp; &lt;tags&gt;",
             "## How do I cite Quadriga-Lib? {#cite}", '## Material Properties {#material-properties}',
             "## Using `arrayant_generate`", "#### Not an h3", "```", "## In a fence", "```", " ## Indented"]
    heads = prose.heading_ids(lines)
    assert [(h.index, h.id) for h in heads] == [
        (0, "using-arrayant-generate"), (1, "a-link-and-name-and-member"), (2, "escaped-stars-and-emphasis"),
        (3, "entities-tags"), (4, "cite"), (5, "material-properties"), (6, "using-arrayant-generate-2"), (7, None)]
    assert heads[2].plain == "Escaped *stars* and emphasis" and heads[3].plain == "Entities & <tags>"
    assert heads[5].text == "Material Properties"
    # no level shift: only ## and ### get ids
    assert [h.id for h in prose.heading_ids(["# Title", "## Detail", "### Deeper"])] == [None, "detail", "deeper"]


def test_heading_ids_explicit_first_and_duplicates():
    heads = prose.heading_ids(["## Cite", "## Other {#cite}"])
    assert [h.id for h in heads] == ["cite-2", "cite"]
    diag = cli.Diagnostics()
    prose.heading_ids(["## A {#x}", "## B {#x}"], diag, "p.md", 5)
    assert error_ids(diag) == [(6, "E-anchor")]


def test_gap_markers_left_out_of_twins(tmp_path):
    text = ('+++\ntitle = "%%GAP: title%%"\ndescription = "D"\nlead = "%%GAP: lead draft%%"\n+++\n\n'
            "%%GAP: whole page is a draft%%\n\n## Section\n\nKept text %%GAP: more text%% and more.\n\n"
            "- one\n- %%GAP: second item%%\n- three\n\n> [!NOTE]\n> %%GAP: note text%%\n")
    p, diag = page(tmp_path, text, "faq.md")
    twin = render_md.prose_twin(p)
    assert "GAP" not in twin and "draft" not in twin
    assert twin.startswith("Quadriga-Lib ")  # the empty title is omitted, so is the empty lead
    assert "Kept text and more.\n\n- one\n- three\n\n> [!NOTE]\n" in twin
    assert "\n\n\n" not in twin


def test_gap_scan_and_e_gap(mini_repo, run_docs):
    code, out = run_docs(mini_repo)
    assert code == 0
    assert "docs_builder/content/formats.md:6: an introduction to the formats\n" in out
    f = mini_repo / CONTENT / "faq.md"
    text = f.read_text(encoding="utf-8") + "\n%%GAP: not closed\n"
    f.write_text(text, encoding="utf-8")
    code, out = run_docs(mini_repo)
    line = text.split("\n").index("%%GAP: not closed") + 1
    assert code == 1 and "docs_builder/content/faq.md:%d: error: E-gap: " % line in out


def test_missing_content_file(mini_repo, run_docs):
    (mini_repo / CONTENT / "faq.md").unlink()
    code, out = run_docs(mini_repo)
    assert code == 1 and "%s/faq.md: error: " % CONTENT in out


def test_format_files(mini_repo, run_docs):
    folder = mini_repo / CONTENT / "formats"
    (folder / "zz.md").write_text('+++\ntitle = "Z"\nsummary = "S"\norder = 0\n+++\n\n## Notes {#qdant}\n', encoding="utf-8")
    code, out = run_docs(mini_repo)
    assert code == 1 and "docs_builder/content/formats/zz.md:7: error: E-anchor:" in out
    (folder / "zz.md").write_text('+++\ntitle = "Z"\norder = "1"\n+++\n', encoding="utf-8")
    code, out = run_docs(mini_repo)
    assert "zz.md: error: front matter: summary:" in out and "zz.md: error: front matter: order:" in out
    for p in folder.iterdir():
        p.unlink()
    code, out = run_docs(mini_repo)
    assert code == 1 and "docs_builder/content/formats: error: " in out


def test_heading_ids_avoid_template_ids():
    heads = prose.heading_ids(["## Content", "### Quick start", "## Why"])
    assert [h.id for h in heads] == ["content-2", "quick-start", "why-2"]
    diag = cli.Diagnostics()
    prose.heading_ids(["## Main {#content}"], diag, "p.md", 3)
    assert error_ids(diag) == [(3, "E-anchor")]


def test_e_fence_on_a_prose_page(tmp_path):
    _, diag = page(tmp_path, FRONT + "\nText\n\n```python\nx = 1\n")
    assert error_ids(diag) == [(8, "E-fence")]


def test_raw_html_stays_text_in_prose_twins(tmp_path):
    p, _ = page(tmp_path, FRONT + '\nSee <a href="faq.html">the FAQ</a> and [this](faq.html)<br>\nnext line\n', "faq.md")
    assert 'See <a href="faq.html">the FAQ</a> and [this](faq.md)<br>\nnext line\n' in render_md.prose_twin(p)


def test_check_keys_types_and_missing_once():
    found = []
    spec = {"draft": (bool, False), "order": (int, True), "title": (str, True)}
    prose.check_keys({"draft": "no", "order": True}, spec, "m.", found.append)
    assert found == ["m.draft: not true or false", "m.order: not an integer", "m.title: missing"]


def test_gap_text_with_build_variables(tmp_path):
    config.VARIABLES["version"] = "9.9.9"
    (tmp_path / "c").mkdir()
    (tmp_path / "c" / "p.md").write_text("%%GAP: notes for {{ version }}%%\n", encoding="utf-8")
    assert prose.gap_scan(tmp_path, ["c"], cli.Diagnostics()) == [("c/p.md", 1, "notes for 9.9.9")]
