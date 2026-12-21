# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.
"""MATLAB help text: links, tables and formulas of the MEX doc blocks rendered as plain text."""

import importlib.util
import re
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
        "fields in Channel (https://quadriga-lib.org/mex_api.html#channel)"
    assert emc.plain_links("a [text](formats.html#qdant)", mex_dir) == "a text (https://quadriga-lib.org/formats.html#qdant)"
    assert emc.plain_links("[ext](https://example.org/x)", mex_dir) == "ext (https://example.org/x)"
    assert emc.plain_links("[a](#sec) [b](../x.html)", mex_dir) == "a (#sec) b (../x.html)"


def test_raw_html_link_becomes_its_text(tmp_path):
    md = '- See <a target="_blank" rel="noopener noreferrer" href="x.md">The model</a> and <a href="y.html">Y</a>'
    assert help_lines(md, tmp_path) == ["- See The model (https://quadriga-lib.org/x.md) and Y (https://quadriga-lib.org/y.html)"]


def test_link_in_heading_keeps_the_anchor(tmp_path):
    text = emc.markdown_converter("# F\nBrief\n\n## Output (fields in [[channel]]):", str(tmp_path))
    assert "Output (fields in channel (https://quadriga-lib.org/mex_api.html#channel)):" in text


def test_base_url_matches_the_builder():
    assert emc.SITE_BASE_URL == config.SITE_BASE_URL


def test_help_file(tmp_path):
    src = tmp_path / "get_thing.cpp"
    src.write_text("/*!MD\n# GET_THING\nGet a thing\n\n## Outputs:\n- **`c`** — Channels, fields in [[channel]]; "
                   "see [[get_thing]]\nMD!*/\n", encoding="utf-8")
    out = tmp_path / "get_thing.m"
    emc.extract_matlab_comments(str(src), str(out))
    text = out.read_text(encoding="utf-8")
    assert "fields in channel (https://quadriga-lib.org/mex_api.html#channel); see get_thing" in text


def help_lines(md, tmp_path):
    """The help lines of the block body md (after a name and a summary line), without the '%   ' prefix."""
    lines = emc.markdown_converter("# F\nBrief\n" + md, str(tmp_path)).split("\n")[2:]
    assert all(ln.startswith("%   ") for ln in lines)
    return [ln[4:] for ln in lines]


def test_narrow_table_as_aligned_columns(tmp_path):
    md = ("| Name | Size | Meaning |\n"
          "| ---- | :--: | ------: |\n"
          "| `a` | `[1, n]` | First $\\alpha$ |\n"
          "| **`bb`** | `[n]` | 2 |\n"
          "| `c` | `[1]` | $\\bar\\tau$ |\n"
          "\nText")
    assert help_lines(md, tmp_path) == ["Name   Size   Meaning",
                                        "----  ------  -------",
                                        "a     [1, n]  First α",
                                        "bb     [n]          2",
                                        "c      [1]          τ\N{COMBINING MACRON}",
                                        "",
                                        "Text"]


def test_wide_table_as_one_block_per_row(tmp_path):
    long = "a long description " * 8
    md = ("   | Code | Description |\n"
          "   | :--: | ----------- |\n"
          "   |  1   | %s|\n"
          "   |  3   | Entry, $x \\to y$ |" % long)
    lines = help_lines(md, tmp_path)
    assert lines[0] == "   Code: 1"
    assert lines[1].startswith("   Description: a long description a long")
    assert all(len(ln) <= 116 for ln in lines), "with the prefix at most 120 characters"
    assert lines[-3:] == ["", "   Code: 3", "   Description: Entry, x → y"]
    assert not any("|" in ln for ln in lines)


def test_inline_formula(tmp_path):
    md = (r"- **`x`** — Value $\frac{a + b}{2} \le \lvert x_{n,m} \rvert^2$ with $\alpha_\mathrm{max}$, "
          r"$\sin\theta\cos\phi$, $\frac{10^{g/20}}{\sqrt{K L}}$ and $\hat{r} \cdot \left( \tau_l - \bar\tau \right)$")
    assert help_lines(md, tmp_path) == ["- x — Value (a + b)/2 ≤ |x_{n,m}|^2 with α_max, sin θ cos φ, 10^{g/20}/√(K L) "
                                        "and r\N{COMBINING CIRCUMFLEX ACCENT} · (τ_l - τ\N{COMBINING MACRON})"]


def test_display_formula_on_its_own_line(tmp_path):
    md = ("The field of port $p$ is\n"
          r"$$F_p = \sum_i w_{i,p} \, F_i \, e^{-j 2\pi f d_i / c}$$" "\n"
          "- Item\n"
          r"  $$ M = \min\left(M_t, M_\mathrm{max}\right), \quad" "\n"
          r"  M_t = \lceil 2 c B \rceil $$")
    assert help_lines(md, tmp_path) == ["The field of port p is",
                                        "    F_p = ∑_i w_{i,p} F_i e^{-j 2π f d_i / c}",
                                        "- Item",
                                        "      M = min(M_t, M_max),  M_t = ⌈2 c B⌉"]


def test_dollar_in_code_is_no_formula(tmp_path):
    md = (r"Costs $5 and $6, `$x$ * \alpha` stays" "\n"
          "```\n"
          r"y = $\alpha$ * 2;" "\n"
          "```")
    assert help_lines(md, tmp_path) == [r"Costs $5 and $6, $x$ * \alpha stays", r"y = $\alpha$ * 2;"]


def test_unknown_command_reported_by_the_check(mini_repo, run_docs):
    f = mini_repo / "api_mex" / "arrayant_interpolate.cpp"
    text = f.read_text(encoding="utf-8")
    line = next(i for i, ln in enumerate(text.split("\n")) if "Azimuth angles in rad" in ln) + 1
    f.write_text(text.replace("Azimuth angles in rad", r"Azimuth angles $\phi \in [-\pi, \pi]$ in rad, "
                              r"`$\nocode$`, $\foo(x) + \mathcal{B}$"), encoding="utf-8")
    code, out = run_docs(mini_repo)
    assert code == 1
    errors = [ln for ln in out.split("\n") if ": error: " in ln]
    assert errors == ["api_mex/arrayant_interpolate.cpp:%d: error: E-latex: '%s' is not in the LaTeX subset of the "
                      "MATLAB help (docs_builder/README.md, \"Formulas in the MATLAB help\")" % (line, cmd)
                      for cmd in (r"\foo", r"\mathcal")]


def test_readme_lists_the_subset():
    readme = (SCRIPT.parent / "README.md").read_text(encoding="utf-8").split("\n")
    start = readme.index("### Formulas in the MATLAB help")
    end = next(i for i in range(start + 1, len(readme)) if readme[i].startswith("#"))
    listed = set()
    for ln in readme[start:end]:
        for span in re.findall(r"`([^`]+)`", ln):
            listed.update(re.findall(r"\\(?:[A-Za-z]+|.)", span))
    assert sorted(listed - emc.COMMANDS) == [], "listed in the README, not known to the script"
    assert sorted(emc.COMMANDS - listed) == [], "known to the script, missing in the README"


def test_table_cells(tmp_path):
    md = "| A | B |\n|---|---|\n| `x\\|y` | p<br>q |\n|  | r |"
    assert help_lines(md, tmp_path) == ["A    B", "---  ---", "x|y  p q", "     r"]
    wide = "| Code | Text |\n| -- | -- |\n| 1 | %s |\n| 2 |  |" % ("word " * 30)
    assert help_lines(wide, tmp_path)[-2:] == ["", "Code: 2"], "an empty cell gives no line"


def test_formula_edge_cases():
    assert emc.plain_text(r"costs $5, or $x$") == "costs $5, or x"
    assert emc.plain_text(r"\$x$ and $y$") == "$x$ and y"
    for tex, text in [(r"\frac{a}{b}^2", "(a/b)^2"), (r"\sqrt{x}^2", "(√x)^2"), (r"\mathbf{a}^T\mathbf{b}", "a^T b"),
                      (r"e^{j\phi}", "e^{jφ}"), (r"10^{12} x_{\alpha\beta}", "10^12 x_αβ"), (r"x^", "x^{}")]:
        assert emc.latex_to_text(tex) == text


def test_check_reads_formulas_like_the_help():
    lines = [r"$$ a = \foo b", r"  + c $$", r"| `a\|b` | $\bar x$ |", "|---|---|", r"| $\baz$ | y |", r"| `x | $\qux$ | y` |", r"Wrapped $a +", "b$, $5"]
    assert emc.formula_commands(lines) == [(0, r"\foo"), (2, r"\bar"), (4, r"\baz"), (5, r"\qux"),
                                         (6, "$"), (7, "$")]



def test_unclosed_display_stops_at_a_fence():
    lines = [r"$$ a + \foo", "```", "x $$", "```", "| h | i | j |", "|---|---|---|", r"| $x | y$ | $z |"]
    assert [b[0] for b in emc.blocks(lines)] == ["line", "code", "table"]
    assert emc.formula_commands(lines) == [(0, "$"), (6, "$")], "one report per line"



def test_wrapped_code_span(tmp_path):
    md = ("- Text with `a long\n"
          "  span` and `$x$ * 2` end, `b`\n"
          "- Next `item")
    assert help_lines(md, tmp_path) == ["- Text with a long", "  span and $x$ * 2 end, b", "- Next item"]
    assert help_lines("- one `a\n- two * x` b", tmp_path) == ["- one a", "- two  x b"], "no span across list items"
    assert emc.formula_commands(["text `a", r"$\foo$ b` c $\bar x$"]) == [(1, r"\bar")]


def test_summary_line_without_markup(tmp_path):
    lines = emc.markdown_converter("# F\nRead a `.obj` file with $\\alpha$\n", str(tmp_path)).split("\n")
    assert lines[:2] == ["% # F", "% Read a .obj file with α"]



def test_code_span_ends_at_other_blocks(tmp_path):
    md = ("Open `a\n| A | B |\n|---|---|\n| `x` | y |\nText `b\n## Head `c:\nEnd `d`\n"
          "x ``a` y\n\n" r"a \` b `c` d")
    lines = emc.markdown_converter("# F\nBrief\n" + md, str(tmp_path)).split("\n")[2:]
    assert lines == ["%   Open a", "%   A  B", "%   -  -", "%   x  y", "%   Text b", "% Head c:", "%   End d",
                     "%   x a y", "%   ", "%   a ` b c d"]
