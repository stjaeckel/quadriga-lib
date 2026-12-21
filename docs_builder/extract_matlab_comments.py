# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.
"""MATLAB / Octave help text (.m file) from the first /*!MD block of a MEX source file.

Usage: python3 extract_matlab_comments.py <mex source .cpp> <output .m>
Standard library only; runs on Python 3.10 and on Windows.
Tables become aligned text columns, formulas Unicode text (docs_builder/README.md, "Formulas in the MATLAB help").
"""

import os
import sys
import re
import textwrap
import unicodedata

SITE_BASE_URL = "https://quadriga-lib.org"  # equals SITE_BASE_URL of docs_builder/qdocs/config.py (tested)
HELP_WIDTH = 120  # line length of the help text, prefix included

# The LaTeX subset: commands without arguments and their text
_GREEK = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi pi rho sigma tau upsilon phi chi psi " \
         "omega Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega"
SYMBOLS = {"\\" + g: c for g, c in zip(_GREEK.split(), "αβγδεζηθικλμνξπρστυφχψωΓΔΘΛΞΠΣΥΦΨΩ")}
SYMBOLS.update({
    "\\varphi": "φ", "\\phi": "φ", "\\vartheta": "ϑ", "\\varepsilon": "ε", "\\ell": "ℓ",
    "\\cdot": "·", "\\times": "×", "\\pm": "±", "\\le": "≤", "\\leq": "≤", "\\ge": "≥", "\\geq": "≥",
    "\\neq": "≠", "\\ne": "≠", "\\approx": "≈", "\\sim": "~", "\\in": "∈", "\\to": "→", "\\sum": "∑",
    "\\infty": "∞", "\\dots": "…", "\\ldots": "…", "\\cdots": "…",
    "\\lfloor": "⌊", "\\rfloor": "⌋", "\\lceil": "⌈", "\\rceil": "⌉", "\\lvert": "\x03", "\\rvert": "\x04",
    "\\{": "{", "\\}": "}", "\\%": "%", "\\,": " ", "\\;": " ", "\\:": " ", "\\ ": " ", "\\!": "",
    "\\quad": "\x02\x02", "\\qquad": "\x02\x02\x02\x02", "\\left": "", "\\right": ""})
FUNCTIONS = {"\\" + f for f in "sin cos tan exp log ln lg arg max min".split()}  # written as their name
ARG1 = {"\\mathbf", "\\mathrm", "\\text", "\\operatorname", "\\sqrt", "\\hat", "\\bar", "\\tilde"}
ARG2 = {"\\frac", "\\tfrac", "\\dfrac"}
COMMANDS = set(SYMBOLS) | FUNCTIONS | ARG1 | ARG2
_ACCENTS = {"\\hat": "\N{COMBINING CIRCUMFLEX ACCENT}", "\\bar": "\N{COMBINING MACRON}",
            "\\tilde": "\N{COMBINING TILDE}"}

_TOKEN_RE = re.compile(r"\\[A-Za-z]+|\\.|\s+|.", re.S)
COMMAND_RE = re.compile(r"\\(?:[A-Za-z]+|.)")
_CODE_RE = re.compile(r"(?<![\\`])(`+)(?!`)(.+?)(?<!`)\1(?!`)", re.S)  # a code span may run over line ends
# $$...$$, or $...$ with no space inside the dollars and no digit outside them (as the docs builder reads them)
_MATH_RE = re.compile(r"\$\$(.+?)\$\$|(?<![\\\d$])\$(?![\s$])((?:\\.|[^\\$\n])+?)(?<![\s\\])\$(?![\d$])")
# A $ left in the text that would open a formula: a formula not closed on its line
_OPEN_RE = re.compile(r"(?<![\\$])\$(?![\s\d])")
_TABLE_RE = re.compile(r"^\s*\|")
_LIST_RE = re.compile(r"^\s*(?:[-*+]|\d{1,9}[.)])\s")
_DELIMITER_RE = re.compile(r"^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$")


def _arg(tokens, i):
    """The next argument (a group or one atom) as text, and the index after it."""
    while i < len(tokens) and tokens[i].isspace():
        i += 1
    if i == len(tokens):  # a command or script without its argument
        return "", i
    if tokens[i] == "{":
        return _parse(tokens, i + 1, "}")
    return _atom(tokens, i)


def _term(s):
    """s in parentheses if it holds more than one term: a space or an operator outside brackets."""
    depth = 0
    for c in s.strip():
        depth += (c in "([{⌊⌈\x03") - (c in ")]}⌋⌉\x04")
        if depth == 0 and (c.isspace() or c in "+-·×/=<>≤≥±,"):
            return "(" + s.strip() + ")"
    return s.strip()


def _scripted(s, tokens, i):
    """s in parentheses if a sub- or superscript follows it, so that the script covers all of it."""
    return "(" + s + ")" if i < len(tokens) and tokens[i] in "_^" else s


def _atom(tokens, i):
    t = tokens[i]
    if t == "{":
        return _parse(tokens, i + 1, "}")
    if t in "_^":
        a, i = _arg(tokens, i + 1)
        plain = a.replace("\x01", "")
        bare = len(plain) == 1 or (plain.isdigit() if t == "^" else plain.isalnum())
        return t + (plain if bare else "{" + a + "}") + "\x01", i  # a space if a letter follows the script
    if t in ARG2:
        a, i = _arg(tokens, i + 1)
        b, i = _arg(tokens, i)
        return _scripted(_term(a) + "/" + _term(b), tokens, i), i
    if t in ARG1:
        a, i = _arg(tokens, i + 1)
        if t == "\\sqrt":
            return _scripted("√" + _term(a), tokens, i), i
        if t in _ACCENTS:
            return a[:1] + _ACCENTS[t] + a[1:], i
        return a, i
    if t in FUNCTIONS:  # \x01: a space where a letter or digit touches the name, also after its scripts
        name, i = "\x01" + t[1:], i + 1
        while i < len(tokens) and tokens[i] in "_^":
            script, i = _atom(tokens, i)
            name += script
        return name + "\x01", i
    return SYMBOLS.get(t, " " if t.isspace() else t), i + 1


def _parse(tokens, i, stop=None):
    out = ""
    while i < len(tokens) and tokens[i] != stop:
        piece, i = _atom(tokens, i)
        out += piece
    return out, i + 1


def latex_to_text(tex):
    """Unicode text of a LaTeX formula; commands outside the subset stay as written."""
    s = _parse(_TOKEN_RE.findall(tex), 0)[0]
    s = re.sub(r"(?<=[\w}])\x01+(?=\w)", " ", s).replace("\x01", "")
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r" ?(\x02+) ?", r"\1", s).replace("\x02", " ")
    s = re.sub(r"([(\[{⌊⌈\x03]) ", r"\1", s)
    s = re.sub(r" ([)\]}⌋⌉\x04])", r"\1", s)
    return s.replace("\x03", "|").replace("\x04", "|").strip()


def inline_parts(line):
    """[(kind, text)] of one line: "code" (a code span without its backticks), "math" (the TeX of a formula), "text"."""
    parts = []
    for k, piece in enumerate(_CODE_RE.split(line)):
        if k % 3 == 2:
            parts.append(("code", piece))
        elif k % 3 == 0:
            for j, sub in enumerate(_MATH_RE.split(piece)):
                if j % 3 == 0:
                    parts.append(("text", sub))
                elif sub is not None:
                    parts.append(("math", sub))
    return parts


def paragraph_parts(lines):
    """inline_parts of the lines of one paragraph, per line; a code span may run over a line end."""
    out = [[]]
    for kind, s in inline_parts("\n".join(lines)):
        for k, piece in enumerate(s.split("\n")):
            if k:
                out.append([])
            out[-1].append((kind, piece))
    return out


def _plain(parts):
    out = ""
    for kind, s in parts:
        if kind == "text":
            s = re.sub(r'(?<!\\)`', '', s.replace('<br>', '').replace('*', ''))  # also a backtick without its pair
            s = re.sub(r'<sup>(.*?)</sup>', r'^\1', s)
            s = re.sub(r'\\([!-/:-@\[-`{-~])', r'\1', s)
        out += latex_to_text(s) if kind == "math" else s
    return out


def plain_text(line):
    """A line of the help: code spans as written, formulas as Unicode text, Markdown markup removed."""
    return _plain(inline_parts(line))


def blocks(lines):
    """[(kind, first, end)] of the body lines: "code" (a fence with its lines), "table", "display" (a $$...$$ formula,
    may span lines), "line"."""
    out, i = [], 0
    while i < len(lines):
        ln, j = lines[i], i + 1
        if ln.startswith('```'):
            while j < len(lines) and not lines[j].startswith('```'):
                j += 1
            out.append(("code", i, min(j + 1, len(lines))))
            i = j + 1
            continue
        if _TABLE_RE.match(ln) and j < len(lines) and _DELIMITER_RE.match(lines[j]):
            while j < len(lines) and _TABLE_RE.match(lines[j]):
                j += 1
            out.append(("table", i, j))
        elif ln.lstrip().startswith("$$"):
            rest = [ln.lstrip()[2:]] + lines[j:]
            k = next((k for k, r in enumerate(rest) if "$$" in r or (k and r.startswith('```'))), None)  # closes it
            if k is not None and rest[k].rstrip().endswith("$$") and rest[k].count("$$") == 1:
                j = i + k + 1
                out.append(("display", i, j))
            else:  # not closed, or text after the closing $$: read as a line
                out.append(("line", i, j))
        else:  # a paragraph: up to a blank line, a heading, a list item or another block
            while ln.strip() and not ln.startswith("#") and j < len(lines) and lines[j].strip() and \
                    not lines[j].startswith(("#", "```")) and not lines[j].lstrip().startswith(("|", "$$")) and \
                    not _LIST_RE.match(lines[j]):
                j += 1
            out.append(("line", i, j))
        i = j
    return out


def formula_commands(lines):
    """(line index, command) of every LaTeX command in the formulas of lines, outside code; "$" for a formula that is
    not closed on its line (the help would show it as LaTeX)."""
    out = []
    for kind, first, end in blocks(lines):
        if kind == "display":
            out += [(first + k, c) for k, ln in enumerate(lines[first:end]) for c in COMMAND_RE.findall(ln)]
        elif kind != "code":
            para = paragraph_parts(lines[first:end]) if kind == "line" else None
            for k in range(first, end):
                texts = _cells(lines[k]) if kind == "table" else [lines[k]]  # the help reads a table by cells
                parts = para[k - first] if para else [p for t in texts for p in inline_parts(t)]
                out += [(k, c) for kind2, s in parts if kind2 == "math" for c in COMMAND_RE.findall(s)]
                out += [(k, "$")] if any(kind2 == "text" and _OPEN_RE.search(s) for kind2, s in parts) else []
    return out


def _width(s):
    return sum(not unicodedata.combining(c) for c in s)


def _cells(row):
    row = row.strip()
    row = row[1:] if row.startswith("|") else row
    row = row[:-1] if row.endswith("|") and not row.endswith("\\|") else row
    return [c.strip().replace("\\|", "|").replace("<br>", " ") for c in re.split(r"(?<!\\)\|", row)]


def render_table(rows, resolve):
    """Help lines of a Markdown table: aligned columns, or one block of 'column: value' lines per row if wider than
    HELP_WIDTH; resolve as in plain_links."""
    indent = " " * (len(rows[0]) - len(rows[0].lstrip()))
    head = [plain_text(plain_links(c, resolve)) for c in _cells(rows[0])]
    align = [(c.startswith(":") and c.endswith(":")) * "c" or c.endswith(":") * "r" for c in _cells(rows[1])]
    align += [""] * (len(head) - len(align))
    body = [([plain_text(plain_links(c, resolve)) for c in _cells(r)] + [""] * len(head))[:len(head)] for r in rows[2:]]
    widths = [max(_width(r[k]) for r in [head] + body) for k in range(len(head))]
    if 4 + len(indent) + sum(widths) + 2 * (len(widths) - 1) <= HELP_WIDTH:
        def pad(s, w, a):
            n = w - _width(s)
            left = n // 2 if a == "c" else n if a == "r" else 0
            return " " * left + s + " " * (n - left)
        out = [indent + "  ".join(pad(c, w, a) for c, w, a in zip(r, widths, align)).rstrip() for r in [head] + body]
        out.insert(1, indent + "  ".join("-" * w for w in widths))
        return out
    out = []
    for r in body:
        out += [""] if out else []
        for h, v in zip(head, r):
            if v:
                out += textwrap.wrap(h + ": " + v if h else v, HELP_WIDTH - 4, initial_indent=indent,
                                     subsequent_indent=indent + "    ", break_long_words=False, break_on_hyphens=False)
    return out


def mex_links(mex_dir):
    """The link text of [[name]] in the MATLAB help: the name if mex_dir holds <name in lower case>.cpp (a MEX
    function); otherwise the name is a named section description and the link becomes 'name (<URL of its entry>)'."""
    def resolve(name):
        if os.path.isfile(os.path.join(mex_dir, name.lower() + ".cpp")):
            return name
        return "%s (%s/mex_api.html#%s)" % (name, SITE_BASE_URL, name.lower())
    return resolve


def plain_links(line, resolve):
    """[[name]] and .[[name]] become resolve(name); resolve is a function, or a MEX folder for mex_links(folder).
    [text](url) and a raw <a ... href="url">text</a> become 'text (url)', with the site URL before a url relative to the
    site root (not before one that starts with '#' or '../'). Code spans stay as written."""
    resolve = mex_links(resolve) if isinstance(resolve, str) else resolve

    def link(text, url):
        return "%s (%s)" % (text, url if re.match(r"[a-z]+:|#|\.\./", url) else SITE_BASE_URL + "/" + url)

    def links(s):
        s = re.sub(r"\[\[([^\[\]]+)\]\]", lambda m: resolve(m.group(1)), s)
        s = re.sub(r'<a [^>]*href="([^"]*)"[^>]*>([^<]*)</a>', lambda m: link(m.group(2), m.group(1)), s)
        return re.sub(r"\[([^\]]*)\]\(([^)\s]*)\)", lambda m: link(m.group(1), m.group(2)), s)

    parts = _CODE_RE.split(line)  # text, then backticks and code of each span
    return "".join(links(p) if k % 3 == 0 else p if k % 3 == 1 else p + parts[k - 1] for k, p in enumerate(parts))


def markdown_converter(content_md, resolve):
    """The help text of a block with the prefix '%'; resolve as in plain_links."""
    lines = content_md.split('\n')
    content_mat = ['% ' + lines[0], '% ' + plain_text(plain_links(lines[1], resolve))] if len(lines) > 1 else ['% ' + lines[0]]
    body = lines[2:]
    for kind, first, end in blocks(body):
        line = body[first]
        if kind == "code":  # fence lines are left out; the lines between them are kept as written
            content_mat += ['%   ' + ln for ln in body[first + 1:end] if not ln.startswith('```')]
        elif kind == "table":
            content_mat += ['%   ' + ln for ln in render_table(body[first:end], resolve)]
        elif kind == "display":
            tex = " ".join(ln.strip() for ln in body[first:end])[2:-2]
            indent = len(line) - len(line.lstrip())
            content_mat.append('%   ' + " " * (indent + 4) + latex_to_text(tex))
        elif line.startswith('#'):  # the '#' go before the links become URLs, which hold a '#'
            content_mat.append('%' + plain_text(plain_links(line.replace('#', ''), resolve)))
        else:
            linked = [plain_links(ln, resolve) for ln in body[first:end]]
            content_mat += ['%   ' + _plain(parts) for parts in paragraph_parts(linked)]
    return '\n'.join(content_mat)


def extract_matlab_comments(mex_filename, m_filename):
    with open(mex_filename, 'r', encoding='utf-8') as file:
        content = file.read()
    
    # Find comment block
    start_tag = '/*!MD'
    end_tag = 'MD!*/'
    
    start_index = content.find(start_tag)
    end_index = content.find(end_tag)
    
    if start_index == -1 or end_index == -1:
        return

    # Extract MATLAB comments
    md_comments = content[start_index + len(start_tag):end_index].strip()
    matlab_comments = markdown_converter(md_comments, os.path.dirname(os.path.abspath(mex_filename)))

    disclaimer = """
%
%
% quadriga-lib c++/MEX Utility library for radio channel modelling and simulations
% Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
% All rights reserved.
%
% e-mail: info@quadriga-lib.org
%
% Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
% in compliance with the License. You may obtain a copy of the License at
% http://www.apache.org/licenses/LICENSE-2.0
%
% Unless required by applicable law or agreed to in writing, software distributed under the License
% is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
% or implied. See the License for the specific language governing permissions and limitations under
% the License.
    """
    matlab_comments = matlab_comments + disclaimer

    # Write to .m file
    with open(m_filename, 'w', encoding='utf-8') as file:
        file.write(matlab_comments)

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python3 extract_matlab_comments.py <mex source .cpp> <output .m>")
        sys.exit(1)

    mex_file = sys.argv[1]
    m_file = sys.argv[2]
    extract_matlab_comments(mex_file, m_file)
