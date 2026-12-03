# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.
"""MATLAB / Octave help text (.m file) from the first /*!MD block of a MEX source file.

Usage: python3 extract_matlab_comments.py <mex source .cpp> <output .m>
Standard library only; runs on Python 3.10 and on Windows.
"""

import os
import sys
import re

SITE_BASE_URL = "http://quadriga-lib.org"  # equals SITE_BASE_URL of docs_builder/qdocs/config.py (tested)


def plain_links(line, mex_dir):
    """[[name]] and .[[name]] become the name if mex_dir holds <name in lower case>.cpp (a MEX function);
    otherwise the name is a named section description and the link becomes 'name (<URL of its entry>)'.
    [text](url) becomes 'text (url)'."""
    def wiki(m):
        name = m.group(1)
        if os.path.isfile(os.path.join(mex_dir, name.lower() + ".cpp")):
            return name
        return "%s (%s/mex_api.html#%s)" % (name, SITE_BASE_URL, name.lower())

    line = re.sub(r"\[\[([^\[\]]+)\]\]", wiki, line)
    return re.sub(r"\[([^\]]*)\]\(([^)\s]*)\)", r"\1 (\2)", line)


def markdown_converter(content_md, mex_dir):
    lines = content_md.split('\n')
    content_mat = []
    in_code = False

    for ind, line in enumerate(lines):
        # Fence lines are left out; the lines between them are code and are kept as written
        if line.startswith('```'):
            in_code = not in_code
            continue
        if in_code:
            content_mat.append('%   ' + line)
            continue
        # Check if line starts with a heading syntax (e.g., #, ##, ###, etc.); the '#' go before the links
        # become URLs, which hold a '#'
        if ind < 2:
            content_mat.append('% ' + plain_links(line, mex_dir))
        elif line.startswith('#'):
            line = line.replace('#', '')
            line = line.replace('<br>', '')
            content_mat.append('%' + plain_links(line, mex_dir))
        elif line.lstrip().startswith('|'):
            line = plain_links(line, mex_dir)
            line = line.replace('*', ' ')
            line = line.replace('`', ' ')
            content_mat.append('%   ' + line)
        else:
            line = plain_links(line, mex_dir)
            line = line.replace('<br>', '')
            line = line.replace('*', '')
            line = line.replace('`', '')
            line = re.sub(r'<a href=[^>]*>([^<]*)<\/a>', r'\1', line)
            content_mat.append('%   ' + line)
   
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
% Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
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
