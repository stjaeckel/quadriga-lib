// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex_types.hpp"
#include "qd_helpers_gbsm.hpp"

/*!SECTION
Geometry-based stochastic model
SECTION!*/

/*!MD
# CONF_FILE_LIST
List the scenarios defined by the conf files in a set of directories

- Lists the scenarios that [[conf_file_read]] can load: the [scenario conf files](formats.html#conf) in the given
  directories and, with the flag `'shipped'`, those that come with the library, each with its short names (flag
  `'shortnames'`)
- A file found in an earlier directory hides one of the same name in a later directory or in the shipped folder, so a
  local folder can override shared or shipped files

## Usage:
```
[ scenarios, file_names, file_dirs ] = quadriga_lib.conf_file_list( dirs, flags );
```

## Inputs:
- **`dirs`** — Directories, searched in this order; one string or a cell array of strings; can be an empty cell array
- **`flags`** — Options, a char array or a cell array of char arrays ([usage
  notes](mex_api.html#sec-general-usage-notes)); default (omitted or `[]`): `{'shortnames', 'shipped'}`; `{}` = none; a
  given list replaces the default list
  - `'shortnames'`: read the files and add their short names; without it, list the files only, which is faster
  - `'shipped'`: search the folder of the shipped conf files after `dirs`; without it, only `dirs`

## Outputs:
- **`scenarios`** — Scenario names and short names; cell array of strings; `[n_scen, 1]`
- **`file_names`** — File name including `.conf` for each entry; cell array of strings; `[n_scen, 1]`
- **`file_dirs`** — Directory of the file for each entry, exactly as given in `dirs`, or the absolute path of the
  shipped folder; cell array of strings; `[n_scen, 1]`

## Notes:
- **Files**: the regular files and symbolic links to regular files named `<scenario>.conf` (case-sensitive, non-empty
  scenario name), not recursive: the directories in the given order, the files of one directory in byte-wise sorted
  order of their names
- **Shipped files** (`'shipped'`): their folder is searched last, by the same rules, so a file in `dirs` overrides the
  shipped file of the same name. A short name of a shipped file that equals a file name or short name found in `dirs` is
  skipped (the user's entry wins; [[conf_file_read]] still reads the shipped file by that name)
- **Short names** (`'shortnames'`): every line `ShortName = name` that is not a comment adds an entry right after its
  file, unless the name is that of its own file (as in a copy of a shipped file saved under its short name); other lines
  are not examined
- **Errors**: raises an error if a short name that is not skipped equals an earlier entry, if a file name equals an
  earlier short name, if a `ShortName` value is not one name, or if a listed file cannot be opened
- **Directories**: one that does not exist, is not a directory or cannot be listed is skipped; an empty string `''` is
  the current directory

## See also:
- [[conf_file_read]] (read one of the files)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 1 || nrhs > 2)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 3)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    // Read inputs; a char array is one directory, also when it is empty (= current directory)
    std::vector<std::string> dirs;
    const mxArray *dirs_in = qd_mex_char_from_string(prhs[0]); // MATLAB string objects
    if (mxIsChar(dirs_in))
        dirs.push_back(qd_mex_get_string(dirs_in, "", "dirs"));
    else if (mxIsCell(dirs_in))
        dirs = qd_mex_get_strings(dirs_in, "dirs");
    else
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Input 'dirs' must be a string or a cell array of strings.");
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 2) ? nullptr : prhs[1], {"shortnames", "shipped"}, "flags");
    CALL_QD(flags.check({"shortnames", "shipped"})); // qd_conf_file_list takes the options as values

    std::vector<std::string> scenarios, file_names, file_dirs;

    std::vector<std::string> *p_file_names = (nlhs > 1) ? &file_names : nullptr;
    std::vector<std::string> *p_file_dirs = (nlhs > 2) ? &file_dirs : nullptr;

    const std::string shipped_dir = flags.has("shipped") ? qd_mex_conf_dir() : std::string();
    CALL_QD(scenarios = qd_conf_file_list(dirs, p_file_names, p_file_dirs, flags.has("shortnames"), shipped_dir));

    plhs[0] = qd_mex_copy2matlab(&scenarios);
    if (nlhs > 1)
        plhs[1] = qd_mex_copy2matlab(&file_names);
    if (nlhs > 2)
        plhs[2] = qd_mex_copy2matlab(&file_dirs);
}
