// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex_types.hpp"
#include "qd_helpers_gbsm.hpp"

/*!SECTION
Geometry-based stochastic model
SECTION!*/





/*!MD
# CONF_FILE_READ
Read and validate a scenario configuration file

- A scenario, e.g. urban macro-cell without line of sight, is described by a
  [scenario configuration file](formats.html#conf) (conf file): its statistics as numeric keys, the path-loss model with
  its parameters, and short names. Reading it is the first step of a GBSM simulation
- The TR 38.901 scenarios ship with the library and are found by name, e.g. `'UMa_NLOS'` ([[conf_file_list]] lists
  them); own files are found by name in `dirs` or read by their path
- Returns the numeric keys as the struct `scenpar`, which the other functions of this section take, and the path-loss
  model and parameters `plpar` for [[path_loss]]

## Usage:
```
[ scenpar, plpar, lsp_xcorr, lsp_xcorr_chk, short_names, ignored_keys ] = ...
    quadriga_lib.conf_file_read( fn, flags, dirs );
```

## Inputs:
- **`fn`** — Path to a conf file, or the name or short name of a scenario, e.g. `'UMa_NLOS'` (from [[conf_file_list]]); a
  value without `.conf` and without a folder is a name (Notes); string
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default (omitted, `[]` or `{}`): none
  - `'nocheck'`: only the line grammar is checked; without it, also the values, as in [[scenpar_validate]]
- **`dirs`** — Folders searched for a name before the folder of the shipped files, in this order; one folder as a string
  or several as a cell array of strings; default (omitted or `[]`): only the shipped files

## Outputs:
- **`scenpar`** — Scenario parameters (used by [[scenpar_validate]], [[conf_file_write]], [[gbsm_init]], [[gbsm_draw]],
  [[path_loss]], [[lsp_generate]], [[ssf_clusters]], [[ssf_rays]]); struct with all scenario fields as double scalars
  in the canonical order of [[scenpar_validate]]
- **`plpar`** — Path-loss parameters (used by [[path_loss]], [[conf_file_write]]); struct with the field `model`
  (string, only if the file states `PL_model`) followed by one field per `PL_` key in file order, named without the
  prefix `PL_`; each is a row vector with one or more values; `[]` if the file has no `PL_` key
- **`lsp_xcorr`** — LSP cross-correlation matrix, see [[scenpar_validate]]; `[8, 8]`
- **`lsp_xcorr_chk`** — `true` if `lsp_xcorr` is positive definite; `false` is no error here, but [[lsp_generate]]
  raises an error for the scenario; logical
- **`short_names`** — Values of all `ShortName` lines in file order (used by [[conf_file_write]]); cell array of
  strings; `[n_short, 1]`
- **`ignored_keys`** — Unknown keys, each once, in the order of their first occurrence; cell array of strings;
  `[n_ignored, 1]`

## Notes:
- **Names**: a name finds the file `<name>.conf` in the folders of `dirs`, then in the folder of the shipped files (the
  first folder wins); else a short name of a shipped file, which stands for the name of that file, found the same way;
  else the first file in `dirs` with that short name, the files of a folder in byte-wise sorted order. So a file
  `UMa_NLOS.conf` in `dirs` replaces the shipped file of that short name, as does a copy under the full name of the
  shipped file; a renamed copy does not
- **Errors**: raises an error if the file, or a conf file searched for a short name, cannot be opened or is a directory,
  or for a name that no file has; with file name and line number for a line that does not follow the
  [conf file syntax](formats.html#conf-syntax) or, without the flag `'nocheck'`, for a value that fails
  [[scenpar_validate]]
- **Outputs and C++**: the path-loss model `pl_model` is the field `model` of `plpar`, the C++ outputs `key_order` and
  `pl_order` set the order of the fields, and `lsp_xcorr_pd` is called `lsp_xcorr_chk`

## See also:
- [[conf_file_list]] (the scenarios and their files)
- [[conf_file_write]] (write a conf file)
- [[scenpar_validate]] (value checks and defaults)
- [[path_loss]] (takes `plpar`)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 1 || nrhs > 3)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 6)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const std::string fn = qd_mex_get_string(prhs[0], "", "fn");
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 2) ? nullptr : prhs[1], {}, "flags");

    // Folders searched for a name; a char array is one folder, also when it is empty (= current folder); [] or omitted:
    // none
    std::vector<std::string> dirs;
    if (nrhs > 2)
    {
        const mxArray *dirs_in = qd_mex_char_from_string(prhs[2]); // MATLAB string objects
        if (mxIsChar(dirs_in))
            dirs.push_back(qd_mex_get_string(dirs_in, "", "dirs"));
        else if (mxIsCell(dirs_in))
            dirs = qd_mex_get_strings(dirs_in, "dirs");
        else if (!mxIsEmpty(dirs_in))
            mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Input 'dirs' must be a string or a cell array of strings.");
    }

    std::unordered_map<std::string, double> scenpar;
    std::unordered_map<std::string, std::vector<double>> plpar;
    std::string pl_model;
    std::vector<std::string> key_order, pl_order, short_names, ignored_keys;
    arma::mat lsp_xcorr;
    bool lsp_xcorr_chk = false;

    if (nlhs > 2)
        plhs[2] = qd_mex_init_output(&lsp_xcorr, 8, 8);

    arma::mat *p_lsp_xcorr = (nlhs > 2) ? &lsp_xcorr : nullptr;
    std::vector<std::string> *p_short_names = (nlhs > 4) ? &short_names : nullptr;
    std::vector<std::string> *p_ignored_keys = (nlhs > 5) ? &ignored_keys : nullptr;

    CALL_QD(scenpar = quadriga_lib::conf_file_read(qd_conf_file_path(fn, dirs, qd_mex_conf_dir), flags, {}, &pl_model,
                                                   &plpar, p_lsp_xcorr, &lsp_xcorr_chk, &key_order, &pl_order,
                                                   p_short_names, p_ignored_keys));

    // Scenario parameters: numeric keys in canonical order
    plhs[0] = qd_mex_scenpar2struct(scenpar, key_order);

    // Path-loss parameters: model first, then the numeric keys in file order as row vectors
    if (nlhs > 1)
        plhs[1] = qd_mex_plpar2struct(pl_model, plpar, pl_order);

    if (nlhs > 3)
        plhs[3] = mxCreateLogicalScalar(lsp_xcorr_chk);
    if (nlhs > 4)
        plhs[4] = qd_mex_copy2matlab(&short_names);
    if (nlhs > 5)
        plhs[5] = qd_mex_copy2matlab(&ignored_keys);
}
