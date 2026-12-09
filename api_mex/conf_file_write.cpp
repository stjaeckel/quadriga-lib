// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex_types.hpp"

/*!SECTION
Geometry-based stochastic model
SECTION!*/

/*!MD
# CONF_FILE_WRITE
Write a scenario configuration file

- Writes scenario parameters, path-loss parameters and short names to a [scenario configuration file](formats.html#conf)
  (conf file), e.g. to save a scenario changed in code; [[conf_file_read]] reads it back with the same values in single
  precision
- Without the flag `'defaults'` only fields whose value differs from the default are written; the layout of the file is
  described on the [Formats page](formats.html#conf)

## Usage:
```
quadriga_lib.conf_file_write( fn, scenpar, flags, plpar, short_names, ref, ref_sec, valid_range );
```

## Inputs:
- **`fn`** — Path of the conf file to write; string
- **`scenpar`** — Scenario parameters (from [[conf_file_read]]); struct with any subset of its fields; real scalars
  of any numeric class or logical; missing fields have their default; `[]` writes the default set
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default (omitted, `[]` or `{}`): none
  - `'defaults'`: write all fields; without it, only fields that differ from their default
- **`plpar`** — Path-loss parameters (from [[conf_file_read]]) of one of the
  [path-loss models](formats.html#conf-path-loss); struct with the field `model` (string) and one real vector (row or
  column) of any numeric class per further field, named without the prefix `PL_`; a matrix is an error; written in
  struct order; default: no path-loss section
- **`short_names`** — Short names of the scenario (from [[conf_file_read]]); cell array of strings or one string; each
  one name of the characters `A-Z`, `a-z`, `0-9`, `_`; distinct; default: none
- **`ref`** — Reference of the parameters, e.g. `'3GPP TR 38.901 V19.5.0'`; written in the header as `% See: <ref>`;
  string; default: no reference
- **`ref_sec`** — References per section, e.g. table numbers; a non-empty entry `k` is written at the start of section
  `k` as `% See: <ref>; <ref_sec{k}>`, e.g. `% See: 3GPP TR 38.901 V19.5.0; Table 7.5-6`; cell array of up to 10
  strings; default: none; sections:
  - 1: large-scale distributions
  - 2: large-scale decorrelation distances
  - 3: inter-parameter correlations
  - 4: model parameters
  - 5: small-scale decorrelation distance
  - 6: ground reflection
  - 7: absolute TOA
  - 8: path-loss model
  - 9: EoD offset
  - 10: optional modelling components
- **`valid_range`** — Validity range, written as header comments, e.g. `% Valid frequency range: 0.5 to 100 GHz`; one
  row per quantity, columns lower and upper end; equal ends are written once, a row with `NaN` is left out; `[4, 2]`;
  default: no range lines; rows:
  - row 1: frequency in GHz
  - row 2: distance in m
  - row 3: BS height in m
  - row 4: UT height in m

## Notes:
- **Sections**: a section without a written field is left out
- **Read back**: every written file passes [[conf_file_read]] with its value checks, without ignored keys
- **Numbers** are written independent of the locale; `Inf` and `-Inf` are kept, `-0` is written as `0`; a field counts
  as default if it equals the default in single precision
- **Validation** before the file is opened: the checks of [[scenpar_validate]]; `model`, the other fields of `plpar` and
  the short names are names, the short names distinct; every `plpar` field has at least one value and no `NaN`; `fn`,
  `ref` and `ref_sec` have no line break
- **Safe write**: the text is written to a temporary file in the same directory, which must be writable, and renamed to
  `fn`: a failed call creates no file and leaves an existing file unchanged; an existing file keeps its permissions, a
  symbolic link `fn` is written through
- **Errors**: raises an error for invalid input, if the file cannot be written, or if `fn` exists and is not a regular
  file that can be opened for writing

## See also:
- [[conf_file_read]] (read the file back)
- [[scenpar_validate]] (value checks and defaults)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    (void)plhs;

    if (nrhs < 2 || nrhs > 8)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 0)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const std::string fn = qd_mex_get_string(prhs[0], "", "fn");

    const auto scenpar = qd_mex_struct2scenpar(prhs[1], "scenpar");
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 3) ? nullptr : prhs[2], {}, "flags");

    std::string pl_model;
    std::vector<std::string> pl_order;
    std::unordered_map<std::string, std::vector<double>> plpar;
    if (nrhs > 3)
        plpar = qd_mex_struct2plpar(prhs[3], pl_model, pl_order, "plpar");

    std::vector<std::string> ref_sec;
    const std::vector<std::string> short_names = (nrhs < 5) ? std::vector<std::string>() : qd_mex_get_strings(prhs[4], "short_names");

    const std::string ref = (nrhs < 6) ? std::string() : qd_mex_get_string(prhs[5], "", "ref");

    if (nrhs > 6 && !mxIsEmpty(prhs[6]))
    {
        if (!mxIsCell(prhs[6]) && !mxIsClass(prhs[6], "string"))
            mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Input 'ref_sec' must be a cell array of strings.");
        ref_sec = qd_mex_get_strings(prhs[6], "ref_sec");
    }

    const arma::mat valid_range = (nrhs < 8) ? arma::mat() : qd_mex_typecast_Mat<double>(prhs[7], "valid_range");

    CALL_QD(quadriga_lib::conf_file_write(fn, scenpar, flags, pl_model, plpar, pl_order, short_names,
                                          ref, ref_sec, valid_range));
}
