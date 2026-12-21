// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex_types.hpp"

/*!SECTION
Geometry-based stochastic model
SECTION!*/

/*!MD
# SCENPAR_VALIDATE
Validate scenario parameters and complete them with default values

- Checks scenario parameters, e.g. ones built or changed in code, and adds every missing field with its default value,
  so that `scenpar_out` has all 171 [scenario keys](formats.html#conf-keys) as fields. An empty input (`[]` or a struct
  without fields) gives the complete default set
- The functions that read `scenpar` check a completed copy themselves; call this function to see the completed set, to
  check parameters early, or to get the LSP cross-correlation matrix

## Usage:
```
[ scenpar_out, lsp_xcorr, lsp_xcorr_chk ] = quadriga_lib.scenpar_validate( scenpar_in, flags );
```

## Inputs:
- **`scenpar_in`** — Scenario parameters (from [[conf_file_read]]); struct with any subset of the fields; numeric fields
  are real scalars of any numeric class or logical; default: `[]` (the complete default set)
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default (omitted, `[]` or `{}`): none
  - `'nocheck'`: only complete with defaults (`NaN` is accepted); without it, also check the values

## Outputs:
- **`scenpar_out`** — Complete scenario parameters; given values are kept, missing fields have their default; struct
  with all fields as double scalars in the canonical order, the order in which [[conf_file_write]] writes them
- **`lsp_xcorr`** — LSP cross-correlation matrix from the 28 correlation fields, symmetric with unit diagonal; order of
  rows and columns: DS, KF, SF, ASD, ASA, ESD, ESA, XPR; `[8, 8]`
- **`lsp_xcorr_chk`** — `true` if `lsp_xcorr` is positive definite (all pivots of its Cholesky factorization > 0);
  `false` also if it contains `NaN`; `false` is no error here, but [[lsp_generate]] raises an error for such parameters;
  logical

## Notes:
- **Value checks** (without `'nocheck'`): the valid values of each key are listed with the
  [scenario keys](formats.html#conf-keys); `NaN` is an error for every field
- **Unknown fields**: a name that is not one of the keys is an error, also with `'nocheck'`
- **Errors**: raises an error

## See also:
- [[conf_file_read]] (read the parameters from a conf file)
- [[conf_file_write]] (applies the same checks before writing)
- [[lsp_generate]] (needs a positive definite `lsp_xcorr`)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs > 2)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 3)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    // Read inputs: 1x1 struct of real numeric scalars
    std::unordered_map<std::string, double> scenpar;
    if (nrhs > 0)
        scenpar = qd_mex_struct2scenpar(prhs[0], "scenpar_in");
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 2) ? nullptr : prhs[1], {}, "flags");

    std::vector<std::string> key_order;
    arma::mat lsp_xcorr;
    bool lsp_xcorr_chk = false;

    if (nlhs > 1)
        plhs[1] = qd_mex_init_output(&lsp_xcorr, 8, 8);

    arma::mat *p_lsp_xcorr = lsp_xcorr.empty() ? nullptr : &lsp_xcorr;

    CALL_QD(lsp_xcorr_chk = quadriga_lib::scenpar_validate(scenpar, flags, p_lsp_xcorr, &key_order));

    // Scenario parameters: numeric keys in canonical order
    plhs[0] = qd_mex_scenpar2struct(scenpar, key_order);

    if (nlhs > 2)
        plhs[2] = mxCreateLogicalScalar(lsp_xcorr_chk);
}
