// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex_types.hpp"

/*!SECTION
Network layouts and mobility
SECTION!*/

/*!MD
# LAYOUT_CSV_WRITE
Write a layout to its Tx, Rx and screens CSV files

- Writes the Tx nodes, the Rx nodes and the screens of a layout to CSV files in the
  [Layout CSV format](formats.html#layout_csv). Antennas without a description, e.g. measured arrays, go to QDANT
  files next to the CSV file.
- Reading the files back with [[layout_csv_read]] gives the same layout, except for the name and the link states,
  which are not stored, and for numbers, which are stored in single precision.
- All files are replaced together; a failed call leaves the existing files unchanged.

## Usage:
```
quadriga_lib.layout_csv_write( layout, fn_tx, fn_rx, fn_screens, flags );
```

## Inputs:
- **`layout`** — Layout, see [[layout]]
- **`fn_tx`**, **`fn_rx`** — Tx and Rx CSV files; `''` = not written
- **`fn_screens`** — Screens CSV file (`screens` in [[layout]]); `''` = not written; default: `''`
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'full'`: write every cell; without it, cells that the reader fills in are left empty

## Notes:
- **QDANT files** are named `<stem>_<k>.qdant`; old files of this pattern next to the CSV file that the new files do
  not use are deleted. An antenna set from a QDANT file is written as a reference to that file. The rules of the
  writer are in [Writing](formats.html#layout-csv-writing).

## See also:
- [[layout_csv_read]] (reads a layout)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    (void)plhs; // No outputs

    if (nrhs < 3 || nrhs > 5)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 0)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const quadriga_lib::layout layout = qd_mex_struct2layout(prhs[0], false, "layout");
    const std::string fn_tx = qd_mex_get_string(prhs[1], "", "fn_tx");
    const std::string fn_rx = qd_mex_get_string(prhs[2], "", "fn_rx");
    const std::string fn_screens = (nrhs < 4) ? std::string() : qd_mex_get_string(prhs[3], "", "fn_screens");
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 5) ? nullptr : prhs[4], {}, "flags");

    CALL_QD(quadriga_lib::layout_csv_write(layout, fn_tx, fn_rx, fn_screens, flags));
}
