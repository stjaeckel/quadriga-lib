// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex_types.hpp"

/*!SECTION
Network layouts and mobility
SECTION!*/

/*!MD
# LAYOUT_CSV_WRITE
Write a layout to the Tx, Rx and screens CSV files

- Writes a layout to CSV files in the [Layout CSV format](formats.html#layout_csv): the Tx nodes to the Tx file, the Rx
  nodes to the Rx file and the screens to the screens file
- Reading the files back with [[layout_csv_read]] gives the same layout, except for `name` and `links`, which are not
  stored, and for numbers, which are stored in single precision
- Antennas without a description, e.g. a measured array set with [[set_antenna_array]], go to QDANT files next to the
  CSV file
- All files are replaced together; a failed call leaves the existing files unchanged

## Usage:
```
quadriga_lib.layout_csv_write( layout, fn_tx, fn_rx, fn_screens, flags );
```

## Inputs:
- **`layout`** — Layout, must be valid, see [[layout]]
- **`fn_tx`**, **`fn_rx`** — Tx and Rx CSV files; `''` = not written
- **`fn_screens`** — Screens CSV file (`screens` in [[layout]]); `''` = not written; a layout without screens gives a
  file with the header line only; default: `''`
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'full'`: every cell is written; without it, cells that the reader fills in are left empty

## Notes:
- **Files**: the written files must be different files, also if their paths are spelled differently
- **Rules of the writer**: the columns written, the number format, the compact form, the names of the QDANT files and
  what cannot be written are described in [Writing](formats.html#layout-csv-writing)
- **QDANT files**: one file `<stem>_<k>.qdant` per antenna without description, with one entry per band. Files of this
  name pattern next to a written CSV file that the new files do not refer to are deleted. The arrays must be evaluated:
  a layout whose `antenna` does not hold them raises an error. An antenna set from a QDANT file ([[set_antenna]]) is
  written as a reference to its file, not exported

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
