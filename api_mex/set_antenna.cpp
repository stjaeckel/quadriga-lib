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
# SET_ANTENNA
Set the antenna of layout nodes

- Sets the antenna of Tx nodes or Rx nodes from the arguments of [[generate_antenna]] or an entry of a QDANT file, or
  by the index of an antenna that the layout already has; [[set_antenna_array]] sets an array (e.g. a measured
  pattern from [[qdant_read]]).
- An antenna can apply to all bands of the layout or to one band.
- The function stores a description, which [[layout_csv_write]] writes as antenna columns.

## Usage:
```
layout_out = quadriga_lib.set_antenna( layout_in, type, args, flags, i_node, center_freq );
layout_out = quadriga_lib.set_antenna( layout_in, i_antenna, flags, i_node, center_freq );
```

## Inputs:
- **`layout_in`** — Layout, see [[layout]]
- **`type`** — Antenna type of [[generate_antenna]], e.g. `'3GPP'` or `'dipole'`; a QDANT file (a name ending in
  `.qdant`); or `'none'` for the generic antenna
- **`args`** — Struct with the arguments of [[generate_antenna]] as fields, e.g. `panel`, `spacing`, `pol`, `grip`
  (`steer`: one matrix for all panels); for a QDANT file only `id`, the 1-based entry of the file (default 1);
  default: `[]` (none)
- **`i_antenna`** — Antenna entries of the layout, 1-based, 0 = generic antenna; one value for all nodes or one per
  node
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'rx'`: set the antenna of Rx nodes; without it, of Tx nodes
  - `'noeval'`: do not generate the antenna now; until [[eval_antennas]] is called, its nodes use the generic antenna
    (see Evaluation in [[layout]])
- **`i_node`** — Indices of the nodes, 1-based; `[]` = all; default: `[]`
- **`center_freq`** — Center frequency in Hz of the band that the antenna is set for; a new frequency is added to the
  layout, but throws with `i_antenna`; NaN = all bands; default: NaN

## Outputs:
- **`layout_out`** — The layout with the new antenna lists and `i_antenna`

## Example:
```
layout = quadriga_lib.layout_csv_read( 'tx.csv', 'rx.csv' );
layout = quadriga_lib.set_antenna( layout, '3GPP', struct( 'panel', [4 4 1 2], 'pol', 3 ), ...
    [], [], 3.5e9 );
layout = quadriga_lib.set_antenna( layout, 'measured/handset.qdant', struct( 'id', 2 ), ...
    'rx' );
layout = quadriga_lib.set_antenna( layout, 2, 'rx', [ 1, 2 ] );
```

## Notes:
- **Antenna lists**: after the call, equal descriptions share one entry and unused entries are removed, so
  `i_antenna` of other nodes can change.
- **Bands**: when bands are set one by one, a band added later is not set for these nodes; the functions that check
  the layout report it.
- **QDANT file**: the array is used as stored, not rescaled to the frequency of a band; [[layout_csv_write]] writes
  the path relative to the CSV file.
- The C++ in/out argument `layout` is split into `layout_in` / `layout_out`, so that the input stays unchanged.

## See also:
- [[generate_antenna]] (the meaning of the arguments)
- [[set_grip]] (draws UT grips)
- [[qdant_read]] (reads the entries of a QDANT file)
- [[set_antenna_array]] (sets an array)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 2 || nrhs > 6)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 1)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    quadriga_lib::layout layout = qd_mex_struct2layout(prhs[0], true, "layout_in");

    // Index form: numeric second input
    if (mxIsNumeric(prhs[1]) || mxIsLogical(prhs[1]))
    {
        if (nrhs > 5)
            mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
        const arma::uvec i_antenna = qd_mex_get_Col<arma::uword>(prhs[1], true, "i_antenna"); // 1-based, 0 = generic antenna; no shift intended
        const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 3) ? nullptr : prhs[2], {}, "flags");
        const arma::uvec i_node = (nrhs < 4) ? arma::uvec() : qd_mex_get_index_Col<arma::uword>(prhs[3], "i_node"); // 1-based -> 0-based
        const double center_freq = (nrhs < 5) ? NAN : qd_mex_get_scalar<double>(prhs[4], "center_freq", NAN);
        CALL_QD(quadriga_lib::set_antenna(layout, quadriga_lib::uint_list(i_antenna), flags, i_node, center_freq));
        plhs[0] = qd_mex_layout2struct(layout);
        return;
    }

    const std::string type = qd_mex_get_string(prhs[1], "", "type");
    const auto args = (nrhs < 3) ? std::unordered_map<std::string, arma::mat>() : qd_mex_layout_args(prhs[2], "args");
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 4) ? nullptr : prhs[3], {}, "flags");
    const arma::uvec i_node = (nrhs < 5) ? arma::uvec() : qd_mex_get_index_Col<arma::uword>(prhs[4], "i_node"); // 1-based -> 0-based
    const double center_freq = (nrhs < 6) ? NAN : qd_mex_get_scalar<double>(prhs[5], "center_freq", NAN);

    CALL_QD(quadriga_lib::set_antenna(layout, type, args, flags, i_node, center_freq));

    plhs[0] = qd_mex_layout2struct(layout);
}
