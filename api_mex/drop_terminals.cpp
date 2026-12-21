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
# DROP_TERMINALS
Drop new UTs into the cells of the Tx nodes of a layout

- Replaces the Rx nodes by new UTs `UT1`, `UT2`, ..., dropped uniformly into the cells of the sites with the rules of
  each site's scenario family, as [[generate_layout]] drops them.
- Use it for any set of Tx nodes, e.g. sites read from a CSV file or edited after [[generate_layout]]. UTs can also be
  placed at given positions with the same rules.
- The Tx nodes and antennas stay; the pairing and the link states are emptied. The new UTs get the antenna that all
  old Rx nodes shared, else the generic antenna.

## Usage:
```
layout_out = quadriga_lib.drop_terminals( layout_in, n_ut, seed, flags, bounds, ut, indoor, ut_pos, ...
    options );
```

## Inputs:
- **`layout_in`** — Layout, see [[layout]]
- **`n_ut`** — UTs per cell, or in total with the flag `'global'`, at most 1e7 in total; 0 = no random UTs
- **`seed`** — Seed of the random numbers, >= 0; -1: `layout_in.seed` if it is set, else drawn from the system random
  device; default: -1
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'global'`: `n_ut` UTs in total, uniform over all cells; without it, `n_ut` UTs in each cell
- **`bounds`** — Drop area `[x_min, x_max, y_min, y_max]` in m; required unless `layout_in.wrap` has two vectors
  or `n_ut` is 0; default: `[]`
- **`ut`** — `[height, min_distance, speed, bank, tilt, heading, direction]` of the UTs, as in [[generate_layout]];
  NaN or omitted = the rule of the scenario family of each site; default: `[]`
- **`indoor`** — `[indoor_ratio, min_floors, max_floors, floor_height]`, as in [[generate_layout]]; default: `[]`
- **`ut_pos`** — UTs at given positions in m, placed before the random UTs; a NaN z gets the usual UT height;
  `[3, n_pos]`; default: `[]`
- **`options`** — Struct with the field `p_residential` (SMa): share of residential buildings, 0 to 1, as in
  [[generate_layout]]; default: `[]`

## Outputs:
- **`layout_out`** — The layout with the Rx nodes replaced by the dropped UTs

## Notes:
- **Cells** are the regions nearest to each site, with its wrap images when `layout_in.wrap` is set; a site with
  several sectors is split by the nearest sector heading. With two wrap vectors, the UTs are dropped into the wrapped
  cluster, else into `bounds`; given `bounds` limit the drop in both cases.
- **Sites without a scenario family** (no `scenario` value, or a conf name) give their UTs height 1.5 m, speed 0, no
  minimum distance and no indoor state.
- **Sites with `cell` = 0**, e.g. the micro sites of `M.2412_DenseUrban` config 3, form no cells; without
  `'global'`, each of them adds `n_ut` UTs to the cell that holds it.
- **UTs at given positions** get the indoor state, floor, heading and speed of the site with the nearest wrap image,
  but no minimum distance and no drop area.
- **Order**: the UTs of `ut_pos` come first, in column order, then the dropped ones, ordered by cell without
  `'global'`.
- **Reproducibility**: the drop depends only on the seed, not on the thread count.
- The C++ in/out argument `layout` is split into `layout_in` / `layout_out`, so that the input stays unchanged.

## See also:
- [[generate_layout]] (layouts from presets, with this drop)
- [[generate_track]] (tracks for the UTs)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 2 || nrhs > 9)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 1)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    quadriga_lib::layout layout = qd_mex_struct2layout(prhs[0], true, "layout_in");
    const arma::uword n_ut = qd_mex_get_scalar<arma::uword>(prhs[1], "n_ut", 0);
    const arma::sword seed = (nrhs < 3) ? -1 : (arma::sword)qd_mex_get_seed(prhs[2], "seed");
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 4) ? nullptr : prhs[3], {}, "flags");
    const arma::vec bounds = qd_mex_layout_vec(nrhs, prhs, 4, "bounds"), ut = qd_mex_layout_vec(nrhs, prhs, 5, "ut");
    const arma::vec indoor = qd_mex_layout_vec(nrhs, prhs, 6, "indoor");
    const arma::mat ut_pos = (nrhs < 8) ? arma::mat() : qd_mex_get_Mat<double>(prhs[7], false, "ut_pos");
    const auto options = (nrhs < 9) ? std::unordered_map<std::string, double>() : qd_mex_layout_options(prhs[8], "options");

    CALL_QD(quadriga_lib::drop_terminals(layout, n_ut, seed, flags, bounds, ut, indoor, ut_pos, options));

    plhs[0] = qd_mex_layout2struct(layout);
}
