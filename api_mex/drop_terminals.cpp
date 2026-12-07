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
# DROP_TERMINALS
Drop UTs into the cells of the Tx nodes of a layout

- Replaces the Rx nodes by new UTs `UT1`, `UT2`, ..., dropped uniformly into the cells of the sites with the rules of
  the scenario of each site (minimum distance, height, speed, indoor state), as [[generate_layout]] drops them
- Use it to drop UTs for any set of Tx nodes, e.g. sites read from a CSV file or edited after [[generate_layout]]
- `ut_pos` places UTs at given positions with the same rules, before the dropped ones
- The Tx nodes, the antenna lists and `layout.seed` stay; `pairing` and `links` are emptied. The new UTs get the antenna
  that all old Rx nodes shared (`i_antenna`, with its bands), else the generic antenna

## Usage:
```
layout_out = quadriga_lib.drop_terminals( layout_in, n_ut, bounds, ut, indoor, options, flags, ...
    seed, ut_pos );
```

## Inputs:
- **`layout_in`** — Valid layout struct, fields in [[layout]]; the sectors of one site need different headings
- **`n_ut`** — UTs per cell (flag `'percell'`) or in total, at most 1e7 in total; 0 = no random UTs
- **`bounds`** — `[x_min, x_max, y_min, y_max]` in [m], finite, `x_min < x_max`, `y_min < y_max`; required unless
  `layout_in.wrap` has two vectors or `n_ut` is 0; default: `[]`
- **`ut`**, **`indoor`**, **`options`** — As in [[generate_layout]]; an entry or option that no family of the sites uses
  raises an error; defaults: `[]`
- **`flags`** — Options, a char array or a cell array of char arrays ([usage
  notes](mex_api.html#sec-general-usage-notes)); default (omitted or `[]`): `{'percell'}`; `{}` = none; a given list
  replaces the default list
  - `'percell'`: `n_ut` UTs in each cell; without it, `n_ut` UTs uniform over all cells
- **`seed`** — Seed >= 0; -1 = `layout_in.seed` if it is set, else the system random device; default: -1
- **`ut_pos`** — UTs at given positions in [m], in the coordinates of the Tx nodes, e.g. a line of positions from a site. They
  come first (`UT1`, `UT2`, … in column order), followed by the `n_ut` random UTs; with `n_ut` = 0 there are only these.
  A NaN z gets the usual UT height (Notes); a UT within 1e-4 m of a site or of its wrap images has no link and raises
  an error; `[3, n_pos]`; default: `[]`

## Outputs:
- **`layout_out`** — The layout with the Rx nodes replaced by the dropped UTs

## Notes:
- **Cells**: the Voronoi regions of the sites (the Tx nodes of one name, at the position of their first row), with the
  wrap images when `layout_in.wrap` is set. A site with several sectors is split into wedges by the nearest sector
  heading (±60° around each boresight for three sectors at equal spacing)
- **Drop area**: with two wrap vectors, the wrapped cluster, i.e. the points nearest to image 0 of a site among the
  images 0, $\pm a_1$, $\pm a_2$ and $\pm(a_1 - a_2)$; else `bounds`, which is then required. Given bounds limit the
  drop in both cases
- **Sites without a scenario family** (no scenario, or a conf name): height 1.5 m, no minimum distance unless `ut` entry
  1 gives one, speed 0, no O2I state; their UTs get `indoor` -1, `floor` -1 and `d2d_in` NaN when other UTs have states
- **Sites with `cell` = 0**, e.g. the micro sites of `M.2412_DenseUrban` config 3, form no cells: with `'percell'`, each
  of their Tx nodes adds `n_ut` UTs to the cell that holds its position, and the UTs keep the minimum distance of the
  site's own family (`ut` entry 1 if given) from them. A site closer than twice the minimum distance to another one can
  leave a cell too little room; such a cell raises an error
- **UTs at given positions** get the drop rules of the site with the nearest wrap image:
  - indoor or car state from the O2I fields at their position with the `indoor` share, floor, `d2d_in`, heading, speed
    and direction
  - height: a finite z is used as given (in a building: its floor, which must be at most 1000); NaN = the `ut` height
    if given, else that of the scenario (in a building: a drawn floor)
  - no minimum distance and no drop area
- **Order and reproducibility**: the UTs of `ut_pos` first, then the dropped ones, with `'percell'` ordered by cell.
  The drop is a function of the seed and does not depend on the thread count; each UT draws its heading, direction and
  floor from its own random stream, keyed by its name: a placed UT depends only on its position and column, and placing
  UTs renames the random ones after them
- The C++ in/out argument `layout` is split into `layout_in` / `layout_out`, so that the input stays unchanged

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
    const arma::vec bounds = qd_mex_layout_vec(nrhs, prhs, 2, "bounds"), ut = qd_mex_layout_vec(nrhs, prhs, 3, "ut");
    const arma::vec indoor = qd_mex_layout_vec(nrhs, prhs, 4, "indoor");
    const auto options = (nrhs < 6) ? std::unordered_map<std::string, std::vector<double>>() : qd_mex_layout_options(prhs[5], "options");
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 7) ? nullptr : prhs[6], {"percell"}, "flags");
    const arma::sword seed = (nrhs < 8) ? -1 : (arma::sword)qd_mex_get_seed(prhs[7], "seed");
    const arma::mat ut_pos = (nrhs < 9) ? arma::mat() : qd_mex_get_Mat<double>(prhs[8], false, "ut_pos");

    CALL_QD(quadriga_lib::drop_terminals(layout, n_ut, bounds, ut, indoor, options, flags, seed, ut_pos));

    plhs[0] = qd_mex_layout2struct(layout);
}
