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
# EXPORT_RAYS_QRT
Write the rays of a layout with their link gain to a QRT file

- Stores the rays of the linked pairs with their link gain as channel impulse responses (CIRs): one origin per site,
  one destination per terminal and one CIR per row of the terminal.
- This separates the ray generation from the antennas: [[qrt_file_read]], [[gbsm_paths2rays]] and [[gbsm_channel]]
  turn a CIR into channels for any arrays, orientations and positions.

## Usage:
```
shift = quadriga_lib.export_rays_qrt( fn, layout, rays );
```

## Inputs:
- **`fn`** — QRT file, replaced if it exists
- **`layout`** — Layout with links from [[init_link_states]], see [[layout]]; one frequency for the TR methods
  (`'quadriga'`: up to 127), Tx nodes with one row and no speed, no wrap-around
- **`rays`** — Rays of all links from [[generate_rays]], possibly edited, with all frequencies per link; `{}` =
  generated; cell array `[n_link, 1]` of 1x1 structs; default: `{}`

## Outputs:
- **`shift`** — Shift of the local coordinates in x and y in [m]; add it to the positions read back; `[2, 1]`

## Notes:
- **Content**: the paths of each CIR hold the rays of the segment at that row, the link gain, and the loss of screens
  and blockers. A CIR read back gives the channel of [[get_channels_from_rays]] (flags `'rays'` and `'drift'`) at
  that row within float32 accuracy, outside the cross-fades between segments.
- **Reading back**: use [[gbsm_paths2rays]] with the method of the links, then [[gbsm_channel]] with link gain 0 and
  the path model `'drift'`.
- **Pairs**: only the pairs of `layout.pairing` (empty: all) hold paths.
- **Point drops with speed** get one CIR; their motion is applied when the CIR is evaluated.
- **Limits of the [QRT file format](formats.html#qrt)**: a CIR gives rays, not the taps of the TR. Links with
  visibility regions or near field cannot be written.

## See also:
- [[qrt_file_read]], [[gbsm_paths2rays]], [[gbsm_channel]] (evaluation of the file)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 2 || nrhs > 3)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 1)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const std::string fn = qd_mex_get_string(prhs[0], "", "fn");
    const quadriga_lib::layout layout = qd_mex_struct2layout(prhs[1], false, "layout");
    const auto rays = (nrhs < 3 || mxIsEmpty(prhs[2])) ? std::vector<std::vector<quadriga_lib::gbsm_rays>>() : qd_mex_cell2rays(prhs[2], "rays");

    arma::vec shift;
    CALL_QD(shift = quadriga_lib::export_rays_qrt(fn, layout, rays));

    plhs[0] = qd_mex_copy2matlab(&shift);
}
