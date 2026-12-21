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
# GENERATE_RAYS
Generate the rays of the propagation links of a layout

- This is the second of the three stages that compute the channels of a layout (see the
  [section description](mex_api.html#sec-network-layouts-and-mobility)). For each requested link, it runs the
  [geometry-based stochastic model](mex_api.html#sec-geometry-based-stochastic-model) with the link states of
  [[init_link_states]].
- The rays have no antennas, so they can be edited before [[get_channels_from_rays]] applies the antennas. The rays
  of a link do not depend on the other requested links.

## Usage:
```
rays = quadriga_lib.generate_rays( layout, i_link, flags );
```

## Inputs:
- **`layout`** — Layout with links from [[init_link_states]], see [[layout]]
- **`i_link`** — Propagation links, 1-based, without repetition; `[]` = all; default: `[]`; `[n_out]`
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'scatterers'`: compute the first- and last-bounce scatterers, needed for the path model `'drift'`

## Outputs:
- **`rays`** — Rays per link and frequency, a cell array `[n_out, 1]` of `1xN` struct arrays (see [[gbsm_rays]]),
  `N = n_freq` with one frequency each for the TR methods, `N = 1` with all frequencies for `'quadriga'` (used by
  [[get_channels_from_rays]], [[attach_terminals]], [[export_rays_qrt]])

## Notes:
- **Position**: the rays are drawn at the first row of the segment, with the site at its wrap image.
- **Methods**: the TR methods draw one set of clusters and rays per frequency (`_MF`: the clusters at the anchor
  frequency). `'quadriga'` draws one set for all frequencies, always with scatterers, and uses the outdoor part of
  the distance in the path loss.
- **Memory** grows with the rays per cluster of the `_LB` methods: one UMi site with 450 links at three frequencies
  needs about 2 GB at 400 rays per cluster.
- **Edited link states**: an edited `los` or `indoor` in `layout.links` selects the matching conf and its seed; an
  edited `gbsm_seed` is used while the conf is unchanged.

## See also:
- [[init_link_states]] (stage 1), [[get_channels_from_rays]] (stage 3)
- [[get_link_lsp]] (the large-scale parameters the rays are drawn from)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 1 || nrhs > 3)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 1)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const quadriga_lib::layout layout = qd_mex_struct2layout(prhs[0], false, "layout");
    const arma::uvec i_link = (nrhs < 2) ? arma::uvec() : qd_mex_get_index_Col<arma::uword>(prhs[1], "i_link"); // 1-based -> 0-based
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 3) ? nullptr : prhs[2], {}, "flags");

    std::vector<std::vector<quadriga_lib::gbsm_rays>> rays;
    CALL_QD(rays = quadriga_lib::generate_rays(layout, i_link, flags));

    plhs[0] = qd_mex_rays2cell(std::move(rays));
}
