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
# GET_LINK_LSP
Return the large-scale parameters that generate_rays draws for the links of a layout

- Returns the delay spread, K-factor, shadow fading, angular spreads and cross-polarization ratio that
  [[generate_rays]] draws for each link, without drawing the rays. The values hold at the first row of each segment.
- Use it to relate channels to their large-scale parameters, e.g. through the link row of the channel index (see
  Example).

## Usage:
```
lsp = quadriga_lib.get_link_lsp( layout, i_link );
```

## Inputs:
- **`layout`** — Layout with links from [[init_link_states]], see [[layout]]
- **`i_link`** — Propagation links, 1-based, without repetition; `[]` = all; default: `[]`; `[n_out]`

## Outputs:
- **`lsp`** — Large-scale parameters per link and frequency, in the order of [[lsp_generate]]. Last dimension: 1 = delay
  spread DS in [s]; 2 = K-factor KF and 3 = shadow fading SF as power ratios; 4 to 7 = the spreads ASD, ASA, ESD
  and ESA in [deg]; 8 = cross-polarization ratio XPR as a power ratio; `[n_out, n_freq, 8]`

## Example:
```
bs = quadriga_lib.generate_antenna( '3gpp', 10, 3.5e9 );
ut = quadriga_lib.generate_antenna( 'xpol' );
[ chan, gain_dB, layout, chan_ind ] = quadriga_lib.get_channels_tr38901( bs, ut, 'UMa', 3.5e9, 10, 1 );
lsp = quadriga_lib.get_link_lsp( layout );
for c = 1 : numel( chan ); lsp_c(c, :) = lsp( chan_ind(4, c), chan_ind(3, c), : ); end  % 8 per channel
los = layout.links.los( chan_ind(4, :) );                               % 1 = LOS, per channel
```

## Notes:
- **KF** is 1e-10 for links without a LOS ray (NLOS and O2I).
- **Agreement with the rays**: the rays reproduce these values only statistically. With the TR methods, the delay
  spread of the rays lies between 0.75 and 1.2 times the drawn value for 80 % of the UMa NLOS links; `'quadriga'`
  reproduces the drawn DS and KF.

## See also:
- [[generate_rays]] (the rays drawn from these values)
- [[lsp_generate]] (the model of the values)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 1 || nrhs > 2)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 1)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const quadriga_lib::layout layout = qd_mex_struct2layout(prhs[0], false, "layout");
    const arma::uvec i_link = (nrhs < 2) ? arma::uvec() : qd_mex_get_index_Col<arma::uword>(prhs[1], "i_link"); // 1-based -> 0-based

    arma::cube lsp;
    CALL_QD(lsp = quadriga_lib::get_link_lsp(layout, i_link));

    plhs[0] = qd_mex_copy2matlab(&lsp);
}
