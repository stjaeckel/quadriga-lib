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
Large-scale parameters of the propagation links of a layout, as drawn for their rays

- The delay spread, K-factor, shadow fading, angular spreads and cross-polarization ratio that [[generate_rays]] draws
  for each link from its conf file before it draws the clusters and rays, without drawing the rays: the output of
  [[lsp_generate]] for the random values ([[gbsm_draw]], `'lsf'`) and the SF standard deviation ([[path_loss]]) of each
  link
- The values at the segment start: the first row of the segment of the terminal and the site at its wrap image, as in
  [[generate_rays]]; the values of a link do not depend on the other requested links

## Usage:
```
lsp = quadriga_lib.get_link_lsp( layout, i_link );
```

## Inputs:
- **`layout`** — Layout with links from [[init_link_states]], see [[layout]]; raises an error if a field that determines
  the links changed since then, or if the sizes of its fields do not match
- **`i_link`** — Propagation links, 1-based, without repetition; `[]` = all; default: `[]`; `[n_out]`

## Outputs:
- **`lsp`** — LSPs per link (in the order of `i_link`) and frequency, the last dimension as in [[lsp_generate]]: delay
  spread DS in [s], K-factor KF and shadow fading SF as power ratios, azimuth spreads of departure and arrival ASD, ASA
  and elevation spreads ESD, ESA in [deg], cross-polarization ratio XPR (power ratio); `[n_out, n_freq, 8]`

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
- **KF**: the power of the LOS ray over that of the other rays; 1e-10 for links whose conf file has no LOS ray
  (`KF_mu` = -100 dB: NLOS and O2I). **SF**: the shadow fading of the link gain at the segment start,
  $10 \log_{10} \mathrm{SF}$ in dB
- **Drawn and measured**: how the rays reproduce these values
  - `'quadriga'`: the drawn KF and DS, at one frequency (several frequencies share the delays)
  - TR methods: random cluster delays and powers; the DS is 0.75 to 1.2 times the drawn value for 80 % of the UMa NLOS
    links, their KF slightly higher where clusters 25 dB below the strongest are dropped; the `_MF` methods shape the
    clusters with the LSPs at the anchor frequency
  - The angular spreads agree only statistically

## See also:
- [[generate_rays]] (the rays drawn from these values)
- [[get_channels_tr38901]] (`chan_ind` names the link of each channel)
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
