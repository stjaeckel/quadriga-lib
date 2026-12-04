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
# LINK_LSP
Large-scale parameters of the propagation links of a layout, as drawn for their rays

- The delay spread, K-factor, shadow fading, angular spreads and cross-polarization ratio that [[generate_rays]]
  draws for each link from its conf file before it draws the clusters and rays, without drawing the rays
- The values at the drop: the first row of the segment of the terminal and the site at its wrap image, as in
  [[generate_rays]]; the values of a link do not depend on the other requested links

## Usage:
```
lsp = quadriga_lib.link_lsp( layout, i_link );
```

## Inputs:
- **`layout`** — Layout struct with links from [[init_link_states]]; fields in [[layout]]; raises an error if a
  member that determines the links changed since then, or if the sizes of its members do not match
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
lsp = quadriga_lib.link_lsp( layout );
c = 5;                                                                  % a channel
lsp_c = squeeze( lsp( chan_ind(4, c), chan_ind(3, c), : ) );            % its 8 values
los = layout.links.los( chan_ind(4, :) );                               % 1 = LOS, per channel
```

## Notes:
- **KF**: the power of the LOS ray over that of the other rays; 1e-10 for links whose conf file has no LOS ray
  (`KF_mu` = -100 dB: NLOS and O2I). **SF**: the shadow fading of the link gain at the drop, $10 \log_{10} \mathrm{SF}$ in dB
- **Drawn and measured**: at one frequency, the rays of `'quadriga'` have this KF and DS (several frequencies share
  the delays). The TR methods draw the cluster delays and powers at random: the DS of their rays is 0.75 to 1.2 times the
  drawn value for 80 % of the UMa NLOS links, and their KF is slightly higher where clusters 25 dB below the strongest
  are dropped; `'38.901_MF'` shapes the clusters with the LSPs at the anchor frequency. The angular spreads of the
  rays agree only statistically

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
    CALL_QD(lsp = quadriga_lib::link_lsp(layout, i_link));

    plhs[0] = qd_mex_copy2matlab(&lsp);
}
