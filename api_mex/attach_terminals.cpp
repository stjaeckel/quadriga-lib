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
# ATTACH_TERMINALS
Select the serving Tx node of each terminal by coupling gain or RSRP

- Evaluates every Tx node for each terminal and returns the one with the highest coupling gain or the highest RSRP.
- The result selects the channels of the serving nodes in [[get_channels_layout]] and [[get_channels_from_rays]], or
  links each terminal to its serving site in the pairing of the layout (see Example).
- One call attaches at one frequency. This suits networks in which one band decides the serving cell for all bands.

## Usage:
```
[ i_tx_node, i_site, gain_dB ] = quadriga_lib.attach_terminals( layout, flags, i_port_freq, rays );
```

## Inputs:
- **`layout`** — Layout with links from [[init_link_states]], see [[layout]]
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'rsrp'`: choose by the RSRP of the rays instead of the coupling gain
  - `'oxygen'`: include the oxygen absorption, see [[ssf_models]] and Notes
- **`i_port_freq`** — `[i_tx_port, i_freq]`: port of the Tx antennas and index of the frequency in
  `layout.center_freq`, 1-based; default: `[1, 1]`
- **`rays`** — Rays of all links from [[generate_rays]], for `'rsrp'`; `{}` or `[]` = generated; cell array
  `[n_link, 1]` of `1xN` struct arrays, `N = 1` or `n_freq`; default: `{}`

## Outputs:
- **`i_tx_node`** — Serving Tx node of each terminal, 1-based (`i_tx_node` of [[get_channels_layout]] and
  [[get_channels_from_rays]]); uint64; `[n_rx_terminal, 1]`
- **`i_site`** — Serving site of each terminal, 1-based; uint64; `[n_rx_terminal, 1]`
- **`gain_dB`** — Coupling gain or RSRP in [dB] of each terminal from each Tx node, for the Tx port of `i_port_freq`,
  averaged over the Rx ports; for a terminal with several Rx nodes, the best one for each Tx node; -Inf for a Tx node
  without a link; `[n_rx_terminal, n_tx_node]`

## Example:
```
layout = quadriga_lib.generate_layout( 'UMa', 1, 3.5e9 );
layout = quadriga_lib.init_link_states( layout );
[ i_tx_node, i_site ] = quadriga_lib.attach_terminals( layout );
chan = quadriga_lib.get_channels_layout( layout, '', i_tx_node );   % serving sectors
layout.pairing = [ i_site.'; 1:numel( i_site ) ];
chan_site = quadriga_lib.get_channels_layout( layout );   % all sectors of the serving sites
```

## Notes:
- **Coupling gain** (default, TR 38.901 Table 7.8-1): the link gain plus the gain of a LOS path through both
  antennas, without small-scale fading. It ignores screens, blockers, visibility regions and the near field.
- **RSRP** (TR 36.873 eq. (8.1-1)): the received power of the rays of the channel for a transmit power of 1, including
  all effects that the channels include. Without `rays`, the function generates the rays of the first segment of each
  link; pass the rays if the channels need them anyway.
- **Evaluation**: at the first row of both nodes, with the link states of the first segment; `layout.pairing` is
  ignored.
- **Oxygen**: with `'rsrp'`, each ray is attenuated over its length, as in the channels. The coupling gain subtracts
  the loss over the LOS distance, an extension of the TR. Set the flag the same way in the channel functions.
- **Ports**: a dual-polarized UT, such as the generic antenna, reads 3 dB below one co-polarized element, because the
  gain is averaged over the Rx ports.
- **Choice**: ties go to the lower index. A terminal without any link gets node 1.
- **SIR and SINR** of a terminal follow from its row in `gain_dB`: with the linear gains $g_n$, the serving node $s$
  and all nodes transmitting with power $P$, $\mathrm{SIR} = g_s / \sum_{n \neq s} g_n$ and
  $\mathrm{SINR} = g_s / (\sum_{n \neq s} g_n + N/P)$, where the noise power is
  $N = -174 + 10 \log_{10} B + F_\mathrm{N}$ dBm for the bandwidth $B$ in [Hz] and the noise figure $F_\mathrm{N}$
  in [dB]. For unequal powers, use $P_n g_n$ in place of $g_n$.
- **Pairing**: `layout.pairing` links sites, so the Example computes all sectors of the serving site, while
  `i_tx_node` selects the serving sector. For multi-connectivity, `layout.pairing` may list several sites per
  terminal.

## See also:
- [[init_link_states]], [[generate_rays]] (link states and rays)
- [[calc_capacity]] (rates with the serving node in the channel index)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 1 || nrhs > 4)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 3)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const quadriga_lib::layout layout = qd_mex_struct2layout(prhs[0], false, "layout");
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 2) ? nullptr : prhs[1], {}, "flags");
    const arma::uvec i_port_freq = (nrhs < 3) ? arma::uvec() : qd_mex_get_index_Col<arma::uword>(prhs[2], "i_port_freq"); // 1-based -> 0-based
    const auto rays = (nrhs < 4 || mxIsEmpty(prhs[3])) ? std::vector<std::vector<quadriga_lib::gbsm_rays>>() : qd_mex_cell2rays(prhs[3], "rays");

    arma::uvec i_tx_node, i_site;
    arma::mat gain_dB;
    arma::uvec *p_i_site = (nlhs > 1) ? &i_site : nullptr;
    arma::mat *p_gain_dB = (nlhs > 2) ? &gain_dB : nullptr;
    CALL_QD(i_tx_node = quadriga_lib::attach_terminals(layout, flags, i_port_freq, rays, p_i_site, p_gain_dB));

    i_tx_node += 1; // 0-based -> 1-based
    plhs[0] = qd_mex_copy2matlab(&i_tx_node);
    if (nlhs > 1)
    {
        i_site += 1;
        plhs[1] = qd_mex_copy2matlab(&i_site);
    }
    if (nlhs > 2)
        plhs[2] = qd_mex_copy2matlab(&gain_dB);
}
