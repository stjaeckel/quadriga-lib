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
Serving Tx node of each terminal of a layout by the coupling gain or by RSRP

- Evaluates every Tx node for each terminal and returns the one with the highest coupling gain or, with the flag
  `'rsrp'`, the highest RSRP, with its site and the gains of all nodes
- Pass the result as `i_tx_node` to [[get_channels_layout]] or [[get_channels_from_rays]] to compute only the channels
  of the serving Tx nodes, or all channels with the flag `'all'` of those functions and the serving node in row 5 of
  `chan_ind`; or link each terminal to its serving site in `layout.pairing` (see Example) for all its sectors
- One call attaches at one frequency, the band of `i_port_freq`, the first band by default; this suits networks in which
  one band decides the serving cell for all, e.g. a 3.5 GHz layer whose cells also serve the 28 GHz carriers of the same
  sites. The result is one serving Tx node per terminal

## Usage:
```
[ i_tx_node, i_site, gain_dB ] = quadriga_lib.attach_terminals( layout, flags, i_port_freq, rays );
```

## Inputs:
- **`layout`** — Layout with links from [[init_link_states]], see [[layout]]; Tx nodes required if there are terminals
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'rsrp'`: the RSRP of the rays decides (Notes); without it, the coupling gain
  - `'oxygen'`: oxygen absorption of each path over its length, TR 38.901 clause 7.6.1 (see [[ssf_models]]); also in the
    gains and the choice of the node (Notes)
- **`i_port_freq`** — `[i_tx_port, i_freq]`: port of the Tx antennas and frequency index into `layout.center_freq`, both
  1-based; default: `[1, 1]`
- **`rays`** — `'rsrp'`: rays of all links from [[generate_rays]], possibly edited; `{}` or `[]` = generated (Notes);
  cell array `[n_link, 1]` of `1xN` struct arrays, `N = 1` or `n_freq`; default: `{}`

## Outputs:
- **`i_tx_node`** — Serving Tx node per terminal, 1-based (used by [[get_channels_layout]], [[get_channels_from_rays]]);
  uint64; `[n_rx_terminal, 1]`
- **`i_site`** — Serving site per terminal, 1-based; uint64; `[n_rx_terminal, 1]`
- **`gain_dB`** — Received power over transmitted power in dB, of each terminal from each Tx node;
  `[n_rx_terminal, n_tx_node]`
  - without `'rsrp'`: the coupling gain: path loss, shadow fading, O2I loss and the antenna gains, without small-scale
    fading
  - with `'rsrp'`: the RSRP for a transmit power of 1, i.e. the same with the small-scale fading of the rays
  - for the Tx port of `i_port_freq`, averaged over the Rx ports
  - the serving Tx node of a terminal is the column with the highest value; the SIR and SINR follow from the row of the
    terminal (Notes)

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
- **Evaluation**: at the first rows of both nodes and the frequency of `i_port_freq`, with the link states of the first
  segment, the wrap image and the antennas as in [[get_channels_from_rays]]; `layout.pairing` is ignored
- **Coupling gain** (default, TR 38.901 Table 7.8-1): the link gain of [[get_channels_from_rays]] plus the gain of one
  unit-gain LOS path through both antennas (port weights, element positions, orientations), as [[get_channels_planar]]
  gives it; no rays
- **`'rsrp'`** (TR 36.873 eq. (8.1-1)): per Rx port the sum of $\lvert h \rvert^2$ over the rays of [[gbsm_channel]]
  (flags `'rays'` and `'phase'`), link gain included, transmit power 1
- **Screens** (`layout.screens`, see [[layout]]): `'rsrp'` includes their loss, with the screens at the time of the
  first row of the Rx node; the coupling gain has no rays and ignores them
- **Blockers** (flags `'blockage'` and `'selfblock'` of [[init_link_states]]): `'rsrp'` includes their loss at the first
  row of the terminal; the coupling gain ignores them
- **Visibility regions and near field** (flags `'sns'` and `'nearfield'` of [[init_link_states]]): `'rsrp'` applies them
  as the channels do; the coupling gain ignores them
- **Rays**: without `rays`, `'rsrp'` generates the rays of the first segment of each link, at all frequencies of the
  layout and at the cost of one [[generate_rays]] call, from the current `layout.links` (also when edited), in batches
  of up to 4096 links that it discards after use. Edited rays must be passed. Passing the rays avoids generating them
  twice when the channels need them anyway
- **Oxygen** (flag `'oxygen'`, see [[ssf_models]]): `'rsrp'` attenuates each ray over its path length, as the channel
  functions do; rays that are already attenuated get the loss twice. The coupling gain subtracts
  $\alpha(f)\, d_\mathrm{3D} / 1000$ dB, with $\alpha(f)$ in dB/km of TR 38.901 Table 7.6.1-1 at the frequency $f$ of
  `i_port_freq` and the LOS distance $d_\mathrm{3D}$ in m to the wrap image of the site; the TR does not define the loss
  for this rule, so this extends it, and in NLOS $d_\mathrm{3D}$ is a lower bound of the path length. Set the flag
  `'oxygen'` the same in the channel functions
- **Ports**: both take $\lvert h \rvert^2$ of the Tx port of `i_port_freq` only (default: the first polarization,
  sub-array and beam) and average it over the Rx ports, so a dual-polarized UT (such as the generic antenna) reads 3 dB
  below one co-polarized element; a calibration sets the UT antenna of the TR. A Tx port with zero weights (a disabled
  beam) has the gain -Inf; if that port has zero weights at all Tx nodes, the call raises an error
- **Choice**: a terminal takes the highest value of its nodes; ties go to the lowest index. A Tx node without a
  propagation link (co-located) has -Inf; a terminal without any link gets node 1
- **SIR and SINR** of a terminal with one Rx node (metric 2 of TR 38.901 Tables 7.8-1 and 7.8-2; with several Rx nodes,
  `gain_dB` holds the best one for each Tx node): with $g_n = 10^{0.1 G_n}$ for the values $G_n$ of the terminal in
  `gain_dB` (-Inf gives $g_n = 0$), its serving node $s$ and all nodes transmitting with power $P$ on that port,
  $\mathrm{SIR} = g_s / \sum_{n \neq s} g_n$ and $\mathrm{SINR} = g_s / (\sum_{n \neq s} g_n + N/P)$. The noise power
  $N$ in dBm is $-174 + 10 \log_{10} B + F_\mathrm{N}$ with the bandwidth $B$ in Hz and the noise figure $F_\mathrm{N}$
  in dB; $P$ and $N$ are linear in the same unit. Without links, the SIR is NaN. For unequal powers, use $P_n g_n$ for
  $g_n$, also to choose $s$, and $N$ for $N/P$
- **Pairing**: `layout.pairing` holds pairs of site and terminal, so the Example links all sectors of the serving site,
  while `i_tx_node` of the channel functions selects the serving sector; given together, the pairs of a terminal must
  include the site of its Tx node. For multi-connectivity, `layout.pairing` may list several sites per terminal, e.g.
  all sites within a margin of the best value in `gain_dB`, and without `i_tx_node` the channel functions compute the
  links to all of them

## See also:
- [[init_link_states]], [[generate_rays]] (link states and rays)
- [[get_channels_from_rays]] (channels of the linked pairs)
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
