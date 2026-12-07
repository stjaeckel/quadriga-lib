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
# GET_CHANNELS_LAYOUT
Channel coefficients of a layout in one call

- Computes the channels in one call from the layout: one channel per Tx node, Rx node and frequency, for the pairs in
  `layout.pairing` (empty: all pairs); `i_tx_node` selects one Tx node per terminal; [[get_channels_from_rays]] is the
  third stage alone, from given rays
- Supports tracks (with times or speeds), point drops that move with their speed, tracks of several segments, joined by
  the cross-fade of [[crossfade_segments]], and both output forms, `'taps'` and `'rays'`
- Runs the stages [[init_link_states]], [[generate_rays]] and [[get_channels_from_rays]] with their default settings;
  the results are those of the stages called one by one
- Without link states in `layout.links`, draws them for this call only and leaves the layout unchanged; with link
  states, uses them, also when they were edited

## Usage:
```
[ channels, chan_ind ] = quadriga_lib.get_channels_layout( layout, i_tx_node, times, output, ...
    mobility, overlap, flags, method, seed, config_dirs );
```

## Inputs:
- **`layout`** — Layout struct with `center_freq`; fields in [[layout]]; antennas as evaluated in
  `layout.antenna`, nodes without one use the generic antenna (see [[get_channels_from_rays]])
- **`i_tx_node`** — Tx node of each Rx terminal, 1-based, e.g. from [[attach_terminals]]; `[]` = all Tx nodes; default:
  `[]`; `[n_rx_terminal]`
- **`times`** — Snapshot times in [s]; `[]` = one snapshot per row; default: `[]`; `[n_snap]`
- **`output`** — `'taps'` or `'rays'`; default: `'taps'`
- **`mobility`** — `'phase'`, `'drift'` or `'auto'`; default: `'auto'`
- **`overlap`** — Length of the cross-fade ramp between consecutive segments as a part of the shorter one, in [0, 1],
  centred on the first row of the new segment; 0 = a switch at that row, see [[crossfade_segments]]; default: 0.5
- **`flags`** — Options, a char array or a cell array of char arrays ([usage
  notes](mex_api.html#sec-general-usage-notes)); default (omitted or `[]`): `{'pathloss'}`; `{}` = none; a given list
  replaces the default list
  - `'oxygen'`: oxygen absorption of TR 38.901 clause 7.6.1; it is not part of the link gain, so it stays without
    `'pathloss'`
  - `'pathloss'`: the link gain in the coefficients, as in [[get_channels_from_rays]]
- **`method`** — `'38.901'`, `'38.901_MF'`, `'38.901_LB'`, `'38.901_MF_LB'` or `'quadriga'`; `''` = the method of filled links, else `'38.901'`; another
  method than that of filled links raises an error; default: `''`
- **`seed`** — Master seed for empty links, as in [[init_link_states]]; with filled links only -1; default: -1
- **`config_dirs`** — Folders of user conf files for empty links, searched before the shipped folder; string or cell
  array of strings; default: `{}`

## Outputs:
- **`channels`** — Channels, Tx node fastest, then Rx node, then frequency; struct array, fields in
  [[channel]]; `[1, n_channel]`
- **`chan_ind`** — Indices of each channel, 1-based; uint64; `[3, n_channel]`:
  - row 1: Tx node, the entry of `layout.tx`
  - row 2: Rx node, the entry of `layout.rx`
  - row 3: frequency, the entry of `layout.center_freq`

## Example:
```
layout = quadriga_lib.generate_layout( '38.901_UMa', 1, 3.5e9 );
channels = quadriga_lib.get_channels_layout( layout );
```

## Notes:
- **Memory**: the links are processed in batches of at most 256 propagation links (the segments of a track in one
  batch), so that the rays of one batch bound the memory; the results do not depend on the batches
- **Link states**: `layout.links` holds none when `layout.links.method` is empty, e.g. after `layout.links = []`. With
  link states, `seed` and `config_dirs` are not used. A layout without linked pairs gives an empty result
- **Scatterers**: the mobility `'drift'` (also `'auto'` with `'quadriga'`) solves the scatterers
- **Selected Tx nodes**: `i_tx_node` selects the channels as in [[get_channels_from_rays]]; rays are generated only for
  the links of each terminal to the site of its Tx node. With `i_tx_node` from [[attach_terminals]], pass the same
  layout with its link states; link states drawn in this call can differ, e.g. with another seed
- **No link row** in `chan_ind`: a terminal on a track has one propagation link per segment, so one channel can span
  several links, those of its site and terminal in `layout.links`
- The C++ output `chan_ind` is the second output; the wrapper adds the folder of the shipped conf files to `config_dirs`

## See also:
- [[init_link_states]], [[generate_rays]], [[get_channels_from_rays]] (the three stages)
- [[generate_layout]] (layouts of the TR scenarios)
- [[get_link_lsp]] (large-scale parameters of the links; it needs the link states, so call [[init_link_states]] first and
  pass that layout to both functions)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 1 || nrhs > 10)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 2)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const quadriga_lib::layout layout = qd_mex_struct2layout(prhs[0], false, "layout");
    const arma::uvec i_tx_node = (nrhs < 2) ? arma::uvec() : qd_mex_get_index_Col<arma::uword>(prhs[1], "i_tx_node"); // 1-based -> 0-based
    const arma::vec times = (nrhs < 3) ? arma::vec() : qd_mex_get_Col<double>(prhs[2], false, "times");
    const std::string output = (nrhs < 4) ? std::string("taps") : qd_mex_get_string(prhs[3], "taps", "output");
    const std::string mobility = (nrhs < 5) ? std::string("auto") : qd_mex_get_string(prhs[4], "auto", "mobility");
    const double overlap = (nrhs < 6) ? 0.5 : qd_mex_get_scalar<double>(prhs[5], "overlap", 0.5);
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 7) ? nullptr : prhs[6], {"pathloss"}, "flags");
    const std::string method = (nrhs < 8) ? std::string() : qd_mex_get_string(prhs[7], "", "method");
    const arma::sword seed = (nrhs < 9) ? -1 : (arma::sword)qd_mex_get_seed(prhs[8], "seed");
    const std::vector<std::string> config_dirs = qd_mex_layout_config_dirs((nrhs < 10) ? nullptr : prhs[9]);

    std::vector<quadriga_lib::channel<double>> channels;
    arma::umat chan_ind;
    arma::umat *p_chan_ind = (nlhs > 1) ? &chan_ind : nullptr;
    CALL_QD(channels = quadriga_lib::get_channels_layout(layout, i_tx_node, times, output, mobility, overlap, flags, method, seed, config_dirs,
                                                         p_chan_ind));

    plhs[0] = qd_mex_channel2struct(channels);
    if (nlhs > 1)
        plhs[1] = qd_mex_layout_index_out(chan_ind);
}
