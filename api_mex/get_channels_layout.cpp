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
# GET_CHANNELS_LAYOUT
Compute the channels of a layout in one call

- Runs the three stages that compute the channels of a layout (see the
  [section description](mex_api.html#sec-network-layouts-and-mobility)) with their default settings and returns one
  channel per Tx node, Rx node and frequency. The results equal those of the stages called one by one.
- Link states in the layout are used as they are, also when they were edited. A layout without link states gets them
  for this call only; the layout itself does not change.

## Usage:
```
[ channels, chan_ind ] = quadriga_lib.get_channels_layout( layout, flags, i_tx_node, times, ...
    overlap, method, seed, config_dirs );
```

## Inputs:
- **`layout`** — Layout with `center_freq`, see [[layout]]
- **`flags`** — Options as in [[get_channels_from_rays]]: `'rays'`, `'phase'`, `'drift'`, `'oxygen'`,
  `'nolinkgain'`, `'all'`; a char array or a cell array of char arrays; default: none
- **`i_tx_node`** — Serving Tx node of each Rx terminal, as in [[get_channels_from_rays]]; `[]` = all Tx nodes;
  default: `[]`; `[n_rx_terminal]`
- **`times`** — Times in s at which all nodes are sampled, see [[sample_track]]; `[]` = each row of a node is one
  snapshot; default: `[]`; `[n_snap]`
- **`overlap`** — Length of the cross-fade between consecutive segments, as in [[get_channels_from_rays]]; default:
  0.5
- **`method`** — Method for links drawn in this call, as in [[init_link_states]]; `''` = the method of the link
  states in the layout, else `'38.901'`; another method than that of existing link states throws; default: `''`
- **`seed`** — Master seed for links drawn in this call, as in [[init_link_states]]; must be -1 if the layout has link
  states; default: -1
- **`config_dirs`** — Folders of user conf files for links drawn in this call, searched before the shipped folder;
  string or cell array of strings; default: `{}`

## Outputs:
- **`channels`** — Channels, a struct array, see [[channel]], ordered by Tx node, then Rx node, then frequency;
  `[1, n_channel]`
- **`chan_ind`** — Index of each channel, as in [[get_channels_from_rays]]; for links drawn in this call, row 4 is the
  index that [[init_link_states]] would give; uint64; `[5, n_channel]`

## Example:
```
layout = quadriga_lib.generate_layout( 'UMa', 3.5e9, 1 );
channels = quadriga_lib.get_channels_layout( layout );
```

## Notes:
- With `i_tx_node` from [[attach_terminals]], pass the same layout with its link states; link states drawn in this
  call can differ.
- The C++ output `chan_ind` is the second output.

## See also:
- [[init_link_states]], [[generate_rays]], [[get_channels_from_rays]] (the three stages)
- [[generate_layout]] (layouts of the TR scenario families)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 1 || nrhs > 8)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 2)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const quadriga_lib::layout layout = qd_mex_struct2layout(prhs[0], false, "layout");
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 2) ? nullptr : prhs[1], {}, "flags");
    const arma::uvec i_tx_node = (nrhs < 3) ? arma::uvec() : qd_mex_get_index_Col<arma::uword>(prhs[2], "i_tx_node"); // 1-based -> 0-based
    const arma::vec times = (nrhs < 4) ? arma::vec() : qd_mex_get_Col<double>(prhs[3], false, "times");
    const double overlap = (nrhs < 5) ? 0.5 : qd_mex_get_scalar<double>(prhs[4], "overlap", 0.5);
    const std::string method = (nrhs < 6) ? std::string() : qd_mex_get_string(prhs[5], "", "method");
    const arma::sword seed = (nrhs < 7) ? -1 : (arma::sword)qd_mex_get_seed(prhs[6], "seed");
    const std::vector<std::string> config_dirs = qd_mex_layout_config_dirs((nrhs < 8) ? nullptr : prhs[7]);

    std::vector<quadriga_lib::channel<double>> channels;
    arma::umat chan_ind;
    arma::umat *p_chan_ind = (nlhs > 1) ? &chan_ind : nullptr;
    CALL_QD(channels = quadriga_lib::get_channels_layout(layout, flags, i_tx_node, times, overlap, method, seed, config_dirs, p_chan_ind));

    plhs[0] = qd_mex_channel2struct(channels);
    if (nlhs > 1)
        plhs[1] = qd_mex_layout_index_out(chan_ind);
}

