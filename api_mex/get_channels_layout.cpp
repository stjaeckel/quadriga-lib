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
  `layout.pairing` (empty: all pairs); `i_tx_node` selects one Tx node per terminal or, with `'all'`, only marks it in
  `chan_ind`; [[get_channels_from_rays]] is the third stage alone, from given rays
- Supports tracks (with times or speeds), point drops that move with their speed, tracks of several segments, joined by
  the cross-fade of [[crossfade_segments]], and both output forms, taps and rays (flag `'rays'`)
- Runs the stages [[init_link_states]], [[generate_rays]] and [[get_channels_from_rays]] with their default settings;
  the results are those of the stages called one by one
- Without link states in `layout.links`, draws them for this call only and leaves the layout unchanged; with link
  states, uses them, also when they were edited

## Usage:
```
[ channels, chan_ind ] = quadriga_lib.get_channels_layout( layout, flags, i_tx_node, times, ...
    overlap, method, seed, config_dirs );
```

## Inputs:
- **`layout`** — Layout with `center_freq`, see [[layout]]; antennas as evaluated in `layout.antenna`, nodes without one
  use the generic antenna (see [[get_channels_from_rays]])
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'rays'`: one path per ray; without it, the rays summed per tap, see [[gbsm_channel]]
  - `'phase'`: path model with plane waves ([[ssf_models]]), as in [[get_channels_from_rays]]; the default for the TR
    methods
  - `'drift'`: path model with spherical waves ([[ssf_models]]), as in [[get_channels_from_rays]]; the default for
    `'quadriga'`; not together with `'phase'`
  - `'oxygen'`: oxygen absorption of each path over its length, TR 38.901 clause 7.6.1 (see [[ssf_models]]); applied on
    top of the link gain, so also with `'nolinkgain'`
  - `'nolinkgain'`: the link gain left out of the coefficients, as in [[get_channels_from_rays]]
  - `'all'`: with `i_tx_node`, the channels to all Tx nodes of the pairs, as in [[get_channels_from_rays]]
- **`i_tx_node`** — Tx node of each Rx terminal, 1-based, e.g. from [[attach_terminals]]; `[]` = all Tx nodes; default:
  `[]`; `[n_rx_terminal]`
- **`times`** — Times in [s] at which all nodes are sampled along their tracks, see [[sample_track]]; one time grid for
  all nodes; `[]` = each row of a node's positions is one snapshot; default: `[]`; `[n_snap]`
- **`overlap`** — Length of the cross-fade ramp between consecutive segments as a part of the shorter one, in [0, 1],
  centered on the first row of the new segment; 0 = a switch at that row, see [[crossfade_segments]]; default: 0.5
- **`method`** — `'38.901'`, `'38.901_MF'`, `'38.901_LB'`, `'38.901_MF_LB'` or `'quadriga'`; `''` = the method of filled
  links, else `'38.901'`; another method than that of filled links raises an error; default: `''`
- **`seed`** — Master seed for empty links, as in [[init_link_states]]; with filled links only -1; default: -1
- **`config_dirs`** — Folders of user conf files for empty links, searched before the shipped folder; string or cell
  array of strings; default: `{}`



## Outputs:
- **`channels`** — Channels, Tx node fastest, then Rx node, then frequency; struct array, see
  [[channel]]; `[1, n_channel]`
- **`chan_ind`** — Indices of each channel, 1-based; uint64; `[5, n_channel]`:
  - row 1: Tx node, the entry of `layout.tx`
  - row 2: Rx node, the entry of `layout.rx`
  - row 3: frequency, the entry of `layout.center_freq`
  - row 4: propagation link of the first segment that holds a snapshot, the entry of `layout.links`
  - row 5: serving Tx node of the terminal of the Rx node, from `i_tx_node`; the number of Tx nodes + 1 without it

## Example:
```
layout = quadriga_lib.generate_layout( 'UMa', 1, 3.5e9 );
channels = quadriga_lib.get_channels_layout( layout );
```

## Notes:
- **Memory**: the links are processed in batches of at most 256 propagation links (the segments of a track in one
  batch), so that the rays of one batch bound the memory; the results do not depend on the batches
- **Link states**: `layout.links` holds none when `layout.links.method` is empty, e.g. after `layout.links = []`. With
  link states, `seed` and `config_dirs` are not used. A layout without linked pairs gives an empty result
- **Scatterers**: the path model `'drift'` (also without a path-model flag with `'quadriga'`) solves the scatterers
- **Selected Tx nodes**: `i_tx_node` selects the channels as in [[get_channels_from_rays]]; rays are generated only for
  the links of each terminal to the site of its Tx node (with `'all'`: of all pairs). With `i_tx_node` from
  [[attach_terminals]], pass the same layout with its link states; link states drawn in this call can differ, e.g. with
  another seed
- **Link row** of `chan_ind`: as in [[get_channels_from_rays]]; for links drawn in this call, row 4 is the index that
  [[init_link_states]] gives the same link of the layout; the link states are those of this call
- The C++ output `chan_ind` is the second output; the wrapper adds the folder of the shipped conf files to `config_dirs`

## See also:
- [[init_link_states]], [[generate_rays]], [[get_channels_from_rays]] (the three stages)
- [[generate_layout]] (layouts of the TR scenario families)
- [[get_link_lsp]] (large-scale parameters of the links; it needs the link states, so call [[init_link_states]] first and
  pass that layout to both functions)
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

