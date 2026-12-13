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
# GET_CHANNELS_FROM_RAYS
Compute the channels of a layout from given rays

- This is the last of the three stages that compute the channels of a layout (see the
  [section description](mex_api.html#sec-network-layouts-and-mobility)). It applies the antennas, the motion of the
  nodes and the link gain to the rays and returns one channel per Tx node, Rx node and frequency.
- Running the stages one by one lets you edit the rays, generate them in batches, or compute several selections of
  Tx nodes from the same rays; [[get_channels_layout]] runs all three in one call.

## Usage:
```
[ channels, chan_ind ] = quadriga_lib.get_channels_from_rays( layout, rays, flags, i_link, i_tx_node, ...
    times, overlap );
```

## Inputs:
- **`layout`** — Layout with links from [[init_link_states]], see [[layout]]
- **`rays`** — Rays of the links from [[generate_rays]], possibly edited; cell array `[n_out, 1]` of `1xN` struct
  arrays, `N = 1` or `n_freq`
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'rays'`: one path per ray; without it, the rays are summed per tap, see [[gbsm_channel]]
  - `'phase'`: path model with plane waves, see [[ssf_models]]; the default for the TR methods
  - `'drift'`: path model with spherical waves, see [[ssf_models]]; needs rays with scatterers; the default for
    `'quadriga'`
  - `'oxygen'`: oxygen absorption of each path, see [[ssf_models]]
  - `'absolute'`: include the LOS delay in all delays
  - `'nolinkgain'`: leave the link gain (path loss, shadow fading, O2I loss) out of the coefficients; the K-factor
    ratio and the oxygen absorption stay
  - `'all'`: compute the channels to all Tx nodes of the pairs also when `i_tx_node` is given; it then only fills row
    5 of `chan_ind`
- **`i_link`** — Propagation links that `rays` belongs to, as passed to [[generate_rays]], 1-based; `[]` = all
  links; default: `[]`; `[n_out]`
- **`i_tx_node`** — Serving Tx node of each Rx terminal, 1-based, e.g. from [[attach_terminals]]; only the channels
  to it are computed (see `'all'`); `[]` = all Tx nodes; default: `[]`; `[n_rx_terminal]`
- **`times`** — Times in [s] at which all nodes are sampled, see [[sample_track]]; `[]` = each row of a node is one
  snapshot; default: `[]`; `[n_snap]`
- **`overlap`** — Length of the cross-fade between consecutive segments, as a part of the shorter one, in [0, 1], see
  [[crossfade_segments]]; default: 0.5

## Outputs:
- **`channels`** — Channels, a struct array, see [[channel]] and [[gbsm_channel]]; `[1, n_channel]`
- **`chan_ind`** — Index of each channel, 1-based; uint64; `[5, n_channel]`:
  - row 1: Tx node, the entry of `layout.tx`
  - row 2: Rx node, the entry of `layout.rx`
  - row 3: frequency, the entry of `layout.center_freq`
  - row 4: propagation link, the entry of `layout.links`; on a track of several segments, the first segment that the
    channel covers
  - row 5: serving Tx node from `i_tx_node`; the number of Tx nodes + 1 if `i_tx_node` is omitted

## Notes:
- **Order and names**: the channels are ordered by Tx node, then Rx node, then frequency, and named
  `<tx>:<sector>_<rx>:<sector>`.
- **Selection**: only the channels of the given links and of the pairs in `layout.pairing` (empty: all pairs) are
  computed. With `i_tx_node`, each terminal keeps the channels to its Tx node for the whole track (no handover); a
  terminal without a given link to the site of that node gets no channel, or with `'all'` only its other channels.
- **Link gain**: the path loss, shadow fading and O2I loss of [[lsf_models]] are evaluated at each snapshot. Screens
  (`layout.screens`, see [[layout]]) and the blockers of [[init_link_states]] attenuate each path at its snapshot.
- **Antennas**: each node uses its antenna at the frequency of the channel; a node without an antenna uses the
  generic antenna (see [[layout]]). With wrap-around, `tx_pos` of the channels is the position of the site's image.
- **Segments**: each segment uses its own rays, and consecutive segments are joined by the cross-fade of
  [[crossfade_segments]]. The ray data of a segment are valid only up to the validity limit of the path model, about
  0.1 to 1 m with `'phase'` and 1.5 to 12 m with `'drift'` ([[gbsm_channel]]); the layout functions do not check it,
  so split long tracks into segments.
- **Delays**: with `'phase'`, the delays of each segment are relative to its own LOS delay; with `'drift'`, relative
  to the LOS delay at each snapshot.
- The C++ output `chan_ind` is the second output.

## See also:
- [[init_link_states]], [[generate_rays]] (stages 1 and 2)
- [[get_channels_layout]] (all stages in one call)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 2 || nrhs > 7)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 2)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const quadriga_lib::layout layout = qd_mex_struct2layout(prhs[0], false, "layout");
    const auto rays = qd_mex_cell2rays(prhs[1], "rays");
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 3) ? nullptr : prhs[2], {}, "flags");
    const arma::uvec i_link = (nrhs < 4) ? arma::uvec() : qd_mex_get_index_Col<arma::uword>(prhs[3], "i_link");          // 1-based -> 0-based
    const arma::uvec i_tx_node = (nrhs < 5) ? arma::uvec() : qd_mex_get_index_Col<arma::uword>(prhs[4], "i_tx_node"); // 1-based -> 0-based
    const arma::vec times = (nrhs < 6) ? arma::vec() : qd_mex_get_Col<double>(prhs[5], false, "times");
    const double overlap = (nrhs < 7) ? 0.5 : qd_mex_get_scalar<double>(prhs[6], "overlap", 0.5);

    std::vector<quadriga_lib::channel<double>> channels;
    arma::umat chan_ind;
    arma::umat *p_chan_ind = (nlhs > 1) ? &chan_ind : nullptr;
    CALL_QD(channels = quadriga_lib::get_channels_from_rays(layout, rays, flags, i_link, i_tx_node, times, overlap, p_chan_ind));

    plhs[0] = qd_mex_channel2struct(channels);
    if (nlhs > 1)
        plhs[1] = qd_mex_layout_index_out(chan_ind);
}

