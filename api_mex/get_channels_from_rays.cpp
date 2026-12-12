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
Channel coefficients of a layout from given rays (stage 3 of the channel pipeline)

- The channels of a layout are computed in three stages: [[init_link_states]] draws the state of each propagation link
  (LOS, indoor state, seeds), [[generate_rays]] draws its rays, and this function turns the rays into channel
  coefficients with the antennas and the motion of the nodes and the link gain; one channel per Tx node, Rx node and
  frequency
- [[get_channels_layout]] runs all three stages in one call. Use the stages one by one to inspect or edit rays, to
  generate rays in batches, or to compute several Tx-node selections from the same rays. Blockage screens of the
  layout (`layout.screens`, see [[layout]]) act on each ray in stage 3
- Only the channel links of the given propagation links and of the pairs in `layout.pairing` (empty: all) are computed;
  the sectors of a site share the rays of their propagation link; `i_tx_node` selects one Tx node per terminal or,
  with `'all'`, only marks it in `chan_ind`
- Tracks with several segments are joined by the cross-fade of [[crossfade_segments]], over a ramp centered on the
  first row of each new segment

## Usage:
```
[ channels, chan_ind ] = quadriga_lib.get_channels_from_rays( layout, rays, flags, i_link, i_tx_node, ...
    times, overlap );
```

## Inputs:
- **`layout`** — Layout with links from [[init_link_states]], see [[layout]]; raises an error if a field that determines
  the links changed since then
- **`rays`** — Rays of the links from [[generate_rays]], possibly edited, with the frequencies of the layout; cell array
  `[n_out, 1]` of `1xN` struct arrays, `N = 1` or `n_freq`
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'rays'`: one path per ray; without it, the rays summed per tap, see [[gbsm_channel]]
  - `'phase'`: path model with plane waves ([[ssf_models]]), delays and angles fixed over a segment; the default for the
    TR methods
  - `'drift'`: path model with spherical waves ([[ssf_models]]), delays and angles follow the node, needs rays with
    scatterers; the default for `'quadriga'`; not together with `'phase'`
  - `'oxygen'`: oxygen absorption of each path over its length, TR 38.901 clause 7.6.1 (see [[ssf_models]])
  - `'absolute'`: include the LOS delay in all delays
  - `'nolinkgain'`: the link gain is left out of the coefficients (0 dB), so they have no path loss, O2I loss and
    shadow fading; the K-factor ratio stays
  - `'all'`: with `i_tx_node`, the channels to all Tx nodes of the pairs, see Notes
- **`i_link`** — Propagation links (each one site, one terminal and one segment) in `layout.links` that `rays`
  belongs to, as passed to [[generate_rays]], 1-based: `rays{k}` is link `i_link(k)`; `[]` = `rays` holds all
  links; default: `[]`; `[n_out]`
- **`i_tx_node`** — Tx node of each Rx terminal, 1-based, e.g. from [[attach_terminals]]; `[]` = all Tx nodes; default:
  `[]`; `[n_rx_terminal]`
- **`times`** — Times in [s] at which all nodes are sampled along their tracks, see [[sample_track]]; one time grid for
  all nodes; `[]` = each row of a node's positions is one snapshot; default: `[]`; `[n_snap]`
- **`overlap`** — Length of the cross-fade ramp between consecutive segments as a part of the shorter one, in [0, 1],
  centered on the first row of the new segment; 0 = a switch at that row, see [[crossfade_segments]]; default: 0.5

## Outputs:
- **`channels`** — Channels, a struct array (see [[channel]]), each one made by [[gbsm_channel]], which describes the
  taps or paths it holds; `[1, n_channel]`
- **`chan_ind`** — Indices of each channel, 1-based; uint64; `[5, n_channel]`:
  - row 1: Tx node, the entry of `layout.tx`
  - row 2: Rx node, the entry of `layout.rx`
  - row 3: frequency, the entry of `layout.center_freq`
  - row 4: propagation link of the first segment that holds a snapshot, the entry of `layout.links`
  - row 5: serving Tx node of the terminal of the Rx node, from `i_tx_node`; the number of Tx nodes + 1 without it

## Notes:
- **Order and names**: Tx node fastest, then Rx node, then frequency; name `<tx>:<sector>_<rx>:<sector>`, without the
  sector where all Tx nodes (or all Rx nodes) have sector 0
- **Link row** of `chan_ind`: a terminal on a track has one propagation link per segment; row 4 names the first one
  with a snapshot, the others of its site and terminal are in `layout.links`
- **Snapshots** of both ends from [[sample_track]] over `times`; a node with one snapshot is repeated to the count of
  the other; two tracks without `times` need equal row counts
- **Link gain** $G$ of [[lsf_models]] per snapshot: the path loss PL of [[path_loss]] with the random environment height
  `rnd_he` held at the start of the segment, the shadow fading SF and the K-factor ratio of [[lsp_generate]] from
  [[gbsm_draw]] of the `'lsf'` set at the snapshot, and the O2I loss of [[o2i_loss]] for building and car UTs with the
  model of the link state (the deviation of a building UT at the snapshot, that of a car UT at the first row of the
  terminal for its whole track, TR 38.901 eq. (7.4-4)). A link whose ends do not move is evaluated once
- **Antennas**: [[gbsm_channel]] with the node antennas at the frequency (entry `i_freq` of the `1xN` struct array of
  the antenna in `layout.antenna`, or its one entry for all bands) and the Tx positions moved by the wrap image of the
  link. Nodes without an antenna use the generic antenna, as do antennas that are not evaluated, except the antennas
  listed under **Evaluation** in [[eval_antennas]]. Rays with `vis_region` apply the visibility regions at the Tx array
  of each node in its own orientation, so the sectors of a site share the regions of their link; rays with `nf_scale` the
  near field ([[ssf_models]])
- **Screens** (`layout.screens`, see [[layout]]): each path loses the loss of [[screen_loss]] at its snapshot, with the
  screens at the snapshot time, also in the cross-fade ramps
- **Blockers** (flags `'blockage'` and `'selfblock'` of [[init_link_states]]): the loss of [[blocker_loss]] attenuates each
  path at its snapshot, also in the cross-fade ramps
- **Frequencies**: rays with `n_freq` entries are used as entry `i_freq` (TR methods), rays with one entry at frequency
  `i_freq` (`'quadriga'`)
- **Segments**: the snapshots of a segment are those whose row (see [[sample_track]]) is in it; each segment is also
  evaluated over the cross-fade ramps into its neighbors, with its own rays, link gain and K-factor ratio, referred to
  its first row. The selected segments of a channel link must be consecutive (segments without snapshots are skipped),
  with increasing `times`
- **Segment length**: the ray data of a segment are valid only up to the validity limit of the path model
  ([[ssf_models]]: about 0.1 to 1 m with `'phase'`, 1.5 to 12 m with `'drift'`). The layout functions start a new
  segment only where the `scenario` value or the indoor state changes ([[init_link_states]]) and do not check the limit,
  so long tracks must be split into segments by the user. The channels do not hold the output `par` of [[gbsm_channel]]
  with `limit`, `ratio` and `ratio_total`; to check a segment, call [[gbsm_channel]] with its rays
- **Relative delays**: in `'phase'` the paths of each segment relative to its own LOS, in `'drift'` relative to the LOS
  at the snapshot
- **Selected Tx nodes**: `i_tx_node` keeps only the channels between the Tx node of each terminal and all its Rx nodes,
  for the whole track (no handover), and combines with `i_link` and `layout.pairing`. A terminal without pairs in a
  non-empty `layout.pairing`, or without a given propagation link to the site of its Tx node, has no channel; a terminal
  with pairs, but none with that site, raises an error. For several Tx nodes per terminal, call the function once for
  each with the same rays
  - with `'all'`, the channels to all Tx nodes of the pairs are kept, with the same checks of `i_tx_node`, which then
    only fills row 5 of `chan_ind`; a terminal without a given propagation link to the site of its Tx node keeps its
    other channels, so row 5 can name a Tx node without a channel
- The C++ output `chan_ind` is the second output

## See also:
- [[generate_rays]] (stage 2)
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

