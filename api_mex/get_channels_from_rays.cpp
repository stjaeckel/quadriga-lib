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

- Stage 3 alone, from given rays, e.g. for edited link states or rays; [[get_channels_layout]] computes the channels
  from the layout in one call. Applies the antennas of the nodes, the motion along their tracks and the link gain to the
  rays of [[generate_rays]], and returns one channel per Tx node, Rx node and frequency
- Only the channel links of the given propagation links and of the pairs in `layout.pairing` (empty: all) are computed;
  the sectors of a site share the rays of their propagation link; `tx_node` selects one Tx node per terminal
- Tracks with several segments are joined by the cross-fade of [[crossfade_segments]], over a ramp centred on the
  first row of each new segment

## Usage:
```
[ channels, index ] = quadriga_lib.get_channels_from_rays( layout, rays, i_link, times, output, mobility, ...
    oxygen, use_absolute_delays, overlap, link_gain, tx_node );
```

## Inputs:
- **`layout`** — Layout struct with links from [[init_link_states]]; fields in [[layout_csv_read]]; raises an error if a
  member that determines the links changed since then
- **`rays`** — Rays of the links from [[generate_rays]], possibly edited, with the frequencies of the layout; cell array
  `[n_out, 1]` of `1xN` struct arrays, `N = 1` or `n_freq`
- **`i_link`** — The propagation links of `rays`, 1-based; `[]` = all links; default: `[]`; `[n_out]`
- **`times`** — Snapshot times in [s], finite, the same for all nodes; `[]` = one snapshot per row; default: `[]`;
  `[n_snap]`
- **`output`** — `'taps'` or `'rays'`, see [[gbsm_single_link_channel]]; default: `'taps'`
- **`mobility`** — `'phase'`, `'drift'` (needs rays with scatterers) or `'auto'` (phase for the TR methods, drift for
  `'quadriga'`); default: `'auto'`
- **`oxygen`** — Oxygen absorption of TR 38.901 clause 7.6.1; default: `false`
- **`use_absolute_delays`** — Include the LOS delay in all delays; default: `false`
- **`overlap`** — Length of the cross-fade ramp between consecutive segments as a part of the shorter one, in [0, 1],
  centred on the first row of the new segment; 0 = a switch at that row, see [[crossfade_segments]]; default: 0.5
- **`link_gain`** — false: the link gain is left out (0 dB), so the coefficients have no path loss, O2I loss and
  shadow fading; the K-factor ratio stays; default: true
- **`tx_node`** — Tx node of each Rx terminal, 1-based, e.g. from [[attach_terminals]]; `[]` = all Tx nodes; default:
  `[]`; `[n_rx_terminal]`

## Outputs:
- **`channels`** — Channels, struct array, fields in [[hdf5_read_channel]]; `[1, n_channel]`
- **`index`** — Tx node, Rx node and frequency index of each channel, 1-based; uint64; `[3, n_channel]`

## Notes:
- **Order and names**: Tx node fastest, then Rx node, then frequency; name `<tx>:<sector>_<rx>:<sector>`, without the
  sector where all Tx nodes (or all Rx nodes) have sector 0
- **Snapshots** of both ends from [[sample_track]] over `times`; a node with one snapshot is repeated to the count of
  the other; two tracks without `times` need equal row counts
- **Link gain** per snapshot, `G = -PL - L_O2I + 10 · log10(SF)` in dB: the path loss PL of [[path_loss]] with the
  random environment height `rnd_he` held at the start of the segment, the shadow fading SF and the K-factor ratio of
  [[lsp_generate]] from [[gbsm_draw]] of the `'lsf'` set at the snapshot, and the O2I loss of [[o2i_loss]] for building
  and car UTs with the model of the link state (the deviation of a building UT at the snapshot, that of a car UT at the
  first row of the terminal for its whole track, TR 38.901 eq. 7.4-4). A link whose ends do not move is evaluated once
- **Antennas**: [[gbsm_single_link_channel]] with the node antennas at the frequency (entry `i_freq` of the `1xN`
  struct array of the antenna in `layout.antenna`, or its one entry for all bands) and the Tx positions moved by the
  wrap image of the link. Nodes without an antenna and antennas that are not evaluated use the generic antenna; an
  antenna spaced in wavelengths or with a `grip` that is not evaluated raises an error
- **Frequencies**: rays with `n_freq` entries are used as entry `i_freq` (TR methods), rays with one entry at frequency
  `i_freq` (`'quadriga'`)
- **Segments**: the snapshots of a segment are those whose row (see [[sample_track]]) is in it; each segment also covers
  the snapshots of the preceding one, with its link gain, rays and K-factor ratio referred to its first row. The
  selected segments of a channel link must be consecutive (segments without snapshots are skipped), with increasing
  `times`
- **Relative delays**: in `'phase'` the paths of each segment relative to its own LOS, in `'drift'` relative to the LOS
  at the snapshot
- **Selected Tx nodes**: `tx_node` keeps only the channels between the Tx node of each terminal and all its Rx nodes,
  for the whole track (no handover), and combines with `i_link` and `layout.pairing`. A terminal without pairs in a
  non-empty `layout.pairing`, or without a given propagation link to the site of its Tx node, has no channel; a terminal
  with pairs, but none with that site, raises an error. For several Tx nodes per terminal, call the function once for
  each with the same rays
- The C++ output `index` is the second output

## See also:
- [[generate_rays]] (stage 2)
- [[get_channels_layout]] (all stages in one call)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 2 || nrhs > 11)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 2)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const quadriga_lib::layout layout = qd_mex_struct2layout(prhs[0], false, "layout");
    const auto rays = qd_mex_cell2rays(prhs[1], "rays");
    const arma::uvec i_link = (nrhs < 3) ? arma::uvec() : qd_mex_get_index_Col<arma::uword>(prhs[2], "i_link"); // 1-based -> 0-based
    const arma::vec times = (nrhs < 4) ? arma::vec() : qd_mex_get_Col<double>(prhs[3], false, "times");
    const std::string output = (nrhs < 5) ? std::string("taps") : qd_mex_get_string(prhs[4], "taps", "output");
    const std::string mobility = (nrhs < 6) ? std::string("auto") : qd_mex_get_string(prhs[5], "auto", "mobility");
    const bool oxygen = (nrhs < 7) ? false : qd_mex_get_scalar<bool>(prhs[6], "oxygen", false);
    const bool use_absolute_delays = (nrhs < 8) ? false : qd_mex_get_scalar<bool>(prhs[7], "use_absolute_delays", false);
    const double overlap = (nrhs < 9) ? 0.5 : qd_mex_get_scalar<double>(prhs[8], "overlap", 0.5);
    const bool link_gain = (nrhs < 10) ? true : qd_mex_get_scalar<bool>(prhs[9], "link_gain", true);
    const arma::uvec tx_node = (nrhs < 11) ? arma::uvec() : qd_mex_get_index_Col<arma::uword>(prhs[10], "tx_node"); // 1-based -> 0-based

    std::vector<quadriga_lib::channel<double>> channels;
    arma::umat index;
    arma::umat *p_index = (nlhs > 1) ? &index : nullptr;
    CALL_QD(channels = quadriga_lib::get_channels_from_rays(layout, rays, i_link, times, output, p_index, mobility, oxygen, use_absolute_delays, overlap, link_gain,
                                                            tx_node));

    plhs[0] = qd_mex_channel2struct(channels);
    if (nlhs > 1)
        plhs[1] = qd_mex_layout_index_out(index);
}
