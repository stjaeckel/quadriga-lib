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
# SET_ANTENNA
Set the antenna of layout nodes from the arguments of generate_antenna, a QDANT file, or by index

- Sets the antenna of Tx nodes or Rx nodes from the arguments of [[generate_antenna]] or from an entry of a QDANT file,
  or, with a numeric second input, to antennas that the layout already has, by their index; [[set_antenna_array]] sets
  an array, e.g. a measured pattern read with [[qdant_read]]
- Without `center_freq`, the antenna applies to all bands; with `center_freq`, it is the antenna of that band
- Stores an antenna description, which [[layout_csv_write]] writes as antenna columns (a QDANT file as a reference,
  without a copy)

## Usage:
```
layout_out = quadriga_lib.set_antenna( layout_in, type, args, rx, i_node, center_freq, evaluate );
layout_out = quadriga_lib.set_antenna( layout_in, i_antenna, rx, i_node, center_freq );
```

## Inputs:
- **`layout_in`** — Layout struct, fields in [[layout_csv_read]]; its antenna lists must fit its nodes and frequencies
- **`type`** — Antenna type of [[generate_antenna]], e.g. `'3GPP'`, `'dipole'`; a QDANT file, i.e. a name ending in
  `.qdant` (any case), absolute or relative to the current folder; or `'none'` (no antenna, for all bands, without
  `args`)
- **`args`** — Struct with the arguments of [[generate_antenna]] as fields, with the meaning given there: `res`,
  `center_freq`, `element`, `panel`, `spacing`, `pol`, `ports`, `steer`, `device_size`, `locations`, `grip` as
  numbers, vectors or matrices in the shapes given there (`steer`: one matrix for all panels), `apply_weights` as
  0 or 1; a field that the type does not use raises an error; `pattern` is not available (an array built with it is set
  with [[set_antenna_array]]); the field `center_freq` is the same as the argument; e.g.
  `struct( 'panel', [4 4 1 2], 'pol', 3 )`. For a QDANT file only `id`, the 1-based entry of the file (default 1).
  Default: `[]` (none)
- **`i_antenna`** — Antenna entries of the layout, 1-based as `i_antenna` of the nodes, 0 = generic antenna; one value
  for all chosen nodes or one per node in the order of `i_node`; `[]` = 0
- **`rx`** — `false`: set the antenna of Tx nodes (`layout_in.tx`); `true`: of Rx nodes (`layout_in.rx`); default:
  `false`
- **`i_node`** — Indices of the Tx nodes or Rx nodes chosen by `rx`, 1-based; `[]` = all of them; default: `[]`
- **`center_freq`** — Band in [Hz], positive; NaN = one antenna for all bands; with `i_antenna`, a band of the layout,
  which the nodes take from the given entries; default: NaN
- **`evaluate`** — `true`: generate all antennas of the layout that are not evaluated yet; `false`: none, the nodes of
  new antennas use the generic antenna until [[eval_antennas]] is called, except `ula` and `3GPP` arrays and antennas
  with a `grip`, which the channel functions and [[attach_terminals]] reject; default: `true`

## Outputs:
- **`layout_out`** — The layout with the new antenna lists and `i_antenna`

## Example:
```
layout = quadriga_lib.layout_csv_read( 'tx.csv', 'rx.csv' );
layout = quadriga_lib.set_antenna( layout, '3GPP', struct( 'panel', [4 4 1 2], 'pol', 3 ), false, [], 3.5e9 );
layout = quadriga_lib.set_antenna( layout, 'measured/handset.qdant', struct( 'id', 2 ), true );
layout = quadriga_lib.set_antenna( layout, 2, true, [ 1, 2 ] );
```

## Notes:
- **Bands**: with `center_freq`, only that band of the antenna of the nodes is set. A frequency that is not in
  `layout_in.center_freq` is added; the other bands of the nodes keep their antenna, and nodes that shared the old entry
  keep it. Until all bands of a node are set, the layout is not valid, and the functions that check it name the node
- **Bands set one by one**: such a node keeps one line per band, also when the lines are equal, so a band added later is
  reported as not set for it. In a layout with one band, the line of a node set for that band also covers bands added
  later
- **Antenna lists**: after the call, equal descriptions share one entry, entries are numbered in order of first use (Tx
  nodes first), and entries that no node uses are removed, so `i_antenna` of other nodes can change
- **Deferred evaluation**: an array spaced in wavelengths (`ula`, `3GPP` with several element positions) or an antenna
  with a `grip` in a layout without frequencies is generated only when a frequency is set; until then, the channel
  functions and [[attach_terminals]] reject its nodes. An antenna with a `grip` has one array per band, also when its
  elements are co-located
- **QDANT file**: stored as a normalised absolute path; [[layout_csv_write]] writes it relative to the CSV file. The
  array is used as stored, not rescaled to the frequency of a band. A missing or unreadable file raises an error;
  without evaluation, an entry that the file does not have raises an error when the antennas are evaluated
- **Index form**: with `center_freq`, that band of the antenna of each node becomes the band of its entry, copied as in
  the other forms; the generic antenna (0) applies to all bands only. A node listed twice in `i_node` with different
  entries raises an error
- The C++ in/out argument `layout` is split into `layout_in` / `layout_out`, so that the input stays unchanged
- **Grips** (TR 38.901 clause 7.6.14.2): the library does not draw them. The recipe below gives 90 % of the UTs a grip
  with the probabilities of Table 7.6.14.2-1 (one hand 58 %, dual hand 29 %, head and one hand 13 %) and sets the tilt
  (β) and bank (γ) of Table 7.8-6C for each grip (note 3 of that table cites Table 7.5.14-1 instead); the headings
  stay uniformly distributed. It applies to point drops with one node per terminal. Run it before [[attach_terminals]]
  with rule `rsrp` and before the channel stage

```
layout = quadriga_lib.generate_layout( '38.901_UMi', 10, 7e9, [], [], [], [], [], [], [], true, 1 );
n = numel( layout.rx.name );                                   % one row per UT
rng( 1 );
a = rand( n, 1 ); b = rand( n, 1 );
grip = 1 + ( b >= 0.58 ) + ( b >= 0.87 );                     % one hand, dual hand, head and one hand
grip( a >= 0.9 ) = 0;                                          % 10 % without a grip
for g = 0 : 3
    idx = find( grip == g );
    if ~isempty( idx )                                         % [] selects all nodes
        layout = quadriga_lib.set_antenna( layout, '3GPP-UT', struct( 'locations', [1 7 3 5], 'grip', g ), true, idx );
    end
end
bank = [0 0 45 0]; tilt = [45 45 0 90];
layout.rx.orientation(1, :) = deg2rad( bank( grip + 1 ) );
layout.rx.orientation(2, :) = deg2rad( tilt( grip + 1 ) );
```

## See also:
- [[generate_antenna]] (the meaning of the arguments)
- [[qdant_read]] (reads the entries of a QDANT file)
- [[eval_antennas]] (generates the antennas)
- [[layout_csv_write]] (writes the descriptions and exports the arrays)
- [[set_antenna_array]] (sets an array)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 2 || nrhs > 7)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 1)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    quadriga_lib::layout layout = qd_mex_struct2layout(prhs[0], true, "layout_in");

    // Index form: numeric second input
    if (mxIsNumeric(prhs[1]) || mxIsLogical(prhs[1]))
    {
        if (nrhs > 5)
            mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
        const arma::uvec i_antenna = qd_mex_get_Col<arma::uword>(prhs[1], true, "i_antenna"); // 1-based, 0 = generic antenna; no shift intended
        const bool rx = (nrhs < 3) ? false : qd_mex_get_scalar<bool>(prhs[2], "rx", false);
        const arma::uvec i_node = (nrhs < 4) ? arma::uvec() : qd_mex_get_index_Col<arma::uword>(prhs[3], "i_node"); // 1-based -> 0-based
        const double center_freq = (nrhs < 5) ? NAN : qd_mex_get_scalar<double>(prhs[4], "center_freq", NAN);
        CALL_QD(quadriga_lib::set_antenna(layout, quadriga_lib::uint_list(i_antenna), rx, i_node, center_freq));
        plhs[0] = qd_mex_layout2struct(layout);
        return;
    }

    const std::string type = qd_mex_get_string(prhs[1], "", "type");
    const auto args = (nrhs < 3) ? std::unordered_map<std::string, arma::mat>() : qd_mex_layout_args(prhs[2], "args");
    const bool rx = (nrhs < 4) ? false : qd_mex_get_scalar<bool>(prhs[3], "rx", false);
    const arma::uvec i_node = (nrhs < 5) ? arma::uvec() : qd_mex_get_index_Col<arma::uword>(prhs[4], "i_node"); // 1-based -> 0-based
    const double center_freq = (nrhs < 6) ? NAN : qd_mex_get_scalar<double>(prhs[5], "center_freq", NAN);
    const bool evaluate = (nrhs < 7) ? true : qd_mex_get_scalar<bool>(prhs[6], "evaluate", true);

    CALL_QD(quadriga_lib::set_antenna(layout, type, args, rx, i_node, center_freq, evaluate));

    plhs[0] = qd_mex_layout2struct(layout);
}
