// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex_types.hpp"

/*!SECTION
Channel data and processing
SECTION!*/

/*!MD
# CHANNEL_REVERSE
Reverse the direction of a channel, with Tx and Rx swapped

- For reciprocal channels, e.g. the uplink of a TDD system from its downlink with the same paths; for FDD, the uplink
  frequency is generated separately and then reversed
- The coefficients and delays of each path are transposed without conjugation, so the Doppler shift is the same in
  both directions. Antenna patterns are not part of the channel: the Tx array of the reversed channel is the Rx array
  of the given one
- Applying the function twice gives the original channel

## Usage:
```
chan_out = quadriga_lib.channel_reverse( chan );
```

## Input:
- **`chan`** — Channels, valid, struct array, fields in [[hdf5_read_channel]]

## Output:
- **`chan_out`** — The reversed channels, struct array of the size of `chan`

## Notes:
- **Swapped**: `tx_pos` and `rx_pos`, `tx_orientation` and `rx_orientation`, `fbs_pos` and `lbs_pos`; the
  departure and arrival columns of `path_angles`, to {AOA, EOA, AOD, EOD}; the cross-polarisation entries of
  `polmat` (the transpose of each Jones matrix); `coeff` and `delay` become `[n_tx, n_rx, n_path, n_snap]`, delays
  `[1, 1, n_path, n_snap]` stay
- **Reversed**: the interaction points of each path in `interact_coord`; `n_interact` stays
- **Unchanged**: `path_gain`, `path_length`, `center_freq`, `initial_position`
- **`name`**: a name with exactly one `_` is read as `<tx>_<rx>`, as [[get_channels_layout]] names its channels,
  and its parts swap; other names stay
- The unstructured data `par` of [[hdf5_read_channel]] is not part of the struct and is not swapped

## See also:
- [[get_channels_tr38901]], [[get_channels_ieee_indoor]], [[get_channels_cdl]] and [[get_channels_tdl]] (`uplink` reverses the generated channels)
- [[qrt_file_read]] (`uplink` reverses the paths while reading)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs != 1)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 1)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    std::vector<quadriga_lib::channel<double>> chan = qd_mex_struct2channel(prhs[0], false, false, "chan"); // C++ validates
    for (size_t k = 0; k < chan.size(); ++k)
        try
        {
            quadriga_lib::channel_reverse(chan[k]);
        }
        catch (const std::exception &e) // Entry of a struct array that is not valid (0-based here, 1-based in the message)
        {
            qd_mex_cpp_error((chan.size() == 1 ? std::string() : "Entry " + std::to_string(k) + ": ") + e.what());
        }

    plhs[0] = qd_mex_channel2struct(chan);
    mxSetDimensions(plhs[0], mxGetDimensions(prhs[0]), mxGetNumberOfDimensions(prhs[0])); // e.g. a column of structs
}
