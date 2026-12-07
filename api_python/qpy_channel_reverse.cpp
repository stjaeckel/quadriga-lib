// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python_types.hpp"

/*!SECTION
Channel data and processing
SECTION!*/

/*!MD
# channel.reverse
Reverse the direction of a channel, with Tx and Rx swapped

- For reciprocal channels, e.g. the uplink of a TDD system from its downlink with the same paths; for FDD, the uplink
  frequency is generated separately and then reversed
- The coefficients and delays of each path are transposed without conjugation, so the Doppler shift is the same in
  both directions. Antenna patterns are not part of the channel: the Tx array of the reversed channel is the Rx array
  of the given one
- Applying the function twice gives the original channel

## Usage:
```
chan_out = quadriga_lib.channel.reverse( chan, *, stack, strict )
```

## Inputs:
- **`chan`** — Channel dict or list of channel dicts, valid, keys in [[channel]]
- **`stack`** — Snapshot layout of the output as in [[channel]]; default: `False`
- **`strict`** — `True` / `False`: reject / ignore unknown keys of `chan`; `None`: the key `strict` of each dict
  decides (missing: reject); default: `None`

## Outputs:
- **`chan_out`** — The reversed channels, a dict for a dict, a list for a list

## Notes:
- **Swapped**: `tx_pos` and `rx_pos`, `tx_orientation` and `rx_orientation`, `fbs_pos` and `lbs_pos`; the
  departure and arrival columns of `path_angles`, to {AOA, EOA, AOD, EOD}; the cross-polarisation entries of
  `polmat` (the transpose of each Jones matrix); `coeff` and `delay` become `(n_tx, n_rx, n_path)`, delays
  `(1, 1, n_path)` stay
- **Reversed**: the interaction points of each path in `interact_coord`; `n_interact` stays
- **Unchanged**: `path_gain`, `path_length`, `center_freq`, `initial_position`
- **`name`**: a name with exactly one `_` is read as `<tx>_<rx>`, as [[get_channels_layout]] names its channels,
  and its parts swap; other names stay
- The unstructured data `par` of [[hdf5_read_channel]] is not part of the dict and is not swapped

## See also:
- [[channel.tr38901]], [[channel.ieee_indoor]], [[channel.cdl]] and [[channel.tdl]] (`uplink` or the flag `"uplink"`
  reverses the generated channels)
- [[qrt_file_read]] (the flag `"uplink"` reverses the paths while reading)
MD!*/
py::object channel_reverse(const py::handle &chan, py::handle stack, const py::handle &strict)
{
    const bool stack_b = qd_python_flag(stack, false, "stack");
    auto chan_v = qd_python_list2channel(chan, "chan", strict); // The library validates the channels
    for (size_t k = 0; k < chan_v.size(); ++k)
        try
        {
            quadriga_lib::channel_reverse(chan_v[k]);
        }
        catch (const std::invalid_argument &e) // Which entry of a list is not valid
        {
            if (py::isinstance<py::dict>(chan))
                throw;
            throw std::invalid_argument("Entry " + std::to_string(k) + ": " + e.what());
        }
    if (py::isinstance<py::dict>(chan))
        return qd_python_channel2dict(chan_v[0], arma::uvec(), false, stack_b);
    return qd_python_channel2list(chan_v, false, stack_b);
}
