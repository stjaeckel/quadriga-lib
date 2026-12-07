// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_channel.hpp"

#include <any>
#include <stdexcept>
#include <string>
#include <utility>

/*!SECTION
Channel data and processing
SECTION!*/

/*!MD
# channel_reverse
Reverse the direction of a channel, with Tx and Rx swapped

- For reciprocal channels, e.g. the uplink of a TDD system from its downlink with the same paths; for FDD, the uplink
  frequency is generated separately and then reversed
- The coefficients and delays of each path are transposed without conjugation, so the Doppler shift is the same in
  both directions. Antenna patterns are not part of the channel: the Tx array of the reversed channel is the Rx array
  of the given one
- Applying the function twice gives the original channel

## Declaration:
```
void quadriga_lib::channel_reverse(channel<dtype> &chan);
```

## Input:
- **`chan`** — Channel, valid (see [[channel]]), reversed in place

## Notes:
- **Swapped**: `tx_pos` and `rx_pos`, `tx_orientation` and `rx_orientation`, `fbs_pos` and `lbs_pos`; the
  departure and arrival columns of `path_angles`, to {AOA, EOA, AOD, EOD}; the cross-polarisation entries of
  `polmat` (the transpose of each Jones matrix); `coeff` and `delay` become `[n_tx, n_rx, n_path]`, delays
  `[1, 1, n_path]` stay
- **Reversed**: the interaction points of each path in `interact_coord`; `n_interact` stays
- **Unchanged**: `path_gain`, `path_length`, `center_freq`, `initial_position`
- **`name`**: a name with exactly one `_` is read as `<tx>_<rx>`, as [[get_channels_layout]] names its channels,
  and its parts swap; other names stay
- **`par_data`**: the entries with one value per end, `[Tx, Rx]`, swap their values (`b_med`, `b_eff`, `limit`,
  `ratio` of [[gbsm_single_link_channel]]), and the entries `fbs_pos` and `lbs_pos` swap; other entries stay

## See also:
- [[get_channels_tr38901]], [[get_channels_ieee_indoor]], [[get_channels_cdl]] and [[get_channels_tdl]] (`uplink` or
  the flag `"uplink"` reverses the generated channels)
- [[qrt_file_read]] (the flag `"uplink"` reverses the paths while reading)
MD!*/

template <typename dtype>
void quadriga_lib::channel_reverse(channel<dtype> &chan)
{
    const std::string error_message = chan.is_valid();
    if (!error_message.empty())
        throw std::invalid_argument("Input 'chan' is not valid: " + error_message);

    const size_t u = chan.name.find('_');
    if (u != std::string::npos && chan.name.find('_', u + 1) == std::string::npos)
        chan.name = chan.name.substr(u + 1) + "_" + chan.name.substr(0, u);

    std::swap(chan.tx_pos, chan.rx_pos);
    std::swap(chan.tx_orientation, chan.rx_orientation);
    std::swap(chan.fbs_pos, chan.lbs_pos);

    // Plain transpose per path, also of the complex coefficients, into new cubes: the wrappers may pass cubes that
    // use the caller's memory, which must not change
    auto transpose_paths = [](auto &cubes)
    {
        std::decay_t<decltype(cubes)> out;
        out.reserve(cubes.size());
        for (const auto &x : cubes)
        {
            out.emplace_back(x.n_cols, x.n_rows, x.n_slices, arma::fill::none);
            if (x.n_elem != 0) // e.g. no Rx ports: an empty slice has no data to transpose
                for (arma::uword p = 0; p < x.n_slices; ++p)
                    out.back().slice(p) = x.slice(p).st();
        }
        cubes = std::move(out);
    };
    transpose_paths(chan.coeff), transpose_paths(chan.delay);

    for (auto &a : chan.path_angles) // {AOD, EOD, AOA, EOA}; the sizes are checked by is_valid
        a.swap_cols(0, 2), a.swap_cols(1, 3);

    for (auto &m : chan.polmat) // Rows (V rx, V tx), (H rx, V tx), (V rx, H tx), (H rx, H tx), Re and Im each
        m.swap_rows(2, 4), m.swap_rows(3, 5);

    for (size_t s = 0; s < chan.interact_coord.size(); ++s)
    {
        arma::Mat<dtype> &C = chan.interact_coord[s];
        arma::uword i0 = 0;
        for (const unsigned m : chan.n_interact[s])
        {
            for (arma::uword j = 0; j < m / 2; ++j)
                C.swap_cols(i0 + j, i0 + m - 1 - j);
            i0 += m;
        }
    }

    // Entries of par_data with one value per end; gbsm_single_link_channel writes them as arma::vec
    size_t i_fbs = chan.par_names.size(), i_lbs = i_fbs;
    for (size_t i = 0; i < chan.par_names.size(); ++i)
    {
        const std::string &n = chan.par_names[i];
        if (n == "b_med" || n == "b_eff" || n == "limit" || n == "ratio")
        {
            if (auto *v = std::any_cast<arma::vec>(&chan.par_data[i]); v != nullptr && v->n_elem == 2)
                v->swap_rows(0, 1);
        }
        else if (n == "fbs_pos")
            i_fbs = i;
        else if (n == "lbs_pos")
            i_lbs = i;
    }
    if (i_fbs < chan.par_data.size() && i_lbs < chan.par_data.size())
        std::swap(chan.par_data[i_fbs], chan.par_data[i_lbs]);
}

template void quadriga_lib::channel_reverse(channel<float> &chan);
template void quadriga_lib::channel_reverse(channel<double> &chan);
