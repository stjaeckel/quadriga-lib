// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_channel.hpp"
#include "qd_helpers_channel.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

/*!SECTION
Channel data and processing
SECTION!*/

/*!MD
# crossfade_segments
Join the channels of consecutive segments of one link by a cross-fade

- Joins the "rays" channels of the segments of one link, e.g. of a track whose scenario or indoor state changes, into
  one channel; consecutive segments share the snapshots of a ramp, over which the clusters of the old segment are
  exchanged for those of the new one
- [[get_channels_from_rays]] joins the segments of tracks with this function, the ramp centred on the row of the change

## Declaration:
```
channel<double> quadriga_lib::crossfade_segments(
    const std::vector<channel<double>> &segments,
    const flag_list &flags = {},
    const arma::uvec &n_overlap = {});
```

## Inputs:
- **`segments`** — Channels of one link in track order, valid, with coefficients and path gains (`"rays"`), the same
  number of paths in every snapshot, equal `n_rx`, `n_tx` and `center_freq` (at most one value); `[n_segment]`
- **`flags`** *(optional)* — Options ([usage notes](cpp_api.html#sec-general-usage-notes)); default: none
  - `"rays"`: the weighted paths, one per path of the segments; without it, the paths summed per tap index (Notes)
- **`n_overlap`** *(optional)* — Number of snapshots at the start of each segment that are also the last snapshots of
  the preceding segment (computed at the same positions); they form the ramp. The first entry is 0, at most the
  snapshots of the preceding segment after its own shared ones; omitted: the snapshots whose Tx and Rx positions match
  (within 1 µm), an error where the positions repeat (e.g. ends that do not move); `[n_segment]`

## Returns:
- The joined channel, see [[channel]]

## Notes:
- **Snapshots**: segment $k$ starts with the `n_overlap[k]` snapshots of the ramp, which are also the last ones of
  segment $k - 1$; the output has $\sum_k (n_{\mathrm{snap},k} - n_{\mathrm{overlap},k})$ snapshots. Outside the
  ramps the snapshots are those of one segment
- **Paths**: `par_data` entries of [[gbsm_single_link_channel]]: `path_type` gives the LOS and GR paths (without it, tap
  index 0 of `tap` and a tap index 3 held by one path, without index 4 or 5, as [[ssf_rays]] numbers them), `cluster`
  the clusters, whose paths fade together (without it: the taps, without `tap`: each path)
- **Level**: at ramp snapshot $i$ of $n_r$, with $P_a$, $P_b$ the summed path gains of the old and new segment,
  $$G_i = P_{a,i}^{1 - w_i} P_{b,i}^{w_i}, \quad w_i = \frac{1}{2} \left( 1 + \sin\left( \left( \frac{i}{n_r + 1} - \frac{1}{2} \right) \pi \right) \right)$$
- **Exchange**: both cluster sets are scaled to $G$; the clusters of the old segment fade out and those of the new one
  in, one after another, each over a quarter of the exchange, in an order that keeps the delay and angular spreads close
  to those of the superposition of both sets (a segment with more than 32 clusters keeps its cluster order). The
  exchange takes the part of the ramp in which $G$ is within 10 dB of the weaker segment, so that no cluster exceeds its
  own power by more than 10 dB
- **LOS and GR**: one path each, with the data of the new segment (of the old one where the new one has no power),
  scaled to $G_i \left( (1 - q_i) g_a / P_a + q_i g_b / P_b \right)$, $g$ the path gain of the path and $q_i$ the
  exchanged share
- **A segment without power** at a ramp snapshot: all paths of the transition fade with $1 - w$ (old) and $w$ (new)
  in power
- **Taps** (without `"rays"`): the weighted paths summed per tap index, one set of tap slots for all snapshots (LOS, GR,
  NLOS); a new tap takes the slot of an old tap that has faded out before it enters. Slots without power hold zero
  coefficients and the smallest delay of the snapshot. The delay of a tap is the mean of its paths' delays weighted by
  their path gains
- **Other data**: delays as given (one reference for all segments); positions and orientations of the old segment;
  `name` and `center_freq` of segment 0; with `"rays"`, the channel keeps `path_length`, `polmat`, `path_angles`,
  `fbs_pos` and `lbs_pos` where all segments have them; `par_data`, `n_interact` and `interact_coord` are not carried

## See also:
- [[get_channels_from_rays]] (joins the segments of tracks with this function)
- [[gbsm_single_link_channel]] (channels of one segment)
MD!*/

using qd_ch = quadriga_lib::channel<double>;

quadriga_lib::channel<double> quadriga_lib::crossfade_segments(const std::vector<channel<double>> &segments, const flag_list &flags, const arma::uvec &n_overlap_in)
{
    const arma::uword n_seg = (arma::uword)segments.size();
    if (n_seg == 0)
        throw std::invalid_argument("Input 'segments' must not be empty.");
    arma::uvec n_overlap = n_overlap_in;
    if (n_overlap.is_empty()) // inferred: the last snapshots of k - 1 at the positions of the first ones of k
    {
        n_overlap.zeros(n_seg);
        for (arma::uword k = 1; k < n_seg; ++k)
        {
            const qd_ch &A = segments[k - 1], &B = segments[k];
            if (A.n_snap() < n_overlap[k - 1])
                break; // the checks below report it
            const arma::uword n_max = std::min(A.n_snap() - n_overlap[k - 1], B.n_snap());
            auto same = [&](arma::uword n)
            {
                for (arma::uword i = 0; i < n; ++i)
                {
                    const arma::uword ia = A.n_snap() - n + i;
                    if (arma::norm(qd_xf_col(A.tx_pos, ia) - qd_xf_col(B.tx_pos, i)) > 1e-6 || arma::norm(qd_xf_col(A.rx_pos, ia) - qd_xf_col(B.rx_pos, i)) > 1e-6)
                        return false;
                }
                return true;
            };
            arma::uword n_found = 0, n_match = 0;
            for (arma::uword n = n_max; n > 0; --n)
                if (same(n))
                    n_found = n_found == 0 ? n : n_found, ++n_match;
            if (n_match > 1)
                throw std::invalid_argument("Entry " + std::to_string(k) + ": the positions of 'segments' do not tell the shared snapshots (they repeat); give 'n_overlap'.");
            n_overlap[k] = n_found;
        }
    }
    if (n_overlap.n_elem != n_seg)
        throw std::invalid_argument("Input 'n_overlap' must have one entry per segment.");
    if (n_overlap[0] != 0)
        throw std::invalid_argument("The first entry of 'n_overlap' must be 0.");
    flags.check({"rays"});
    for (arma::uword k = 0; k < n_seg; ++k)
    {
        const qd_ch &c = segments[k];
        const std::string msg = c.is_valid();
        if (!msg.empty())
            throw std::invalid_argument("Entry " + std::to_string(k) + ": 'segments' is not valid: " + msg);
        if (c.n_snap() == 0 || c.coeff.empty())
            throw std::invalid_argument("Entry " + std::to_string(k) + ": 'segments' must have snapshots with channel coefficients.");
        if (c.path_gain.empty())
            throw std::invalid_argument("Entry " + std::to_string(k) + ": 'segments' must have path gains (computed with the flag \"rays\").");
        const qd_ch &c0 = segments[0];
        if (c.n_rx() != c0.n_rx() || c.n_tx() != c0.n_tx())
            throw std::invalid_argument("All entries of 'segments' must have the same number of Rx and Tx ports.");
        if (c.center_freq.n_elem > 1 || c.center_freq.n_elem != c0.center_freq.n_elem || (c.center_freq.n_elem == 1 && c.center_freq[0] != c0.center_freq[0]))
            throw std::invalid_argument("All entries of 'segments' must have the same 'center_freq' with at most one value.");
        if (k > 0 && n_overlap[k] > segments[k - 1].n_snap() - n_overlap[k - 1])
            throw std::invalid_argument("Entry " + std::to_string(k) + ": 'n_overlap' must be at most the snapshots of the preceding segment after its own shared ones (" + std::to_string(segments[k - 1].n_snap() - n_overlap[k - 1]) + ").");
        if (n_overlap[k] > c.n_snap())
            throw std::invalid_argument("Entry " + std::to_string(k) + ": 'n_overlap' must be at most the snapshots of its own segment.");
    }
    std::vector<const qd_ch *> p(n_seg);
    arma::uvec trail0(n_seg, arma::fill::zeros);
    for (arma::uword k = 0; k < n_seg; ++k)
        p[k] = &segments[k], trail0[k] = segments[k].n_snap() - (k + 1 < n_seg ? n_overlap[k + 1] : 0);
    return qd_crossfade(p, p, nullptr, trail0, trail0, n_overlap, !flags.has("rays"));
}
