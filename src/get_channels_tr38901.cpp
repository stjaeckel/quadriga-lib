// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_layout.hpp"
#include "qd_helpers_channel.hpp"
#include "qd_helpers_arrayant.hpp"
#include "qd_helpers_layout.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

/*!SECTION
Channel generators
SECTION!*/

/*!MD
# get_channels_tr38901
Generate the channels of a TR 38.901 scenario in one call

- Channels between the UTs of a drop and the BSs of a 3GPP TR 38.901 scenario (UMa, UMi, RMa, SMa, InH, InF), with the
  given BS and UT antenna arrays; by default one channel per UT and frequency, to its serving BS sector
- The scenario sets the BS layout and the drop of the UTs as in TR 38.901 (table in Notes); optional inputs change
  single values, the time evolution and which links are returned
- Built on the layout functions ([[generate_layout]], [[init_link_states]], [[attach_terminals]], [[generate_rays]],
  [[get_channels_from_rays]]); `layout_out` returns the simulated layout, to continue there

## Declaration:
```
std::vector<channel<double>> quadriga_lib::get_channels_tr38901(
    const std::vector<arrayant<double>> &bs_array,
    const std::vector<arrayant<double>> &ut_array,
    const std::string &scenario,
    const double_list &center_freq = {3.5e9},
    arma::uword n_ut = 1,
    arma::sword seed = -1,
    const double_list &spacing = {},
    const double_list &grid = {},
    const double_list &area = {},
    const double_list &bs = {},
    const double_list &ut = {},
    const double_list &indoor = {},
    const double_list &time_grid = {},
    const std::string &method = "",
    const flag_list &flags = {},
    double o2i_low = NAN,
    const double_list &anchor = {},
    const double_mat &ut_pos = {},
    const double_mat &bs_pos = {},
    const std::unordered_map<std::string, double> &scenpar = {},
    const std::vector<std::string> &config_dirs = {},
    arma::mat *gain_dB = nullptr,
    layout *layout_out = nullptr,
    arma::umat *chan_ind = nullptr);
```

## Inputs:
- **`bs_array`** — BS antenna array, valid ([[arrayant]]), or one per frequency; every sector uses it, turned to the
  sector heading; `[1 or n_freq]`
- **`ut_array`** — UT antenna array, valid, or one per frequency; `[1 or n_freq]`
- **`scenario`** — `"UMa"`, `"UMi"`, `"RMa"`, `"SMa"`, `"InH_Open"`, `"InH_Mixed"`, `"InF_SL"`, `"InF_DL"`, `"InF_SH"`,
  `"InF_DH"` or `"InF_HH"`
- **`center_freq`** *(optional)* — Carrier frequencies in Hz, strictly ascending; one set of channels per frequency;
  `[n_freq]`
- **`n_ut`** *(optional)* — UTs per cell (per BS sector), or in total with the flag `"global"`; 0 = only the UTs of
  `ut_pos`, which are then required
- **`seed`** *(optional)* — Seed of the random numbers: the same seed gives the same drop and channels; -1 = a random
  seed, which `layout_out.seed` returns

Changes to the scenario layout. Each input is a list of values in the order below; give only the values to change: an
omitted value or NaN keeps the value of the scenario, which follows each value below. A value the scenario does not use
throws. [[generate_layout]] takes the same inputs.

- **`spacing`** *(optional)* — Distances between the BSs in m; `[d_x, d_y]`:
  - `d_x`: inter-site distance (ISD) of the hexagonal scenarios, BS spacing along x indoors; UMa: 500 m; UMi: 200 m;
    RMa: 1732 m; SMa: 1299 m; [InH, InF_SL, InF_DH]: 20 m; [InF_DL, InF_SH, InF_HH]: 50 m
  - `d_y`: BS spacing along y, indoor scenarios only; [InH, InF_SL, InF_DH]: 20 m; [InF_DL, InF_SH, InF_HH]: 50 m
- **`grid`** *(optional)* — Size of the BS layout, whole numbers; `[n_x, n_y, n_sector]`:
  - `n_x`: hexagonal scenarios: rings of sites around the center site, 0 to 50 (0: 1 site, 1: 7 sites, 2: 19 sites);
    indoor: BSs along x, 1 to 100; [UMa, UMi, RMa, SMa]: 2; [InH, InF]: 6
  - `n_y`: BSs along y, indoor scenarios only, 1 to 100; InH: 2; InF: 3
  - `n_sector`: sectors per site, 1 to 12, boresights at 30° + k · 360° / `n_sector` (indoor: 0° + …);
    [UMa, UMi, RMa, SMa]: 3; [InH, InF]: 1
- **`area`** *(optional)* — Size of the hall in m, centered at the origin, indoor scenarios only; with `bs_pos` also
  outdoors, as the drop area of the random UTs (`length`, `width`); `[length, width, height]`:
  - `length`: along x; [InH, InF_SL, InF_DH]: 120 m; [InF_DL, InF_SH, InF_HH]: 300 m
  - `width`: along y; InH: 50 m; [InF_SL, InF_DH]: 60 m; [InF_DL, InF_SH, InF_HH]: 150 m
  - `height`: InF only; InF: 10 m
- **`bs`** *(optional)* — The BSs; `[height, tilt, azimuth_offset]`:
  - `height`: UMa: 25 m; UMi: 10 m; [RMa, SMa]: 35 m; InH: 3 m; [InF_SL, InF_DL]: 1.5 m; [InF_DH, InF_SH, InF_HH]: 8 m
  - `tilt`: mechanical downtilt in degrees, positive down; SMa: 5° at ISD 1299 m, 2° at ISD 1732 m; others: 0°
  - `azimuth_offset`: in degrees, added to all sector headings; default: 0°
- **`ut`** *(optional)* — The UTs, the same values for all, also for those of `ut_pos`;
  `[height, min_distance, speed, bank, tilt, heading, direction]`:
  - `height`: in m; outdoors: 1.5 m; InH: 1 m; InF_HH: 3 m. In buildings (UMa, UMi, SMa), each UT is on a random
    floor n_fl at 3 m · (n_fl − 1) + 1.5 m; a given height puts all UTs in buildings on the floor at that height
  - `min_distance`: smallest 2D distance of the random UTs to the BS in m; UMi: 10 m; [UMa, RMa, SMa]: 35 m; InH: 0 m;
    InF: 1 m. In UMa and UMi buildings, only the part outside the building counts
  - `speed`: in m/s; walking: 3 km/h (0.83 m/s); in cars (RMa, SMa): 40 km/h (11.1 m/s)
  - `bank`: in degrees; default: 0°
  - `tilt`: in degrees; default: 0°; e.g. 90° for the calibration of TR 38.901 Table 7.8-2
  - `heading`: in degrees, where the UT faces; default: random, uniform over 0° to 360°
  - `direction`: in degrees, the azimuth of the movement; default: random, uniform, independent of the heading
- **`indoor`** *(optional)* — The UTs in buildings, hexagonal scenarios only (indoors, all UTs are inside);
  `[indoor_ratio, min_floors, max_floors, floor_height]`:
  - `indoor_ratio`: share of the UTs in buildings, 0 to 1; [UMa, UMi, SMa]: 0.8; RMa: 0.5; the rest are outdoors
    (UMa, UMi) or in cars (RMa, SMa)
  - `min_floors`, `max_floors`: range of the number of floors N_fl of a building, whole numbers from 1 to 1000, UMa and
    UMi only; [UMa, UMi]: 4, 8
  - `floor_height`: in m, UMa, UMi and SMa only; [UMa, UMi, SMa]: 3 m

Simulation settings:

- **`time_grid`** *(optional)* — Time steps of moving UTs; omitted = one static snapshot;
  `[observation_time, update_interval]`:
  - `observation_time`: duration in s, >= 0
  - `update_interval`: time between snapshots in s, > 0; omitted: 1 ms

- **`method`** *(optional)* — Channel model method, see [[ssf_rays]]: `"38.901"`, `"38.901_MF"`, `"38.901_LB"`,
  `"38.901_MF_LB"` (large bandwidths and arrays, TR 38.901 clause 7.6.2.2) or `"quadriga"`; `""` = `"38.901"` for one
  frequency, `"38.901_MF"` for several
- **`flags`** *(optional)* — Options ([usage notes](cpp_api.html#sec-general-usage-notes)), see **Flags** under Notes; default: none
- **`o2i_low`** *(optional)* — Share of the buildings with the low-loss model of the building penetration loss, 0 to 1;
  NAN = the TR 38.901 value (50 % in UMa and UMi); no effect in RMa and SMa (one building model); not for InH, InF
- **`anchor`** *(optional)* — Ray models of the `_MF` and `_LB` methods, as in [[init_link_states]];
  `[anchor_freq, bandwidth, n_ray_max]`:
  - `anchor_freq`: anchor frequency of `"38.901_MF"` and `"38.901_MF_LB"` in Hz; default: 2 GHz
  - `bandwidth`: in Hz, for the number of rays per cluster of the `_LB` methods; default: 0, only the array size counts.
    Wide bands need the flag `"rays"`: a tap sums rays of different delays
  - `n_ray_max`: upper limit of the rays per cluster of the `_LB` methods (M_max of TR 38.901 eq. (7.6-8)), 1 to
    1000; default: 100, the only value of the other methods
- **`ut_pos`** *(optional)* — UTs at given positions in m, in the layout coordinates (BS1 or the hall center at the
  origin, or those of `bs_pos`), e.g. a line of positions along a street. They come first (`UT1`, `UT2`, … in column
  order), followed by the `n_ut` random UTs; with `n_ut` = 0 there are only these. `ut` sets their speed, orientation
  and direction of movement; a NaN z gets the usual UT height (Notes); a UT within 1e-4 m of a site or of a wrap image
  throws; `[3, n_pos]`
- **`bs_pos`** *(optional)* — BS sites at given positions in m, instead of the grid of the scenario, e.g. measured
  sites or APs in a room; a NaN z gets the BS height; names, drop area and errors: Notes of [[generate_layout]];
  `[3, n_site]`
- **`scenpar`** *(optional)* — Overrides of scenario parameters at all BS nodes, as in [[generate_layout]]; e.g. with
  the flag `"los"`, `{{"GR_enabled", 1.0}, {"NumClusters", 1.0}, {"SF_sigma", 0.0}}` gives the LOS path and its ground
  reflection without shadow fading. The reflection is in the channels and the RSRP, not in the coupling gain
- **`config_dirs`** *(optional)* — Folders with own scenario files (`.conf`), searched before the shipped ones


## Outputs:
- **`gain_dB`** *(optional)* — Received power over transmitted power in dB, of each UT from each BS sector;
  `[n_ut_total, n_bs_node]`
  - without `"rsrp"`: the coupling gain of TR 38.901 Table 7.8-1: path loss, shadow fading, building loss and the
    antenna gains along the LOS direction, without small-scale fading. With directional antennas it can differ from the
    power of the channels by more than 10 dB, e.g. for a UT that faces away from the BS, since the channels collect the
    power of all path directions
  - with `"rsrp"`: the RSRP for a transmit power of 1: the antenna gains weighted over the rays, with their
    small-scale fading for the first BS port, averaged over the UT ports
  - the serving sector of a UT is the column with the highest value; the SIR and SINR follow from the row of the UT
    ([[attach_terminals]], Notes)
- **`layout_out`** *(optional)* — The simulated layout: BS and UT positions, link states, pairing; see [[layout]]
- **`chan_ind`** *(optional)* — Indices of each channel, 0-based; `[5, n_channel]`:
  - row 0: BS sector, the Tx node of `layout_out` and the column of `gain_dB`
  - row 1: UT, the Rx node of `layout_out` (`UT1` = 0) and the row of `gain_dB`
  - row 2: frequency, the entry of `center_freq`
  - row 3: link, the index into the arrays of `layout_out.links` (LOS and indoor state, conf name), shared by the
    sectors of a site; [[get_link_lsp]] gives its large-scale parameters
  - row 4: serving BS sector of the UT, the column of the highest value in its row of `gain_dB`; without `"site"` and
    `"all"` equal to row 0

## Returns:
- Channels as [[channel]] objects; what taps and rays hold: [[gbsm_channel]]
  - by default: one channel per UT and frequency, to its serving sector; all UTs at the first frequency, then at the
    next: `chan[i_ut + i_freq * n_ut_total]`, 0-based
  - with `"site"` or `"all"`: one channel per BS sector, UT and frequency; the sectors of the first UT one after
    the other, then those of the next UT, then the next frequency; `chan_ind` names the BS sector, UT, frequency,
    link and serving sector of each channel
  - UTs in order: those of `ut_pos` in column order, then the drop (without `"global"`): the first `n_ut` were dropped
    in cell 0 (site BS1, sector 0), the next `n_ut` in cell 1, …; the serving sector is the one with the highest gain,
    often not the cell of the drop. The name says it too, e.g. `"BS5:0_UT11"` = site BS5, sector 0, UT 11
  - Coefficients and delays per snapshot `[n_ut_port, n_bs_port, n_tap]` (downlink; `"uplink"` swaps the first two)

## Example:
```
const auto bs = quadriga_lib::generate_antenna<double>("3gpp", 10.0, 3.5e9, {}, {4, 4, 1, 1});
const auto ut = quadriga_lib::generate_antenna<double>("xpol");

// 19 sites, 10 UTs per cell, with wrap-around (input 15, flags)
auto chan = quadriga_lib::get_channels_tr38901({bs}, {ut}, "UMa", {3.5e9}, 10, 1, {}, {}, {}, {}, {}, {},
                                               {}, "", "wrap");

// One site, 100 ms
auto c2 = quadriga_lib::get_channels_tr38901({bs}, {ut}, "UMi", 3.5e9, 10, 1, {}, 0, {}, {}, {}, {},
                                             0.1);

// 4 outdoor UTs on a line from the site (input 18, ut_pos), walking along x (0°) at 5 km/h for 1 s
const arma::mat P = {{50.0, 100.0, 200.0, 400.0}, {0.0, 0.0, 0.0, 0.0}, {1.5, 1.5, 1.5, 1.5}};
auto c3 = quadriga_lib::get_channels_tr38901({bs}, {ut}, "UMa", 3.5e9, 0, 1, {}, 0, {}, {},
                                             {NAN, NAN, 5.0 / 3.6, NAN, NAN, NAN, 0.0}, {0.0}, 1.0, "",
                                             {}, NAN, {}, P);

// The LOS path and its ground reflection (TR 38.901 clause 7.6.8), no shadow fading (input 20, scenpar)
const std::unordered_map<std::string, double> sp = {{"GR_enabled", 1.0}, {"NumClusters", 1.0},
                                                     {"SF_sigma", 0.0}};
auto c4 = quadriga_lib::get_channels_tr38901({bs}, {ut}, "UMa", 3.5e9, 0, 1, {}, 0, {}, {}, {},
                                             {0.0}, {}, "", "los", NAN, {}, P, {}, sp);

// Handheld UTs with grips, blockers and self-blocking, serving sector by RSRP (TR 38.901 clause 7.6.4.1)
const auto hh = quadriga_lib::generate_antenna<double>("3GPP-UT", 10.0, 7.0e9, {}, {}, {}, {}, {}, {},
                                                       {}, {1, 7, 3, 5});
auto c5 = quadriga_lib::get_channels_tr38901({bs}, {hh}, "UMi", 7.0e9, 10, 1, {}, {}, {}, {}, {}, {}, {},
                                             "", {"grip", "blockage", "selfblock", "rsrp"});

// Two APs at given positions in a room of 20 x 10 m, 4 UTs, channels to both APs (input 19, bs_pos)
const arma::mat AP = {{-5.0, 5.0}, {-4.0, -4.0}, {NAN, NAN}};
const arma::mat STA = {{-9.0, -9.0, 9.0, 9.0}, {-2.0, 0.0, -2.0, 0.0}, {NAN, NAN, NAN, NAN}};
auto c6 = quadriga_lib::get_channels_tr38901({bs}, {ut}, "InH_Mixed", 3.5e9, 0, 1, {}, {},
                                             {20.0, 10.0}, {}, {}, {}, {}, "", "all", NAN, {}, STA, AP);
```

## Notes:
- **Flags** (input `flags`), grouped by purpose; the TR 38.901 features are described in [[ssf_models]]:

  | Group | Flag | Effect | TR clause |
  | --- | --- | --- | --- |
  | Returned channels | site | Returns the channels to all sectors of the serving site of each UT, not only to the serving sector. |  |
  |  | all | Returns the channels to all BS sectors, e.g. for interference studies; not together with `"site"`. |  |
  |  | rays | Returns every ray as a path with its angles and path gain, instead of taps that sum the rays of a cluster. |  |
  |  | uplink | Returns the uplink, with the UT as Tx (Notes). |  |
  | Drop and link states | global | Drops `n_ut` UTs in total, uniformly over all cells, instead of `n_ut` in each cell. |  |
  |  | wrap | Uses the wrap-around images of the sites, as the TR 38.901 calibration does; without it, each link uses the real site. No effect for InH and InF; not with `bs_pos`. |  |
  |  | los | Sets all links to LOS, also those of UTs in buildings and to other sectors, which can change the serving sector. Without `"los"` and `"nlos"`, the LOS probability of the scenario decides. |  |
  |  | nlos | Sets all links to NLOS; not together with `"los"`, and not for `"InF_HH"`, which is always LOS. |  |
  | Serving sector | rsrp | Chooses the serving sector by the RSRP of the rays instead of the coupling gain (Notes). |  |
  | Gain | nolinkgain | Leaves path loss, building loss and shadow fading out of the channel coefficients; `gain_dB` and the choice of the serving sector still use them. |  |
  | TR 38.901 features | oxygen | Attenuates each path by oxygen absorption over its length: in the channels at each frequency, in `gain_dB` and the serving sector at the first one; also with `"nolinkgain"`. | 7.6.1 |
  |  | blockage | Adds random blockers around each UT (blockage model A) to the channels and, with `"rsrp"`, to the choice of the serving sector. It uses the defaults of [[init_link_states]] (four blockers); to change them, use the layout functions with the input `blockage` of [[init_link_states]]. | 7.6.4.1 |
  |  | selfblock | Adds the self-blocking region of each UT, like `"blockage"`; its mode follows the grip of the UT (with `"grip"` the drawn one, else that of `ut_array`; no grip: landscape). | 7.6.4.1 |
  |  | nearfield | Curves the wavefronts at the BS arrays (near field) in the channels and, with `"rsrp"`, in the choice of the serving sector; TR methods only. | 7.6.13 |
  |  | sns | Adds visibility regions at the BS arrays (spatial non-stationarity) to the channels and, with `"rsrp"`, to the choice of the serving sector. | 7.6.14.1.3 |
  |  | grip | Draws a grip per UT (none 10 %, one hand 52 %, dual hand 26 %, head and one hand 12 %) and applies its loss and orientation as [[set_grip]] does; `ut_array` must be a `"3GPP-UT"` array of [[generate_antenna]] without a grip, and `ut` must not set bank and tilt. | 7.6.14.2 |
- **Scenario defaults** (TR 38.901 Tables 7.2-1 to 7.2-5 and 7.8-7); the UTs are at 1.5 m (InH 1 m, InF_HH 3 m),
  in buildings on their floor:

  | Scenario | BS layout | BS height | UTs indoors | UT speed |
  | --- | --- | --- | --- | --- |
  | UMa | 19 sites × 3 sectors, ISD 500 m | 25 m | 80 % | 3 km/h |
  | UMi | 19 sites × 3 sectors, ISD 200 m | 10 m | 80 % | 3 km/h |
  | RMa | 19 sites × 3 sectors, ISD 1732 m | 35 m | 50 %, the others in cars | 3 km/h, cars 40 km/h |
  | SMa | 19 sites × 3 sectors, ISD 1299 m | 35 m | 80 %, the others in cars | 3 km/h, cars 40 km/h |
  | InH_Open, InH_Mixed | Hall 120 × 50 m, 12 BSs 20 m apart | 3 m | all | 3 km/h |
  | InF_SL, InF_DH | Hall 120 × 60 × 10 m, 18 BSs 20 m apart | 1.5 m (SL), 8 m (DH) | all | 3 km/h |
  | InF_DL, InF_SH, InF_HH | Hall 300 × 150 × 10 m, 18 BSs 50 m apart | 1.5 m (DL), 8 m (SH, HH) | all | 3 km/h |

  `n_ut` UTs are dropped in each cell (`n_ut_total` = `n_ut` × the number of BS sectors, plus the UTs of `ut_pos`;
  with `"global"`, `n_ut` plus the UTs of `ut_pos`);
  with the flag `"wrap"`, the outer cells see the interference of a large network, also with one site
- **Serving sector**: the BS sector with the highest coupling gain (TR 38.901 Table 7.8-1) or, with `"rsrp"`, the RSRP
  (Table 7.8-2) at the first frequency, with its arrays and the first BS port with non-zero weights (no beam selection),
  see [[attach_terminals]]. With `"all"`, the rays of all links are generated once; else only those to
  the serving sites, and with `"rsrp"` the attachment first generates the rays of all links in batches and discards
  them: about 1/n_site more ray generation than `"all"` (5 % with 19 sites), while only the rays to the serving
  sites are held
- **UTs at given positions** get the drop rules of the site with the nearest wrap image:
  - indoor or car state from the O2I fields at their position with the `indoor` share
  - speed, heading and direction from `ut` if given, else as for the random UTs (drawn heading and direction)
  - height: a finite z is used as given (in a building: its floor, which must be at most 1000); NaN = the `ut` height
    if given, else that of the scenario (in a building: a drawn floor)
  - no minimum distance (`ut` entry 1 applies to the random UTs only) and no drop area
  - they move with `time_grid` like dropped UTs; `ut` = `{NAN, NAN, 0}` keeps them still
  - the random UTs follow with names after them, so placing UTs changes their drawn heading, direction and floor
- **Time evolution**: the UTs move from their drop position along their direction at their speed; delays and angles of
  the clusters stay, the phases follow the motion (mobility `"phase"` of [[get_channels_from_rays]]; `"quadriga"`:
  `"drift"`, with fixed scatterers)
- **Several frequencies**: by default, the clusters come from the same random values at all frequencies, scaled by the
  spreads of each frequency (method `"38.901_MF"`, TR 38.901 clause 7.6.5)
- **Arrays per frequency**: one array is used unchanged at all frequencies (element positions in meters; a grip array
  holds the loss of its own band); one array per frequency sets each band, as [[set_antenna]] with `center_freq`
- **Blockage and grips**: see [[ssf_models]] (Blockage); grips need the bands of TR 38.901 Table 7.6.14.2-2
  (below 1 GHz, 1 to 8.4 GHz, 14.5 to 15.5 GHz)
- **Uplink**: the transposed downlink (reciprocal channel, the same Doppler shift), with the two ends swapped in all
  members and the name; `chan_ind` and `gain_dB` keep the downlink meaning. This is the uplink of a TDD system; for FDD,
  add the uplink frequency to `center_freq`
- **Large-scale parameters per channel**: `get_link_lsp(*layout_out).tube(chan_ind(3, c), chan_ind(2, c))` holds the 8
  values of channel `c`; its LOS state is `layout_out->links.los[chan_ind(3, c)]` (1 = LOS; a UT in a building uses
  the `*_LOS_O2I` conf, which has no LOS ray: [[get_link_lsp]] gives KF = 1e-10)
- **Memory**: about 90 kB per snapshot for the 57 UTs of the default UMa drop with 2 × 2 ports (16 to 25 taps);
  `"all"` multiplies it by the number of BS sectors, `"site"` by the sectors per site (3)

## See also:
- [[channel]] (the returned objects)
- [[freq_response]] (frequency response of the channels at given subcarriers)
- [[generate_layout]] (the scenario layouts and their inputs in full)
- [[get_channels_layout]] (channels of any layout)
- [[get_channels_ieee_indoor]] (the IEEE indoor models)
- [[get_channels_cdl]] (the CDL link-level models)
MD!*/

std::vector<quadriga_lib::channel<double>> quadriga_lib::get_channels_tr38901(
    const std::vector<arrayant<double>> &bs_array, const std::vector<arrayant<double>> &ut_array, const std::string &scenario, const double_list &center_freq_in,
    arma::uword n_ut, arma::sword seed, const double_list &spacing_in, const double_list &grid_in, const double_list &area_in, const double_list &bs_in,
    const double_list &ut_in, const double_list &indoor_in, const double_list &time_grid_in, const std::string &method, const flag_list &flags, double o2i_low,
    const double_list &anchor_in, const double_mat &ut_pos_in, const double_mat &bs_pos_in, const std::unordered_map<std::string, double> &scenpar,
    const std::vector<std::string> &config_dirs, arma::mat *gain_dB, layout *layout_out, arma::umat *chan_ind)
{
    const arma::vec &anchor = anchor_in.vec();
    const arma::vec &center_freq = center_freq_in.vec();
    const arma::vec &spacing = spacing_in.vec();
    const arma::vec &grid = grid_in.vec();
    const arma::vec &area = area_in.vec();
    const arma::vec &bs = bs_in.vec();
    const arma::vec &ut = ut_in.vec();
    const arma::vec &indoor = indoor_in.vec();
    const arma::vec &time_grid = time_grid_in.vec();
    
    for (const auto &[a, name] : {std::make_pair(&bs_array, "bs_array"), std::make_pair(&ut_array, "ut_array")})
        for (size_t k = 0; k < a->size(); ++k)
            if (const std::string e = (*a)[k].is_valid(); !e.empty())
                throw std::invalid_argument((a->size() > 1 ? "Entry " + std::to_string(k) + ": " : std::string()) + "Input '" + name + "': " + e);
    if (center_freq.is_empty())
        throw std::invalid_argument("Input 'center_freq' must not be empty.");
    for (const auto &[a, name] : {std::make_pair(&bs_array, "bs_array"), std::make_pair(&ut_array, "ut_array")})
        if (a->size() != 1 && a->size() != center_freq.n_elem)
            throw std::invalid_argument("Input '" + std::string(name) + "' must hold one array or one per frequency (" + std::to_string(center_freq.n_elem) +
                                        "), but holds " + std::to_string(a->size()) + ".");
    if (n_ut == 0 && ut_pos_in.view<double>(true).is_empty())
        throw std::invalid_argument("Input 'n_ut' must be at least 1 when 'ut_pos' is empty.");
    const arma::vec times = qd_time_grid(time_grid);
    flags.check({"site", "all", "los", "nlos", "rays", "rsrp", "nolinkgain", "uplink", "oxygen", "wrap", "sns", "nearfield", "blockage", "selfblock", "grip", "global"});
    const bool all = flags.has("all"), site_links = flags.has("site"), los = flags.has("los"), nlos = flags.has("nlos");
    if (site_links && all)
        throw std::invalid_argument("Input 'flags' cannot have both 'site' and 'all'.");
    if (los && nlos)
        throw std::invalid_argument("Input 'flags' cannot have both 'los' and 'nlos'.");
    const bool nolinkgain = flags.has("nolinkgain"), uplink = flags.has("uplink"), oxygen = flags.has("oxygen"), wrap = flags.has("wrap");
    const bool sns = flags.has("sns"), global = flags.has("global"), grip = flags.has("grip");
    if (flags.has("nearfield") && method == "quadriga")
        throw std::invalid_argument("Flag 'nearfield' needs a TR method: method 'quadriga' uses the path model 'drift', which "
                                    "curves the wavefronts by its own scatterers.");
    if (grip && ((ut.n_elem > 3 && !std::isnan(ut[3])) || (ut.n_elem > 4 && !std::isnan(ut[4]))))
        throw std::invalid_argument("Flag 'grip' sets the bank and tilt of the UTs; 'ut' must not give them.");
    if (!std::isnan(o2i_low) && !(o2i_low >= 0.0 && o2i_low <= 1.0))
        throw std::invalid_argument("Input 'o2i_low' must be in [0, 1], or NaN.");

    // The scenario is the preset name of generate_layout; the indoor presets have only indoor UTs
    bool known = false;
    for (const char *f : {"UMa", "UMi", "RMa", "SMa", "InH_Open", "InH_Mixed", "InF_SL", "InF_DL", "InF_SH", "InF_DH", "InF_HH"})
        known = known || scenario == f;
    if (!known)
        throw std::invalid_argument("Input 'scenario' must be 'UMa', 'UMi', 'RMa', 'SMa', 'InH_Open', 'InH_Mixed', 'InF_SL', 'InF_DL', "
                                    "'InF_SH', 'InF_DH' or 'InF_HH'.");
    if (scenario.rfind("In", 0) == 0 && !std::isnan(o2i_low))
        throw std::invalid_argument("Input 'o2i_low' must be NaN for the indoor preset '" + scenario + "'.");
    if (scenario == "InF_HH" && nlos)
        throw std::invalid_argument("Input 'flags' cannot have 'nlos' for 'InF_HH', which is always LOS.");

    if (wrap && !bs_pos_in.view<double>(true).is_empty())
        throw std::invalid_argument("Flag 'wrap' cannot be used with 'bs_pos': given sites have no wrap-around.");
    layout L = generate_layout(scenario, n_ut, center_freq, spacing, grid, area, bs, ut, indoor, ut_pos_in, bs_pos_in, global ? flag_list("global") : flag_list(), {}, scenpar,
                               seed);
    if (!wrap) // The drop is in the wrapped cluster, the links use the real sites
        L.wrap.reset();
    for (const auto &[a, rx] : {std::make_pair(&bs_array, false), std::make_pair(&ut_array, true)})
        if (a->size() == 1) // One array for all bands
            set_antenna(L, (*a)[0], qd_flags({{"rx", rx}}));
        else
            for (arma::uword k = 0; k < center_freq.n_elem; ++k)
                set_antenna(L, (*a)[k], qd_flags({{"rx", rx}}), {}, center_freq[k]);
    if (grip) // one grip per UT as set_grip draws it; per grip and band the handheld array with its loss
    {
        arma::sword base = L.seed;
        if (base < 0)
            base = seed;
        double cum[4], sum = 0.0;
        for (int g = 0; g < 4; ++g)
            cum[g] = (sum += qd_layout::grip_share[g]);
        std::vector<std::vector<arma::uword>> nodes(4);
        for (arma::uword i = 0; i < L.rx.n_node(); ++i)
        {
            const int g = qd_layout::grip_draw(base, L.rx.name[i], cum, sum);
            nodes[(size_t)g].push_back(i);
            const double deg = arma::datum::pi / 180.0;
            for (arma::uword r = L.rx.offset[i], r_end = r + L.rx.n_row(i); r < r_end; ++r)
                L.rx.orientation(0, r) = qd_layout::grip_bank[g] * deg, L.rx.orientation(1, r) = qd_layout::grip_tilt[g] * deg;
        }
        for (arma::uword g = 0; g < 4; ++g)
            for (arma::uword k = 0; k < center_freq.n_elem && !nodes[g].empty(); ++k)
            {
                arrayant<double> a;
                try
                {
                    a = qd_handheld_grip(ut_array[ut_array.size() == 1 ? 0 : k], g, center_freq[k]);
                }
                catch (const std::invalid_argument &e)
                {
                    throw std::invalid_argument(std::string("Flag 'grip': ") + e.what());
                }
                set_antenna(L, a, "rx", arma::uvec(nodes[g]), center_freq[k]);
            }
    }
    const std::string m = !method.empty() ? method : (center_freq.n_elem > 1 ? "38.901_MF" : "38.901");
    init_link_states(L, m, qd_flags({{"sns", sns}, {"nearfield", flags.has("nearfield")}, {"blockage", flags.has("blockage")}, {"selfblock", flags.has("selfblock")}}), anchor,
                     std::isnan(o2i_low) ? arma::vec() : arma::vec{o2i_low}, {}, "", -1, config_dirs);
    if (los || nlos)
    {
        L.links.los.fill(los ? 1 : 0);
        qd_layout::update_link_confs(L);
    }

    // Serving sector of each UT; "all" generates the rays of all links once (for the attachment and the channels), else
    // "rsrp" generates its own in batches and the channels need the pairs of the serving site and the rays to it
    std::vector<std::vector<gbsm_rays>> rays;
    if (all)
        rays = generate_rays(L);
    arma::uvec site;
    arma::mat g;
    const arrayant<double> &bs0 = bs_array[0]; // The array of the first frequency, at which the attachment is evaluated
    arma::uword i_tx_port = 0; // The first BS port with non-zero weights; without one, attach_terminals throws
    while (i_tx_port < bs0.port_weights.n_cols && arma::abs(bs0.port_weights.col(i_tx_port)).max() == 0.0)
        ++i_tx_port;
    if (i_tx_port >= bs0.port_weights.n_cols) // None, or empty port weights (identity)
        i_tx_port = 0;
    const arma::uvec node = attach_terminals(L, qd_flags({{"rsrp", flags.has("rsrp")}, {"oxygen", oxygen}}), {i_tx_port, 0}, rays, &site, &g);
    const layout_links &K = L.links;
    std::vector<arma::uword> sel;
    for (arma::uword l = 0; l < K.n_link(); ++l)
        if (all || K.i_tx[l] == site[K.i_rx[l]])
            sel.push_back(l);
    if (!all)
    {
        L.pairing = arma::join_cols(site.t(), arma::regspace<arma::urowvec>(0, site.n_elem - 1));
        rays = generate_rays(L, sel);
    }

    // The serving sector of each UT always goes into row 4 of the index; "site" and "all" keep the other sectors
    const flag_list ch_flags = qd_flags({{"rays", flags.has("rays")}, {"oxygen", oxygen}, {"nolinkgain", nolinkgain}, {"all", all || site_links}});
    std::vector<channel<double>> out = get_channels_from_rays(L, rays, ch_flags, sel, node, times, 0.5, chan_ind);
    if (uplink)
        for (auto &c : out)
            channel_reverse(c);
    if (gain_dB != nullptr)
        *gain_dB = std::move(g);
    if (layout_out != nullptr)
        *layout_out = std::move(L);
    return out;
}
