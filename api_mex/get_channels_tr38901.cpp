// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex_types.hpp"

/*!SECTION
Channel generators
SECTION!*/

/*!MD
# GET_CHANNELS_TR38901
Generate the channels of a TR 38.901 scenario in one call

- Channels between the UTs of a drop and the BSs of a 3GPP TR 38.901 scenario (UMa, UMi, RMa, SMa, InH, InF), with the
  given BS and UT antenna arrays; by default one channel per UT and frequency, to its serving BS sector
- The scenario sets the BS layout and the drop of the UTs as in TR 38.901 (table in Notes); optional inputs change
  single values, the time evolution and which links are returned
- Built on the layout functions ([[generate_layout]], [[init_link_states]], [[attach_terminals]], [[generate_rays]],
  [[get_channels_from_rays]]); `layout` returns the simulated layout, to continue there

## Usage:
```
[ chan, gain_dB, layout, chan_ind ] = quadriga_lib.get_channels_tr38901( bs_array, ut_array, ...
    scenario, center_freq, n_ut, seed, flags, spacing, grid, area, bs, ut, indoor, time_grid, anchor, ...
    method, o2i_low, ut_pos, bs_pos, scenpar, config_dirs );
```

## Inputs:
- **`bs_array`** — BS antenna array ([[arrayant]]), or a struct array with one per frequency; every
  sector uses it, turned to the sector heading
- **`ut_array`** — UT antenna array ([[arrayant]]), or a struct array with one per frequency
- **`scenario`** — `'UMa'`, `'UMi'`, `'RMa'`, `'SMa'`, `'InH_Open'`, `'InH_Mixed'`, `'InF_SL'`, `'InF_DL'`, `'InF_SH'`,
  `'InF_DH'` or `'InF_HH'`
- **`center_freq`** — Center frequencies in Hz, strictly ascending; one set of channels per frequency; default: 3.5e9;
  `[n_freq]`
- **`n_ut`** — UTs per cell (per BS sector), or in total with the flag `'global'`; 0 = only the UTs of `ut_pos`, which
  are then required; default: 1
- **`seed`** — Seed of the random numbers, >= 0; -1: drawn from the system random device, returned in `layout.seed`; the
  same seed gives the same drop and channels; default: -1
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)), see **Flags** under Notes; default: none

Changes to the scenario layout. Each input is a list of values in the order below; give only the values to change: an
omitted value or NaN keeps the value of the scenario, which follows each value below. A value the scenario does not use
raises an error. [[generate_layout]] takes the same inputs.

- **`spacing`** — Distances between the BSs in m; `[d_x, d_y]`; default: `[]`:
  - `d_x`: inter-site distance (ISD) of the hexagonal scenarios, BS spacing along x indoors; UMa: 500 m; UMi: 200 m;
    RMa: 1732 m; SMa: 1299 m; [InH, InF_SL, InF_DH]: 20 m; [InF_DL, InF_SH, InF_HH]: 50 m
  - `d_y`: BS spacing along y, indoor scenarios only; [InH, InF_SL, InF_DH]: 20 m; [InF_DL, InF_SH, InF_HH]: 50 m
- **`grid`** — Size of the BS layout, whole numbers; `[n_x, n_y, n_sector]`; default: `[]`:
  - `n_x`: hexagonal scenarios: rings of sites around the center site, 0 to 50 (0: 1 site, 1: 7 sites, 2: 19 sites);
    indoor: BSs along x, 1 to 100; [UMa, UMi, RMa, SMa]: 2; [InH, InF]: 6
  - `n_y`: BSs along y, indoor scenarios only, 1 to 100; InH: 2; InF: 3
  - `n_sector`: sectors per site, 1 to 12, boresights at 30° + k · 360° / `n_sector` (indoor: 0° + …);
    [UMa, UMi, RMa, SMa]: 3; [InH, InF]: 1
- **`area`** — Size of the hall in m, centered at the origin, indoor scenarios only; with `bs_pos` also outdoors, as
  the drop area of the random UTs (`length`, `width`); `[length, width, height]`; default: `[]`:
  - `length`: along x; [InH, InF_SL, InF_DH]: 120 m; [InF_DL, InF_SH, InF_HH]: 300 m
  - `width`: along y; InH: 50 m; [InF_SL, InF_DH]: 60 m; [InF_DL, InF_SH, InF_HH]: 150 m
  - `height`: InF only; InF: 10 m
- **`bs`** — The BSs; `[height, tilt, azimuth_offset]`; default: `[]`:
  - `height`: UMa: 25 m; UMi: 10 m; [RMa, SMa]: 35 m; InH: 3 m; [InF_SL, InF_DL]: 1.5 m; [InF_DH, InF_SH, InF_HH]: 8 m
  - `tilt`: mechanical downtilt in degrees, positive down; SMa: 5° at ISD 1299 m, 2° at ISD 1732 m; others: 0°
  - `azimuth_offset`: in degrees, added to all sector headings; default: 0°
- **`ut`** — The UTs, the same values for all, also for those of `ut_pos`;
  `[height, min_distance, speed, bank, tilt, heading, direction]`; default: `[]`:
  - `height`: in m; outdoors: 1.5 m; InH: 1 m; InF_HH: 3 m. In buildings (UMa, UMi, SMa), each UT is on a random
    floor n_fl at 3 m · (n_fl − 1) + 1.5 m; a given height puts all UTs in buildings on the floor at that height
  - `min_distance`: smallest 2D distance of the random UTs to the BS in m; UMi: 10 m; [UMa, RMa, SMa]: 35 m; InH: 0 m;
    InF: 1 m. In UMa and UMi buildings, only the part outside the building counts
  - `speed`: in m/s; walking: 3 km/h (0.83 m/s); in cars (RMa, SMa): 40 km/h (11.1 m/s)
  - `bank`: in degrees; default: 0°
  - `tilt`: in degrees; default: 0°; e.g. 90° for the calibration of TR 38.901 Table 7.8-2
  - `heading`: in degrees, where the UT faces; default: random, uniform over 0° to 360°
  - `direction`: in degrees, the azimuth of the movement; default: random, uniform, independent of the heading
- **`indoor`** — The UTs in buildings, hexagonal scenarios only (indoors, all UTs are inside);
  `[indoor_ratio, min_floors, max_floors, floor_height]`; default: `[]`:
  - `indoor_ratio`: share of the UTs in buildings, 0 to 1; [UMa, UMi, SMa]: 0.8; RMa: 0.5; the rest are outdoors
    (UMa, UMi) or in cars (RMa, SMa)
  - `min_floors`, `max_floors`: range of the number of floors N_fl of a building, whole numbers from 1 to 1000, UMa and
    UMi only; [UMa, UMi]: 4, 8
  - `floor_height`: in m, UMa, UMi and SMa only; [UMa, UMi, SMa]: 3 m

Simulation settings:

- **`time_grid`** — Time steps of moving UTs; `[]` = one static snapshot;
  `[observation_time, update_interval]`; default: `[]`:
  - `observation_time`: duration in s, >= 0; snapshots every `update_interval` from 0 to at most this time
  - `update_interval`: time between snapshots in s, > 0; omitted: 1 ms
- **`anchor`** — Ray models of the `_MF` and `_LB` methods, as in [[init_link_states]];
  `[anchor_freq, bandwidth, n_ray_max]`; default: `[]`:
  - `anchor_freq`: anchor frequency of `'38.901_MF'` and `'38.901_MF_LB'` in Hz; default: 2 GHz
  - `bandwidth`: in Hz, for the number of rays per cluster of the `_LB` methods; default: 0, only the array size counts.
    Wide bands need the flag `'rays'`: a tap sums rays of different delays
  - `n_ray_max`: upper limit of the rays per cluster of the `_LB` methods (M_max of TR 38.901 eq. (7.6-8)), 1 to
    1000; default: 100, the only value of the other methods
- **`method`** — Channel model method, see [[ssf_rays]]: `'38.901'`, `'38.901_MF'`, `'38.901_LB'`,
  `'38.901_MF_LB'` (large bandwidths and arrays, TR 38.901 clause 7.6.2.2) or `'quadriga'`; `''` = `'38.901'` for one
  frequency, `'38.901_MF'` for several; default: `''`
- **`o2i_low`** — Share of the buildings with the low-loss model of the building penetration loss, 0 to 1;
  NaN = the TR 38.901 value (50 % in UMa and UMi); no effect in RMa and SMa (one building model); not for InH, InF;
  default: NaN
- **`ut_pos`** — UTs at given positions in m, in the layout coordinates (BS1 or the hall center at the origin, or
  those of `bs_pos`), e.g. a line of positions along a street. They come first (`UT1`, `UT2`, … in column order),
  followed by the `n_ut` random UTs; with `n_ut` = 0 there are only these. `ut` sets their speed, orientation and
  direction of movement; a NaN z gets the usual UT height (Notes); a UT within 1e-4 m of a site or of a wrap image
  raises an error; `[3, n_pos]`; default: `[]`
- **`bs_pos`** — BS sites at given positions in m, instead of the grid of the scenario, e.g. measured sites or APs in
  a room; a NaN z gets the BS height; names, drop area and errors: Notes of [[generate_layout]]; `[3, n_site]`;
  default: `[]`
- **`scenpar`** — Struct of overrides of scenario parameters at all BS nodes, as in [[generate_layout]]; e.g. with
  the flag `'los'`, `struct('GR_enabled', 1, 'NumClusters', 1, 'SF_sigma', 0)` gives the LOS path and its ground
  reflection without shadow fading. The reflection is in the channels and the RSRP, not in the coupling gain;
  default: `[]`
- **`config_dirs`** — Folders with own scenario files (`.conf`), searched before the shipped ones; default: `{}`


## Outputs:
- **`chan`** — Channels, a struct array (see [[channel]]); what taps and rays hold: [[gbsm_channel]]
  - by default: one channel per UT and frequency, to its serving sector; all UTs at the first frequency, then at the
    next: `chan(i_ut + (i_freq - 1) * n_ut_total)`, 1-based
  - with `'site'` or `'all'`: one channel per BS sector, UT and frequency; the sectors of the first UT one after
    the other, then those of the next UT, then the next frequency; `chan_ind` names the BS sector, UT, frequency,
    link and serving sector of each channel
  - UTs in order: those of `ut_pos` in column order, then the drop (without `'global'`): the first `n_ut` were dropped
    in cell 1 (site BS1, sector 0), the next `n_ut` in cell 2, …; the serving sector is the one with the highest gain,
    often not the cell of the drop. The channel name encodes it, e.g. `'BS5:0_UT11'` = site BS5, sector 0, UT 11
  - Coefficients and delays `[n_ut_port, n_bs_port, n_tap, n_snap]` (downlink; `'uplink'` swaps the first two)
- **`gain_dB`** — Received power over transmitted power in dB, of each UT from each BS sector;
  `[n_ut_total, n_bs_node]`
  - without `'rsrp'`: the coupling gain of TR 38.901 Table 7.8-1: path loss, shadow fading, building loss and the
    antenna gains along the LOS direction, without small-scale fading. With directional antennas it can differ from the
    power of the channels by more than 10 dB, e.g. for a UT that faces away from the BS, since the channels collect the
    power of all path directions
  - with `'rsrp'`: the RSRP for a transmit power of 1: the antenna gains weighted over the rays, with their
    small-scale fading for the first BS port, averaged over the UT ports
  - the serving sector of a UT is the column with the highest value; the SIR and SINR follow from the row of the UT
    ([[attach_terminals]], Notes)
- **`layout`** — The simulated layout: BS and UT positions, link states, pairing; see [[layout]]
- **`chan_ind`** — Indices of each channel, 1-based; uint64; `[5, n_channel]`:
  - row 1: BS sector, the Tx node of `layout` and the column of `gain_dB`
  - row 2: UT, the Rx node of `layout` (`UT1` = 1) and the row of `gain_dB`
  - row 3: frequency, the entry of `center_freq`
  - row 4: link, the index into the arrays of `layout.links` (LOS and indoor state, conf name), shared by the
    sectors of a site; [[get_link_lsp]] gives its large-scale parameters
  - row 5: serving BS sector of the UT, the column of the highest value in its row of `gain_dB`; without `'site'` and
    `'all'` equal to row 1

## Example:
```
bs = quadriga_lib.generate_antenna( '3gpp', 10, 3.5e9, [], [4, 4, 1, 1] );
ut = quadriga_lib.generate_antenna( 'xpol' );

% 19 sites
chan = quadriga_lib.get_channels_tr38901( bs, ut, 'UMa', 3.5e9, 10, 1 );

% One site, 100 ms
chan = quadriga_lib.get_channels_tr38901( bs, ut, 'UMi', 3.5e9, 10, 1, [], [], 0, [], [], [], [], 0.1 );

% 4 outdoor UTs on a line from the site (input 18, ut_pos), walking along x (0°) at 5 km/h for 1 s
P = [ 50, 100, 200, 400; 0, 0, 0, 0; 1.5, 1.5, 1.5, 1.5 ];
chan = quadriga_lib.get_channels_tr38901( bs, ut, 'UMa', 3.5e9, 0, 1, [], [], 0, [], [], ...
    [NaN, NaN, 5 / 3.6, NaN, NaN, NaN, 0], 0, 1, [], '', [], P );

% The LOS path and its ground reflection (TR 38.901 clause 7.6.8), no shadow fading (input 20, scenpar)
sp = struct( 'GR_enabled', 1, 'NumClusters', 1, 'SF_sigma', 0 );
chan = quadriga_lib.get_channels_tr38901( bs, ut, 'UMa', 3.5e9, 0, 1, 'los', [], 0, [], [], [], 0, ...
    [], [], '', [], P, [], sp );

% Handheld UTs with grips, blockers and self-blocking, serving sector by RSRP (TR 38.901 clause 7.6.4.1)
hh = quadriga_lib.generate_antenna( '3GPP-UT', 10, 7e9, [], [], [], [], [], [], [], [1, 7, 3, 5] );
chan = quadriga_lib.get_channels_tr38901( bs, hh, 'UMi', 7e9, 10, 1, ...
    {'grip', 'blockage', 'selfblock', 'rsrp'} );

% Two APs at given positions in a room of 20 x 10 m, 4 UTs, channels to both APs (input 19, bs_pos)
AP = [ -5, 5; -4, -4; NaN, NaN ];
STA = [ -9, -9, 9, 9; -2, 0, -2, 0; NaN, NaN, NaN, NaN ];
chan = quadriga_lib.get_channels_tr38901( bs, ut, 'InH_Mixed', 3.5e9, 0, 1, 'all', [], [], [20, 10], ...
    [], [], [], [], [], '', [], STA, AP );
```

## Notes:
- **Flags** (input `flags`), grouped by purpose; the TR 38.901 features are described in [[ssf_models]]:

  | Group | Flag | Effect | TR clause |
  | --- | --- | --- | --- |
  | Returned channels | site | Returns the channels to all sectors of the serving site of each UT, not only to the serving sector. |  |
  |  | all | Returns the channels to all BS sectors, e.g. for interference studies; not together with `'site'`. |  |
  |  | rays | Returns every ray as a path with its angles and path gain, instead of taps that sum the rays of a cluster. |  |
  |  | uplink | Returns the uplink, with the UT as Tx (Notes). |  |
  | Drop and link states | global | Drops `n_ut` UTs in total, uniformly over all cells, instead of `n_ut` in each cell. |  |
  |  | wrap | Uses the wrap-around images of the sites, as the TR 38.901 calibration does; without it, each link uses the real site. No effect for InH and InF; not with `bs_pos`. |  |
  |  | los | Sets all links to LOS, also those of UTs in buildings and to other sectors, which can change the serving sector. Without `'los'` and `'nlos'`, the LOS probability of the scenario decides. |  |
  |  | nlos | Sets all links to NLOS; not together with `'los'`, and not for `'InF_HH'`, which is always LOS. |  |
  | Serving sector | rsrp | Chooses the serving sector by the RSRP of the rays instead of the coupling gain (Notes). |  |
  | Gain | nolinkgain | Leaves path loss, building loss and shadow fading out of the channel coefficients; `gain_dB` and the choice of the serving sector still use them. |  |
  | TR 38.901 features | oxygen | Attenuates each path by oxygen absorption over its length: in the channels at each frequency, in `gain_dB` and the serving sector at the first one; also with `'nolinkgain'`. | 7.6.1 |
  |  | blockage | Adds random blockers around each UT (blockage model A) to the channels and, with `'rsrp'`, to the choice of the serving sector. It uses the defaults of [[init_link_states]] (four blockers); to change them, use the layout functions with the input `blockage` of [[init_link_states]]. | 7.6.4.1 |
  |  | selfblock | Adds the self-blocking region of each UT, like `'blockage'`; its mode follows the grip of the UT (with `'grip'` the drawn one, else that of `ut_array`; no grip: landscape). | 7.6.4.1 |
  |  | nearfield | Curves the wavefronts at the BS arrays (near field) in the channels and, with `'rsrp'`, in the choice of the serving sector; TR methods only. | 7.6.13 |
  |  | sns | Adds visibility regions at the BS arrays (spatial non-stationarity) to the channels and, with `'rsrp'`, to the choice of the serving sector. | 7.6.14.1.3 |
  |  | grip | Draws a grip per UT (none 10 %, one hand 52 %, dual hand 26 %, head and one hand 12 %) and applies its loss and orientation as [[set_grip]] does; `ut_array` must be a `'3GPP-UT'` array of [[generate_antenna]] without a grip, and `ut` must not set bank and tilt. | 7.6.14.2 |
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
  with `'global'`, `n_ut` plus the UTs of `ut_pos`);
  with the flag `'wrap'`, the outer cells see the interference of a large network, also with one site
- **Serving sector**: the BS sector with the highest coupling gain (TR 38.901 Table 7.8-1) or, with `'rsrp'`, the RSRP
  (Table 7.8-2) at the first frequency, with its arrays and the first BS port with non-zero weights (no beam selection),
  see [[attach_terminals]]. With `'all'`, the rays of all links are generated once; else only those to
  the serving sites, and with `'rsrp'` the attachment first generates the rays of all links in batches and discards
  them: about 1/n_site more ray generation than `'all'` (5 % with 19 sites), while only the rays to the serving
  sites are held
- **UTs at given positions** get the drop rules of the site with the nearest wrap image:
  - indoor or car state from the O2I fields at their position with the `indoor` share
  - speed, heading and direction from `ut` if given, else as for the random UTs (drawn heading and direction)
  - height: a finite z is used as given (in a building: its floor, which must be at most 1000); NaN = the `ut` height
    if given, else that of the scenario (in a building: a drawn floor)
  - no minimum distance (`ut` entry 1 applies to the random UTs only) and no drop area
  - they move with `time_grid` like dropped UTs; `ut` = `[NaN, NaN, 0]` keeps them still
  - the random UTs follow with names after them, so placing UTs changes their drawn heading, direction and floor
- **Time evolution**: the UTs move from their drop position along their direction at their speed; delays and angles of
  the clusters stay, the phases follow the motion (mobility `'phase'` of [[get_channels_from_rays]]; `'quadriga'`:
  `'drift'`, with fixed scatterers)
- **Several frequencies**: by default, the clusters come from the same random values at all frequencies, scaled by the
  spreads of each frequency (method `'38.901_MF'`, TR 38.901 clause 7.6.5)
- **Arrays per frequency**: one array is used unchanged at all frequencies (element positions in meters; a grip array
  holds the loss of its own band); one array per frequency sets each band, as [[set_antenna]] with `center_freq`
- **Blockage and grips**: see [[ssf_models]] (Blockage); grips need the bands of TR 38.901 Table 7.6.14.2-2
  (below 1 GHz, 1 to 8.4 GHz, 14.5 to 15.5 GHz)
- **Uplink**: the transposed downlink (reciprocal channel, the same Doppler shift), with the two ends swapped in all
  members and the name; `chan_ind` and `gain_dB` keep the downlink meaning. This is the uplink of a TDD system; for FDD,
  add the uplink frequency to `center_freq`
- **Large-scale parameters per channel**: `quadriga_lib.get_link_lsp(layout)` at row `chan_ind(4, c)` and column
  `chan_ind(3, c)`; the LOS state is `layout.links.los(chan_ind(4, c))` (1 = LOS; a UT in a building uses the
  `*_LOS_O2I` conf, which has no LOS ray: [[get_link_lsp]] gives KF = 1e-10)
- **Memory**: about 90 kB per snapshot for the 57 UTs of the default UMa drop with 2 × 2 ports (16 to 25 taps);
  `'all'` multiplies it by the number of BS sectors, `'site'` by the sectors per site (3)
- The C++ outputs come after `chan` in their C++ order; the wrapper adds the folder of the shipped conf files to
  `config_dirs`

## See also:
- [[channel]] (the fields of the channels)
- [[freq_response]] (frequency response of the channels at given subcarriers)
- [[generate_layout]] (the scenario layouts and their inputs in full)
- [[get_channels_layout]] (channels of any layout)
- [[get_channels_ieee_indoor]] (the IEEE indoor models)
- [[get_channels_cdl]] (the CDL link-level models)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 3 || nrhs > 21)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 4)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const auto bs_array = qd_mex_struct2arrayant_multi(prhs[0], false, false, "bs_array"); // One struct or one per frequency
    const auto ut_array = qd_mex_struct2arrayant_multi(prhs[1], false, false, "ut_array");
    const std::string scenario = qd_mex_get_string(prhs[2], "", "scenario");
    const arma::vec center_freq = (nrhs < 4 || mxIsEmpty(prhs[3])) ? arma::vec{3.5e9} : qd_mex_get_Col<double>(prhs[3], false, "center_freq");
    const arma::uword n_ut = (nrhs < 5) ? 1 : qd_mex_get_scalar<arma::uword>(prhs[4], "n_ut", 1);
    const arma::sword seed = (nrhs < 6) ? -1 : (arma::sword)qd_mex_get_seed(prhs[5], "seed");
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 7) ? nullptr : prhs[6], {}, "flags");
    const arma::vec spacing = qd_mex_layout_vec(nrhs, prhs, 7, "spacing");
    const arma::vec grid = qd_mex_layout_vec(nrhs, prhs, 8, "grid");
    const arma::vec area = qd_mex_layout_vec(nrhs, prhs, 9, "area");
    const arma::vec bs = qd_mex_layout_vec(nrhs, prhs, 10, "bs");
    const arma::vec ut = qd_mex_layout_vec(nrhs, prhs, 11, "ut");
    const arma::vec indoor = qd_mex_layout_vec(nrhs, prhs, 12, "indoor");
    const arma::vec time_grid = qd_mex_layout_vec(nrhs, prhs, 13, "time_grid");
    const arma::vec anchor = qd_mex_layout_vec(nrhs, prhs, 14, "anchor");
    const std::string method = (nrhs < 16) ? std::string() : qd_mex_get_string(prhs[15], "", "method");
    const double o2i_low = (nrhs < 17) ? NAN : qd_mex_get_scalar<double>(prhs[16], "o2i_low", NAN);
    const arma::mat ut_pos = (nrhs < 18) ? arma::mat() : qd_mex_get_Mat<double>(prhs[17], false, "ut_pos");
    const arma::mat bs_pos = (nrhs < 19) ? arma::mat() : qd_mex_get_Mat<double>(prhs[18], false, "bs_pos");
    const auto scenpar = (nrhs < 20) ? std::unordered_map<std::string, double>() : qd_mex_struct2scenpar(prhs[19], "scenpar");
    const std::vector<std::string> config_dirs = qd_mex_layout_config_dirs((nrhs < 21) ? nullptr : prhs[20]);

    std::vector<quadriga_lib::channel<double>> chan;
    arma::mat gain_dB;
    quadriga_lib::layout layout;
    arma::umat chan_ind;
    CALL_QD(chan = quadriga_lib::get_channels_tr38901(bs_array, ut_array, scenario, center_freq, n_ut, seed, flags, spacing, grid, area, bs,
                                                      ut, indoor, time_grid, anchor, method,
                                                      o2i_low, ut_pos, bs_pos, scenpar, config_dirs,
                                                      (nlhs > 1) ? &gain_dB : nullptr, (nlhs > 2) ? &layout : nullptr,
                                                      (nlhs > 3) ? &chan_ind : nullptr));

    plhs[0] = qd_mex_channel2struct(chan);
    if (nlhs > 1)
        plhs[1] = qd_mex_copy2matlab(&gain_dB);
    if (nlhs > 2)
        plhs[2] = qd_mex_layout2struct(layout);
    if (nlhs > 3)
        plhs[3] = qd_mex_layout_index_out(chan_ind);
}
