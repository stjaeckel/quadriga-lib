// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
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
    scenario, center_freq, n_ut, seed, spacing, grid, area, bs, ut, indoor, time_grid, method, ...
    los, output, attach, links, flags, o2i_low, bandwidth, n_ray_max, ...
    ut_pos, scenpar, config_dirs );
```

## Inputs:
- **`bs_array`** — BS antenna array, struct, fields in [[arrayant]], or a struct array with one per frequency; every
  sector uses it, turned to the sector heading
- **`ut_array`** — UT antenna array, struct, or a struct array with one per frequency
- **`scenario`** — `'UMa'`, `'UMi'`, `'RMa'`, `'SMa'`, `'InH_Open'`, `'InH_Mixed'`, `'InF_SL'`, `'InF_DL'`,
  `'InF_SH'`, `'InF_DH'` or `'InF_HH'`
- **`center_freq`** — Carrier frequencies in Hz, strictly ascending; one set of channels per frequency; default: 3.5e9;
  `[n_freq]`
- **`n_ut`** — UTs per cell (per BS sector), or in total with the flag `'global'`; 0 = only the UTs of `ut_pos`, which
  are then required; default: 1
- **`seed`** — Seed of the random numbers: the same seed gives the same drop and channels; -1 = a random seed,
  which `layout.seed` returns; default: -1

Optional changes to the scenario layout (defaults in Notes). Give only the values to change; NaN keeps a default.
[[generate_layout]] describes all values:

- **`spacing`** — Inter-site distance in m, e.g. `200`; indoor: BS spacing in x and y; default: `[]`
- **`grid`** — Rings of sites around the centre site, e.g. `0` = one site, `2` = 19 sites; the
  number of sectors as third value, e.g. `[0, NaN, 1]`; indoor: BSs in x and y; default: `[]`
- **`area`** — Hall size in m, length, width, height (InH, InF); default: `[]`
- **`bs`** — BS height in m, e.g. `30`; then the mechanical downtilt and an offset of the sector
  headings in degrees; default: `[]`
- **`ut`** — UT height and minimum distance to the BS in m, speed in m/s, e.g. `[NaN, NaN, 30 / 3.6]` =
  all UTs at 30 km/h; then the orientation (bank, tilt, heading) in degrees; default: `[]`
- **`indoor`** — Share of the UTs in buildings, e.g. `0.5` (UMa, UMi, RMa, SMa); then the range of floors
  and the floor height; default: `[]`

Simulation settings:

- **`time_grid`** — `[T, dt]` in s: snapshots at 0, dt, 2 dt, … up to T, while the UTs move; `dt`
  defaults to 1 ms, e.g. `0.1` = 101 snapshots over 100 ms; `[]` = one snapshot (static channel); default: `[]`
- **`method`** — Channel model method, see [[ssf_rays]]: `'38.901'`, `'38.901_MF'`, `'38.901_LB'`, `'38.901_MF_LB'`
  (large bandwidths and arrays, TR 38.901 clause 7.6.2.2) or `'quadriga'`; `''` = `'38.901'` for one frequency,
  `'38.901_MF'` for several; default: `''`
- **`los`** — `'auto'`: LOS or NLOS as drawn from the LOS probability of the scenario; `'los'` or `'nlos'`: that state for
  all links, also of the UTs in buildings and to the other sectors, so it can change the serving sector (`'InF_HH'` is
  always LOS); default: `'auto'`
- **`output`** — `'taps'`: the rays of a cluster combined into taps; `'rays'`: every ray as a path, with angles
  and path gains; default: `'taps'`
- **`attach`** — How the serving sector is chosen: `'large_scale'` (coupling gain) or `'rsrp'` (Notes); default: `'large_scale'`
- **`links`** — Which links are returned: `'serving'`, the serving sector of each UT; `'site'`, all sectors of its
  serving site; `'all'`, all BS sectors, e.g. for interference studies (Outputs); default: `'serving'`
- **`flags`** — Options, a char array or a cell array of char arrays ([usage
  notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'nolinkgain'`: no path loss, building loss and shadow fading in the channels, so the power is that of the
    antennas and the small-scale fading; `gain_dB` and the serving sector always include them
  - `'uplink'`: the uplink, with the UT as Tx (Notes)
  - `'oxygen'`: the oxygen absorption of TR 38.901 clause 7.6.1 (52 to 68 GHz) in `gain_dB` and the serving sector
    (first frequency) and in the channels (each frequency); it is not part of the link gain, so it stays with
    `'nolinkgain'`
  - `'wrap'`: wrap-around images, as in the system-level calibration of TR 38.901; without it (`layout` without wrap
    vectors), each link uses the real site; the random UTs are still dropped in the cells of the site cluster; no effect
    for InH and InF
  - `'sns'`: visibility regions at the BS arrays (spatial non-stationarity at the TRP, TR 38.901 clause 7.6.14.1.3; flag
    `'sns'` of [[init_link_states]]) in the channels and, with `attach` = `'rsrp'`, in the choice of the serving sector
  - `'global'`: `n_ut` UTs in total, uniform over all cells, as in [[generate_layout]]; without it, `n_ut` UTs in
    each cell
- **`o2i_low`** — Share of buildings with the low-loss model of the building penetration loss, in [0, 1];
  NaN = the TR 38.901 value (50 % in UMa and UMi); no effect for RMa and SMa (one building model); not for InH, InF;
  default: NaN
- **`bandwidth`**, **`n_ray_max`** — Bandwidth in Hz and upper limit of the rays per cluster of the `_LB` methods only (an error otherwise), from which the number of rays follows (see [[init_link_states]]); 0 = only the
  array size counts; wide bands need `output` = `'rays'`: a tap sums rays of different delays; default: 0, 100
- **`ut_pos`** — UTs at given positions in [m], in the layout coordinates (BS1 or the hall centre at the origin), e.g. a
  line of positions from a site. They come first (`UT1`, `UT2`, … in column order), followed by the `n_ut` random UTs
  (per cell, or in total with `'global'`); with `n_ut` = 0 there are only these. A NaN z gets the usual UT height
  (Notes); a UT within 1e-4 m of a site or of a wrap image raises an error; `[3, n_pos]`; default: `[]`
- **`scenpar`** — Struct of overrides of scenario parameters at all BS nodes, as in [[generate_layout]]; e.g. with
  `los` = `'los'`, `struct('GR_enabled', 1, 'NumClusters', 1, 'SF_sigma', 0)` gives the LOS path and its ground
  reflection without shadow fading. The reflection is in the channels and the RSRP, not in the `'large_scale'`
  coupling gain; default: `[]`
- **`config_dirs`** — Folders with own scenario files (`.conf`), searched before the shipped ones; default: `{}`

## Outputs:
- **`chan`** — Channels as struct array, fields in [[channel]]; what taps and rays hold: [[gbsm_single_link_channel]]
  - `'serving'`: one channel per UT and frequency, all UTs at the first frequency, then at the next: `chan(i_ut + (i_freq - 1) * n_ut_total)`, 1-based
  - `'site'`, `'all'`: one channel per BS sector, UT and frequency; the sectors of the first UT one after the other,
    then those of the next UT, then the next frequency; `chan_ind` names the BS sector, UT, frequency and link of
    each channel
  - UTs in order: those of `ut_pos` in column order, then the drop (without `'global'`): the first `n_ut` were dropped
    in cell 1 (site BS1, sector 0), the next `n_ut` in cell 2, …; the serving sector is the one with the highest gain,
    often not the cell of the drop. The name says it too, e.g. `'BS5:0_UT11'` = site BS5, sector 0, UT 11
  - Coefficients and delays `[n_ut_port, n_bs_port, n_tap, n_snap]` (downlink; `'uplink'` swaps the first two)
- **`gain_dB`** — Received power over transmitted power in dB, of each UT from each BS sector;
  `[n_ut_total, n_bs_node]`
  - `attach` = `'large_scale'`: the coupling gain: path loss, shadow fading, building loss and the antenna gains,
    without small-scale fading
  - `attach` = `'rsrp'`: the RSRP for a transmit power of 1, i.e. the same with the small-scale fading of the rays
  - for the first BS port, averaged over the UT ports
  - the serving sector of a UT is the column with the highest value; the SIR and SINR follow from the row of the UT
    ([[attach_terminals]], Notes)
- **`layout`** — The simulated layout: BS and UT positions, link states, pairing; fields in [[layout]]
- **`chan_ind`** — Indices of each channel, 1-based; uint64; `[4, n_channel]`:
  - row 1: BS sector, the Tx node of `layout` and the column of `gain_dB`
  - row 2: UT, the Rx node of `layout` (`UT1` = 1) and the row of `gain_dB`
  - row 3: frequency, the entry of `center_freq`
  - row 4: link, the index into the arrays of `layout.links` (LOS and indoor state, conf name), shared by the
    sectors of a site; [[get_link_lsp]] gives its large-scale parameters

## Example:
```
bs = quadriga_lib.generate_antenna( '3gpp', 10, 3.5e9, [], [4, 4, 1, 1] );
ut = quadriga_lib.generate_antenna( 'xpol' );

% 19 sites
chan = quadriga_lib.get_channels_tr38901( bs, ut, 'UMa', 3.5e9, 10, 1 );

% One site, 100 ms
chan = quadriga_lib.get_channels_tr38901( bs, ut, 'UMi', 3.5e9, 10, 1, [], 0, [], [], [], [], 0.1 );

% 4 outdoor UTs on a line from the site (input 23, ut_pos)
P = [ 50, 100, 200, 400; 0, 0, 0, 0; 1.5, 1.5, 1.5, 1.5 ];
chan = quadriga_lib.get_channels_tr38901( bs, ut, 'UMa', 3.5e9, 0, 1, [], 0, [], [], [], 0, [], '', ...
    [], [], [], [], [], [], [], [], P );

% The LOS path and its ground reflection (TR 38.901 clause 7.6.8) without shadow fading (input 24, scenpar)
sp = struct( 'GR_enabled', 1, 'NumClusters', 1, 'SF_sigma', 0 );
chan = quadriga_lib.get_channels_tr38901( bs, ut, 'UMa', 3.5e9, 0, 1, [], 0, [], [], [], 0, [], '', ...
    'los', [], [], [], [], [], [], [], P, sp );
```

## Notes:
- **Scenario defaults** (TR 38.901 Tables 7.2-1 to 7.2-5 and 7.8-7); the UTs are at 1.5 m (InH 1 m, InF_HH 3 m),
  in buildings on their floor:

  | Scenario | BS layout | BS height | UTs indoors | UT speed |
  | --- | --- | --- | --- | --- |
  | UMa | 19 sites × 3 sectors, ISD 500 m, wrap-around | 25 m | 80 % | 3 km/h |
  | UMi | 19 sites × 3 sectors, ISD 200 m, wrap-around | 10 m | 80 % | 3 km/h |
  | RMa | 19 sites × 3 sectors, ISD 1732 m, wrap-around | 35 m | 50 %, the others in cars | 3 km/h, cars 40 km/h |
  | SMa | 19 sites × 3 sectors, ISD 1299 m, wrap-around | 35 m | 80 %, the others in cars | 3 km/h, cars 40 km/h |
  | InH_Open, InH_Mixed | Hall 120 × 50 m, 12 BSs 20 m apart | 3 m | all | 3 km/h |
  | InF_SL, InF_DH | Hall 120 × 60 × 10 m, 18 BSs 20 m apart | 1.5 m (SL), 8 m (DH) | all | 3 km/h |
  | InF_DL, InF_SH, InF_HH | Hall 300 × 150 × 10 m, 18 BSs 50 m apart | 1.5 m (DL), 8 m (SH, HH) | all | 3 km/h |

  `n_ut` UTs are dropped in each cell (`n_ut_total` = `n_ut` × the number of BS sectors, plus the UTs of `ut_pos`;
  with `'global'`, `n_ut` plus the UTs of `ut_pos`);
  with the wrap-around, the outer cells see the interference of a large network, also with one site
- **Serving sector**: the BS sector with the highest coupling gain (`'large_scale'`, TR 38.901 Table 7.8-1) or RSRP
  (`'rsrp'`, Table 7.8-2) at the first frequency, with its arrays and the first BS port with non-zero weights (no beam selection),
  see [[attach_terminals]]. `links` = `'all'` generates the rays of all links once; the others generate only those to
  the serving sites, and with `'rsrp'` the attachment first generates the rays of all links in batches and discards
  them: about 1/n_site more ray generation than `'all'` (5 % with 19 sites), while only the rays to the serving
  sites are held
- **UTs at given positions** get the drop rules of the site with the nearest wrap image:
  - indoor or car state from the O2I fields at their position with the `indoor` share, floor, heading, speed and
    direction
  - height: a finite z is used as given (in a building: its floor, which must be at most 1000); NaN = the `ut` height
    if given, else that of the scenario (in a building: a drawn floor)
  - no minimum distance (`ut` entry 1 applies to the random UTs only) and no drop area
  - they move with `time_grid` like dropped UTs; `ut` = `[NaN, NaN, 0]` keeps them still
  - the random UTs follow with names after them, so placing UTs changes their heading, direction and floor
- **Time evolution**: the UTs move from their drop position along their direction at their speed; delays and angles of
  the clusters stay, the phases follow the motion (mobility `'phase'` of [[get_channels_from_rays]]; `'quadriga'`:
  `'drift'`, with fixed scatterers)
- **Several frequencies**: by default, the clusters come from the same random values at all frequencies, scaled by the
  spreads of each frequency (method `'38.901_MF'`, TR 38.901 clause 7.6.5)
- **Arrays per frequency**: one array is used unchanged at all frequencies (element positions in metres; a grip array
  holds the loss of its own band); one array per frequency sets each band, as [[set_antenna]] with `center_freq`
- **Uplink**: the transposed downlink (reciprocal channel, the same Doppler shift), with the two ends swapped in all
  members and the name; `chan_ind` and `gain_dB` keep the downlink meaning. This is the uplink of a TDD system; for FDD,
  add the uplink frequency to `center_freq`
- **Large-scale parameters per channel**: `quadriga_lib.get_link_lsp(layout)` at row `chan_ind(4, c)` and column
  `chan_ind(3, c)`; the LOS state is `layout.links.los(chan_ind(4, c))` (1 = LOS; a UT in a building uses the
  `*_LOS_O2I` conf, which has no LOS ray: [[get_link_lsp]] gives KF = 1e-10)
- **Memory**: about 90 kB per snapshot for the 57 UTs of the default UMa drop with 2 × 2 ports (16 to 25 taps);
  `links` = `'all'` multiplies it by the number of BS sectors; `'site'` by the sectors per site (3)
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
    if (nrhs < 3 || nrhs > 25)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 4)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const auto bs_array = qd_mex_struct2arrayant_multi(prhs[0], false, false, "bs_array"); // One struct or one per frequency
    const auto ut_array = qd_mex_struct2arrayant_multi(prhs[1], false, false, "ut_array");
    const std::string scenario = qd_mex_get_string(prhs[2], "", "scenario");
    const arma::vec center_freq = (nrhs < 4 || mxIsEmpty(prhs[3])) ? arma::vec{3.5e9} : qd_mex_get_Col<double>(prhs[3], false, "center_freq");
    const arma::uword n_ut = (nrhs < 5) ? 1 : qd_mex_get_scalar<arma::uword>(prhs[4], "n_ut", 1);
    const arma::sword seed = (nrhs < 6) ? -1 : (arma::sword)qd_mex_get_seed(prhs[5], "seed");
    const arma::vec spacing = qd_mex_layout_vec(nrhs, prhs, 6, "spacing");
    const arma::vec grid = qd_mex_layout_vec(nrhs, prhs, 7, "grid");
    const arma::vec area = qd_mex_layout_vec(nrhs, prhs, 8, "area");
    const arma::vec bs = qd_mex_layout_vec(nrhs, prhs, 9, "bs");
    const arma::vec ut = qd_mex_layout_vec(nrhs, prhs, 10, "ut");
    const arma::vec indoor = qd_mex_layout_vec(nrhs, prhs, 11, "indoor");
    const arma::vec time_grid = qd_mex_layout_vec(nrhs, prhs, 12, "time_grid");
    const std::string method = (nrhs < 14) ? std::string() : qd_mex_get_string(prhs[13], "", "method");
    const std::string los = (nrhs < 15) ? std::string("auto") : qd_mex_get_string(prhs[14], "auto", "los");
    const std::string output = (nrhs < 16) ? std::string("taps") : qd_mex_get_string(prhs[15], "taps", "output");
    const std::string attach = (nrhs < 17) ? std::string("large_scale") : qd_mex_get_string(prhs[16], "large_scale", "attach");
    const std::string links = (nrhs < 18) ? std::string("serving") : qd_mex_get_string(prhs[17], "serving", "links");
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 19) ? nullptr : prhs[18], {}, "flags");
    const double o2i_low = (nrhs < 20) ? NAN : qd_mex_get_scalar<double>(prhs[19], "o2i_low", NAN);
    const double bandwidth = (nrhs < 21) ? 0.0 : qd_mex_get_scalar<double>(prhs[20], "bandwidth", 0.0);
    const arma::uword n_ray_max = (nrhs < 22) ? 100 : qd_mex_get_scalar<arma::uword>(prhs[21], "n_ray_max", 100);
    const arma::mat ut_pos = (nrhs < 23) ? arma::mat() : qd_mex_get_Mat<double>(prhs[22], false, "ut_pos");
    const auto scenpar = (nrhs < 24) ? std::unordered_map<std::string, double>() : qd_mex_struct2scenpar(prhs[23], "scenpar");
    const std::vector<std::string> config_dirs = qd_mex_layout_config_dirs((nrhs < 25) ? nullptr : prhs[24]);

    std::vector<quadriga_lib::channel<double>> chan;
    arma::mat gain_dB;
    quadriga_lib::layout layout;
    arma::umat chan_ind;
    CALL_QD(chan = quadriga_lib::get_channels_tr38901(bs_array, ut_array, scenario, center_freq, n_ut, seed, spacing, grid, area, bs, ut,
                                                      indoor, time_grid, method, los, output, attach, links, flags, o2i_low,
                                                      bandwidth, n_ray_max, ut_pos, scenpar, config_dirs,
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
