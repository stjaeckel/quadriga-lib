// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_layout.hpp"
#include "qd_helpers_channel.hpp"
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
    const std::string &los = "auto",
    const std::string &output = "taps",
    const std::string &attach = "large_scale",
    const std::string &links = "serving",
    const flag_list &flags = {},
    double o2i_low = NAN,
    double bandwidth = 0.0,
    arma::uword n_ray_max = 100,
    const double_mat &ut_pos = {},
    const std::unordered_map<std::string, double> &scenpar = {},
    const std::vector<std::string> &config_dirs = {},
    arma::mat *gain_dB = nullptr,
    layout *layout_out = nullptr,
    arma::umat *chan_ind = nullptr);
```

## Inputs:
- **`bs_array`** — BS antenna array, valid ([[arrayant]]), or one per frequency; every sector uses it, turned to the sector
  heading; `[1 or n_freq]`
- **`ut_array`** — UT antenna array, valid, or one per frequency; `[1 or n_freq]`
- **`scenario`** — `"UMa"`, `"UMi"`, `"RMa"`, `"SMa"`, `"InH_Open"`, `"InH_Mixed"`, `"InF_SL"`, `"InF_DL"`,
  `"InF_SH"`, `"InF_DH"` or `"InF_HH"`
- **`center_freq`** *(optional)* — Carrier frequencies in Hz, strictly ascending; one set of channels per frequency;
  `[n_freq]`
- **`n_ut`** *(optional)* — UTs per cell (per BS sector), or in total with the flag `"global"`; 0 = only the UTs of
  `ut_pos`, which are then required
- **`seed`** *(optional)* — Seed of the random numbers: the same seed gives the same drop and channels; -1 = a random
  seed, which `layout_out.seed` returns

Optional changes to the scenario layout (defaults in Notes). Give only the values to change; NAN keeps a default.
[[generate_layout]] describes all values:

- **`spacing`** *(optional)* — Inter-site distance in m, e.g. `200`; indoor: BS spacing in x and y
- **`grid`** *(optional)* — Rings of sites around the centre site, e.g. `0` = one site, `2` = 19 sites; the
  number of sectors as third value, e.g. `{0, NAN, 1}`; indoor: BSs in x and y
- **`area`** *(optional)* — Hall size in m, length, width, height (InH, InF)
- **`bs`** *(optional)* — BS height in m, e.g. `30`; then the mechanical downtilt and an offset of the sector
  headings in degrees
- **`ut`** *(optional)* — UT height and minimum distance to the BS in m, speed in m/s, e.g. `{NAN, NAN, 30 / 3.6}` =
  all UTs at 30 km/h; then the orientation (bank, tilt, heading) in degrees
- **`indoor`** *(optional)* — Share of the UTs in buildings, e.g. `0.5` (UMa, UMi, RMa, SMa); then the range of floors
  and the floor height

Simulation settings:

- **`time_grid`** *(optional)* — `{T, dt}` in s: snapshots at 0, dt, 2 dt, … up to T, while the UTs move; `dt`
  defaults to 1 ms, e.g. `0.1` = 101 snapshots over 100 ms; omitted = one snapshot (static channel)
- **`method`** *(optional)* — Channel model method, see [[ssf_rays]]: `"38.901"`, `"38.901_MF"`, `"38.901_LB"`,
  `"38.901_MF_LB"` (large bandwidths and arrays, TR 38.901 clause 7.6.2.2) or `"quadriga"`; `""` = `"38.901"` for one
  frequency, `"38.901_MF"` for several
- **`los`** *(optional)* — `"auto"`: LOS or NLOS as drawn from the LOS probability of the scenario; `"los"` or `"nlos"`: that state for
  all links, also of the UTs in buildings and to the other sectors, so it can change the serving sector (`"InF_HH"` is
  always LOS)
- **`output`** *(optional)* — `"taps"`: the rays of a cluster combined into taps; `"rays"`: every ray as a path, with angles
  and path gains
- **`attach`** *(optional)* — How the serving sector is chosen: `"large_scale"` (coupling gain) or `"rsrp"` (Notes)
- **`links`** *(optional)* — Which links are returned: `"serving"`, the serving sector of each UT; `"site"`, all sectors of its
  serving site; `"all"`, all BS sectors, e.g. for interference studies (Returns)
- **`flags`** *(optional)* — Options ([usage notes](cpp_api.html#sec-general-usage-notes)); default: none
  - `"nolinkgain"`: no path loss, building loss and shadow fading in the channels, so the power is that of the
    antennas and the small-scale fading; `gain_dB` and the serving sector always include them
  - `"uplink"`: the uplink, with the UT as Tx (Notes)
  - `"oxygen"`: the oxygen absorption of TR 38.901 clause 7.6.1 (52 to 68 GHz) in `gain_dB` and the serving sector
    (first frequency) and in the channels (each frequency); it is not part of the link gain, so it stays with
    `"nolinkgain"`
  - `"wrap"`: wrap-around images, as in the system-level calibration of TR 38.901; without it (`layout_out` without wrap
    vectors), each link uses the real site; the random UTs are still dropped in the cells of the site cluster; no effect
    for InH and InF
  - `"sns"`: visibility regions at the BS arrays (spatial non-stationarity at the TRP, TR 38.901 clause
    7.6.14.1.3; flag `"sns"` of [[init_link_states]]) in the channels and, with `attach` = `"rsrp"`, in the
    choice of the serving sector
  - `"global"`: `n_ut` UTs in total, uniform over all cells, as in [[generate_layout]]; without it, `n_ut` UTs in
    each cell
- **`o2i_low`** *(optional)* — Share of buildings with the low-loss model of the building penetration loss, in [0, 1];
  NAN = the TR 38.901 value (50 % in UMa and UMi); no effect for RMa and SMa (one building model); not for InH, InF
- **`bandwidth`**, **`n_ray_max`** *(optional)* — Bandwidth in Hz and upper limit of the rays per cluster of the `_LB`
  methods only (an error otherwise), from which the number of rays follows (see [[init_link_states]]); 0 = only the
  array size counts; wide bands need `output` = `"rays"`: a tap sums rays of different delays
- **`ut_pos`** *(optional)* — UTs at given positions in [m], in the layout coordinates (BS1 or the hall centre at the
  origin), e.g. a line of positions from a site. They come first (`UT1`, `UT2`, … in column order), followed by the
  `n_ut` random UTs (per cell, or in total with `"global"`); with `n_ut` = 0 there are only these. A NaN z gets the
  usual UT height (Notes); a UT within 1e-4 m of a site or of a wrap image throws; `[3, n_pos]`
- **`scenpar`** *(optional)* — Overrides of scenario parameters at all BS nodes, as in [[generate_layout]]; e.g.
  with `los` = `"los"`, `{{"GR_enabled", 1.0}, {"NumClusters", 1.0}, {"SF_sigma", 0.0}}` gives the LOS path and its
  ground reflection without shadow fading. The reflection is in the channels and the RSRP, not in the `"large_scale"`
  coupling gain
- **`config_dirs`** *(optional)* — Folders with own scenario files (`.conf`), searched before the shipped ones

## Outputs:
- **`gain_dB`** *(optional)* — Received power over transmitted power in dB, of each UT from each BS sector;
  `[n_ut_total, n_bs_node]`
  - `attach` = `"large_scale"`: the coupling gain: path loss, shadow fading, building loss and the antenna gains,
    without small-scale fading
  - `attach` = `"rsrp"`: the RSRP for a transmit power of 1, i.e. the same with the small-scale fading of the rays
  - for the first BS port, averaged over the UT ports
  - the serving sector of a UT is the column with the highest value; the SIR and SINR follow from the row of the UT
    ([[attach_terminals]], Notes)
- **`layout_out`** *(optional)* — The simulated layout: BS and UT positions, link states, pairing; see [[layout]]
- **`chan_ind`** *(optional)* — Indices of each channel, 0-based; `[4, n_channel]`:
  - row 0: BS sector, the Tx node of `layout_out` and the column of `gain_dB`
  - row 1: UT, the Rx node of `layout_out` (`UT1` = 0) and the row of `gain_dB`
  - row 2: frequency, the entry of `center_freq`
  - row 3: link, the index into the arrays of `layout_out.links` (LOS and indoor state, conf name), shared by the
    sectors of a site; [[get_link_lsp]] gives its large-scale parameters

## Returns:
- Channels as [[channel]] objects; what taps and rays hold: [[gbsm_single_link_channel]]
  - `"serving"`: one channel per UT and frequency, all UTs at the first frequency, then at the next: `chan[i_ut + i_freq * n_ut_total]`, 0-based
  - `"site"`, `"all"`: one channel per BS sector, UT and frequency; the sectors of the first UT one after the other,
    then those of the next UT, then the next frequency; `chan_ind` names the BS sector, UT, frequency and link of
    each channel
  - UTs in order: those of `ut_pos` in column order, then the drop (without `"global"`): the first `n_ut` were dropped
    in cell 0 (site BS1, sector 0), the next `n_ut` in cell 1, …; the serving sector is the one with the highest gain,
    often not the cell of the drop. The name says it too, e.g. `"BS5:0_UT11"` = site BS5, sector 0, UT 11
  - Coefficients and delays per snapshot `[n_ut_port, n_bs_port, n_tap]` (downlink; `"uplink"` swaps the first two)

## Example:
```
const auto bs = quadriga_lib::generate_antenna<double>("3gpp", 10.0, 3.5e9, {}, {4, 4, 1, 1});
const auto ut = quadriga_lib::generate_antenna<double>("xpol");

// 19 sites, 10 UTs per cell, with wrap-around (input 19, flags)
auto chan = quadriga_lib::get_channels_tr38901({bs}, {ut}, "UMa", {3.5e9}, 10, 1, {}, {}, {}, {}, {}, {},
                                               {}, "", "auto", "taps", "large_scale", "serving", "wrap");

// One site, 100 ms
auto c2 = quadriga_lib::get_channels_tr38901({bs}, {ut}, "UMi", 3.5e9, 10, 1, {}, 0, {}, {}, {}, {},
                                             0.1);

// 4 outdoor UTs on a line from the site (input 23, ut_pos)
const arma::mat P = {{50.0, 100.0, 200.0, 400.0}, {0.0, 0.0, 0.0, 0.0}, {1.5, 1.5, 1.5, 1.5}};
auto c3 = quadriga_lib::get_channels_tr38901({bs}, {ut}, "UMa", 3.5e9, 0, 1, {}, 0, {}, {}, {},
                                             {0.0}, {}, "", "auto", "taps", "large_scale", "serving",
                                             {}, NAN, 0.0, 100, P);

// The LOS path and its ground reflection (TR 38.901 clause 7.6.8) without shadow fading (input 24, scenpar)
auto c4 = quadriga_lib::get_channels_tr38901({bs}, {ut}, "UMa", 3.5e9, 0, 1, {}, 0, {}, {}, {},
                                             {0.0}, {}, "", "los", "taps", "large_scale", "serving",
                                             {}, NAN, 0.0, 100, P,
                                             {{"GR_enabled", 1.0}, {"NumClusters", 1.0}, {"SF_sigma", 0.0}});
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
  with `"global"`, `n_ut` plus the UTs of `ut_pos`);
  with the wrap-around, the outer cells see the interference of a large network, also with one site
- **Serving sector**: the BS sector with the highest coupling gain (`"large_scale"`, TR 38.901 Table 7.8-1) or RSRP
  (`"rsrp"`, Table 7.8-2) at the first frequency, with its arrays and the first BS port with non-zero weights (no beam selection),
  see [[attach_terminals]]. `links` = `"all"` generates the rays of all links once; the others generate only those to
  the serving sites, and with `"rsrp"` the attachment first generates the rays of all links in batches and discards
  them: about 1/n_site more ray generation than `"all"` (5 % with 19 sites), while only the rays to the serving
  sites are held
- **UTs at given positions** get the drop rules of the site with the nearest wrap image:
  - indoor or car state from the O2I fields at their position with the `indoor` share, floor, heading, speed and
    direction
  - height: a finite z is used as given (in a building: its floor, which must be at most 1000); NaN = the `ut` height
    if given, else that of the scenario (in a building: a drawn floor)
  - no minimum distance (`ut` entry 1 applies to the random UTs only) and no drop area
  - they move with `time_grid` like dropped UTs; `ut` = `{NAN, NAN, 0}` keeps them still
  - the random UTs follow with names after them, so placing UTs changes their heading, direction and floor
- **Time evolution**: the UTs move from their drop position along their direction at their speed; delays and angles of
  the clusters stay, the phases follow the motion (mobility `"phase"` of [[get_channels_from_rays]]; `"quadriga"`:
  `"drift"`, with fixed scatterers)
- **Several frequencies**: by default, the clusters come from the same random values at all frequencies, scaled by the
  spreads of each frequency (method `"38.901_MF"`, TR 38.901 clause 7.6.5)
- **Arrays per frequency**: one array is used unchanged at all frequencies (element positions in metres; a grip array
  holds the loss of its own band); one array per frequency sets each band, as [[set_antenna]] with `center_freq`
- **Uplink**: the transposed downlink (reciprocal channel, the same Doppler shift), with the two ends swapped in all
  members and the name; `chan_ind` and `gain_dB` keep the downlink meaning. This is the uplink of a TDD system; for FDD,
  add the uplink frequency to `center_freq`
- **Large-scale parameters per channel**: `get_link_lsp(*layout_out).tube(chan_ind(3, c), chan_ind(2, c))` holds the 8
  values of channel `c`; its LOS state is `layout_out->links.los[chan_ind(3, c)]` (1 = LOS; a UT in a building uses
  the `*_LOS_O2I` conf, which has no LOS ray: [[get_link_lsp]] gives KF = 1e-10)
- **Memory**: about 90 kB per snapshot for the 57 UTs of the default UMa drop with 2 × 2 ports (16 to 25 taps);
  `links` = `"all"` multiplies it by the number of BS sectors; `"site"` by the sectors per site (3)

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
    const double_list &ut_in, const double_list &indoor_in, const double_list &time_grid_in, const std::string &method, const std::string &los,
    const std::string &output, const std::string &attach, const std::string &links, const flag_list &flags, double o2i_low,
    double bandwidth, arma::uword n_ray_max, const double_mat &ut_pos_in, const std::unordered_map<std::string, double> &scenpar,
    const std::vector<std::string> &config_dirs, arma::mat *gain_dB, layout *layout_out, arma::umat *chan_ind)
{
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
    if (los != "auto" && los != "los" && los != "nlos")
        throw std::invalid_argument("Input 'los' must be 'auto', 'los' or 'nlos'.");
    if (output != "taps" && output != "rays")
        throw std::invalid_argument("Input 'output' must be 'taps' or 'rays'.");
    if (attach != "large_scale" && attach != "rsrp")
        throw std::invalid_argument("Input 'attach' must be 'large_scale' or 'rsrp'.");
    if (links != "serving" && links != "site" && links != "all")
        throw std::invalid_argument("Input 'links' must be 'serving', 'site' or 'all'.");
    flags.check({"nolinkgain", "uplink", "oxygen", "wrap", "sns", "global"});
    const bool nolinkgain = flags.has("nolinkgain"), uplink = flags.has("uplink"), oxygen = flags.has("oxygen"), wrap = flags.has("wrap");
    const bool sns = flags.has("sns"), global = flags.has("global");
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
    if (scenario == "InF_HH" && los == "nlos")
        throw std::invalid_argument("Input 'los' cannot be 'nlos' for 'InF_HH', which is always LOS.");

    layout L = generate_layout(scenario, n_ut, center_freq, spacing, grid, area, bs, ut, indoor, {}, scenpar, global ? flag_list("global") : flag_list(), seed, ut_pos_in);
    if (!wrap) // The drop is in the wrapped cluster, the links use the real sites
        L.wrap.reset();
    for (const auto &[a, rx] : {std::make_pair(&bs_array, false), std::make_pair(&ut_array, true)})
        if (a->size() == 1) // One array for all bands
            set_antenna(L, (*a)[0], qd_flags({{"rx", rx}}));
        else
            for (arma::uword k = 0; k < center_freq.n_elem; ++k)
                set_antenna(L, (*a)[k], qd_flags({{"rx", rx}}), {}, center_freq[k]);
    const std::string m = !method.empty() ? method : (center_freq.n_elem > 1 ? "38.901_MF" : "38.901");
    init_link_states(L, m, std::isnan(o2i_low) ? arma::vec() : arma::vec{o2i_low}, sns ? flag_list("sns") : flag_list(), 2.0e9,
                     bandwidth, n_ray_max, "", -1, config_dirs);
    if (los != "auto")
    {
        L.links.los.fill(los == "los" ? 1 : 0);
        qd_layout::update_link_confs(L);
    }

    // Serving sector of each UT; "all" generates the rays of all links once (for the attachment and the channels), else
    // "rsrp" generates its own in batches and the channels need the pairs of the serving site and the rays to it
    const bool all = links == "all";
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
    const arma::uvec node = attach_terminals(L, attach, rays, 0, i_tx_port, qd_flags({{"oxygen", oxygen}}), &site, &g);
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

    std::vector<channel<double>> out = get_channels_from_rays(L, rays, sel, links == "serving" ? node : arma::uvec(), times, output, "auto", 0.5,
                                                              qd_flags({{"oxygen", oxygen}, {"nolinkgain", nolinkgain}}), chan_ind);
    if (chan_ind != nullptr) // Row 3: the link of the site of the BS sector and the UT; each UT has one segment, so one link per pair
    {
        size_t n_site = 0, n_term = 0;
        const std::vector<size_t> site_of = qd_layout::site_of_node(L.tx, &n_site), term_of = qd_layout::site_of_node(L.rx, &n_term);
        std::vector<arma::uword> link(n_site * n_term, K.n_link());
        for (arma::uword l = 0; l < K.n_link(); ++l)
        {
            if (K.i_segment[l] != 0)
                throw std::logic_error("A UT of the scenario layout has more than one segment.");
            link[K.i_tx[l] * n_term + K.i_rx[l]] = l;
        }
        arma::umat &ci = *chan_ind;
        ci.insert_rows(3, 1);
        for (arma::uword c = 0; c < ci.n_cols; ++c)
            ci(3, c) = link[site_of[ci(0, c)] * n_term + term_of[ci(1, c)]];
    }
    if (uplink)
        for (auto &c : out)
            channel_reverse(c);
    if (gain_dB != nullptr)
        *gain_dB = std::move(g);
    if (layout_out != nullptr)
        *layout_out = std::move(L);
    return out;
}
