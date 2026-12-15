// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_lib.hpp"
#include "ieee_channel_model_functions.hpp"
#include "qd_helpers_shared.hpp"
#include "qd_helpers_arrayant.hpp"
#include "qd_helpers_channel.hpp"

/*!SECTION
Channel generators
SECTION!*/

/*!MD
# get_channels_ieee_indoor
Generate the channels of the IEEE 802.11 indoor models in one call

- Returns the channels of the IEEE 802.11 indoor models A to F between stations and access points with given
  antenna arrays, by default one per station to its serving access point.
- Access points (AP) and stations (STA) are the BS and UT of the 3GPP functions.
- The model is two-dimensional: all paths and the motion lie in the horizontal plane and the arrays are evaluated at
  zero elevation; the path loss uses the 3D distance.
- TGn defines the models; TGac adds several users and shorter tap spacings, TGah the floor loss below 1 GHz and TGax
  the floor loss above 1 GHz and the wall loss.
- The outputs are like those of [[get_channels_tr38901]], so the same code processes both models.

## Declaration:
```
std::vector<channel<double>> quadriga_lib::get_channels_ieee_indoor(
    const arrayant<double> &ap_array,
    const arrayant<double> &sta_array,
    const std::string &channel_type,
    double center_freq = 5.25e9,
    arma::uword n_sta = 1,
    arma::sword seed = -1,
    const flag_list &flags = {},
    double tap_spacing = 10.0e-9,
    arma::uword n_subpath = 20,
    const double_mat &n_floors = {},
    const double_mat &n_walls = {},
    const double_list &time_grid = {},
    const double_list &doppler = {},
    const double_mat &sta_pos = {},
    const double_mat &ap_pos = {},
    const double_mat &sta_angles_deg = {},
    const double_list &modelpar = {},
    arma::mat *gain_dB = nullptr,
    arma::umat *chan_ind = nullptr);
```

## Inputs:
- **`ap_array`** — AP antenna array, valid ([[arrayant]]); all APs use it
- **`sta_array`** — STA antenna array, valid
- **`channel_type`** — TGn model and its environment: `"A"` flat fading, one tap, for stress tests only;
  `"B"` residential, 15 ns rms delay spread; `"C"` residential or small office, 30 ns; `"D"` typical
  office, 50 ns; `"E"` large office, 100 ns; `"F"` large space, indoors and outdoors, 150 ns
- **`center_freq`** *(optional)* — Carrier frequency in Hz, finite, above 100 MHz; below 1 GHz the TGah values apply
- **`n_sta`** *(optional)* — STAs placed at each AP (Notes), after those of `sta_pos`; 0 = only those of `sta_pos`
- **`seed`** *(optional)* — Seed of the random numbers; the same seed gives the same channels on all platforms;
  -1 = the system random device
- **`flags`** *(optional)* — Options ([usage notes](cpp_api.html#sec-general-usage-notes)), see **Flags** under Notes;
  default: none
- **`tap_spacing`** *(optional)* — Tap spacing in s, 10 ns divided by a power of 2; below 10 ns, the taps are
  interpolated (TGac)
- **`n_subpath`** *(optional)* — Sub-paths per tap, >= 1

Per STA or link; one value for all, `[n_sta_total]` or `[n_sta_total, n_ap]`:

- **`n_floors`** *(optional)* — Floors between AP and STA, whole numbers 0 to 4; empty = 0
- **`n_walls`** *(optional)* — Walls between AP and STA (TGax), whole numbers >= 0; empty = 0

Simulation settings:

- **`time_grid`** *(optional)* — Time steps; omitted = one snapshot; `[observation_time, update_interval]`:
  - `observation_time`: duration in s, >= 0
  - `update_interval`: time between snapshots in s, > 0; default: 1 ms
- **`doppler`** *(optional)* — Motion and modulation; omitted or NaN values keep the TGn value;
  `[speed_sta, speed_env, speed_vehicle, mains_freq]`:
  - `speed_sta`: STA speed in m/s, along its heading; default: 0
  - `speed_env`: speed of the environment in m/s; TGn: 0.333 m/s (1.2 km/h); TGac: 0.0247 m/s (0.089 km/h)
  - `speed_vehicle`: speed of the vehicle in model F in m/s; default: 11.1 m/s (40 km/h); 0 = off
  - `mains_freq`: mains frequency of the fluorescent light in models D and E in Hz; default: 50 Hz; 0 = off

Placement; columns of `sta_pos` and `sta_angles_deg` belong together:

- **`sta_pos`** *(optional)* — STAs at given positions in m, e.g. the `ut_pos` of [[get_channels_tr38901]];
  they come first (`STA1`, `STA2`, … in column order; with `n_sta` = 0 only these);
  a missing or NaN z = 3 m per floor above the first AP;
  `[2 or 3, n_pos]`, one position also `[1, 3]`
- **`ap_pos`** *(optional)* — AP positions in m; a missing or NaN z = 0; empty = one AP at the origin;
  `[2 or 3, n_ap]` or `[1, 3]`
- **`sta_angles_deg`** *(optional)* — Angles of the STAs of `sta_pos` in degrees; omitted rows or NaN keep the
  default (Notes); `[heading, aod_nlos_offset, aoa_nlos_offset]`, `[1 to 3, n_pos]`:
  - `heading`: where the STA faces; default: it sees its nearest AP at the cluster-1 AoA plus the TGac offset
  - `aod_nlos_offset`: added to the AoDs of the NLOS clusters; default: TGac
  - `aoa_nlos_offset`: added to the AoAs of the NLOS clusters; default: TGac

Model overrides; omitted values or NaN keep the model default (Notes):

- **`modelpar`** *(optional)* — `[kf_dB, xpr_nlos_dB, xpr_los_dB, sf_los_dB, sf_nlos_dB, d_bp, wall_loss_dB]`:
  - `kf_dB`: Ricean K-factor of the first tap of LOS links in dB; -Inf or Inf leaves the LOS path or the first
    NLOS tap without power, and a path without power is not returned
  - `xpr_nlos_dB`: cross-polarization ratio of the NLOS paths in dB; Inf: no cross-polar power
  - `xpr_los_dB`: cross-polarization ratio of the LOS path in dB; Inf: no cross-polar power
  - `sf_los_dB`, `sf_nlos_dB`: standard deviation of the shadow fading of LOS and NLOS links in dB, >= 0
  - `d_bp`: breakpoint distance in m, > 0
  - `wall_loss_dB`: loss of one wall in dB; TGax: 5 (residential, default) or 7 (enterprise)

## Outputs:
- **`gain_dB`** *(optional)* — Coupling gain of each STA from each AP in dB: path loss, floor and wall loss, shadow
  fading and the gains of a LOS path through both arrays (first AP port with non-zero weights, averaged over the STA
  ports), without small-scale fading; the serving AP of a STA is the column with the highest value;
  `[n_sta_total, n_ap]`
- **`chan_ind`** *(optional)* — Indices of each channel, 0-based, as [[get_channels_tr38901]]; `[5, n_channel]`:
  - row 0: AP, the column of `gain_dB`
  - row 1: STA, the row of `gain_dB`
  - row 2: frequency, always 0
  - row 3: link, `i_sta * n_ap + i_ap`
  - row 4: serving AP of the STA

## Returns:
- Channels as [[channel]] objects:
  - by default: one per STA, to its serving AP, `chan[i_sta]`
  - with `"all"`: one per AP and STA; all APs of the first STA, then those of the next STA
  - STAs in order: those of `sta_pos`, then the `n_sta` of AP 1, those of AP 2, …; names `"AP<j>_STA<i>"`
    (from 1; uplink `"STA<i>_AP<j>"`)
  - per snapshot `coeff` and `delay` `[n_sta_port, n_ap_port, n_path]` (downlink; `"uplink"` swaps the first two)
    and `path_gain` `[n_path]`: path loss, shadow fading and tap power without antennas; its mean over
    the snapshots is the power of the model

## Example:
```
const auto ap = quadriga_lib::generate_antenna<double>("xpol");
const auto sta = quadriga_lib::generate_antenna<double>("xpol");

// TGn model D, one STA
auto c1 = quadriga_lib::get_channels_ieee_indoor(ap, sta, "D");

// TGac: 4 STAs with the TGac offsets, 100 ms, TGac environment speed
auto c2 = quadriga_lib::get_channels_ieee_indoor(ap, sta, "D", 5.25e9, 4, 1, {}, 10.0e-9, 20, {}, {},
    {0.1}, {0.0, 0.089 / 3.6});

// Two APs and three STAs at given positions, channels to both APs, for calc_capacity
const arma::mat AP = {{-5.0, 5.0}, {0.0, 0.0}, {3.0, 3.0}};
const arma::mat STA = {{-8.0, 0.0, 8.0}, {2.0, 2.0, 2.0}, {1.0, 1.0, 1.0}};
arma::mat gain_dB;
arma::umat chan_ind;
auto c3 = quadriga_lib::get_channels_ieee_indoor(ap, sta, "D", 5.25e9, 0, 1, "all", 10.0e-9, 20, {}, {},
    {}, {}, STA, AP, {}, {}, &gain_dB, &chan_ind);

// TGax residential scenario: model D fading with the path loss of model B, all links NLOS, 5 dB walls
auto c4 = quadriga_lib::get_channels_ieee_indoor(ap, sta, "D", 5.0e9, 0, 1, "nlos", 10.0e-9, 20, {}, 2.0,
    {}, {}, STA, AP, {}, {NAN, NAN, NAN, NAN, 4.0, 5.0});
```

## Notes:
- **Flags** (input `flags`):

  | Flag | Effect |
  | --- | --- |
  | all | Returns the channels to all APs, not only to the serving AP. |
  | uplink | Returns the uplink, with the STA as Tx (Notes). |
  | los | Sets all links to LOS, also beyond the breakpoint and on other floors. |
  | nlos | Sets all links to NLOS; not together with `"los"`. |
  | nolinkgain | Leaves path loss, floor and wall loss and shadow fading out of the channels; `gain_dB` keeps them. |

- **Model defaults** (TGn Tables I and II; below 1 GHz both shadow fading values are 1 dB lower, TGah); XPR NLOS
  3 dB, XPR LOS 10 dB, LOS shadow fading 3 dB for all models:

  | Model | A | B | C | D | E | F |
  | --- | --- | --- | --- | --- | --- | --- |
  | KF in dB | 0 | 0 | 0 | 3 | 6 | 6 |
  | Breakpoint distance in m | 5 | 5 | 5 | 10 | 20 | 30 |
  | NLOS shadow fading in dB | 4 | 4 | 5 | 5 | 6 | 6 |

- **Placed STAs** (`n_sta`) stand 4.99 m horizontally from their AP, 3 m higher per floor:
  - in the direction of the cluster-1 AoD plus the TGac LOS AoD offset
  - facing so that they see the AP at the cluster-1 AoA plus the TGac LOS AoA offset
  - one STA in total gets no offsets (TGn); several get the TGac offsets in STA order, also for their NLOS clusters
- **LOS** per link: below the breakpoint distance (3D distance) on the same floor, or by flag:
  - the shadow-fading STD follows the LOS state of the link (TGah and TGax tie it to the distance before or after the
    breakpoint)
  - the K-factor splits the power of the first tap between the LOS path and the first NLOS cluster (TGn eq. (3));
    TGn clause 4.1 would add the LOS power on top
- **Path loss** in dB at the 3D distance $d$, below and beyond the breakpoint distance $d_\mathrm{BP}$:

  $$PL = 20 \log_{10}(4\pi f_c / c) + 20 \log_{10} d$$

  $$PL = 20 \log_{10}(4\pi f_c / c) + 20 \log_{10} d_\mathrm{BP} + 35 \log_{10}(d / d_\mathrm{BP})$$

  - plus the floor loss: TGah (IEEE 802.11-11/0968r4) Table 3 below 1 GHz, at all distances and for all models; TGax
    (IEEE 802.11-14/0882r4) clause 3.1.1 above
  - plus `n_walls` times `wall_loss_dB` at all frequencies (TGax)
  - below 1 GHz on another floor, the TGah floor values replace the shadow fading, also the overrides `sf_los_dB` and
    `sf_nlos_dB`
- **Time evolution**:
  - each sub-path turns with the Doppler shift of the STA motion plus a random environment Doppler (bell-shaped
    spectrum, TGn)
  - the STA moves along its heading; moving toward the AP or a scatterer gives a positive Doppler shift, as
    [[get_channels_spherical]]
  - models D and E modulate three taps with the fluorescent light, also in a single snapshot (at a random phase);
    model F adds a vehicle reflection to one tap
- **Several APs**: each link has its own random draws, so it gets the same channel with or without `"all"`; the NLOS offsets of a STA apply to all its links
- **Uplink**: the transposed downlink (reciprocal channel, the same Doppler shift):
  - the two ends are swapped in all members and the name
  - `chan_ind` and `gain_dB` keep the downlink meaning

## See also:
- [[get_channels_tr38901]] (the 3GPP scenarios, same outputs)
- [[calc_capacity]] (uses `chan_ind`)
- [[get_channels_planar]] (computes the coefficients)
- <a target="_blank" rel="noopener noreferrer" href="https://mentor.ieee.org/802.11/dcn/03/11-03-0940-04-000n-tgn-channel-models.doc">IEEE 802.11-03/940r4 - TGn Channel Models</a>
- <a target="_blank" rel="noopener noreferrer" href="https://mentor.ieee.org/802.11/dcn/09/11-09-0308-12-00ac-tgac-channel-model-addendum-document.doc">IEEE 802.11-09/0308r12 - TGac Channel Model Addendum</a>
- <a target="_blank" rel="noopener noreferrer" href="https://mentor.ieee.org/802.11/dcn/11/11-11-0968-04-00ah-channel-model-text.docx">IEEE 802.11-11/0968r4 - TGah Channel Model</a>
- <a target="_blank" rel="noopener noreferrer" href="https://mentor.ieee.org/802.11/dcn/14/11-14-0882-04-00ax-tgax-channel-model-document.docx">IEEE 802.11-14/0882r4 - IEEE 802.11ax Channel Model</a>
- <a target="_blank" rel="noopener noreferrer" href="publications/11-25-2318-00-0ucm-a-modern-cpp-framework-for-the-ieee-indoor-channel-models.pdf">S. Jaeckel; "A modern C++ framework for the IEEE indoor channel models"; IEEE 802.11-25/2318r0; Tech. Rep., 2025</a>
MD!*/

std::vector<quadriga_lib::channel<double>>
quadriga_lib::get_channels_ieee_indoor(const quadriga_lib::arrayant<double> &ap_array,
                                       const quadriga_lib::arrayant<double> &sta_array,
                                       const std::string &channel_type,
                                       double center_freq,
                                       arma::uword n_sta,
                                       arma::sword seed,
                                       const flag_list &flags,
                                       double tap_spacing,
                                       arma::uword n_subpath,
                                       const double_mat &n_floors_in,
                                       const double_mat &n_walls_in,
                                       const double_list &time_grid_in,
                                       const double_list &doppler_in,
                                       const double_mat &sta_pos_in,
                                       const double_mat &ap_pos_in,
                                       const double_mat &sta_angles_deg_in,
                                       const double_list &modelpar_in,
                                       arma::mat *gain_dB,
                                       arma::umat *chan_ind)
{
    auto error_message = qd_arrayant_is_valid_quick(ap_array);
    if (error_message.length() != 0)
    {
        error_message = "Input 'ap_array' is not valid: " + error_message;
        throw std::invalid_argument(error_message.c_str());
    }
    error_message = qd_arrayant_is_valid_quick(sta_array);
    if (error_message.length() != 0)
    {
        error_message = "Input 'sta_array' is not valid: " + error_message;
        throw std::invalid_argument(error_message.c_str());
    }

    flags.check({"all", "uplink", "los", "nlos", "nolinkgain"});
    const bool all = flags.has("all"), uplink = flags.has("uplink"), nolinkgain = flags.has("nolinkgain");
    const bool force_los = flags.has("los"), force_nlos = flags.has("nlos");
    if (force_los && force_nlos)
        throw std::invalid_argument("Input 'flags' cannot have both 'los' and 'nlos'.");

    if (n_subpath == 0)
        throw std::invalid_argument("Input 'n_subpath' cannot be 0.");

    // Time grid: n_snap snapshots, update_interval apart
    const arma::vec &time_grid = time_grid_in.vec();
    const arma::vec times = qd_time_grid(time_grid);
    const double update_interval = time_grid.n_elem > 1 ? time_grid[1] : 1.0e-3;
    const arma::uword n_snap = times.n_elem == 0 ? 1 : times.n_elem;
    const long long n_snap_ll = (long long)n_snap;

    // Doppler: speeds in m/s, mains frequency in Hz; omitted or NaN = TGn value
    const arma::vec &doppler = doppler_in.vec();
    if (doppler.n_elem > 4)
        throw std::invalid_argument("Input 'doppler' must have at most 4 entries: [speed_sta, speed_env, speed_vehicle, mains_freq].");
    auto dop = [&](arma::uword i, double dflt, bool non_negative, const char *name)
    {
        if (i >= doppler.n_elem || std::isnan(doppler[i]))
            return dflt;
        if (!std::isfinite(doppler[i]) || (non_negative && doppler[i] < 0.0))
            throw std::invalid_argument(std::string("Input 'doppler' must hold a finite value") + (non_negative ? " >= 0" : "") +
                                        " for '" + name + "'.");
        return doppler[i];
    };
    const double speed_sta = dop(0, 0.0, false, "speed_sta");
    const double speed_env = dop(1, 1.2 / 3.6, true, "speed_env");
    const double speed_vehicle = dop(2, 40.0 / 3.6, true, "speed_vehicle");
    const double mains_freq = dop(3, 50.0, true, "mains_freq");

    // Model overrides; omitted or NaN = model default
    const arma::vec &modelpar = modelpar_in.vec();
    if (modelpar.n_elem > 7)
        throw std::invalid_argument("Input 'modelpar' must have at most 7 entries: [kf_dB, xpr_nlos_dB, xpr_los_dB, sf_los_dB, sf_nlos_dB, d_bp, wall_loss_dB].");
    auto mp = [&](arma::uword i)
    { return i < modelpar.n_elem ? modelpar[i] : arma::datum::nan; };
    const double wall_loss_dB = std::isnan(mp(6)) ? 5.0 : mp(6);
    if (!std::isfinite(wall_loss_dB))
        throw std::invalid_argument("Input 'modelpar' must hold NaN (model default) or a finite value for 'wall_loss_dB'.");

    // Model tables; validates channel_type, center_freq, tap_spacing and the other overrides
    const qd_ieee_model mdl = qd_ieee_model_init(channel_type, center_freq, tap_spacing, mp(0), mp(1), mp(2), mp(3), mp(4), mp(5));
    const arma::uword bw_factor = mdl.bw_factor;

    // AP positions, [3, n_ap]
    const arma::mat ap_pos = ap_pos_in.view<double>(true);
    arma::mat ap_xyz;
    if (ap_pos.is_empty())
        ap_xyz.zeros(3, 1);
    else
    {
        if (ap_pos.n_rows != 2 && ap_pos.n_rows != 3)
            throw std::invalid_argument("Input 'ap_pos' must have 2 or 3 rows.");
        if (!ap_pos.rows(0, 1).is_finite())
            throw std::invalid_argument("Input 'ap_pos' must have finite x and y.");
        ap_xyz.zeros(3, ap_pos.n_cols);
        ap_xyz.rows(0, ap_pos.n_rows - 1) = ap_pos;
        for (arma::uword a = 0; a < ap_xyz.n_cols; ++a) // NaN z = 0
            if (std::isnan(ap_xyz(2, a)))
                ap_xyz(2, a) = 0.0;
            else if (!std::isfinite(ap_xyz(2, a)))
                throw std::invalid_argument("Input 'ap_pos' must have a finite or NaN z.");
    }
    const arma::uword n_ap = ap_xyz.n_cols;

    // STAs at given positions and their angles
    const arma::mat sta_pos = sta_pos_in.view<double>(true);
    if (!sta_pos.is_empty() && sta_pos.n_rows != 2 && sta_pos.n_rows != 3)
        throw std::invalid_argument("Input 'sta_pos' must have 2 or 3 rows.");
    const arma::uword n_pos = sta_pos.is_empty() ? 0 : sta_pos.n_cols;
    if (n_pos != 0 && !sta_pos.rows(0, 1).is_finite())
        throw std::invalid_argument("Input 'sta_pos' must have finite x and y.");
    if (sta_pos.n_rows == 3 && arma::any(arma::vectorise(sta_pos.row(2)) == arma::datum::inf || arma::vectorise(sta_pos.row(2)) == -arma::datum::inf))
        throw std::invalid_argument("Input 'sta_pos' must have a finite or NaN z.");

    const arma::mat sta_angles = sta_angles_deg_in.view<double>();
    if (!sta_angles.is_empty())
    {
        if (sta_angles.n_rows > 3 || sta_angles.n_cols != n_pos)
            throw std::invalid_argument("Input 'sta_angles_deg' must have 1 to 3 rows and one column per column of 'sta_pos'.");
        if (arma::any(arma::vectorise(arma::abs(sta_angles)) == arma::datum::inf))
            throw std::invalid_argument("Input 'sta_angles_deg' must be finite or NaN.");
    }
    auto sta_angle = [&](arma::uword row, arma::uword i_pos)
    { return row < sta_angles.n_rows ? sta_angles(row, i_pos) : arma::datum::nan; };

    const arma::uword n_sta_total = n_pos + n_sta * n_ap;
    if (n_sta_total == 0)
        throw std::invalid_argument("Inputs 'n_sta' and 'sta_pos' give no STA.");

    // Floors and walls: one value, [n_sta_total] or [n_sta_total, n_ap]
    auto per_link = [&](const double_mat &in, const char *name, double max_value)
    {
        const arma::mat v = in.view<double>();
        for (const double x : v)
            if (!std::isfinite(x) || x < 0.0 || x != std::floor(x) || x > max_value)
                throw std::invalid_argument(std::string("Input '") + name + "' must hold whole numbers " +
                                            (max_value <= 4.0 ? "from 0 to " + std::to_string((long long)max_value) : std::string(">= 0")) + ".");
        arma::umat out(n_sta_total, n_ap, arma::fill::zeros);
        if (v.n_rows == n_sta_total && v.n_cols == n_ap)
            out = arma::conv_to<arma::umat>::from(v);
        else if (v.n_elem == 1)
            out.fill((arma::uword)v[0]);
        else if (v.n_elem == n_sta_total && (v.n_rows == 1 || v.n_cols == 1))
            for (arma::uword a = 0; a < n_ap; ++a)
                for (arma::uword s = 0; s < n_sta_total; ++s)
                    out(s, a) = (arma::uword)v[s];
        else if (!v.is_empty())
            throw std::invalid_argument(std::string("Input '") + name + "' must have 1, n_sta_total or [n_sta_total, n_ap] entries.");
        return out;
    };
    const arma::umat n_floors = per_link(n_floors_in, "n_floors", 4.0);
    const arma::umat n_walls = per_link(n_walls_in, "n_walls", 1.0e9);

    // ---- STA geometry ----

    const double deg = 0.017453292519943295;
    const double AoD_c1 = mdl.AoD_deg(0, 0), AoA_c1 = mdl.AoA_deg(0, 0); // Cluster 1, first tap (TGac B.3.2)

    // TGac offsets in STA order; one STA in total keeps the TGn angles
    const arma::mat offsets = n_sta_total == 1 ? arma::mat(4, 1, arma::fill::zeros) : qd_ieee_tgac_offsets(n_sta_total);

    arma::mat sta_xyz(3, n_sta_total);
    arma::vec heading_deg(n_sta_total), aod_nlos_off(n_sta_total), aoa_nlos_off(n_sta_total);
    for (arma::uword i = 0; i < n_sta_total; ++i)
    {
        if (i < n_pos) // At given positions
        {
            sta_xyz(0, i) = sta_pos(0, i);
            sta_xyz(1, i) = sta_pos(1, i);
            const double z = sta_pos.n_rows == 3 ? sta_pos(2, i) : arma::datum::nan;
            sta_xyz(2, i) = std::isnan(z) ? ap_xyz(2, 0) + 3.0 * (double)n_floors(i, 0) : z;

            // Default heading: the nearest AP at the TGac AoA LOS offset
            double h = sta_angle(0, i);
            if (std::isnan(h))
            {
                arma::uword a_near = 0;
                double d_near = arma::datum::inf;
                for (arma::uword a = 0; a < n_ap; ++a)
                {
                    const double d = arma::norm(sta_xyz.col(i) - ap_xyz.col(a));
                    if (d < d_near)
                        d_near = d, a_near = a;
                }
                const double aod = std::atan2(sta_xyz(1, i) - ap_xyz(1, a_near), sta_xyz(0, i) - ap_xyz(0, a_near)) / deg;
                h = aod + 180.0 - (AoA_c1 + offsets(2, i));
            }
            heading_deg[i] = std::remainder(h, 360.0);
            const double o1 = sta_angle(1, i), o2 = sta_angle(2, i);
            aod_nlos_off[i] = std::isnan(o1) ? offsets(1, i) : o1;
            aoa_nlos_off[i] = std::isnan(o2) ? offsets(3, i) : o2;
        }
        else // Placed at their AP: 4.99 m in the direction of the cluster-1 AoD plus the TGac LOS offset
        {
            const arma::uword a = (i - n_pos) / n_sta;
            const double aod = AoD_c1 + offsets(0, i), aoa = AoA_c1 + offsets(2, i);
            sta_xyz(0, i) = ap_xyz(0, a) + 4.99 * std::cos(aod * deg);
            sta_xyz(1, i) = ap_xyz(1, a) + 4.99 * std::sin(aod * deg);
            sta_xyz(2, i) = ap_xyz(2, a) + 3.0 * (double)n_floors(i, a);
            heading_deg[i] = std::remainder(aod + 180.0 - aoa, 360.0);
            aod_nlos_off[i] = offsets(1, i);
            aoa_nlos_off[i] = offsets(3, i);
        }
    }

    // ---- Large-scale parameters and serving AP ----

    // Random streams per link and purpose (0: shadow fading, 1: sub-paths, 2: Doppler) and one for the lamps (3),
    // derived from the seed: a link gets the same channel with or without "all" and next to other APs or STAs
    arma::sword base_seed = seed;
    if (seed == -1)
    {
        std::random_device rd;
        base_seed = (arma::sword)(((((unsigned long long)rd()) << 32) ^ (unsigned long long)rd()) >> 1);
    }
    auto link_rng = [&](arma::uword s, arma::uword a, unsigned long long kind)
    {
        const unsigned long long tag = ((((unsigned long long)s << 24) ^ (unsigned long long)a) << 4) | kind;
        return std::mt19937_64((unsigned long long)qd_derive_seed(base_seed, tag));
    };

    // The first AP port with non-zero weights (as get_channels_tr38901)
    arma::uword i_tx_port = 0;
    while (i_tx_port < ap_array.port_weights.n_cols && arma::abs(ap_array.port_weights.col(i_tx_port)).max() == 0.0)
        ++i_tx_port;
    if (i_tx_port >= ap_array.port_weights.n_cols)
        i_tx_port = 0;

    arma::mat M_los(8, 1, arma::fill::zeros); // Pure polarization of the LOS path
    M_los(0, 0) = 1.0;
    M_los(6, 0) = -1.0;

    arma::mat dist_3d(n_sta_total, n_ap), aod_los_deg(n_sta_total, n_ap), lsp_gain(n_sta_total, n_ap);
    arma::umat los(n_sta_total, n_ap);
    arma::mat gain(n_sta_total, n_ap);
    for (arma::uword s = 0; s < n_sta_total; ++s)
        for (arma::uword a = 0; a < n_ap; ++a)
        {
            const arma::vec dv = sta_xyz.col(s) - ap_xyz.col(a);
            const double d = arma::norm(dv);
            if (!(d >= 1.0e-4))
                throw std::invalid_argument("STA " + std::to_string(s + 1) + " is within 1e-4 m of AP " + std::to_string(a + 1) + ".");
            dist_3d(s, a) = d;
            aod_los_deg(s, a) = std::atan2(dv(1), dv(0)) / deg;
            const bool l = force_los || (!force_nlos && d < mdl.dBP_m && n_floors(s, a) == 0);
            los(s, a) = l ? 1 : 0;
            const double pl = qd_ieee_path_loss_dB(mdl, center_freq, d, n_floors(s, a), n_walls(s, a), wall_loss_dB);
            std::mt19937_64 rng_sf = link_rng(s, a, 0);
            const double sf = qd_ieee_sf_std_dB(mdl, center_freq, n_floors(s, a), l) * qd_rng_normal(rng_sf);
            lsp_gain(s, a) = std::pow(10.0, 0.1 * (sf - pl));

            // Coupling gain: a LOS path through both arrays, first AP port, averaged over the STA ports
            arma::cx_cube cf;
            arma::cube dl;
            const double h = heading_deg[s] * deg;
            quadriga_lib::get_channels_planar(ap_array, sta_array, arma::vec(ap_xyz.col(a)), arma::vec{0.0, 0.0, 0.0}, arma::vec(sta_xyz.col(s)),
                                              arma::vec{0.0, 0.0, h}, arma::vec{aod_los_deg(s, a) * deg}, arma::vec{0.0},
                                              arma::vec{aod_los_deg(s, a) * deg + 3.141592653589793}, arma::vec{0.0},
                                              arma::vec{1.0}, arma::vec{d}, M_los,
                                              cf, dl, center_freq);
            double g_ant = 0.0;
            for (arma::uword r = 0; r < cf.n_rows; ++r)
                g_ant += std::norm(cf(r, i_tx_port, 0));
            g_ant /= (double)cf.n_rows;
            gain(s, a) = 10.0 * std::log10(lsp_gain(s, a) * g_ant);
        }

    // Returned links: the serving AP of each STA (highest gain, ties to the lower index) or, with "all", all APs
    arma::uvec serving(n_sta_total);
    for (arma::uword s = 0; s < n_sta_total; ++s)
    {
        arma::uword best = 0;
        for (arma::uword a = 1; a < n_ap; ++a)
            if (gain(s, a) > gain(s, best))
                best = a;
        serving[s] = best;
    }
    std::vector<arma::uword> link_sta, link_ap;
    for (arma::uword s = 0; s < n_sta_total; ++s)
        for (arma::uword a = 0; a < n_ap; ++a)
            if (all || a == serving[s])
                link_sta.push_back(s), link_ap.push_back(a);
    const arma::uword n_chan = (arma::uword)link_sta.size();

    if (gain_dB != nullptr)
        *gain_dB = gain;
    if (chan_ind != nullptr)
    {
        chan_ind->set_size(5, n_chan);
        for (arma::uword c = 0; c < n_chan; ++c)
        {
            (*chan_ind)(0, c) = link_ap[c];
            (*chan_ind)(1, c) = link_sta[c];
            (*chan_ind)(2, c) = 0;
            (*chan_ind)(3, c) = link_sta[c] * n_ap + link_ap[c];
            (*chan_ind)(4, c) = serving[link_sta[c]];
        }
    }

    // Sub-paths of the returned links
    std::vector<arma::mat> aod(n_chan), aoa(n_chan), pow(n_chan); // [n_subpath, n_path_out] per link
    std::vector<arma::vec> delay(n_chan);                         // [n_path_out] per link
    std::vector<arma::cube> M(n_chan);                            // [8, n_subpath, n_path_out] per link
    for (arma::uword c = 0; c < n_chan; ++c)
    {
        const arma::uword s = link_sta[c], a = link_ap[c];
        std::mt19937_64 rng_ssp = link_rng(s, a, 1);
        qd_ieee_link_paths(mdl, rng_ssp, n_subpath, los(s, a) == 1, aod_los_deg(s, a), heading_deg[s], aod_nlos_off[s],
                           aoa_nlos_off[s], nolinkgain ? 1.0 : lsp_gain(s, a), aod[c], aoa[c], pow[c], delay[c], M[c]);
    }

    const double V_PI = 3.141592653589793;
    const double V_2PI = 6.283185307179586;

    arma::uword n_tx = ap_array.n_ports();
    arma::uword n_rx = sta_array.n_ports();

    // ---- Helper functions ----

    auto find_index = [](size_t n_data, const double *data, double val) -> size_t
    {
        for (size_t i_data = 0; i_data < n_data; ++i_data)
            if (data[i_data] >= val)
                return i_data;
        return n_data;
    };

    // Random number generator; the draws use the portable helpers qd_rng_uniform and qd_rng_normal
    std::mt19937_64 rng = link_rng(0, 0, 3); // The lamps; each link then uses its own Doppler stream

    // Fisher-Yates shuffle
    auto shuffle_uvec = [&](const arma::uvec &in) -> arma::uvec
    {
        arma::uvec out = in;
        qd_rng_shuffle(rng, out.memptr(), out.n_elem);
        return out;
    };

    // ---- Channel generation ----

    // Initialize output
    std::vector<quadriga_lib::channel<double>> result;
    result.reserve(n_chan);

    // Get a cross-polarized probe antenna to compute the antenna-neutral power after complex-sum of the sub-paths
    auto probe_antenna = quadriga_lib::generate_antenna("xpol", 15.0);
    arma::uword n_probe = probe_antenna.n_elements();

    // Constants for Doppler calculation
    const double v_station = speed_sta;                    // Speed of the station
    const double v_env = speed_env;                        // Speed of the environment
    const double v_spike = speed_vehicle;                  // Moving vehicle reflection in model F
    const double lambda = qd_speed_of_light / center_freq;               // Wavelength [m]
    const double f_d_env = v_env / lambda;                 // Max env Doppler (≈3 Hz at 2.4 GHz)
    const double f_spike = v_spike / lambda;               // Spike center frequency (model F)
    const double gamma_bell = f_d_env / 3.0;               // scale parameter (A=9 → 3*gamma = f_d)
    const double gamma_spike = f_spike / std::sqrt(90000); // Narrow spike bandwidth

    // Switches for Doppler effects
    bool use_fluor = mains_freq > 0.0 && (channel_type == "D" || channel_type == "E");
    bool use_vehicle = speed_vehicle > 0.0 && (channel_type == "F");

    // Doppler components due to fluorescent lights
    arma::vec g(n_snap);
    if (use_fluor)
    {
        const double f_m = mains_freq;     // Mains frequency, e.g. 50 Hz
        const double f0 = 2.0 * f_m;       // 100 Hz
        const double f1 = 6.0 * f_m;       // 300 Hz
        const double f2 = 10.0 * f_m;      // 500 Hz

        // Target harmonic amplitudes (from TGn, in dB, convert to linear)
        const double A0_lin = 1.0;                          // 0 dB
        const double A1_lin = std::pow(10.0, -15.0 / 20.0); // -15 dB
        const double A2_lin = std::pow(10.0, -20.0 / 20.0); // -20 dB

        // Number of "lamps" to approximate realistic jitter
        const int N_lamp = 10;
        // Small frequency jitter (Hz) around each harmonic
        const double sigma_f = 0.3;

        double dt = update_interval;

        for (int n = 0; n < N_lamp; ++n)
        {
            // jittered freqs for this lamp
            double f0n = f0 + sigma_f * qd_rng_normal(rng);
            double f1n = f1 + sigma_f * qd_rng_normal(rng);
            double f2n = f2 + sigma_f * qd_rng_normal(rng);

            double phi0 = 2.0 * V_PI * qd_rng_uniform(rng);
            double phi1 = 2.0 * V_PI * qd_rng_uniform(rng);
            double phi2 = 2.0 * V_PI * qd_rng_uniform(rng);

            // scale per lamp so total amplitude across lamps ~ A*_lin
            double s0 = A0_lin / std::sqrt(N_lamp);
            double s1 = A1_lin / std::sqrt(N_lamp);
            double s2 = A2_lin / std::sqrt(N_lamp);

            for (arma::uword i_snap = 0; i_snap < n_snap; ++i_snap)
            {
                double t = dt * double(i_snap);

                g[i_snap] += s0 * std::cos(V_2PI * f0n * t + phi0) +
                             s1 * std::cos(V_2PI * f1n * t + phi1) +
                             s2 * std::cos(V_2PI * f2n * t + phi2);
            }
        }
    }

    // Compute MIMO channel coefficients for each returned link
    for (arma::uword i_user = 0; i_user < n_chan; ++i_user)
    {
        const arma::uword i_sta = link_sta[i_user], i_ap = link_ap[i_user];
        const double Tx = ap_xyz(0, i_ap), Ty = ap_xyz(1, i_ap), Tz = ap_xyz(2, i_ap);
        const double Tb = 0.0, Tt = 0.0, Th = 0.0;
        rng = link_rng(i_sta, i_ap, 2);

        // Get number of paths for the current user, may vary depending on LOS state
        arma::uword n_path_out = aod[i_user].n_cols;

        // All elevation angles are set to 0 (2D Model)
        arma::vec eox = arma::vec(n_subpath * n_path_out, arma::fill::zeros);

        // Receiver position and orientation
        double Rx = sta_xyz(0, i_sta), Ry = sta_xyz(1, i_sta), Rz = sta_xyz(2, i_sta);
        double Rb = 0.0, Rt = 0.0, Rh = heading_deg[i_sta] * 0.017453292519943295;

        // Get angles, path powers and polarization transfer matrix for the current user
        const arma::vec aod_user = arma::vec(aod[i_user].memptr(), n_subpath * n_path_out, false, true);
        const arma::vec aoa_user = arma::vec(aoa[i_user].memptr(), n_subpath * n_path_out, false, true);
        const arma::vec path_gain_user = arma::vec(pow[i_user].memptr(), n_subpath * n_path_out, false, true);
        const arma::mat M_user = arma::mat(M[i_user].memptr(), 8, n_subpath * n_path_out, false, true);

        // Path indices with Doppler effects (fluorescent-light modulation or the vehicle spike) as in IEEE 802.11-03/940r4;
        // with TGac interpolation all interpolated taps are affected as well (maintains the total interference power)
        arma::uvec mod_paths;
        if (use_fluor)
        {
            if (channel_type == "D")
            {
                mod_paths.zeros(3 * bw_factor);
                mod_paths[0] = find_index(delay[i_user].n_elem, delay[i_user].memptr(), 139.999e-9) + 1;             // Tap 2 of cluster 2 @ 140 ns
                mod_paths[bw_factor] = find_index(delay[i_user].n_elem, delay[i_user].memptr(), 199.999e-9) + 1;     // Tap 4 of cluster 2 @ 200 ns
                mod_paths[2 * bw_factor] = find_index(delay[i_user].n_elem, delay[i_user].memptr(), 289.999e-9) + 1; // Tap 6 of cluster 2 @ 290 ns
                for (arma::uword i_path_interpol = 1; i_path_interpol < bw_factor; ++i_path_interpol)
                {
                    mod_paths[i_path_interpol] = mod_paths[i_path_interpol - 1] + 2;                                 // 2 clusters @ 140 ns
                    mod_paths[bw_factor + i_path_interpol] = mod_paths[bw_factor + i_path_interpol - 1] + 2;         // 2 clusters @ 200 ns
                    mod_paths[2 * bw_factor + i_path_interpol] = mod_paths[2 * bw_factor + i_path_interpol - 1] + 2; // next tap of cluster 2 @ 290 ns (cluster 1 has no power there)
                }
            }
            else if (channel_type == "E")
            {
                mod_paths.zeros(3 * bw_factor);
                mod_paths[0] = find_index(delay[i_user].n_elem, delay[i_user].memptr(), 19.999e-9);              // Tap 3 of cluster 1 @ 20 ns
                mod_paths[bw_factor] = find_index(delay[i_user].n_elem, delay[i_user].memptr(), 49.999e-9);      // Tap 5 of cluster 1 @ 50 ns
                mod_paths[2 * bw_factor] = find_index(delay[i_user].n_elem, delay[i_user].memptr(), 109.999e-9); // Tap 7 of cluster 1 @ 110 ns
                for (arma::uword i_path_interpol = 1; i_path_interpol < bw_factor; ++i_path_interpol)
                {
                    mod_paths[i_path_interpol] = mod_paths[i_path_interpol - 1] + 1;                                 // 1 cluster @ 20 ns
                    mod_paths[bw_factor + i_path_interpol] = mod_paths[bw_factor + i_path_interpol - 1] + 2;         // 2 clusters @ 50 ns
                    mod_paths[2 * bw_factor + i_path_interpol] = mod_paths[2 * bw_factor + i_path_interpol - 1] + 2; // 2 clusters @ 110 ns
                }
            }
        }

        if (use_vehicle && channel_type == "F")
        {
            mod_paths.zeros(bw_factor);
            mod_paths[0] = find_index(delay[i_user].n_elem, delay[i_user].memptr(), 19.999e-9); // Tap 3 of cluster 1 @ 20 ns
            for (arma::uword i_path_interpol = 1; i_path_interpol < bw_factor; ++i_path_interpol)
                mod_paths[i_path_interpol] = mod_paths[i_path_interpol - 1] + 1; // 1 cluster @ 20 ns
        }

        // Boolean mask of mod_paths; indices out of range (only possible with edited parameter tables) are skipped
        std::vector<bool> mod_paths_mask(n_path_out, false);
        if (!mod_paths.empty())
        {
            for (const auto &v : mod_paths)
                if (v < n_path_out)
                    mod_paths_mask[v] = true;
                else
                    throw std::invalid_argument("Could not map special Doppler effect to a path index.");
        }

        // Obtain the subpaths that are reflected from the vehicle in model F
        // - Split the vehicle-reflected taps into 2 groups 1) reflected from vehicle (33%) and 2) reflected from static objects (67%)
        // - Ratio between vehicle reflected paths and the rests should be 2-4 dB (~33% reflected from vehicle)
        std::vector<std::vector<bool>> vehicle_reflected; // Nested boolean mask, initially empty
        if (use_vehicle)
        {
            vehicle_reflected.resize(n_path_out); // Initialize as empty vectors

            const double dB_target = 3.0; // Ps - Pv ≈ 3 dB
            const int N_TRIES = 30;

            for (arma::uword i_mod_path = 0; i_mod_path < mod_paths.n_elem; ++i_mod_path)
            {
                arma::uword i_path = mod_paths[i_mod_path];
                arma::vec pow_subpath = pow[i_user].unsafe_col(i_path);
                double P_tot = arma::accu(pow_subpath);

                arma::uvec base_idx = arma::regspace<arma::uvec>(0, n_subpath - 1), best_idx;
                double best_err = INFINITY;

                // number of vehicle subpaths ≈ 1/3 of total (at least 1)
                arma::uword k = std::max<arma::uword>(1, (n_subpath + 1) / 3);

                for (int it = 0; it < N_TRIES; ++it)
                {
                    arma::uvec idx = shuffle_uvec(base_idx);
                    arma::uvec veh_idx = idx.head(k);

                    double Pv = arma::accu(pow_subpath(veh_idx));
                    double Ps = P_tot - Pv;
                    if (Pv <= 0.0 || Ps <= 0.0)
                        continue;

                    double dB = 10.0 * std::log10(Ps / Pv); // static - vehicle in dB
                    double err = std::abs(dB - dB_target);

                    if (err < best_err)
                    {
                        best_err = err;
                        best_idx = veh_idx;
                    }
                }

                // fallback: if all tries were degenerate, just take the strongest tap
                if (best_idx.is_empty())
                {
                    arma::uword max_i = pow_subpath.index_max();
                    best_idx = arma::uvec(1);
                    best_idx(0) = max_i;
                }

                vehicle_reflected[i_path].resize(n_subpath, false);
                for (const auto &v : best_idx)
                    if (v < n_subpath)
                        vehicle_reflected[i_path][v] = true;
                    else
                        throw std::invalid_argument("Could not map vehicle reflection to subpath.");
            }
        }

        // Generate random Doppler shifts from the environment
        std::vector<double> f_env(n_subpath * n_path_out);
        for (arma::uword j_sub = 0; j_sub < f_env.size(); ++j_sub)
        {
            if (use_vehicle)
            {
                arma::uword i_path = j_sub / n_subpath; // which tap this subpath belongs to
                arma::uword i_sub = j_sub % n_subpath;  // subpath index
                bool from_vehicle = !vehicle_reflected[i_path].empty() && vehicle_reflected[i_path][i_sub];

                if (from_vehicle)
                {
                    double f = 0.0;
                    for (int iter = 0; iter < 10; ++iter) // rejection sampling for truncated Cauchy
                    {
                        double u = qd_rng_uniform(rng);
                        f = gamma_spike * std::tan(V_PI * (u - 0.5)); // Cauchy draw

                        if (std::abs(f) <= 0.1 * f_spike)
                            break; // accept sample
                    }
                    f_env[j_sub] = f_spike + f; // Hz
                    continue;
                }
            }

            // Bell shape Doppler spectrum
            double f = 0.0;
            for (int iter = 0; iter < 10; ++iter) // rejection sampling for truncated Cauchy
            {
                double u = qd_rng_uniform(rng);
                f = gamma_bell * std::tan(V_PI * (u - 0.5)); // Cauchy draw

                if (std::abs(f) <= 5.0 * f_d_env)
                    break; // accept sample
            }
            f_env[j_sub] = f; // Hz
        }

        // Get the reference power without antennas by summing over all sub-paths
        arma::vec pow_reference = arma::sum(pow[i_user], 0).t();

        // Compute path length from the path delays and the 3-D distance
        // The same 3-D distance is passed to get_channels_planar, so the delays start at the LOS delay
        arma::vec path_length(n_subpath * n_path_out);
        double Dist = std::sqrt((Rx - Tx) * (Rx - Tx) + (Ry - Ty) * (Ry - Ty) + (Rz - Tz) * (Rz - Tz));
        double *p_length = path_length.memptr();
        for (arma::uword i_path = 0; i_path < n_path_out; ++i_path)
        {
            double len = Dist + delay[i_user].at(i_path) * qd_speed_of_light;
            for (arma::uword i_sub = 0; i_sub < n_subpath; ++i_sub)
                p_length[i_path * n_subpath + i_sub] = len;
        }

        arma::cx_cube coeff_cplx; // Size: [n_rx, n_tx, n_subpath * n_path_out]
        arma::cube coeff_delay;   // Size: [n_rx, n_tx, n_subpath * n_path_out]
        arma::vec Doppler_Jakes;  // Length: [n_subpath * n_path_out]

        // Compute coefficients for the first snapshot for the probe antenna
        quadriga_lib::get_channels_planar(probe_antenna, probe_antenna, arma::vec{Tx, Ty, Tz}, arma::vec{Tb, Tt, Th},
                                          arma::vec{Rx, Ry, Rz}, arma::vec{Rb, Rt, Rh},
                                          aod_user, eox, aoa_user, eox, path_gain_user, path_length, M_user,
                                          coeff_cplx, coeff_delay, center_freq, {}, {}, &Doppler_Jakes);

        // Calculate the power after summing over the sub-paths
        arma::mat pow_dynamic(n_path_out, n_snap, arma::fill::zeros);
        std::complex<double> *p_coeff_cplx = coeff_cplx.memptr();
        double *p_Doppler_Jakes = Doppler_Jakes.memptr();

#pragma omp parallel for if (n_snap_ll > 1 && (arma::uword)n_snap_ll * n_path_out * n_probe * n_probe * n_subpath >= 32768)
        for (long long i_snap = 0; i_snap < n_snap_ll; ++i_snap)
            for (arma::uword i_path = 0; i_path < n_path_out; ++i_path)
            {
                // Power over all MIMO sublinks
                double pow_path = 0.0;
                for (arma::uword i_link = 0; i_link < n_probe * n_probe; ++i_link)
                {
                    // Complex sum over all sub-paths with applied Doppler drift
                    std::complex<double> cf_sub_sum(0.0, 0.0);
                    for (arma::uword i_sub = 0; i_sub < n_subpath; ++i_sub)
                    {
                        arma::uword j_sub = i_path * n_subpath + i_sub;           // Linear subpath index
                        arma::uword j_coeff = j_sub * n_probe * n_probe + i_link; // Linear coefficient index

                        double mu_j = p_Doppler_Jakes[j_sub];          // cos(az)*cos(el) in [-1,1]
                        double f_stat_j = (v_station / lambda) * mu_j; // Jakes
                        double f_env_j = f_env[j_sub];                 // TGn bell/Cauchy
                        double f_tot_j = f_stat_j + f_env_j;
                        double t_snap = double(i_snap) * update_interval;

                        // Positive Doppler (approaching) = exp(+j 2 pi f t), as the coefficients are proportional to exp(-j k d)
                        double phase = V_2PI * f_tot_j * t_snap;
                        std::complex<double> phasor{std::cos(phase), std::sin(phase)};

                        std::complex<double> cf = p_coeff_cplx[j_coeff] * phasor;
                        cf_sub_sum += cf;
                    }
                    // Add powers of all MIMO sublinks
                    pow_path += std::norm(cf_sub_sum);
                }

                // Half the path power due to dual-polarized excitation of the channel
                pow_path *= 0.5;
                pow_dynamic(i_path, i_snap) = pow_path;
            }

        // Scale each path so that its power, averaged over the snapshots, is the model power
        arma::vec amplitude_scale = arma::sqrt(pow_reference / arma::mean(pow_dynamic, 1));
        double *p_amplitude_scale = amplitude_scale.memptr();

        // Fluorescent modulation
        double alpha_fluor = 0.0;
        if (use_fluor)
        {
            // RNG for IEEE 802.11-03/940r4, eq. (29)
            double X = 0.0203 + 0.0107 * qd_rng_normal(rng); // Draw I/C = X^2, with X ~ N(0.0203, 0.0107^2)
            double IC = X * X;    // Linear
            double C_total = 0.0; // Total carrier energy C over all snapshots & all paths
            double denom = 0.0;   // Denominator: sum |g[n]|^2 * |c_p[n]|^2 over modulated taps

            for (arma::uword i_path = 0; i_path < n_path_out; ++i_path)
            {
                double scale2 = p_amplitude_scale[i_path] * p_amplitude_scale[i_path];
                for (arma::uword i_snap = 0; i_snap < n_snap; ++i_snap)
                {
                    double p = pow_dynamic(i_path, i_snap) * scale2; // |c_p(t)|^2
                    C_total += p;

                    if (mod_paths_mask[i_path])
                    {
                        double g2 = g[i_snap] * g[i_snap]; // |g(t)|^2
                        denom += g2 * p;
                    }
                }
            }

            if (denom > 0.0)
                alpha_fluor = std::sqrt(IC * C_total / denom);
        }

        // Compute coefficients for the first snapshot for the actual antennas
        quadriga_lib::get_channels_planar(ap_array, sta_array, arma::vec{Tx, Ty, Tz}, arma::vec{Tb, Tt, Th},
                                          arma::vec{Rx, Ry, Rz}, arma::vec{Rb, Rt, Rh},
                                          aod_user, eox, aoa_user, eox, path_gain_user, path_length, M_user,
                                          coeff_cplx, coeff_delay, center_freq, {}, {}, &Doppler_Jakes);

        // Build channel object for the current user
        quadriga_lib::channel<double> chan_user;
        chan_user.name = "AP" + std::to_string(i_ap + 1) + "_STA" + std::to_string(i_sta + 1);
        chan_user.center_freq = {center_freq};

        // Calculate virtual RX positions based on the direction and distance vector
        double cx = std::cos(Rh), cy = std::sin(Rh);
        chan_user.rx_pos = arma::mat(3, n_snap);
        for (arma::uword i_snap = 0; i_snap < n_snap; ++i_snap)
        {
            double d = v_station * update_interval * (double)i_snap;
            double *p = chan_user.rx_pos.colptr(i_snap);

            p[0] = Rx + cx * d;
            p[1] = Ry + cy * d;
            p[2] = Rz;
        }

        chan_user.tx_pos = arma::vec({Tx, Ty, Tz});
        chan_user.tx_orientation = arma::vec({Tb, Tt, Th});
        chan_user.rx_orientation = arma::vec({Rb, Rt, Rh});

        chan_user.coeff.resize(n_snap);
        chan_user.delay.resize(n_snap);
        chan_user.path_gain.resize(n_snap);

        for (arma::uword i_snap = 0; i_snap < n_snap; ++i_snap)
        {
            chan_user.coeff[i_snap].set_size(n_rx, n_tx, n_path_out);
            chan_user.delay[i_snap].set_size(n_rx, n_tx, n_path_out);
        }

        // Extract delays (all sub-paths and all snapshots share same delay)
        if (n_subpath > 1)
        {
            for (arma::uword i_path = 0; i_path < n_path_out; ++i_path)
                std::memcpy(coeff_delay.slice_memptr(i_path), coeff_delay.slice_memptr(i_path * n_subpath), n_rx * n_tx * sizeof(double));
            coeff_delay.resize(n_rx, n_tx, n_path_out);
        }

        // Process actual coefficients
        p_coeff_cplx = coeff_cplx.memptr();

#pragma omp parallel if (n_snap_ll > 1 && (arma::uword)n_snap_ll * n_rx * n_tx * n_path_out >= 128)
        {
#pragma omp for
            for (long long i_snap = 0; i_snap < n_snap_ll; ++i_snap)
            {
                // Access coefficient memory of the snapshot (pre-sized) and initialize to 0
                std::complex<double> *p_cf = chan_user.coeff[i_snap].memptr();
                std::fill_n(p_cf, chan_user.coeff[i_snap].n_elem, std::complex<double>(0.0, 0.0));

                for (arma::uword i_link = 0; i_link < n_rx * n_tx; ++i_link)
                    for (arma::uword i_path = 0; i_path < n_path_out; ++i_path)
                    {
                        // Complex sum over all sub-paths with applied Doppler drift
                        std::complex<double> cf_sub_sum(0.0, 0.0);
                        for (arma::uword i_sub = 0; i_sub < n_subpath; ++i_sub)
                        {
                            arma::uword j_sub = i_path * n_subpath + i_sub;     // Linear subpath index
                            arma::uword j_coeff = j_sub * n_rx * n_tx + i_link; // Linear coefficient index

                            double mu_j = p_Doppler_Jakes[j_sub];          // cos(az)*cos(el) in [-1,1]
                            double f_stat_j = (v_station / lambda) * mu_j; // Jakes
                            double f_env_j = f_env[j_sub];                 // TGn bell/Cauchy
                            double f_tot_j = f_stat_j + f_env_j;
                            double t_snap = double(i_snap) * update_interval;

                            double phase = V_2PI * f_tot_j * t_snap; // exp(+j 2 pi f t), see above
                            std::complex<double> phasor{std::cos(phase), std::sin(phase)};

                            std::complex<double> cf = p_coeff_cplx[j_coeff] * phasor;
                            cf_sub_sum += cf;
                        }

                        // Fluorescent modulation
                        if (use_fluor && mod_paths_mask[i_path])
                        {
                            double gval = g[i_snap]; // real
                            double a = alpha_fluor * gval;
                            std::complex<double> mod_factor(1.0 + a, 0.0);
                            cf_sub_sum *= mod_factor;
                        }

                        // Apply amplitude correction to all coefficients
                        cf_sub_sum *= p_amplitude_scale[i_path];

                        p_cf[i_path * n_rx * n_tx + i_link] = cf_sub_sum;
                    }

                // write results into pre-sized vectors at this snapshot index
                size_t n_bytes = size_t(n_tx * n_rx * n_path_out) * sizeof(double);
                if (n_bytes != 0)
                    std::memcpy(chan_user.delay[i_snap].memptr(), coeff_delay.memptr(), n_bytes);

                // Store path loss
                double *p_pow_dynamic = pow_dynamic.colptr(i_snap);
                for (arma::uword i_path = 0; i_path < n_path_out; ++i_path)
                    p_pow_dynamic[i_path] *= p_amplitude_scale[i_path] * p_amplitude_scale[i_path];

                chan_user.path_gain[i_snap] = pow_dynamic.col(i_snap); // copies arma::vec
            }
        }

        if (uplink) // The reciprocal channel, named STA<i>_AP<j>
            quadriga_lib::channel_reverse(chan_user);
        result.push_back(std::move(chan_user));
    }

    return result;
}
