// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_mex_types.hpp"

/*!SECTION
Channel generators
SECTION!*/

/*!MD
# GET_CHANNELS_IEEE_INDOOR
Generate the channels of the IEEE 802.11 indoor models in one call

- Returns the channels of the IEEE 802.11 indoor models A to F between stations and access points with given
  antenna arrays, by default one per station to its serving access point.
- Access points (AP) and stations (STA) are the BS and UT of the 3GPP functions.
- The model is two-dimensional: all paths and the motion lie in the horizontal plane and the arrays are evaluated at
  zero elevation; the path loss uses the 3D distance.
- TGn defines the models; TGac adds several users and shorter tap spacings, TGah the floor loss below 1 GHz and TGax
  the floor loss above 1 GHz and the wall loss.
- The outputs are like those of [[get_channels_tr38901]], so the same code processes both models.

## Usage:
```
[ chan, gain_dB, chan_ind ] = quadriga_lib.get_channels_ieee_indoor( ap_array, sta_array, ...
    channel_type, center_freq, n_sta, seed, flags, tap_spacing, n_subpath, n_floors, n_walls, ...
    time_grid, doppler, sta_pos, ap_pos, sta_angles_deg, modelpar );
```

## Inputs:
- **`ap_array`** — AP antenna array, see [[arrayant]]; all APs use it
- **`sta_array`** — STA antenna array
- **`channel_type`** — TGn model and its environment: `'A'` flat fading, one tap, for stress tests only;
  `'B'` residential, 15 ns rms delay spread; `'C'` residential or small office, 30 ns; `'D'` typical
  office, 50 ns; `'E'` large office, 100 ns; `'F'` large space, indoors and outdoors, 150 ns
- **`center_freq`** — Carrier frequency in Hz, finite, above 100 MHz; below 1 GHz the TGah values apply;
  default: 5.25e9
- **`n_sta`** — STAs placed at each AP (Notes), after those of `sta_pos`; 0 = only those of `sta_pos`; default: 1
- **`seed`** — Seed of the random numbers; the same seed gives the same channels on all platforms;
  -1 = the system random device; default: -1
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)), see **Flags** under Notes; default: none
- **`tap_spacing`** — Tap spacing in s, 10 ns divided by a power of 2; below 10 ns, the taps are interpolated
  (TGac); default: 10e-9
- **`n_subpath`** — Sub-paths per tap, >= 1; default: 20

Per STA or link; one value for all, `[n_sta_total]` or `[n_sta_total, n_ap]`:

- **`n_floors`** — Floors between AP and STA, whole numbers 0 to 4; default: 0
- **`n_walls`** — Walls between AP and STA (TGax), whole numbers >= 0; default: 0

Simulation settings:

- **`time_grid`** — Time steps; `[]` = one snapshot; `[observation_time, update_interval]`; default: `[]`:
  - `observation_time`: duration in s, >= 0
  - `update_interval`: time between snapshots in s, > 0; default: 1 ms
- **`doppler`** — Motion and modulation; omitted or NaN values keep the TGn value;
  `[speed_sta, speed_env, speed_vehicle, mains_freq]`; default: `[]`:
  - `speed_sta`: STA speed in m/s, along its heading; default: 0
  - `speed_env`: speed of the environment in m/s; TGn: 0.333 m/s (1.2 km/h); TGac: 0.0247 m/s (0.089 km/h)
  - `speed_vehicle`: speed of the vehicle in model F in m/s; default: 11.1 m/s (40 km/h); 0 = off
  - `mains_freq`: mains frequency of the fluorescent light in models D and E in Hz; default: 50 Hz; 0 = off

Placement; columns of `sta_pos` and `sta_angles_deg` belong together:

- **`sta_pos`** — STAs at given positions in m, e.g. the `ut_pos` of [[get_channels_tr38901]];
  they come first (`STA1`, `STA2`, … in column order; with `n_sta` = 0 only these);
  a missing or NaN z = 3 m per floor above the first AP;
  `[2 or 3, n_pos]`, one position also `[1, 3]`; default: `[]`
- **`ap_pos`** — AP positions in m; a missing or NaN z = 0; `[]` = one AP at the origin;
  `[2 or 3, n_ap]` or `[1, 3]`; default: `[]`
- **`sta_angles_deg`** — Angles of the STAs of `sta_pos` in degrees; omitted rows or NaN keep the
  default (Notes); `[heading, aod_nlos_offset, aoa_nlos_offset]`, `[1 to 3, n_pos]`; default: `[]`:
  - `heading`: where the STA faces; default: it sees its nearest AP at the cluster-1 AoA plus the TGac offset
  - `aod_nlos_offset`: added to the AoDs of the NLOS clusters; default: TGac
  - `aoa_nlos_offset`: added to the AoAs of the NLOS clusters; default: TGac

Model overrides; omitted values or NaN keep the model default (Notes):

- **`modelpar`** — `[kf_dB, xpr_nlos_dB, xpr_los_dB, sf_los_dB, sf_nlos_dB, d_bp, wall_loss_dB]`; default: `[]`:
  - `kf_dB`: Ricean K-factor of the first tap of LOS links in dB; -Inf or Inf leaves the LOS path or the first
    NLOS tap without power, and a path without power is not returned
  - `xpr_nlos_dB`: cross-polarization ratio of the NLOS paths in dB; Inf: no cross-polar power
  - `xpr_los_dB`: cross-polarization ratio of the LOS path in dB; Inf: no cross-polar power
  - `sf_los_dB`, `sf_nlos_dB`: standard deviation of the shadow fading of LOS and NLOS links in dB, >= 0
  - `d_bp`: breakpoint distance in m, > 0
  - `wall_loss_dB`: loss of one wall in dB; TGax: 5 (residential, default) or 7 (enterprise)

## Outputs:
- **`chan`** — Channels, a struct array `[1, n_channel]` (see [[channel]]):
  - by default: one per STA, to its serving AP, `chan(i_sta)`
  - with `'all'`: one per AP and STA; all APs of the first STA, then those of the next STA
  - STAs in order: those of `sta_pos`, then the `n_sta` of AP 1, those of AP 2, …; names `'AP<j>_STA<i>'`
    (from 1; uplink `'STA<i>_AP<j>'`)
  - `coeff` and `delay` `[n_sta_port, n_ap_port, n_path, n_snap]` (downlink; `'uplink'` swaps the first two)
    and `path_gain` `[n_path, n_snap]`: the expected path power (path loss, shadow fading, tap power) without
    antennas; co-polarized links receive it on average
- **`gain_dB`** — Coupling gain of each STA from each AP in dB: path loss, floor and wall loss, shadow
  fading and the gains of a LOS path through both arrays (first AP port with non-zero weights, averaged over the STA
  ports), without small-scale fading; the serving AP of a STA is the column with the highest value;
  `[n_sta_total, n_ap]`
- **`chan_ind`** — Indices of each channel, 1-based, as [[get_channels_tr38901]]; uint64; `[5, n_channel]`:
  - row 1: AP, the column of `gain_dB`
  - row 2: STA, the row of `gain_dB`
  - row 3: frequency, always 1
  - row 4: link, `(i_sta - 1) * n_ap + i_ap`
  - row 5: serving AP of the STA

## Example:
```
ap = quadriga_lib.generate_antenna( 'xpol' );
sta = quadriga_lib.generate_antenna( 'xpol' );

% TGn model D, one STA
chan = quadriga_lib.get_channels_ieee_indoor( ap, sta, 'D' );

% TGac: 4 STAs with the TGac offsets, 100 ms, TGac environment speed
chan = quadriga_lib.get_channels_ieee_indoor( ap, sta, 'D', 5.25e9, 4, 1, [], [], [], [], [], ...
    0.1, [0, 0.089 / 3.6] );

% Two APs and three STAs at given positions, channels to both APs, for calc_capacity
AP = [ -5, 5; 0, 0; 3, 3 ];
STA = [ -8, 0, 8; 2, 2, 2; 1, 1, 1 ];
[ chan, gain_dB, chan_ind ] = quadriga_lib.get_channels_ieee_indoor( ap, sta, 'D', 5.25e9, 0, 1, ...
    'all', [], [], [], [], [], [], STA, AP );

% TGax residential scenario: model D fading with the path loss of model B, all links NLOS, 5 dB walls
chan = quadriga_lib.get_channels_ieee_indoor( ap, sta, 'D', 5.0e9, 0, 1, 'nlos', [], [], [], 2, ...
    [], [], STA, AP, [], [NaN, NaN, NaN, NaN, 4, 5] );
```

## Notes:
- **Flags** (input `flags`):

  | Flag | Effect |
  | --- | --- |
  | all | Returns the channels to all APs, not only to the serving AP. |
  | uplink | Returns the uplink, with the STA as Tx (Notes). |
  | los | Sets all links to LOS, also beyond the breakpoint and on other floors. |
  | nlos | Sets all links to NLOS; not together with `'los'`. |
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
- **Fading and polarization** (TGn eq. (3) and (31), TGac clause 6):
  - each tap fades around its table power, also in a single snapshot
  - co-polarized links receive the path power on average, cross-polarized ones the power over the XPR; the four
    entries of each sub-path have independent phases
- **Time evolution**:
  - each NLOS sub-path turns with the Doppler shift of the STA motion plus a random environment Doppler
    (bell-shaped spectrum, TGn); the LOS path only with that of the STA motion (TGn clause 4.7.1)
  - the STA moves along its heading; moving toward the AP or a scatterer gives a positive Doppler shift, as
    [[get_channels_spherical]]
  - models D and E modulate three taps with the fluorescent light, also in a single snapshot (at a random phase);
    model F adds a vehicle reflection to one tap: 14 % of its power at 40 km/h (TGn eq. (24) at 1.2 km/h
    environment speed; with 2 or more sub-paths per tap)
- **Several APs**: each link has its own random draws, so it gets the same channel with or without `'all'`; the NLOS offsets of a STA apply to all its links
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

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 3 || nrhs > 17)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 3)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const auto ap_array = qd_mex_struct2arrayant(prhs[0], false, false, "ap_array");
    const auto sta_array = qd_mex_struct2arrayant(prhs[1], false, false, "sta_array");
    const std::string channel_type = qd_mex_get_string(prhs[2], "", "channel_type");
    const double center_freq = (nrhs < 4) ? 5.25e9 : qd_mex_get_scalar<double>(prhs[3], "center_freq", 5.25e9);
    const arma::uword n_sta = (nrhs < 5) ? 1 : qd_mex_get_scalar<arma::uword>(prhs[4], "n_sta", 1);
    const arma::sword seed = (nrhs < 6) ? -1 : (arma::sword)qd_mex_get_seed(prhs[5], "seed");
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 7) ? nullptr : prhs[6], {}, "flags");
    const double tap_spacing = (nrhs < 8) ? 10.0e-9 : qd_mex_get_scalar<double>(prhs[7], "tap_spacing", 10.0e-9);
    const arma::uword n_subpath = (nrhs < 9) ? 20 : qd_mex_get_scalar<arma::uword>(prhs[8], "n_subpath", 20);
    for (int i : {9, 10}) // Counts: a logical array would be read as 0 and 1
        if (nrhs > i && mxIsLogical(prhs[i]))
            mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Input '%s' must hold numbers, not logical values.", i == 9 ? "n_floors" : "n_walls");
    const arma::mat n_floors = (nrhs < 10) ? arma::mat() : qd_mex_get_Mat<double>(prhs[9], false, "n_floors");
    const arma::mat n_walls = (nrhs < 11) ? arma::mat() : qd_mex_get_Mat<double>(prhs[10], false, "n_walls");
    const arma::vec time_grid = qd_mex_layout_vec(nrhs, prhs, 11, "time_grid");
    const arma::vec doppler = qd_mex_layout_vec(nrhs, prhs, 12, "doppler");
    const arma::mat sta_pos = (nrhs < 14) ? arma::mat() : qd_mex_get_Mat<double>(prhs[13], false, "sta_pos");
    const arma::mat ap_pos = (nrhs < 15) ? arma::mat() : qd_mex_get_Mat<double>(prhs[14], false, "ap_pos");
    const arma::mat sta_angles_deg = (nrhs < 16) ? arma::mat() : qd_mex_get_Mat<double>(prhs[15], false, "sta_angles_deg");
    const arma::vec modelpar = qd_mex_layout_vec(nrhs, prhs, 16, "modelpar");

    std::vector<quadriga_lib::channel<double>> chan;
    arma::mat gain_dB;
    arma::umat chan_ind;
    CALL_QD(chan = quadriga_lib::get_channels_ieee_indoor(ap_array, sta_array, channel_type, center_freq, n_sta, seed, flags,
                                                          tap_spacing, n_subpath, n_floors, n_walls, time_grid, doppler,
                                                          sta_pos, ap_pos, sta_angles_deg, modelpar,
                                                          (nlhs > 1) ? &gain_dB : nullptr, (nlhs > 2) ? &chan_ind : nullptr));

    plhs[0] = qd_mex_channel2struct(chan);
    if (nlhs > 1)
        plhs[1] = qd_mex_copy2matlab(&gain_dB);
    if (nlhs > 2)
        plhs[2] = qd_mex_layout_index_out(chan_ind);
}
