// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex_types.hpp"
#include "qd_helpers_gbsm.hpp"

/*!SECTION
Geometry-based stochastic model
SECTION!*/

/*!SECTION_DESC
A **geometry-based stochastic model** (GBSM) generates channels from the statistics of a type of environment, the
*scenario* (e.g. urban macro-cell without line of sight), instead of from the geometry of one site. The functions of
this section implement 3GPP TR 38.901 clause 7.5 steps 2 to 11 (LOS probability, path loss, O2I penetration loss,
large-scale parameters, clusters, rays and the channel coefficients with the antennas), with the spatial consistency of
clause 7.6.3 and further components of clause 7.6.<br><br>

Most users get GBSM channels through [[get_channels_tr38901]] or the layout functions ([[get_channels_layout]],
[[generate_rays]]), which run these steps for a whole network. The functions of this section are the building blocks:
for own pipelines, for checks against the TR, or to inspect and edit intermediate results.<br><br>

**Main objects**:

- **Scenario parameters** `scenpar`: the statistics of a scenario as a struct of numeric fields, with its path-loss
  model `plpar`, read from a conf file by [[conf_file_read]]
- **Random sets**: spatially correlated random values for the LSPs, clusters and rays, so that nearby links get similar
  channels ([[gbsm_init]], [[gbsm_draw]])
- **Large-scale parameters** (LSPs) per link and frequency: delay and angular spreads, K-factor, shadow fading, XPR
  ([[lsp_generate]])
- **Clusters** per link: the LOS path, the ground reflection and the NLOS clusters, each with delay, power and angles
  ([[ssf_clusters]])
- **Rays** of one link in a ray struct ([[gbsm_rays]], from [[ssf_rays]]); with the antennas they give the channel
  ([[gbsm_channel]])

**Scenarios.** A scenario is read from a [scenario configuration file](formats.html#conf) (conf file), which describes
the format, the shipped files and the keys: a struct of numeric fields (`scenpar`), a path-loss struct (`plpar`: the
field `model` and the model parameters) and optional short names. The MEX files find the folder of the shipped files
next to their own folder `+quadriga_lib`, also after the installation was moved. Every function that takes `scenpar`
accepts the struct of [[conf_file_read]] or [[scenpar_validate]] or any subset of its fields (`[]` = all defaults),
completes a copy with the defaults of missing fields and validates it with [[scenpar_validate]], whose messages pass
through, also for fields the function does not use. A field `SubpathMethod` (a line of older files, ignored) must be
`'legacy'`.<br><br>

**Workflow** for one drop of a set of links:

1. [[conf_file_read]]: the scenarios, one per LOS and indoor state
2. Per link, by the caller with own SOS generators ([[sos_init]], [[sos_rand]], [[sos_randn]]): the indoor
   state, a Uniform(0,1) value at the decorrelation distance `IO_state_lambda` of the O2I files below an indoor ratio
   of the caller's choice (e.g. TR 38.901 Table 7.2-1), and for indoor UTs [[o2i_loss]] (`loss_dB`, `d2d_in`); then the
   LOS state, a Uniform(0,1) value at `LOS_state_lambda` of the NLOS file below `p_los` of [[los_probability]] at
   `d2d_out = max(d2D - d2d_in, 0)`. The caller chooses the `los_probability` model and the `o2i_loss` models and
   weights (TR 38.901 Tables 7.4.2-1, 7.4.3-2). The states assign each link to a scenario and give the `o2i` flags of
   [[ssf_clusters]]; steps 3 to 6 run per scenario
3. Per BS site and scenario, once, with one seed for all sets: [[gbsm_init]] of the random sets ([[random_sets]])
   in the table below, with the rotation of each set (passed on to step 4); `'lsf'` with the link positions for the
   bias removal
4. [[gbsm_draw]] of each set at the links (the `'ray'` set of `i_freq = 0` with `center_freq`, the list later passed to
   [[ssf_rays]]); [[path_loss]] (`pl_dB`, `sf_sigma_dB`; column 11 of the `'lsf'` set as `rnd_he`); [[lsp_generate]]
   with `sf_sigma_dB` (`lsp`, `abs_toa`, `gr_eps`, `eod_offset_deg`, `lsp_mu`, `lsp_sigma` for step 5)
5. [[ssf_clusters]] (`n_cluster` is the caller's choice) and [[ssf_rays]] (one ray struct per link), called as in the
   table below
6. Per link and segment: [[ssf_scatterers]] if the mobility is `'drift'`; then [[gbsm_channel]] with the
   link gain (see Terms) as `link_gain_dB` (TR methods: once per ray struct, which holds one frequency; `'quadriga'`:
   once per `i_freq`), or [[ssf_paths]] for other channel functions

| Method | Random sets (`set_type`, `i_freq`) | Calls in step 5 |
| --- | --- | --- |
| `'38.901'` | `'lsf'`; `'cluster'` (`'sns'` for visibility regions); `'clsf'` and `'ray'` per frequency `k` | per frequency `k`: [[ssf_clusters]] and [[ssf_rays]] (`i_freq = 1`) with slice `k` of all per-frequency inputs (`center_freq`, `lsp`, `lsp_mu`, `lsp_sigma`, `rnd_freq`, `rnd_ray`, `eod_offset_deg`, `gr_eps`) |
| `'38.901_MF'` | as `'38.901'` | [[lsp_generate]] at the anchor frequency with the same `rnd` gives `lsp_anchor`; [[ssf_clusters]] once; [[ssf_rays]] per frequency `k` with `i_freq = k` |
| `'38.901_LB'`, `'38.901_MF_LB'` | as `'38.901'` | as `'38.901'` and `'38.901_MF'`; the ray model of TR 38.901 clause 7.6.2.2 (table in [[ssf_rays]]), `NumSubPaths` rays per cluster |
| `'quadriga'` | `'lsf'`; `'cluster'` (or `'sns'`); `'ray'` with `i_freq = 0` | [[ssf_clusters]] and [[ssf_rays]] once for all frequencies |

For moved positions, evaluate [[gbsm_draw]] (`'lsf'`), [[path_loss]], [[lsp_generate]] and for indoor UTs [[o2i_loss]]
again with the same SOS phases: they give the link gain (see Terms) and `kf_ratio` = KF(position) / KF(drop) from
slice 2 of `lsp`. Ray structs can also come from path data, with [[gbsm_paths2rays]] (e.g. of [[qrt_file_read]]),
or be filled directly (fields in [[gbsm_rays]]); continue with step 6.<br><br>

**Terms**, with the TR 38.901 names where they exist:

- **Scenario**: type of environment with its statistics: numeric fields `scenpar`, path-loss model, short names (one
  conf file)
- **Link**: one Tx-Rx pair of a batch (column `l` of `rx_pos`)
- **Drop**: one realization of LSPs, clusters and rays at the link positions; the positions the ray data refer to
- **Cluster**: one of the N NLOS clusters of a link: delay, power, angles (TR 38.901 clause 7.5 steps 5 to 7)
- **Slot**: column of the [[ssf_clusters]] outputs: 1 LOS, 2 ground reflection (GR, if enabled), then the N clusters
- **Sub-cluster**: one of the three parts of a split cluster (step 11, Table 7.5-5)
- **Ray**: one of the `NumSubPaths` rays of a cluster, or the LOS or GR ray
- **Kept ray**: a LOS or GR ray, or an NLOS ray with power > 0 at some frequency (at `i_freq` in
  [[gbsm_channel]])
- **Path**: a propagation path as `get_channels_*` take it and QRT files store it; [[ssf_paths]] makes one per kept ray

- **Tap**: rays summed in one output tap: the LOS ray, the GR ray, a sub-cluster (TR methods) or a cluster
  (`'quadriga'`)
- **Snapshot**: one Tx and Rx position and orientation at which coefficients are computed
- **Segment**: the snapshots of one drop over which the ray data are kept
- **Mobility**: how the paths follow moved ends within a segment: `'phase'` (plane waves; the phase of each ray turns,
  delays and angles stay fixed) or `'drift'` (spherical waves; the scatterers stay fixed, delays and angles follow the
  ends). Default: `'phase'` for the TR methods, `'drift'` for `'quadriga'`; how far an end may move:
  [[ssf_paths]]
- **Scatterer**: first-bounce (FBS) and last-bounce (LBS) interaction point of a ray; one point for LOS (direct line)
  and GR (ground)
- **Coefficient power**: power of a ray without link gain and oxygen loss (field `power` of the ray struct): the powers
  of TR 38.901 eq. (7.5-30) split over the rays, GR as [[ssf_clusters]] sets it; for data from paths the path gain
- **Path gain**: linear power gain of a path including link gain and oxygen loss
- **Link gain**: `-pl_dB - loss_dB + 10·lg(SF)` in dB of a link at a position and frequency (`link_gain_dB`), with
  `pl_dB` of [[path_loss]], `loss_dB` of [[o2i_loss]] (0 outdoors) and SF the linear shadow fading, slice 3 of `lsp`
- **Random set**: the spatially correlated random values of one `set_type` and `i_freq` ([[random_sets]])
- **Generator**: one spatially correlated random field, a
  [sum-of-sinusoids (SOS)](mex_api.html#sec-sum-of-sinusoids-random-number-generator) generator; one column of a random
  set
- **SOS phases**: the random phases of the sinusoids of the generators of a random set (`sos_phase`); evaluated at
  positions, they give its random values. "Phase" alone is the phase of a coefficient, path or ray
- **Block**: the generators of one random quantity in a set

**Model properties**:

- **Close UTs**: UTs closer than `SC_lambda` get correlated clusters and rays (TR 38.901 clause 7.6.3.1). In `'38.901'`
  and `'38.901_MF'`, the tap fading of separately dropped UTs then stays correlated over metres instead of a few
  wavelengths (tap-power correlation 0.5 at about 0.3·`SC_lambda`, 0.1 at 0.8·`SC_lambda`); `'quadriga'` and the `_LB`
  methods, whose ray delays change over about 1.6·c·c_DS/c_ASA, avoid this from about two wavelengths on (with the
  preset `Exp256`, nearer UTs decorrelate faster than a moved UT)
- **Separate drops and motion**: in all methods, the cluster delays and angles of separately dropped UTs change faster
  than for a moved UT, so their single-frequency channel and Doppler are wrong at small distances: for close UTs, drop
  once and move them with [[ssf_paths]] or [[gbsm_channel]]
- **Several bands**: `'quadriga'` uses one ray set, so the fading is correlated across bands; the TR methods draw
  coupling, XPR and phases per frequency (the `_LB` methods also the ray offsets and delays), so it is independent, also
  with `'38.901_MF'`, which keeps the delays and angles
- **Path phase**: the coefficients of all paths include the phase −2π·`path_length`/λ. TR 38.901 eq. (7.5-22) has no
  such phase for NLOS rays, so the single-frequency channels of nearby, separately dropped UTs are less correlated than
  in the TR. For metric 6 of Table 7.8-5 (TR methods), use the flags `'rays'` and `'phase'` of
  [[gbsm_channel]], and multiply only the coefficients of the NLOS paths (`path_type` 2) by
  exp(+j·2π·`path_length`/λ) before summing the paths. Taps have no `path_length`, and in mobility `'drift'` the factor
  would also remove the Doppler shift of a moving UT. With the UT orientation of Table 7.8-2 (β = 90°, random headings),
  the correlation stays low also with this factor

**Conventions.** `N = NumClusters - 1` is the number of NLOS clusters: `NumClusters` counts the LOS slot. Positions are
in m; in the batch functions one column (x, y, z) per link: `rx_pos` is `[3, n_link]` (empty: no links), `tx_pos` is
`[3, 1]` (one Tx for all links) or `[3, n_link]`; heights are the z coordinates. The one-link functions take a position
as a `[3]` vector, and [[gbsm_channel]] one column per snapshot; scatterer positions are `[3, n]`. Angles
are elevations, not TR zenith angles (EOD, EOA, ESD for ZOD, ZOA, ZSD; also in the conf-file keys): in rad in the GCS,
azimuth in [-pi, pi), elevation in [-pi/2, pi/2] with +pi/2 up. Path types: 0 LOS, 1 GR, 2 NLOS. Tap index: rays with
equal index form one tap; [[ssf_rays]] gives 3·(s - 1) + i, with s the slot and i the sub-cluster (0, 1, 2) of a split
cluster, else 0 (LOS 0, GR 3, the first NLOS cluster 3 without and 6 with GR). Path types and tap indices are labels,
not indices: the wrappers do not shift them. Defaults follow TR 38.901 except two deliberate library choices: the SOS
preset `Comb256` ([[gbsm_init]], [[gbsm_draw]]) and `method = 'quadriga'` of [[gbsm_paths2rays]]; the other
variants are options. Units: frequencies in Hz, path loss in dB, DS in s, KF, SF and XPR as linear power ratios, spreads
and `_deg` offsets in degrees; conf-file keys and `scenpar` fields have the units of the file comments (e.g.
`PerClusterDS` in ns).
SECTION_DESC!*/

/*!SECTION_DESC
# random_sets
Random sets

A **random set** holds the spatially correlated random values that one step of the GBSM needs per link: those of the
large-scale parameters, of the clusters or of the rays. Each column comes from one sum-of-sinusoids (SOS) generator.
[[gbsm_init]] draws the SOS phases of a set, once per BS site and scenario; [[gbsm_draw]] evaluates them at the
links. Nearby links get similar values, links far apart independent ones. The functions in the column "Used by" turn the
values into the model quantities.

With `N = NumClusters - 1` NLOS clusters and `M = NumSubPaths` rays per cluster, columns counted from 1:

| Set type | Columns | Content | Used by |
| --- | --- | --- | --- |
| `lsf` | 11 | large-scale parameters, absolute TOA, ground permittivity, environment height | [[lsp_generate]] `rnd`, [[path_loss]] `rnd_he` |
| `cluster` | `9·N` | delays of the clusters, signs and offsets of their angles | [[ssf_clusters]] `rnd` |
| `sns` | `13·N + 5` | the columns of `cluster`, then the visibility regions (TR 38.901 clause 7.6.14.1.3) | [[ssf_rays]] `rnd_cluster`, [[ssf_clusters]] `rnd` |
| `clsf` | `N` | per-cluster shadowing at one frequency | [[ssf_clusters]] `rnd_freq` |
| `ray` | `14·N·M + N` | coupling, XPR, initial phases and polarization variability of the rays; ray delays | [[ssf_rays]] `rnd_ray` |

- **Frequency index** `i_freq`: `clsf` has one set per frequency `k` (`i_freq = k`, `k >= 1`); `ray` has one set for all
  frequencies (`i_freq = 0`, method 'quadriga') or one per frequency (TR methods); the other sets do not use it
- **Decorrelation distance**: `SC_lambda` for all columns except those of `lsf` (table below) and block 14 of `ray`:
  1.6·c·c_DS / `PerClusterAS_A` (in rad), within 0.1 m to 10 km, with the c_DS of frequency `k` or, for `i_freq = 0`,
  the mean c_DS over `center_freq`; at the Tx in dual mobility `PerClusterAS_D` in place of `PerClusterAS_A`. A
  decorrelation distance of 0 is used as 0.1 m
- **Distribution**: Normal(0,1), except where the tables say Uniform(0,1)

**Columns of `lsf`**:

| Column | Content | Distribution | Decorrelation distance |
| --- | --- | --- | --- |
| 1 to 8 | DS, KF, SF, ASD, ASA, ESD, ESA, XPR | Normal(0,1) | `DS_lambda` ... `XPR_lambda` |
| 9 | absolute TOA | Normal(0,1) | `absTOA_lambda` |
| 10 | ground permittivity | Uniform(0,1) | `SC_lambda` |
| 11 | environment height hE of the UMa path loss | Uniform(0,1) | `SF_lambda` |

**Columns of `cluster`**: a block is one random quantity with one column per NLOS cluster `n` (1 to `N`);
block `b` is in column `b·N + n`:

| Block | Content | Distribution |
| --- | --- | --- |
| 0 | delay of the cluster | Uniform(0,1) |
| 1 to 4 | signs of the AOD, AOA, EOD and EOA offsets | Normal(0,1) |
| 5 to 8 | AOD, AOA, EOD and EOA offsets | Normal(0,1) |

`clsf` holds one such block: the shadowing of cluster `n` in column `n`.

**Columns of `sns`**: columns 1 to `9·N` are those of `cluster`; then four values per NLOS cluster
`n` and for the LOS path, and Pr_sns. These columns are self-mirrored (dual mobility, see [[gbsm_draw]]):

| Column, NLOS cluster `n` | Column, LOS | Content | Distribution |
| --- | --- | --- | --- |
| `9·N + n` | `13·N + 1` | x_n; the cluster is affected if x_n < Pr_sns | Uniform(0,1) |
| `10·N + n` | `13·N + 2` | delta_n | Normal(0,1) |
| `11·N + n` | `13·N + 3` | the draw of a | Uniform(0,1) |
| `12·N + n` | `13·N + 4` | the corner of the visible rectangle (two equiprobable bits from one value) | Uniform(0,1) |
| | `13·N + 5` | Pr_sns | Uniform(0,1) |

**Columns of `ray`**: a block is one random quantity with one column per ray `m` (1 to `M`) of NLOS
cluster `n` (1 to `N`), or one column per cluster (block 13); block `b` is in the column given:

| Block | Content | Column | Distribution |
| --- | --- | --- | --- |
| 0 to 3 | coupling ranks of AOD, AOA, EOD, EOA | `b·N·M + (n - 1)·M + m` | Normal(0,1) |
| 4 | XPR of the ray | `4·N·M + (n - 1)·M + m` | Normal(0,1) |
| 5 to 8 | initial phases θθ, θφ, φθ, φφ | `b·N·M + (n - 1)·M + m` | Normal(0,1) |
| 9 to 12 | polarization power variability of θθ, θφ, φθ, φφ | `b·N·M + (n - 1)·M + m` | Normal(0,1) |
| 13 | XPR of the cluster | `13·N·M + n` | Normal(0,1) |
| 14 | ray delay of 'quadriga' and the `_LB` methods | `13·N·M + N + (n - 1)·M + m` | Uniform(0,1) |
SECTION_DESC!*/

/*!SECTION_DESC
# gbsm_rays
Ray struct

- Holds the rays of one link at one drop, without antennas: per ray the delay, power, departure and arrival angles and
  polarization, with the Tx and Rx positions the data refer to. [[gbsm_channel]] turns it into channel
  coefficients with the antennas, [[ssf_paths]] into paths at moved positions
- Written by [[ssf_rays]] (from the clusters of a scenario) or by [[gbsm_paths2rays]] (from path data, e.g. of a
  ray tracer); [[ssf_scatterers]] adds the scatterer positions that the mobility `'drift'` needs
- [[ssf_rays]] returns a 1xN struct array with one struct per link, [[generate_rays]] a cell array with one 1xN struct
  array per link (one struct per frequency object)

| Field | Class, size | Meaning | Set by |
| --- | --- | --- | --- |
| `method` | char | Model that made the rays: `'38.901'`, `'38.901_MF'`, `'38.901_LB'`, `'38.901_MF_LB'` or `'quadriga'`; sets the GR power law and the default mobility | all |
| `tx_pos`, `rx_pos` | double, `[3, 1]` | Tx and Rx position in [m] the ray data refer to | all |
| `center_freq` | double, `[n_freq, 1]` | Carrier frequencies in [Hz] | all |
| `delay` | double, `[n_ray, 1]` | Delays in [s] relative to the direct path, whose delay is the Tx-Rx distance / c | all |
| `power` | double, `[n_ray, n_freq]` | Ray powers (linear) without the link gain; for data from paths the path gain | all |
| `aod`, `eod`, `aoa`, `eoa` | double, `[n_ray, 1]` | Departure and arrival azimuth and elevation in [rad], GCS | all |
| `polmat` | double, `[8, n_ray, n_freq]` | Polarization transfer (Jones) matrix of each ray including its initial phase: the 2×2 matrix in column-major order with real and imaginary parts interleaved, ReVV, ImVV, ReHV, ImHV, ReVH, ImVH, ReHH, ImHH (first letter Rx, second Tx; V = θ, H = φ) | all |
| `path_type` | uint32, `[n_ray, 1]` | 0 = LOS, 1 = GR (ground reflection), 2 = NLOS | all |
| `tap` | uint32, `[n_ray, 1]` | Tap index; the rays with equal index are summed into one tap. [[ssf_rays]] numbers them `3·s + k` with the slot `s` (0 LOS, then 1 GR if enabled, then the NLOS clusters) and `k` = 0, or 0 to 2 for the sub-clusters where [[ssf_rays]] splits a cluster (TR 38.901 step 11) | all |
| `gr_eps` | complex double, `[n_freq, 1]` or empty | Complex relative permittivity of the ground, imaginary part >= 0; needed only where a GR ray is recomputed (mobility `'drift'` with moved ends) | [[ssf_rays]], [[gbsm_paths2rays]] |
| `fbs_pos`, `lbs_pos` | double, `[3, n_ray]` or empty | First- and last-bounce scatterer of each ray in [m]; needed by the mobility `'drift'` | [[ssf_scatterers]], [[gbsm_paths2rays]] |
| `fallback` | uint32, `[n_ray, 1]` or empty | 1 where [[ssf_scatterers]] found no scatterers at least `d_min` from both ends that fit the delay; the ray then has its scatterers at `d_min` and a longer path than `delay` says | [[ssf_scatterers]] |
| `vis_region` | double, `[4, n_ray, n_freq]` or empty | Visibility region of each ray at the Tx array, see Notes | [[ssf_rays]] (flag `'sns'`) |

- **Inputs and outputs**: on output all fields are present, empty where not set. As input, the fields set by all are
  required and the others may be missing (then empty); integer fields accept any real class. Unknown fields are an
  error unless the field `strict` is `false` (see [General usage notes](mex_api.html#sec-general-usage-notes))
- **Codes**: `path_type` and `tap` are codes, not indices, so they are not shifted to 1-based
- **How far an end can move**: the validity scales `b_med` and `b_eff` of [[ssf_scatterers]] set the distance an end can
  move from the ray-data position before the mobility model gets inaccurate, `limit` of [[gbsm_channel]] (see
  [[ssf_paths]])
- **Scatterers**: a struct has scatterers when `fbs_pos` has `n_ray` columns (a struct with no rays counts as having
  them). [[ssf_scatterers]] overwrites given scatterers, so solve rays without scatterers separately and concatenate
  the fields
- **Rays from another source**: when you add them to a struct, give them tap indices it does not use yet; at most one LOS and one GR ray and one
  `method` for all rays
- **Visibility regions** (`vis_region`, TR 38.901 clause 7.6.14.1.3): only a rectangle at one corner of a large Tx
  array sees a ray in full
  - Per ray and frequency, `vis_region` holds four values: the azimuth in [rad] (GCS) that points to the visible side,
    the visible vertical side (+1 upper, -1 lower), and the width and height of the rectangle as parts of the array
    (0 to 1). Empty, or width and height 1: the whole array sees the ray
  - Elements outside the rectangle receive the ray weaker: [[gbsm_channel]] scales its amplitude at element `e` by
    $\sqrt{\alpha_e}$, $\alpha_e = \exp(-13\, d_e / D)$ (eq. (7.6-58)), with `d_e` the distance of the element from
    the rectangle and D the distance from the inner corner of the rectangle to the opposite corner of the array
  - Array axes: horizontal is the direction in which the elements spread most (local x-y plane), vertical the local
    z-axis; width and height refer to the spans of [[calc_aperture]]. The visible side is the end that points towards
    the azimuth (with `tx_orientation`), so co-sited sectors share a region but see it from their own orientation. A
    single element sees every ray in full
- **Extreme inputs**: extreme but finite inputs (e.g. an XPR of 1000 dB, `kf_ratio` or positions near the range of
  double) can give non-finite fields or outputs; the error message of the function that reads the struct then names
  the field, not the input
SECTION_DESC!*/

/*!MD
# CONF_FILE_READ
Read and validate a scenario configuration file

- A scenario, e.g. urban macro-cell without line of sight, is described by a
  [scenario configuration file](formats.html#conf) (conf file): its statistics as numeric keys, the path-loss model with
  its parameters, and short names. Reading it is the first step of a GBSM simulation
- The TR 38.901 scenarios ship with the library and are found by name, e.g. `'UMa_NLOS'` ([[conf_file_list]] lists
  them); own files are found by name in `dirs` or read by their path
- Returns the numeric keys as the struct `scenpar`, which the other functions of this section take, and the path-loss
  model and parameters `plpar` for [[path_loss]]

## Usage:
```
[ scenpar, plpar, lsp_xcorr, lsp_xcorr_chk, short_names, ignored_keys ] = ...
    quadriga_lib.conf_file_read( fn, flags, dirs );
```

## Inputs:
- **`fn`** — Path to a conf file, or the name or short name of a scenario, e.g. `'UMa_NLOS'` (see [[conf_file_list]]); a
  value without `.conf` and without a folder is a name (Notes); string
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default (omitted, `[]` or `{}`): none
  - `'nocheck'`: only the line grammar is checked; without it, also the values, as in [[scenpar_validate]]
- **`dirs`** — Folders searched for a name before the folder of the shipped files, in this order; one folder as a string
  or several as a cell array of strings; default (omitted or `[]`): only the shipped files

## Outputs:
- **`scenpar`** — Scenario parameters; struct with all scenario fields as double scalars in the canonical order of
  [[scenpar_validate]]
- **`plpar`** — Path-loss parameters; struct with the field `model` (string, only if the file states `PL_model`)
  followed by one field per `PL_` key in file order, named without the prefix `PL_`; each is a row vector with one or
  more values; `[]` if the file has no `PL_` key
- **`lsp_xcorr`** — LSP cross-correlation matrix, see [[scenpar_validate]]; `[8, 8]`
- **`lsp_xcorr_chk`** — `true` if `lsp_xcorr` is positive definite; `false` is no error here, but [[lsp_generate]]
  raises an error for the scenario; logical
- **`short_names`** — Values of all `ShortName` lines in file order; cell array of strings; `[n_short, 1]`
- **`ignored_keys`** — Unknown keys, each once, in the order of their first occurrence; cell array of strings;
  `[n_ignored, 1]`

## Notes:
- **Names**: a name finds the file `<name>.conf` in the folders of `dirs`, then in the folder of the shipped files (the
  first folder wins); else a short name of a shipped file, which stands for the name of that file, found the same way;
  else the first file in `dirs` with that short name, the files of a folder in byte-wise sorted order. So a file
  `UMa_NLOS.conf` in `dirs` replaces the shipped file of that short name, as does a copy under the full name of the
  shipped file; a renamed copy does not
- **Errors**: raises an error if the file, or a conf file searched for a short name, cannot be opened or is a directory,
  or for a name that no file has; with file name and line number for a line that does not follow the
  [conf file syntax](formats.html#conf-syntax) or, without the flag `'nocheck'`, for a value that fails
  [[scenpar_validate]]
- **Outputs and C++**: the path-loss model `pl_model` is the field `model` of `plpar`, the C++ outputs `key_order` and
  `pl_order` set the order of the fields, and `lsp_xcorr_pd` is called `lsp_xcorr_chk`

## See also:
- [[conf_file_list]] (the scenarios and their files)
- [[conf_file_write]] (write a conf file)
- [[scenpar_validate]] (value checks and defaults)
- [[path_loss]] (takes `plpar`)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 1 || nrhs > 3)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 6)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const std::string fn = qd_mex_get_string(prhs[0], "", "fn");
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 2) ? nullptr : prhs[1], {}, "flags");

    // Folders searched for a name; a char array is one folder, also when it is empty (= current folder); [] or omitted:
    // none
    std::vector<std::string> dirs;
    if (nrhs > 2)
    {
        const mxArray *dirs_in = qd_mex_char_from_string(prhs[2]); // MATLAB string objects
        if (mxIsChar(dirs_in))
            dirs.push_back(qd_mex_get_string(dirs_in, "", "dirs"));
        else if (mxIsCell(dirs_in))
            dirs = qd_mex_get_strings(dirs_in, "dirs");
        else if (!mxIsEmpty(dirs_in))
            mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Input 'dirs' must be a string or a cell array of strings.");
    }

    std::unordered_map<std::string, double> scenpar;
    std::unordered_map<std::string, std::vector<double>> plpar;
    std::string pl_model;
    std::vector<std::string> key_order, pl_order, short_names, ignored_keys;
    arma::mat lsp_xcorr;
    bool lsp_xcorr_chk = false;

    if (nlhs > 2)
        plhs[2] = qd_mex_init_output(&lsp_xcorr, 8, 8);

    arma::mat *p_lsp_xcorr = (nlhs > 2) ? &lsp_xcorr : nullptr;
    std::vector<std::string> *p_short_names = (nlhs > 4) ? &short_names : nullptr;
    std::vector<std::string> *p_ignored_keys = (nlhs > 5) ? &ignored_keys : nullptr;

    CALL_QD(scenpar = quadriga_lib::conf_file_read(qd_conf_file_path(fn, dirs, qd_mex_conf_dir), flags, {}, &pl_model,
                                                   &plpar, p_lsp_xcorr, &lsp_xcorr_chk, &key_order, &pl_order,
                                                   p_short_names, p_ignored_keys));

    // Scenario parameters: numeric keys in canonical order
    plhs[0] = qd_mex_scenpar2struct(scenpar, key_order);

    // Path-loss parameters: model first, then the numeric keys in file order as row vectors
    if (nlhs > 1)
        plhs[1] = qd_mex_plpar2struct(pl_model, plpar, pl_order);

    if (nlhs > 3)
        plhs[3] = mxCreateLogicalScalar(lsp_xcorr_chk);
    if (nlhs > 4)
        plhs[4] = qd_mex_copy2matlab(&short_names);
    if (nlhs > 5)
        plhs[5] = qd_mex_copy2matlab(&ignored_keys);
}
