// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python_types.hpp"

/*!SECTION
Geometry-based stochastic model
SECTION!*/

/*!SECTION_DESC
A **geometry-based stochastic model** (GBSM) generates channels from the statistics of a type of environment,
the *scenario* (e.g. urban macro-cell without line of sight), instead of from the geometry of one site. The functions of
this section implement 3GPP TR 38.901 clause 7.5 steps 2 to 12 (LOS probability, path loss, O2I penetration loss,
large-scale parameters, clusters, rays, the channel coefficients with the antennas, and path loss and shadow fading
applied through the link gain), with the spatial consistency of clause 7.6.3 and further components of clause
7.6.<br><br>

Most users get GBSM channels through [[channel.tr38901]] or the layout functions ([[get_channels_layout]],
[[generate_rays]]), which run these steps for a whole network. The functions of this section are the building blocks:
for own pipelines, for checks against the TR, or to inspect and edit intermediate results.<br><br>

**Parts of this page**:

- **Scenario**: the statistics of a scenario, read from a [scenario configuration file](formats.html#conf) by
  [[conf_file_read]]; the functions that take it complete missing keys and validate it ([[scenpar_validate]]; its error
  messages name the key, also for keys the function itself does not use)
- **Random sets**: spatially correlated random values, so that nearby links get similar channels ([[random_sets]])
- **Large-scale fading**: LOS and indoor states, path loss, shadow fading and the large-scale parameters (LSPs) of each
  link ([[lsf_models]])
- **Small-scale fading**: clusters, rays and their paths at moved positions ([[ssf_models]])
- **Ray data**: the rays of one link ([[gbsm_rays]])

**In Python:**

- The functions are in the submodule `quadriga_lib.gbsm`, e.g. `quadriga_lib.gbsm.lsp_generate`; `gbsm_init`,
  `gbsm_draw`, `gbsm_channel` and `gbsm_paths2rays` are `gbsm.init`, `gbsm.draw`, `gbsm.channel` and `gbsm.paths2rays`

**Terms**, with the TR 38.901 names where they exist:

| Term | Meaning |
| --- | --- |
| Scenario | A type of environment with its statistics: the numeric keys `scenpar`, a path-loss model and short names, stored in one conf file. |
| Link | One Tx-Rx pair of a batch, column `l` of `rx_pos`. |
| Drop | One realization of the LSPs, clusters and rays at the link positions. The ray data refer to these positions. |
| Segment | The snapshots of one drop over which the ray data are kept. The ray data are valid only up to the validity limit of the path model, about 0.1 to 1 m with `"phase"` and 1.5 to 12 m with `"drift"` ([[ssf_models]]). |
| Path model | How the paths of the ray data follow moved Tx and Rx positions within a segment: the flags `"phase"` (plane waves) and `"drift"` (spherical waves), see [[ssf_models]]. |
| Snapshot | One sample of the channel ([Channel data and processing](python_api.html#sec-channel-data-and-processing)): one Tx and Rx position and orientation at which the coefficients are computed. |
| Cluster | One of the $N$ = `NumClusters` - 1 NLOS clusters of a link, with a delay, a power and angles. |
| Ray | One of the `NumSubPaths` rays of a cluster, or the LOS or ground-reflection (GR) ray. As in [Channel data and processing](python_api.html#sec-channel-data-and-processing), a ray has a power, a delay and a direction at each end, but no route. |
| Path | A path as [[channel.planar]], [[channel.spherical]], [[channel.multifreq]] and QRT files take it, with a first- and a last-bounce scatterer. [[ssf_paths]] makes one per kept ray ([[ssf_models]]). |
| Coefficient power | The power of a ray without link gain and oxygen loss (key `power` of the ray dict). |
| Path gain | The linear power gain of a path, with link gain and oxygen loss. |
| Link gain | The path loss, O2I loss and shadow fading of a link in dB (`link_gain_dB`), see [[lsf_models]]. |

**Workflow** for one drop of a set of links:

1. Scenarios: [[conf_file_read]], one file per LOS and indoor state
2. Link states: the caller draws the indoor and LOS state of each link from their probabilities ([[los_probability]],
   and [[o2i_loss]] for indoor UTs); they choose the scenario of each link ([[lsf_models]])
3. Random sets: [[gbsm.init]] once per BS site and scenario, [[gbsm.draw]] at the links ([[random_sets]])
4. Large-scale fading: [[path_loss]], [[lsp_generate]] and the O2I loss of step 2 give the link gain and the LSPs
   ([[lsf_models]])
5. Small-scale fading: [[ssf_clusters]] and [[ssf_rays]] give the ray data, called per method as in [[ssf_models]]
6. Channel: [[gbsm.channel]] per link and segment ([[ssf_scatterers]] first for `"drift"`), or [[ssf_paths]] for other
   channel functions and [QRT path files](formats.html#qrt)

For moved positions, evaluate the `"lsf"` set and the large-scale fading again with the same sum-of-sinusoids (SOS)
phases, then step 6 ([[lsf_models]]). Ray data can also come from path data ([[gbsm.paths2rays]]).<br><br>

**Conventions**:

- **Angles**: Elevations, not the TR zenith angles (EOD, EOA, ESD for ZOD, ZOA, ZSD; also in the conf-file keys);
  azimuth in $[-\pi, \pi)$, elevation in $[-\pi/2, \pi/2]$ with $+\pi/2$ up, in the GCS
- **Positions**: The batch functions take one column (x, y, z) per link, `rx_pos` with `n_link` columns and `tx_pos` as
  `(3, n_link)` or `(3, 1)`; the one-link functions take one position, [[gbsm.channel]] one column per snapshot
- **Units of the model quantities**: DS in s; KF, SF and XPR as linear power ratios; spreads and `_deg` offsets in
  degrees; conf-file and `scenpar` keys in the units of the file comments (e.g. `PerClusterDS` in ns)
- **Defaults that differ from TR 38.901**: `method = "quadriga"` of [[gbsm.paths2rays]]
- **SOS preset**: [[gbsm.init]] and [[gbsm.draw]] use `Exp256`, the TR default (clause 7.4.4), as do the layout
  functions for the TR methods; the layout functions use `Comb256` for `"quadriga"`, so pass it in own `"quadriga"`
  pipelines to match them
SECTION_DESC!*/

/*!SECTION_DESC
# random_sets
Random sets

A **random set** holds the spatially correlated random values that one step of the GBSM needs per link: those of the
large-scale parameters, of the clusters or of the rays. Each column comes from one
[sum-of-sinusoids (SOS)](python_api.html#sec-sum-of-sinusoids-random-fields) generator. [[gbsm.init]] draws
the SOS phases of a set, once per BS site and scenario; [[gbsm.draw]] evaluates them at the links. Nearby links get
similar values, links far apart independent ones. The functions in the column "Used by" turn the values into the model
quantities.

With $N$ = `NumClusters` - 1 NLOS clusters and $M$ = `NumSubPaths` rays per cluster:

| Set type | Columns | Content | Used by |
| --- | --- | --- | --- |
| `lsf` | 11 | large-scale parameters, absolute TOA, ground permittivity, environment height | [[lsp_generate]] `rnd`, [[path_loss]] `rnd_he` |
| `cluster` | `14·N + 5` | delays of the clusters, signs and offsets of their angles; near-field scales (TR 38.901 clause 7.6.13) and visibility regions (clause 7.6.14.1.3) | [[ssf_clusters]] `rnd`, [[ssf_rays]] `rnd_cluster` |
| `clsf` | `N` | per-cluster shadowing at one frequency | [[ssf_clusters]] `rnd_freq` |
| `ray` | `14·N·M + N` | coupling, XPR, initial phases and polarization variability of the rays; ray delays | [[ssf_rays]] `rnd_ray` |

Sets per method: the TR methods (`"38.901"`, `"38.901_MF"` and the `_LB` methods) use `lsf`, `cluster`, and `clsf` and
`ray` once per frequency; `"quadriga"` uses `lsf`, `cluster` and one `ray` set with `i_freq = -1`.

- **Frequency index** `i_freq`: index into the center frequencies `center_freq`, 0-based. `clsf` has one set per carrier
  frequency (`i_freq >= 0`); `ray` has one set for all frequencies (`i_freq = -1`, method "quadriga") or one
  per frequency (TR methods); the other sets do not use it
- **Decorrelation distances**: see **Spatial consistency** in [[ssf_models]]
- **Distribution**: Normal(0,1), except where the tables say Uniform(0,1)

**Columns of `lsf`**:

| Column | Content | Distribution | Decorrelation distance |
| --- | --- | --- | --- |
| 0 to 7 | DS, KF, SF, ASD, ASA, ESD, ESA, XPR | Normal(0,1) | `DS_lambda` ... `XPR_lambda` |
| 8 | absolute TOA | Normal(0,1) | `absTOA_lambda` |
| 9 | ground permittivity | Uniform(0,1) | `SC_lambda` |
| 10 | environment height hE of the UMa path loss | Uniform(0,1) | `SF_lambda` |

**Columns of `cluster`**: a block is one random quantity with one column per NLOS cluster `n` (0 to `N - 1`); block `b`
is in column `b·N + n`:

| Block | Content | Distribution |
| --- | --- | --- |
| 0 | delay of the cluster | Uniform(0,1) |
| 1 to 4 | signs of the AOD, AOA, EOD and EOA offsets | Normal(0,1) |
| 5 to 8 | AOD, AOA, EOD and EOA offsets | Normal(0,1) |
| 9 | near-field scale $s_\mathrm{TRP}$ of the cluster, by the inverse CDF of its Beta distribution ([[ssf_models]]) | Uniform(0,1) |

`clsf` holds one such block: the shadowing of cluster `n` in column `n`.

Then the visibility regions: four values per NLOS cluster `n` and for the LOS path, and $\mathrm{Pr}_\mathrm{sns}$, with
the symbols of [[ssf_models]]. Block 9 and these columns are self-mirrored (flag `"dual"`, see [[gbsm.draw]]):

| Column, NLOS cluster `n` | Column, LOS | Content | Distribution |
| --- | --- | --- | --- |
| `10·N + n` | `14·N` | $x_n$; the cluster is affected if $x_n < \mathrm{Pr}_\mathrm{sns}$ | Uniform(0,1) |
| `11·N + n` | `14·N + 1` | $\delta_n$ | Normal(0,1) |
| `12·N + n` | `14·N + 2` | the draw of the width part $a/W$ | Uniform(0,1) |
| `13·N + n` | `14·N + 3` | the corner of the visible rectangle (two equiprobable bits from one value) | Uniform(0,1) |
| | `14·N + 4` | $\mathrm{Pr}_\mathrm{sns}$ | Uniform(0,1) |

**Columns of `ray`**: a block is one random quantity with one column per ray `m` (0 to `M - 1`) of NLOS cluster `n` (0
to `N - 1`), or one column per cluster (block 13); block `b` is in the column given:

| Block | Content | Column | Distribution |
| --- | --- | --- | --- |
| 0 to 3 | coupling ranks of AOD, AOA, EOD, EOA | `b·N·M + n·M + m` | Normal(0,1) |
| 4 | XPR of the ray | `4·N·M + n·M + m` | Normal(0,1) |
| 5 to 8 | initial phases θθ, θφ, φθ, φφ | `b·N·M + n·M + m` | Normal(0,1) |
| 9 to 12 | polarization power variability of θθ, θφ, φθ, φφ | `b·N·M + n·M + m` | Normal(0,1) |
| 13 | XPR of the cluster | `13·N·M + n` | Normal(0,1) |
| 14 | ray delay of "quadriga" and the `_LB` methods | `13·N·M + N + n·M + m` | Uniform(0,1) |
SECTION_DESC!*/

/*!SECTION_DESC
# lsf_models
Large-scale fading

Large-scale fading (LSF) changes slowly, over tens of meters: whether a link has line of sight, whether the UT is
indoors, the path loss and shadow fading, and the large-scale parameters (LSPs) that set the spreads of the small-scale
fading. All of it is spatially consistent: nearby links get similar values.

**Link states.** Each link has an indoor state and a LOS state; together they choose its scenario, one conf file per
state. The library gives the LOS probability; the caller draws the states with spatially correlated Uniform(0,1) values
of its own SOS generators ([[sos.init]], [[sos.rand]]):

- Indoor: the value at the decorrelation distance `IO_state_lambda` of the O2I files below an indoor ratio of the
  caller's choice (e.g. TR 38.901 Table 7.2-1). For indoor UTs, [[o2i_loss]] gives the penetration loss `loss_dB` and
  the indoor distance `d2d_in`, with the models and weights of the caller's choice (Table 7.4.3-2)
- LOS: the value at `LOS_state_lambda` of the NLOS file below `p_los` of [[los_probability]] at the 2D outdoor distance
  `d2d_out`, $d_\mathrm{2D,out} = \max(d_\mathrm{2D} - d_\mathrm{2D,in}, 0)$, with $d_\mathrm{2D,in}$ = `d2d_in` (0
  outdoors)
- The states also give the `o2i` flags of [[ssf_clusters]]

**Link gain** of a link at a position and frequency, in dB:
$$ G = -PL - L_\mathrm{O2I} + 10 \log_{10} SF $$
with PL the `pl_dB` of [[path_loss]], $L_\mathrm{O2I}$ the `loss_dB` of [[o2i_loss]] (0 outdoors) and SF the linear
shadow fading of [[lsp_generate]] (slice 2 of `lsp`). [[path_loss]] also gives the SF standard deviation `sf_sigma_dB`
that [[lsp_generate]] takes. [[gbsm.channel]] and [[ssf_paths]] take the link gain as `link_gain_dB`.

**LSPs** ([[lsp_generate]]): DS, KF, SF, ASD, ASA, ESD, ESA and XPR of each link and frequency, log-normal and
correlated with each other; their means and deviations come from the scenario keys
([Large-scale parameters](formats.html#conf-lsp)), their random values from the `"lsf"` set ([[random_sets]]), each LSP
decorrelating over its key `<LSP>_lambda`. They set the clusters and rays ([[ssf_models]]).

**Moved positions.** Within a segment the ray data stay fixed, but the LSF changes. Evaluate [[gbsm.draw]] (`"lsf"`),
[[path_loss]], [[lsp_generate]] and for indoor UTs [[o2i_loss]] again at the new positions with the same SOS phases:
they give the link gain and `kf_ratio` = KF(position) / KF(drop) (slice 1 of `lsp`) for [[gbsm.channel]] or
[[ssf_paths]]. Keep the environment height hE (column 10 of the `"lsf"` set, `rnd_he` of [[path_loss]]) at its value at
the segment start, so that the path loss beyond the breakpoint does not step along the track ([[path_loss]]).
SECTION_DESC!*/

/*!SECTION_DESC
# ssf_models
Small-scale fading

The small-scale fading (SSF) part of the model turns the LSPs of a link into clusters ([[ssf_clusters]]) and the
clusters into rays ([[ssf_rays]]); [[ssf_scatterers]], [[ssf_paths]] and [[gbsm.channel]] then give the paths and the
channel at moved Tx and Rx positions, the latter with the antennas. Five methods, chosen by `method` of [[ssf_clusters]]
and [[ssf_rays]]:

- `"38.901"`: TR 38.901 clause 7.5 steps 5 to 11 at one frequency
- `"38.901_MF"`: the multi-frequency method of TR 38.901 clause 7.6.5.1 as written, with the LSPs at an anchor
  frequency; use it where the TR method for several frequencies is required
- `"38.901_LB"`, `"38.901_MF_LB"`: the clusters of `"38.901"` and `"38.901_MF"` with the rays of TR 38.901 clause
  7.6.2.2 for large bandwidths and arrays
- `"quadriga"`: the model of [Jaeckel et al. 2019](publications.html#jaeckel-2019-d2d), with the LOS direction added to
  the cluster offsets; for tracks, several frequencies and device-to-device links

| Property | `"38.901"` | `"38.901_MF"` | `_LB` methods | `"quadriga"` |
| --- | --- | --- | --- | --- |
| Frequencies per call | one | clusters once, rays per frequency | as the base method | all |
| Continuous along tracks | no | NLOS only | as the base method | yes |
| Same delays and angles at all frequencies | n/a | NLOS, or the same K at all frequencies | as the base method | yes |
| Output spreads equal the LSPs | no | no | no | DS, and AS below the caps, at one frequency without GR |
| Per-cluster shadowing | yes | per frequency | as the base method | no |
| Ray offsets | Table 7.5-3, coupled (step 8) | as `"38.901"` | $c_\mathrm{ASA}\, a_m$ (likewise ASD, ZSD, ZSA) (item 1) | Table 7.5-3, coupled |
| Ray angles | offsets added, elevation folded at the poles | as `"38.901"` | as `"38.901"` | offset pattern rotated to the cluster direction; equal at elevation 0 |
| Ray delays | sub-clusters at +0, 1.28 and 2.56 $c_\mathrm{DS}$ (Table 7.5-5) | as `"38.901"` | $\tau_n + 2 c_\mathrm{DS} (u_m - \min u)$ (item 2) | $\tau_n + 2 c_\mathrm{DS} (u_m - \bar u)$, at least 0 |
| Ray powers | $P_n / M$ | as `"38.901"` | $P_n\, w_m / \sum w$ (item 3) | $P_n / M$ |
| Taps | sub-clusters of the two strongest clusters, else clusters | as `"38.901"` | clusters | clusters |
| Polarization | XPR and four initial phases per ray (steps 9, 10) | as `"38.901"` | as `"38.901"` | rotation model: one phase, XPR per ray and cluster |
| $c_\mathrm{DS}$ and cluster ESD | at the frequency of the call | at the frequency of the call | as the base method | mean over the frequencies |

Notes on the table:

- The `_LB` methods use the clusters of a base method: `"38.901_LB"` those of `"38.901"`, `"38.901_MF_LB"` those
  of `"38.901_MF"`. "Item 1" to "item 3" are the items of TR 38.901 clause 7.6.2.2.
- The delays and angles of `"quadriga"` depend on the frequency list: keep it fixed to reproduce a seed.

Symbols in the table:

| Symbol | Meaning |
| --- | --- |
| $\tau_n$, $P_n$ | delay and power of cluster $n$ |
| $c_\mathrm{DS}$ | cluster delay spread (see **Rays** below) |
| $c_\mathrm{ASD}$, $c_\mathrm{ZSD}$ | cluster angular spreads of the departure angles (azimuth, elevation), TR names (keys under **Rays** below) |
| $c_\mathrm{ASA}$, $c_\mathrm{ZSA}$ | cluster angular spreads of the arrival angles (azimuth, elevation), TR names (keys under **Rays** below) |
| $x$ | random value of the ray for one angle, from blocks 0 to 3 of the `ray` set ([[random_sets]]) |
| $\Phi$ | standard normal CDF |
| $a_m$ | normalized angle offset of ray $m$, $a_m = 4\Phi(x) - 2$ |
| $u_m$ | random value of ray $m$ from block 14 of the `ray` set; $\bar u$ and $\min u$ its mean and minimum in the cluster |
| $w_m$ | power weight of ray $m$, $w_m = \exp(-2 u_m - \sqrt{2} \sum \lvert a_m \rvert)$, sum over the four angles (eq. (7.6-6) as in clause 8.4) |

**Calls per method**:

- `"38.901"`: per frequency k, [[ssf_clusters]] and [[ssf_rays]] with `i_freq = 0` and slice `k` of all per-frequency
  inputs (`center_freq`, `lsp`, `lsp_mu`, `lsp_sigma`, `rnd_freq`, `rnd_ray`, `eod_offset_deg`, `gr_eps`)
- `"38.901_MF"`: [[lsp_generate]] at the anchor frequency with the same `rnd` gives `lsp_anchor`; [[ssf_clusters]] once,
  [[ssf_rays]] per frequency with `i_freq = k`
- `_LB` methods: as their base method
- `"quadriga"`: [[ssf_clusters]] and [[ssf_rays]] once for all frequencies

**Slots, rays and taps**, with $N$ = `NumClusters` - 1 NLOS clusters, $M$ = `NumSubPaths` rays per cluster and
$g_\mathrm{GR} = 1$ if `GR_enabled` (else 0):

- Slots of [[ssf_clusters]]: 0 LOS (the geometric LOS direction), 1 GR (if enabled), NLOS cluster $n$ in slot
  $1 + g_\mathrm{GR} + n$ (n from 0), so `n_slot` = `NumClusters` + $g_\mathrm{GR}$; the NLOS clusters are not sorted.
  Identify the LOS path by its slot: NLOS clusters of the TR methods can have delay 0
- Rays of [[ssf_rays]]: LOS ray 0, GR ray 1, ray $m$ of NLOS cluster $n$ at $1 + g_\mathrm{GR} + n M + m$ (n, m from 0);
  clusters at power 0 keep their rays at power 0
- Tap index $3 s + i$ for slot $s$, with $i$ = 0, or 0 to 2 for the three sub-clusters of a split cluster (step 11): the
  two strongest clusters at the frequency of the call (equal powers: lower index first), rays 0 to 9, 10 to 15 and 16 to
  19 (TR rays 1-8, 19, 20; 9-12, 17, 18; 13-16); every tap is a contiguous block of rays
- Clusters beyond `n_cluster` (TR clause 7.6.15) get delay 0, power 0 and the LOS angles
- Kept rays: the LOS and GR rays and the NLOS rays with power > 0 at some frequency (at `i_freq` in [[gbsm.channel]]);
  only they become paths

**Powers and delays**:

- Delays relative to the LOS delay $d_\mathrm{3D}/c$. Powers are coefficient powers without path loss and shadow fading
  (TR eq. (7.5-30)): LOS $K/(K+1)$, NLOS cluster $P_n/(K+1)$; `"38.901"` sets clusters more than 25 dB below the
  strongest to 0 without renormalization and limits $K$ in the scaling factors to at least -5 dB
- A scenario is LOS if `KF_mu` > -30 dB; in an NLOS scenario the LOS and GR powers are 0 whatever `lsp` holds
- Absolute TOA (TR clause 7.6.9), NLOS scenarios only: the TR methods add `abs_toa` to the NLOS delays, `"quadriga"`
  places the first NLOS cluster at `abs_toa` (with `absTOA_mu` <= -30 only where `abs_toa` > 0)
- `NumClusters` = 1: the LOS path only, power 1 in all scenarios, plus the GR if enabled

**Rays**:

- NLOS ray offsets are scaled by the cluster spreads $c_\mathrm{ASD}$ = `PerClusterAS_D`, $c_\mathrm{ASA}$ =
  `PerClusterAS_A`, $c_\mathrm{ZSA}$ = `PerClusterES_A` and the cluster ESD $c_\mathrm{ZSD}$ of eq. (7.5-20),
  `PerClusterES_D_scale`$\cdot 10^{\mu_\mathrm{ESD}}$, or `PerClusterES_D` if the scale is 0
- Coupling (step 8, not for the `_LB` methods): within a cluster or sub-cluster, the ray with the $k$-th smallest value
  of a rank block gets the $k$-th smallest offset, separately for AOD, AOA, EOD and EOA
- Cluster delay spread (Table 7.5-6), in ns:
  $c_\mathrm{DS} = \max(c_\mathrm{DS,min}, c_\mathrm{DS,0} + \gamma_\mathrm{DS} \log_{10} f')$ with $c_\mathrm{DS,0}$,
  $\gamma_\mathrm{DS}$, $c_\mathrm{DS,min}$ = `PerClusterDS`, `PerClusterDS_gamma`, `PerClusterDS_min` and $f'$ = max(f
  in GHz, `PerClusterDS_fc_min`); 3.91 ns where `PerClusterDS` = 0
- `NumSubPaths` other than 20 (TR offsets): below 20 the first values of a reordered Table 7.5-3, shifted to mean 0 and
  scaled to rms 1; above 20 Laplacian quantiles at the rms of Table 7.5-3; no sub-clusters
- `_LB` methods: `NumSubPaths` is the number of rays $M$ of eq. (7.6-8), which [[init_link_states]] sets from the
  bandwidth and the BS array
- `"quadriga"` polarization refers to the end with the larger z, then x, then y (within 1 mm counts as equal; the Tx if
  all tie), so UTs dropped separately at equal heights may get transposed matrices

**Path model**: how the paths follow moved ends within a segment, the flags `"phase"` and `"drift"` of [[ssf_paths]] and
[[gbsm.channel]]; without either, `"phase"` for the TR methods and `"drift"` for `"quadriga"`:

- `"phase"`: plane waves; path lengths and angles stay those of the rays, the phase of each path turns with the
  displacement (TR eq. (7.5-22)); valid up to about $\sqrt{\lambda\, b_\mathrm{eff}/8}$ per moving end, typically 0.1 to
  1 m at the carrier. Measured at the edges of a 400 MHz band, the error reaches the same level already at about 0.15 to
  0.35 m, at any carrier, because it grows with the frequency offset times the change of the path lengths; the reported
  `limit` of [[gbsm.channel]] covers the carrier only
- `"drift"`: spherical waves; the scatterers of each ray (first- and last-bounce interaction points FBS and LBS, placed
  by [[ssf_scatterers]]) stay fixed, lengths and angles follow the ends; valid up to about $0.2\, b_\mathrm{med}$,
  typically 1.5 to 12 m; a new segment from $0.5\, b_\mathrm{med}$
- $b_\mathrm{eff}$ and $b_\mathrm{med}$ are the validity scales of [[gbsm_rays]]; beyond the limit, start a new segment
  with new rays

**Model properties**:

- Several bands: `"quadriga"` uses one ray set, so the fading is correlated across bands; the TR methods draw coupling,
  XPR and phases per frequency (the `_LB` methods also offsets and delays), so it is independent, also with
  `"38.901_MF"`, which keeps the delays and angles

**Oxygen absorption** (flag `"oxygen"`, TR 38.901 clause 7.6.1): a loss applied per path over its own length, i.e. per
ray, as in TR 38.901 clause 8.4 (eq. (8.4-33)); clause 7.6.1 (eq. (7.6-1)) uses one loss per cluster, shared by its
rays. The difference is below 0.1 dB, because the rays of a cluster differ in delay by only a few $c_\mathrm{DS}$. It
lowers the received power like the link gain, but per path, so `link_gain_dB` does not include it: [[ssf_paths]],
[[gbsm.channel]] and the layout channel functions apply it to each path on top of the link gain:

- $\alpha(f)\, d / 1000$ dB for a path of length $d$ in m, with $\alpha(f)$ in dB/km at the carrier $f$ from Table
  7.6.1-1, linearly interpolated between 52 and 68 GHz and 0 outside
- At the carrier only: no in-band variation of eq. (7.6-2)
- The delay offset $\tau_\Delta$ of eq. (7.6-1) is not added: NLOS delays with the absolute TOA (`abs_toa` of
  [[ssf_clusters]]) already contain it as $\Delta\tau$ (clause 7.6.3.2). This is the library's reading of clause 7.6.1.
  [[generate_rays]] always passes `abs_toa`, and all shipped v19 NLOS and O2I files define it; compared with eq.
  (7.6-1), the loss is too low only in NLOS for `"38.901"` without absolute TOA, by $\alpha(f)\, c\, \tau_\Delta / 1000$
  dB
- Set the flag the same in all channel functions of a simulation

**Spatial consistency** (TR 38.901 clause 7.6.3): nearby links get similar random values, so the channel changes
smoothly with the position. All random values of the GBSM come from sum-of-sinusoids fields ([[random_sets]]), so
spatial consistency is always on; a decorrelation distance of 0 (used as 0.1 m) makes links independent.

| Quantity | Decorrelation distance | TR |
| --- | --- | --- |
| LSPs, absolute TOA, environment height | `<LSP>_lambda`, `absTOA_lambda`, `SF_lambda` (`"lsf"` set) | Table 7.5-6 |
| Cluster delays, shadowing, angle offsets and signs; ray coupling, XPR, phases | `SC_lambda` (`"cluster"`, `"clsf"`, `"ray"` sets) | 7.6.3.1 |
| Ray delays of `"quadriga"` and the `_LB` methods | $1.6\, c\, c_\mathrm{DS} / c_\mathrm{ASA}$ within 0.1 m to 10 km, with $c_\mathrm{ASA}$ = `PerClusterAS_A` in rad (`PerClusterAS_D` at a moving Tx) and $c_\mathrm{DS}$ of the carrier frequency (the mean for one set for all frequencies) | 7.6.2.2 |
| Near-field scales, visibility regions, ground permittivity | `SC_lambda` | library |
| LOS state, soft LOS state | `LOS_state_lambda`; InF: d_clutter / 2 ([[lsf_models]], [[los_probability]]) | 7.6.3.3 |
| Indoor state | `IO_state_lambda` ([[lsf_models]]) | 7.6.3.3 |
| Building type, indoor distance, penetration deviation | 50, 25 and 10 m (`rnd` of [[o2i_loss]]) | 7.6.3.3 |
| Blocker centers (model A) | fields at the terminal position | 7.6.4.1 |

- Shared values: the co-sited sectors share the values of a UT (one seed per BS site and scenario,
  [[gbsm.init]]); other sites, link types (LOS, NLOS, O2I) and floors (`floor_id`) are independent. O2I,
  indoor state and blockers belong to the UT and are the same for all sites (Tables 7.6.3.4-1 and -2)
- Moved UTs: the TR keeps the angle signs, the ray coupling and the intra-cluster delays per drop. [[ssf_clusters]] and
  [[ssf_rays]] evaluate all values at the given position, so keep blocks 1 to 8 of the `"cluster"` set (signs and
  offsets) at their segment-start values
- Close UTs: UTs closer than `SC_lambda` get correlated clusters and rays. With `"38.901"` and `"38.901_MF"`, their tap
  fading stays correlated over meters (tap-power correlation 0.5 at 0.3·`SC_lambda`, 0.1 at 0.8·`SC_lambda`); with
  `"quadriga"` and the `_LB` methods, the ray delays decorrelate it after about two wavelengths
- Drop or move: the clusters of separately dropped UTs change faster with distance than those of one moved UT (also with
  the default SOS preset `Exp256`, [[sos.preset]]), so their channel and Doppler are wrong at small
  distances. Drop close UTs once and move them with [[ssf_paths]] or [[gbsm.channel]]
- Phase of the NLOS paths: the library gives every path the phase of its length, $-2\pi\, d/\lambda$; TR eq. (7.5-22)
  gives the NLOS rays only their initial phase, which is spatially consistent. Two nearby, separately dropped UTs
  therefore have the same NLOS phases in the TR but not here, and their channels correlate less. To reproduce metric 6
  of Table 7.8-5, take the rays (flags `"rays"` and `"phase"` of [[gbsm.channel]]) and multiply the NLOS
  coefficients by $e^{+j 2\pi d/\lambda}$ before summing (not with taps, and not with `"drift"`, where it would also
  remove the Doppler shift). With the UT orientation of Table 7.8-2 the correlation stays low even then
- Not spatially consistent: the drop of the UTs (positions, headings, floors), grips, tracks, and the link-level models
  (CDL, TDL, IEEE indoor); procedures A and B of clause 7.6.3.2 are not implemented

**Blockage** (TR 38.901 clause 7.6.4): people, vehicles and the user's body attenuate rays near the terminal. The
loss acts per ray (library choice; the TR applies model A per cluster) and snapshot after the K-factor rescale, losses
add in dB: in [[gbsm.channel]] (`ray_loss_dB`) and in the layout functions ([[get_channels_from_rays]], [[get_channels_layout]],
[[channel.tr38901]], the `"rsrp"` rule of [[attach_terminals]], [[export_rays_qrt]]), not in the coupling gain.

- Model A, blockers (clause 7.6.4.1, [[blocker_loss]]; flag `"blockage"` of [[init_link_states]] and [[channel.tr38901]]):
  four regions at elevation 0° around the terminal with the loss of eq. (7.6-22), the same for all its sites and
  frequencies. The centers are spatially consistent fields at the terminal position (eq. (7.6-28)), static unless a
  blocker speed is given; one field outdoors and in cars, one per floor index in buildings; the azimuth is the angle
  of two Gaussian fields, so that no direction is special (library choice). Rays with a last-bounce scatterer take it
  as the source, LOS rays the Tx: a blocker beyond the source does not block; other rays use the plane wave of the TR.
  Defaults (Tables 7.6.4.1-2 and 7.6.4.1-4; InF has no values in the TR and uses those of InH), changed with the
  input `blockage` of [[init_link_states]]:

  | | UMi, UMa, SMa, RMa | InH, InF |
  | --- | --- | --- |
  | Azimuth span, uniform | 5° to 15° | 15° to 45° |
  | Elevation span, uniform | 5° | 5° to 15° |
  | Distance from the terminal | 10 m | 2 m |
  | Correlation distance | 10 m, in buildings 5 m | 5 m |

- Model A, self-blocking (flag `"selfblock"`): 30 dB inside the region of Table 7.6.4.1-1; portrait for the grips
  one hand and head with one hand, landscape for dual hand and without a grip (the mode of the calibration, Table
  7.8-6); the grip of the terminal's antenna ([[set_grip]], flag `"grip"` of [[channel.tr38901]]). The region turns with the
  heading of the terminal's first node, not with its tilt and bank, so the body stays upright when the device is
  tilted (library choice; the TR uses the UT LCS)
- Model B (clause 7.6.4.2, [[screen_loss]]): rectangular screens near the terminals, `layout["screens"]` ([[layout]]), with the knife-edge
  loss of eqs. (7.6-29) and (7.6-30)

**Ground reflection** (TR 38.901 clause 7.6.8, key `GR_enabled`): a specular reflection on the plane z = 0, in addition
to the LOS path and the NLOS clusters:

- Permittivity: the complex relative permittivity of the ground `gr_eps` of [[lsp_generate]] in the form of TR eq.
  (7.6-40), imaginary part <= 0, from fits of the library for dry, medium and wet ground (not the materials of TR Table
  7.6.8-1); kept in the ray data for moved ends
- Slot and ray 1, path type 1, tap 3
- Power, with $\bar R^2$ the mean of $\lvert R_\mathrm{par} \rvert^2$ and $\lvert R_\mathrm{perp} \rvert^2$ (eqs.
  (7.6-38), (7.6-39)):
  - TR methods: $\frac{K}{K+1} (d_\mathrm{3D}/d_\mathrm{GR})^2 \bar R^2$ (eq. (7.6-32)), on top of the other slots
  - Method `"quadriga"`: $\frac{K}{K+1} \bar R^2$, without the distance factor
- Jones matrix: $\mathrm{diag}(R_\mathrm{par}, -R_\mathrm{perp})/\bar R$; without polarization the factor
  $e^{j \arg R_\mathrm{par}}$
- Geometry: the path runs via the specular point on z = 0 (both ends at z >= 0); its angles point to the image of the
  other end (z mirrored); [[ssf_scatterers]] places both scatterers at the specular point
- Moved ends: with `"phase"` the GR path keeps its ray data and turns its phase. With `"drift"` and an end moved (any
  coordinate differs from the ray data), [[ssf_paths]] and [[gbsm.channel]] recompute it: power by the law of the
  method, $(d_\mathrm{3D}/d_\mathrm{GR})^2$ for the TR methods and 1 for the method `"quadriga"`, and the Jones matrix
  as the scalar multiple of $\mathrm{diag}(R_\mathrm{par}, -R_\mathrm{perp})$ that best fits the stored one (a matrix of
  another form, e.g. a conjugated one, is replaced); this needs `gr_eps` in the ray data

**Near field** (flag `"nearfield"` of [[ssf_rays]], TR 38.901 clause 7.6.13): near a large array the wavefront is
curved, while a plane wave gives each element only the phase of its projection on the ray direction.

- LOS and GR rays: [[gbsm.channel]] uses the distance of each element pair (eq. (7.6-50); GR from the image of the Tx
  element below z = 0) and reads the element patterns at the angles of the pair, as [[channel.spherical]] does (the
  optional eq. (7.6-51))
- NLOS rays: a virtual source at $d_1 = s\, L$ from the Tx center along the departure direction, with $L$ the path
  length $d_\mathrm{3D} + c\,\tau$ (including the absolute TOA where the scenario has it); Tx element $\mathbf{p}$
  (relative to the array center) gets the phase $k\,(d_1 - \lvert d_1 \hat{\mathbf{r}} - \mathbf{p} \rvert)$ in place of
  $k\, \hat{\mathbf{r}} \cdot \mathbf{p}$ (eq. (7.6-47)), with the wavenumber $k = 2\pi / \lambda$. The Rx keeps the
  plane wave (the optional UT side of the TR is not modeled); element delays and amplitudes stay those of the plane wave
- Scale $s$ (`nf_scale` of [[gbsm_rays]]): 1 for the `NF_k1` clusters of largest power at each frequency (equal
  powers: lower index first), else drawn from Beta(`NF_alpha`, `NF_beta`) by the inverse CDF of block 9 of the
  `cluster` set ([[random_sets]]), once per cluster and the same at all frequencies; LOS and GR 1. A scenario without
  `NF_*` values (both Beta parameters 0, e.g. RMa and SMa) gives NaN for the NLOS rays: plane waves, while LOS and GR
  stay exact
- Validity: the model sets phases only, so sources closer than about twice the array size get no change of amplitude or
  pattern across the array; [[channel.spherical]] with scatterers includes them. Each ray uses its own delay in
  $L$ (the TR the cluster delay for the weaker clusters; they differ in the `_LB` methods only)
- Path model `"phase"` only: rays with `nf_scale` raise an error with `"drift"`, which curves the wavefronts by its own
  scatterers; within a segment the element terms stay those of the ray-data positions

**Visibility regions** (flag `"sns"` of [[ssf_rays]], TR 38.901 clause 7.6.14.1.3): a large BS array can be wider than
the area a cluster illuminates. Some clusters then reach only a part of the array in full: a rectangle at one corner of
the Tx array, the visibility region. Elements outside it receive the cluster weaker.

- Which clusters: each cluster is affected with the probability $\mathrm{Pr}_\mathrm{sns}$, drawn once per link from a
  normal distribution with mean `SNS_mu` and variance `SNS_sigma`², truncated to [0, 1] (eq. (7.6-54)). The LOS path
  counts as one cluster; the GR path shares its region. A scenario without `SNS_*` values (`SNS_mu` = 0) affects no
  cluster
- Size of the region: the stronger the cluster, the larger the part $V_n$ of the array area that sees it in full,
  $$ V_n = A\, e^{-(P^\mathrm{dB}_\mathrm{max} - P^\mathrm{dB}_n)/R} + B + \delta_n $$
  limited to [0, 1], with $P^\mathrm{dB}_n$ the cluster power in dB ($P^\mathrm{dB}_\mathrm{max}$ of the strongest
  cluster; LOS by its K-factor share), A, B, R the keys `SNS_A`, `SNS_B`, `SNS_R` (A = 0 drops the first term) and
  $\delta_n$ a random value of variance `SNS_delta_var`. The rectangle has this area: its width part $a/W$ is random in
  $[V_n, 1]$, its height part $b/H = V_n / (a/W)$
- Frequencies: the random values are the same at all frequencies; $V_n$ follows the cluster powers of each frequency
- Ray data: per ray and frequency, `vis_region` holds four values: the azimuth in rad (GCS) that points to the visible
  side, the visible vertical side (+1 upper, -1 lower), and the width and height parts $a/W$ and $b/H$. Empty, or both
  parts 1: the whole array sees the ray
- Channel: [[gbsm.channel]] scales the amplitude of the ray at element `e` by $\sqrt{\alpha_e}$ with
  $\alpha_e = \exp(-13\, d_e / D_n)$ (eq. (7.6-58)), $d_e$ the distance of the element from the rectangle and $D_n$ the
  distance from the inner corner of the rectangle of cluster $n$ to the opposite corner of the array
- Array axes: horizontal is the direction in which the elements spread most (local x-y plane), vertical the local
  z-axis; $W$ and $H$ are the spans of [[calc_aperture]]. The visible side is the end that points toward the azimuth
  (with `tx_orientation`), so co-sited sectors share a region but see it from their own orientation. A single element
  sees every ray in full
SECTION_DESC!*/

/*!SECTION_DESC
# gbsm_rays
Ray dict

- Holds the rays of one link at one drop, without antennas: per ray the delay, power, departure and arrival angles and
  polarization, with the Tx and Rx positions the data refer to. [[gbsm.channel]] turns it into channel
  coefficients with the antennas, [[ssf_paths]] into paths at moved positions
- Written by [[ssf_rays]] (from the clusters of a scenario), by [[gbsm.paths2rays]] (from path data, e.g. of a ray
  tracer) or, for the links of a layout, by [[generate_rays]]; [[ssf_scatterers]] adds the scatterer positions that the
  path model `"drift"` needs. [[ssf_rays]] returns a list with one dict per link, [[generate_rays]] a list with one list
  of dicts per link (one dict per frequency object)

| Key | Type, shape | Meaning | Set by |
| --- | --- | --- | --- |
| `method` | str | Model that made the rays: `"38.901"`, `"38.901_MF"`, `"38.901_LB"`, `"38.901_MF_LB"` or `"quadriga"`; sets the GR power law and the default path model | all |
| `tx_pos`, `rx_pos` | float, `(3,)` | Tx and Rx position in m the ray data refer to | all |
| `center_freq` | float, `(n_freq,)` | Center frequencies in Hz | all |
| `delay` | float, `(n_ray,)` | Delays in s relative to the direct path, whose delay is the Tx-Rx distance / c | all |
| `power` | float, `(n_ray, n_freq)` | Ray powers (linear) without the link gain; for data from paths the path gain | all |
| `aod`, `eod` | float, `(n_ray,)` | Departure azimuth and elevation in rad, GCS | all |
| `aoa`, `eoa` | float, `(n_ray,)` | Arrival azimuth and elevation in rad, GCS | all |
| `polmat` | float, `(8, n_ray, n_freq)` | Polarization transfer (Jones) matrix of each ray including its initial phase: the 2×2 matrix in column-major order with real and imaginary parts interleaved, ReVV, ImVV, ReHV, ImHV, ReVH, ImVH, ReHH, ImHH (first letter Rx, second Tx; V = θ, H = φ) | all |
| `path_type` | uint32, `(n_ray,)` | 0 = LOS, 1 = GR (ground reflection), 2 = NLOS | all |
| `tap` | uint32, `(n_ray,)` | Tap index; the rays with equal index are summed into one tap; numbered as in [[ssf_models]] | all |
| `gr_eps` | complex, `(n_freq,)` or empty | Complex relative permittivity of the ground, imaginary part <= 0; needed only where a GR ray is recomputed (path model `"drift"` with moved ends) | [[ssf_rays]], [[gbsm.paths2rays]] |
| `fbs_pos`, `lbs_pos` | float, `(3, n_ray)` or empty | First- and last-bounce scatterer of each ray in m; needed by the path model `"drift"` | [[ssf_scatterers]], [[gbsm.paths2rays]] |
| `fallback` | uint32, `(n_ray,)` or empty | 1 where [[ssf_scatterers]] found no scatterers at least `d_min` from both ends that fit the delay; the ray then has its scatterers at `d_min` and a longer path than `delay` says | [[ssf_scatterers]] |
| `vis_region` | float, `(4, n_ray, n_freq)` or empty | Visibility region of each ray at the Tx array, see [[ssf_models]]; per ray and frequency the azimuth of the visible side, the vertical side (±1), width and height as parts of the array | [[ssf_rays]] (flag `"sns"`) |
| `nf_scale` | float, `(n_ray, n_freq)` or empty | Near-field scale of each ray, see [[ssf_models]]: virtual source at `nf_scale` times the path length from the Tx; LOS and GR 1, NLOS in [0, 1], NaN = plane wave; empty: plane waves | [[ssf_rays]] (flag `"nearfield"`) |

- **Inputs and outputs**: on output all keys are present, empty where not set. As input, the keys set by all are
  required and the others may be missing (then empty); integer keys accept any real dtype. Unknown keys raise
  `ValueError` unless `strict` is `False` (argument of the call or key of the dict;
  see [General usage notes](python_api.html#sec-general-usage-notes))
- **How far an end can move**: [[ssf_scatterers]] returns the validity scales `b_med` and `b_eff` of a dict, which set
  the distance an end can move from the ray-data position before the path model gets inaccurate, `limit` of
  [[gbsm.channel]] (see [[ssf_models]])
- **Scatterers**: a dict has scatterers when `fbs_pos` has `n_ray` columns (a dict with no rays counts as having
  them). [[ssf_scatterers]] overwrites given scatterers, so solve rays without scatterers separately and concatenate
  the arrays
- **Rays from another source**: when you add them to a dict, give them tap indices it does not use yet; at most one LOS
  and one GR ray and one `method` for all rays
- **Extreme inputs**: extreme but finite inputs (e.g. an XPR of 1000 dB, `kf_ratio` or positions near the range of
  float) can give non-finite keys or outputs; the error message of the function that reads the dict then names the
  key, not the input
SECTION_DESC!*/

/*!MD
# gbsm.paths2rays
Ray data of one link from path data, e.g. of a ray tracer

- Turns the paths of one link, e.g. read from a QRT file with [[qrt_read]], into ray data ([[gbsm_rays]]), so that
  the functions of this section can use them: [[ssf_paths]] and [[gbsm.channel]] move the ends and add the antennas,
  [[screen_loss]] adds blockage
- Each path becomes one ray: `delay` from the path length, `power` = path gain, the angles from the positions of the
  ends and the scatterers. The scatterers are kept, so the path model `"drift"` works without [[ssf_scatterers]]
- QRT files store no path types: pass `path_type` to mark the ground reflection

## Usage:
```
rays = quadriga_lib.gbsm.paths2rays( center_freq, tx_pos, rx_pos, fbs_pos, lbs_pos, path_gain, \
    path_length, polmat, *, method, path_type, tap, gr_eps )
```

## Inputs:
- **`center_freq`** — Center frequencies in Hz, > 0; `(n_freq,)`
- **`tx_pos`**, **`rx_pos`** — Tx and Rx position in m; `(3,)`
- **`fbs_pos`**, **`lbs_pos`** — First- and last-bounce scatterer positions in m; `(3, n_path)`
- **`path_gain`** — Path gains (linear); `(n_path, n_freq)`
- **`path_length`** — Path lengths in m; `(n_path,)`
- **`polmat`** — Polarization transfer matrices, real, layout as in [[gbsm_rays]]; `(8, n_path, n_freq)`
- **`method`** — Value of `method` in the result; sets the GR power law and the default path model; default:
  `"quadriga"`
- **`path_type`** — Path type, 0 = LOS, 1 = GR, 2 = NLOS, at most one LOS and one GR; `None`: Notes; `(n_path,)`;
  default: None
- **`tap`** — Tap index, see [[gbsm_rays]]; `None`: one tap per path, numbered as by [[ssf_rays]] with the ground
  reflection enabled: LOS 0, GR 3, the other paths 6, 9, … in path order; `(n_path,)`; default: None
- **`gr_eps`** — Complex relative permittivity of the ground, imaginary part <= 0, e.g. `[5.0 - 0.3j]`; needed only
  where a GR ray is recomputed, i.e. in the path model `"drift"` at moved ends; `(n_freq,)`; default: None (also if
  empty)

## Output:
- **`rays`** — Ray data with `n_ray = n_path`, see [[gbsm_rays]] (used by [[ssf_paths]], [[gbsm.channel]]); the path
  gains include the path loss, so use it with [[gbsm.channel]] without `link_gain_dB` and `kf_ratio`

## Notes:
- **Path data** in the names and order of [[qrt_read]], read without the flag `"raw"` (with `"uplink"`, the reverse
  link; with `"raw"`, `power` holds only the free-space gain)
- **Delays and angles**: `delay` = (path length - Tx-Rx distance) / c. Angles point from the Tx to the first of
  `fbs_pos`, `lbs_pos`, `rx_pos` that differs from it, and from the Rx to the first of `lbs_pos`, `fbs_pos`, `tx_pos`;
  GR angles to the image of the other end (z mirrored); 0 if `tx_pos` = `rx_pos`
- **Path types**: without `path_type`, LOS where FBS = LBS on the direct line (within 0.1 mm), else NLOS. For QRT files
  whose paths were built from GBSM scatterers pass the `n_interact` of [[qrt_read]] (interaction count = path
  type); for ray-traced files set it yourself (values > 2 raise `ValueError`). The GR point (`lbs_pos`) must be within 1
  mm of z = 0

## See also:
- [[qrt_read]] (source of the path data)
- [[ssf_paths]] (paths at moved positions)
- [[export_rays_qrt]] (QRT files with the rays of a layout)
- [[gbsm.channel]] (channel of the link)
MD!*/

py::dict gbsm_paths2rays(const py::array_t<double> &center_freq,
                         const py::array_t<double> &tx_pos,
                         const py::array_t<double> &rx_pos,
                         const py::array_t<double> &fbs_pos,
                         const py::array_t<double> &lbs_pos,
                         const py::array_t<double> &path_gain,
                         const py::array_t<double> &path_length,
                         const py::array_t<double> &polmat,
                         const std::string &method,
                         py::handle path_type,
                         py::handle tap,
                         py::handle gr_eps)
{
    // Read inputs; codes 'path_type' and 'tap' as they are
    const auto center_freq_a = qd_python_numpy2arma_Col<double>(center_freq, true);
    const auto tx_pos_a = qd_python_numpy2arma_Col<double>(tx_pos, true);
    const auto rx_pos_a = qd_python_numpy2arma_Col<double>(rx_pos, true);
    const auto fbs_pos_a = qd_python_numpy2arma_Mat<double>(fbs_pos, true);
    const auto lbs_pos_a = qd_python_numpy2arma_Mat<double>(lbs_pos, true);
    const auto path_gain_a = qd_python_numpy2arma_Mat<double>(path_gain, true);
    const auto path_length_a = qd_python_numpy2arma_Col<double>(path_length, true);
    const auto polmat_a = qd_python_numpy2arma_Cube<double>(polmat, true);
    const auto path_type_a = qd_python_u32_entries(path_type, "path_type");
    const auto tap_a = qd_python_u32_entries(tap, "tap");

    const arma::cx_vec gr_eps_a = qd_python_numpy2arma_Col<std::complex<double>>(gr_eps, true); // None = empty

    const auto rays = quadriga_lib::gbsm_paths2rays(center_freq_a, tx_pos_a, rx_pos_a, fbs_pos_a, lbs_pos_a, path_gain_a,
                                                    path_length_a, polmat_a, method, path_type_a, tap_a, gr_eps_a);
    return qd_pl_rays2dict(rays);
}

/*!MD
# gbsm.channel
Channel coefficients of one link at one frequency over one segment

- Computes the channel of one link between two antenna arrays from its rays ([[gbsm_rays]]) at one frequency, over the
  snapshots of one segment: Tx and Rx positions and orientations along a short track on which the rays stay valid. Each
  snapshot gets the link gain and K-factor ratio of its position
- Output form: taps, the rays summed per tap index as in TR 38.901, or with the flag `"rays"` one path per ray, which is
  exact at any bandwidth
- Path model, how the paths follow moving ends: the flags `"phase"` (plane waves) and `"drift"` (spherical waves);
  without either, `"phase"` for the TR methods and `"drift"` for `"quadriga"` (see [[ssf_models]])
- `par` also reports how far the ends moved relative to the validity limit of the path model (keys `limit`, `ratio` and
  `ratio_total`); a new segment, i.e. new rays, is needed beyond it

## Usage:
```
chan, par = quadriga_lib.gbsm.channel( tx_array, rx_array, rays, *, flags, i_freq, link_gain_dB, \
    tx_pos, rx_pos, tx_orientation, rx_orientation, kf_ratio, ray_loss_dB, stack, strict )
```

## Inputs:
- **`tx_array`**, **`rx_array`** — Tx and Rx antenna array ([[arrayant]]) with `n_tx` and `n_rx` ports
- **`rays`** — Ray data of the link (from [[ssf_rays]], [[ssf_scatterers]], [[gbsm.paths2rays]] or [[generate_rays]]),
  see [[gbsm_rays]]; dict
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = none
  - `"rays"`: one path per kept ray (Notes); without it, the rays summed per tap
  - `"phase"`: path model with plane waves; the default for the TR methods
  - `"drift"`: path model with spherical waves, needs rays with scatterers ([[ssf_scatterers]]); the default for
    `"quadriga"`; not together with `"phase"`
  - `"oxygen"`: oxygen absorption of each path over its length, TR 38.901 clause 7.6.1 (see [[ssf_models]])
  - `"absolute"`: include the LOS delay in all delays (`"phase"`: of the ray-data positions)
- **`i_freq`** — Frequency index in `rays["center_freq"]`, 0-based; default: 0 (ray data of the TR methods hold one
  frequency)
- **`link_gain_dB`** — Link gain $G$ in dB at frequency `i_freq` of `rays`: the link gain of [[lsf_models]],
  which the ray powers get; `None`: 0 dB, which suits rays from path data ([[gbsm.paths2rays]]), whose powers include
  the path loss; float, `(1,)` or `(n_snap,)`; default: None
- **`tx_pos`**, **`rx_pos`** — Tx and Rx positions in m; `None`: the positions of `rays`; `(3, n_snap)`, or `(3,)` for
  all snapshots; default: None
- **`tx_orientation`**, **`rx_orientation`** — Tx and Rx orientation (bank, tilt, heading) in rad, e.g. the sector
  heading of a BS; `None`: (0, 0, 0); `(3, n_snap)`, or `(3,)` for all snapshots; default: None
- **`kf_ratio`** — KF(snapshot) / KF(drop) at `i_freq`, >= 0, from [[lsp_generate]] (`lsp[:, :, 1]`) at the snapshot
  positions; `None`: 1, the K-factor of the rays; `(n_snap,)` or `(1,)`; default: None
- **`ray_loss_dB`** — Extra loss per ray in dB at `i_freq` (from [[screen_loss]]); positive values attenuate, Inf
  gives zero power, NaN and -Inf raise. Applied to the kept rays (Notes) after the K-factor rescale; one row per ray of
  the ray dict, where the rows of the other rays have no effect; `None`: no extra loss; `(n_ray, n_snap)` or `(n_ray,)`;
  default: None
- **`stack`** — Snapshot layout of `chan` as in [[channel]]; default: `False`
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

## Outputs:
- **`chan`** — Channel, see [[channel]]: per snapshot the taps, shape `(n_rx, n_tx, n_tap)`, or with `"rays"` the paths,
  shape `(n_rx, n_tx, n_path)`
- **`par`** — Dict with the keys below

## Keys of par:

| Name | Size | Content |
| --- | --- | --- |
| `tap` | `(n_tap,)` or `(n_path,)` | Tap index per output tap or per path; uint32 |
| `path_type` | `(n_tap,)` or `(n_path,)` | 0 = LOS, 1 = GR, 2 = NLOS per path; per tap the type of its rays, 2 if they differ; uint32 |
| `cluster` | `(n_tap,)` or `(n_path,)` | Cluster per tap or path: tap index / 3, the slot of [[ssf_clusters]] (0 = LOS, 1 = GR if enabled, then the NLOS clusters; [[ssf_models]]); uint32 |
| `n_ray_tap` | `(n_tap,)` | Number of kept rays per tap; uint32; taps only |
| `fbs_pos`, `lbs_pos` | `(3, n_kept)` | Scatterers of the kept rays at the ray-data positions; `"drift"` with taps only; float32, the precision of path data in HDF5 files |
| `gr_pos` | `(3, n_snap)` | GR point per snapshot; `"drift"` with taps and a GR ray only; float32 |
| `link_gain_dB` | `(n_snap,)` | Link gain per snapshot |
| `b_med`, `b_eff` | `(2,)` | Validity scales in m of [[ssf_scatterers]] at `i_freq` (see [[ssf_models]]), Tx and Rx; without scatterers from a solved copy (`d_min` = 2 m) |
| `limit` | `(2,)` | Validity limit per end in m (see [[ssf_models]]): $\sqrt{\lambda\, b_\mathrm{eff} / 8}$ in `"phase"`, `0.2·b_med` in `"drift"`; Inf where `b_eff` or `b_med` is NaN |
| `ratio` | `(2,)` | Largest distance of the end from its ray-data position over the snapshots, divided by `limit` |
| `ratio_total` | scalar | `sqrt(ratio[0]² + ratio[1]²)`; valid up to 1 |

## Notes:
- **Kept rays** at `i_freq` ([[ssf_models]]): only they enter the channel: per snapshot their paths of [[ssf_paths]] at
  the snapshot positions. `ray_loss_dB` is applied to them afterwards and does not change which rays are kept, the taps
  or the delay weights
- **Taps** (without `"rays"`): one tap per distinct tap index of the kept rays (see [[gbsm_rays]]), in ascending index
  and fixed per call; LOS and GR taps are present whenever `rays` holds them, also at zero power. The delay of a tap per
  element pair is the mean of the rays' delays weighted by `rays["power"]` at `i_freq` (equal weights where they sum to
  0)
- **Rays** (`"rays"`): one path per kept ray, in ray order. Taps are exact for `"38.901"` and `"38.901_MF"`, whose rays
  in a tap share one delay; for `"quadriga"` and the `_LB` methods, a tap sums rays of different delays and is exact
  only at the carrier, so use `"rays"` for wide bands
- **Path model**: `"phase"` uses [[channel.planar]] with the arrays at the positions of `rays` and the orientations of
  the snapshot; delays, path lengths and angles stay those of the ray-data positions. `"drift"` uses
  [[channel.spherical]] with the arrays at the positions and orientations of the snapshot
- **Snapshots**: `n_snap` is the largest column count of the positions and orientations (1 if all are `None`); each has
  1 or `n_snap` columns, `link_gain_dB` and `kf_ratio` 1 or `n_snap` entries, `ray_loss_dB` 1 or `n_snap` columns; one
  column or entry applies to all snapshots. A static link with a gain per snapshot repeats its position
- **Visibility regions** of the rays (`vis_region`) weight the Tx elements, see [[gbsm_rays]]
- **Near field** (`nf_scale` of the rays, path model `"phase"` only): LOS and GR from the distance of each element pair
  ([[channel.spherical]]), NLOS with a virtual source at the Tx, see [[ssf_models]]
- **Power**: the path powers are the ray powers with the link gain, the K-factor rescale and `ray_loss_dB`; they are not
  scaled to a total of 1. `initial_position` of `chan` stays 0
- **Errors**: raises `ValueError` for an invalid `tx_array` or `rx_array`, an invalid ray dict, `"drift"` without
  scatterers, with near-field scales or with a GR ray at moved ends without permittivity or below z = 0, and a column or
  entry count other than 1 or `n_snap`

## See also:
- [[gbsm_rays]] (the input)
- [[ssf_models]] (path model and validity limits)
- [[ssf_paths]] (paths of one link at one position)
- [[ssf_scatterers]] (scatterers for `"drift"`, `b_med` and `b_eff`)
- [[gbsm.paths2rays]] (ray data from path data)
- [[get_channels_from_rays]] (channels of the links of a layout from their rays)
- [[channel]] (the output)
MD!*/

py::tuple gbsm_channel(const py::dict &tx_array,
                       const py::dict &rx_array,
                       const py::dict &rays,
                       py::handle flags,
                       arma::uword i_freq,
                       py::handle link_gain_dB,
                       py::handle tx_pos,
                       py::handle rx_pos,
                       py::handle tx_orientation,
                       py::handle rx_orientation,
                       py::handle kf_ratio,
                       py::handle ray_loss_dB,
                       py::handle stack,
                       const py::handle &strict)
{
    // Read inputs; the library validates the arrays
    const auto tx_array_a = qd_python_dict2arrayant(tx_array, "tx_array", strict, true);
    const auto rx_array_a = qd_python_dict2arrayant(rx_array, "rx_array", strict, true);
    const auto rays_a = qd_python_dict2gbsm_rays(rays, "rays", strict);
    const auto link_gain_dB_a = qd_python_numpy2arma_Col<double>(link_gain_dB, true);
    const auto tx_pos_a = qd_python_numpy2arma_Mat<double>(tx_pos, true);
    const auto rx_pos_a = qd_python_numpy2arma_Mat<double>(rx_pos, true);
    const auto tx_orientation_a = qd_python_numpy2arma_Mat<double>(tx_orientation, true);
    const auto rx_orientation_a = qd_python_numpy2arma_Mat<double>(rx_orientation, true);
    const auto kf_ratio_a = qd_python_numpy2arma_Col<double>(kf_ratio, true);
    const auto ray_loss_dB_a = qd_python_numpy2arma_Mat<double>(ray_loss_dB, true);
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");
    const bool stack_b = qd_python_flag(stack, false, "stack");

    // The result is returned by value and copied
    const auto chan = quadriga_lib::gbsm_channel(
        tx_array_a, rx_array_a, rays_a, flags_l, i_freq, link_gain_dB_a,
        tx_pos_a, rx_pos_a, tx_orientation_a, rx_orientation_a, // None or empty = omitted
        kf_ratio_a, ray_loss_dB_a);

    py::dict par;
    for (size_t k = 0; k < chan.par_names.size(); ++k)
        par[chan.par_names[k].c_str()] = qd_python_any2numpy(chan.par_data[k]);
    return py::make_tuple(qd_python_channel2dict(chan, arma::uvec(), false, stack_b), par);
}

/*!MD
# screen_loss
Loss of rays by rectangular screens near the receiver

- People, vehicles and other objects near a terminal block some of its rays. This function computes the loss of each ray
  by rectangular screens with the knife-edge model of blockage model B (TR 38.901 clause 7.6.4.2, eqs. (7.6-29) and
  (7.6-30)), per screen and frequency, and sums the losses of all screens in dB
- The screens model the blockers (Table 7.6.4.2-5); their positions, sizes and motion are inputs of the caller
- Pass the result as `ray_loss_dB` to [[gbsm.channel]], one column per snapshot (Notes)

## Usage:
```
loss_dB = quadriga_lib.gbsm.screen_loss( center_freq, tx_pos, rx_pos, aoa, eoa, screen_pos, \
    screen_size, *, path_type, lbs_pos )
```

## Inputs:
- **`center_freq`** — Center frequencies in Hz, > 0; `(n_freq,)`
- **`tx_pos`** — Tx position in m; used by LOS rays; `(3,)`
- **`rx_pos`** — Rx position in m; `(3,)`
- **`aoa`**, **`eoa`** — Azimuth and elevation of arrival in rad, GCS; not used by LOS rays; `(n_ray,)`
- **`screen_pos`** — Screen centers in m; `(3, n_screen)`, `n_screen = 0` allowed; one screen also `(3,)` or `(1, 3)`
- **`screen_size`** — Width and height of each screen in m, > 0; `(2, n_screen)`; one screen also `(2,)` or
  `(1, 2)`
- **`path_type`** — Path type, 0 = LOS, 1 = GR, 2 = NLOS; `None`: all NLOS; `(n_ray,)`; default: None
- **`lbs_pos`** — Last-bounce scatterer positions in m, one column per ray as the path data of [[ssf_paths]] and
  [[channel]]; columns of LOS rays are not used; `None`: the plane-wave form of the TR; `(3, n_ray)`; default: None

## Outputs:
- **`loss_dB`** — Loss in dB, >= 0 (used by [[gbsm.channel]] as `ray_loss_dB`); `(n_ray, n_freq)`

## Notes:
- **Geometry**: each screen is turned about its center to face the ray, with horizontal top and bottom edges. The edge
  distances are those of the screen center in ray coordinates: along the direction from the Rx toward the source of the
  ray (`aoa`, `eoa`), horizontal across it (along `(-sin(aoa), cos(aoa), 0)`, also for a vertical ray), and
  perpendicular to both
- **Path types**: LOS rays (`path_type` 0) arrive from the Tx, whatever `aoa` and `eoa` say (e.g. angles of ray data at
  other positions), and use the path difference over both ends with the Tx as the source.
  NLOS and GR rays use, as in the TR, the distance to the receiver only (a plane wave: screens beyond the last scatterer
  also attenuate), or with `lbs_pos` the path difference over both ends with their last-bounce scatterer as the source
  (GR: the specular point). GR rays are not covered by the TR. A screen behind the receiver, and in the two-end forms
  one beyond the source, gives no loss
- **Use with [[gbsm.channel]]**: per snapshot, `center_freq` = `rays["center_freq"][i_freq]`, the snapshot
  positions as `tx_pos`, `rx_pos`, and as angles `rays["aoa"]`, `rays["eoa"]` (`"phase"`) or the angles of [[ssf_paths]]
  at the snapshot (`"drift"`; its rows are the kept rays, placed with `ray_ind`); `lbs_pos` from `rays["lbs_pos"]` after
  [[ssf_scatterers]] or from [[ssf_paths]] (`"drift"` only; empty: plane wave), in the order of the angles; the column
  is one snapshot of `ray_loss_dB`
- **Screens near the transmitter**: exchange the ends (departure angles, positions, `fbs_pos` for `lbs_pos`)
- **Errors**: raises `ValueError` for invalid input

## See also:
- [[gbsm.channel]] (applies the loss per ray and snapshot)
- [[ssf_paths]] (arrival angles at moved positions)
MD!*/

py::array_t<double> screen_loss(const py::array_t<double> &center_freq,
                                const py::array_t<double> &tx_pos,
                                const py::array_t<double> &rx_pos,
                                const py::array_t<double> &aoa,
                                const py::array_t<double> &eoa,
                                const py::array_t<double> &screen_pos,
                                const py::array_t<double> &screen_size,
                                py::handle path_type,
                                py::handle lbs_pos)
{
    const auto center_freq_a = qd_python_numpy2arma_Col<double>(center_freq, true);
    const auto tx_pos_a = qd_python_numpy2arma_Mat<double>(tx_pos, true);
    const auto rx_pos_a = qd_python_numpy2arma_Mat<double>(rx_pos, true);
    const auto aoa_a = qd_python_numpy2arma_Col<double>(aoa, true);
    const auto eoa_a = qd_python_numpy2arma_Col<double>(eoa, true);
    const auto screen_pos_a = qd_python_numpy2arma_Mat<double>(screen_pos, true);
    const auto screen_size_a = qd_python_numpy2arma_Mat<double>(screen_size, true);
    const auto path_type_a = qd_python_u32_entries(path_type, "path_type");
    const auto lbs_pos_a = qd_python_numpy2arma_Mat<double>(lbs_pos, true);

    const arma::mat loss_dB = quadriga_lib::screen_loss(center_freq_a, tx_pos_a, rx_pos_a, aoa_a, eoa_a, screen_pos_a,
                                                        screen_size_a, path_type_a, lbs_pos_a);
    return qd_python_copy2numpy(&loss_dB);
}

/*!MD
# blocker_loss
Loss of arrival directions by blockers around the receiver

- People and vehicles near a terminal, and the user's own body, block some directions of arrival. This function computes
  the loss of each direction with blockage model A (TR 38.901 clause 7.6.4.1): the knife-edge loss of eqs. (7.6-22) to
  (7.6-27) for rectangular angular regions around the receiver, and 30 dB inside a self-blocking region
- The regions are inputs of the caller; in a layout, [[init_link_states]] with the flags `"blockage"` and `"selfblock"`
  draws them
- Pass the result as `ray_loss_dB` to [[gbsm.channel]], one column per snapshot

## Usage:
```
loss_dB = quadriga_lib.gbsm.blocker_loss( center_freq, aoa, eoa, blockers, *, self_region, heading, \
    src_dist )
```

## Inputs:
- **`center_freq`** — Center frequencies in Hz, > 0; `(n_freq,)`
- **`aoa`**, **`eoa`** — Azimuth and elevation of arrival in rad, GCS; `(n_dir,)`
- **`blockers`** — Blocker regions in the GCS, one column per blocker; `(5, n_blocker)`, `n_blocker = 0` allowed; one blocker also `(5,)` or `(1, 5)`;
  `[azimuth, elevation, width, height, distance]`:
  - `azimuth`: of the center in rad
  - `elevation`: of the center in rad
  - `width`: azimuth span in rad, > 0 and < 60°
  - `height`: elevation span in rad, > 0 and < 60°
  - `distance`: from the receiver in m, > 0
- **`self_region`** — Self-blocking region in the user frame (TR 38.901 Table 7.6.4.1-1); `None`: none; default: None;
  `[azimuth, elevation, width, height]`:
  - `azimuth`: of the center in rad, relative to `heading`; portrait 260°, landscape 40°
  - `elevation`: of the center in rad; portrait -10°, landscape -20°
  - `width`: azimuth span in rad, in (0, 360°]; portrait 120°, landscape 160°
  - `height`: elevation span in rad, in (0, 180°]; portrait 80°, landscape 75°
- **`heading`** — Heading of the receiver in rad; turns the self-blocking region; default: 0
- **`src_dist`** — Distance from the receiver to the source of each direction in m (e.g. the last-bounce
  scatterer), > 0, inf allowed; `None`: the plane wave of the TR; `(n_dir,)`; default: None

## Outputs:
- **`loss_dB`** — Loss in dB, >= 0 (used by [[gbsm.channel]] as `ray_loss_dB`); `(n_dir, n_freq)`

## Example:
```
import numpy as np
import quadriga_lib as qd

# One blocker 10 m away at 30° azimuth, 10° wide and 5° high; arrivals across it at 28 GHz
blk = np.array([np.deg2rad(30), 0.0, np.deg2rad(10), np.deg2rad(5), 10.0])
aoa = np.deg2rad(np.linspace(15, 45, 31))
loss = qd.gbsm.blocker_loss(28e9, aoa, np.zeros(31), blk)
```

## Notes:
- **Blockers**: a direction within the full span around the center (`|Δazimuth| < width`, `|Δelevation| < height`)
  gets the loss of eq. (7.6-22) with the signs of Table 7.6.4.1-3; elsewhere 0 dB. Azimuth differences wrap at ±180°
- **Source distance**: the TR assumes a plane wave, i.e. the path difference `r (1/cos A - 1)` of an edge at angle `A`.
  With `src_dist` = `D`, the path difference is that of the edge at distance `r` and a source at `D`; a blocker
  at or beyond the source (`D <= r`) gives no loss; `D` = inf gives the TR value
- **Self-blocking**: 30 dB inside the region; the region turns with the heading only, not with tilt or bank, since
  the body stays upright when the device is tilted (library choice; the TR defines the region in the UT LCS)
- **Sum**: the losses of all regions add in dB (library choice; the TR states this for model B only)
- **Errors**: raises `ValueError` for invalid input

## See also:
- [[screen_loss]] (blockage model B)
- [[gbsm.channel]] (applies the loss per ray and snapshot)
- [[init_link_states]] (blockage in a layout)
MD!*/

py::array_t<double> blocker_loss(const py::array_t<double> &center_freq,
                                 const py::array_t<double> &aoa,
                                 const py::array_t<double> &eoa,
                                 const py::array_t<double> &blockers,
                                 py::handle self_region,
                                 double heading,
                                 py::handle src_dist)
{
    const auto center_freq_a = qd_python_numpy2arma_Col<double>(center_freq, true);
    const auto aoa_a = qd_python_numpy2arma_Col<double>(aoa, true);
    const auto eoa_a = qd_python_numpy2arma_Col<double>(eoa, true);
    const auto blockers_a = qd_python_numpy2arma_Mat<double>(blockers, true); // (5,) = one blocker
    const auto self_a = qd_python_numpy2arma_Col<double>(self_region, true);
    const auto src_a = qd_python_numpy2arma_Col<double>(src_dist, true);

    const arma::mat loss_dB = quadriga_lib::blocker_loss(center_freq_a, aoa_a, eoa_a, blockers_a, self_a, heading, src_a);
    return qd_python_copy2numpy(&loss_dB);
}

