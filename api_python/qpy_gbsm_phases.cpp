// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python_types.hpp"
#include "qd_helpers_gbsm.hpp"

/*!SECTION
Geometry-based stochastic model
SECTION!*/

/*!MD
# gbsm.draw
Spatially correlated normalized random values of one random set at a set of links

- Second step of the random values of the GBSM: evaluates the SOS phases of [[gbsm.init]] at the link positions, one
  column per generator, as [[sos.val]] with the frequencies turned by `rotation`. Nearby links get similar values, links
  far apart independent ones
- The value of a link depends neither on the other links of the call nor on the other columns; without the flag
  `"dual"` not on `tx_pos`. The sets, their columns and the functions that take them are listed in the Notes
- 2D mode (flag `"horizontal"`, as in the TR): the values are correlated in the x-y plane, and links on different floors
  get independent values; 3D mode (legacy QuaDRiGa): correlated over the height as well

## Usage:
```
rnd = quadriga_lib.gbsm.draw( scenpar, set_type, tx_pos, rx_pos, phase, *, rotation, set_id, preset, \
    floor_id, center_freq, flags )
```

## Inputs:
- **`scenpar`** — Scenario parameters; decorrelation distances, `NumClusters`, `NumSubPaths`, `PerClusterDS*`,
  `PerClusterAS_A` and `PerClusterAS_D`
- **`set_type`** — Set type of [[gbsm.init]]; str
- **`tx_pos`** — Tx positions in m; used in dual mobility, always validated; `(3,)` or `(3, n_link)`
- **`rx_pos`** — Rx positions in m; `(3, n_link)`; empty = no links
- **`phase`** — SOS phases from [[gbsm.init]], finite; `(n_coeff, n_gen, 2)`
- **`rotation`** — Rotation of the frequency set from [[gbsm.init]] (`rotate = True`), orthogonal within 1e-6;
  `None` or empty = no rotation (the fixed preset); `(3, 3)`; default: None
- **`set_id`** — Set of [[gbsm.init]]: `-1` = shared set, `k >= 0` = set of frequency `k`; ignored for `"lsf"`;
  another set with the same `n_gen` is not detected; default: -1
- **`preset`** — Preset of [[gbsm.init]]; another preset with the same `n_coeff` is not detected; default:
  `"Comb256"`
- **`floor_id`** — Floor number of the UT per link, ground floor 0 (a label; `n_fl - 1` for the UT heights of TR 38.901
  Table 7.2-1, 0 for outdoor UTs); int or float array; `None` or empty = floor 0; 2D mode only; `(n_link,)`;
  default: None
- **`center_freq`** — Carrier frequencies in Hz; required by the `"ray"` sets, whose block 14 uses the c_DS of
  frequency `set_id` (set `k`) or their mean c_DS (shared set): pass the list of the simulation (the shared set: the
  same list as to [[ssf_rays]]); ignored and not checked for all other sets; `(n_freq,)`; default: None
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = `["horizontal"]`; a given list replaces the default list
  - `"dual"`: Tx and Rx both move
  - `"horizontal"`: 2D mode; without it, 3D mode

## Output:
- **`rnd`** — Random values; `(n_link, n_gen)`

## Notes:
- **Random sets**, with `N = NumClusters - 1` and `M = NumSubPaths`; a decorrelation distance of 0 is used as 0.1 m:

| `set_type`, `set_id` | `n_gen` | Columns | Decorrelation distance | Used by |
| --- | --- | --- | --- | --- |
| `"lsf"` | 11 | 0 to 7 DS, KF, SF, ASD, ASA, ESD, ESA, XPR and 8 absolute TOA, Normal(0,1); 9 ground permittivity and 10 UMa environment height hE, Uniform(0,1) | `DS_lambda` ... `XPR_lambda` (0 to 7), `absTOA_lambda` (8), `SC_lambda` (9), `SF_lambda` (10) | [[lsp_generate]] `rnd`, [[path_loss]] `rnd_he` (column 10) |
| `"cluster"`, -1 | `9·N` | column `b·N + n` for block `b` and NLOS cluster `n`: block 0 delay, Uniform(0,1); blocks 1 to 8 Normal(0,1): 1 to 4 sign of AOD, AOA, EOD, EOA, 5 to 8 offset of the same | `SC_lambda` | [[ssf_clusters]] `rnd` |
| `"cluster"`, -1, flag `"sns"` of [[gbsm.init]] | `13·N + 5` | columns 0 to `9·N - 1` as above; visibility regions (TR 38.901 clause 7.6.14.1.3) for NLOS cluster `n`: `9·N + n` x_n (affected if x_n < Pr_sns), `10·N + n` delta_n, Normal(0,1), `11·N + n` the draw of a, `12·N + n` the corner (two equiprobable bits from one value); `13·N` to `13·N + 3` the same four for LOS; `13·N + 4` Pr_sns; Uniform(0,1) except the delta values; self-mirrored | `SC_lambda` | [[ssf_rays]] `rnd_cluster`, [[ssf_clusters]] `rnd` (first `9·N` columns) |
| `"cluster"`, `k` | `N` | cluster shadowing at frequency `k`, Normal(0,1) | `SC_lambda` | [[ssf_clusters]] `rnd_freq`, slice `k` |
| `"ray"`, -1 or `k` | `14·N·M + N` | blocks 0 to 14, below | `SC_lambda`; block 14: 1.6·c·c_DS / `PerClusterAS_A` (in rad), within 0.1 m to 10 km, with the c_DS of frequency `k` (set `k`) or the mean c_DS over `center_freq` (set -1); at the Tx in dual mobility `PerClusterAS_D` in place of `PerClusterAS_A` | [[ssf_rays]] `rnd_ray`: -1 for `"quadriga"`, `k` as slice `k` for the TR methods |

A `"ray"` set holds block `b` up to 12 for ray `m` of NLOS cluster `n` in column `b·N·M + n·M + m`: 0 to 3 coupling
ranks of AOD, AOA, EOD, EOA; 4 XPR; 5 to 8 initial phases θθ, θφ, φθ, φφ; 9 to 12 polarization power variability of
the same. Block 13, the XPR per cluster, is in column `13·N·M + n`; block 14, the ray delay of `"quadriga"` and
the `_LB` methods, in column `13·N·M + N + n·M + m`. All blocks are Normal(0,1) except block 14, Uniform(0,1).

- **Dual mobility** (`"dual"`): Tx and Rx both move; each column is the two-device generator of [[sos.val]] with the
  decorrelation distance of the column at the Rx and that of its mirror generator at the Tx (e.g. departure and arrival
  quantities exchange). While one end stays, a column changes as in single mobility; when one end moves far, the link
  decorrelates. Swapping Tx and Rx exchanges the mirror columns; a self-mirrored column keeps its value, except block 14
  of the shared `"ray"` set when `PerClusterAS_D` and `PerClusterAS_A` differ. Every column keeps its distribution
- **Floors in 2D mode**: links with equal `floor_id` share one field, fields of different floors are uncorrelated at
  equal horizontal positions (TR 38.901 Table 7.5-6 note 3): exactly for IDs in the same group of `n_coeff` consecutive
  IDs (0 to `n_coeff - 1`, ...), otherwise up to a random residual of standard deviation `1/sqrt(2·n_coeff)`. In dual
  mobility both devices of a link are on the link's floor
- **3D mode**: the height separates the floors, so UTs on different floors are correlated by the ACF of their height
  difference. The per-link statistics are the same in both modes
- **Precision**: the values are within `4e-7 · sqrt(2·n_coeff)` of a double-precision evaluation, the self-mirrored
  columns in dual mobility within about 1.7 times that
- **Empty and `"sns"` sets**: an empty set (`NumClusters = 1`) gives `(n_link, 0)` and accepts any empty `phase`; the
  shared `"cluster"` set is read with or without the columns of the flag `"sns"` of [[gbsm.init]], as the size of
  `phase` gives

## See also:
- [[gbsm.init]] (the SOS phases and the rotation)
- [[lsp_generate]] (the large-scale parameters from the `"lsf"` set)
- [[path_loss]] (column 10 of the `"lsf"` set as `rnd_he`)
- [[ssf_clusters]] (the clusters from the `"cluster"` sets)
- [[ssf_rays]] (the rays from the `"ray"` sets)
MD!*/

py::array_t<double> gbsm_draw(py::handle scenpar,
                              const std::string &set_type,
                              const py::array_t<double> &tx_pos,
                              const py::array_t<double> &rx_pos,
                              const py::array_t<double> &phase,
                              py::handle rotation,
                              long long set_id,
                              const std::string &preset,
                              py::handle floor_id,
                              py::handle center_freq,
                              py::handle flags)
{
    const auto scenpar_a = qd_python_dict2scenpar(scenpar, "scenpar");
    const auto phase_a = qd_python_numpy2arma_Cube<double>(phase, true);
    const auto tx_pos_a = qd_python_numpy2arma_Mat<double>(tx_pos, true);
    const auto rx_pos_a = qd_python_numpy2arma_Mat<double>(rx_pos, true);
    const auto rotation_a = qd_python_numpy2arma_Mat<double>(rotation, true);
    const arma::u32_vec floor_id_a = qd_python_u32_entries(floor_id, "floor_id");
    const auto center_freq_a = qd_python_numpy2arma_Col<double>(center_freq, true);
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {"horizontal"}, "flags");

    const arma::mat rnd = quadriga_lib::gbsm_draw(scenpar_a, set_type, tx_pos_a, rx_pos_a, phase_a, rotation_a,
                                                  (arma::sword)set_id, preset, floor_id_a, center_freq_a, flags_l);
    return qd_python_copy2numpy(&rnd);
}

/*!MD
# gbsm.init
SOS phases and rotation of one random set of a BS site and scenario

- The GBSM needs random values that change smoothly with the position, so that nearby links get similar LSPs, clusters
  and rays (spatial consistency, TR 38.901 clause 7.6.3). They come in two steps: this function draws the random phases
  (SOS phases) of the [sum-of-sinusoids (SOS)](python_api.html#sec-sum-of-sinusoids-random-number-generator) generators
  of one random set, and [[gbsm.draw]] evaluates them at the links
- One call per BS site, scenario and random set; the sets and their columns are listed in [[gbsm.draw]]. Store `phase`
  and `rotation`, or the seed, to evaluate the same fields again along tracks or on maps

## Usage:
```
phase = quadriga_lib.gbsm.init( scenpar, set_type, *, seed, set_id, preset, tx_pos, rx_pos, flags )
phase, rotation = quadriga_lib.gbsm.init( scenpar, set_type, *, seed, set_id, preset, tx_pos, \
    rx_pos, flags, rotate=True )
```

## Inputs:
- **`scenpar`** — Scenario parameters; the decorrelation distances, `NumClusters` and `NumSubPaths` are used
- **`set_type`** — `"lsf"`, `"cluster"` or `"ray"`; str
- **`seed`** — Seed of the site and scenario; int from -1 to 2^63-1; -1 = system random device, new SOS phases on each
  call; default: -1
- **`set_id`** — `-1` = shared set, `k >= 0` = set of frequency `k`; ignored for `"lsf"`; default: -1
- **`preset`** — Sum-of-sinusoids preset, see [[sos.preset]]; sets `n_coeff`; default: `"Comb256"`
- **`tx_pos`**, **`rx_pos`** — Bias-removal positions in m as in [[gbsm.draw]]; `"lsf"` only, else `ValueError`;
  default: None
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); the first
  three are used by `"lsf"` only; default: `None` = `["debias", "horizontal"]`; a given list replaces the default list
  - `"dual"`: with bias removal, Tx and Rx both move; as in [[gbsm.draw]]
  - `"debias"`: remove the sample mean over the positions; needs `rx_pos` with at least 3 columns, else no effect
  - `"horizontal"`: with bias removal, 2D mode; without it, 3D mode; as in [[gbsm.draw]]
  - `"sns"`: shared `"cluster"` set only (`set_id = -1`, else `ValueError`): `4·N + 5` more columns for the
    visibility regions of [[ssf_rays]] (TR 38.901 clause 7.6.14.1.3), `13·N + 5` in total; the first `9·N` columns
    are those of the set without the flag
- **`rotate`** — `True`: rotate the frequency set and return the rotation; default: False

## Outputs:
- **`phase`** — SOS phases in rad, in [-pi, pi), row = sinusoid, column = generator; slice 0 = Rx side, slice 1 = Tx
  side; `(n_coeff, n_gen, 2)`
- **`rotation`** — Rotation of the frequency set, `rotate = True` only; `(3, 3)`

## Notes:
- **Rotation** (`rotate = True`): the random rotation of the frequency set that [[sos.init]] draws for the seed of the
  set, one for all generators of the set; without it, far-apart links keep a correlation residual of rms
  `1/sqrt(2·n_coeff)` that is the same in every drop (see [[sos.init]]). `False`: no rotation. The `"lsf"` bias removal
  uses the rotated frequencies, so pass the same `rotation` to [[gbsm.draw]]
- **Sample correlation**: within one drop, the columns of a set keep a sample cross-correlation of rms about
  `1/sqrt(2·n_coeff)` (0.04 for 256 sinusoids, also with `rotation`), so the inter-LSP correlations of one drop of 3000
  links differ from those of the conf file by about 0.04 rms, single pairs by up to about 0.15; this averages out over
  drops
- **Reproducibility**: the SOS phases and the rotation are a fixed function of `seed`, `set_type` and `set_id`, equal on
  all platforms within rounding (bias-removed `"lsf"` phases within about 2e-14 rad; they also depend on `rotate`); the
  sets are independent; each scenario of a site needs its own seed
- **Bias removal** of `"lsf"` (flag `"debias"`): [[sos.remove_bias]] sets the sample mean of columns 0 to 8 over the
  links (in 2D mode all on floor 0) to 0, so these means do not vary from drop to drop; in dual mobility columns 4 (ASA)
  and 6 (ESA), the ASD and ESD fields with Tx and Rx exchanged, are not corrected
- **`NumClusters = 1`**: all sets but `"lsf"` are empty
- **TR 38.901 clause 7.4.4 literally**: preset `Exp256` without bias removal

## See also:
- [[gbsm.draw]] (evaluates the SOS phases at the links)
- [[sos.init]], [[sos.val]] (SOS phases, rotation and evaluation of one generator)
- [[sos.remove_bias]] (the bias removal)
MD!*/

py::object gbsm_init(py::handle scenpar,
                     const std::string &set_type,
                     long long seed,
                     long long set_id,
                     const std::string &preset,
                     py::handle tx_pos,
                     py::handle rx_pos,
                     py::handle flags,
                     py::handle rotate)
{
    const auto scenpar_a = qd_python_dict2scenpar(scenpar, "scenpar");
    const auto tx_pos_a = qd_python_numpy2arma_Mat<double>(tx_pos, true);
    const auto rx_pos_a = qd_python_numpy2arma_Mat<double>(rx_pos, true);
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {"debias", "horizontal"}, "flags");
    const bool rotate_b = qd_python_flag(rotate, false, "rotate");

    arma::mat rotation;
    const arma::cube phase = quadriga_lib::gbsm_init(scenpar_a, set_type, (arma::sword)seed, (arma::sword)set_id, preset,
                                                     tx_pos_a, rx_pos_a, flags_l,
                                                     rotate_b ? &rotation : nullptr);
    if (!rotate_b)
        return qd_python_copy2numpy(&phase);
    return py::make_tuple(qd_python_copy2numpy(&phase), qd_python_copy2numpy(&rotation));
}
