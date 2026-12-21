// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python_types.hpp"
#include "qd_helpers_gbsm.hpp"

/*!SECTION
Geometry-based stochastic model
SECTION!*/

/*!MD
# gbsm.draw
Evaluate a random set at the links: spatially correlated random values

- Second step of the random values of the GBSM: evaluates the SOS phases of [[gbsm.init]] at the link positions, one
  column per generator, as [[sos.val]] with `sos_rotation`. Nearby links get similar values, links far apart
  independent ones; the sets and their columns are listed in [[random_sets]]
- The value of a link depends neither on the other links nor on the other columns; without the flag `"dual"` not on
  `tx_pos`
- 2D mode (default, as in the TR): the values are correlated in the x-y plane, and links on different floors get
  independent values; 3D mode (flag `"3d"`): correlated over the height as well

## Usage:
```
rnd = quadriga_lib.gbsm.draw( scenpar, set_type, sos_phase, tx_pos, rx_pos, *, flags, i_freq, sos_rotation, \
    preset, floor_id, center_freq )
```

## Inputs:
- **`scenpar`** — Scenario parameters (from [[conf_file_read]]); used: the decorrelation distances of the set (see
  [[random_sets]]), `NumClusters` and `NumSubPaths` (the size of the set) and, for `"ray"`, the `PerClusterDS*` keys,
  `PerClusterAS_A` and `PerClusterAS_D`
- **`set_type`** — Random set: `"lsf"`, `"cluster"`, `"clsf"` or `"ray"`; the one used for [[gbsm.init]]; str
- **`sos_phase`** — SOS phases (from [[gbsm.init]]); `n_sin` sinusoids (set by `preset`) for each of the
  `n_gen` columns of the set; `(n_sin, n_gen, 2)`
- **`tx_pos`** — Tx positions in m; used only with `"dual"`, else it may be `None` or empty; `(3, n_link)`, or `(3,)`,
  `(3, 1)` or `(1, 3)` for all links
- **`rx_pos`** — Rx positions in m; empty = no links; `(3, n_link)`
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = none
  - `"dual"`: Tx and Rx both move (Notes, **Both ends move**)
  - `"3d"`: 3D mode; without it, 2D mode (TR); `"3D"` is accepted too
- **`i_freq`** — Frequency index of the set, as for [[gbsm.init]]; not used by `"lsf"` and `"cluster"`;
  default: -1
- **`sos_rotation`** — Rotation of the spatial frequencies (from [[gbsm.init]] with `rotate = True`), orthogonal within
  1e-6; `None` or empty = no rotation; `(3, 3)`; default: None
- **`preset`** — Preset of [[gbsm.init]]; default: `"Exp256"`
- **`floor_id`** — Floor number of the UT per link, ground floor 0 (a label; `n_fl - 1` for the UT heights of TR 38.901
  Table 7.2-1, 0 for outdoor UTs); int or float array; `None` or empty = floor 0; 2D mode only; `(n_link,)`; default:
  None
- **`center_freq`** — Center frequencies in Hz, > 0; required by the `"ray"` sets, whose block 14 uses the c_DS of
  frequency `i_freq` or, for `i_freq = -1`, their mean c_DS: pass the list of the simulation (for -1 the same list as to
  [[ssf_rays]]); not used by the other sets; `(n_freq,)`; default: None

## Output:
- **`rnd`** — Random values (used by [[lsp_generate]], [[path_loss]], [[ssf_clusters]], [[ssf_rays]]); `(n_link, n_gen)`

## Notes:
- **Both ends move** (`"dual"`): each column is the two-device generator of [[sos.val]] with the decorrelation distance
  of the column at the Rx and that of its mirror generator at the Tx (e.g. departure and arrival quantities exchange).
  While one end stays, a column changes as without the flag; when one end moves far, the link decorrelates. Swapping Tx
  and Rx exchanges the mirror columns; a self-mirrored column keeps its value, except block 14 of the `"ray"` set with
  `i_freq = -1` when `PerClusterAS_D` and `PerClusterAS_A` differ. Every column keeps its distribution
- **Floors in 2D mode**: links with equal `floor_id` share one field, fields of different floors are uncorrelated at
  equal horizontal positions (TR 38.901 Table 7.5-6 note 3 and clause 7.6.3.3): exactly for IDs in the same group of
  `n_sin` consecutive IDs (0 to `n_sin - 1`, ...), otherwise up to a random residual of standard deviation
  $1/\sqrt{2\, n_\mathrm{sin}}$. With `"dual"`, both devices of a link are on the link's floor
- **3D mode**: the height separates the floors, so UTs on different floors are correlated by the ACF of their height
  difference. The per-link statistics are the same in both modes
- **Precision**: the values are within $4 \cdot 10^{-7} \sqrt{2\, n_\mathrm{sin}}$ of a double-precision evaluation
  (`n_sin` sinusoids per generator); the self-mirrored columns with `"dual"` within about 1.7 times that
- **Empty sets**: with `NumClusters = 1`, the sets `"clsf"` and `"ray"` are empty, give `(n_link, 0)` and accept any empty
  `sos_phase`; `"cluster"` keeps the 5 columns of the LOS visibility region
- **Mismatches not detected**: the SOS phases of another set or preset of the same size are not detected

## See also:
- [[gbsm.init]] (the SOS phases and the rotation)
- [[random_sets]] (the sets and their columns)
- [[lsp_generate]] (the large-scale parameters from the `"lsf"` set)
- [[path_loss]] (column 10 of the `"lsf"` set as `rnd_he`)
- [[ssf_clusters]] (the clusters from the `"cluster"` and `"clsf"` sets)
- [[ssf_rays]] (the rays from the `"ray"` sets)
MD!*/

py::array_t<double> gbsm_draw(py::handle scenpar,
                              const std::string &set_type,
                              const py::array_t<double> &sos_phase,
                              py::handle tx_pos,
                              const py::array_t<double> &rx_pos,
                              py::handle flags,
                              long long i_freq,
                              py::handle sos_rotation,
                              const std::string &preset,
                              py::handle floor_id,
                              py::handle center_freq)
{
    const auto scenpar_a = qd_python_dict2scenpar(scenpar, "scenpar");
    const auto phase_a = qd_python_numpy2arma_Cube<double>(sos_phase, true);
    const auto tx_pos_a = qd_python_numpy2arma_Mat<double>(tx_pos, true);
    const auto rx_pos_a = qd_python_numpy2arma_Mat<double>(rx_pos, true);
    const auto rotation_a = qd_python_numpy2arma_Mat<double>(sos_rotation, true);
    const arma::u32_vec floor_id_a = qd_python_u32_entries(floor_id, "floor_id");
    const auto center_freq_a = qd_python_numpy2arma_Col<double>(center_freq, true);
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");

    const arma::mat rnd = quadriga_lib::gbsm_draw(scenpar_a, set_type, phase_a, tx_pos_a, rx_pos_a, flags_l,
                                                  (arma::sword)i_freq, rotation_a, preset, floor_id_a, center_freq_a);
    return qd_python_copy2numpy(&rnd);
}

/*!MD
# gbsm.init
Draw the SOS phases of one random set of a BS site and scenario

- The GBSM needs random values that change smoothly with the position, so that nearby links get similar large-scale
  parameters, clusters and rays (spatial consistency, TR 38.901 clause 7.6.3). They come in two steps: this function
  draws the random phases (SOS phases) of the sum-of-sinusoids generators of one random set ([[random_sets]]), and
  [[gbsm.draw]] evaluates them at the links
- One call per BS site, scenario and set; store `sos_phase` and `sos_rotation`, or the seed, to evaluate the same fields
  again along tracks or on maps
- With link positions, the `"lsf"` set is corrected so that the mean of its values over these links is 0 (bias removal,
  Notes); without positions, as in TR 38.901, it is not

## Usage:
```
sos_phase = quadriga_lib.gbsm.init( scenpar, set_type, *, flags, i_freq, seed, preset, tx_pos, rx_pos )
sos_phase, sos_rotation = quadriga_lib.gbsm.init( scenpar, set_type, *, flags, i_freq, seed, preset, \
    tx_pos, rx_pos, rotate=True )
```

## Inputs:
- **`scenpar`** — Scenario parameters (from [[conf_file_read]]); used: `NumClusters` and `NumSubPaths` (the size of the
  set) and, for the bias removal, the decorrelation distances of the `"lsf"` set
- **`set_type`** — Random set: `"lsf"`, `"cluster"`, `"clsf"` or `"ray"`, see [[random_sets]]; str
- **`flags`** — Options of the bias removal, a `str` or a list of `str`
  ([usage notes](python_api.html#sec-general-usage-notes)); default: `None` = none
  - `"dual"`: Tx and Rx both move, as in [[gbsm.draw]]
  - `"3d"`: 3D mode, as in [[gbsm.draw]]; without it, 2D mode (TR); `"3D"` is accepted too
- **`i_freq`** — Index into `center_freq`, 0-based: for `"clsf"` the set of that frequency, >= 0; for `"ray"`
  -1 = one set for all frequencies (`"quadriga"`), else the set of that frequency (TR methods); not used by the other
  sets; default: -1
- **`seed`** — Seed of the site and scenario, the same for all sets, >= 0 (at most 2^63-1); `int`; -1: drawn from the
  system random device, new SOS phases on each call; default: -1
- **`preset`** — Sum-of-sinusoids preset, see [[sos.preset]]; sets the number of sinusoids per generator, `n_sin`
  (e.g. 256 for `"Exp256"`); default: `"Exp256"` (TR 38.901 clause 7.4.4); `"Comb256"`, smooth at distance 0, suits
  `"quadriga"` and tracks (the layout functions use it for `"quadriga"`)
- **`tx_pos`**, **`rx_pos`** — Link positions in m for the bias removal of the `"lsf"` set, as in [[gbsm.draw]];
  `rx_pos` with at least 3 links turns the bias removal on, `tx_pos` is needed with `"dual"`; other sets: `ValueError`;
  `None`: no bias removal; `(3, n_link)`, or `(3,)`, `(3, 1)` or `(1, 3)` for all links (Tx), `(3, n_link)` (Rx);
  default: None
- **`rotate`** — `True`: rotate the spatial frequencies and return the rotation; default: False

## Outputs:
- **`sos_phase`** — SOS phases in rad (used by [[gbsm.draw]]), in [-pi, pi), row = sinusoid, column = generator;
  slice 0 = Rx side, slice 1 = Tx side; `(n_sin, n_gen, 2)`
- **`sos_rotation`** — Random rotation of the spatial frequencies (used by [[gbsm.draw]]); `rotate = True` only; `(3,
  3)`

## Notes:
- **Bias removal**: [[sos.remove_bias]] sets the sample mean of columns 0 to 8 of the `"lsf"` set over the links (in 2D
  mode all on floor 0) to 0, so the mean LSPs of a drop do not vary from drop to drop; with `"dual"`, columns 4 (ASA)
  and 6 (ESA), the ASD and ESD fields with Tx and Rx exchanged, are not corrected
- **Rotation** (`rotate = True`): the random rotation of the spatial frequencies that [[sos.init]] draws for the seed
  of the set, one for all generators of the set; without it, far-apart links keep a correlation residual of rms
  $1/\sqrt{2\, n_\mathrm{sin}}$ that is the same in every drop
  ([SOS section intro](python_api.html#sec-sum-of-sinusoids-random-fields)). `False`: no rotation. The bias removal
  uses the rotated frequencies, so pass the same `sos_rotation` to [[gbsm.draw]]
- **Sample correlation**: within one drop, the columns of a set keep a sample cross-correlation of rms about
  $1/\sqrt{2\, n_\mathrm{sin}}$ (0.04 for 256 sinusoids, also with the rotation), so the inter-LSP correlations of one
  drop of 3000 links differ from those of the conf file by about 0.04 rms, single pairs by up to about 0.15; this
  averages out over drops
- **Reproducibility**: the SOS phases and the rotation are a fixed function of `seed`, `set_type` and `i_freq`, equal on
  all platforms within rounding (bias-removed `"lsf"` phases within about 2e-14 rad; they also depend on `rotate`); the
  sets are independent; each scenario of a site needs its own seed
- **`NumClusters = 1`**: all sets but `"lsf"` and `"cluster"` (5 columns) are empty
- **TR 38.901 clause 7.4.4 literally**: the default preset `Exp256` and no positions (no bias removal)

## See also:
- [[gbsm.draw]] (evaluates the SOS phases at the links)
- [[sos.init]], [[sos.val]] (SOS phases, rotation and evaluation of one generator)
- [[sos.remove_bias]] (the bias removal)
MD!*/

py::object gbsm_init(py::handle scenpar,
                     const std::string &set_type,
                     py::handle flags,
                     long long i_freq,
                     long long seed,
                     const std::string &preset,
                     py::handle tx_pos,
                     py::handle rx_pos,
                     py::handle rotate)
{
    const auto scenpar_a = qd_python_dict2scenpar(scenpar, "scenpar");
    const auto tx_pos_a = qd_python_numpy2arma_Mat<double>(tx_pos, true);
    const auto rx_pos_a = qd_python_numpy2arma_Mat<double>(rx_pos, true);
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");
    const bool rotate_b = qd_python_flag(rotate, false, "rotate");

    arma::mat rotation;
    const arma::cube phase = quadriga_lib::gbsm_init(scenpar_a, set_type, flags_l, (arma::sword)i_freq, (arma::sword)seed,
                                                     preset, tx_pos_a, rx_pos_a, rotate_b ? &rotation : nullptr);
    if (!rotate_b)
        return qd_python_copy2numpy(&phase);
    return py::make_tuple(qd_python_copy2numpy(&phase), qd_python_copy2numpy(&rotation));
}
