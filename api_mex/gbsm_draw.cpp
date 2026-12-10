// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex_types.hpp"

/*!SECTION
Geometry-based stochastic model
SECTION!*/

/*!MD
# GBSM_DRAW
Evaluate a random set at the links: spatially correlated random values

- Second step of the random values of the GBSM: evaluates the SOS phases of [[gbsm_init]] at the link positions, one
  column per generator, as [[sos_val]] with the frequencies turned by `sos_rotation`. Nearby links get similar values,
  links far apart independent ones; the sets and their columns are listed in [[random_sets]]
- The value of a link depends neither on the other links nor on the other columns; without the flag `'dual'` not on
  `tx_pos`
- 2D mode (default, as in the TR): the values are correlated in the x-y plane, and links on different floors get
  independent values; 3D mode (flag `'3d'`): correlated over the height as well

## Usage:
```
rnd = quadriga_lib.gbsm_draw( scenpar, set_type, sos_phase, tx_pos, rx_pos, flags, i_freq, sos_rotation, ...
    preset, floor_id, center_freq );
```

## Inputs:
- **`scenpar`** — Scenario parameters (from [[conf_file_read]]); used: the decorrelation distances of the set (see
  [[random_sets]]), `NumClusters` and `NumSubPaths` (the size of the set) and, for `'ray'`, the `PerClusterDS*` keys,
  `PerClusterAS_A` and `PerClusterAS_D`
- **`set_type`** — Random set: `'lsf'`, `'cluster'`, `'clsf'` or `'ray'`; the one used for [[gbsm_init]];
  string
- **`sos_phase`** — SOS phases (from [[gbsm_init]]), finite; `n_sin` sinusoids (set by `preset`) for each of the
  `n_gen` columns of the set; `[n_sin, n_gen, 2]`
- **`tx_pos`** — Tx positions in [m]; used only with `'dual'`, else it may be `[]`; `[3, 1]`, `[1, 3]` or `[3, n_link]`
- **`rx_pos`** — Rx positions in [m]; empty = no links; `[3, n_link]`
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'dual'`: Tx and Rx both move (Notes, **Both ends move**)
  - `'3d'`: 3D mode; without it, 2D mode (TR); `'3D'` is accepted too
- **`i_freq`** — Carrier-frequency index of the set, as for [[gbsm_init]]; not used by `'lsf'` and `'cluster'`;
  default: 0
- **`sos_rotation`** — Rotation of the spatial frequencies (from [[gbsm_init]], second output), orthogonal within 1e-6;
  empty = no rotation; `[3, 3]`; default: `[]`
- **`preset`** — Preset of [[gbsm_init]]; default: `'Exp256'`
- **`floor_id`** — Floor number of the UT per link, ground floor 0 (a label, not shifted; `n_fl - 1` for the UT heights
  of TR 38.901 Table 7.2-1, 0 for outdoor UTs); 2D mode only; `[n_link]`; default: all 0
- **`center_freq`** *(optional)* — Carrier frequencies in [Hz], finite and > 0; required by the `'ray'` sets, whose
  block 14 uses the c_DS of frequency `i_freq` or, for `i_freq = 0`, their mean c_DS: pass the list of the simulation
  (for 0 the same list as to [[ssf_rays]]); not used by the other sets; `[n_freq]`

## Output:
- **`rnd`** — Random values (used by [[lsp_generate]], [[path_loss]], [[ssf_clusters]], [[ssf_rays]]); `[n_link, n_gen]`

## Notes:
- **Both ends move** (`'dual'`): each column is the two-device generator of [[sos_val]] with the decorrelation distance
  of the column at the Rx and that of its mirror generator at the Tx (e.g. departure and arrival quantities exchange).
  While one end stays, a column changes as without the flag; when one end moves far, the link decorrelates. Swapping Tx
  and Rx exchanges the mirror columns; a self-mirrored column keeps its value, except block 14 of the `'ray'` set with
  `i_freq = 0` when `PerClusterAS_D` and `PerClusterAS_A` differ. Every column keeps its distribution
- **Floors in 2D mode**: links with equal `floor_id` share one field, fields of different floors are uncorrelated at
  equal horizontal positions (TR 38.901 Table 7.5-6 note 3 and clause 7.6.3.3): exactly for IDs in the same group of
  `n_sin` consecutive IDs (0 to `n_sin - 1`, ...), otherwise up to a random residual of standard deviation
  `1/sqrt(2·n_sin)`. With `'dual'`, both devices of a link are on the link's floor
- **3D mode**: the height separates the floors, so UTs on different floors are correlated by the ACF of their height
  difference. The per-link statistics are the same in both modes
- **Precision**: the values are within `4e-7 · sqrt(2·n_sin)` of a double-precision evaluation (`n_sin` sinusoids
  per generator); the self-mirrored columns with `'dual'` within about 1.7 times that
- **Empty sets**: with `NumClusters = 1`, the sets `'clsf'` and `'ray'` are empty, give `[n_link, 0]` and accept any empty
  `sos_phase`; `'cluster'` keeps the 5 columns of the LOS visibility region
- **Mismatches not detected**: the SOS phases of another set or preset of the same size are not detected

## See also:
- [[gbsm_init]] (the SOS phases and the rotation)
- [[random_sets]] (the sets and their columns)
- [[lsp_generate]] (the large-scale parameters from the `'lsf'` set)
- [[path_loss]] (column 11 of the `'lsf'` set as `rnd_he`)
- [[ssf_clusters]] (the clusters from the `'cluster'` and `'clsf'` sets)
- [[ssf_rays]] (the rays from the `'ray'` sets)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 5 || nrhs > 11)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 1)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const auto scenpar = qd_mex_struct2scenpar(prhs[0], "scenpar");
    const std::string set_type = qd_mex_get_string(prhs[1], "", "set_type");
    const arma::cube sos_phase = qd_mex_get_Cube<double>(prhs[2], false, "sos_phase");
    const arma::mat tx_pos = qd_mex_get_Mat<double>(prhs[3], false, "tx_pos");
    const arma::mat rx_pos = qd_mex_get_Mat<double>(prhs[4], false, "rx_pos");
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 6) ? nullptr : prhs[5], {}, "flags");
    const double i_freq_in = (nrhs < 7) ? 0.0 : qd_mex_get_scalar<double>(prhs[6], "i_freq", 0.0);
    const arma::mat sos_rotation = (nrhs < 8) ? arma::mat() : qd_mex_get_Mat<double>(prhs[7], false, "sos_rotation");
    const std::string preset = (nrhs < 9) ? std::string("Exp256") : qd_mex_get_string(prhs[8], "Exp256", "preset");
    const arma::u32_vec floor_id = (nrhs < 10) ? arma::u32_vec() : qd_mex_get_Col<unsigned>(prhs[9], false, "floor_id");
    const arma::vec center_freq = (nrhs < 11) ? arma::vec() : qd_mex_get_Col<double>(prhs[10], false, "center_freq");

    // Frequency index: MATLAB 0 = one set for all frequencies, k >= 1 = frequency k (1-based); C++ -1 and k - 1; not
    // used (and not checked) by the other set types
    const bool used = set_type == "clsf" || set_type == "ray";
    if (used && !(i_freq_in >= 0.0 && i_freq_in < 9007199254740992.0 && i_freq_in == std::floor(i_freq_in)))
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Input 'i_freq' must be 0 (one set for all frequencies) or a frequency index >= 1.");
    if (set_type == "clsf" && i_freq_in == 0.0)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Input 'i_freq' must be a frequency index >= 1 for the set type 'clsf'.");
    if (set_type == "ray" && i_freq_in > (double)center_freq.n_elem && !center_freq.is_empty())
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Input 'i_freq' must not exceed the number of frequencies in 'center_freq' for the 'ray' sets.");
    const arma::sword i_freq = used ? (arma::sword)i_freq_in - 1 : -1;

    arma::mat rnd;
    CALL_QD(rnd = quadriga_lib::gbsm_draw(scenpar, set_type, sos_phase, tx_pos, rx_pos, flags, i_freq, sos_rotation,
                                          preset, floor_id, center_freq));
    plhs[0] = qd_mex_copy2matlab(&rnd); // [0, n_gen] for zero links
}
