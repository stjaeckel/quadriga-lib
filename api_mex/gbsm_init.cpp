// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex_types.hpp"

/*!SECTION
Geometry-based stochastic model
SECTION!*/

/*!MD
# GBSM_INIT
Draw the SOS phases of one random set of a BS site and scenario

- The GBSM needs random values that change smoothly with the position, so that nearby links get similar large-scale
  parameters, clusters and rays (spatial consistency, TR 38.901 clause 7.6.3). They come in two steps: this function
  draws the random phases (SOS phases) of the sum-of-sinusoids generators of one random set ([[random_sets]]), and
  [[gbsm_draw]] evaluates them at the links
- One call per BS site, scenario and set; store `sos_phase` and `sos_rotation`, or the seed, to evaluate the same fields
  again along tracks or on maps
- With link positions, the `'lsf'` set is corrected so that the mean of its values over these links is 0 (bias removal,
  Notes); without positions, as in TR 38.901, it is not

## Usage:
```
[ sos_phase, sos_rotation ] = quadriga_lib.gbsm_init( scenpar, set_type, flags, i_freq, seed, preset, ...
    tx_pos, rx_pos );
```

## Inputs:
- **`scenpar`** — Scenario parameters (from [[conf_file_read]]); used: `NumClusters` and `NumSubPaths` (the size of the
  set) and, for the bias removal, the decorrelation distances of the `'lsf'` set
- **`set_type`** — Random set: `'lsf'`, `'cluster'`, `'clsf'` or `'ray'`, see [[random_sets]]; string
- **`flags`** — Options of the bias removal, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'dual'`: Tx and Rx both move, as in [[gbsm_draw]]
  - `'3d'`: 3D mode, as in [[gbsm_draw]]; without it, 2D mode (TR); `'3D'` is accepted too
- **`i_freq`** — Index into `center_freq`, 1-based: for `'clsf'` the set of that frequency, >= 1; for `'ray'` 0 =
  one set for all frequencies (`'quadriga'`), else the set of that frequency (TR methods); not used by the other sets;
  default: 0
- **`seed`** — Seed of the site and scenario, the same for all sets, >= 0 (at most 2^63-1); -1: drawn from the system
  random device, new SOS phases on each call; default: -1
- **`preset`** — Sum-of-sinusoids preset, see [[sos_preset]]; sets the number of sinusoids per generator, `n_sin`
  (e.g. 256 for `'Exp256'`); default: `'Exp256'` (TR 38.901 clause 7.4.4); `'Comb256'`, smooth at distance 0, suits
  `'quadriga'` and tracks (the layout functions use it for `'quadriga'`)
- **`tx_pos`**, **`rx_pos`** *(optional)* — Link positions in m for the bias removal of the `'lsf'` set, as in
  [[gbsm_draw]]; `rx_pos` with at least 3 links turns the bias removal on, `tx_pos` is needed with `'dual'`; other sets:
  an error; omitted: no bias removal; `[3, n_link]`, or 3 elements for all links (Tx), `[3, n_link]` (Rx)

## Outputs:
- **`sos_phase`** — SOS phases in rad (used by [[gbsm_draw]]), in [-pi, pi), row = sinusoid, column = generator; slice
  1 = Rx side, slice 2 = Tx side; `[n_sin, n_gen, 2]`
- **`sos_rotation`** *(optional)* — Random rotation of the spatial frequencies (used by [[gbsm_draw]]); not requested:
  no rotation; `[3, 3]`

## Notes:
- **Bias removal**: [[sos_remove_bias]] sets the sample mean of columns 1 to 9 of the `'lsf'` set over the links (in 2D
  mode all on floor 0) to 0, so the mean LSPs of a drop do not vary from drop to drop; with `'dual'`, columns 5 (ASA)
  and 7 (ESA), the ASD and ESD fields with Tx and Rx exchanged, are not corrected
- **Rotation** (second output requested): the random rotation of the spatial frequencies that [[sos_init]] draws for
  the seed of the set, one for all generators of the set; without it, far-apart links keep a correlation residual of
  rms $1/\sqrt{2\, n_\mathrm{sin}}$ that is the same in every drop
  ([SOS section intro](mex_api.html#sec-sum-of-sinusoids-random-fields)). The bias removal uses the rotated
  frequencies, so pass the same `sos_rotation` to [[gbsm_draw]]
- **Sample correlation**: within one drop, the columns of a set keep a sample cross-correlation of rms about
  $1/\sqrt{2\, n_\mathrm{sin}}$ (0.04 for 256 sinusoids, also with the rotation), so the inter-LSP correlations of one
  drop of 3000 links differ from those of the conf file by about 0.04 rms, single pairs by up to about 0.15; this
  averages out over drops
- **Reproducibility**: the SOS phases and the rotation are a fixed function of `seed`, `set_type` and `i_freq`, equal on
  all platforms within rounding (bias-removed `'lsf'` phases within about 2e-14 rad; they also depend on whether the
  rotation is requested); the sets are independent; each scenario of a site needs its own seed
- **`NumClusters = 1`**: all sets but `'lsf'` and `'cluster'` (5 columns) are empty
- **TR 38.901 clause 7.4.4 literally**: the default preset `Exp256` and no positions (no bias removal)

## See also:
- [[gbsm_draw]] (evaluates the SOS phases at the links)
- [[sos_init]], [[sos_val]] (SOS phases, rotation and evaluation of one generator)
- [[sos_remove_bias]] (the bias removal)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 2 || nrhs > 8)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 2)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const auto scenpar = qd_mex_struct2scenpar(prhs[0], "scenpar");
    const std::string set_type = qd_mex_get_string(prhs[1], "", "set_type");
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 3) ? nullptr : prhs[2], {}, "flags");
    const double i_freq_in = (nrhs < 4) ? 0.0 : qd_mex_get_scalar<double>(prhs[3], "i_freq", 0.0);
    const arma::sword seed = (nrhs < 5) ? -1 : qd_mex_get_seed(prhs[4]);
    const std::string preset = (nrhs < 6) ? std::string("Exp256") : qd_mex_get_string(prhs[5], "Exp256", "preset");
    const arma::mat tx_pos = (nrhs < 7) ? arma::mat() : qd_mex_get_Mat<double>(prhs[6], false, "tx_pos");
    const arma::mat rx_pos = (nrhs < 8) ? arma::mat() : qd_mex_get_Mat<double>(prhs[7], false, "rx_pos");

    // Frequency index: MATLAB 0 = one set for all frequencies, k >= 1 = frequency k (1-based); C++ -1 and k - 1; not
    // used (and not checked) by the other set types
    const bool used = set_type == "clsf" || set_type == "ray";
    if (used && !(i_freq_in >= 0.0 && i_freq_in < 9007199254740992.0 && i_freq_in == std::floor(i_freq_in)))
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Input 'i_freq' must be 0 (one set for all frequencies) or a frequency index >= 1.");
    if (set_type == "clsf" && i_freq_in == 0.0)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Input 'i_freq' must be a frequency index >= 1 for the set type 'clsf'.");
    const arma::sword i_freq = used ? (arma::sword)i_freq_in - 1 : -1;

    arma::cube sos_phase;
    arma::mat sos_rotation;
    CALL_QD(sos_phase = quadriga_lib::gbsm_init(scenpar, set_type, flags, i_freq, seed, preset, tx_pos, rx_pos,
                                                nlhs > 1 ? &sos_rotation : nullptr));
    plhs[0] = qd_mex_copy2matlab(&sos_phase);
    if (nlhs > 1)
        plhs[1] = qd_mex_copy2matlab(&sos_rotation);
}
