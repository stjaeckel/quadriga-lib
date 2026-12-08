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
# GBSM_INIT
SOS phases and rotation of one random set of a BS site and scenario

- The GBSM needs random values that change smoothly with the position, so that nearby links get similar LSPs, clusters
  and rays (spatial consistency, TR 38.901 clause 7.6.3). They come in two steps: this function draws the random phases
  (SOS phases) of the [sum-of-sinusoids (SOS)](mex_api.html#sec-sum-of-sinusoids-random-number-generator) generators of
  one random set, and [[gbsm_draw]] evaluates them at the links
- One call per BS site, scenario and random set; the sets and their columns are listed in [[gbsm_draw]]. Store `phase`
  and `rotation`, or the seed, to evaluate the same fields again along tracks or on maps

## Usage:
```
[ phase, rotation ] = quadriga_lib.gbsm_init( scenpar, set_type, seed, set_id, preset, tx_pos, ...
    rx_pos, flags );
```

## Inputs:
- **`scenpar`** — Scenario parameters; the decorrelation distances, `NumClusters` and `NumSubPaths` are used
- **`set_type`** — `'lsf'`, `'cluster'` or `'ray'`; string
- **`seed`** — Seed of the site and scenario; integer from -1 to 2^63-1; -1 = system random device, new SOS phases on
  each call; default: -1
- **`set_id`** — `0` = shared set, `k >= 1` = set of frequency `k`; ignored for `'lsf'`; default: 0
- **`preset`** — Sum-of-sinusoids preset, see [[sos_preset]]; sets `n_coeff`; default: `'Comb256'`
- **`tx_pos`**, **`rx_pos`** *(optional)* — Bias-removal positions in [m] as in [[gbsm_draw]]; `'lsf'` only, else an
  error
- **`flags`** — Options, a char array or a cell array of char arrays ([usage
  notes](mex_api.html#sec-general-usage-notes)); the first three are used by `'lsf'` only; default (omitted or `[]`):
  `{'debias', 'horizontal'}`; `{}` = none; a given list replaces the default list
  - `'dual'`: with bias removal, Tx and Rx both move; as in [[gbsm_draw]]
  - `'debias'`: remove the sample mean over the positions; needs `rx_pos` with at least 3 columns, else no effect
  - `'horizontal'`: with bias removal, 2D mode; without it, 3D mode; as in [[gbsm_draw]]
  - `'sns'`: shared `'cluster'` set only (`set_id = 0`, else an error): `4·N + 5` more columns for the visibility
    regions of [[ssf_rays]] (TR 38.901 clause 7.6.14.1.3), `13·N + 5` in total; the first `9·N` columns are those of
    the set without the flag

## Outputs:
- **`phase`** — SOS phases in [rad], in [-pi, pi), row = sinusoid, column = generator; slice 1 = Rx side, slice 2 = Tx
  side; `[n_coeff, n_gen, 2]`
- **`rotation`** *(optional)* — Rotation of the frequency set; `[3, 3]`

## Notes:
- **Rotation** (second output requested): the random rotation of the frequency set that [[sos_init]] draws for the seed
  of the set, one for all generators of the set; without it, far-apart links keep a correlation residual of rms
  `1/sqrt(2·n_coeff)` that is the same in every drop (see [[sos_init]]). Not requested: no rotation. The `'lsf'` bias
  removal uses the rotated frequencies, so pass the same `rotation` to [[gbsm_draw]]
- **Sample correlation**: within one drop, the columns of a set keep a sample cross-correlation of rms about
  `1/sqrt(2·n_coeff)` (0.04 for 256 sinusoids, also with `rotation`), so the inter-LSP correlations of one drop of 3000
  links differ from those of the conf file by about 0.04 rms, single pairs by up to about 0.15; this averages out over
  drops
- **Reproducibility**: the SOS phases and the rotation are a fixed function of `seed`, `set_type` and `set_id`, equal on
  all platforms within rounding (bias-removed `'lsf'` phases within about 2e-14 rad; they also depend on whether the
  rotation is requested); the sets are independent; each scenario of a site needs its own seed
- **Bias removal** of `'lsf'` (`'debias'`): [[sos_remove_bias]] sets the sample mean of columns 1 to 9 over the links
  (in 2D mode all on floor 0) to 0, so these means do not vary from drop to drop; in dual mobility columns 5 (ASA) and 7
  (ESA), the ASD and ESD fields with Tx and Rx exchanged, are not corrected
- **`NumClusters = 1`**: all sets but `'lsf'` are empty
- **TR 38.901 clause 7.4.4 literally**: preset `Exp256` without bias removal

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
    const arma::sword seed = (nrhs < 3) ? -1 : qd_mex_get_seed(prhs[2]);
    const double set_id_in = (nrhs < 4) ? 0.0 : qd_mex_get_scalar<double>(prhs[3], "set_id", 0.0);
    const std::string preset = (nrhs < 5) ? std::string("Comb256") : qd_mex_get_string(prhs[4], "Comb256", "preset");
    const arma::mat tx_pos = (nrhs < 6) ? arma::mat() : qd_mex_get_Mat<double>(prhs[5], false, "tx_pos");
    const arma::mat rx_pos = (nrhs < 7) ? arma::mat() : qd_mex_get_Mat<double>(prhs[6], false, "rx_pos");
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 8) ? nullptr : prhs[7], {"debias", "horizontal"}, "flags");

    // Set index: MATLAB 0 = shared set, k >= 1 = frequency k (1-based); C++ -1 and k - 1; ignored for "lsf"
    const bool lsf = set_type == "lsf";
    if (!lsf && !(set_id_in >= 0.0 && set_id_in < 9007199254740992.0 && set_id_in == std::floor(set_id_in)))
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Input 'set_id' must be 0 (shared set) or a frequency index >= 1.");
    const arma::sword set_id = lsf ? -1 : (arma::sword)set_id_in - 1;

    arma::cube phase;
    arma::mat rotation;
    CALL_QD(phase = quadriga_lib::gbsm_init(scenpar, set_type, seed, set_id, preset, tx_pos, rx_pos, flags, nlhs > 1 ? &rotation : nullptr));
    plhs[0] = qd_mex_copy2matlab(&phase);
    if (nlhs > 1)
        plhs[1] = qd_mex_copy2matlab(&rotation);
}
