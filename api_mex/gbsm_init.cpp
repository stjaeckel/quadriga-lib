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

- Draws the SOS phases of one random set: the random phases of the sinusoids of its `n_gen`
  [sum-of-sinusoids (SOS)](mex_api.html#sec-sum-of-sinusoids-random-number-generator) generators (`n_gen` and the
  columns in the set table of [[gbsm_draw]]), as [[sos_init]]; [[gbsm_draw]] evaluates them at the links. Store
  `phase` and `rotation`, or the seed, to evaluate the same fields again along tracks or on maps
- `rotation` (second output requested): the random rotation of the frequency set that [[sos_init]] draws for the
  seed of the set, one for all generators of the set; without it, far-apart links keep a correlation residual of rms
  `1/sqrt(2·n_coeff)` that is the same in every drop (see [[sos_init]]). Not requested: no rotation. The `'lsf'`
  bias removal uses the rotated frequencies, so pass the same `rotation` to [[gbsm_draw]]
- Within one drop, the columns of a set keep a sample cross-correlation of rms about `1/sqrt(2·n_coeff)` (0.04 for 256
  sinusoids, also with `rotation`), so the inter-LSP correlations of one drop of 3000 links differ from those of the
  conf file by about 0.04 rms, single pairs by up to about 0.15; this averages out over drops
- The SOS phases and the rotation are a fixed function of `seed`, `set_type` and `set_id`, equal on all platforms
  within rounding (bias-removed `'lsf'` phases within about 2e-14 rad; they also depend on whether the rotation is
  requested); the sets are independent; each scenario of a site needs its own seed
- `'lsf'` bias removal (`remove_bias`): [[sos_remove_bias]] sets the sample mean of columns 1 to 9 over the links
  (in 2D mode all on floor 0) to 0, so these means do not vary from drop to drop; in dual mobility columns 5 (ASA)
  and 7 (ESA), the ASD and ESD fields with Tx and Rx exchanged, are not corrected
- `NumClusters = 1`: all sets but `'lsf'` are empty
- TR 38.901 clause 7.4.4 literally: preset `Exp256` without bias removal

## Usage:
```
[ phase, rotation ] = quadriga_lib.gbsm_init( scenpar, set_type, seed, set_id, preset, tx_pos, ...
    rx_pos, dual_mobility, remove_bias, horizontal );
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
- **`dual_mobility`** — `'lsf'` with bias removal: Tx and Rx both move; as in [[gbsm_draw]]; default: false
- **`remove_bias`** — `'lsf'` only: remove the sample mean over the positions; needs `rx_pos` with at least 3 columns,
  else no effect; default: true
- **`horizontal`** — `'lsf'` with bias removal: `true` 2D, `false` 3D mode; as in [[gbsm_draw]]; default: true

## Outputs:
- **`phase`** — SOS phases in [rad], in [-pi, pi), row = sinusoid, column = generator; slice 1 = Rx side, slice 2 = Tx
  side; `[n_coeff, n_gen, 2]`
- **`rotation`** *(optional)* — Rotation of the frequency set; `[3, 3]`

## See also:
- [[gbsm_draw]] (evaluates the SOS phases at the links)
- [[sos_init]], [[sos_val]] (SOS phases, rotation and evaluation of one generator)
- [[sos_remove_bias]] (the bias removal)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 2 || nrhs > 10)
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
    const bool dual_mobility = (nrhs < 8) ? false : qd_mex_get_scalar<bool>(prhs[7], "dual_mobility", false);
    const bool remove_bias = (nrhs < 9) ? true : qd_mex_get_scalar<bool>(prhs[8], "remove_bias", true);
    const bool horizontal = (nrhs < 10) ? true : qd_mex_get_scalar<bool>(prhs[9], "horizontal", true);

    // Set index: MATLAB 0 = shared set, k >= 1 = frequency k (1-based); C++ -1 and k - 1; ignored for "lsf"
    const bool lsf = set_type == "lsf";
    if (!lsf && !(set_id_in >= 0.0 && set_id_in < 9007199254740992.0 && set_id_in == std::floor(set_id_in)))
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Input 'set_id' must be 0 (shared set) or a frequency index >= 1.");
    const arma::sword set_id = lsf ? -1 : (arma::sword)set_id_in - 1;

    arma::cube phase;
    arma::mat rotation;
    CALL_QD(phase = quadriga_lib::gbsm_init(scenpar, set_type, seed, set_id, preset, tx_pos, rx_pos, dual_mobility,
                                            remove_bias, horizontal, nlhs > 1 ? &rotation : nullptr));
    plhs[0] = qd_mex_copy2matlab(&phase);
    if (nlhs > 1)
        plhs[1] = qd_mex_copy2matlab(&rotation);
}
