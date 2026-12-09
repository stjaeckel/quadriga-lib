// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex.hpp"

/*!SECTION
Geometry-based stochastic model
SECTION!*/

/*!MD
# LOS_PROBABILITY
Probability that a link has line of sight between BS and UT

- Computes the probability that each link has line of sight (LOS) between BS and UT from the BS and UT heights and the
  2D distance, by the model named in `model`
- The function does not draw the LOS state; [[lsf_models]] describes the spatially consistent draw with the
  decorrelation distance `LOS_state_lambda`
- With `rnd_g` and `center_freq`, it also gives the soft LOS state of TR 38.901 eq. (7.6-18), a value in [0, 1] that
  blends the LOS and NLOS channels of a link near the LOS boundary

## Usage:
```
[ p_los, soft_los ] = quadriga_lib.los_probability( model, h_bs, h_ut, d2d_out, ...
    clutter, rnd_g, center_freq );
```

## Inputs:
- **`model`** — Model name, by family:
  - TR 38.901 Table 7.4.2-1: `UMa`, `UMi`, `RMa`, `SMa`, `InH_Open`, `InH_Mixed`, `InF_SL`, `InF_DL`, `InF_SH`,
    `InF_DH`, `InF_HH`
  - TR 38.811 Table 6.6.1-1 (satellites): `38.811_DenseUrban`, `38.811_Urban`, `38.811_Suburban`, `38.811_Rural`
  - Other: `QuaDRiGa_Industrial`, `LOS` (always 1), `NLOS` (always 0)
- **`h_bs`** — BS height in [m], finite; `[n_link]` or scalar for all links
- **`h_ut`** — UT height in [m], finite; `[n_link]` or scalar for all links
- **`d2d_out`** — 2D outdoor distance in [m], finite and >= 0:
  $d_\mathrm{2D,out} = \max(d_\mathrm{2D} - d_\mathrm{2D,in}, 0)$ for O2I UTs, with the indoor distance
  $d_\mathrm{2D,in}$ = `d2d_in` (from [[o2i_loss]]); the 2D distance in indoor scenarios; its length is the number of
  links `n_link`; `[n_link]`
- **`clutter`** — Clutter parameters of the InF and SMa models, up to three values `[d_clutter, r_clutter, h_clutter]`;
  a missing value, an empty input or NaN selects the TR default; the other models ignore them, but they are checked for
  every model; default: `[]`
  - `d_clutter`: clutter size in [m], finite; values <= 0 also select the default (InF-SL and InF-SH 10 m, InF-DL and
    InF-DH 2 m, SMa 30 m)
  - `r_clutter`: clutter density of InF (default 0.2 for SL and SH, 0.6 for DL and DH) or vegetation density of SMa
    (default 0; 0.1 sparse, 0.2 dense); in [0, 1)
  - `h_clutter`: clutter height in [m] of InF-SH (default 2 m) and InF-DH (default 6 m); >= 0
- **`rnd_g`** — Normal(0,1) value per link, the random value of eq. (7.6-18); required for `soft_los`; `[n_link]`;
  default: `[]`
- **`center_freq`** — Carrier frequencies in [Hz], finite and > 0; required for `soft_los`; `[n_freq]`; default: `[]`

## Outputs:
- **`p_los`** — LOS probability in [0, 1]; `[n_link, 1]`
- **`soft_los`** — Soft LOS state in [0, 1]; `> 0.5` exactly when `rnd_g` > -F of eq. (7.6-18), with
  $F = \Phi^{-1}(p_\mathrm{los})$, the inverse standard-normal CDF; the event `rnd_g` > -F has the probability `p_los`;
  `[n_link, n_freq]`; `[]` if `rnd_g` or `center_freq` is omitted or empty; `zeros(0, n_freq)` for no link and
  `center_freq` given

## Notes:
- **TR 38.901 models**:
  - v19.5.0 Table 7.4.2-1; `InH_Open` and `InH_Mixed` are the open and mixed office
  - All results are limited to [0, 1]
  - UMa uses `C' = 1` for `hUT > 23` m, which the table leaves open
  - SMa gives 1 for `hBS <= hUT` (open in the table) and uses `max(h_x - hUT, 0)` in all three terms (the TR only in
    the residential term; equal for `hUT < 15` m)
  - InF-SH and InF-DH give 1 for `hUT >= h_clutter` and use the rule of InF-SL and InF-DL for `hBS <= hUT` (both open
    in the table)
  - Decorrelation distance of InF: the `LOS_state_lambda` of the InF conf files is `d_clutter/2` of the TR defaults;
    with another `d_clutter`, draw the LOS state at a matching decorrelation distance
- **TR 38.811 models**: Table 6.6.1-1 over the elevation `atan2(hBS, d2d_out)`, linearly interpolated; `Suburban` and
  `Rural` share one table
- **Other models**: `QuaDRiGa_Industrial` gives `min(1, exp(-(d2d_out + 20)/80)·exp(min(hBS, 8)/5 - 1))`

## See also:
- [[o2i_loss]] (indoor distance for `d2d_out`)
- [[sos_rand]], [[sos_randn]] (spatially consistent LOS-state draw and `rnd_g`)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 4 || nrhs > 7)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 2)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const std::string model = qd_mex_get_string(prhs[0], "", "model");
    const arma::vec h_bs = qd_mex_get_Col<double>(prhs[1], false, "h_bs");
    const arma::vec h_ut = qd_mex_get_Col<double>(prhs[2], false, "h_ut");
    const arma::vec d2d_out = qd_mex_get_Col<double>(prhs[3], false, "d2d_out");
    const arma::vec clutter = (nrhs < 5) ? arma::vec() : qd_mex_get_Col<double>(prhs[4], false, "clutter");
    const arma::vec rnd_g = (nrhs < 6) ? arma::vec() : qd_mex_get_Col<double>(prhs[5], false, "rnd_g");
    const arma::vec center_freq = (nrhs < 7) ? arma::vec() : qd_mex_get_Col<double>(prhs[6], false, "center_freq");

    // Output allocation; the soft LOS state needs both 'rnd_g' and 'center_freq', else it is returned as []
    const bool soft = nlhs > 1 && !rnd_g.empty() && !center_freq.empty();
    arma::vec p_los;
    arma::mat soft_los;
    if (soft)
        plhs[1] = qd_mex_init_output(&soft_los, d2d_out.n_elem, center_freq.n_elem);
    else if (nlhs > 1) // [], or [0, n_freq] for no link: an empty 'rnd_g' is then a valid input
        plhs[1] = mxCreateDoubleMatrix(0, d2d_out.is_empty() ? center_freq.n_elem : 0, mxREAL);

    arma::mat *p_soft_los = soft ? &soft_los : nullptr;

    CALL_QD(p_los = quadriga_lib::los_probability(model, h_bs, h_ut, d2d_out, clutter, rnd_g, center_freq, p_soft_los));
    plhs[0] = qd_mex_copy2matlab(&p_los);
}
