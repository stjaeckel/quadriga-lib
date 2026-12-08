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
LOS probability of a set of links, TR 38.901 Table 7.4.2-1 and other named models

- The probability that a link has line of sight (LOS) between BS and UT, from its 2D distance and the BS and UT heights,
  by the model of TR 38.901 Table 7.4.2-1, TR 38.811 (satellites) or another model named by `model`
- Draw the LOS state of each link against it with spatially correlated random values at the decorrelation distance
  `LOS_state_lambda` (section overview, workflow step 2); the draw is the caller's
- When `rnd_g` and `center_freq` are given, also the soft LOS state of TR 38.901 eq. (7.6-18), a value in [0, 1] that
  blends the LOS and NLOS channels of a link near the LOS boundary

## Usage:
```
[ p_los, los_soft ] = quadriga_lib.los_probability( model, d2d_out, h_bs, h_ut, ...
    d_clutter, r_clutter, h_clutter, rnd_g, center_freq );
```

## Inputs:
- **`model`** — Model name: `RMa`, `UMi`, `UMa`, `InH_Mixed`, `InH_Open`, `InF_SL`, `InF_DL`, `InF_SH`, `InF_DH`,
  `InF_HH`, `SMa`, `38.811_DenseUrban`, `38.811_Urban`, `38.811_Suburban`, `38.811_Rural`, `QuaDRiGa_Industrial`, `LOS`,
  `NLOS`
- **`d2d_out`** — 2D outdoor distance in [m], finite and >= 0: `d2D - d2d_in` for O2I UTs, clamped at 0 by the caller;
  the 2D distance in indoor scenarios; `[n_link]`
- **`h_bs`** — BS height in [m], finite; `[n_link]` or `[1]` for all links
- **`h_ut`** — UT height in [m], finite; `[n_link]` or `[1]` for all links
- **`d_clutter`** — Clutter size in [m] of the InF and SMa models, scalar; NaN, empty or <= 0: TR default (InF-SL and
  InF-SH 10 m, InF-DL and InF-DH 2 m, SMa 30 m); default: NaN
- **`r_clutter`** — Clutter density of the InF models (default 0.2 for SL and SH, 0.6 for DL and DH), vegetation
  density of SMa (default 0; 0.1 sparse, 0.2 dense); in [0, 1), scalar; NaN or empty = default; default: NaN
- **`h_clutter`** — Clutter height in [m] of InF-SH (default 2 m) and InF-DH (6 m), >= 0, scalar; NaN or empty =
  default. The other models ignore the clutter arguments, which are validated for every model; default: NaN
- **`rnd_g`** *(optional)* — Normal(0,1) value per link, G of eq. (7.6-18); required for `los_soft`; `[n_link]`
- **`center_freq`** *(optional)* — Carrier frequencies in [Hz], finite and > 0; required for `los_soft`; `[n_freq]`

## Outputs:
- **`p_los`** — LOS probability in [0, 1]; `[n_link, 1]`
- **`los_soft`** — Soft LOS state in [0, 1]; `> 0.5` exactly when `rnd_g > -F(p_los)` of eq. (7.6-18), which has the
  probability `p_los`; `[n_link, n_freq]`; `[]` if `rnd_g` or `center_freq` is omitted or empty; `zeros(0, n_freq)`
  for no link and `center_freq` given

## Notes:
- **TR 38.901 models**: v19.5.0 Table 7.4.2-1 (`InH_Mixed`, `InH_Open`: mixed and open office). Where the table leaves
  cases open: all results are limited to [0, 1]; UMa uses `C' = 1` for `hUT > 23` m; InF-SH and InF-DH give 1 for
  `hUT >= h_clutter` and the rule of InF-SL and InF-DL for `hBS <= hUT`; SMa gives 1 for `hBS <= hUT` and uses
  `max(h_x - hUT, 0)` in all three terms (the TR only in the residential term; equal for `hUT < 15` m)
- **`38.811_*`**: TR 38.811 Table 6.6.1-1 over the elevation `atan2(hBS, d2d_out)`, linearly interpolated; `Suburban`
  and `Rural` share one table
- **Other models**: `QuaDRiGa_Industrial`: `min(1, exp(-(d2d_out + 20)/80)·exp(min(hBS, 8)/5 - 1))`; `LOS`: 1; `NLOS`: 0
- **InF correlation distance**: the `LOS_state_lambda` of the InF conf files is `d_clutter/2` of the TR defaults; with
  another `d_clutter` draw the LOS state at a matching decorrelation distance

## See also:
- [[o2i_loss]] (indoor distance for `d2d_out`)
- [[sos_rand]], [[sos_randn]] (spatially consistent LOS-state draw and `rnd_g`)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 4 || nrhs > 9)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 2)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const std::string model = qd_mex_get_string(prhs[0], "", "model");
    const arma::vec d2d_out = qd_mex_get_Col<double>(prhs[1], false, "d2d_out");
    const arma::vec h_bs = qd_mex_get_Col<double>(prhs[2], false, "h_bs");
    const arma::vec h_ut = qd_mex_get_Col<double>(prhs[3], false, "h_ut");
    auto clutter = [&](int k, const std::string &name) // omitted or [] = NaN (TR default), else a scalar
    { return (nrhs <= k) ? NAN : qd_mex_get_scalar<double>(prhs[k], name, NAN); };
    const double d_clutter = clutter(4, "d_clutter"), r_clutter = clutter(5, "r_clutter");
    const double h_clutter = clutter(6, "h_clutter");
    const arma::vec rnd_g = (nrhs < 8) ? arma::vec() : qd_mex_get_Col<double>(prhs[7], false, "rnd_g");
    const arma::vec center_freq = (nrhs < 9) ? arma::vec() : qd_mex_get_Col<double>(prhs[8], false, "center_freq");

    // Output allocation; the soft LOS state needs both 'rnd_g' and 'center_freq', else it is returned as []
    const bool soft = nlhs > 1 && !rnd_g.empty() && !center_freq.empty();
    arma::vec p_los;
    arma::mat los_soft;
    if (soft)
        plhs[1] = qd_mex_init_output(&los_soft, d2d_out.n_elem, center_freq.n_elem);
    else if (nlhs > 1) // [], or [0, n_freq] for no link: an empty 'rnd_g' is then a valid input
        plhs[1] = mxCreateDoubleMatrix(0, d2d_out.is_empty() ? center_freq.n_elem : 0, mxREAL);

    arma::mat *p_los_soft = soft ? &los_soft : nullptr;

    CALL_QD(p_los = quadriga_lib::los_probability(model, d2d_out, h_bs, h_ut, d_clutter, r_clutter, h_clutter,
                                                  rnd_g, center_freq, p_los_soft));
    plhs[0] = qd_mex_copy2matlab(&p_los);
}
