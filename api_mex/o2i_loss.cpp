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
# O2I_LOSS
O2I building or car penetration loss of a set of UTs

- A UT inside a building or a car receives the signal through walls, windows or the car body, which costs power. This
  function draws for each UT one of the given penetration-loss models (TR 38.901 clause 7.4.3) and evaluates its loss at
  each carrier frequency, and the indoor distance of the UT from the wall
- Add `loss_dB` to the path loss of the UT (link gain in [[lsf_models]]); pass the 2D outdoor distance `d2d_out`,
  $d_\mathrm{2D,out} = \max(d_\mathrm{2D} - d_\mathrm{2D,in}, 0)$ with $d_\mathrm{2D,in}$ = `d2d_in`, to
  [[los_probability]]
- Draw `rnd` with [[sos_rand]] and [[sos_randn]], so that nearby UTs get similar losses (Notes)

## Usage:
```
[ loss_dB, d2d_in, model_ind ] = quadriga_lib.o2i_loss( center_freq, rnd, models, weights, d2d_in_max );
```

## Inputs:
- **`center_freq`** — Carrier frequencies in [Hz], finite and > 0; `[n_freq]`
- **`rnd`** — Random values per UT: columns 1 to 3 Uniform(0,1) from [[sos_rand]] (model choice, two indoor distances),
  column 4 Normal(0,1) from [[sos_randn]] (deviation `sigma_P`, car loss), spatially correlated (Notes); finite;
  `[n_ut, 4]`, `n_ut = 0` allowed
- **`models`** — Models to mix, of TR 38.901 v19.5.0; cell array of strings or one string; `n_model` entries:
  - `low`: low-loss building (standard glass and concrete), Table 7.4.3-2 with the materials of Table 7.4.3-1
  - `high`: high-loss building (IRR glass and concrete), Table 7.4.3-2
  - `low_A`: low-loss A model (standard glass and plywood), Table 7.4.3-2, for SMa
  - `36.873`: the building model of TR 36.873, kept in Table 7.4.3-3 for UMa and UMi single-frequency simulations below
    6 GHz; the TR draws its indoor distance per link, not per UT: pass one row of `rnd` per link to follow it
  - `car`: car penetration loss, clause 7.4.3.2
  - `car_metal`: car with metallized windows, clause 7.4.3.2
- **`weights`** — Share of the UTs per model, the probability that a UT gets it; a choice of the user (TR 38.901 clause
  7.4.3.1), e.g. `[0.5, 0.5]` for `low` and `high` as in the TR calibration of UMa and UMi; finite and >= 0, sum 1
  within 1e-6; `[n_model]`
- **`d2d_in_max`** — Maximum indoor 2D distance in [m], finite and >= 0 (`scenpar.O2I_d2D_in_max` of the O2I conf files;
  TR: 25 m for UMa, UMi and SMa commercial buildings, 10 m for RMa and SMa residential buildings); default: 25

## Outputs:
- **`loss_dB`** — Penetration loss in [dB] (used by [[gbsm_channel]] and [[ssf_paths]] in `link_gain_dB`);
  `[n_ut, n_freq]`
- **`d2d_in`** — Indoor 2D distance in [m], 0 for the car models (used by [[path_loss]] and, through `d2d_out`, by
  [[los_probability]]); `[n_ut, 1]`
- **`model_ind`** — Chosen model per UT, 1-based index into `models`; uint64; `[n_ut, 1]`

## Notes:
- **Model choice**: UT `u` gets the first model `j` with `rnd(u, 1)` below the sum of the weights up to `j`, else the
  last model with a weight > 0; a model with weight 0 is never chosen
- **Indoor distance**: the minimum of columns 2 and 3 of `rnd` times `d2d_in_max` (`low`, `high`, `low_A`, clause
  7.4.3.1), column 2 times `d2d_in_max` (`36.873`), 0 for the car models
- **Spatial consistency**: draw the columns of `rnd` at the correlation distances of TR 38.901 clause 7.6.3.3: 50 m for
  column 1, 25 m for columns 2 and 3, 10 m for column 4
- **TR applicability** (Table 7.4.3-2): RMa `low` only, InF `high` only, UMa and UMi `low` and `high`, SMa `low`, `high`
  and `low_A`. SMa has 90 % residential and 10 % commercial buildings (Table 7.2-5) with different maximum indoor
  distances: call `o2i_loss` once per building type

## See also:
- [[los_probability]] (takes the 2D outdoor distance `d2d_out`)
- [[path_loss]] (basic path loss, outdoor distance from `d2d_in`)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 4 || nrhs > 5)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 3)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const arma::vec center_freq = qd_mex_get_Col<double>(prhs[0], false, "center_freq");
    const arma::mat rnd = qd_mex_get_Mat<double>(prhs[1], false, "rnd");
    const std::vector<std::string> models = qd_mex_get_strings(prhs[2], "models");
    const arma::vec weights = qd_mex_get_Col<double>(prhs[3], false, "weights");
    const double d2d_in_max = (nrhs < 5) ? 25.0 : qd_mex_get_scalar<double>(prhs[4], "d2d_in_max", 25.0);

    arma::mat loss_dB;
    arma::vec d2d_in;
    arma::uvec model_ind;
    if (nlhs > 1)
        plhs[1] = qd_mex_init_output(&d2d_in, rnd.n_rows);
    if (nlhs > 2)
        plhs[2] = qd_mex_init_output(&model_ind, rnd.n_rows);

    arma::vec *p_d2d_in = (nlhs > 1) ? &d2d_in : nullptr;
    arma::uvec *p_model_ind = (nlhs > 2) ? &model_ind : nullptr;

    CALL_QD(loss_dB = quadriga_lib::o2i_loss(center_freq, rnd, models, weights, d2d_in_max, p_d2d_in, p_model_ind));
    plhs[0] = qd_mex_copy2matlab(&loss_dB);

    // Model index: 0-based (C++) -> 1-based (MATLAB)
    if (nlhs > 2)
        model_ind += 1;
}
