// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex_types.hpp"
#include "qd_helpers_gbsm.hpp"

/*!SECTION
Geometry-based stochastic model
SECTION!*/

/*!MD
# PATH_LOSS
Path loss and shadow-fading standard deviation of a set of links

- The path loss is the mean power lost between BS and UT over distance, without the slow random variation of the shadow
  fading. This function evaluates the [path-loss model](formats.html#conf-path-loss) of a conf file (from
  [[conf_file_read]]) for every link and carrier frequency, and the standard deviation of the shadow fading, which
  [[lsp_generate]] takes
- The O2I penetration loss is not included (see [[o2i_loss]]). The models are evaluated as written for any positive
  frequency, also outside their validity range

## Usage:
```
[ pl_dB, sf_sigma_dB ] = quadriga_lib.path_loss( plpar, scenpar, center_freq, tx_pos, rx_pos, ...
    d2d_in, rnd_he );
```

## Inputs:
- **`plpar`** — Path-loss parameters (from [[conf_file_read]]); struct: the field `model` (string) and one
  numeric field per parameter, named without "PL_"; fields not read are ignored; `[]`: no model (loss 0)
- **`scenpar`** — Scenario parameters (from [[conf_file_read]]); used: the SF std terms and `LSP_fc_min`
- **`center_freq`** — Carrier frequencies in [Hz], finite and > 0; `[n_freq]`
- **`tx_pos`** — Tx positions in [m]; `[3, 1]`, `[1, 3]` or `[3, n_link]`
- **`rx_pos`** — Rx positions in [m]; `[3, n_link]`
- **`d2d_in`** — Indoor 2D distance in [m] of the UT of each link (from [[o2i_loss]]), only for the outdoor part of the
  distances (leave it empty for TR 38.901, which uses the geometric distance); finite and >= 0; 0 = outdoor link;
  `[n_link]`; default: the geometric distance
- **`rnd_he`** — Uniform(0,1) value per link for the random environment height, column 11 of the `'lsf'` set
  (from [[gbsm_draw]]);
  `[n_link]`; default: fixed `hE`

## Outputs:
- **`pl_dB`** — Path loss in [dB] (used by [[gbsm_channel]] and [[ssf_paths]] in `link_gain_dB`); `[n_link, n_freq]`
- **`sf_sigma_dB`** — Shadow-fading standard deviation in [dB] (used by [[lsp_generate]]); `[n_link, n_freq]`

## Example:
```
% Path loss of the UMa NLOS scenario at 3.5 GHz for a UT 200 m from the BS
[ scenpar, plpar ] = quadriga_lib.conf_file_read( 'UMa_NLOS' );
pl_dB = quadriga_lib.path_loss( plpar, scenpar, 3.5e9, [0; 0; 25], [200; 0; 1.5] );
```

## Notes:
- **SF standard deviation** where the model gives none (an `SF` or `sig` field not set, or a model without one): the SF
  std of [[lsp_generate]] at the geometric distance, so that passing `sf_sigma_dB` to [[lsp_generate]] is neutral
- **Random environment height**: `rnd_he` gives the environment height hE of a model with `hE_rand != 0`, which makes it
  spatially consistent at the decorrelation distance `SF_lambda` (the TR draws it independently per link). Along a
  track, the loss beyond the breakpoint would step where hE changes, so hold `rnd_he` at its value at the segment start
  ([[lsf_models]])
- **Distances**: the geometric distances of TR 38.901 eq. (7.4-1). With `d2d_in` (not in TR 38.901), links with
  `d2d_in > 0` use the outdoor part of the distances instead, at least 10 m
- **Model fields**: a required field that is missing is an error, naming `A1` for "A1 or A" and `E1` for "E1 or E";
  every field that the model reads must have one finite value; the breakpoint factors `E`, `E1`, `E2` and `G2n`
  must be > 0

## See also:
- [[lsp_generate]] (takes `sf_sigma_dB`)
- [[o2i_loss]] (penetration loss and indoor distance)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 5 || nrhs > 7)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 2)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    // Read inputs; the field 'model' of 'plpar' is the model
    std::string pl_model;
    std::vector<std::string> pl_order;
    const auto plpar = qd_mex_struct2plpar(prhs[0], pl_model, pl_order, "plpar");
    const auto scenpar = qd_mex_struct2scenpar(prhs[1], "scenpar");
    const arma::vec center_freq = qd_mex_get_Col<double>(prhs[2], false, "center_freq");
    const arma::mat tx_pos = qd_mex_get_Mat<double>(prhs[3], false, "tx_pos");
    const arma::mat rx_pos = qd_mex_get_Mat<double>(prhs[4], false, "rx_pos");
    const arma::vec d2d_in = (nrhs < 6) ? arma::vec() : qd_mex_get_Col<double>(prhs[5], false, "d2d_in");
    const arma::vec rnd_he = (nrhs < 7) ? arma::vec() : qd_mex_get_Col<double>(prhs[6], false, "rnd_he");

    // Output allocation of the optional output
    arma::mat pl_dB, sf_sigma_dB;
    if (nlhs > 1)
        plhs[1] = qd_mex_init_output(&sf_sigma_dB, qd_gbsm_n_link(rx_pos), center_freq.n_elem);

    arma::mat *p_sf_sigma = (nlhs > 1) ? &sf_sigma_dB : nullptr;

    CALL_QD(pl_dB = quadriga_lib::path_loss(pl_model, plpar, scenpar, center_freq, tx_pos, rx_pos, p_sf_sigma, d2d_in, rnd_he));
    plhs[0] = qd_mex_copy2matlab(&pl_dB);
}
