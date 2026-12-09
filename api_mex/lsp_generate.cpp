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
# LSP_GENERATE
Large-scale parameters of a set of links from normalized random values

- Turns the random values of [[gbsm_draw]] (`'lsf'`) into the large-scale parameters (LSPs) of each link and frequency
  (TR 38.901 clause 7.5 step 4): the delay spread DS (how long the echoes last), the K-factor KF (the power of the
  direct path over that of the rest), the shadow fading SF (slow power changes from obstacles), the spreads of the
  departure and arrival angles in azimuth and elevation ASD, ASA, ESD, ESA (how wide the echoes leave and arrive), and
  the cross-polarization ratio XPR (co- over cross-polarized power)
- Each LSP is log-normal: its logarithm has a mean $\mu$ and a standard deviation $\sigma$ that the scenario sets as
  functions of frequency, distance and BS height ([Large-scale parameters](formats.html#conf-lsp)), and the value of a
  link is $$ \mathrm{DS} = 10^{\mu + \sigma x}, \qquad \mathrm{KF} = 10^{0.1 (\mu + \sigma x)} $$ the first form also
  for the angular spreads, the second also for SF and XPR, with standard normal $x$ from the columns 1 to 8 of `rnd`,
  correlated between the LSPs; `rnd = zeros(n_link, 11)` gives the median LSPs
- It also returns the absolute TOA offset, the ground permittivity and the EoD offset, which [[ssf_clusters]] takes as
  inputs.
- For the links of a layout, [[get_link_lsp]] returns these values as [[generate_rays]] uses them: it calls this
  function with the random values and the SF standard deviation of each link

## Usage:
```
[ lsp, abs_toa, gr_eps, eod_offset_deg, lsp_mu, lsp_sigma ] = ... 
    quadriga_lib.lsp_generate( scenpar, center_freq, tx_pos, rx_pos, rnd, sf_sigma_dB, flags );
```

## Inputs:
- **`scenpar`** — Scenario parameters (from [[conf_file_read]]); the LSP cross-correlation matrix must be positive
  definite
- **`center_freq`** — Carrier frequencies in [Hz], finite and > 0; `[n_freq]`
- **`tx_pos`** — Tx positions in [m]; `[3, 1]`, `[1, 3]` or `[3, n_link]`
- **`rx_pos`** — Rx positions in [m]; `[3, n_link]`
- **`rnd`** — Random values of the `'lsf'` set (from [[gbsm_draw]]), finite; column 9 the absolute TOA offset, column 10
  in [0, 1] when 3 or more outputs are requested; column 11 is not used; `[n_link, 11]`
- **`sf_sigma_dB`** — SF standard deviation in [dB] (from [[path_loss]]), finite and >= 0; replaces the value from
  `scenpar`, also in `lsp_sigma`; `[n_link, n_freq]`; default: the scenario value
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'sqrtm'`: symmetric square root of the LSP cross-correlation matrix (as MATLAB `sqrtm`), which does not depend on
    the order of the LSPs; without it, the Cholesky root in the order of TR 38.901 clause 7.5 step 4 (SF, KF, DS, ASD,
    ASA, ESD, ESA; XPR last)
  - `'noclip'`: do not limit ASD and ASA to 104 deg and ESD and ESA to 52 deg (TR 38.901 clause 7.5 step 4); `lsp_mu`
    and `lsp_sigma` are never limited

## Outputs:
- **`lsp`** — Large-scale parameters (LSPs) of each link and frequency (used by [[ssf_clusters]], [[ssf_rays]]; slices 2
  and 3 also by [[gbsm_channel]] and [[ssf_paths]], for `kf_ratio` and `link_gain_dB`), `[n_link, n_freq, 8]`, with
  the slices:
  - 1: delay spread DS in [s]
  - 2: K-factor KF, linear power ratio
  - 3: shadow fading SF, linear power ratio
  - 4: azimuth spread of departure ASD in [deg]
  - 5: azimuth spread of arrival ASA in [deg]
  - 6: elevation spread of departure ESD in [deg]
  - 7: elevation spread of arrival ESA in [deg]
  - 8: cross-polarization ratio XPR, linear power ratio
- **`abs_toa`** — Absolute TOA offset in [s], 0 if not active (used by [[ssf_clusters]]); `[n_link, 1]`
- **`gr_eps`** — Complex relative permittivity of the ground in the form of TR 38.901 eq. (7.6-40), ε′ − jσ/(2πf ε₀),
  imaginary part <= 0 (used by [[ssf_clusters]], [[ssf_rays]]); ground reflection: [[ssf_models]]; `[n_link, n_freq]`
- **`eod_offset_deg`** — EoD offset in [deg], positive = up (used by [[ssf_clusters]]); `[n_link, n_freq]`
- **`lsp_mu`** — Mean `mu` in the log domain (used by [[ssf_rays]]), slices as `lsp`: $\log_{10}$ of [s] for DS,
  $\log_{10}$ of [deg] for the angular spreads, [dB] for KF, SF and XPR; `[n_link, n_freq, 8]`
- **`lsp_sigma`** — Standard deviation `sigma` in the log domain of `lsp_mu`, >= 0 (used by [[ssf_rays]]);
  `[n_link, n_freq, 8]`

## Notes:
- **Formulas**: the mean and standard deviation of each LSP as functions of frequency, distance and heights, the extra
  terms of DS and ESD, the absolute TOA offset and the EoD offset are given with the scenario keys on the Formats page,
  [Large-scale parameters](formats.html#conf-lsp)
- **Correlation**: $x$ are the columns 1 to 8 of `rnd` multiplied by a root of the LSP cross-correlation matrix of
  `scenpar` (see the flag `'sqrtm'`), the same for all frequencies (TR 38.901 clause 7.6.5)
- **Ground permittivity**: fits of the library for dry, medium and wet ground, interpolated linearly over column 10 of
  `rnd` (0 dry, 0.5 medium, 1 wet), with `center_freq` not limited by `LSP_fc_min`; they are not the materials of TR
  38.901 Table 7.6.8-1
- **Outputs** that are not requested are not computed

## See also:
- [[gbsm_draw]] (the random values `rnd`)
- [[path_loss]] (the SF standard deviation `sf_sigma_dB`)
- [[ssf_clusters]] (the clusters from the LSPs)
- [[ssf_rays]] (takes `lsp`, `lsp_mu` and `lsp_sigma`)
- [[get_link_lsp]] (the LSPs of the links of a layout)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 5 || nrhs > 7)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 6)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const auto scenpar = qd_mex_struct2scenpar(prhs[0], "scenpar");
    const arma::vec center_freq = qd_mex_get_Col<double>(prhs[1], false, "center_freq");
    const arma::mat tx_pos = qd_mex_get_Mat<double>(prhs[2], false, "tx_pos");
    const arma::mat rx_pos = qd_mex_get_Mat<double>(prhs[3], false, "rx_pos");
    const arma::mat rnd = qd_mex_get_Mat<double>(prhs[4], false, "rnd");
    const arma::mat sf_sigma_dB = (nrhs < 6) ? arma::mat() : qd_mex_get_Mat<double>(prhs[5], false, "sf_sigma_dB");
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 7) ? nullptr : prhs[6], {}, "flags");

    // Output allocation: the first output always, the others only when requested (else nullptr to C++)
    const arma::uword n_link = qd_gbsm_n_link(rx_pos), n_freq = center_freq.n_elem;
    arma::cube lsp, lsp_mu, lsp_sigma;
    arma::vec abs_toa;
    arma::mat eod_offset_deg;
    arma::cx_mat gr_eps;

    plhs[0] = qd_mex_init_output(&lsp, n_link, n_freq, 8); // the result is copied into it, also for 0 links
    if (nlhs > 1)
        plhs[1] = qd_mex_init_output(&abs_toa, n_link);
    if (nlhs > 2)
        plhs[2] = qd_mex_init_output(&gr_eps, n_link, n_freq);
    if (nlhs > 3)
        plhs[3] = qd_mex_init_output(&eod_offset_deg, n_link, n_freq);
    if (nlhs > 4)
        plhs[4] = qd_mex_init_output(&lsp_mu, n_link, n_freq, 8);
    if (nlhs > 5)
        plhs[5] = qd_mex_init_output(&lsp_sigma, n_link, n_freq, 8);

    arma::vec *p_abs_toa = (nlhs > 1) ? &abs_toa : nullptr;
    arma::cx_mat *p_gr_eps = (nlhs > 2) ? &gr_eps : nullptr;
    arma::mat *p_eod_offset_deg = (nlhs > 3) ? &eod_offset_deg : nullptr;
    arma::cube *p_lsp_mu = (nlhs > 4) ? &lsp_mu : nullptr;
    arma::cube *p_lsp_sigma = (nlhs > 5) ? &lsp_sigma : nullptr;

    CALL_QD(lsp = quadriga_lib::lsp_generate(scenpar, center_freq, tx_pos, rx_pos, rnd, sf_sigma_dB, flags, p_abs_toa, p_gr_eps,
                                             p_eod_offset_deg, p_lsp_mu, p_lsp_sigma));
}
