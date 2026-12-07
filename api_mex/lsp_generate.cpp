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
  functions of frequency, distance and BS height (Notes), and the value of a link is
  $$ \mathrm{DS} = 10^{\mu + \sigma x}, \qquad \mathrm{KF} = 10^{0.1 (\mu + \sigma x)} $$
  the first form also for the angular spreads, the second also for SF and XPR, with standard normal $x$ from the columns
  1 to 8 of `rnd`, correlated between the LSPs; `rnd = zeros(n_link, 11)` gives the median LSPs
- Also the absolute TOA offset, the ground permittivity and the EoD offset that [[ssf_clusters]] takes
- For the links of a layout, [[get_link_lsp]] returns these values as [[generate_rays]] uses them: it calls this
  function with the random values and the SF standard deviation of each link

## Usage:
```
[ lsp, abs_toa, gr_eps, eod_offset_deg, lsp_mu, lsp_sigma ] = ... 
    quadriga_lib.lsp_generate( scenpar, center_freq, tx_pos, rx_pos, rnd, sf_sigma_dB, flags );
```

## Inputs:
- **`scenpar`** — Scenario parameters; the LSP cross-correlation matrix must be positive definite
- **`center_freq`** — Carrier frequencies in [Hz], finite and > 0; `[n_freq]`
- **`tx_pos`** — Tx positions in [m]; `[3, 1]` or `[3, n_link]`
- **`rx_pos`** — Rx positions in [m]; `[3, n_link]`
- **`rnd`** — Random values from [[gbsm_draw]] (`'lsf'`), finite; column 10 in [0, 1] when 3 or more
  outputs are requested; column 11 is not used; `[n_link, 11]`
- **`sf_sigma_dB`** — SF standard deviation in [dB] (e.g. from [[path_loss]]), finite and >= 0;
  replaces the value from `scenpar`, also in `lsp_sigma`; `[n_link, n_freq]`; default: the scenario
  value
- **`flags`** — Options, a char array or a cell array of char arrays ([Glossary](cpp_api.html#glossary), "Flags");
  default (omitted or `[]`): `{'cholesky', 'clip_spreads'}`; `{}` = none; a given list replaces the default list
  - `'cholesky'`: Cholesky root in the order of TR 38.901 clause 7.5 step 4 (SF, KF, DS, ASD, ASA, ESD, ESA; XPR
    last); without it, the symmetric square root (legacy QuaDRiGa)
  - `'clip_spreads'`: limit ASD and ASA to 104 deg, ESD and ESA to 52 deg (TR 38.901 clause 7.5 step 4); `lsp_mu`
    and `lsp_sigma` are not affected

## Outputs:
- **`lsp`** — Large-scale parameters (LSPs) of each link and frequency, `[n_link, n_freq, 8]`, with the slices:
  - 1: delay spread DS in [s]
  - 2: K-factor KF, linear power ratio
  - 3: shadow fading SF, linear power ratio
  - 4: azimuth spread of departure ASD in [deg]
  - 5: azimuth spread of arrival ASA in [deg]
  - 6: elevation spread of departure ESD in [deg]
  - 7: elevation spread of arrival ESA in [deg]
  - 8: cross-polarization ratio XPR, linear power ratio
- **`abs_toa`** — Absolute TOA offset in [s], 0 if not active; `[n_link, 1]`
- **`gr_eps`** — Complex relative permittivity of the ground, imaginary part >= 0; the complex value of TR 38.901
  eq. (7.6-40) is `conj(gr_eps)`; `[n_link, n_freq]`
- **`eod_offset_deg`** — EoD offset in [deg], positive = up; `[n_link, n_freq]`
- **`lsp_mu`** — Mean `mu` in the log domain, slices as `lsp`: lg of [s] for DS, lg of [deg] for the angular
  spreads, [dB] for KF, SF and XPR; required by [[ssf_rays]]; `[n_link, n_freq, 8]`
- **`lsp_sigma`** — Standard deviation `sigma` in the log domain of `lsp_mu`, >= 0; required by [[ssf_rays]];
  `[n_link, n_freq, 8]`

## Notes:
- **Mean and standard deviation**: per LSP with the key prefix $P$ (`DS`, `KF`, `SF`, `AS_D`, `AS_A`, `ES_D`, `ES_A`,
  `XPR`; `AS_D` is ASD, and so on), in lg for DS and the angular spreads and in dB for KF, SF and XPR:
  $$ \mu = P_\mu + P_\gamma \lg(P_\omega + f) + P_\epsilon \lg d + P_\zeta \lg h + P_\alpha \lg \theta $$
  $$ \sigma = \max\left(0, \max\left(0, P_\sigma + P_\delta \lg(P_\omega + f)\right) + P_\kappa \lg d + P_\tau \lg h + P_\beta \lg \theta\right) $$
  - $P_\gamma$ is the field `<P>_gamma`, e.g. `DS_gamma`, and so on; SF has the mean 0
  - $f$ = `center_freq` in GHz, at least `LSP_fc_min`; $d$ = 2D distance and $h$ = BS height in m, both at least
    1e-4; $\theta = \mathrm{atan}(h/d)$ in rad
  - The coefficients must be finite; a frequency term ($P_\gamma$ or $P_\delta$ not 0) requires $P_\omega + f > 0$
- **Extra terms of single LSPs**:
  - DS adds `lg(DS_VS_a·DS_VS + DS_VS_b)` if `DS_VS` > 0 (V/S of the InF hall, TR 38.901 Table 7.5-6 Part-3)
  - ESD adds `ES_D_mu_A·d/1000 + ES_D_mu_B·hUT + ES_D_mu_C·abs(hUT - h) + ES_D_mu_D·max(hUT - h, 0)` and its $\mu$ is at
    least `ES_D_mu_min` (TR 38.901 Tables 7.5-7 to 7.5-12)
- **Correlation**: $x$ are the columns 1 to 8 of `rnd` multiplied by a root of the LSP cross-correlation matrix of
  `scenpar` (see the flag `'cholesky'`), the same for all frequencies (TR 38.901 clause 7.6.5)
- **Absolute TOA offset** (TR 38.901 clause 7.6.9): active if `absTOA_mu` > -30, $10^{\mu + \sigma x}$ with `absTOA_mu`,
  `absTOA_sigma` and column 9 of `rnd`, at most the time of `2·absTOA_Lmax` at the speed of light if `absTOA_Lmax` > 0
- **Hall and office size**: the InF and InH NLOS files set `absTOA_Lmax`, and the InF files `DS_VS`, for the hall or
  office of their calibration scenario; for another hall or office set these fields in `scenpar`
- **Ground permittivity**: QuaDRiGa's fits for dry, medium and wet ground, interpolated linearly over column 10 of
  `rnd` (0 dry, 0.5 medium, 1 wet), with `center_freq` not limited by `LSP_fc_min`; they are not the materials of
  TR 38.901 Table 7.6.8-1
- **EoD offset**: the negative of the ZOD offset of TR 38.901 Tables 7.5-7 to 7.5-12, in deg, with the fields
  `EoD_offset_<k>` as $k$ (e.g. `EoD_offset_a_gamma` as $a_\gamma$) and $h_\mathrm{UT}$ the UT height:
  $$ e + e_\gamma \lg f + \Delta_b + \Delta_\mathrm{cl} $$
  - $\Delta_b = 10^{(a + a_\gamma \lg f) \lg \max(b, d) + c + c_\gamma \lg f + c_\mathrm{hUT} h_\mathrm{UT}}$ if $b > 0$, else 0
  - $\Delta_\mathrm{cl} = \frac{180}{\pi} \left( \mathrm{atan}\left(\frac{h_\mathrm{cl} - h}{d}\right) - \mathrm{atan}\left(\frac{h_\mathrm{UT} - h}{d}\right) \right)$
    if $h_\mathrm{cl} > 0$ and $h_\mathrm{UT} < h_\mathrm{cl}$, else 0
- Outputs that are not requested are not computed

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
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 7) ? nullptr : prhs[6], {"cholesky", "clip_spreads"}, "flags");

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
