// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python_types.hpp"
#include "qd_helpers_gbsm.hpp"

#include <limits>

/*!SECTION
Geometry-based stochastic model
SECTION!*/

/*!MD
# lsp_generate
Large-scale parameters of a set of links from normalized random values

- Turns the random values of [[gbsm.draw]] (`"lsf"`) into the large-scale parameters (LSPs) of each link and frequency
  (TR 38.901 clause 7.5 step 4): the delay spread DS (how long the echoes last), the K-factor KF (the power of the
  direct path over that of the rest), the shadow fading SF (slow power changes from obstacles), the spreads of the
  departure and arrival angles in azimuth and elevation ASD, ASA, ESD, ESA (how wide the echoes leave and arrive), and
  the cross-polarization ratio XPR (co- over cross-polarized power)
- Each LSP is log-normal: its logarithm has a mean $\mu$ and a standard deviation $\sigma$ that the scenario sets as
  functions of frequency, distance and BS height ([Large-scale parameters](formats.html#conf-lsp)), and the value of a
  link is $$ \mathrm{DS} = 10^{\mu + \sigma x}, \qquad \mathrm{KF} = 10^{0.1 (\mu + \sigma x)} $$ the first form also
  for the angular spreads, the second also for SF and XPR, with standard normal $x$ from the columns 0 to 7 of `rnd`,
  correlated between the LSPs; `rnd = numpy.zeros((n_link, 11))` gives the median LSPs
- It also returns the absolute TOA offset, the ground permittivity and the EoD offset, which [[ssf_clusters]] takes as
  inputs.
- For the links of a layout, [[get_link_lsp]] returns these values as [[generate_rays]] uses them: it calls this
  function with the random values and the SF standard deviation of each link

## Usage:
```
lsp, abs_toa, gr_eps, eod_offset_deg, lsp_mu, lsp_sigma = quadriga_lib.gbsm.lsp_generate( scenpar, \
    center_freq, tx_pos, rx_pos, rnd, *, sf_sigma_dB, flags )
```

## Inputs:
- **`scenpar`** — Scenario parameters (from [[conf_file_read]]); the LSP cross-correlation matrix must be positive
  definite
- **`center_freq`** — Carrier frequencies in Hz, finite and > 0; `(n_freq,)`
- **`tx_pos`** — Tx positions in m; `(3,)`, `(3, 1)`, `(1, 3)` or `(3, n_link)`
- **`rx_pos`** — Rx positions in m; `(3, n_link)`
- **`rnd`** — Random values of the `"lsf"` set (from [[gbsm.draw]]), finite; column 8 the absolute TOA offset, column 9
  in [0, 1] (the permittivity is always computed); column 10 is not used; `(n_link, 11)`
- **`sf_sigma_dB`** — SF standard deviation in dB (from [[path_loss]]), finite and >= 0; replaces the value from
  `scenpar`, also in `lsp_sigma`; `None` or empty = the scenario value; `(n_link, n_freq)`; default: None
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = none
  - `"sqrtm"`: symmetric square root of the LSP cross-correlation matrix (as `scipy.linalg.sqrtm`), which does not
    depend on the order of the LSPs; without it, the Cholesky root in the order of TR 38.901 clause 7.5 step 4 (SF, KF,
    DS, ASD, ASA, ESD, ESA; XPR last)
  - `"noclip"`: do not limit ASD and ASA to 104 deg and ESD and ESA to 52 deg (TR 38.901 clause 7.5 step 4); `lsp_mu`
    and `lsp_sigma` are never limited

## Outputs:
- **`lsp`** — Large-scale parameters (LSPs) of each link and frequency (used by [[ssf_clusters]], [[ssf_rays]]; slices 1
  and 2 also by [[gbsm.channel]] and [[ssf_paths]], for `kf_ratio` and `link_gain_dB`), `(n_link, n_freq, 8)`, with
  the slices:
  - 0: delay spread DS in s
  - 1: K-factor KF, linear power ratio
  - 2: shadow fading SF, linear power ratio
  - 3: azimuth spread of departure ASD in deg
  - 4: azimuth spread of arrival ASA in deg
  - 5: elevation spread of departure ESD in deg
  - 6: elevation spread of arrival ESA in deg
  - 7: cross-polarization ratio XPR, linear power ratio
- **`abs_toa`** — Absolute TOA offset in s, 0 if not active (used by [[ssf_clusters]]); `(n_link,)`
- **`gr_eps`** — Complex relative permittivity of the ground in the form of TR 38.901 eq. (7.6-40), ε′ − jσ/(2πf ε₀),
  imaginary part <= 0 (used by [[ssf_clusters]], [[ssf_rays]]); complex128; ground reflection: [[ssf_models]];
  `(n_link, n_freq)`
- **`eod_offset_deg`** — EoD offset in deg, positive = up (used by [[ssf_clusters]]); `(n_link, n_freq)`
- **`lsp_mu`** — Mean `mu` in the log domain (used by [[ssf_rays]]), slices as `lsp`: $\log_{10}$ of s for DS,
  $\log_{10}$ of deg for the angular spreads, dB for KF, SF and XPR; `(n_link, n_freq, 8)`
- **`lsp_sigma`** — Standard deviation `sigma` in the log domain of `lsp_mu`, >= 0 (used by [[ssf_rays]]);
  `(n_link, n_freq, 8)`

## Notes:
- **Formulas**: the mean and standard deviation of each LSP as functions of frequency, distance and heights, the extra
  terms of DS and ESD, the absolute TOA offset and the EoD offset are given with the scenario keys on the Formats page,
  [Large-scale parameters](formats.html#conf-lsp)
- **Correlation**: $x$ are the columns 0 to 7 of `rnd` multiplied by a root of the LSP cross-correlation matrix of
  `scenpar` (see the flag `"sqrtm"`), the same for all frequencies (TR 38.901 clause 7.6.5)
- **Ground permittivity**: fits of the library for dry, medium and wet ground, interpolated linearly over column 9 of
  `rnd` (0 dry, 0.5 medium, 1 wet), with `center_freq` not limited by `LSP_fc_min`; they are not the materials of TR
  38.901 Table 7.6.8-1

## See also:
- [[gbsm.draw]] (the random values `rnd`)
- [[path_loss]] (the SF standard deviation `sf_sigma_dB`)
- [[ssf_clusters]] (the clusters from the LSPs)
- [[ssf_rays]] (takes `lsp`, `lsp_mu` and `lsp_sigma`)
- [[get_link_lsp]] (the LSPs of the links of a layout)
MD!*/

py::tuple lsp_generate(py::handle scenpar,
                       const py::array_t<double> &center_freq,
                       const py::array_t<double> &tx_pos,
                       const py::array_t<double> &rx_pos,
                       const py::array_t<double> &rnd,
                       py::handle sf_sigma_dB,
                       py::handle flags)
{
    const auto scenpar_a = qd_python_dict2scenpar(scenpar, "scenpar");
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");
    const auto center_freq_a = qd_python_numpy2arma_Col<double>(center_freq, true);
    const auto tx_pos_a = qd_python_numpy2arma_Mat<double>(tx_pos, true);
    const auto rx_pos_a = qd_python_numpy2arma_Mat<double>(rx_pos, true);
    const auto rnd_a = qd_python_numpy2arma_Mat<double>(rnd, true);
    const auto sf_sigma_a = qd_python_numpy2arma_Mat<double>(sf_sigma_dB, true);

    const arma::uword n_link = qd_gbsm_n_link(rx_pos_a), n_freq = center_freq_a.n_elem;
    arma::cube lsp, lsp_mu, lsp_sigma;
    arma::vec abs_toa;
    arma::mat eod_offset_deg;
    arma::cx_mat gr_eps;

    auto abs_toa_py = qd_python_init_output(n_link, &abs_toa);
    auto gr_eps_py = qd_python_init_output(n_link, n_freq, &gr_eps);
    auto eod_offset_deg_py = qd_python_init_output(n_link, n_freq, &eod_offset_deg);
    auto lsp_mu_py = qd_python_init_output(n_link, n_freq, (arma::uword)8, &lsp_mu);
    auto lsp_sigma_py = qd_python_init_output(n_link, n_freq, (arma::uword)8, &lsp_sigma);

    lsp = quadriga_lib::lsp_generate(scenpar_a, center_freq_a, tx_pos_a, rx_pos_a, rnd_a, sf_sigma_a, flags_l, &abs_toa, &gr_eps,
                                     &eod_offset_deg, &lsp_mu, &lsp_sigma);
    auto lsp_py = qd_python_copy2numpy(&lsp);

    return py::make_tuple(lsp_py, abs_toa_py, gr_eps_py, eod_offset_deg_py, lsp_mu_py, lsp_sigma_py);
}

/*!MD
# path_loss
Path loss and shadow-fading standard deviation of a set of links

- The path loss is the mean power lost between BS and UT over distance, without the slow random variation of the shadow
  fading. This function evaluates the [path-loss model](formats.html#conf-path-loss) of a conf file (`plpar` of
  [[conf_file_read]]) for every link and carrier frequency, together with the standard deviation of the shadow fading,
  which [[lsp_generate]] takes
- The O2I penetration loss is not included (see [[o2i_loss]]). The models are evaluated as written for any positive
  frequency, also outside their validity range

## Usage:
```
pl_dB, sf_sigma_dB = quadriga_lib.gbsm.path_loss( plpar, scenpar, center_freq, tx_pos, rx_pos, *, \
    d2d_in, rnd_he )
```

## Inputs:
- **`plpar`** — Path-loss parameters (from [[conf_file_read]]); dict: the entry `model` (str) and one real
  scalar or 1D array per further parameter, named without "PL_"; keys not read are ignored; `None` or `{}`: no model
  (loss 0)
- **`scenpar`** — Scenario parameters (from [[conf_file_read]]); used: the SF std terms and `LSP_fc_min`
- **`center_freq`** — Carrier frequencies in Hz, finite and > 0; `(n_freq,)`
- **`tx_pos`** — Tx positions in m; `(3,)`, `(3, 1)`, `(1, 3)` or `(3, n_link)`
- **`rx_pos`** — Rx positions in m; `(3, n_link)`
- **`d2d_in`** — Indoor 2D distance in m of the UT of each link (from [[o2i_loss]]), only for the outdoor part of the
  distances (leave it `None` for TR 38.901, which uses the geometric distance); finite and >= 0; 0 = outdoor link;
  `(n_link,)`; default: None
- **`rnd_he`** — Uniform(0,1) value per link for the random environment height, column 10 of the `"lsf"` set
  (from [[gbsm.draw]]);
  `None` or empty = fixed `hE`; `(n_link,)`; default: None

## Outputs:
- **`pl_dB`** — Path loss in dB (used by [[gbsm.channel]] and [[ssf_paths]] in `link_gain_dB`); `(n_link, n_freq)`
- **`sf_sigma_dB`** — Shadow-fading standard deviation in dB (used by [[lsp_generate]]); `(n_link, n_freq)`

## Example:
```
import quadriga_lib as qd

# Path loss of the UMa NLOS scenario at 3.5 GHz for a UT 200 m from the BS
scenpar, plpar, *_ = qd.gbsm.conf_file_read("UMa_NLOS")
pl_dB, sf_sigma_dB = qd.gbsm.path_loss(plpar, scenpar, [3.5e9], [0, 0, 25], [[200], [0], [1.5]])
```

## Notes:
- **SF standard deviation** where the model gives none (an `SF` or `sig` key not set, or a model without one): the SF
  std of [[lsp_generate]] at the geometric distance, so that passing `sf_sigma_dB` to [[lsp_generate]] is neutral
- **Random environment height**: `rnd_he` gives the environment height hE of a model with `hE_rand != 0`, which makes it
  spatially consistent at the decorrelation distance `SF_lambda` (the TR draws it independently per link). Along a
  track, the loss beyond the breakpoint would step where hE changes, so hold `rnd_he` at its value at the segment start
  ([[lsf_models]])
- **Distances**: the geometric distances of TR 38.901 eq. (7.4-1). With `d2d_in` (not in TR 38.901), links with
  `d2d_in > 0` use the outdoor part of the distances instead, at least 10 m
- **Model keys**: a required key that is missing is an error, naming `A1` for "A1 or A" and `E1` for "E1 or E"; every
  key that the model reads must have one finite value; the breakpoint factors `E`, `E1`, `E2` and `G2n` must be > 0

## See also:
- [[lsp_generate]] (takes `sf_sigma_dB`)
- [[o2i_loss]] (penetration loss, added by the caller)
MD!*/

py::tuple path_loss(py::handle plpar,
                    py::handle scenpar,
                    const py::array_t<double> &center_freq,
                    const py::array_t<double> &tx_pos,
                    const py::array_t<double> &rx_pos,
                    py::handle d2d_in,
                    py::handle rnd_he)
{
    // Read inputs; the entry 'model' of 'plpar' is the model
    std::string pl_model;
    std::vector<std::string> pl_order;
    const auto plpar_a = qd_python_dict2plpar(plpar, pl_model, pl_order, "plpar");
    const auto scenpar_a = qd_python_dict2scenpar(scenpar, "scenpar");
    const auto center_freq_a = qd_python_numpy2arma_Col<double>(center_freq, true);
    const auto tx_pos_a = qd_python_numpy2arma_Mat<double>(tx_pos, true);
    const auto rx_pos_a = qd_python_numpy2arma_Mat<double>(rx_pos, true);
    const auto d2d_in_a = qd_python_numpy2arma_Col<double>(d2d_in, true);
    const auto rnd_he_a = qd_python_numpy2arma_Col<double>(rnd_he, true);

    // Output allocation of the optional output
    arma::mat sf_sigma_dB;
    auto sf_sigma_py = qd_python_init_output(qd_gbsm_n_link(rx_pos_a), center_freq_a.n_elem, &sf_sigma_dB);

    const arma::mat pl_dB = quadriga_lib::path_loss(pl_model, plpar_a, scenpar_a, center_freq_a, tx_pos_a, rx_pos_a,
                                                    &sf_sigma_dB, d2d_in_a, rnd_he_a);

    return py::make_tuple(qd_python_copy2numpy(&pl_dB), sf_sigma_py);
}

/*!MD
# los_probability
Probability that a link has line of sight between BS and UT

- Computes the probability that each link has line of sight (LOS) between BS and UT from the BS and UT heights and the
  2D distance, by the model named in `model`
- The function does not draw the LOS state; [[lsf_models]] describes the spatially consistent draw with the
  decorrelation distance `LOS_state_lambda`
- With `rnd_g` and `center_freq`, it also gives the soft LOS state of TR 38.901 eq. (7.6-18), a value in [0, 1] that
  blends the LOS and NLOS channels of a link near the LOS boundary

## Usage:
```
p_los, soft_los = quadriga_lib.gbsm.los_probability( model, h_bs, h_ut, d2d_out, *, clutter, \
    rnd_g, center_freq )
```

## Inputs:
- **`model`** — Model name, by family:
  - TR 38.901 Table 7.4.2-1: `UMa`, `UMi`, `RMa`, `SMa`, `InH_Open`, `InH_Mixed`, `InF_SL`, `InF_DL`, `InF_SH`,
    `InF_DH`, `InF_HH`
  - TR 38.811 Table 6.6.1-1 (satellites): `38.811_DenseUrban`, `38.811_Urban`, `38.811_Suburban`, `38.811_Rural`
  - Other: `QuaDRiGa_Industrial`, `LOS` (always 1), `NLOS` (always 0)
- **`h_bs`** — BS height in m, finite; float or `(n_link,)`
- **`h_ut`** — UT height in m, finite; float or `(n_link,)`
- **`d2d_out`** — 2D outdoor distance in m, finite and >= 0:
  $d_\mathrm{2D,out} = \max(d_\mathrm{2D} - d_\mathrm{2D,in}, 0)$ for O2I UTs, with the indoor distance
  $d_\mathrm{2D,in}$ = `d2d_in` (from [[o2i_loss]]); the 2D distance in indoor scenarios; its length is the number of
  links `n_link`; `(n_link,)`
- **`clutter`** — Clutter parameters of the InF and SMa models, up to three values `[d_clutter, r_clutter, h_clutter]`;
  a missing value or NaN selects the TR default; the other models ignore them, but they are checked for every model;
  default: None
  - `d_clutter`: clutter size in m, finite; values <= 0 also select the default (InF-SL and InF-SH 10 m, InF-DL and
    InF-DH 2 m, SMa 30 m)
  - `r_clutter`: clutter density of InF (default 0.2 for SL and SH, 0.6 for DL and DH) or vegetation density of SMa
    (default 0; 0.1 sparse, 0.2 dense); in [0, 1)
  - `h_clutter`: clutter height in m of InF-SH (default 2 m) and InF-DH (default 6 m); >= 0
- **`rnd_g`** — Normal(0,1) value per link, the random value of eq. (7.6-18); `(n_link,)`; default: None
- **`center_freq`** — Carrier frequencies in Hz, finite and > 0; `(n_freq,)`; default: None

## Outputs:
- **`p_los`** — LOS probability in [0, 1]; `(n_link,)`
- **`soft_los`** — Soft LOS state in [0, 1]; `> 0.5` exactly when `rnd_g` > -F of eq. (7.6-18), with
  $F = \Phi^{-1}(p_\mathrm{los})$, the inverse standard-normal CDF; the event `rnd_g` > -F has the probability `p_los`;
  `(n_link, n_freq)`; `None` if `rnd_g` or `center_freq` is `None` or empty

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
- [[sos.rand]], [[sos.randn]] (spatially consistent LOS-state draw and `rnd_g`)
MD!*/

py::tuple los_probability(const std::string &model,
                          const py::array_t<double> &h_bs,
                          const py::array_t<double> &h_ut,
                          const py::array_t<double> &d2d_out,
                          py::handle clutter,
                          py::handle rnd_g,
                          py::handle center_freq)
{
    const auto h_bs_a = qd_python_numpy2arma_Col<double>(h_bs, true);
    const auto h_ut_a = qd_python_numpy2arma_Col<double>(h_ut, true);
    const auto d2d_out_a = qd_python_numpy2arma_Col<double>(d2d_out, true);
    const auto clutter_a = qd_python_numpy2arma_Col<double>(clutter, true);
    const auto rnd_g_a = qd_python_numpy2arma_Col<double>(rnd_g, true);
    const auto center_freq_a = qd_python_numpy2arma_Col<double>(center_freq, true);

    // Output allocation; the soft LOS state needs both 'rnd_g' and 'center_freq' (None or empty = omitted), else it is
    // returned as None; with no link, an empty 'rnd_g' is valid and gives (0, n_freq), as in MATLAB
    const bool soft = !center_freq_a.empty() && (!rnd_g_a.empty() || d2d_out_a.empty());
    arma::mat soft_los;
    py::object soft_los_py = py::none();
    if (soft)
        soft_los_py = qd_python_init_output(d2d_out_a.n_elem, center_freq_a.n_elem, &soft_los);

    arma::mat *p_soft_los = soft ? &soft_los : nullptr;

    const arma::vec p_los = quadriga_lib::los_probability(model, h_bs_a, h_ut_a, d2d_out_a, clutter_a, rnd_g_a,
                                                          center_freq_a, p_soft_los);

    return py::make_tuple(qd_python_copy2numpy(&p_los), soft_los_py);
}

/*!MD
# o2i_loss
O2I building or car penetration loss of a set of UTs

- A UT inside a building or a car receives the signal through walls, windows or the car body, which costs power. This
  function draws for each UT one of the given penetration-loss models (TR 38.901 clause 7.4.3), evaluates its loss at
  each carrier frequency, and returns the indoor distance of the UT from the wall
- Add `loss_dB` to the path loss of the UT (link gain in [[lsf_models]]); pass the 2D outdoor distance `d2d_out`,
  $d_\mathrm{2D,out} = \max(d_\mathrm{2D} - d_\mathrm{2D,in}, 0)$ with $d_\mathrm{2D,in}$ = `d2d_in`, to
  [[los_probability]]
- Draw `rnd` with [[sos.rand]] and [[sos.randn]], so that nearby UTs get similar losses (Notes)

## Usage:
```
loss_dB, d2d_in, model_ind = quadriga_lib.gbsm.o2i_loss( center_freq, rnd, models, weights, *, \
    d2d_in_max )
```

## Inputs:
- **`center_freq`** — Carrier frequencies in Hz, finite and > 0; `(n_freq,)`
- **`rnd`** — Random values per UT: columns 0 to 2 Uniform(0,1) from [[sos.rand]] (model choice, two indoor distances),
  column 3 Normal(0,1) from [[sos.randn]] (deviation `sigma_P`, car loss), spatially correlated (Notes); finite;
  `(n_ut, 4)`, `n_ut = 0` allowed
- **`models`** — Models to mix, of TR 38.901 v19.5.0; list of str or one str; `n_model` entries:
  - `low`: low-loss building (standard glass and concrete), Table 7.4.3-2 with the materials of Table 7.4.3-1
  - `high`: high-loss building (IRR glass and concrete), Table 7.4.3-2
  - `low_A`: low-loss A model (standard glass and plywood), Table 7.4.3-2, for SMa
  - `36.873`: the building model of TR 36.873, kept in Table 7.4.3-3 for UMa and UMi single-frequency simulations below
    6 GHz; the TR draws its indoor distance per link, not per UT: pass one row of `rnd` per link to follow it
  - `car`: car penetration loss, clause 7.4.3.2
  - `car_metal`: car with metallized windows, clause 7.4.3.2
- **`weights`** — Share of the UTs per model, the probability that a UT gets it; a choice of the user (TR 38.901 clause
  7.4.3.1), e.g. `[0.5, 0.5]` for `low` and `high` as in the TR calibration of UMa and UMi; finite and >= 0, sum 1
  within 1e-6; `(n_model,)`
- **`d2d_in_max`** — Maximum indoor 2D distance in m, finite and >= 0 (`scenpar["O2I_d2D_in_max"]` of the O2I conf
  files; TR: 25 m for UMa, UMi and SMa commercial buildings, 10 m for RMa and SMa residential buildings); default: 25.0

## Outputs:
- **`loss_dB`** — Penetration loss in dB (used by [[gbsm.channel]] and [[ssf_paths]] in `link_gain_dB`);
  `(n_ut, n_freq)`
- **`d2d_in`** — Indoor 2D distance in m, 0 for the car models (used by [[path_loss]] and, through `d2d_out`, by
  [[los_probability]]); `(n_ut,)`
- **`model_ind`** — Chosen model per UT, 0-based index into `models`; uint64; `(n_ut,)`

## Notes:
- **Model choice**: UT `u` gets the smallest `j` with `rnd[u, 0] < w_0 + ... + w_j`, else the last model with a weight >
  0; a model with weight 0 is never chosen
- **Indoor distance**: the minimum of columns 1 and 2 of `rnd` times `d2d_in_max` (`low`, `high`, `low_A`, clause
  7.4.3.1), column 1 times `d2d_in_max` (`36.873`), 0 for the car models
- **Spatial consistency**: draw the columns of `rnd` at the correlation distances of TR 38.901 clause 7.6.3.3: 50 m for
  column 0, 25 m for columns 1 and 2, 10 m for column 3
- **TR applicability** (Table 7.4.3-2): RMa `low` only, InF `high` only, UMa and UMi `low` and `high`, SMa `low`, `high`
  and `low_A`. SMa has 90 % residential and 10 % commercial buildings (Table 7.2-5) with different maximum indoor
  distances: call `o2i_loss` once per building type

## See also:
- [[los_probability]] (takes the 2D outdoor distance `d2d_out`)
- [[path_loss]] (basic path loss, outdoor distance from `d2d_in`)
MD!*/

py::tuple o2i_loss(const py::array_t<double> &center_freq,
                   const py::array_t<double> &rnd,
                   py::handle models,
                   const py::array_t<double> &weights,
                   double d2d_in_max)
{
    const auto center_freq_a = qd_python_numpy2arma_Col<double>(center_freq, true);
    const auto rnd_a = qd_python_numpy2arma_Mat<double>(rnd, true);
    const auto models_a = qd_python_list2vector_Strings(models);
    const auto weights_a = qd_python_numpy2arma_Col<double>(weights, true);

    arma::vec d2d_in;
    arma::uvec model_ind;
    auto d2d_in_py = qd_python_init_output(rnd_a.n_rows, &d2d_in);
    auto model_ind_py = qd_python_init_output(rnd_a.n_rows, &model_ind);

    const arma::mat loss_dB = quadriga_lib::o2i_loss(center_freq_a, rnd_a, models_a, weights_a, d2d_in_max, &d2d_in,
                                                     &model_ind);

    return py::make_tuple(qd_python_copy2numpy(&loss_dB), d2d_in_py, model_ind_py);
}
