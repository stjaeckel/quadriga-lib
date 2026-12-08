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
  functions of frequency, distance and BS height (Notes), and the value of a link is
  $$ \mathrm{DS} = 10^{\mu + \sigma x}, \qquad \mathrm{KF} = 10^{0.1 (\mu + \sigma x)} $$
  the first form also for the angular spreads, the second also for SF and XPR, with standard normal $x$ from the columns
  0 to 7 of `rnd`, correlated between the LSPs; `rnd = numpy.zeros((n_link, 11))` gives the median LSPs
- Also the absolute TOA offset, the ground permittivity and the EoD offset that [[ssf_clusters]] takes
- For the links of a layout, [[get_link_lsp]] returns these values as [[generate_rays]] uses them: it calls this
  function with the random values and the SF standard deviation of each link

## Usage:
```
lsp, abs_toa, gr_eps, eod_offset_deg, lsp_mu, lsp_sigma = quadriga_lib.gbsm.lsp_generate( scenpar, \
    center_freq, tx_pos, rx_pos, rnd, *, sf_sigma_dB, flags )
```

## Inputs:
- **`scenpar`** — Scenario parameters; the LSP cross-correlation matrix must be positive definite
- **`center_freq`** — Carrier frequencies in Hz, finite and > 0; `(n_freq,)`
- **`tx_pos`** — Tx positions in m; `(3,)` or `(3, n_link)`
- **`rx_pos`** — Rx positions in m; `(3, n_link)`
- **`rnd`** — Random values from [[gbsm.draw]] (`"lsf"`), finite; column 9 in [0, 1] (the permittivity is always
  computed); column 10 is not used; `(n_link, 11)`
- **`sf_sigma_dB`** — SF standard deviation in dB (e.g. from [[path_loss]]), finite and >= 0; replaces the value from
  `scenpar`, also in `lsp_sigma`; `None` or empty = the scenario value; `(n_link, n_freq)`; default: None
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = `["cholesky", "clip"]`; a given list replaces the default list
  - `"cholesky"`: Cholesky root in the order of TR 38.901 clause 7.5 step 4 (SF, KF, DS, ASD, ASA, ESD, ESA; XPR
    last); without it, the symmetric square root
  - `"clip"`: limit ASD and ASA to 104 deg, ESD and ESA to 52 deg (TR 38.901 clause 7.5 step 4); `lsp_mu`
    and `lsp_sigma` are not affected

## Outputs:
- **`lsp`** — Large-scale parameters (LSPs) of each link and frequency, `(n_link, n_freq, 8)`, with the slices:
  - 0: delay spread DS in s
  - 1: K-factor KF, linear power ratio
  - 2: shadow fading SF, linear power ratio
  - 3: azimuth spread of departure ASD in deg
  - 4: azimuth spread of arrival ASA in deg
  - 5: elevation spread of departure ESD in deg
  - 6: elevation spread of arrival ESA in deg
  - 7: cross-polarization ratio XPR, linear power ratio
- **`abs_toa`** — Absolute TOA offset in s, 0 if not active; `(n_link,)`
- **`gr_eps`** — Relative permittivity of the ground, imaginary part >= 0; the complex value of TR 38.901 eq.
  (7.6-40) is `gr_eps.conj()`; complex128; `(n_link, n_freq)`
- **`eod_offset_deg`** — EoD offset in deg, positive = up; `(n_link, n_freq)`
- **`lsp_mu`** — Mean `mu` in the log domain, slices as `lsp`: lg of s for DS, lg of deg for the angular spreads, dB
  for KF, SF and XPR; required by [[ssf_rays]]; `(n_link, n_freq, 8)`
- **`lsp_sigma`** — Standard deviation `sigma` in the log domain of `lsp_mu`, >= 0; required by [[ssf_rays]];
  `(n_link, n_freq, 8)`

## Notes:
- **Mean and standard deviation**: per LSP with the key prefix $P$ (`DS`, `KF`, `SF`, `AS_D`, `AS_A`, `ES_D`, `ES_A`,
  `XPR`; `AS_D` is ASD, and so on), in lg for DS and the angular spreads and in dB for KF, SF and XPR:
  $$ \mu = P_\mu + P_\gamma \lg(P_\omega + f) + P_\epsilon \lg d + P_\zeta \lg h + P_\alpha \lg \theta $$
  $$ \sigma = \max\left(0, \max\left(0, P_\sigma + P_\delta \lg(P_\omega + f)\right) + P_\kappa \lg d + P_\tau \lg h + P_\beta \lg \theta\right) $$
  - $P_\gamma$ is the key `<P>_gamma`, e.g. `DS_gamma`, and so on; SF has the mean 0
  - $f$ = `center_freq` in GHz, at least `LSP_fc_min`; $d$ = 2D distance and $h$ = BS height in m, both at least
    1e-4; $\theta = \mathrm{atan}(h/d)$ in rad
  - The coefficients must be finite; a frequency term ($P_\gamma$ or $P_\delta$ not 0) requires $P_\omega + f > 0$
- **Extra terms of single LSPs**:
  - DS adds `lg(DS_VS_a·DS_VS + DS_VS_b)` if `DS_VS` > 0 (V/S of the InF hall, TR 38.901 Table 7.5-6 Part-3)
  - ESD adds `ES_D_mu_A·d/1000 + ES_D_mu_B·hUT + ES_D_mu_C·abs(hUT - h) + ES_D_mu_D·max(hUT - h, 0)` and its $\mu$ is at
    least `ES_D_mu_min` (TR 38.901 Tables 7.5-7 to 7.5-12)
- **Correlation**: $x$ are the columns 0 to 7 of `rnd` multiplied by a root of the LSP cross-correlation matrix of
  `scenpar` (see the flag `"cholesky"`), the same for all frequencies (TR 38.901 clause 7.6.5)
- **Absolute TOA offset** (TR 38.901 clause 7.6.9): active if `absTOA_mu` > -30, $10^{\mu + \sigma x}$ with `absTOA_mu`,
  `absTOA_sigma` and column 8 of `rnd`, at most the time of `2·absTOA_Lmax` at the speed of light if `absTOA_Lmax` > 0
- **Hall and office size**: the InF and InH NLOS files set `absTOA_Lmax`, and the InF files `DS_VS`, for the hall or
  office of their calibration scenario; for another hall or office set these keys in `scenpar`
- **Ground permittivity**: fits of the library for dry, medium and wet ground, interpolated linearly over column 9 of
  `rnd` (0 dry, 0.5 medium, 1 wet), with `center_freq` not limited by `LSP_fc_min`; they are not the materials of
  TR 38.901 Table 7.6.8-1
- **EoD offset**: the negative of the ZOD offset of TR 38.901 Tables 7.5-7 to 7.5-12, in deg, with the keys
  `EoD_offset_<k>` as $k$ (e.g. `EoD_offset_a_gamma` as $a_\gamma$) and $h_\mathrm{UT}$ the UT height:
  $$ e + e_\gamma \lg f + \Delta_b + \Delta_\mathrm{cl} $$
  - $\Delta_b = 10^{(a + a_\gamma \lg f) \lg \max(b, d) + c + c_\gamma \lg f + c_\mathrm{hUT} h_\mathrm{UT}}$ if $b > 0$, else 0
  - $\Delta_\mathrm{cl} = \frac{180}{\pi} \left( \mathrm{atan}\left(\frac{h_\mathrm{cl} - h}{d}\right) - \mathrm{atan}\left(\frac{h_\mathrm{UT} - h}{d}\right) \right)$
    if $h_\mathrm{cl} > 0$ and $h_\mathrm{UT} < h_\mathrm{cl}$, else 0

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
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {"cholesky", "clip"}, "flags");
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
- **`plpar`** — Path-loss parameters; dict as returned by [[conf_file_read]]: the entry `model` (str) and one real
  scalar or 1D array per further parameter, named without "PL_"; keys not read are ignored; `None` or `{}`: no model
  (loss 0)
- **`scenpar`** — Scenario parameters; the SF std terms and `LSP_fc_min` are used
- **`center_freq`** — Carrier frequencies in Hz, finite and > 0; `(n_freq,)`
- **`tx_pos`** — Tx positions in m; `(3,)` or `(3, n_link)`
- **`rx_pos`** — Rx positions in m; `(3, n_link)`
- **`d2d_in`** — Indoor 2D distance in m of the UT of each link, only for the outdoor part of the distances (leave it
  `None` for TR 38.901, which uses the geometric distance); finite and >= 0; 0 = outdoor link; `(n_link,)`; default:
  None
- **`rnd_he`** — Uniform(0,1) value per link for the random environment height, column 10 of [[gbsm.draw]] (`"lsf"`);
  `None` or empty = fixed `hE`; `(n_link,)`; default: None

## Outputs:
- **`pl_dB`** — Path loss in dB; `(n_link, n_freq)`
- **`sf_sigma_dB`** — Shadow-fading standard deviation in dB; `(n_link, n_freq)`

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
  spatially consistent at the decorrelation distance `SF_lambda` (the TR draws it independently per link). Along a track
  the loss beyond the breakpoint steps where hE changes; evaluate `rnd_he` once per track segment to avoid this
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
LOS probability of a set of links, TR 38.901 Table 7.4.2-1 and other named models

- The probability that a link has line of sight (LOS) between BS and UT, from its 2D distance and the BS and UT heights,
  by the model of TR 38.901 Table 7.4.2-1, TR 38.811 (satellites) or another model named by `model`
- Draw the LOS state of each link against it with spatially correlated random values at the decorrelation distance
  `LOS_state_lambda` (section overview, workflow step 2); the draw is the caller's
- With `rnd_g` and `center_freq` also the soft LOS state of TR 38.901 eq. (7.6-18), a value in [0, 1] that blends the
  LOS and NLOS channels of a link near the LOS boundary

## Usage:
```
p_los, los_soft = quadriga_lib.gbsm.los_probability( model, d2d_out, h_bs, h_ut, *, d_clutter, \
    r_clutter, h_clutter, rnd_g, center_freq )
```

## Inputs:
- **`model`** — Model name: `RMa`, `UMi`, `UMa`, `InH_Mixed`, `InH_Open`, `InF_SL`, `InF_DL`, `InF_SH`, `InF_DH`,
  `InF_HH`, `SMa`, `38.811_DenseUrban`, `38.811_Urban`, `38.811_Suburban`, `38.811_Rural`, `QuaDRiGa_Industrial`, `LOS`,
  `NLOS`
- **`d2d_out`** — 2D outdoor distance in m, finite and >= 0: `d2D - d2d_in` for O2I UTs, clamped at 0 by the caller; the
  2D distance in indoor scenarios; `(n_link,)`
- **`h_bs`** — BS height in m, finite; float or `(n_link,)`
- **`h_ut`** — UT height in m, finite; float or `(n_link,)`
- **`d_clutter`** — Clutter size in m of the InF and SMa models; `None`, nan or <= 0: TR default (InF-SL and InF-SH 10
  m, InF-DL and InF-DH 2 m, SMa 30 m); default: None
- **`r_clutter`** — Clutter density of the InF models (default 0.2 for SL and SH, 0.6 for DL and DH), vegetation density
  of SMa (default 0; 0.1 sparse, 0.2 dense); in [0, 1); `None` or nan = default; default: None
- **`h_clutter`** — Clutter height in m of InF-SH (default 2 m) and InF-DH (6 m), >= 0; `None` or nan = default. The
  other models ignore the clutter arguments, which are validated for every model; default: None
- **`rnd_g`** — Normal(0,1) value per link, G of eq. (7.6-18); `(n_link,)`; default: None
- **`center_freq`** — Carrier frequencies in Hz, finite and > 0; `(n_freq,)`; default: None

## Outputs:
- **`p_los`** — LOS probability in [0, 1]; `(n_link,)`
- **`los_soft`** — Soft LOS state in [0, 1]; `> 0.5` exactly when `rnd_g > -F(p_los)` of eq. (7.6-18), which has the
  probability `p_los`; `(n_link, n_freq)`; `None` if `rnd_g` or `center_freq` is `None`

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
- [[sos.rand]], [[sos.randn]] (spatially consistent LOS-state draw and `rnd_g`)
MD!*/

py::tuple los_probability(const std::string &model,
                          const py::array_t<double> &d2d_out,
                          const py::array_t<double> &h_bs,
                          const py::array_t<double> &h_ut,
                          py::handle d_clutter,
                          py::handle r_clutter,
                          py::handle h_clutter,
                          py::handle rnd_g,
                          py::handle center_freq)
{
    // Clutter arguments: None = NaN (TR default of the model), else a real scalar
    auto clutter = [](py::handle value, const std::string &name)
    {
        if (value.is_none())
            return std::numeric_limits<double>::quiet_NaN();
        const std::string error_msg = "Input '" + name + "' must be a real scalar or None.";
        const auto a = qd_python_real_array(value, error_msg);
        if (a.size() != 1)
            throw std::invalid_argument(error_msg);
        return *a.data();
    };
    const double d_clutter_d = clutter(d_clutter, "d_clutter"), r_clutter_d = clutter(r_clutter, "r_clutter"),
                 h_clutter_d = clutter(h_clutter, "h_clutter");

    const auto d2d_out_a = qd_python_numpy2arma_Col<double>(d2d_out, true);
    const auto h_bs_a = qd_python_numpy2arma_Col<double>(h_bs, true);
    const auto h_ut_a = qd_python_numpy2arma_Col<double>(h_ut, true);
    const auto rnd_g_a = qd_python_numpy2arma_Col<double>(rnd_g, true);
    const auto center_freq_a = qd_python_numpy2arma_Col<double>(center_freq, true);

    // Output allocation; the soft LOS state needs both 'rnd_g' and 'center_freq', else it is returned as None
    const bool soft = !rnd_g.is_none() && !center_freq.is_none();
    arma::mat los_soft;
    py::object los_soft_py = py::none();
    if (soft)
        los_soft_py = qd_python_init_output(d2d_out_a.n_elem, center_freq_a.n_elem, &los_soft);

    arma::mat *p_los_soft = soft ? &los_soft : nullptr;

    const arma::vec p_los = quadriga_lib::los_probability(model, d2d_out_a, h_bs_a, h_ut_a, d_clutter_d, r_clutter_d,
                                                          h_clutter_d, rnd_g_a, center_freq_a, p_los_soft);

    return py::make_tuple(qd_python_copy2numpy(&p_los), los_soft_py);
}

/*!MD
# o2i_loss
O2I building or car penetration loss of a set of UTs

- A UT inside a building or a car receives the signal through walls, windows or the car body, which costs power. This
  function draws for each UT one of the given penetration-loss models (TR 38.901 clause 7.4.3), evaluates its loss at
  each carrier frequency, and returns the indoor distance of the UT from the wall
- Add `loss_dB` to the path loss of the UT; pass `d2D - d2d_in` to [[los_probability]]
- Draw `rnd` with [[sos.rand]] and [[sos.randn]], so that nearby UTs get similar losses (Notes)

## Usage:
```
loss_dB, d2d_in, model_ind = quadriga_lib.gbsm.o2i_loss( center_freq, rnd, models, weights, *, \
    d2d_in_max )
```

## Inputs:
- **`center_freq`** — Carrier frequencies in Hz, finite and > 0; `(n_freq,)`
- **`rnd`** — Random values per UT: columns 0 to 2 Uniform in [0, 1] (model choice, two indoor distances), column 3
  Normal(0,1), finite (deviation `sigma_P`, car loss); `(n_ut, 4)`, `n_ut = 0` allowed
- **`models`** — Models to mix, of TR 38.901 v19.5.0: `low`, `high`, `low_A` (Table 7.4.3-2 with the materials of Table
  7.4.3-1), `legacy_6GHz` (Table 7.4.3-3, single-frequency UMa and UMi below 6 GHz), `car` and `car_metal` (clause
  7.4.3.2, metallized windows); list of str or one str; `n_model` entries
- **`weights`** — Probability of each model, finite and >= 0, sum 1 within 1e-6; `(n_model,)`
- **`d2d_in_max`** — Maximum indoor 2D distance in m, finite and >= 0 (`scenpar["O2I_d2D_in_max"]` of the O2I conf
  files; TR: 25 m for UMa, UMi and SMa commercial buildings, 10 m for RMa and SMa residential buildings); default: 25.0

## Outputs:
- **`loss_dB`** — Penetration loss in dB; `(n_ut, n_freq)`
- **`d2d_in`** — Indoor 2D distance in m, 0 for the car models; `(n_ut,)`
- **`model_ind`** — Chosen model per UT, 0-based index into `models`; uint64; `(n_ut,)`

## Notes:
- **Model choice**: UT `u` gets the smallest `j` with `rnd[u, 0] < w_0 + ... + w_j`, else the last model with a weight >
  0; a model with weight 0 is never chosen
- **Indoor distance**: the minimum of columns 1 and 2 of `rnd` times `d2d_in_max` (`low`, `high`, `low_A`, clause
  7.4.3.1), column 1 times `d2d_in_max` (`legacy_6GHz`), 0 for the car models
- **Spatial consistency**: draw the columns of `rnd` at the correlation distances of TR 38.901 clause 7.6.3.3: 50 m for
  column 0, 25 m for columns 1 and 2, 10 m for column 3
- **TR applicability** (Table 7.4.3-2): RMa `low` only, InF `high` only, UMa and UMi `low` and `high`, SMa `low`, `high`
  and `low_A`. SMa has 90 % residential and 10 % commercial buildings (Table 7.2-5) with different maximum indoor
  distances: call `o2i_loss` once per building type

## See also:
- [[los_probability]] (uses the outdoor distance `d2D - d2d_in`)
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
