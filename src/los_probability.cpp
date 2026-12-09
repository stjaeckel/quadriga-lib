// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_gbsm.hpp"
#include "qd_helpers_shared.hpp"
#include "qd_helpers_gbsm.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace
{
    // Model identifiers
    enum qd_los_model
    {
        QD_LOS_RMA,
        QD_LOS_UMI,
        QD_LOS_UMA,
        QD_LOS_INH_MIXED,
        QD_LOS_INH_OPEN,
        QD_LOS_INF_SL,
        QD_LOS_INF_DL,
        QD_LOS_INF_SH,
        QD_LOS_INF_DH,
        QD_LOS_INF_HH,
        QD_LOS_SMA,
        QD_LOS_DENSEURBAN,
        QD_LOS_URBAN,
        QD_LOS_SUBURBAN,
        QD_LOS_RURAL,
        QD_LOS_INDUSTRIAL,
        QD_LOS_LOS,
        QD_LOS_NLOS,
        QD_LOS_N_MODEL
    };

    const char *qd_los_names[QD_LOS_N_MODEL] = {
        "RMa", "UMi", "UMa", "InH_Mixed", "InH_Open", "InF_SL",
        "InF_DL", "InF_SH", "InF_DH", "InF_HH", "SMa", "38.811_DenseUrban",
        "38.811_Urban", "38.811_Suburban", "38.811_Rural", "QuaDRiGa_Industrial", "LOS", "NLOS"};

    // LOS probability of TR 38.811 Table 6.6.1-1 in percent over the elevation in degrees
    const double qd_los_811_el[11] = {-90.0, 0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0};
    const double qd_los_811_dense_urban[11] = {0.0, 0.0, 28.2, 33.1, 39.8, 46.8, 53.7, 61.2, 73.8, 82.0, 98.1};
    const double qd_los_811_urban[11] = {0.0, 0.0, 24.6, 38.6, 49.3, 61.3, 72.6, 80.5, 91.9, 96.8, 99.2};
    const double qd_los_811_suburban_rural[11] = {0.0, 0.0, 78.2, 86.9, 91.9, 92.9, 93.5, 94.0, 94.9, 95.2, 99.8};

    // Inverse of the standard normal CDF Phi(x) = 0.5·erfc(-x/sqrt(2))
    // - p <= 0: -Inf; p >= 1: +Inf; p > 0.5: -F(1 - p) (1 - p is exact for p >= 0.5)
    // - p in (0, 0.5]: Acklam's rational approximation, followed by one Halley step on the lower-tail CDF
    // - Accuracy: below 1e-10·max(1, abs(F)) for p in [1e-12, 1 - 1e-12]
    double qd_los_probit(double p)
    {
        if (p <= 0.0)
            return -std::numeric_limits<double>::infinity();
        if (p >= 1.0)
            return std::numeric_limits<double>::infinity();
        if (p > 0.5)
            return -qd_los_probit(1.0 - p);

        const double a0 = -3.969683028665376e+01, a1 = 2.209460984245205e+02, a2 = -2.759285104469687e+02,
                     a3 = 1.383577518672690e+02, a4 = -3.066479806614716e+01, a5 = 2.506628277459239e+00;
        const double b0 = -5.447609879822406e+01, b1 = 1.615858368580409e+02, b2 = -1.556989798598866e+02,
                     b3 = 6.680131188771972e+01, b4 = -1.328068155288572e+01;
        const double c0 = -7.784894002430293e-03, c1 = -3.223964580411365e-01, c2 = -2.400758277161838e+00,
                     c3 = -2.549732539343734e+00, c4 = 4.374664141464968e+00, c5 = 2.938163982698783e+00;
        const double d0 = 7.784695709041462e-03, d1 = 3.224671290700398e-01, d2 = 2.445134137142996e+00,
                     d3 = 3.754408661907416e+00;
        const double p_low = 0.02425;

        double x;
        if (p < p_low)
        {
            const double q = std::sqrt(-2.0 * std::log(p));
            x = (((((c0 * q + c1) * q + c2) * q + c3) * q + c4) * q + c5) / ((((d0 * q + d1) * q + d2) * q + d3) * q + 1.0);
        }
        else
        {
            const double q = p - 0.5, r = q * q;
            x = (((((a0 * r + a1) * r + a2) * r + a3) * r + a4) * r + a5) * q /
                (((((b0 * r + b1) * r + b2) * r + b3) * r + b4) * r + 1.0);
        }

        // One Halley step; skipped where exp(x²/2) overflows (p below about 1e-308)
        const double sqrt2 = 1.4142135623730951, sqrt2pi = 2.5066282746310002;
        const double e = 0.5 * std::erfc(-x / sqrt2) - p;
        const double u = e * sqrt2pi * std::exp(0.5 * x * x);
        if (std::isfinite(u))
            x = x - u / (1.0 + 0.5 * x * u);
        return x;
    }
}

/*!SECTION
Geometry-based stochastic model
SECTION!*/

/*!MD
# los_probability
Probability that a link has line of sight between BS and UT

- Computes the probability that each link has line of sight (LOS) between BS and UT from the BS and UT heights and the
  2D distance, by the model named in `model`
- The function does not draw the LOS state; [[lsf_models]] describes the spatially consistent draw with the
  decorrelation distance `LOS_state_lambda`
- With `rnd_g` and `center_freq`, it also gives the soft LOS state of TR 38.901 eq. (7.6-18), a value in [0, 1] that
  blends the LOS and NLOS channels of a link near the LOS boundary

## Declaration:
```
arma::vec quadriga_lib::los_probability(
    const std::string &model,
    const double_list &h_bs,
    const double_list &h_ut,
    const double_list &d2d_out,
    const double_list &clutter = {},
    const double_list &rnd_g = {},
    const double_list &center_freq = {},
    arma::mat *soft_los = nullptr);
```

## Inputs:
- **`model`** — Model name, by family:
  - TR 38.901 Table 7.4.2-1: `UMa`, `UMi`, `RMa`, `SMa`, `InH_Open`, `InH_Mixed`, `InF_SL`, `InF_DL`, `InF_SH`,
    `InF_DH`, `InF_HH`
  - TR 38.811 Table 6.6.1-1 (satellites): `38.811_DenseUrban`, `38.811_Urban`, `38.811_Suburban`, `38.811_Rural`
  - Other: `QuaDRiGa_Industrial`, `LOS` (always 1), `NLOS` (always 0)
- **`h_bs`** — BS height in [m], finite; `[n_link]` or `[1]` for all links
- **`h_ut`** — UT height in [m], finite; `[n_link]` or `[1]` for all links
- **`d2d_out`** — 2D outdoor distance in [m], finite and >= 0:
  $d_\mathrm{2D,out} = \max(d_\mathrm{2D} - d_\mathrm{2D,in}, 0)$ for O2I UTs, with the indoor distance
  $d_\mathrm{2D,in}$ = `d2d_in` (from [[o2i_loss]]); the 2D distance in indoor scenarios; its length is the number of
  links `n_link`; `[n_link]`
- **`clutter`** *(optional)* — Clutter parameters of the InF and SMa models, up to three values
  `{d_clutter, r_clutter, h_clutter}`; a missing value or NaN selects the TR default; the other models ignore them, but
  they are checked for every model
  - `d_clutter`: clutter size in [m], finite; values <= 0 also select the default (InF-SL and InF-SH 10 m, InF-DL and
    InF-DH 2 m, SMa 30 m)
  - `r_clutter`: clutter density of InF (default 0.2 for SL and SH, 0.6 for DL and DH) or vegetation density of SMa
    (default 0; 0.1 sparse, 0.2 dense); in [0, 1)
  - `h_clutter`: clutter height in [m] of InF-SH (default 2 m) and InF-DH (default 6 m); >= 0
- **`rnd_g`** *(optional)* — Normal(0,1) value per link, the random value of eq. (7.6-18); required with `soft_los`;
  `[n_link]`
- **`center_freq`** *(optional)* — Carrier frequencies in [Hz], finite and > 0; required with `soft_los`; `[n_freq]`

## Output:
- **`soft_los`** *(optional)* — Soft LOS state in [0, 1]; `> 0.5` exactly when `rnd_g` > -F of eq. (7.6-18), with
  $F = \Phi^{-1}(p_\mathrm{los})$, the inverse standard-normal CDF; the event `rnd_g` > -F has the probability `p_los`;
  `[n_link, n_freq]`

## Returns:
- LOS probability `p_los` in [0, 1]; `[n_link]`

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

arma::vec quadriga_lib::los_probability(const std::string &model,
                                        const double_list &h_bs_in,
                                        const double_list &h_ut_in,
                                        const double_list &d2d_out_in,
                                        const double_list &clutter_in,
                                        const double_list &rnd_g_in,
                                        const double_list &center_freq_in,
                                        arma::mat *soft_los)
{
    const arma::vec &h_bs = h_bs_in.vec();
    const arma::vec &h_ut = h_ut_in.vec();
    const arma::vec &d2d_out = d2d_out_in.vec();
    const arma::vec &rnd_g = rnd_g_in.vec();
    const arma::vec &clutter_v = clutter_in.vec();
    if (clutter_v.n_elem > 3)
        throw std::invalid_argument("Input 'clutter' must have at most 3 values (d_clutter, r_clutter, h_clutter).");
    double d_clutter = clutter_v.n_elem > 0 ? clutter_v(0) : NAN; // Missing values: the TR defaults
    const double r_clutter = clutter_v.n_elem > 1 ? clutter_v(1) : NAN, h_clutter = clutter_v.n_elem > 2 ? clutter_v(2) : NAN;
    const arma::vec &center_freq = center_freq_in.vec();
    // Model name
    int m = -1;
    for (int i = 0; i < (int)QD_LOS_N_MODEL; ++i)
        if (model == qd_los_names[i])
            m = i;
    if (m < 0)
    {
        std::string list;
        for (int i = 0; i < (int)QD_LOS_N_MODEL; ++i)
            list += (i == 0 ? "'" : ", '") + std::string(qd_los_names[i]) + "'";
        throw std::invalid_argument("Input 'model' must be one of " + list + " ('" + model + "').");
    }

    // Distances and heights
    const arma::uword n_link = d2d_out.n_elem;
    qd_check_finite_nonneg(d2d_out.memptr(), n_link, "d2d_out");
    if (h_bs.n_elem != 1 && h_bs.n_elem != n_link)
        throw std::invalid_argument("Number of elements in 'h_bs' must be 1 or match 'd2d_out'.");
    if (!h_bs.is_finite())
        throw std::invalid_argument("Input 'h_bs' must be finite.");
    if (h_ut.n_elem != 1 && h_ut.n_elem != n_link)
        throw std::invalid_argument("Number of elements in 'h_ut' must be 1 or match 'd2d_out'.");
    if (!h_ut.is_finite())
        throw std::invalid_argument("Input 'h_ut' must be finite.");

    // Clutter arguments
    if (std::isinf(d_clutter))
        throw std::invalid_argument("Value 'd_clutter' of 'clutter' must be finite or NaN.");
    if (!(d_clutter > 0.0)) // A clutter size cannot be <= 0: such values select the default, as NaN does
        d_clutter = NAN;
    if (!std::isnan(r_clutter) && !(r_clutter >= 0.0 && r_clutter < 1.0))
        throw std::invalid_argument("Value 'r_clutter' of 'clutter' must be NaN or in the range from 0 to 1, 1 excluded.");
    if (!std::isnan(h_clutter) && !(std::isfinite(h_clutter) && h_clutter >= 0.0))
        throw std::invalid_argument("Value 'h_clutter' of 'clutter' must be NaN or >= 0.");

    // Soft LOS inputs
    if (soft_los != nullptr)
    {
        if ((rnd_g.empty() && n_link > 0) || center_freq.empty())
            throw std::invalid_argument("Output 'soft_los' requires 'rnd_g' and 'center_freq'.");
        if (rnd_g.n_elem != n_link)
            throw std::invalid_argument("Number of elements in 'rnd_g' does not match number of elements in 'd2d_out'.");
        if (!rnd_g.is_finite())
            throw std::invalid_argument("Input 'rnd_g' must be finite.");
        qd_gbsm_check_fc(center_freq);
    }
    qd_check_alias(soft_los, "soft_los", &d2d_out, &h_bs, &h_ut, &rnd_g, &center_freq);

    // Model parameters with their defaults
    double kinv0 = 0.0, hc = 0.0;    // InF: -ln(1 - r)/d_clutter, clutter height
    double ks[3] = {0.0, 0.0, 0.0};  // SMa: -ln(1 - r_x)/d_clutter for commercial, residential, vegetation
    const double hs[3] = {20.0, 8.0, 15.0};
    const double *tab = nullptr;     // 38.811 table
    if (m == QD_LOS_INF_SL || m == QD_LOS_INF_DL || m == QD_LOS_INF_SH || m == QD_LOS_INF_DH)
    {
        const bool low = (m == QD_LOS_INF_SL || m == QD_LOS_INF_SH);
        const double r = std::isnan(r_clutter) ? (low ? 0.2 : 0.6) : r_clutter;
        const double dc = std::isnan(d_clutter) ? (low ? 10.0 : 2.0) : d_clutter;
        hc = std::isnan(h_clutter) ? (low ? 2.0 : 6.0) : h_clutter;
        kinv0 = -std::log(1.0 - r) / dc;
    }
    else if (m == QD_LOS_SMA)
    {
        const double dc = std::isnan(d_clutter) ? 30.0 : d_clutter;
        const double r_veg = std::isnan(r_clutter) ? 0.0 : r_clutter;
        ks[0] = -std::log(1.0 - 0.02) / dc;
        ks[1] = -std::log(1.0 - 0.18) / dc;
        ks[2] = -std::log(1.0 - r_veg) / dc;
    }
    else if (m == QD_LOS_DENSEURBAN)
        tab = qd_los_811_dense_urban;
    else if (m == QD_LOS_URBAN)
        tab = qd_los_811_urban;
    else if (m == QD_LOS_SUBURBAN || m == QD_LOS_RURAL)
        tab = qd_los_811_suburban_rural;

    // Outputs
    arma::vec p_los(n_link, arma::fill::none);

    // Clutter attenuation exp(-d·k), 1 at d = 0 also for k = +Inf (a subnormal 'd_clutter')
    auto clutter = [](double d, double k)
    { return (d > 0.0) ? std::exp(-d * k) : 1.0; };

    const bool hb1 = h_bs.n_elem == 1, hu1 = h_ut.n_elem == 1;
    for (arma::uword l = 0; l < n_link; ++l)
    {
        const double d = d2d_out[l], hB = hb1 ? h_bs[0] : h_bs[l], hU = hu1 ? h_ut[0] : h_ut[l];
        double p = 1.0;
        switch (m)
        {
        case QD_LOS_RMA:
            if (d > 10.0)
                p = std::exp(-(d - 10.0) / 1000.0);
            break;
        case QD_LOS_UMI:
            if (d > 18.0)
                p = 18.0 / d + std::exp(-d / 36.0) * (1.0 - 18.0 / d);
            break;
        case QD_LOS_UMA: // C' = 1 above 23 m (not stated by the TR); for hU > 13 the formula exceeds 1 slightly just
                         // above 18 m (up to 1.0060 for hU = 22.5), where the final limit gives 1
            if (d > 18.0)
            {
                const double Cp = hU <= 13.0 ? 0.0 : (hU <= 23.0 ? std::pow((hU - 13.0) / 10.0, 1.5) : 1.0);
                const double x = d / 100.0;
                p = (18.0 / d + std::exp(-d / 63.0) * (1.0 - 18.0 / d)) *
                    (1.0 + Cp * 1.25 * x * x * x * std::exp(-d / 150.0));
            }
            break;
        case QD_LOS_INH_MIXED:
            if (d > 1.2 && d < 6.5)
                p = std::exp(-(d - 1.2) / 4.7);
            else if (d >= 6.5)
                p = std::exp(-(d - 6.5) / 32.6) * 0.32;
            break;
        case QD_LOS_INH_OPEN:
            if (d > 5.0 && d <= 49.0)
                p = std::exp(-(d - 5.0) / 70.8);
            else if (d > 49.0)
                p = std::exp(-(d - 49.0) / 211.7) * 0.54;
            break;
        case QD_LOS_INF_SL:
        case QD_LOS_INF_DL:
            p = clutter(d, kinv0);
            break;
        case QD_LOS_INF_SH: // TR k = -d_clutter/ln(1 - r)·(hB - hU)/(h_c - hU); for hB <= hU < h_c it would give
                            // k <= 0, so the rule of SL and DL is used there
        case QD_LOS_INF_DH:
            if (hU >= hc)
                p = 1.0;
            else if (hB > hU)
                p = clutter(d, kinv0 * (hc - hU) / (hB - hU));
            else
                p = clutter(d, kinv0);
            break;
        case QD_LOS_INF_HH:
            break;
        case QD_LOS_SMA: // the TR writes max(., 0) only in the residential term; equal for hU < 15 m (the TR range)
            if (d > 10.0 && hB > hU)
            {
                double s = 0.0;
                for (int x = 0; x < 3; ++x)
                    if (hs[x] > hU) // a UT above the clutter type is not blocked by it
                        s += ks[x] * (hs[x] - hU) / (hB - hU);
                p = clutter(d, s);
            }
            break;
        case QD_LOS_DENSEURBAN:
        case QD_LOS_URBAN:
        case QD_LOS_SUBURBAN:
        case QD_LOS_RURAL:
        {
            const double el = std::atan2(hB, d) * 180.0 / arma::datum::pi;
            p = 0.01 * qd_interp_linear(tab, qd_los_811_el, 11, el);
            break;
        }
        case QD_LOS_INDUSTRIAL:
            p = std::exp(-(d + 20.0) / 80.0) * std::exp(std::min(hB, 8.0) / 5.0 - 1.0);
            break;
        case QD_LOS_LOS:
            break;
        default: // NLOS
            p = 0.0;
        }
        p_los[l] = p < 0.0 ? 0.0 : (p > 1.0 ? 1.0 : p);
    }

    // Soft LOS state, TR 38.901 eq. (7.6-18)
    if (soft_los != nullptr)
    {
        const arma::uword n_freq = center_freq.n_elem;
        arma::vec G(n_link, arma::fill::none); // G + F(p) per link
        for (arma::uword l = 0; l < n_link; ++l)
            G[l] = rnd_g.at(l) + qd_los_probit(p_los[l]);

        soft_los->set_size(n_link, n_freq);
        for (arma::uword k = 0; k < n_freq && n_link > 0; ++k)
        {
            const double kk = std::sqrt(20.0 * center_freq.at(k) / qd_speed_of_light); // sqrt(20 / lambda)
            double *ps = soft_los->colptr(k);
            for (arma::uword l = 0; l < n_link; ++l)
                ps[l] = 0.5 + std::atan(kk * G[l]) / arma::datum::pi;
        }
    }
    return p_los;
}
