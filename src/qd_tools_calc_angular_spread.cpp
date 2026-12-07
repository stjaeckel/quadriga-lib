// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_tools.hpp"
#include "qd_helpers_shared.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

// Spread of one angle in rad; pw is normalized to sum 1, quantize_rad = 0 means no quantization
// - definition: 0 = "rms", 1 = "25.996", 2 = "38.901"
static double calc_angular_spread_1d(const double *ang, const double *pw, arma::uword L, double quantize_rad, int definition)
{
    const double pi = arma::datum::pi;

    // Circular mean
    double sum_sin = 0.0, sum_cos = 0.0;
    for (arma::uword i = 0; i < L; i++)
    {
        sum_cos += pw[i] * std::cos(ang[i]);
        sum_sin += pw[i] * std::sin(ang[i]);
    }
    const double mean_ang = std::atan2(sum_sin, sum_cos);

    // A non-finite angle makes the mean NaN, as NaN or Inf powers do (normalized to NaN); otherwise all deviations are
    // finite, as the sort below needs
    if (std::isnan(mean_ang))
        return mean_ang;

    // Deviations from the circular mean, wrapped to [-pi, pi]
    arma::vec dphi(L);
    double *dp = dphi.memptr();
    for (arma::uword i = 0; i < L; i++)
    {
        const double d = ang[i] - mean_ang;
        dp[i] = std::atan2(std::sin(d), std::cos(d));
    }

    // Optional quantization: deviations in (k * q - q/2, k * q + q/2] become k * q, so each path is in exactly one bin.
    // A bin at or below -pi becomes the last bin, the first multiple of q at or above pi; this is always its negative.
    if (quantize_rad > 0.0)
    {
        for (arma::uword i = 0; i < L; i++)
        {
            const double bin = std::ceil(dp[i] / quantize_rad - 0.5) * quantize_rad;
            dp[i] = (bin <= -pi) ? -bin : bin;
        }
    }

    double var = 0.0; // Squared spread
    if (definition == 0) // RMS deviation from the circular mean, in neither TR
    {
        for (arma::uword i = 0; i < L; i++)
            var += pw[i] * dp[i] * dp[i];
    }
    else if (definition == 1) // TR 25.996 Annex A: smallest RMS deviation from the linear mean over all shifts
    {
        // A shift only moves the point where the circle is cut. A cut after the first c sorted deviations adds 2 pi to
        // them, so L cuts cover all shifts. s0 and s1 are the power and first moment of these deviations, r0 and r1 of
        // the others. All sums use the sorted order, so r0 and r1 are exactly 0 when the others have no power.
        const arma::uvec order = arma::sort_index(dphi);
        double m0 = 0.0, m1 = 0.0, m2 = 0.0;
        for (arma::uword i : order)
        {
            m0 += pw[i];
            m1 += pw[i] * dp[i];
            m2 += pw[i] * dp[i] * dp[i];
        }
        const double var0 = m2 - m1 * m1; // c = 0
        var = var0;

        double s0 = 0.0, s1 = 0.0;
        for (arma::uword c = 1; c < L; c++)
        {
            const arma::uword i = order[c - 1];
            s0 += pw[i];
            s1 += pw[i] * dp[i];
            const double r0 = m0 - s0, r1 = m1 - s1;
            var = std::min(var, var0 + 4.0 * pi * (s1 * r0 - s0 * r1 + pi * s0 * r0));
        }
    }
    else // TR 38.901 Annex A.1, eq. A-1: -2 ln R, infinite for R = 0
    {
        double rc = 0.0, rs = 0.0;
        for (arma::uword i = 0; i < L; i++)
        {
            rc += pw[i] * std::cos(dp[i]);
            rs += pw[i] * std::sin(dp[i]);
        }
        var = -std::log(rc * rc + rs * rs);
    }

    return (var <= 0.0) ? 0.0 : std::sqrt(var); // Rounding can give values below 0
}

/*!SECTION
Channel data and processing
SECTION!*/

/*!MD
# calc_angular_spread
Calculate the azimuth and elevation angular spreads of the paths of each CIR

- For one angle $\phi_l$, with the path powers $p_l$ normalized to sum 1 over the paths of a CIR and all deviations
  wrapped to $\pm\pi$, `definition` selects the spread:

  | `definition` | Spread | Source |
  | ------------ | ------ | ------ |
  | `"rms"` | $\sqrt{\sum_l p_l \, \Delta_l^2}$, the RMS deviation $\Delta_l = \arg e^{j (\phi_l - \bar\phi)}$ from the circular mean $\bar\phi = \arg \sum_l p_l \, e^{j \phi_l}$ | In neither TR |
  | `"25.996"` | The smallest RMS deviation from the linear mean, over all common shifts of the wrapped angles | 3GPP TR 25.996, Annex A; used in Table 7.8-2 of TR 38.901 |
  | `"38.901"` | $\sqrt{-2 \ln R}$ with $R = \lvert \sum_l p_l \, e^{j \phi_l} \rvert$; grows without limit for $R \to 0$ | 3GPP TR 38.901, Annex A.1, eq. A-1; used in Table 7.8-7 |

- Elevation and zenith angles have the same spread; non-finite angles or powers are not checked and may give NaN
- Without the flag `"rotate"`: the spreads of the given azimuth and elevation angles; near the poles, the azimuth
  spread overstates the angular spread
- With `"rotate"`: the paths are first rotated so that their power-weighted mean direction (the mean of the unit
  vectors) lies at azimuth 0 on the equator; `"bank"` then also rotates them about that direction so that
  the azimuth spread is largest (principal axis of the power-weighted covariance of the rotated angles); `orientation`
  is the direction of an antenna that sees the paths at the rotated angles `phi` and `theta`; the rotation does not
  depend on `definition`, which is applied to the rotated angles
- `quantize_deg` > 0: the deviations $\Delta_l$ from the circular mean are rounded to multiples of `quantize_deg` and
  the powers of equal deviations summed, for azimuth and elevation separately; `definition` is applied to the result

## Declaration:
```
void quadriga_lib::calc_angular_spread(
    const std::vector<arma::Col<dtype>> &az,
    const std::vector<arma::Col<dtype>> &el,
    const std::vector<arma::Col<dtype>> &powers,
    const std::string &definition = "rms",
    arma::Col<dtype> *azimuth_spread = nullptr,
    arma::Col<dtype> *elevation_spread = nullptr,
    arma::Mat<dtype> *orientation = nullptr,
    std::vector<arma::Col<dtype>> *phi = nullptr,
    std::vector<arma::Col<dtype>> *theta = nullptr,
    const flag_list &flags = {},
    double quantize_deg = 0.0);
```

## Inputs:
- **`az`** — Path azimuths in rad: one vector per CIR, each with one value per path; at least one CIR and one path per
  CIR; the number of paths may differ between the CIRs
- **`el`** — Path elevations in rad; like `az`
- **`powers`** — Path powers, linear, with a positive sum per CIR; like `az`
- **`definition`** *(optional)* — Definition of the two spreads: `"rms"`, `"25.996"` or `"38.901"`; default `"rms"` (also for `""`)
- **`flags`** *(optional)* — Options ([usage notes](cpp_api.html#sec-general-usage-notes)); default: none
  - `"rotate"`: rotate the paths to the equator before computing the spreads
  - `"bank"`: rotate them also about the mean direction, for the largest azimuth spread; only with `"rotate"`
- **`quantize_deg`** *(optional)* — Quantization step of the angle deviations in deg; 0 = none, else finite and >= 1e-3

## Outputs:
- **`azimuth_spread`** *(optional)* — Azimuth spread in rad; `[n_cir]`
- **`elevation_spread`** *(optional)* — Elevation spread in rad; `[n_cir]`
- **`orientation`** *(optional)* — Euler angles (bank, tilt, heading) in rad of an antenna pointing at the mean
  direction (a positive tilt points down), zero without `"rotate"`; `[3, n_cir]`
- **`phi`** *(optional)* — Path azimuths in rad in the frame of that antenna (as [[interpolate_pattern]]
  returns them), the input `az` without `"rotate"`; one vector per CIR, like `az`
- **`theta`** *(optional)* — Path elevations in rad in that frame, the input `el` without `"rotate"`; like `phi`

## See also:
- [[calc_delay_spread]] (delay spread of the same paths)
- [[interpolate_pattern]] (antenna response in the rotated frame)
MD!*/

template <typename dtype>
void quadriga_lib::calc_angular_spread(const std::vector<arma::Col<dtype>> &az,
                                       const std::vector<arma::Col<dtype>> &el,
                                       const std::vector<arma::Col<dtype>> &powers,
                                       const std::string &definition,
                                       arma::Col<dtype> *azimuth_spread,
                                       arma::Col<dtype> *elevation_spread,
                                       arma::Mat<dtype> *orientation,
                                       std::vector<arma::Col<dtype>> *phi_out,
                                       std::vector<arma::Col<dtype>> *theta_out,
                                       const flag_list &flags,
                                       double quantize_deg)
{
    flags.check({"rotate", "bank"});
    const bool wrapping = flags.has("rotate"), calc_bank_angle = flags.has("bank");
    arma::uword N = (arma::uword)az.size();

    // --- Input validation ---
    if (N == 0)
        throw std::invalid_argument("Input 'az' must not be empty.");

    if ((arma::uword)el.size() != N)
        throw std::invalid_argument("Input 'el' must have the same number of elements as 'az'.");

    if ((arma::uword)powers.size() != N)
        throw std::invalid_argument("Input 'powers' must have the same number of elements as 'az'.");

    std::vector<double> power_sum(N); // Total power per CIR
    for (arma::uword n = 0; n < N; n++)
    {
        arma::uword L = az[n].n_elem;
        if (L == 0)
            throw std::invalid_argument("Entry " + std::to_string(n) + ": Input 'az' must not be empty.");
        if (el[n].n_elem != L)
            throw std::invalid_argument("Entry " + std::to_string(n) + ": Input 'el' must have the same length as 'az'.");
        if (powers[n].n_elem != L)
            throw std::invalid_argument("Entry " + std::to_string(n) + ": Input 'powers' must have the same length as 'az'.");
        const dtype *pw_ptr = powers[n].memptr();
        double pt = 0.0;
        for (arma::uword i = 0; i < L; i++)
            pt += (double)pw_ptr[i];
        if (pt <= 0.0)
            throw std::invalid_argument("Entry " + std::to_string(n) + ": Sum of 'powers' must be positive.");
        power_sum[n] = pt;
    }

    // quantize_deg: 0 (off) or a finite step >= 1e-3 deg
    if (!(quantize_deg == 0.0 || (std::isfinite(quantize_deg) && quantize_deg >= 1.0e-3)))
        throw std::invalid_argument("Input 'quantize_deg' must be 0 (off) or a finite value >= 1e-3 deg.");

    const int def = definition == "rms" || definition.empty() ? 0 : definition == "25.996" ? 1 : definition == "38.901" ? 2 : -1;
    if (def < 0)
        throw std::invalid_argument("Input 'definition' must be 'rms', '25.996' or '38.901'.");

    qd_check_alias(phi_out, "phi", &az, &el, &powers);
    qd_check_alias(theta_out, "theta", &az, &el, &powers);
    qd_check_alias_outputs(phi_out, "phi", theta_out, "theta");
    qd_check_alias_outputs(azimuth_spread, "azimuth_spread", elevation_spread, "elevation_spread");
    qd_check_alias_outputs(azimuth_spread, "azimuth_spread", orientation, "orientation");
    qd_check_alias_outputs(elevation_spread, "elevation_spread", orientation, "orientation");
    for (arma::uword n = 0; n < N; n++)
        qd_check_alias(azimuth_spread, "azimuth_spread", &az[n], &el[n], &powers[n]),
            qd_check_alias(elevation_spread, "elevation_spread", &az[n], &el[n], &powers[n]),
            qd_check_alias(orientation, "orientation", &az[n], &el[n], &powers[n]);

    const double quantize_rad = quantize_deg * (arma::datum::pi / 180.0);

    // --- Allocate outputs ---
    if (azimuth_spread != nullptr)
        azimuth_spread->set_size(N);

    if (elevation_spread != nullptr)
        elevation_spread->set_size(N);

    if (orientation != nullptr)
        orientation->zeros(3, N);

    if (phi_out != nullptr)
        phi_out->resize(N);

    if (theta_out != nullptr)
        theta_out->resize(N);

    // --- Process each CIR ---
    for (arma::uword n = 0; n < N; n++)
    {
        arma::uword L = az[n].n_elem;

        // --- Angles and normalized powers in double, also for float inputs ---
        const arma::vec az_n = arma::conv_to<arma::vec>::from(az[n]), el_n = arma::conv_to<arma::vec>::from(el[n]);
        const arma::vec pn = arma::conv_to<arma::vec>::from(powers[n]) / power_sum[n];
        const double *az_ptr = az_n.memptr(), *el_ptr = el_n.memptr(), *pnp = pn.memptr();

        // --- Without wrapping: compute 1D spreads directly ---
        if (!wrapping)
        {
            if (azimuth_spread != nullptr)
                (*azimuth_spread)(n) = (dtype)calc_angular_spread_1d(az_ptr, pnp, L, quantize_rad, def);

            if (elevation_spread != nullptr)
                (*elevation_spread)(n) = (dtype)calc_angular_spread_1d(el_ptr, pnp, L, quantize_rad, def);

            if (phi_out != nullptr)
                (*phi_out)[n] = az[n];

            if (theta_out != nullptr)
                (*theta_out)[n] = el[n];

            continue;
        }

        // --- Step 1: Closed-form power-weighted mean direction ---
        double mx = 0.0, my = 0.0, mz = 0.0;
        for (arma::uword i = 0; i < L; i++)
        {
            double ce = std::cos(el_ptr[i]);
            mx += pnp[i] * std::cos(az_ptr[i]) * ce;
            my += pnp[i] * std::sin(az_ptr[i]) * ce;
            mz += pnp[i] * std::sin(el_ptr[i]);
        }

        double heading = std::atan2(my, mx);
        double elevation = std::atan2(mz, std::sqrt(mx * mx + my * my));

        // --- Step 2: Compound rotation Ry(elevation) * Rz(-heading), moves the mean direction to (1, 0, 0) ---
        double ch = std::cos(heading), sh = std::sin(heading);
        double ct = std::cos(elevation), st = std::sin(elevation);

        double R00 = ct * ch, R01 = ct * sh, R02 = st;
        double R10 = -sh, R11 = ch, R12 = 0.0;
        double R20 = -st * ch, R21 = -st * sh, R22 = ct;

        arma::vec phi_n(L), theta_n(L);
        arma::vec Cx(L), Cy(L), Cz(L);
        double *phip = phi_n.memptr(), *thp = theta_n.memptr();
        double *cxp = Cx.memptr(), *cyp = Cy.memptr(), *czp = Cz.memptr();

        for (arma::uword i = 0; i < L; i++)
        {
            double ce = std::cos(el_ptr[i]);
            double x = std::cos(az_ptr[i]) * ce;
            double y = std::sin(az_ptr[i]) * ce;
            double z = std::sin(el_ptr[i]);

            double rx = R00 * x + R01 * y + R02 * z;
            double ry = R10 * x + R11 * y + R12 * z;
            double rz = R20 * x + R21 * y + R22 * z;

            cxp[i] = rx;
            cyp[i] = ry;
            czp[i] = rz;
            phip[i] = std::atan2(ry, rx);
            thp[i] = std::atan2(rz, std::sqrt(rx * rx + ry * ry));
        }

        // --- Step 3: Optimal bank angle (analytical) ---
        double bank = 0.0;

        if (calc_bank_angle && L > 1)
        {
            double m_phi = 0.0, m_th = 0.0;
            double var_phi = 0.0, var_th = 0.0, cov_pt = 0.0;
            for (arma::uword i = 0; i < L; i++)
            {
                m_phi += pnp[i] * phip[i];
                m_th += pnp[i] * thp[i];
            }
            for (arma::uword i = 0; i < L; i++)
            {
                double dp = phip[i] - m_phi;
                double dt = thp[i] - m_th;
                var_phi += pnp[i] * dp * dp;
                var_th += pnp[i] * dt * dt;
                cov_pt += pnp[i] * dp * dt;
            }

            bank = 0.5 * std::atan2(-2.0 * cov_pt, var_phi - var_th);

            if (std::abs(bank) > 1.0e-8)
            {
                double cb = std::cos(bank), sb = std::sin(bank);

                for (arma::uword i = 0; i < L; i++)
                {
                    double ry = cb * cyp[i] - sb * czp[i];
                    double rz = sb * cyp[i] + cb * czp[i];
                    phip[i] = std::atan2(ry, cxp[i]);
                    thp[i] = std::atan2(rz, std::sqrt(cxp[i] * cxp[i] + ry * ry));
                    cyp[i] = ry;
                    czp[i] = rz;
                }

                // The choice of the axis uses "rms" for all definitions
                double as_test = calc_angular_spread_1d(phip, pnp, L, quantize_rad, 0);
                double es_test = calc_angular_spread_1d(thp, pnp, L, quantize_rad, 0);

                if (es_test > as_test)
                {
                    bank = std::atan2(std::sin(bank + arma::datum::pi * 0.5),
                                      std::cos(bank + arma::datum::pi * 0.5));

                    double cb2 = std::cos(bank), sb2 = std::sin(bank);

                    for (arma::uword i = 0; i < L; i++)
                    {
                        double ce = std::cos(el_ptr[i]);
                        double x = std::cos(az_ptr[i]) * ce;
                        double y = std::sin(az_ptr[i]) * ce;
                        double z = std::sin(el_ptr[i]);

                        double rx = R00 * x + R01 * y + R02 * z;
                        double ry = R10 * x + R11 * y + R12 * z;
                        double rz = R20 * x + R21 * y + R22 * z;

                        double ry2 = cb2 * ry - sb2 * rz;
                        double rz2 = sb2 * ry + cb2 * rz;

                        cxp[i] = rx;
                        cyp[i] = ry2;
                        czp[i] = rz2;
                        phip[i] = std::atan2(ry2, rx);
                        thp[i] = std::atan2(rz2, std::sqrt(rx * rx + ry2 * ry2));
                    }
                }
            }
        }

        // --- Step 4: Compute angular spreads ---
        if (azimuth_spread != nullptr)
            (*azimuth_spread)(n) = (dtype)calc_angular_spread_1d(phip, pnp, L, quantize_rad, def);

        if (elevation_spread != nullptr)
            (*elevation_spread)(n) = (dtype)calc_angular_spread_1d(thp, pnp, L, quantize_rad, def);

        if (orientation != nullptr)
        {
            dtype *op = orientation->colptr(n);
            op[0] = (dtype)std::atan2(-std::sin(bank), std::cos(bank)); // Paths rotated by +bank: the antenna frame by -bank
            op[1] = (dtype)-elevation; // A positive tilt points down
            op[2] = (dtype)std::atan2(std::sin(heading), std::cos(heading));
        }

        if (phi_out != nullptr)
            (*phi_out)[n] = arma::conv_to<arma::Col<dtype>>::from(phi_n);

        if (theta_out != nullptr)
            (*theta_out)[n] = arma::conv_to<arma::Col<dtype>>::from(theta_n);
    }
}

template void quadriga_lib::calc_angular_spread(
    const std::vector<arma::Col<float>> &, const std::vector<arma::Col<float>> &,
    const std::vector<arma::Col<float>> &, const std::string &,
    arma::Col<float> *, arma::Col<float> *, arma::Mat<float> *,
    std::vector<arma::Col<float>> *, std::vector<arma::Col<float>> *,
    const flag_list &, double);

template void quadriga_lib::calc_angular_spread(
    const std::vector<arma::Col<double>> &, const std::vector<arma::Col<double>> &,
    const std::vector<arma::Col<double>> &, const std::string &,
    arma::Col<double> *, arma::Col<double> *, arma::Mat<double> *,
    std::vector<arma::Col<double>> *, std::vector<arma::Col<double>> *,
    const flag_list &, double);
