// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_gbsm.hpp"
#include "qd_helpers_shared.hpp"

#include <cmath>
#include <stdexcept>

/*!SECTION
Geometry-based stochastic model
SECTION!*/

/*!MD
# blocker_loss
Loss of arrival directions by blockers around the receiver

- People and vehicles near a terminal, and the user's own body, block some directions of arrival. This function computes
  the loss of each direction with blockage model A (TR 38.901 clause 7.6.4.1): the knife-edge loss of eqs. (7.6-22) to
  (7.6-27) for rectangular angular regions around the receiver, and 30 dB inside a self-blocking region
- The regions are inputs of the caller; in a layout, [[init_link_states]] with the flags `"blockage"` and `"selfblock"`
  draws them
- Pass the result as `ray_loss_dB` to [[gbsm_channel]], one column per snapshot

## Declaration:
```
arma::mat quadriga_lib::blocker_loss(
    const double_list &center_freq,
    const arma::vec &aoa,
    const arma::vec &eoa,
    const double_mat &blockers,
    const double_list &self_region = {},
    double heading = 0.0,
    const arma::vec &src_dist = {});
```

## Inputs:
- **`center_freq`** — Carrier frequencies in [Hz], finite and > 0; `[n_freq]`
- **`aoa`**, **`eoa`** — Azimuth and elevation of arrival in [rad], GCS; `[n_dir]`
- **`blockers`** — Blocker regions in the GCS, one column per blocker; `[5, n_blocker]`, `n_blocker = 0` allowed; one blocker also `[1, 5]`;
  `[azimuth, elevation, width, height, distance]`:
  - `azimuth`: of the center in [rad]
  - `elevation`: of the center in [rad]
  - `width`: azimuth span in [rad], > 0 and < 60°
  - `height`: elevation span in [rad], > 0 and < 60°
  - `distance`: from the receiver in [m], > 0
- **`self_region`** *(optional)* — Self-blocking region in the user frame (TR 38.901 Table 7.6.4.1-1); omitted: none;
  `[azimuth, elevation, width, height]`:
  - `azimuth`: of the center in [rad], relative to `heading`; portrait 260°, landscape 40°
  - `elevation`: of the center in [rad]; portrait -10°, landscape -20°
  - `width`: azimuth span in [rad], in (0, 360°]; portrait 120°, landscape 160°
  - `height`: elevation span in [rad], in (0, 180°]; portrait 80°, landscape 75°
- **`heading`** *(optional)* — Heading of the receiver in [rad]; turns the self-blocking region
- **`src_dist`** *(optional)* — Distance from the receiver to the source of each direction in [m] (e.g. the last-bounce
  scatterer), > 0, Inf allowed; omitted: the plane wave of the TR; `[n_dir]`

## Returns:
- Loss `loss_dB` in [dB], >= 0 (used by [[gbsm_channel]] as `ray_loss_dB`); `[n_dir, n_freq]`

## Example:
```
// One blocker 10 m away at 30° azimuth, 10° wide and 5° high; arrivals across it at 28 GHz
const double d = arma::datum::pi / 180.0;
const arma::mat blk = {30.0 * d, 0.0, 10.0 * d, 5.0 * d, 10.0};
const arma::vec aoa = arma::linspace(15.0 * d, 45.0 * d, 31);
const arma::mat loss = quadriga_lib::blocker_loss({28e9}, aoa, arma::vec(31, arma::fill::zeros), blk);
```

## Notes:
- **Blockers**: a direction within the full span around the center (`|Δazimuth| < width`, `|Δelevation| < height`)
  gets the loss of eq. (7.6-22) with the signs of Table 7.6.4.1-3; elsewhere 0 dB. Azimuth differences wrap at ±180°
- **Source distance**: the TR assumes a plane wave, i.e. the path difference `r (1/cos A - 1)` of an edge at angle `A`.
  With `src_dist` = `D`, the path difference is that of the edge at distance `r` and a source at `D`; a blocker
  at or beyond the source (`D <= r`) gives no loss; `D` = Inf gives the TR value
- **Self-blocking**: 30 dB inside the region; the region turns with the heading only, not with tilt or bank, since
  the body stays upright when the device is tilted (library choice; the TR defines the region in the UT LCS)
- **Sum**: the losses of all regions add in dB (library choice; the TR states this for model B only)
- **Errors**: throws `std::invalid_argument` for invalid input

## See also:
- [[screen_loss]] (blockage model B)
- [[gbsm_channel]] (applies the loss per ray and snapshot)
- [[init_link_states]] (blockage in a layout)
MD!*/

arma::mat quadriga_lib::blocker_loss(const double_list &center_freq_in,
                                     const arma::vec &aoa,
                                     const arma::vec &eoa,
                                     const double_mat &blockers_in,
                                     const double_list &self_region_in,
                                     double heading,
                                     const arma::vec &src_dist)
{
    const arma::vec &center_freq = center_freq_in.vec();
    const arma::vec &self_region = self_region_in.vec();
    arma::mat B = blockers_in.view<double>();
    if (B.n_rows == 1 && B.n_cols == 5) // [1, 5] = one blocker
        B = B.t();
    const double pi = 3.141592653589793;
    if (center_freq.is_empty() || !center_freq.is_finite() || arma::any(center_freq <= 0.0))
        throw std::invalid_argument("Input 'center_freq' must be finite and > 0.");
    const arma::uword n_dir = aoa.n_elem, n_freq = center_freq.n_elem;
    if (eoa.n_elem != n_dir)
        throw std::invalid_argument("Inputs 'aoa' and 'eoa' must have the same number of elements.");
    if (!aoa.is_finite() || !eoa.is_finite())
        throw std::invalid_argument("Inputs 'aoa' and 'eoa' must be finite.");
    const arma::uword n_blk = B.empty() ? 0 : B.n_cols; // empty of any shape: no blockers
    if (n_blk > 0 && B.n_rows != 5)
        throw std::invalid_argument("Input 'blockers' must have 5 rows.");
    if (!B.is_finite())
        throw std::invalid_argument("Input 'blockers' must be finite.");
    for (arma::uword b = 0; b < n_blk; ++b)
    {
        if (!(B(2, b) > 0.0 && B(2, b) < pi / 3.0 && B(3, b) > 0.0 && B(3, b) < pi / 3.0))
            throw std::invalid_argument("Input 'blockers': width and height must be > 0 and < 60 degrees.");
        if (!(B(4, b) > 0.0))
            throw std::invalid_argument("Input 'blockers': the distance must be > 0.");
    }
    if (!self_region.is_empty())
    {
        if (self_region.n_elem != 4 || !self_region.is_finite())
            throw std::invalid_argument("Input 'self_region' must be empty or have 4 finite entries.");
        if (!(self_region[2] > 0.0 && self_region[2] <= 2.0 * pi && self_region[3] > 0.0 && self_region[3] <= pi))
            throw std::invalid_argument("Input 'self_region': width must be in (0, 360] and height in (0, 180] degrees.");
    }
    if (!std::isfinite(heading))
        throw std::invalid_argument("Input 'heading' must be finite.");
    if (!src_dist.is_empty() && src_dist.n_elem != n_dir)
        throw std::invalid_argument("Input 'src_dist' must be empty or have n_dir elements.");
    if (src_dist.has_nan() || arma::any(src_dist <= 0.0))
        throw std::invalid_argument("Input 'src_dist' must be > 0 (Inf allowed).");

    auto wrap = [pi](double a) { return a - 2.0 * pi * std::floor((a + pi) / (2.0 * pi)); }; // to [-pi, pi)
    arma::vec k_pi(n_freq); // pi / lambda
    for (arma::uword k = 0; k < n_freq; ++k)
        k_pi(k) = pi * center_freq(k) / qd_speed_of_light;

    arma::mat loss(n_dir, n_freq, arma::fill::zeros);
    for (arma::uword i = 0; i < n_dir; ++i)
    {
        const double D = src_dist.is_empty() ? arma::datum::inf : src_dist(i);
        for (arma::uword b = 0; b < n_blk; ++b)
        {
            const double r = B(4, b), x = B(2, b), y = B(3, b);
            const double dp = wrap(aoa(i) - B(0, b)), de = eoa(i) - B(1, b);
            if (!(std::abs(dp) < x && std::abs(de) < y) || D <= r)
                continue;
            // Edge angles (eqs. 7.6-24 to 7.6-27, elevation in place of zenith: the loss is symmetric in the view) and
            // signs of Table 7.6.4.1-3: the edge nearest to a direction outside the span of that view is negative
            const double A[2][2] = {{dp - 0.5 * x, dp + 0.5 * x}, {de - 0.5 * y, de + 0.5 * y}};
            const double sg[2][2] = {{dp > 0.5 * x ? -1.0 : 1.0, dp < -0.5 * x ? -1.0 : 1.0}, {de > 0.5 * y ? -1.0 : 1.0, de < -0.5 * y ? -1.0 : 1.0}};
            // Path difference of each edge: r (1/cos A - 1) for the plane wave, plus the far-end term for a source at D,
            // in a form without cancellation
            double dd[2][2];
            for (int v = 0; v < 2; ++v)
                for (int e = 0; e < 2; ++e)
                {
                    const double h = r * std::tan(A[v][e]), h2 = h * h;
                    dd[v][e] = h2 / (std::sqrt(r * r + h2) + r) + (std::isinf(D) ? 0.0 : h2 / (std::sqrt((D - r) * (D - r) + h2) + D - r));
                }
            for (arma::uword k = 0; k < n_freq; ++k)
            {
                double F[2] = {0.0, 0.0};
                for (int v = 0; v < 2; ++v)
                    for (int e = 0; e < 2; ++e)
                        F[v] += std::atan(sg[v][e] * 0.5 * pi * std::sqrt(k_pi(k) * dd[v][e])) / pi;
                const double a = 1.0 - F[0] * F[1];
                loss(i, k) += (a > 0.0) ? -20.0 * std::log10(a) : arma::datum::inf;
            }
        }
        if (!self_region.is_empty() && std::abs(wrap(aoa(i) - heading - self_region[0])) < 0.5 * self_region[2] &&
            std::abs(eoa(i) - self_region[1]) < 0.5 * self_region[3])
            loss.row(i) += 30.0;
    }
    return loss;
}
